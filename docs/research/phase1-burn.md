# Burn 作为 Zerus Phase 1 Training Engine 的可行性研究

- 研究票据：[0xnicholas/Zerus#2](https://github.com/0xnicholas/Zerus/issues/2)
- 决策地图：[0xnicholas/Zerus#1](https://github.com/0xnicholas/Zerus/issues/1)
- 研究日期：2026-12-24
- 研究方式：仅基于一手资料（官方源码、`burn-book` 原文、官方仓库 `Cargo.toml`、GitHub 官方 issue/PR 与仓库元数据、CubeCL 官方源码），未采用二手文章。本研究未在 Linux + NVIDIA GPU 上执行编译或训练，涉及实测的结论均明确标注为"待原型验证"。
- 边界声明：本文只提供 Burn 侧的证据、缺口与最小原型模块清单，**不替用户做 Burn vs Candle 的最终引擎选型**。

## 0. 版本基线与结论速览

### 0.1 研究覆盖的版本

Burn 0.22 是一次重大 API 重构（去掉 `Model<B>` 的 `B: Backend` 泛型，改为运行时 `Device` 选择；原生加入 LoRA/参数分组）。截至研究日，最新稳定版与最新预发布版差距很大，许多训练关键能力只在预发布分支修复：

| 版本/分支 | 提交（commit） | 发布时间（UTC） | 定位 |
| --- | --- | --- | --- |
| `v0.22.1`（最新稳定版） | [`907ab111a02c2dea47bc41633754f095c6b2220e`](https://github.com/tracel-ai/burn/commit/907ab111a02c2dea47bc41633754f095c6b2220e) | 2026-10-20 | 当前最新 crates.io 稳定版；下文未特别注明的源码结论均基于该提交，链接形如 [`v0.22.1`](https://github.com/tracel-ai/burn/tree/v0.22.1)。 |
| `v0.23.0-pre.4`（最新预发布） | [`2db22fed16ca38249ae7763d6ac42626e2024e1c`](https://github.com/tracel-ai/burn/commit/2db22fed16ca38249ae7763d6ac42626e2024e1c) | 2026-12-21 | 最新 GitHub Release（prerelease）；含 factored LoRA、`ignore_index`、优化器精度配置、DDP 重构，仍含大量 breaking 变更。来源：[Releases](https://github.com/tracel-ai/burn/releases)。 |
| `main`（研究抓取时 HEAD） | [`18e5e53238e79ead966751fa9895a34fe0b9f3b3`](https://github.com/tracel-ai/burn/commit/18e5e53238e79ead966751fa9895a34fe0b9f3b3) | 2026-12-23 | 主干仍在持续重构 dispatch/optimizer/kernel。 |

关键依赖版本（`v0.22.1` workspace [`Cargo.toml`](https://github.com/tracel-ai/burn/blob/v0.22.1/Cargo.toml#L243-L247) 与 [`safetensors` 声明](https://github.com/tracel-ai/burn/blob/v0.22.1/Cargo.toml#L130)）：

- `cubecl` / `cubecl-common` = `0.11.1`（caret 约束，可解析到 0.11.x patch，例如 issue #6621 实测环境为 cubecl `0.11.4`）
- `cubek` = `0.3.1`，`safetensors` = `0.8.0`，`nvml-wrapper` = `0.13.0`
- CubeCL `v0.11.1` workspace 中 `cudarc = 0.19.6`（features 含 `nccl`、`fallback-dynamic-loading`、`cuda-version-from-build-system`），LLVM 工具链由 `llvm-sys 0.231` + `tracel-llvm-bundler 23.1.0-4` 提供（见 [CubeCL `Cargo.toml`](https://github.com/tracel-ai/cubecl/blob/v0.11.1/Cargo.toml#L195-L211)）。

### 0.2 一句话结论

Burn 已经具备 PyTorch-free 训练引擎的大部分底层积木（CUDA 运行时张量与 autodiff、AdamW/分组优化器/LR 调度器、`Safetensors` 双向读写、内置 LoRA、按 `ParamId` 恢复优化器状态、CUDA 上的 NCCL all-reduce、分配器与 NVML 显存观测），**但没有任何官方维护的 Qwen/Llama 稠密模型实现**（官方 `burn-lm` 已 archived 且无 Qwen）；同时 Phase 1 的核心验收点——单机多卡 DDP 稳定训练、BF16 混合精度（AMP）、LoRA 低开销前向、完整 checkpoint（含 RNG 与数据游标）——在稳定版 `0.22.1` 上存在未修复缺陷或语义缺口，在 `0.23.0-pre.4` 上部分修复但仍属预发布且 FP16/BF16 autocast AMP 依然未实现（[#5696](https://github.com/tracel-ai/burn/issues/5696) OPEN）。这意味着选 Burn 的主成本不是写训练循环，而是**自写并验证模型移植、自写 checkpoint/RNG/恢复协议、并对 DDP/BF16/LoRA 显存做针对性原型验证**。

### 0.3 能力分级总表

| 维度 | 已有能力（稳定内置） | 实验/预发布能力 | 需要 Zerus 自行扩展 | 阻塞项 / 高风险缺口 |
| --- | --- | --- | --- | --- |
| Qwen/Llama 稠密 Decoder-only | `Linear`、`RmsNorm`、`Embedding`、`RotaryEncoding`、`attention`（支持 `is_causal`、flash 路径）、SwiGLU 所需逐元素算子 | 无（模型不在 Burn 核心内） | Qwen/Llama 模型结构本体、HF 键名与权重转换、RoPE 约定对齐、GQA 处理、HF parity 测试 | 官方 `burn-lm` 已 archived（无 Qwen）；`RotaryEncoding` 是相邻对旋转，与 HF `rotate_half` 不同，直接加载会数值错但形状对 |
| Safetensors 与产物 | `SafetensorsStore` 单文件读写（原子替换）、`KeyRemapper`、`PyTorchToBurnAdapter`/`BurnToPyTorchAdapter`、`materialize` 合并 LoRA | `safetensors` 量化张量部分增强（pre.4） | 分片 `index.json` 加载、自定义 PEFT LoRA key/转置/metadata 与 `adapter_config.json`、HF `config.json` 等产物保存 | safetensors 不存 `ParamId`，不能单独作为恢复优化器状态的模型载体（须配 `.bpk` 或自写按路径恢复的优化器） |
| Autodiff | `device.autodiff()`、反向传播、`require_grad` 冻结、`materialize` | — | 按 block 显式 checkpoint 边界（若必须） | 仅 `Balanced`/`Disabled` 两档自动算子级 checkpoint（默认 `Disabled`），非 PyTorch 式 block 包装；大模型显存削减效果待实测 |
| Optimizer / LR | AdamW/SGD/Adafactor 等、`ModuleOptimizer` 参数组与梯度裁剪、`to_record`/`load_record`、Cosine/Linear/`Composed` LR 调度 | `OptimizerPrecision`（`v0.23.0-pre.4`）、`ignore_index`（`v0.23.0-pre.4`） | warmup+cosine 组合配置、token 加权 masked CE（或 sentinel `pad_tokens` workaround）、梯度累积 loss 缩放 | 无 AMP autocast（[#5696](https://github.com/tracel-ai/burn/issues/5696) OPEN）；0.22.1 Adam 动量 dtype 跟随 grad（纯 BF16 更新风险）；内置梯度累积只求和不除步数 |
| CUDA | `cuda` feature、`Device::cuda(0)`、BF16/F16/F32 算子、fused attention kernel、运行时 kernel 编译与 autotune | `cuda-cpp`（可选 C++ kernel 编译路径） | Linux 构建工具链固化（LLVM 23.1 bundler、C++ 编译器、CUDA 版本检测、NCCL 动态库） | `cuda-cpp` 下 BF16 matmul TMA autotune 静默写坏（[#6234](https://github.com/tracel-ai/burn/issues/6234)，上游修复 PR 未合并）；#5212 训练显存增长未关闭 |
| NCCL 单机数据并行 | CubeCL CUDA 底层通过 `cudarc::nccl` 真调 NCCL（`all_reduce` Sum/Mean），Burn `DistributedContext`/`ExecutionStrategy::ddp` 进程内多线程 DDP | `v0.23.0-pre.4` 已含 `server.rs`/`worker.rs` 同步与 barrier 重构 | 自写/封装确定性分片 DataLoader 与 rank 同步；若绕开 `Learner` 需自写轻量 DDP 梯度 all-reduce 循环 | **0.22.1 已知 DDP 多 epoch 死锁（[#6621](https://github.com/tracel-ai/burn/issues/6621) OPEN）**；Burn 公开集合通信仅 `all_reduce`（无 broadcast/all-gather）；DDP 与 LoRA 组合无官方案例验证 |
| 完整训练状态恢复 | burnpack `ModuleRecord`（保留 `ParamId`）、`OptimizerRecord`、`LrSchedulerRecord`、`SupervisedTraining::checkpoint(epoch)` | pre.4 有 `fix(optim): restore checkpoint state on the update device`（[#6779](https://github.com/tracel-ai/burn/pull/6779)） | 自写原子 manifest（合并 3 个 `.bpk` + 元数据 + 数据游标 + seed 策略）；epoch 内 `batch_idx` 恢复（skip/重放） | **RNG 内部状态无导出 API**（只有 `seed(u64)` 全局设种子）；默认 checkpoint 仅 epoch 粒度；3 个 `.bpk` 异步独立写，非原子组提交 |
| 显存与可观测性 | `Device::memory_pool_usage()`（`bytes_in_use`/`bytes_reserved` 等分配器指标）、`nvml-wrapper` `CudaMetric`、自定义 `MetricLogger`、perplexity/loss/LR metric | — | 自写 JSONL `MetricLogger` 或训练循环指标发射器（默认 `FileLogger` 为 Display 字符串而非 JSON）、Checkpoint 结构化事件 | `CudaMetric` 输出拼接字符串且遍历全部 NVML 设备而非当前 rank；需自己组织 per-rank JSONL |

---

## 1. Qwen/Llama 稠密 Decoder-only 模型

### 1.1 官方没有可直接依赖的 Qwen/Llama 模型实现

- Burn 核心 crate `burn-nn` 的模块清单只有通用层（`linear`、`embedding`、`norm::{layer, rms, ...}`、`rope_encoding`、`pos_encoding`、`attention::{mha, cross_attention}`、`transformer` encoder/decoder 等），不含 Llama 或 Qwen 模型定义（[`crates/burn-nn/src/modules/mod.rs`](https://github.com/tracel-ai/burn/blob/v0.22.1/crates/burn-nn/src/modules/mod.rs)）。
- Burn 主仓 `examples/text-generation` 是 `TransformerEncoder` + 自带 GPT-2 tokenizer 封装的 GPT-2 风格示例，不是 Qwen/Llama（[`examples/text-generation/src/training.rs`](https://github.com/tracel-ai/burn/blob/v0.22.1/examples/text-generation/src/training.rs)、[`model.rs`](https://github.com/tracel-ai/burn/blob/v0.22.1/examples/text-generation/src/model.rs)）。
- Burn Book 指向的官方模型仓库 `tracel-ai/models` 顶层目录只有 `albert-burn`、`bert-burn`、`minilm-burn`、`mobilenetv2-burn`、`resnet-burn`、`squeezenet-burn`、`yolox-burn`，没有 Llama/Qwen（[仓库根目录](https://github.com/tracel-ai/models)、[`models-and-pretrained-weights.md`](https://github.com/tracel-ai/burn/blob/v0.22.1/burn-book/src/models-and-pretrained-weights.md)）。
- Burn Book 推荐的 `tracel-ai/burn-lm` **GitHub 仓库已被官方 archive（`archived: true`）**，README 写明：
  > Burn-LM has been archived and is no longer maintained. Burn-LM is making way for a new Burn powered AI engine that can be embedded directly into applications or deployed as a standalone server.
  来源：[`tracel-ai/burn-lm`](https://github.com/tracel-ai/burn-lm)（最后代码 push 2026-09-04）、[README.md](https://github.com/tracel-ai/burn-lm/blob/main/README.md)。并且：
  - 其模型 crate 只有 `burn-lm-llama` 与 `burn-lm-parrot`，**无 Qwen**（[tree](https://github.com/tracel-ai/burn-lm/tree/main/crates)）。
  - 其 `Cargo.toml` 当前生效依赖是 `burn = { git = "https://github.com/tracel-ai/burn", branch = "main", ... }`（注释中保留的是 `=0.21.0-pre.5`），直接引入会锁定未发布主干，不能作为 `0.22.1` 模型的稳定来源（[`Cargo.toml`](https://github.com/tracel-ai/burn-lm/blob/main/Cargo.toml#L27-L33)）。即便从中参考 Llama 结构，也主要是推理引擎（含 KV cache / 生成采样），不能当作已验证的 SFT 训练模型。
- 社区实现均非官方且规模/成熟度有限，多数面向推理或旧 Burn API：例如 `Gadersd/llama2-burn`（277 stars，最后 push 2024-04，已跨过多轮破坏性 API 重构）、`holg/qwen3-burn`（3 stars，2026-02 push）、`eidola-ai/qwen3-burn`（6 stars，2026-07 push）、`9prodhi/qwen3-burn-amp`（0 stars，自述为 Qwen3 + bf16 mixed-precision training + batch-safe CUDA Linear，2026-06 push）（来源：GitHub 仓库搜索 API，链接见各仓库 `https://github.com/<owner>/<repo>`）。这些只能作为参考代码，不能视为 Burn 已具备开箱即用的 Qwen/Llama SFT 模型能力。

### 1.2 自写 Qwen/Llama 模型可用的积木与三个已知"坑"

可以用 `#[derive(Module)]` 组合以下积木自写 Decoder Layer（模型张量类型不携带 `B: Backend` 泛型，在 CPU/Flex 上写测试再跑 CUDA 同一份代码）：

- `Linear`（[`linear.rs`](https://github.com/tracel-ai/burn/blob/v0.22.1/crates/burn-nn/src/modules/linear.rs#L51)）、`RmsNorm`（[`rms.rs`](https://github.com/tracel-ai/burn/blob/v0.22.1/crates/burn-nn/src/modules/norm/rms.rs#L56)）、`Embedding`、Dropout、SwiGLU（用 `silu(x1) * x2` 组合）。
- 注意力：`burn::tensor::module::attention(q, k, v, mask, attn_bias, AttentionModuleOptions { scale, softcap, is_causal })`（[`module.rs`](https://github.com/tracel-ai/burn/blob/v0.22.1/crates/burn-tensor/src/tensor/module.rs#L795-L831)、[`ops.rs`](https://github.com/tracel-ai/burn/blob/v0.22.1/crates/burn-std/src/ops.rs#L609-L622)）。
  - `is_causal: true` 文档明确说明可让后端走优化路径（例如 flash attention causal 模式）；CubeCL 有独立 fused attention 实现并在 autotune 下选择 `FlashBlackboxAccelerated` / `FlashUnit` / `Fallback`（[`kernel/attention/base.rs`](https://github.com/tracel-ai/burn/blob/v0.22.1/crates/burn-cubecl/src/kernel/attention/base.rs)）。
  - autodiff 测试覆盖了 `is_causal`、`mask`、`softcap`、`scale` 组合的梯度与组合算子一致性（[`tests/autodiff/attention.rs`](https://github.com/tracel-ai/burn/blob/v0.22.1/crates/burn-backend-tests/tests/autodiff/attention.rs)）。
  - **注意点**：
    1. `attention()` 文档明确写 "does not support dropout"（SFT 若设 `attention_dropout=0.0` 则不受影响；Qwen2.5/Llama-3 默认 attention dropout 为 0）。
    2. `MultiHeadAttention`（`mha.rs`）是标准 encoder 式多头注意力（单一 `n_heads`），不是 GQA 设计；用底层 `attention()` 自写 GQA block 更直接。
    3. `attention()` 的 doc 把 `key`/`value` 的 shape 写为 `[batch_size, num_heads, seq_len_k, head_dim]`（[`module.rs`](https://github.com/tracel-ai/burn/blob/v0.22.1/crates/burn-tensor/src/tensor/module.rs#L799-L800)）。对 Qwen/Llama 常见的 GQA（`num_kv_heads < num_heads`），底层 `cubek` flash kernel 是否原生支持 KV 头广播、还是必须先对 K/V 做 `repeat`/expand 到 `num_heads`，**必须在原型中验证**（手动 repeat KV 头会增加显存与带宽，也会改变 flash kernel 的分块效率）。

三个必须处理的移植坑：

1. **`Linear.weight` 布局默认是 `[d_input, d_output]`，而 HF safetensors 是 `[d_output, d_input]`。**
   来源：`LinearConfig` 默认 `LinearLayout::Row`，`shape = [d_input, d_output]`（[`linear.rs#L34-L62`](https://github.com/tracel-ai/burn/blob/v0.22.1/crates/burn-nn/src/modules/linear.rs#L34-L62)）。好消息是官方提供了 `PyTorchToBurnAdapter` / `BurnToPyTorchAdapter`，专门做双向 `Linear.weight` 2D 转置以及归一化参数 `weight`↔`gamma` 重命名（含 `RmsNorm`）：[`adapter.rs#L444-L486`](https://github.com/tracel-ai/burn/blob/v0.22.1/crates/burn-store/src/adapter.rs#L444-L486)、[`adapter.rs#L536-L557`](https://github.com/tracel-ai/burn/blob/v0.22.1/crates/burn-store/src/adapter.rs#L536-L557)。官方示例就是这样加载 safetensors 的（[`examples/import-model-weights/src/bin/safetensors.rs`](https://github.com/tracel-ai/burn/blob/v0.22.1/examples/import-model-weights/src/bin/safetensors.rs)）。
   注意该 adapter 只匹配容器类型 `Struct:Linear` 的 `weight` 和 `RmsNorm` 等的 `gamma/beta`；像 Llama-3 的 QKV 打包权重（如果自写模型用拆分 `q_proj/k_proj/v_proj` 三个 `Linear` 就没问题）、`gate_proj/up_proj` 或 Embedding/lm_head 重名映射仍需 `KeyRemapper`（见 2.1）。另外 Qwen 部分模型 `q_proj/k_proj/v_proj` 带 bias（`qkv_bias`），而 Llama 不带，需要 config 开关。
2. **Burn 内置 `RotaryEncoding` 是相邻配对（interleaved / GPT-J 式）旋转，不是 HF Llama/Qwen 的 `rotate_half`（half-split）约定。**
   源码证据：`RotaryEncoding::apply` 把输入 reshape 成 `[..., seq_len, d_model / 2, 2]`，用 `[[cos, -sin], [sin, cos]]` 矩阵对相邻两个元素做旋转，再乘交错排布的 `freq_complex`（[`rope_encoding.rs#L164-L196`](https://github.com/tracel-ai/burn/blob/v0.22.1/crates/burn-nn/src/modules/rope_encoding.rs#L164-L196)、[`#L254-L270`](https://github.com/tracel-ai/burn/blob/v0.22.1/crates/burn-nn/src/modules/rope_encoding.rs#L254-L270)）。
   而 HF Llama/Qwen 把向量前半与后半配对（`rotate_half(x) = cat(-x2, x1)`）。若直接用 `RotaryEncoding` 加载 HF Qwen/Llama 的 `q_proj`/`k_proj` 权重而不做行置换，**张量形状完全正确、训练 loss 也会下降，但模型算错**。两个解法：
   - 在自写模型里用基础张量算子（`slice`/`cat`/`cos`/`sin` 或拆半乘法）直接实现 HF `rotate_half` 式 RoPE（推荐，显式可控，支持 `rope_theta` 与 Llama-3 rope scaling）；
   - 或在加载时按 `permute` 置换 q/k 投影权重行以适配 `RotaryEncoding`（容易在 `materialize`/导出回 HF 时漏掉逆置换，风险更高）。
   官方自己也有类似教训：issue [#6752](https://github.com/tracel-ai/burn/issues/6752)（OPEN）专门抱怨目前 Burn 缺少模型移植的参考前向数值对齐 fixture（他们曾因 RoPE 频率表 32 vs 16 的频率错误导致前向数值错但训练 loss 正常下降），并且指出缺少 `max/mean delta` 结构化误差报告和 TF32/autocast 容差指导。
3. **`RmsNorm` 参数名是 `gamma` 不是 `weight`。**
   来源：[`rms.rs#L56-L59`](https://github.com/tracel-ai/burn/blob/v0.22.1/crates/burn-nn/src/modules/norm/rms.rs#L56-L59) `pub gamma: Param<Tensor<1>>`。`PyTorchToBurnAdapter`/`BurnToPyTorchAdapter` 会把 `RmsNorm` 的 `gamma` 映射为 `weight`（反向亦然），并通过 `get_alternative_param_name` 在加载时匹配 `weight`（`applier.rs` 会调用 `adapter.get_alternative_param_name`，见 [`applier.rs#L236`](https://github.com/tracel-ai/burn/blob/v0.22.1/crates/burn-store/src/applier.rs#L236)）。仍需用 `load_from` 返回的 `ApplyResult` 严格检查未匹配/多余键，避免漏加载静默走初始化值（尤其 LoRA reparam 参数或非标准模块包装时）。

---

## 2. Safetensors 与 HF/PEFT 产物兼容

### 2.1 已有能力

- `burn-store` 的 `SafetensorsStore` 基于官方 `safetensors` crate（0.8.0），同时支持读和写：[`store.rs`](https://github.com/tracel-ai/burn/blob/v0.22.1/crates/burn-store/src/safetensors/store.rs)。
  - 保存是原子的：先写 scratch 临时文件再 rename 进目标路径，避免半写文件截断已有 checkpoint（[`store.rs` 文档注释与 `from_file`](https://github.com/tracel-ai/burn/blob/v0.22.1/crates/burn-store/src/safetensors/store.rs#L119-L145)）。默认拒绝覆盖已存在文件，需显式 `.overwrite(true)`。
  - 支持 `BF16`、`F16`、`F32` 等 dtype 双向映射（[`store.rs#L1126-L1151`](https://github.com/tracel-ai/burn/blob/v0.22.1/crates/burn-store/src/safetensors/store.rs#L1126-L1151)），以及 `FloatCastAdapter`/`HalfPrecisionAdapter`。
  - 支持 `PathFilter`（正则/全路径/predicate）与 `KeyRemapper`（正则重命名）。保存时处理顺序是：**先 `to_adapter` 转换 -> 再 `filter` 过滤 -> 再 `KeyRemapper` 重命名 -> 最后写 metadata**（[`collect_from` 实现](https://github.com/tracel-ai/burn/blob/v0.22.1/crates/burn-store/src/safetensors/store.rs#L674-L705)）。因此 filter 匹配的是 Burn 侧模型路径，remapper 再转成 HF 键名。
  - 使用接口统一为 `model.load_from(&mut store)` / `model.save_into(&mut store)`（`ModuleSnapshot` trait，[`traits.rs`](https://github.com/tracel-ai/burn/blob/v0.22.1/crates/burn-store/src/traits.rs#L166-L186)），Cargo feature 为 `store`（`std` 下含 SafeTensors；无 `std` 时可用 `safetensors` feature）。

### 2.2 缺口与需自研部分

1. **不支持 Hugging Face 分片 safetensors（`model.safetensors.index.json`）自动加载。**
   在 `v0.22.1` 全仓源码中检索 `index.json`/`sharded`/`weight_map`，`burn-store` 无任何分片索引实现；`SafetensorsStore::from_file` 只打开单个 `.safetensors` 文件。真实 HF Qwen2.5/Qwen3/Llama-3 模型（非 0.5B 级）通常都是多文件分片。
   -> **Zerus 需自研**：读取 `model.safetensors.index.json` 的 `weight_map`，按 shard 分组（或直接遍历 shard 文件列表），对每个 shard 建一个带同一套 `KeyRemapper` + `PyTorchToBurnAdapter` 且开启 `.allow_partial(true)`（`SafetensorsStore` 默认 `allow_partial: false`，分片只含模型部分键，不开会报校验错误）的 `SafetensorsStore` 依次 `load_from`，并由 Zerus 自己汇总各 shard 实际命中的键集合对照模型应有参数清单做严格缺失/多余键校验，或者直接用 `safetensors` crate mmap 读张量转成 Burn `Tensor` 拼装模型记录。
2. **PEFT 兼容 LoRA adapter 导出不能直接开箱用，需自定义转换。**
   - Burn 内置 `Lora`（`model.apply_lora(Lora::new(rank, alpha))`）会把所有 2-D 权重冻结、给匹配 `ParamGroup` 的权重挂 `LoraAdapter`（[`lora.rs#L41-L120`](https://github.com/tracel-ai/burn/blob/v0.22.1/crates/burn-core/src/module/lora.rs#L41-L120)、[`apply_lora` 文档](https://github.com/tracel-ai/burn/blob/v0.22.1/crates/burn-core/src/module/base.rs#L460-L475)）。注意默认 `Lora` 会给**所有** 2D 参数（包括 Embedding? Embedding 是 2D `Param<Tensor<2>>`！Llama 的 `embed_tokens` 和 `lm_head` 若用 `Embedding`/`Linear` 需注意：`apply_lora` 内部判断 `D != 2` 跳过，因此 `Embedding.weight`（2D）也会匹配 `D == 2` 分支！必须用 `set_param_group` 把目标限制在 `q_proj/k_proj/v_proj/o_proj/gate_proj/up_proj/down_proj` 的路径谓词内，不能依赖 `Lora::new` 默认 `ParamGroup::all()`）。
     -> 复查源码确认：`lora.rs` 中先判断 `if D != 2 { return (param.set_require_grad(false), None); }`，随后 `if self.param_group.matches(&id, Some(path))` 才挂 adapter（[`lora.rs#L91-L120`](https://github.com/tracel-ai/burn/blob/v0.22.1/crates/burn-core/src/module/lora.rs#L91-L120)）。所以 `ParamGroup` 目标路径白名单是必须的，否则 2D 的 embedding 矩阵会被错误挂上 LoRA。
   - 因子形状与 PEFT 不同：Burn `LoraAdapter` 的 `a` 是 `[d_in, rank]`，`b` 是 `[rank, d_out]`，计算 `base + scale * (a @ b)`（[`param/lora.rs#L15-L50`](https://github.com/tracel-ai/burn/blob/v0.22.1/crates/burn-core/src/module/param/lora.rs#L15-L50)）。PEFT 约定是 `lora_A.weight` 形状 `[rank, d_in]`、`lora_B.weight` 形状 `[d_out, rank]`。
   - 在记录/模型遍历中的路径：reparameterization 作为子模块进入，模块名为 `LoraAdapter::NAME = "lora"`，遍历器会 `enter_module("lora", "Reparameterization")`（[`reparameterization.rs` 的 `NAME`](https://github.com/tracel-ai/burn/blob/v0.22.1/crates/burn-core/src/module/param/reparameterization.rs)、[`param/tensor.rs#L171`](https://github.com/tracel-ai/burn/blob/v0.22.1/crates/burn-core/src/module/param/tensor.rs#L171)），即路径段形如 `<module>.weight.lora.a`、`<module>.weight.lora.b`（具体完整字符串在原型中用 `into_record()` 打印核对一次即可）。
   - 另外，`LoraAdapter` 的内部参数容器类型是 `Struct:LoraAdapter`，因此内置 `BurnToPyTorchAdapter` 不会识别它为 `Linear` 去转置。
   - 结论：导出 `adapter_model.safetensors` 需要一个**自定义 `ModuleAdapter`**（针对 `ctx` 或参数名匹配 `lora.a`/`lora.b`，对 `a` 做 transpose 成 `[r, in]`、对 `b` 做 transpose 成 `[out, r]`，并设好目标 key），配合：
     - `.filter(PathFilter...)`（或 `with_regex`）只保留 `\.lora\.(a|b)$`（在 remap 前过滤）；
     - `.with_to_adapter(...)` + `KeyRemapper`（把 `layers.0....weight.lora.a` 映射为 PEFT 键，如 `base_model.model.model.layers.0....lora_A.weight`，前缀取决于自写模型的顶层字段结构）；
     - metadata 把默认的 `format: "safetensors"` 改成 PEFT 兼容的 `"pt"`（`SafetensorsStore::default_metadata()` 默认写入 `producer=burn`、`format=safetensors`，见 [`store.rs#L99-L108`](https://github.com/tracel-ai/burn/blob/v0.22.1/crates/burn-store/src/safetensors/store.rs#L99-L108)，可用 `.metadata("format", "pt")` 覆盖）；
     - 自行写 `adapter_config.json`（`peft_type: "LORA"`、`task_type: "CAUSAL_LM"`、`r`、`lora_alpha`、`lora_dropout`、`target_modules`、`base_model_name_or_path`、`bias: "none"` 等）。
3. **合并权重导出已有官方机制，但需验证键名往返。**
   - `Module::materialize()` 把 reparameterization 折叠进基础权重并移除 adapter（文档明确写 "To prepare merged inference weights, use `model.valid().materialize()`"，[`module/base.rs#L397-L414`](https://github.com/tracel-ai/burn/blob/v0.22.1/crates/burn-core/src/module/base.rs#L397-L414)），且有 `materialize_lora_matches_base_plus_delta` 测试（[`lora.rs#L252`](https://github.com/tracel-ai/burn/blob/v0.22.1/crates/burn-core/src/module/lora.rs#L252)）。文档同时提醒 materialize 保留 base 参数 ID 与布局映射，且 `valid()` 切到验证态（不影响 LoRA 合并结果）。
   - 导出 HF 合并模型用 `model.valid().materialize().save_into(&mut SafetensorsStore::from_file(out).with_to_adapter(BurnToPyTorchAdapter).remap(...).overwrite(true))`，并自行复制/写回 HF `config.json`（以及 tokenizer 文件）。需要原型实测 `materialize` 后的键名与 HF 完全一致（特别是 embedding/lm_head 权重是否 tied、RoPE 是否有持久 buffer 参数被错误导出——HF safetensors 一般不含旋转位置 embedding 缓存，自写 RoPE 若把 cos/sin 存成 `Param`/`Constant` 需避免导出为模型权重，自写时应把频率缓存字段标为非参数跳过字段 `#[module(skip)]`（Burn `Module` derive 对非参数运行时状态字段的官方标注方式，见 [`module/base.rs#L160`](https://github.com/tracel-ai/burn/blob/v0.22.1/crates/burn-core/src/module/base.rs#L160)）。

---

## 3. Autodiff 与激活重计算（显存控制）

- Autodiff 是运行时装饰器：`device.autodiff()` 使新创建的张量携带 autodiff 上下文，模型参数无需改类型（[`burn.dev/docs` 首页](https://burn.dev/docs/burn/) 与 [`autodiff.md`](https://github.com/tracel-ai/burn/blob/v0.22.1/burn-book/src/building-blocks/autodiff.md)）。
  - 与 PyTorch 的差异：Burn 的 backward **消耗** 计算图（一次 forward 对应一次 backward，多步要重新 forward；参数叶子可复用），`detach()` 开新 lineage，`is_require_grad` / `set_require_grad(bool)` / `Module::freeze` / `freeze_group` / `unfreeze_group` 控制参数训练状态（[`module/base.rs`](https://github.com/tracel-ai/burn/blob/v0.22.1/crates/burn-core/src/module/base.rs#L208-L218)、[`autodiff.md`](https://github.com/tracel-ai/burn/blob/v0.22.1/burn-book/src/building-blocks/autodiff.md)）。
  - LoRA 场景下 `Lora::apply` 会把 base `set_require_grad(false)`，梯度只挂在 `a`、`b` 上（[`param/lora.rs` 测试与 `lora.rs` 测试](https://github.com/tracel-ai/burn/blob/v0.22.1/crates/burn-core/src/module/lora.rs#L530-L542)）。
- **梯度检查点（activation checkpointing）能力与 PyTorch 的直觉不同**：
  - 公开枚举 `GradientCheckpointingStrategy` 在 `0.22.1` 只有两个变体：`Balanced`（在反向传播期间重算部分激活以减少峰值显存）和 `Disabled`（默认，`#[default]`）（[`burn-dispatch/src/device.rs#L201-L206`](https://github.com/tracel-ai/burn/blob/v0.22.1/crates/burn-dispatch/src/device.rs#L201-L206)）。
  - 开启方式是 `device.autodiff()` 后设置 `with_gradient_checkpointing_strategy(GradientCheckpointingStrategy::Balanced)`（张量 API 在 [`autodiff.rs#L264`](https://github.com/tracel-ai/burn/blob/v0.22.1/crates/burn-tensor/src/tensor/api/autodiff.rs#L264)，设备级同名方法在 `device.rs`），或者对张量单独设置。
  - 它底层是 Burn 自己的 **算子级自动重计算策略**（`BalancedCheckpointing` 根据算子 compute-bound / memory-bound 属性决定备份父张量还是重计算父张量，配合 `RetroForward` 逆向重算，见 [`checkpoint/strategy.rs`](https://github.com/tracel-ai/burn/blob/v0.22.1/crates/burn-autodiff/src/checkpoint/strategy.rs#L60-L90)），**不是 PyTorch `torch.utils.checkpoint.checkpoint(block)` 那种显式按 Transformer block 边界切分的 API**。
  - 官方 Book 警告：两个携带不同 checkpoint 策略的张量做运算会 panic；`to_device()` 保留源张量的策略（[`autodiff.md`](https://github.com/tracel-ai/burn/blob/v0.22.1/burn-book/src/building-blocks/autodiff.md) "Difference with PyTorch" / checkpointing 段落）。
  - 另外 Burn autodiff 本身有按节点 checkpoint 的内部机制，但没有现成的 `checkpoint(transformer_block)` 公开包装函数（全仓 `pub fn checkpoint` 未找到 tensor/module 层公开接口）。
  -> **风险/待验证**：对 LLM Full SFT，仅靠 `Balanced` 能省多少峰值激活显存、与 fusion/fused attention 组合是否稳定，必须在 CUDA 上实测。若需要精确的 per-layer checkpoint 语义，Zerus 可能要自定义训练循环里分块手动 forward+backward（但自定义 block 边界手动重算在 Burn 的 tape 模型下并不直接等于 PyTorch checkpoint，需要专门设计）。

---

## 4. Optimizer、LR Scheduler、Loss 与混合精度

### 4.1 Optimizer 与参数分组（已有能力较完整）

- `burn-optim` 有 `Adam`、`AdamW`、`SGD`、`Adafactor`、`RMSprop`、`Lion`、`Lamb` 等（[`crates/burn-optim/src/optim/`](https://github.com/tracel-ai/burn/tree/v0.22.1/crates/burn-optim/src/optim)）。
- 训练用的是非泛型、类型擦除的 `ModuleOptimizer`（[`module_optimizer.rs#L59`](https://github.com/tracel-ai/burn/blob/v0.22.1/crates/burn-optim/src/optim/module/module_optimizer.rs#L59)）：
  - `with_group(group: ParamGroup, optim, grad_clipping)` 支持对不同参数组用不同优化器/超参（例如 Full SFT 的 weight decay 分组、no-decay 的 norm/bias 分组；或 LoRA 单独一组）。`ParamGroup` 支持按 `ParamId` 集合或路径（`from_paths`、`from_predicate`）匹配（[`module_optimizer.rs` 测试与 API](https://github.com/tracel-ai/burn/blob/v0.22.1/crates/burn-optim/src/optim/module/module_optimizer.rs#L132-L160)）。
  - 梯度裁剪：0.22.1 用 `.with_grad_clipping(GradientClipping)`（[`module_optimizer.rs#L107`](https://github.com/tracel-ai/burn/blob/v0.22.1/crates/burn-optim/src/optim/module/module_optimizer.rs#L107)）；注意 pre.4 有 breaking change：把 clipping 从各 optimizer config 移到 `ModuleOptimizer`（[#6717](https://github.com/tracel-ai/burn/pull/6717)，pre.4 release notes）。
  - 只更新有梯度的参数：`ModuleOptimizerMapper::map_float` 里 `if let Some((grad, device)) = grad` 才执行 step（[`module_optimizer.rs#L418-L425`](https://github.com/tracel-ai/burn/blob/v0.22.1/crates/burn-optim/src/optim/module/module_optimizer.rs#L418-L425)），冻结参数不会产生 `grad`，自然跳过更新与 weight decay。
  - `to_record() -> OptimizerRecord` / `load_record(OptimizerRecord)` 支持 burnpack 序列化与恢复，测试覆盖了 Adam 状态往返和按 group 路由（[`module_optimizer.rs#L199-L330`](https://github.com/tracel-ai/burn/blob/v0.22.1/crates/burn-optim/src/optim/module/module_optimizer.rs#L199-L330)）。

### 4.2 LR Scheduler

- 内置 `CosineAnnealingLrSchedulerConfig`、`LinearLrSchedulerConfig`、`ComposedLrSchedulerConfig`（可串接 `.linear(...)`、`.cosine(...)`、`.constant(...)` 等）、`SequentialLrScheduler`、`Exponential`、`Noam`、`Step`（[`lr_scheduler/composed.rs`](https://github.com/tracel-ai/burn/blob/v0.22.1/crates/burn-optim/src/lr_scheduler/composed.rs#L57-L106)、[`lr_scheduler/linear.rs`](https://github.com/tracel-ai/burn/blob/v0.22.1/crates/burn-optim/src/lr_scheduler/linear.rs#L11-L40)）。
- Linear warmup + cosine decay 可用 `ComposedLrSchedulerConfig` 组合（线性从 base LR 到峰值 LR，再 cosine 到最终 LR），或 `.with_custom_scheduler(...)` 挂自定义实现；`Learner` 用 `ModuleLrScheduler` 驱动 `lr_from_param(id, path)` 并支持 `to_record`/`load_record`（`LrSchedulerRecord`）。注意 `burn-train` 中 `lr_step()` 在 optimizer step 前推进（`ddp/epoch.rs` 中顺序为 `learner.lr_step(); learner.optimizer_step(...)`，自定义循环需注意第 0 步起始 LR 的约定与 PyTorch LambdaLR 对齐，这是与 PyTorch loss 曲线对齐的常见 1-step 偏差来源）。

### 4.3 梯度累积与 Loss（对 SFT 有具体坑）

- `GradientsAccumulator`（[`optim/grad_accum.rs#L62`](https://github.com/tracel-ai/burn/blob/v0.22.1/crates/burn-optim/src/optim/grad_accum.rs#L62)）只做 `grad.add(new)` **累加求和**，不除以累积步数；`ddp/epoch.rs` 里累积窗口满后直接 `accumulator.grads()` -> `optimizer_step(grads)`，也没有自动缩放（[`ddp/epoch.rs#L115-L130`](https://github.com/tracel-ai/burn/blob/v0.22.1/crates/burn-train/src/learner/supervised/strategies/ddp/epoch.rs#L115-L130)）。
  -> 自定义训练循环必须自己处理 `loss / accum_steps`（或按有效 token 总数加权缩放），否则等效学习率放大了 `accum_steps` 倍。
- `CrossEntropyLoss` 在 `0.22.1` 没有 `ignore_index`：
  - `ignore_index` 是 `v0.23.0-pre.4` 才加入的（release notes `feat(nn)!: add ignore_index to CrossEntropyLoss (#6495)`，且是 breaking：所有结构体字面量都要补 `ignore_index: None`）。在 pre.4 的 [`cross_entropy.rs`](https://github.com/tracel-ai/burn/blob/v0.23.0-pre.4/crates/burn-nn/src/loss/cross_entropy.rs) 中可查；而 0.22.1 的配置只有 `pad_tokens: Option<Vec<usize>>`、`weights`、`smoothing`、`logits`（[`cross_entropy.rs#L17-L44`](https://github.com/tracel-ai/burn/blob/v0.22.1/crates/burn-nn/src/loss/cross_entropy.rs#L17-L44)）。
  - `forward_default` 先 `log_softmax(logits, 1).gather(1, target_indices)`，然后才用 `padding_mask` 把 `pad_tokens` 对应位置的 loss 置 0 并按非 mask 个数求均值（[`cross_entropy.rs#L171-L241`](https://github.com/tracel-ai/burn/blob/v0.22.1/crates/burn-nn/src/loss/cross_entropy.rs#L171-L241)）。
  - 后果：
    1. 不能把 `-100` 直接塞进 targets（gather 索引越界/非法）；必须把 prompt/padding 的 label 改写成**合法词表内索引**，再放进 `pad_tokens` 忽略。若用真实 `pad_token_id` 当哨兵，模型就无法把 `pad_token_id` 本身作为监督目标学习（例如若 EOS==PAD 或 pad token 在目标里出现，会被一起屏蔽）。全被 mask 的 batch 会返回 NaN（官方注释明示），梯度累积遇到全 mask micro-batch 需要跳过。
    2. SFT 通常跨 micro-batch 按有效 token 数加权平均；内置 `forward` 只返回单个 batch 的均值标量 `Tensor<1>`。更稳妥的做法是 Zerus 自写一个 10-20 行的 masked token-level cross entropy（`log_softmax` -> `gather` 合法化后的 targets -> `mask_fill` -> `sum / valid_token_count`），既规避 sentinel 冲突又精确控制 token 归一化。

### 4.4 混合精度（AMP）与数值精度策略——Phase 1 重大缺口

- Burn 有 BF16/F16 dtype 和显式 `.cast(DType::BF16)`，**但没有自动混合精度（autocast）训练集成**。官方 issue [#5696](https://github.com/tracel-ai/burn/issues/5696) `train: automatic mixed precision (BF16 autocast, FP16 grad scaling)` 截至研究日仍为 **OPEN**（创建于 2026-09-16，最后更新 2026-09-24；正文给出的是分期实现提案，BF16 autocast 是第一步，FP16 动态梯度缩放更靠后）。
- 该 issue 正文也确认："Burn already provides low-precision dtypes, explicit differentiable casts, and checkpoint dtype conversion... The proposed feature adds automatic runtime precision selection and training-loop integration... Keep numerically sensitive computation, model parameters, and optimizer state in FP32." 也就是说，目前要保持 FP32 主权重 + FP32 Adam 动量，同时让 matmul 在 BF16 下算，**只能自己手动在模型代码里 cast 激活/权重**，否则把 `Linear` 参数本身转成 BF16 就是纯 BF16 训练：
  - 纯 BF16 参数下，`0.22.1` 的 Adam 一阶/二阶动量直接由 `grad` 派生（`moment_1 = grad.clone().mul_scalar(...)`，见 [`adam.rs#L178-L185`](https://github.com/tracel-ai/burn/blob/v0.22.1/crates/burn-optim/src/optim/adam.rs#L178-L185)），因此动量和参数更新都跑在 BF16 上（没有 FP32 master weights）。对 1e-5~2e-4 量级的 SFT 学习率，纯 BF16 参数更新有舍入停滞风险，必须原型验证收敛曲线。
  - `v0.23.0-pre.4` 新增了可配置优化器状态/更新精度：`ModuleOptimizer::with_precision(config.build(), OptimizerPrecision::new(FloatDType::F32))`（release notes `feat(optim)!: support configurable precision for optimizer updates and state (#6619)`；另 `Adafactor` 默认改为输入 dtype）。这为"BF16 模型权重 + FP32 优化器状态"提供了官方选项，但 **autocast 前向本身在 pre.4 依然不存在**，仍需手动 cast 或自定义 BF16 输入、FP32 权重的 `Linear` 前向封装。
  - FP16 训练没有内置 `GradScaler`（loss scaling、overflow 跳步检测、跨 rank 同步 skip），若用 FP16 需要自研；BF16（免动态 loss scale）是更现实的原型起点，但仍需处理数值敏感算子（softmax/norm/rope/loss）的精度策略。

---

## 5. CUDA 后端

- 接入方式：`burn` 开启 `cuda` feature（[`crates/burn/Cargo.toml#L135`](https://github.com/tracel-ai/burn/blob/v0.22.1/crates/burn/Cargo.toml#L135)），运行时用 `Device::cuda(index)` 创建设备，无需在模型类型上写 `Cuda` 泛型。
- `burn-cuda` 实质是 `burn-cubecl`（`Cube` 后端）+ `cubecl` 的 `cuda` feature（[`burn-cuda/Cargo.toml`](https://github.com/tracel-ai/burn/blob/v0.22.1/crates/burn-cuda/Cargo.toml#L39)）。`burn-cuda/src/lib.rs` 文档说明：CUDA 驱动在运行时加载，编译时不需要 CUDA toolkit；`B::supports_dtype` 支持 `F32`、`Flex32`、`F16`、`BF16`（`F64` 不支持）（[`burn-cuda/src/lib.rs#L11`](https://github.com/tracel-ai/burn/blob/v0.22.1/crates/burn-cuda/src/lib.rs#L11)、[`#L44-L72`](https://github.com/tracel-ai/burn/blob/v0.22.1/crates/burn-cuda/src/lib.rs#L44-L72)）。
- **原生构建依赖（Linux CI/部署必须实测固化）**：
  1. LLVM 23.1 工具链：`cubecl-cuda` 依赖 `cubecl-llvm`（features `std`, `nvptx`），后者通过 `pliron-llvm`（`llvm-sys`）+ `tracel-llvm-bundler = "23.1.0-4"` 链接 bundled LLVM 23.1（`llvm-sys` 用 `no-llvm-linking` feature，由 bundler 接管链接，见 [CubeCL `Cargo.toml#L192-L199`](https://github.com/tracel-ai/cubecl/blob/v0.11.1/Cargo.toml#L192-L199) 与 [`cubecl-llvm/build.rs`](https://github.com/tracel-ai/cubecl/blob/v0.11.1/crates/cubecl-llvm/build.rs)）。`build.rs` 还会调用 `cc` crate 用 C++ 编译器编译 `bitcode.cpp`/`options.cpp` shim，因此构建机需要 C++ toolchain，并且 bundler 的 `llvm_path()` 可能需要从预编译产物下载/解压 LLVM（在无外网或受限代理环境下需要预置缓存——本研究环境实测直连 `github.com:443` 超时，需格外注意构建网络可达性）。
  2. `cudarc` 配置：`cubecl` workspace 给 `cudarc 0.19.6` 开了 `nvrtc`、`nccl`、`fallback-dynamic-loading`、`cuda-version-from-build-system`、`fallback-latest`（[`Cargo.toml#L203-L211`](https://github.com/tracel-ai/cubecl/blob/v0.11.1/Cargo.toml#L203-L211)）。`cubecl-cuda/build.rs` 直接读 `cudarc::driver::sys::CUDA_VERSION` 并据此设置 `cuda_12050`/`cuda_12080` cfg（[`build.rs`](https://github.com/tracel-ai/cubecl/blob/v0.11.1/crates/cubecl-cuda/build.rs)）。`cuda-version-from-build-system` 意味着构建期环境（nvcc/CUDA_HOME 版本探测）可能影响 cfg 编译分支，虽然驱动库是运行时动态加载，"编译不需要 CUDA toolkit"的注释与 `cuda-version-from-build-system` 的组合行为应在目标 Linux 机器上实测验证。
  3. NCCL 动态库：底层调用 `cudarc::nccl::result::*`，部署机需要可加载的 NCCL 共享库（以及兼容的 CUDA 驱动与 cuBLAS/nvrtc 等运行时组件；是否 link-time 需要 `libnccl.so` 取决于 cudarc 的 `fallback-dynamic-loading` 行为，建议原型在干净容器里验证链接与 `ldd`）。
- 性能与稳定性注意：
  - `burn-cuda` 默认 features 含 `fusion` 与 `autotune`（[`Cargo.toml`](https://github.com/tracel-ai/burn/blob/v0.22.1/crates/burn-cuda/Cargo.toml#L15-L19)）。CubeCL 首次执行新 shape 会 JIT 编译 kernel 并做 autotune，预热耗时和内存（autotune 候选本身可能触发显存峰值）需要计入吞吐与显存测试（可开启 `persistence` 缓存编译结果；0.23.0-pre.4 还有 environment tune 持久化）。
  - **`cuda-cpp` 下 BF16 matmul 已知静默错误（未修复）**：issue [#6234](https://github.com/tracel-ai/burn/issues/6234)（OPEN）在 `burn = 0.22.1` + `cubecl` `cuda-cpp` 下复现：BF16 matmul autotune 尝试 TMA candidate 触发 `Tile shape must be non-zero and <= 256` launch 失败，`Device::sync()` 仍返回 `Ok(())`，错误只在后续读取输出 buffer 时才暴露（"The bytes were never written"），且失败的 candidate 会污染输入 buffer 导致后续候选全部被 skip。评论给出的上游修复 PR：`tracel-ai/cubek#961` 与 `tracel-ai/cubecl#1935` 截至 2026-12-24 查询均为 **OPEN（未合并）**（通过 GitHub GraphQL 实时查询确认）。
    - 报告者同时确认：**默认 LLVM 编译路径不提供 TMA candidate，因此不触发该失败**。所以原型应明确关闭/不启用 `cuda-cpp`（保持默认 LLVM 路径），或关闭/限制 autotune 触发 TMA 的档位。
    - 同一评论给出的非正式对比（RTX 5070 Ti、单 shape）：部分 matmul shape 接近 cuBLAS（453-494µs vs 457µs），但 `[1200x1024]x[1024x248320]`（LLM vocab 投影的典型瘦高形状！）落后 cuBLAS 23%（8022µs vs 6528µs，原因是 tile 排布回退为 row-major 导致 RHS 反复流式读取）。这只是单一 issue 下的自报数据，但形状恰好是 `seq_batch x hidden @ hidden x vocab` 的 lm_head matmul，**LLM SFT 的 lm_head 大矩阵乘性能必须在与 PyTorch/cuBLAS 的基线对比中重点测**。
  - **训练显存持续增长报告（#5212，OPEN）**：issue [#5212](https://github.com/tracel-ai/burn/issues/5212) 报告默认训练 loop（CUDA 与 WGPU）训练 50M/80M 模型时 VRAM 从 4GB/5.6GB 持续涨到占满 OOM（基于 toy language model 仓库复现）。2026-10-02 有维护者猜是 reserved pool 不释放；2026-11-20 评论指向 `cubecl#1963`（"apply an allocation window to its stream at once"，该 PR 已于 2026-10-29 合并入 cubecl，来源：GitHub API 查询 `pullRequest(number: 1963)` `state: MERGED, mergedAt: 2026-10-29T13:27:48Z`）。但 issue #5212 本身至今 OPEN，没有确认修复的回复；且 0.22.1 Cargo.toml 要求 `cubecl = "0.11.1"`（若 Cargo.lock 锁在旧 patch 版本，可能不会自动带上 10-29 之后的修复）。原型必须锁死具体 `Cargo.lock` 的 cubecl patch 版本并长跑观测 `memory_pool_usage().bytes_in_use` 与 NVML `memory.used` 是否收敛。

---

## 6. NCCL 单机数据并行（DDP）

### 6.1 NCCL 底层是真实且直接的

- Burn 张量层的 `all_reduce`（`burn-cubecl/src/ops/distributed.rs#L17-L48`）调用 CubeCL `client.all_reduce`；CubeCL CUDA 驱动实现了 `CollectiveDriver`（[`cubecl-cuda/src/compute/communication.rs`](https://github.com/tracel-ai/cubecl/blob/v0.11.1/crates/cubecl-cuda/src/compute/communication.rs)）：
  - 直接调用 `cudarc::nccl::result::get_uniqueid()`（`ncclGetUniqueId`）、`comm_init_rank`（`ncclCommInitRank`）、`all_reduce`（`ncclAllReduce`），并使用**独立于计算流的专用 collective stream**（`CommStream` 注释："kept apart from the compute streams so a collective never blocks one"，[`collective.rs`](https://github.com/tracel-ai/cubecl/blob/v0.11.1/crates/cubecl-server/src/command/collective.rs#L24-L30)）。
  - `ReduceOperation::Sum` 映射 `ncclSum`，`ReduceOperation::Mean` 映射 **`ncclAvg`**（NCCL 原生均值归约，不需要调用方手动除 world size）；dtype 支持 `ncclFloat32`、`ncclFloat16`、`ncclBfloat16`、`ncclFloat8e4m3`、`ncclFloat8e5m2`、`ncclFloat64` 及常见整数类型（`nccl_dtype_count` 明确枚举，不支持的 dtype 返回错误）。
  - `CollectiveDriver` 底层还支持 `send`/`recv` 原语，但 Burn 公开的 `DistributedOps` trait 只暴露了 **`all_reduce`** 与 **`sync_collective`**（[`distributed/ops.rs#L116-L131`](https://github.com/tracel-ai/burn/blob/v0.22.1/crates/burn-backend/src/backend/distributed/ops.rs#L116-L131)，其中默认实现 `all_reduce` 甚至是 `unimplemented!()`，只有 CubeCL 实现了）。Book 也确认："The current CubeCL implementation supplies all-reduce on CUDA... The distributed tensor API currently centers on all-reduce"（[`burn-book/src/performance/distributed-computing.md`](https://github.com/tracel-ai/burn/blob/v0.22.1/burn-book/src/performance/distributed-computing.md#L15)）。
  - 也就是说，Zerus 若只需要梯度 all-reduce 数据并行，NCCL 通道是现成的；若未来需要 broadcast 初始权重、all-gather 权重做 sharded 保存，公开 tensor API 里没有现成入口（不过 `DistributedContext` 内部有 group 概念，需要看私有 API 或自己通过文件/NCCL 绕）。

### 6.2 Burn `DDP` 训练策略的模型与执行方式

- 开启方式（[`distributed-computing.md`](https://github.com/tracel-ai/burn/blob/v0.22.1/burn-book/src/performance/distributed-computing.md) 官方示例）：
  - `DistributedContext::init(devices, DistributedConfig { all_reduce_op: ReduceOperation::Mean })`（或 `ExecutionStrategy::ddp(devices, config)`，内部持有 `_context` 保活，drop 时关闭通信服务器）；
  - 在 `devices[0].autodiff()` 上初始化模型并构建 `Learner::new(model, optimizer, lr_scheduler)`；
  - `SupervisedTraining::new(...).with_training_strategy(strategy)` -> `.launch(learner)`。
- 进程/线程模型：**单机单进程、每卡一个 `std::thread::spawn` worker 线程**（`DdpWorker::start`，[`worker.rs#L56`](https://github.com/tracel-ai/burn/blob/v0.22.1/crates/burn-train/src/learner/supervised/strategies/ddp/worker.rs#L56)；`README.md` 也写明 "The DDP launches threads for each local device"）。这与 PyTorch 常用的多进程 `torchrun` 模型不同：
  - 共享进程地址空间，通信同步服务器（`DistributedSyncServer`）是进程内全局/类型注册表里的对象，梯度通过内存消息通道交给服务器按 `DistributedParamId`（即 `ParamId`）配对凑齐各 rank 后调用 `B::all_reduce`。
  - 模型副本同步：`DdpWorker` 调 `self.learner.fork(&self.device)` 和 `self.learner.grad_sharded()`。源码核实：
    - `Module::fork` 对已初始化参数是把原参数 `to_device(device)` 后 `detach` 并按原值恢复 `require_grad`（[`param/tensor.rs#L202-L224`](https://github.com/tracel-ai/burn/blob/v0.22.1/crates/burn-core/src/module/param/tensor.rs#L202-L224)），`map_to_device` 保留原 `ParamId`。因此只要主模型在 `devices[0]` 上先加载好预训练权重，再创建 learner 并启动 DDP，各 worker fork 出的模型副本**初始权重数值一致、`ParamId` 一致**（这点满足按 `ParamId` 做梯度配对的前提）。若模型在目标 device 上未初始化就 fork，文档说 lazy 参数会在目标 device 上初始化——所以务必先在主设备加载权重再 fork。
    - `grad_sharded()` 用 `ModuleSharder` 给所有浮点参数设置 `tensor.set_distributed(param.id)`（[`learner/sharder.rs`](https://github.com/tracel-ai/burn/blob/v0.22.1/crates/burn-train/src/learner/sharder.rs)），autodiff 反向时据此触发梯度同步。
  - 数据切分：`split_dataloader(dataloader_train, &self.devices)`（[`strategy.rs#L81`](https://github.com/tracel-ai/burn/blob/v0.22.1/crates/burn-train/src/learner/supervised/strategies/ddp/strategy.rs#L81)）切分训练 dataloader；验证集只交给主 worker（secondary worker 的 `dataloader_valid` 和 `checkpointer` 传的都是 `None`，见 [`strategy.rs#L120-L135`](https://github.com/tracel-ai/burn/blob/v0.22.1/crates/burn-train/src/learner/supervised/strategies/ddp/strategy.rs#L120-L135)）。
  - 梯度累积支持 `grad_accumulation: Option<usize>`，但在反向传播/同步的交互上（每个 micro-batch 都同步梯度还是只在窗口末尾同步）文档未承诺重叠通信与计算——按 `learner.train_step` 调用看是每个 micro-batch 都跑 backward 触发同步，梯度累积只省 optimizer step 不省通信。这点影响多卡吞吐扩展比，需要原型测。

### 6.3 关键稳定性风险：0.22.1 DDP 已知死锁（#6621）

- 官方 issue [#6621](https://github.com/tracel-ai/burn/issues/6621)（OPEN，创建于 2026-11-25）标题：`DDP deadlock in DistributedSyncServer::try_launch_sync + skipped epoch_barrier in DdpWorker::fit`。
  - 报告环境：2× NVIDIA Tesla T4、CUDA 13.0、**Burn `0.22.1` + CubeCL `0.11.4`**。现象：多卡 CUDA DDP（`ExecutionStrategy::ddp`）多 epoch 训练中后期死锁。
  - 三个成因（我们在 0.22.1 源码中逐一核实存在）：
    1. `DistributedSyncServer::try_launch_sync` 跨 step 竞态：只要 `all_reduce_ops_queue` 一空就释放先到齐的 rank 回调，在 `devices_registered == num_devices` 检查之前就递增 `devices_synced`，导致 rank i 提前进入 `t+1` 步注册后与 `t` 步迟到 rank 互相清掉状态（[`0.22.1 server.rs`](https://github.com/tracel-ai/burn/blob/v0.22.1/crates/burn-backend/src/backend/distributed/server.rs#L80-L97)）。
    2. 未配置 `early_stopping` 时不调用 `epoch_barrier.wait()`：0.22.1 `worker.rs` 明确写的是 `if self.components.early_stopping.is_some() { self.components.epoch_barrier.wait(); }`（[`worker.rs#L138-L142`](https://github.com/tracel-ai/burn/blob/v0.22.1/crates/burn-train/src/learner/supervised/strategies/ddp/worker.rs#L138-L142)）。没有 early stopping 时非主 worker 直接冲下一个 epoch，放大上述竞态。
    3. `cubecl-cuda` 默认 `CudaAllocator::Sync`（`cuMemAlloc`/`cuMemFree` 同步整个 CUDA context，包含 NCCL `comm_stream`）与 NCCL 的交互问题（报告者指出分配器同步导致流上的 collective 延迟/交错）。
- 上游修复状态（直接对比源码确认）：
  - PR [#6144](https://github.com/tracel-ai/burn/pull/6144)（`refactor(backend)!: DDP syncs gradients through the group all-reduce`，2026-10-22 合并，晚于 `v0.22.1` 发布 2 天）重写了 `server.rs`：`try_launch_sync` 改为 `let devices_missing = self.callbacks.len() < self.devices.len(); if devices_missing || !self.all_reduce_ops_queue.is_empty() { return; }`，等所有 device callback 都到齐后才统一 reset 并发送回调，并改为批量 `B::float_all_reduce(tensors, op)`。此代码在 `v0.23.0-pre.4` 与 `main` 均确认存在，不在 `v0.22.1`。
  - `v0.23.0-pre.4` 的 `ddp/worker.rs` 中 `epoch_barrier.wait()` 已在 epoch 前、train 后、finish_train 前后、stop 决策后等位置**无条件调用**（源码字符串检索确认，不再依赖 `early_stopping.is_some()`）。
  - 但 issue #6621 本身仍 OPEN（`timelineItems` 中无关联 closing PR），第 3 点（`CudaAllocator::Sync` 与 NCCL stream 交互）是否随 `allocation window` 修复（`cubecl#1963`）一并消除，没有维护者在 issue 内明确确认。**因此多卡 DDP 在 Burn 上不是"开箱稳定"，必须用目标卡型（A100/H100/4090 等）与 CUDA/驱动版本跑多 epoch + 梯度累积 + checkpoint 保存恢复的压力测试。**

---

## 7. 完整训练状态恢复（Checkpoint）

地图要求：Checkpoint 覆盖**模型、优化器、Scheduler、RNG 与数据位置**。

### 7.1 已有能力与可复用部分

1. 模型 + 优化器 + LR Scheduler 三类记录都有序列化能力：
   - 模型：`ModuleRecord`（burnpack `.bpk` 格式）。burnpack 在张量中持久化 `param_id`（`Collector` 里 `bridge::from_tensor(..., Some(param.id.val()))`，[`collector.rs#L140`](https://github.com/tracel-ai/burn/blob/v0.22.1/crates/burn-store/src/collector.rs#L140)），加载时 `Applier` 优先使用源 `ParamId` 恢复参数身份（[`applier.rs#L338-L348`](https://github.com/tracel-ai/burn/blob/v0.22.1/crates/burn-store/src/applier.rs#L338-L348) 及专门测试 `applier_preserves_param_id`）。
   - 优化器：`OptimizerRecord`（tensors + scalars + paths）。`ParamId` 在 Burn 是**每次 `ParamId::new()` 用随机数生成器 `gen_random()` 生成的随机 u64**（[`burn-std/src/id.rs#L9-L14`](https://github.com/tracel-ai/burn/blob/v0.22.1/crates/burn-std/src/id.rs#L9-L14)、[`#L51`](https://github.com/tracel-ai/burn/blob/v0.22.1/crates/burn-std/src/id.rs#L51)），并非确定性序号。因此优化器恢复**完全依赖模型恢复时把同一批 `ParamId` 带回新模型**：只要用 `ModuleRecord`（`.bpk`）`load_record` 恢复模型（或 `model.load_from(BurnpackStore)`），参数拿到旧 `ParamId`，`ModuleOptimizer::load_record` 里按旧 `ParamId` 存好的 `param_context` 就能在下一步 `map_float` 中通过 `self.states.remove_entry(&id)` 命中（[`module_optimizer.rs#L425`](https://github.com/tracel-ai/burn/blob/v0.22.1/crates/burn-optim/src/optim/module/module_optimizer.rs#L425)），接着优化器把 state tensor `to_device` 迁移到梯度所在设备（代码注释说明迁移发生在下一步 step，[`module_optimizer.rs#L239-L249`](https://github.com/tracel-ai/burn/blob/v0.22.1/crates/burn-optim/src/optim/module/module_optimizer.rs#L239-L249)）。
     - 反例/陷阱：如果模型是从 **safetensors** 恢复的，`SafetensorsStore` 不存 `param_id`（源码注释原话：`Safetensors carries no parameter identity, so param_id stays empty`，[`safetensors/store.rs#L1073`](https://github.com/tracel-ai/burn/blob/v0.22.1/crates/burn-store/src/safetensors/store.rs#L1073)），新模型参数会生成新的随机 `ParamId`。这时直接 `optim.load_record(...)` 会**静默失配**：`map_float` 里 `states.remove_entry(&id)` 找不到，当作新参数重新初始化 Adam 动量（`existing_dyn_state = None`），不会报错。`OptimizerRecord` 虽然额外存了 `paths`（路径字符串），但代码里只用 `paths` 恢复 group 路由（`optim_from_param(id, path)`），匹配 state 仍用 `ParamId`！所以完整恢复协议**必须以 `.bpk` 模型记录为锚**（或 Zerus 自己写按参数路径映射优化器状态的自定义 checkpoint 读写，不依赖内置 `ModuleOptimizer::load_record` 的 ParamId 对齐）。对于 LoRA，reparam 的 `a`/`b` 在 `param/tensor.rs` 中同样走 `map`/`visit`，burnpack 往返也会保留它们的 `ParamId`（但前提是恢复时 `apply_lora` 拓扑一致，之后用 `ModuleRecord` load）。
   - LR Scheduler：`LrSchedulerRecord`（`to_record`/`load_record`）。
2. 内置 `burn-train` Checkpointer 机制：
   - `with_default_checkpointers()` 创建 `model`、`optim`、`scheduler` 三个 `FileCheckpointer`（异步包装 `AsyncCheckpointer`），按 `model-{epoch}.bpk`、`optim-{epoch}.bpk`、`scheduler-{epoch}.bpk` 保存（[`file.rs`](https://github.com/tracel-ai/burn/blob/v0.22.1/crates/burn-train/src/checkpoint/file.rs#L30-L32)、[`base.rs#L133-L220`](https://github.com/tracel-ai/burn/blob/v0.22.1/crates/burn-train/src/learner/base.rs#L133-L220)）。
   - 保存内容由 `CheckpointingStrategy`（如 `LastN` / `Metric` / `Composed`）在 epoch 末决定；恢复入口是 `SupervisedTraining::checkpoint(epoch)`（[`paradigm.rs#L277-L280`](https://github.com/tracel-ai/burn/blob/v0.22.1/crates/burn-train/src/learner/supervised/paradigm.rs#L277-L280)、[`#L434-L438`](https://github.com/tracel-ai/burn/blob/v0.22.1/crates/burn-train/src/learner/supervised/paradigm.rs#L434-L438)），恢复后从 `starting_epoch` 进入 `TrainingLoop`。
   - 也可以只实现 `Checkpointer<ModuleRecord>` 等 trait（`.with_custom_checkpointers(...)`）或在自定义训练循环里直接调用 `record.save(path)` / `Record::load(path)`（`OptimizerRecord`、`LrSchedulerRecord` 自带 `.save(path)`/`.load(path)`，见 `checkpoint/base.rs` 中的 `Checkpoint` impl）。
   - 需要注意：
     - `AsyncCheckpointer` 异步写盘，三个文件独立写，若进程在 checkpoint 写入中途被 kill，三个 `.bpk` 可能不是同一时刻/同一步的完整组（恢复一致性要靠 Zerus 自己加 manifest/完成标记文件或 staging 目录原子 rename，类似 `SafetensorsStore` 的单文件原子写但提升到多文件组级别）。
     - pre.4 有一条修复 `fix(optim): restore checkpoint state on the update device`（[#6779](https://github.com/tracel-ai/burn/pull/6779)，列在 `v0.23.0-pre.4` release notes），说明 pre.4 之前的优化器恢复在"恢复到更新所在 device"上仍有特定场景 bug（例如多卡 fork 或默认设备不同步时的状态落点问题），0.22.1 上必须在目标多卡配置实测恢复后第一步的显存/设备与 loss 连续性。

### 7.2 RNG 与数据位置——必须 Zerus 自行扩展

1. **RNG 状态不可导出/恢复**：
   - Burn 只提供 `device.seed(seed: u64)`（[`burn-tensor/src/device.rs#L712`](https://github.com/tracel-ai/burn/blob/v0.22.1/crates/burn-tensor/src/device.rs#L712)），CubeCL/CUDA 实现是调用全局函数 `cubek::random::seed(seed)`（[`burn-cubecl/src/backend.rs#L113`](https://github.com/tracel-ai/burn/blob/v0.22.1/crates/burn-cubecl/src/backend.rs#L113)）。
   - `device.rs` 的 doc 明确写："Depending on the backend, the seed may be applied globally rather than scoped to this specific device." 在单进程多线程 DDP 下，`cubek::random::seed` 是进程级共享状态，多 worker 各自设不同 seed 存在互相覆盖的竞态风险。
   - Burn 没有任何导出/加载 CUDA RNG state（Philox offset/counter）的公开 API。
   - 后果：严格意义上的 **RNG bit-exact 完整恢复（特别是 Dropout 的随机 mask 序列）无法靠 Burn 现成 API 实现**。可行的 Zerus 侧缓解方案：
     - 方案 A：训练代码里避免使用隐式全局 RNG 的 `dropout` 模块，改用按 `(global_step, micro_batch, layer_idx, seed)` 显式生成伪随机 mask 的确定性 dropout（`Tensor::random` 用确定性种子序列或自行用 hash/counter 生成 uniform 张量），并把 `global_step`/`micro_batch` 存进 checkpoint。这样恢复后 RNG 序列由确定性计数器精确重放，还能绕开多线程全局 seed 竞态。
     - 方案 B：若验收只要求权重/优化器/LR 恢复且 loss 曲线平滑继续（不要求与前一条 run 逐 bit 相同），则在恢复时按 `(seed, epoch, global_step)` 派生种子 `device.seed(...)`，并在规格中明确 RNG 恢复的确定性等级。建议把这一点作为决策地图里明确的验收标准讨论项。

2. **数据位置只支持 epoch 级恢复，不支持 epoch 内游标自动恢复**：
   - `SupervisedTraining` / `FileCheckpointer` 的恢复单位是 `epoch: usize`，`TrainingLoop` 从 `starting_epoch` 开始重新建 dataloader 迭代器，没有保存/恢复已消费 batch 索引的接口。
   - `DataLoaderBuilder` 的 `shuffle(seed)` 使用 `StdRng::seed_from_u64`（[`dataloader/builder.rs#L62-L128`](https://github.com/tracel-ai/burn/blob/v0.22.1/crates/burn-core/src/data/dataloader/builder.rs#L62-L128)），`MultiThreadDataLoader` 保存 `RngSeed` 并在迭代开始时用它派生 shuffle 种子（[`multithread.rs#L103-L160`](https://github.com/tracel-ai/burn/blob/v0.22.1/crates/burn-core/src/data/dataloader/multithread.rs#L103-L160)）。同 seed 重建 dataloader 大概率可复现同一 epoch 的 shuffle 顺序（需在原型确认 `StdRng` 派生子 seed 的确定性与线程数无关），但要恢复到 epoch 内第 `k` 个 batch 仍需**确定性顺序遍历 + skip 前 k 个 batch**（或自写按 `(epoch, batch_idx)` 直接随机访问样本索引的 Sampler/Dataset 包装，不用 Burn 的流式 `MultiThreadDataLoader`）。
   - 对于 SFT 长样本 packing 或动态 batch（按 token 数分组 batch）场景，skip 成本可能高；建议 Zerus 自写**纯索引可寻址的确定性 SFT Sampler**（预先根据 `epoch`、`seed`、样本长度排序/分组算出第 `b` 个 batch 的样本 id 列表，O(1) 跳转到任意 batch），checkpoint 里存 `epoch`、`batch_idx`（或 `samples_seen`），恢复时直接定位。这也能天然解决多 rank DDP 下 `split_dataloader` 切分一致性（各 rank 用同一全局 sampler 输出按 rank 分片）。

---

## 8. 显存观测与训练可观测性（Loss、LR、Throughput、显存、Checkpoint 事件）

地图要求：结构化控制台日志 + JSONL 指标，覆盖 Loss、LR、Throughput、显存与 Checkpoint 事件。

### 8.1 显存观测——能力充足，建议直接读分配器 + NVML 双指标

Burn 提供两套互补机制：

1. **分配器视角（最精确、结构化、per-device）**：`Device` 公开方法
   - `device.memory_pool_usage() -> Option<MemoryPoolUsage>`（[`device.rs#L784`](https://github.com/tracel-ai/burn/blob/v0.22.1/crates/burn-tensor/src/device.rs#L784)），`MemoryPoolUsage` 字段为 `number_allocs`、`bytes_in_use`（活跃分配字节）、`bytes_padding`（padding 字节）、`bytes_reserved`（分配器预留池总字节）（[`memory_pools.rs`](https://github.com/tracel-ai/burn/blob/v0.22.1/crates/burn-backend/src/backend/memory_pools.rs#L29-L43)）。
   - `device.memory_pool_report() -> Option<Vec<SlicedPoolReport>>` 给出各 pool 的页数、峰值页数、最大单次分配（`pages_peak` 可用来算**峰值显存占用**）。
   - CubeCL/CUDA 后端已实现（`burn-cubecl/src/backend.rs#L286` 从 `device.client().memory_report(MemoryScope::Device).usage()` 取值，`#[test]` 中也可确认 `Backend` 委托链 autodiff/dispatch 都转发到 inner backend，[`burn-autodiff/src/backend.rs#L106`](https://github.com/tracel-ai/burn/blob/v0.22.1/crates/burn-autodiff/src/backend.rs#L106)）。因此在 `device.autodiff()` 上同样能调 `memory_pool_usage()`。
   - 价值：`bytes_in_use` 与 `bytes_reserved` 分开，可以直接区分"真实模型/激活/优化器占用上涨"和"分配器缓存预留（issue #5212 评论区怀疑的 reserved memory 不释放）"。
2. **NVML 硬件视角（全卡显存、SM 利用率、功耗）**：
   - `burn-train` 内置 `CudaMetric` 使用 `nvml-wrapper`（workspace `nvml-wrapper = "0.13.0"`），feature 开关为 `burn` 的 `metrics` -> `burn-train/sys-metrics`（[`crates/burn/Cargo.toml#L81-L82`](https://github.com/tracel-ai/burn/blob/v0.22.1/crates/burn/Cargo.toml#L81-L82)）。
   - `CudaMetric::compute` 遍历 `0..nvml.device_count()` 的所有 GPU，读取 `memory_info.used/total`、`utilization_rates.gpu`、`power_usage`，拼成一个字符串 `"Cuda"` metric（formatted 形如 `GPU #0 - Memory 12.3/80.0 Gb - Usage 95% - Power 310.2 W GPU #1 ...`，`raw_running` 是 `"0.15/0.95 0.15/0.95 "` 这种空格分隔字符串，见 [`metric/cuda.rs`](https://github.com/tracel-ai/burn/blob/v0.22.1/crates/burn-train/src/metric/cuda.rs#L54-L103)）。
   - `Nvml::init()` 失败会 warn 并降级输出 `"Unavailable"`，不会直接 panic（对 CPU/macOS 开发环境友好）。
   - 不足：`CudaMetric` 是给 TUI/进度条看的展示型 metric，输出非结构化拼接字符串且包含所有 NVML 卡（包含非训练进程的其他用户显存）。**建议 Zerus 不依赖 `CudaMetric` 做 JSONL，而是自己加 `nvml-wrapper` 依赖（或 `nvml` crate）按当前 rank 对应的 NVML index 读取 `memory_info.used`/`total` 与 `utilization_rates`，配合 `device.memory_pool_usage()` 写 JSONL。** 注意 NVML 的 device index 与 CUDA runtime 的 `cuda(0)` 顺序默认一致（除非设置了 `CUDA_VISIBLE_DEVICES` 重映射，若设置则需要用 `nvml.device_by_index` 按 PCI bus id 或 UUID 对应到当前 CUDA device——原型中值得写 5 行核对代码）。

### 8.2 指标与日志管道

- 如果用 `burn-train` 的 `Learner`/`SupervisedTraining`：
  - 内置 metrics 有 `LossMetric`、`PerplexityMetric`、`LearningRateMetric`、`AccuracyMetric`、`IterationMetric`、`CudaMetric` 等（[`metric/` 目录](https://github.com/tracel-ai/burn/tree/v0.22.1/crates/burn-train/src/metric)），以及 `EarlyStoppingStrategy`、`Metric` trait 自定义实现。
  - 自定义指标可扩展内置 `Metric` trait；事件通过 `MetricLogger`（`log_metric_definition`、`log`、`log_epoch_summary`）分发到 `LogEventStore`（[`metric/store/log.rs`](https://github.com/tracel-ai/burn/blob/v0.22.1/crates/burn-train/src/metric/store/log.rs)）。
  - 注意内置 `FileLogger`（[`logger/file.rs`](https://github.com/tracel-ai/burn/blob/v0.22.1/crates/burn-train/src/logger/file.rs)）只是把 `Display` 格式化结果逐行写入文件，默认日志（如 `experiment.log`）不是 JSONL；要写 JSONL 需自己实现 `MetricLogger`（或自定义 logger 注册到 training 的 event store，检查 `SupervisedTraining` 暴露的注册方法），输出一行一个 JSON 对象。`LearningCheckpointer` 保存/删除时内部走 `log::trace!`/`log::info!`，没有作为 `Metric` 发到 event store 的 checkpoint 指标事件——Checkpoint 事件（保存开始/结束、耗时、文件大小、恢复来源）在自定义训练循环或自定义 `Checkpointer` 包装里发 JSONL 最直接。
- 如果用**自定义训练循环**（本研究推荐原型优先走自定义循环，原因见下节）：直接控制 forward -> loss 缩放 -> backward -> grad clip / all-reduce -> optimizer step -> lr scheduler step 的顺序，用 `serde_json` 直接输出 JSONL 和控制台 tracing 日志，同时天然支持 step 级 checkpoint（而不是只支持 epoch 级）。`burn-train` 的 `Learner`/`TrainStep`/`GradientsAccumulator`/`ModuleOptimizer`/`ModuleLrScheduler` 组件仍然可以单独拿来用（它们都是独立 struct，不强绑定 `SupervisedTraining`），只绕开 `SupervisedTraining` 的 epoch loop 与 `DdpTrainingStrategy` 线程封装，换取完全可控的恢复与集合通信时序。

---

## 9. Tokenizer、Chat Template 与本地数据（周边生态补充）

这部分严格说不属于 Burn 训练引擎核心，但属于地图中"兼容 Hugging Face 权重、Tokenizer、Chat Template；本地 JSON/JSONL"的验收前提，且对比 Candle 时工作量相同：

- Burn workspace 没有 HuggingFace `tokenizers` 依赖，也没有 chat template 渲染器（全仓 `Cargo.toml` 中 `tokenizers` 未出现；示例里的 `Gpt2Tokenizer` 是示例目录下的简易封装 [`examples/text-generation/src/data/tokenizer.rs`](https://github.com/tracel-ai/burn/blob/v0.22.1/examples/text-generation/src/data/tokenizer.rs)）。已归档的 `burn-lm` 曾经使用 `tokenizers = { version = "0.19", features = ["onig"] }`。
- Zerus 需要直接依赖 Rust 生态的：
  - `tokenizers`（HF 官方 Rust crate，支持加载 `tokenizer.json`、padding/truncation、encode chat text）；
  - `minijinja`（Rust Jinja2 模板引擎，能覆盖绝大多数 HF `chat_template` Jinja 模板；需用目标 Qwen/Llama 的真实 chat template 测试验证与 HF `apply_chat_template` 输出 token ids 完全一致）。
- 本地 JSON/JSONL 解析用 `serde`/`serde_json`，确定性顺序和可恢复游标按第 7.2 节自写索引 sampler。

---

## 10. 结论性评估：按阶段范围的四个分类

以下严格对照票据要求的四类划分，并给出依据与版本。

### 10.1 已有能力（可直接作为构建块）

1. **Rust-native、无 Python/PyTorch 运行时**：默认无 backend，选 `features = ["cuda", "store", "optim", "autodiff"]`（按需 `train`/`metrics`）；LibTorch (`tch`) 已 deprecated 且 Candle backend 已在 0.22 移除（[`0.22.0 release notes`](https://github.com/tracel-ai/burn/releases/tag/v0.22.0)、[`burn.dev/docs`](https://burn.dev/docs/burn/)）。注意避免为了 PyTorch `.pt` 文件去开 `pytorch` feature（`pytorch-reader` 纯 Rust 读 `.pt`，其实也不依赖 libtorch，但 Phase 1 明确用 Safetensors 即可）。
2. **CUDA 张量计算 + Autodiff**：`Device::cuda(i)`、`device.autodiff()`、BF16/F16/F32 算子与梯度、fused attention（`attention(..., is_causal: true)`）、算子 fusion 与 autotune（默认 LLVM kernel 编译路径）。
3. **单文件 Safetensors 读写与 PyTorch 布局互转**：`SafetensorsStore`（原子写、filter、regex key remap、`PyTorchToBurnAdapter`/`BurnToPyTorchAdapter`、BF16/F16）。
4. **AdamW 等优化器 + 参数组 + 梯度裁剪 + LR 调度器**：`ModuleOptimizer`、`with_group`/`ParamGroup`、`ComposedLrScheduler`，以及它们的 burnpack record 序列化（`OptimizerRecord`/`LrSchedulerRecord`）。
5. **LoRA 机制本体（机制可用，性能见阻塞/实验项）**：`apply_lora`、`ParamGroup` 目标筛选、`freeze`/`unfreeze_group` 冻结控制、LoRA 因子可导可训练、`model.valid().materialize()` 合并 LoRA。
6. **底层 NCCL All-Reduce**：CubeCL CUDA 通过 `cudarc::nccl` 调用 `ncclAllReduce`（支持 `ncclSum`/`ncclAvg`、BF16/FP16/FP32），有独立的 collective CUDA stream；公开 `DistributedContext` 与 `Tensor::all_reduce` 可用。
7. **分配器级显存观测**：`Device::memory_pool_usage()` 和 `memory_pool_report()` 直接给出 `bytes_in_use`、`bytes_reserved` 等结构化数值。
8. **优化器状态的 `ParamId` 锚定恢复（配 burnpack 模型记录时）**：`ModuleRecord` 保存/恢复 `ParamId`，`OptimizerRecord` 用 `ParamId` 键存取动量。

### 10.2 实验能力（alpha / 预发布 / 已归档参考代码）

1. **`v0.23.0-pre.4` 的预发布特性**（对 Phase 1 很有吸引力，但伴随不稳定 API 与预发布风险）：
   - Factored LoRA Linear（`#6465`）：避免每次 forward 物化完整 `[d_in, d_out]` delta 矩阵。
   - `CrossEntropyLoss` 的 `ignore_index`（`#6495`）。
   - 优化器状态/更新的独立精度配置 `OptimizerPrecision`（`#6619`）。
   - DDP `server.rs` 重写（`#6144` 的批量 group all-reduce 与同步修复）和 `worker.rs` 无条件 epoch barrier，加上梯度裁剪位置调整（`#6717`）等众多 breaking 变更。
2. **官方已归档的 `burn-lm`**：虽然标称支持 fine-tuning 与实验，但 GitHub `archived: true`，无 Qwen 模型，依赖 Burn 未发布 `main` 分支，只能作为写 Qwen/Llama 时的代码参考之一，不应作为依赖引入。
3. **autotune / `cuda-cpp` 编译路径**：`cuda-cpp` 是可选 feature（非默认），但目前 BF16 matmul 在其上因 TMA 候选 bug 不可靠（见下），不应在 Phase 1 原型中使用。

### 10.3 需要 Zerus 自行扩展的能力（工程工作，非阻塞性缺失）

1. **Qwen / Llama 稠密模型本体**（Config -> `#[derive(Module)]` 结构体）：Llama（Llama-3.x 系）与 Qwen（Qwen2.5/Qwen3 稠密系）架构相近（RMSNorm、SwiGLU、RoPE、GQA、无/有 QKV bias 差异、`rope_theta` 差异），可共享一套 config 驱动的 Decoder 实现，仅保留 attention bias / rope scaling / tie_word_embeddings 开关。
2. **HF 分片 Safetensors 加载器 + HF 键名映射表**：读 `model.safetensors.index.json`，聚合各 shard 的 `ApplyResult`，严格拒绝缺失的必需权重（非 `allow_partial` 静默通过）。
3. **自定义 masked token-level Cross Entropy + 按有效 token 加权缩放**：兼容 prompt mask 与 label shift（`labels = input_ids[1:]`，attention mask 同步 shift），避免 `-100` gather 越界与全 mask NaN，并处理梯度累积缩放。
4. **LoRA 到 PEFT 的双向产物导出**（Phase 1 只需导出，不要求导入外部任意 PEFT adapter 继续训练——地图 Out of Scope 已排除加载任意现有 PEFT adapter）：
   - `adapter_model.safetensors`（自定义 `ModuleAdapter` 转置 `a`/`b` + `filter` + `KeyRemapper` + metadata `format="pt"`）+ `adapter_config.json`；
   - 合并后的模型 safetensors（`model.valid().materialize()` + `BurnToPyTorchAdapter` + 键名映射 + HF `config.json`）。
   - 导出产物需用离线参考实现（Python `peft`/HF transformers 仅作为离线验收对照工具，绝不进入 Zerus Rust 运行时）验证可加载与 logits 对齐。
5. **完整 Checkpoint 协议（Zerus Checkpoint Store）**：
   - 原子组提交（staging 目录或单目录文件 + 原子 rename 的 `latest.json` 指针）；
   - 内容：`model.bpk`（保留 `ParamId` 的关键）、`optim.bpk`、`lr.bpk`、`state.json`（`epoch`、`batch_idx`/`samples_seen`、`global_step`、已解析配置哈希、git commit、环境信息、seed 策略版本）；
   - 确定性可寻址数据 sampler（支持 O(1) 从 `(epoch, batch_idx)` 恢复任意 rank 分片）；
   - RNG 恢复策略：显式确定性 dropout/随机算子（按 step/layer 派生种子）或明确定义的重新播种语义。
6. **JSONL 指标与 Checkpoint 事件观测层**：合并 `memory_pool_usage()`（per-device `bytes_in_use`/`bytes_reserved`/`pages_peak`）+ `nvml-wrapper`（目标卡 `memory.used`、GPU util）+ loss/lr/tokens-per-sec/step-time + Checkpoint 保存/恢复事件，自己写 `serde_json` JSONL。
7. **Tokenizer + Chat Template 加载与对齐测试**：`tokenizers` + `minijinja`（渲染结果与 HF `apply_chat_template` 对比 token ids）。

### 10.4 阻塞项与高风险缺口（不解决/不验证就无法通过 Phase 1 验收的候选）

> 这里"阻塞项"指存在上游缺陷、缺失核心数值能力或已知不可用实现，必须先通过原型证实可行方案存在，才能承诺 Phase 1 验收；并不是断言 Burn 完全做不到。

1. **B1 — 稳定版 `0.22.1` 的 NCCL 多卡 DDP 多 epoch 死锁（[#6621](https://github.com/tracel-ai/burn/issues/6621) OPEN）**：
   - 证据充分（源码两处缺陷已核对，报告者提供了 2×T4 实机复现和根因分析）。
   - 规避路径与代价：用 `0.23.0-pre.4`（已含 `server.rs`/`worker.rs` 重构修复）或自写轻量 DDP 循环绕开 `DdpTrainingStrategy`（直接用 `all_reduce` 或 `Module` 参数梯度按 `param_id` 跨卡规约）。但即便绕开 `DdpTrainingStrategy`，`all_reduce` 仍走同一套 CubeCL `Collectives`/NCCL communicator（上游第 3 个成因 `CudaAllocator::Sync` 与 NCCL stream 交互是否触发问题仍未知）。
   - 原型验收门槛：目标 GPU 拓扑（1/2/4/8 卡）连续跑多个 epoch（含验证与 checkpoint）不死锁、梯度数值与单卡等效 batch 对齐。
2. **B2 — LoRA 在 `0.22.1` 的非 factored 前向导致显存与算力膨胀**：
   - 证据：`LoraAdapter::apply` 先算完整 `delta = a @ b`（`[d_in, d_out]`），再 `base + delta`（[`param/lora.rs#L46-L49`](https://github.com/tracel-ai/burn/blob/v0.22.1/crates/burn-core/src/module/param/lora.rs#L46-L49)）；`Module::apply_qlora` 文档也直接承认 "Dense effective weights can still materialize during training, even with fusion enabled"（[`module/base.rs#L477-L481`](https://github.com/tracel-ai/burn/blob/v0.22.1/crates/burn-core/src/module/base.rs#L477-L481)）。
   - 影响：对 LLM 每个适配层，每次前向多一次全尺寸矩阵乘和一块全尺寸 `base` 大小的临时张量（梯度图里还要为 `a@b` 保留矩阵）。在 Qwen/Llama 这类 hidden 4096、vocab 150k 的模型上，`lm_head` 若被 LoRA 适配更是灾难。
   - 规避路径：`v0.23.0-pre.4` 的 factored Linear LoRA（`#6465`），或者**自写 factored LoRA 包装层**（不改 `Linear` reparam，而在自己的 `QwenLinear` 包装里计算 `base_out = x.matmul(w) + (x.matmul(a) * scale).matmul(b)`，只对 `a`/`b` 两个 `Param` 求导）——后者让 Zerus 留在稳定版 0.22.1 同时获得严格 O(r·(d_in+d_out)) 的 LoRA 开销，且 PEFT 导出键名和形状完全由 Zerus 自己掌控（甚至不需要适配内置 `weight.lora.a` 路径）。**这是原型应优先对比验证的设计选项。**
3. **B3 — 无内置 AMP autocast + BF16 训练数值/显存双重压力 + 显存增长未闭环（[#5696](https://github.com/tracel-ai/burn/issues/5696) / [#6234](https://github.com/tracel-ai/burn/issues/6234) / [#5212](https://github.com/tracel-ai/burn/issues/5212)）**：
   - Full SFT 若全用 FP32 参数 + FP32 Adam 动量，单卡每 1B 参数仅权重+梯度+动量就需约 `4*(1+1+2)=16` GB（无梯度/激活/主副本额外拷贝）；1.5B 模型约 24GB 起步，7B/8B 模型单卡纯 FP32 Full SFT 在常见 24GB 卡上不可行，即便在 80GB H100/A100 上加上激活与 checkpoint 缓冲也很紧。
   - 若把模型直接转 BF16 求显存下降：0.22.1 下 Adam 动量也变成 BF16（无 `OptimizerPrecision`），且所有算子都吃 BF16（LayerNorm/RMSNorm 的 `gamma` 也是 BF16，softmax/rope 精度需小心），没有成熟 AMP 数值策略兜底。
   - 若用 FP16：还需自写 `GradScaler`（动态 loss scale + inf/nan 检测跳步），成本更高。
   - 必须原型验证：FP32 master weights（参数存 FP32，前向对 `Linear` 做 `x` 或 `w` 显式 cast 到 BF16 计算、输出回到 FP32）在 Burn autodiff 与 fusion 下的显存/吞吐/收敛表现，以及 `OptimizerPrecision`（若在 pre.4）的实际效果。同时长跑确认 #5212 显存增长在当前锁定 cubecl 版本下是否复现。
4. **B4 — 模型数值对齐责任全在 Zerus（无官方 Qwen/Llama 实现 + 无官方 parity fixture）**：
   - 官方自己承认缺少可复用的参考 parity 测试设施（[#6752](https://github.com/tracel-ai/burn/issues/6752)），且 RoPE 约定（interleaved vs `rotate_half`）、`Linear` 权重转置、GQA KV 广播、causal attention 右下角对齐（cache/seq 长度不等时的 mask 对齐，`attention.rs` 测试特意注释 `sq != sk` pins causal mask to bottom-right corner）每一处都能造成"loss 在降但模型算错"。
   - 原型第一里程碑（先于任何多卡或 LoRA 实验）必须是：**自写 Llama/Qwen block 在 Flex CPU（或 CUDA FP32、关闭 TF32 等影响精度的设置）下加载 HF safetensors，与 PyTorch/HF 参考模型在固定输入上的首步 logits/loss 做数值对比**（max abs error、mean abs error、cosine similarity，容差按 FP32 vs BF16 分开）。
5. **B5 — 严格"完整恢复"验收中的 RNG 与数据游标语义缺口**：
   - 内置 API 无法恢复 CUDA RNG 内部状态，内置 `SupervisedTraining` checkpoint 仅到 epoch 粒度。若地图最终验收要求"恢复后与未中断训练完全逐 bit 一致"，必须自写确定性随机源/显式 dropout 掩码生成 + 自定义训练循环 + 原子 checkpoint 目录协议，并实测恢复后连续 N 步 loss 与未中断 run 的重合度（浮点非确定性下，GPU matmul/flash attention backward 的非确定性原子累加也可能带来非 bit-exact 误差，验收标准需区分 **bit-exact** 还是 **统计/容差级连续**，建议列入地图决策项而非默认假设 bit-exact 必然可行）。

---

## 11. 最小 SFT/LoRA 原型模块清单（只验证设计问题，不做产品框架）

建议原型做成独立 workspace 内的小 crate/模块集（跑在 Burn `0.22.1` 上起步，并把 `0.23.0-pre.4` 作为对照分支，专门回答第 10.4 节 B1-B5 的证据缺口）。下表列出模块、职责、依赖的 Burn API 与要回答的问题：

| # | 原型模块 | 职责与实现要点 | 关键 Burn 依赖 / API | 要验证的验收问题 |
| --- | --- | --- | --- | --- |
| P1 | `proto-model-decoder`（Qwen2.5/Qwen3 与 Llama3 参数化 Decoder） | 自写 `ModelConfig` -> `Model`（`Embedding`、堆叠 `Block`、`Linear` 默认 Row 布局、`RmsNorm`、SwiGLU、自写 HF `rotate_half` RoPE、底层 `attention` with `is_causal`）；GQA 先显式 expand/repeat KV 头到 `num_heads` 或测试 `attention` 原生 KV 广播；非参数缓存字段标 `#[module(skip)]` 避免混入权重导出 | `burn::nn::{Linear, Embedding, RmsNorm, ...}`、`burn::tensor::module::attention`、`AttentionModuleOptions` | 自写 Decoder 能否在同一份代码跑通 CPU（Flex）前向与 CUDA 前向；GQA 用哪种方式实现效率/显存最好；RoPE half-split 是否与 HF 对齐 |
| P2 | `proto-hf-safetensors`（分片加载 + 数值对齐 harness） | 解析 `model.safetensors.index.json`，逐 shard `SafetensorsStore::from_file` + `PyTorchToBurnAdapter` + `KeyRemapper` 依次 `load_from`，汇总 `ApplyResult` 检查零缺失/零意外键（除明确忽略的缓冲）；支持 F32/BF16 加载；输出结构化 max/mean abs diff 与 cosine sim 报告（直接补 #6752 抱怨的能力） | `SafetensorsStore`、`PyTorchToBurnAdapter`、`KeyRemapper`、`ModuleSnapshot`、`ModuleRecord` | HF 权重加载后，固定输入下 FP32 首步 logits/loss 与 PyTorch HF `transformers` 参考（`attn_implementation="eager"`/`sdpa`、关闭 TF32）的误差是否在严格容差内；为 #6752 自建 parity 判据 |
| P3 | `proto-sft-data-loss`（数据、模板与 masked CE） | 读本地 JSONL -> `tokenizers` encode + `minijinja` 渲染 `chat_template` -> prompt 部分 label 置哨兵 -> 自写 shift + masked token-level CE（有效 token 加权平均）-> 自写确定性索引 sampler（预生成 `(epoch, batch_idx) -> Vec<sample_idx>`，支持 O(1) 定位与多 rank 分片） | `tokenizers`、`minijinja`、`burn::tensor::{activation::log_softmax, ...}`（可不用 Burn DataLoader，直接构造 `Tensor` batch） | chat template 渲染出的 token ids 与 HF `apply_chat_template` 是否逐 token 一致；masked CE 在 prompt 全 mask 边界的行为与 PyTorch `-100` 基线是否一致 |
| P4 | `proto-train-loop`（Full SFT 单卡 + BF16 精度策略） | 自定义 step 循环：`autodiff` device、loss 按有效 token/累积步缩放、`GradientsAccumulator`（自行缩放）或自写梯度累加字典、AdamW + `with_grad_clipping`、warmup+cosine LR；对比三种精度配置：(a) 全 FP32；(b) FP32 参数 + 手动 BF16 cast 前向 + FP32 优化器状态；(c) 纯 BF16（在 0.22.1）或 `OptimizerPrecision`（在 pre.4） | `ModuleOptimizer`（`AdamWConfig`、`GradientClipping`）、`ComposedLrSchedulerConfig`、`Tensor::cast` | B3：不同精度配置下显存峰值、吞吐（tokens/s）、以及与 PyTorch BF16 AMP 基线的 loss 曲线是否收敛一致；`Balanced` checkpointing 开启后对峰值显存的实际削减 |
| P5 | `proto-lora-factored` + `proto-peft-export` | 对比两条 LoRA 路线：(A) 内置 `apply_lora(Lora)`（0.22.1 dense 物化 vs pre.4 factored）；(B) 自写 `FactoredLoraLinear` 包装（`x@w + scale*(x@a)@b`）。实现 PEFT 导出器与 `materialize`（或自定义 merge）合并 safetensors 导出器 | `ParamGroup`、`freeze`/`set_require_grad`、`apply_lora`、`Module::materialize`；导出用 `SafetensorsStore` + 自定义 `ModuleAdapter` + `filter` + `KeyRemapper` | B2：两种 LoRA 路线在大 hidden/vocab 下的显存峰值与前向/反向耗时差多少；导出的 `adapter_model.safetensors` + `adapter_config.json` 能否被标准 PEFT 直接加载且加载后输出与训练模型一致；合并导出权重与直接相加结果一致 |
| P6 | `proto-checkpoint-resume` | 自写原子目录 checkpoint（`model.bpk` + `optim.bpk` + `lr.bpk` + `state.json` 存 `epoch, batch_idx, global_step, seed_plan`，staging 目录 + 原子 rename `current` 指针）；测试模型 `.bpk` 恢复 `ParamId` 后优化器 `load_record` 命中（验证动量未清零）；实现确定性 dropout/随机源或固定 step 重播种策略 | `ModuleRecord`（`into_record`/`load_record`）、`ModuleOptimizer::{to_record, load_record}`、`ModuleLrScheduler::{to_record, load_record}` | 在 step 中途 kill 进程后从 checkpoint 恢复，对比连续训练：恢复第一步的 loss、LR、梯度范数是否吻合（确认 optimizer state 确实加载而非静默重置）；多卡 rank0 保存是否不会阻塞/错位 |
| P7 | `proto-ddp-nccl`（单机 1/2/4/8 卡梯度同步与长跑） | 两条路径对比：(A) 官方 `DistributedContext` + `ExecutionStrategy::ddp` / `DdpTrainingStrategy`；(B) 自写多进程或单进程多线程轻量循环（每 rank 各自 `device.autodiff()`，`backward()` 后遍历可训练参数梯度做 `all_reduce` 或拼接 bucket 后 `all_reduce` 减少小 tensor 调用开销）。测试 BF16/F32 梯度 all-reduce、每 rank 数据 sampler 分片、epoch barrier | `DistributedContext`、`DistributedConfig`、`ReduceOperation::Mean`、`burn::tensor::distributed::all_reduce`（`CollectiveTensor::resolve`） | B1：0.22.1 官方 DDP 死锁是否复现；pre.4 或自写 all-reduce 循环在 2/4/8 卡连续多 epoch + checkpoint + 梯度累积下是否稳定；多卡梯度均值与单卡大 batch 梯度误差是否在容差内；梯度同步耗时占比（通信 overlap 情况）与 NCCL 运行期加载配置 |
| P8 | `proto-observe`（显存与 JSONL 指标） | 采样 `device.memory_pool_usage()`（`bytes_in_use`/`bytes_reserved`）+ `memory_pool_report()`（`pages_peak`）+ `nvml-wrapper` 目标卡 `memory.used` 与 `utilization.gpu`，连同 loss、LR、throughput、step time、checkpoint 事件写 JSONL 并打印控制台 | `Device::memory_pool_usage`、`nvml-wrapper = "0.13"`、`serde_json` | #5212：固定模型长程训练 30-60 分钟 `bytes_in_use` 与 `bytes_reserved`、NVML `used` 是否稳定收敛（区分活跃张量泄漏与 allocator 缓存预留）；NVML index 与 `Device::cuda(i)` 在 `CUDA_VISIBLE_DEVICES` 下的映射 |
| P9 | `proto-build-cuda`（Linux 工具链与基线 benchmark） | 在干净 Linux x86_64 容器/主机验证构建（不预装重型 C++/ML 运行时，仅验证 Cargo 构建所需 LLVM bundler/CUDA cfg/NCCL so 链接），记录 `Cargo.lock` 锁定的 cubecl/cubek 版本与首次构建/二次增量构建耗时；单独测 LLM 典型 shape（`lm_head`、`qkv` 投影）的 matmul kernel 耗时与 PyTorch cuBLAS 对比 | `burn` `features = ["cuda", "autotune", "fusion", "store", "optim", "autodiff"]`（确认不开 `cuda-cpp`） | 构建可重复性与外部依赖（LLVM 23.1 下载/缓存、C++ 编译器、NCCL 动态库加载）；确认不走 `cuda-cpp` TMA bug 路径；`lm_head` 大矩阵乘相对 cuBLAS 的开销 |

### 推荐原型执行顺序

1. **P9（构建与 matmul 冒烟）+ P1 + P2（模型与权重数值对齐）**：这是前置硬门槛，任何模型前向不对齐后面的训练对比都没有意义。优先选一个小模型（例如 Qwen2.5-0.5B / Qwen3-0.6B / Llama-3.2-1B）做快速迭代，再扩到目标尺寸。
2. **P3 + P4（单卡 Full SFT 精度与显存）+ P8（显存长跑观测）**：尽早暴露 AMP/BF16 数值与显存瓶颈（B3）。
3. **P5（LoRA 与 PEFT 产物）+ P6（恢复语义）**：在单卡精度稳定后并行验证 LoRA factored 路线与 checkpoint 恢复重合度（B2、B5）。
4. **P7（单机 NCCL 多卡 DDP）**：最后压多卡，因为它依赖前序模块的确定性行为，且需要目标 GPU 硬件时间。P7 中先测纯底层 `all_reduce`（或绕开 `burn-train` 的轻量循环）和官方 DDP 两条路线，能快速判断问题出在 Burn 的 `DistributedSyncServer` 编排还是更底层的 NCCL/CubeCL 通信。

## 12. 需要带回决策地图的开放问题（供后续 grilling / 决策票据讨论）

以下问题 Burn 本身无法替 Zerus 回答，建议由主 session 在形成 Training Engine API v0 与验收标准时明确：

1. **引擎依赖版本策略**：能否接受 Burn 锁在预发布版（如 `0.23.0-pre.4` 或 git commit pin），还是要求 crates.io 稳定版（`0.22.1`）？这直接决定是"接受 pre-release churn"还是"自写 factored LoRA + 绕开 `burn-train` DDP 循环"。
2. **混合精度验收口径**：Full SFT 验收要求的数值精度是"FP32 训练"，还是"BF16 混合精度（FP32 master weights）对齐 LLaMA-Factory 默认 bf16"？LLaMA-Factory 在 NVIDIA GPU 上默认常以 BF16 autocast 跑 SFT；若验收基线用 BF16 而 Burn 原型用 FP32，显存占用和吞吐没有可比性。地图需要明确基线对比时的精度配置对齐原则。
3. **"完整恢复"的严格程度**：是要求模型/优化器/scheduler/数据位置恢复后 **loss 曲线连续且统计等价**（常规验收），还是要求 **逐 bit 重现未中断训练**？后者在 GPU 非确定性归约 + Burn RNG 状态不可导出的前提下成本极高，需要在规格里显式定义。
4. **单机多卡并行进程模型偏好**：Burn 官方 DDP 是单进程多线程（`std::thread`），与 PyTorch 多进程模型不同；Zerus 的 Training Engine API v0 应把分布式拓扑（进程 vs 线程、rank/world_size 暴露方式）抽象在引擎内部，还是向用户配置暴露？自定义轻量 all-reduce 循环允许用多进程模型（更接近 PyTorch NCCL 语义，避免全局 RNG/线程同步耦合），值得在原型 P7 中一并比较。
5. **LoRA 实现归属**：用 Burn 内置 reparameterization（`apply_lora`）还是自己控制 `FactoredLoraLinear` 包装层？自写包装层对 PEFT 键名/转置、factored 前向、导出合并的控制力明显更强，代价是模型线性层定义要多一层薄封装——适合在 P5 原型数据出来后决策。
