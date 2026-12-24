# 评估 Candle 作为 Phase 1 Training Engine 的可行性

- 研究票据：[0xnicholas/Zerus#3](https://github.com/0xnicholas/Zerus/issues/3)
- 所属地图：[0xnicholas/Zerus#1](https://github.com/0xnicholas/Zerus/issues/1)（Zerus Phase 1 技术规格与决策基线）
- 研究日期：2026-12-24
- 研究输出分支：`research/phase1-candle`（仅发布研究资产，不开 PR、不合并）
- 术语约定：遵循仓库 `GLOSSARY.md`（Training Engine / Hardware Backend / Full SFT / LoRA 等定义）。

> **研究边界声明**：本文只提供一手资料证据、能力缺口和最小原型模块清单，**不替用户做 Phase 1 最终引擎选型**（地图要求通过统一矩阵与最小训练原型比较 Burn 与 Candle 后决策）。本次研究基于官方源码逐行核对、crates.io 发布元数据、GitHub Issue/PR/CI 记录，**未在 GPU 上实际编译运行训练原型**；所有需要实机验证的数值、性能与显存结论均在文中明确列为待原型验证项。

## 0. 结论摘要

Candle 的底层张量、CUDA/cuBLAS 计算、Autodiff、Safetensors 加载/保存等**原语层能力**齐备且为纯 Rust（允许 CUDA/cuDNN/NCCL 原生依赖），但 **0.11 系（本文主基准 0.11.1）的 `candle-transformers` 预置模型、`candle-nn` 融合算子与 `llama_multiprocess` 示例本质上都是推理导向**，不能原封不动直接用于 Zerus Phase 1 的 Full SFT / LoRA 验收：

1. **最严重的正确性问题：默认融合算子“静默断梯度”。** `candle_nn::ops::softmax_last_dim`、`rms_norm`（以及 `layer_norm`、`rope`/`rope_i`/`rope_thd`）通过 `apply_op*_no_bwd` 构造计算图节点，**没有 backward**；调用 `loss.backward()` 返回 `Ok(GradStore)`，不报错也不警告，只是算子之前的参数拿不到梯度。预置 `llama.rs`、`qwen2.rs`、`qwen3.rs` 均在模型内部硬编码了这些入口（连续输入的 `RmsNorm` 也会自动路由进无反向的 fast path）。上游官方追踪 issue [#4214](https://github.com/huggingface/candle/issues/4214)（2026-12-04 创建，仍 open）明确确认此行为，并引用实测案例 `#3752`：GPT-2 的 192 个 LoRA 参数在 200 步训练后完全未变。
2. **Flash Attention 只有前向、无反向。** `candle-flash-attn` 与 `candle-flash-attn-v3` 只包含 `flash_fwd_*` kernel；`FlashAttn` 实现了 `CustomOp3` 但未覆盖 `bwd`，走反向时返回 `BackwardNotSupported`。开启 `flash-attn` feature 后，`llama.rs`（`use_flash_attn=true`）与 `qwen3.rs`（GPU 上强制）都会走进不可训练的 flash-attn 分支。
3. **预置模型前向与缓存语义面向自回归解码而非 SFT。** `llama::Llama::forward` 与 `qwen2`/`qwen3` 的 `ModelForCausalLM::forward` 只返回**最后一个位置**的 logits；`qwen2` 每次 forward 无条件写入内部 `kv_cache`（需外部手动 `clear_kv_cache()`）；`qwen3` 使用 `ConcatKvCache` 并在缓存写入时显式 `.detach()` K/V（源码注释原文：`KV caches are inference-only`）。模型层字段与子模块全部私有，无法从外部替换 `Linear` 注入 LoRA 或替换融合算子。
4. **NCCL 在 Candle 侧只有 feature 转发，没有 DDP 抽象；唯一官方 NCCL 示例是失修的 Tensor Parallel 推理示例。** `candle-core` 的 `nccl` feature 仅等价于 `cudarc/nccl`，源码中无任何分布式/集合通信封装。`llama_multiprocess` 做权重分片（TP）推理、对前向输出做 `no_bwd` 的 all-reduce，且其 `cudarc::driver::safe::CudaDevice` 导入在 workspace 指定的 `cudarc 0.19.10` 中已不存在，示例本身无法直接编译。NCCL 单机数据并行（梯度 all-reduce、平均、启动器）需要基于 `cudarc` 与 `GradStore` 自行扩展。
5. **LoRA、优化器状态序列化、LR Scheduler、激活重算、RNG 状态快照均未内置。** `candle-nn` 没有 `lora` 模块；内置 `AdamW` 的 `m`、`v`（dtype 跟随参数）和 `step_t` 为私有字段且无导出方法（对应上游 PR [#3819](https://github.com/huggingface/candle/pull/3819) 仍 open 未合并）；`SGD` 不支持 momentum；没有 LR scheduler；没有 activation checkpointing；CUDA RNG 只能重设 seed（重建 curand 流、偏移归零），CPU `Device::set_seed` 直接返回错误。

**一句话概括**：若 Phase 1 选择 Candle，现实路径是**把它当底层原语库（`candle-core` + `cudarc` + 可微基础算子）使用，由 Zerus 自建训练模型层、LoRA、优化器/调度器、NCCL DDP 与 Checkpoint**；直接复用 `candle-transformers` 的模型 `forward` 做 Full SFT/LoRA 在当前版本属于正确性阻塞项。这条自建路线工作量多大、数值/性能能否达标，是后续最小原型需要回答的核心问题。

### 0.1 能力分级总表

分类口径：**已有能力**＝官方库内现成可用且满足训练用途；**实验能力**＝有 feature/接口/PR 或仅面向部分场景，训练上受限或未经 CI 训练验证；**需自行扩展**＝官方没有对应实现，需要 Zerus 自行编写；**阻塞项**＝若按常规方式直接复用官方模型/算子，会在梯度正确性或功能上卡住、无法通过训练验收。同一个底层能力（如 Autodiff）本身属于已有能力，但与官方预置模型组合时触发阻塞项，表中分别标注。

| 能力域 | 分级 | 证据要点（详见各节） |
| --- | --- | --- |
| Rust-native、无 Python/PyTorch 运行时 | 已有能力 | 纯 Rust crate；`cuda`/`cudnn`/`nccl` 均为原生链接（`cudarc`）。官方另有 `candle-pyo3` 但非必需，可不启用。 |
| Linux NVIDIA CUDA + cuBLAS BF16/F16/F32 GEMM | 已有能力 | `cuda` feature；`cudarc 0.19.10`；strided-batched GEMM 支持 BF16/F16/F32；GPU CI 覆盖 `--features cuda`（sm86、CUDA 13.0.2 容器）。 |
| Safetensors 加载（含多分片 mmap、dtype 转换） | 已有能力 | `VarBuilder::from_mmaped_safetensors` + `MmapedSafetensors::multi`（支持多文件路由与自动 `.to_dtype`）。 |
| Safetensors 保存 | 已有能力（部分需直接用底层 API） | `VarMap::save`、`candle::safetensors::save` 可写 safetensors，但硬编码 `metadata=None`；自定义键集合/metadata 可直接调用 `safetensors` crate 的 `serialize_to_file`。 |
| `Var` / Autodiff / `GradStore` 一阶反向 | 已有能力（原语层） | `loss.backward()`、`GradStore`（支持 `get`/`insert`/`extend` 做梯度累积）、`Matmul`/`IndexSelect`/`Gather`/`IndexAdd` 等有反向。反向图默认 detach（一阶），可用环境变量 `CANDLE_GRAD_DO_NOT_DETACH` 关闭 detach。 |
| `candle-transformers` Llama/Qwen2/Qwen3 模型直接用于 SFT | **阻塞项**（梯度正确性与 logits 形状） | 内部硬编码无反向的 `softmax_last_dim`/`rope`/`RmsNorm` fast path；`qwen3` KV cache detach K/V；`Llama::forward` 等只输出末位置 logits；`qwen3` 不支持 `use_sliding_window=true`。 |
| `flash-attn` feature（v2 / v3） | **阻塞项**（训练反向） | `FlashAttn` 的 `CustomOp3` 未实现 `bwd`，反向报 `BackwardNotSupported`；无 backward kernel；`qwen3` 开 feature 在 GPU 强制调用。 |
| CUDA 融合算子默认 forward/backward 一致性 | 实验能力 / 训练风险源 | 融合 `softmax_last_dim`/`rms_norm`/`rope` 的反向修复 PR（#3823、#4207、#3612）截至研究时全部仍 open 未合并进 `main`。 |
| `cudnn` feature | 实验能力（与 LLM SFT 基本无关） | 仅卷积（conv）使用 cuDNN，不是 cuDNN SDPA/attention 融合后端。 |
| `cutile` feature（0.11.1 新增） | 实验能力 | 新引入的 CUDA tile 后端 feature，目前主要用于部分 kernel/MoE，非默认路径，与通用 LLM SFT 训练栈无直接集成。 |
| `Optimizer`（`SGD` / `AdamW`）基础更新 | 已有能力（简单场景） | `SGD` 仅支持普通 SGD（无 momentum/weight decay）；`AdamW` 有 decoupled weight decay 与 bias correction。 |
| AdamW 完整状态（`m`/`v`/`step_t`）导出与恢复 | 需自行扩展 | 字段私有，`Optimizer` trait 无 state API；PR #3819 未合并。`m`/`v` dtype 默认等于参数 dtype（BF16 参数则 moments 也是 BF16）。 |
| LR Scheduler（warmup/cosine）、梯度裁剪、梯度累积 | 需自行扩展 | 无内置 LR scheduler/grad clip；梯度累积可基于 `GradStore::extend` 或自建累加器；裁剪需基于 `Tensor::norm` 手写。 |
| LoRA 训练注入与 PEFT 兼容导出/合并 | 需自行扩展 | `candle-nn` 无 LoRA 模块；预置模型不暴露 Linear 替换点；上游多个 first-class LoRA issue（#3652、#3696、#3769）均 open。需自建模型层支持。 |
| 完整 Checkpoint（模型+优化器+Scheduler+RNG+数据位置） | 需自行扩展（模型部分已有原语） | 模型权重 safetensors 可存取；优化器、Scheduler、RNG、数据位置均需自建状态模型；`VarMap::load` 单文件且要求 key/dtype/shape 全匹配。 |
| RNG 确定性种子与流状态 | 部分已有、状态恢复需自行扩展 | CUDA `set_seed` 通过新建 curand 实现（可重置到 seed，不可读取流偏移）；CPU `Device::set_seed` 报错；`Dropout` 在设备上直接 `Tensor::rand`。 |
| NCCL 单机数据并行（DDP） | **需自行扩展**（另注意官方示例失修） | `nccl` feature 只转发 `cudarc/nccl`；无 DDP/all-reduce 抽象；`llama_multiprocess` 为 TP 推理且当前源码无法编译。可用 `cudarc::nccl::safe::Comm` + `cuda_stream()` 自建梯度 all-reduce。 |
| NCCL 通信 bucket 化与反向重叠 | 需自行扩展 | 无梯度分桶、通信-反向重叠机制。 |
| 显存观测（free/total、设备利用率） | 需自行扩展（可直接调 cudarc/NVML） | Candle 自身无显存统计 API；可通过 `cuda_stream().context().mem_get_info()` 调 CUDA `cuMemGetInfo`，或引入 `nvml-wrapper` 等外部 Rust crate。 |
| 激活重算（Activation / Gradient Checkpointing） | 需自行扩展（原语支持有限） | 官方无现成模块；可用 `Tensor::detach` + 重算前向 + 手动 backward/累积自行组合，但复杂度和开销需实测。 |
| HF Tokenizer / Chat Template | Tokenizer 已有；Chat Template 受限 | `tokenizers 0.23.1` 在 `candle-core` 中；chat template 辅助代码在 `candle-examples`（`minijinja`），非核心库公开模块，建议 Zerus 直接依赖 `minijinja` 自行实现。 |

## 1. 研究基准与发布状态

### 1.1 版本、提交与 GitHub 发布治理

所有源码引用以 **crates.io `0.11.1` 对应的 git 提交 `59f8e903ca80a32ea7f8514b39748fc979e69e82`** 为主基准（permalink 固定到该 SHA，保证行号精确可复核），并对照研究时的 `origin/main` 提交 `e3e84bdddd7166561f862054a54a82fa49bde1b8`（2026-12-12，commit 标题 `Cache the default CPU thread-count detection (#4067)`）。

- **crates.io 最新稳定版为 `0.11.1`**（`candle-core`、`candle-nn`、`candle-transformers`、`candle-flash-attn` 同步在 2026-10-31 发布，非 yanked）。来源：[crates.io API `candle-core`](https://crates.io/api/v1/crates/candle-core)、[`candle-core` 0.11.1 页面](https://crates.io/crates/candle-core/0.11.1)。
- **`0.11.1` 的提交 SHA 核对方式**：官方 `.crate` 包内 `.cargo_vcs_info.json` 记录 `sha1 = "59f8e903ca80a32ea7f8514b39748fc979e69e82"`；该提交在 GitHub 上的标题为 `Bump candle version to 0.11.1 (#4081)`，提交时间 `2026-10-31T07:24:03Z`（来源：[GitHub commits API](https://api.github.com/repos/huggingface/candle/commits/59f8e903ca80a32ea7f8514b39748fc979e69e82)）。
- **注意：GitHub 远端没有 `0.11.1` tag**。`git ls-remote --tags https://github.com/huggingface/candle.git` 返回的最新 tag 为 `0.11.0`（`31f35b147389700ed2a178ee66a91c3cc25cc80d`，2026-06-26）。`0.11.0` tag 记录可在 [GitHub API tags](https://api.github.com/repos/huggingface/candle/tags) 查看。因此若用 git 依赖必须写 `rev = "59f8e903ca80a32ea7f8514b39748fc979e69e82"` 而不是 `tag = "0.11.1"`；用 crates.io 版本依赖则建议锁 `Cargo.lock` 并审计发布包与提交的一致性。
- **仓库活跃度与积压（2026-12-24 查询）**：GitHub repo API 显示 `default_branch=main`、`pushed_at=2026-12-17T12:10:04Z`、stargazers 约 21.6k；`open_issues_count=1167` 是 issue 与 PR 合计，用 `search/issues` 分别统计得到 **open issue 563 个、open PR 604 个**（来源：[repo API](https://api.github.com/repos/huggingface/candle)、[`search/issues` open issues](https://api.github.com/search/issues?q=repo:huggingface/candle%20type:issue%20is:open&per_page=1)、[`search/issues` open PRs](https://api.github.com/search/issues?q=repo:huggingface/candle%20type:pr%20is:open&per_page=1)）。open PR 数量（604）极大，与本研究相关的多个反向/训练修复 PR 长期处于 open 状态未合并（详见 2.2、2.3）。

### 1.2 发布节奏（crates.io `candle-core` 正式版本）

来源：[crates.io API `candle-core` versions](https://crates.io/api/v1/crates/candle-core)。

| 版本 | 发布日期 | 与上一正式版间隔特征 |
| --- | --- | --- |
| 0.8.0 | 2024-11-12 | — |
| 0.9.0 | 2025-04-26 | 约 5 个月 |
| 0.9.1 | 2025-05-01 | 小版本补丁 |
| 0.9.2 | 2026-01-24 | 距 0.9.1 约 8.8 个月（跨约 8 个月无正式版） |
| 0.10.0 | 2026-03-31 | 距 0.9.2 约 2 个月 |
| 0.10.1 / 0.10.2 | 2026-04-01 | 同日/短期补丁 |
| 0.11.0 | 2026-06-26 | 约 3 个月 |
| 0.11.1 | 2026-10-31 | 约 4 个月；无 GitHub tag |

结论：Candle 发布节奏不固定，两个正式版之间往往隔数月，`main` 与最新 crates.io 版差距明显。Phase 1 若基于 Candle 应明确锁定版本（固定 `0.11.1` 或固定某个 git rev），升级需作为显式决策并回归验证。

### 1.3 关键依赖版本与 CUDA feature 定义

在 `0.11.1` workspace [`Cargo.toml`](https://github.com/huggingface/candle/blob/59f8e903ca80a32ea7f8514b39748fc979e69e82/Cargo.toml#L24-L96) 中：

- workspace 版本统一为 `0.11.1`（[`Cargo.toml#L24-L38`](https://github.com/huggingface/candle/blob/59f8e903ca80a32ea7f8514b39748fc979e69e82/Cargo.toml#L24-L38)）。
- `cudarc = "0.19.10"`，`default-features = false`，开启 `std`, `cublas`, `cublaslt`, `curand`, `driver`, `nvrtc`, `f16`, `f8`, `cuda-version-from-build-system`, `dynamic-linking`（[`Cargo.toml#L48-L59`](https://github.com/huggingface/candle/blob/59f8e903ca80a32ea7f8514b39748fc979e69e82/Cargo.toml#L48-L59)）。注意开启了 `dynamic-linking`，部署 Linux 目标机器上需要有 CUDA driver/对应动态库及构建时 CUDA toolkit（`cuda-version-from-build-system`）。
- `safetensors = "0.8.0"`（[`Cargo.toml#L90`](https://github.com/huggingface/candle/blob/59f8e903ca80a32ea7f8514b39748fc979e69e82/Cargo.toml#L90)）、`tokenizers = "0.23.1"`（`default-features = false`；[`Cargo.toml#L95`](https://github.com/huggingface/candle/blob/59f8e903ca80a32ea7f8514b39748fc979e69e82/Cargo.toml#L95)）、`hf-hub = "1.0.0"`（`blocking`；[`Cargo.toml#L63`](https://github.com/huggingface/candle/blob/59f8e903ca80a32ea7f8514b39748fc979e69e82/Cargo.toml#L63)）、`rand = "0.9.0"`。

`candle-core` features（[`candle-core/Cargo.toml#L48-L64`](https://github.com/huggingface/candle/blob/59f8e903ca80a32ea7f8514b39748fc979e69e82/candle-core/Cargo.toml#L48-L64)）：

- `cuda = ["cudarc", "dep:candle-kernels"]`（第 49 行）
- `cudnn = ["cuda", "cudarc/cudnn"]`（第 51 行）
- `nccl = ["cuda", "cudarc/nccl"]`（第 52 行）
- `cutile`：0.11.1 新增，依赖 `dep:cutile`（`=0.3.1`）。

`candle-transformers` 的 `flash-attn = ["cuda", "dep:candle-flash-attn"]`（[`candle-transformers/Cargo.toml#L31-L34`](https://github.com/huggingface/candle/blob/59f8e903ca80a32ea7f8514b39748fc979e69e82/candle-transformers/Cargo.toml#L31-L34)）。

### 1.4 CI 覆盖与构建约束

- **CUDA CI**：`.github/workflows/ci_cuda.yaml` 只有两个 job：`test-cuda`（在 `nvidia/cuda:13.0.2-cudnn-devel-ubuntu24.04` 容器、`CUDA_COMPUTE_CAP: 86` 下执行 `cargo test --workspace --lib --bins --tests --features cuda` 与 doc tests，见 [`ci_cuda.yaml#L17-L36`](https://github.com/huggingface/candle/blob/59f8e903ca80a32ea7f8514b39748fc979e69e82/.github/workflows/ci_cuda.yaml#L14-L36)）和 `test-cutile`（CUDA 13.2.1 容器，`--features cutile`，见 [`ci_cuda.yaml#L38-L72`](https://github.com/huggingface/candle/blob/59f8e903ca80a32ea7f8514b39748fc979e69e82/.github/workflows/ci_cuda.yaml#L38-L72)）。
  - **`nccl`、`flash-attn`、`cudnn` feature 均不在 CUDA CI 测试命令中**，且 `test-cuda` 只对 base repo 的 PR 运行（[`ci_cuda.yaml#L16`](https://github.com/huggingface/candle/blob/59f8e903ca80a32ea7f8514b39748fc979e69e82/.github/workflows/ci_cuda.yaml#L16)）。这与下文 `llama_multiprocess` 失修但未被 CI 拦截互相印证。
- **cuDNN 用途**：`cudnn` 相关代码只出现在 `conv.rs`、`cuda_backend/cudnn.rs`、`cuda_backend/mod.rs` 等卷积路径中（源码搜索 `cudnn` 无 attention/SDPA 实现），对 Qwen/Llama SFT 价值有限。
- **Flash-attn 构建成本与硬件目标**：
  - `candle-flash-attn/build.rs` 编译 **53 个 `flash_fwd_*` kernel 文件**（含 splitkv），没有 `flash_bwd` 文件；[`build.rs#L6-L8`](https://github.com/huggingface/candle/blob/59f8e903ca80a32ea7f8514b39748fc979e69e82/candle-flash-attn/build.rs#L6-L8)。
  - 构建时通过 `cudaforge::KernelBuilder` 按固定 `CUTLASS_COMMIT = 7d49e6c7e2f8896c47f586706e67e1fb215529dc` 自动从 GitHub 拉取 CUTLASS（[`build.rs#L6`](https://github.com/huggingface/candle/blob/59f8e903ca80a32ea7f8514b39748fc979e69e82/candle-flash-attn/build.rs#L6)、[`build.rs#L131`](https://github.com/huggingface/candle/blob/59f8e903ca80a32ea7f8514b39748fc979e69e82/candle-flash-attn/build.rs#L131)）——离线/受限网络构建需要预缓存，可用环境变量 `CANDLE_FLASH_ATTN_BUILD_DIR` 指定缓存目录（[`build.rs#L2`](https://github.com/huggingface/candle/blob/59f8e903ca80a32ea7f8514b39748fc979e69e82/candle-flash-attn/build.rs#L2)、[`build.rs#L111-L123`](https://github.com/huggingface/candle/blob/59f8e903ca80a32ea7f8514b39748fc979e69e82/candle-flash-attn/build.rs#L111-L123)）。
  - 编译 flags 包含 `--use_fast_math`（[`build.rs#L143`](https://github.com/huggingface/candle/blob/59f8e903ca80a32ea7f8514b39748fc979e69e82/candle-flash-attn/build.rs#L143)），源码文件全部以 `sm80` 命名（面向 Ampere 架构 cubin/代码路径），CUDA 编译时间长。
  - 单独的 `candle-flash-attn-v3` crate 在 build.rs 中断言 `compute_cap >= 90`（Hopper；[`candle-flash-attn-v3/build.rs#L163-L164`](https://github.com/huggingface/candle/blob/59f8e903ca80a32ea7f8514b39748fc979e69e82/candle-flash-attn-v3/build.rs#L163-L164)），同样只有前向接口。

## 2. 分项能力详评

### 2.1 Qwen/Llama 稠密 Decoder-only 与 Safetensors

#### 2.1.1 模型模块与配置支持现状（已有权重加载能力，但训练适配受限）

`candle-transformers/src/models/` 中与非量化稠密相关的主要模块有：

- `llama.rs`：文件头注释即写明 `//! Llama inference implementation.`（[`llama.rs#L1`](https://github.com/huggingface/candle/blob/59f8e903ca80a32ea7f8514b39748fc979e69e82/candle-transformers/src/models/llama.rs#L1)）。`LlamaConfig` 支持 `hidden_size`、`intermediate_size`、`vocab_size`、`num_hidden_layers`、`num_attention_heads`、`num_key_value_heads: Option<usize>`（GQA，缺省回退到 attention_heads）、`rms_norm_eps`、`rope_theta`、`rope_scaling`（支持 `llama3` 缩放类型）、`max_position_embeddings`、`tie_word_embeddings`（[`llama.rs#L39-L60`](https://github.com/huggingface/candle/blob/59f8e903ca80a32ea7f8514b39748fc979e69e82/candle-transformers/src/models/llama.rs#L39-L60)）。权重命名与 HF Llama 对齐（`model.embed_tokens`、`model.layers.{i}.self_attn.{q,k,v,o}_proj`、`mlp.{gate,up,down}_proj`、`model.norm`、`lm_head`，见 [`llama.rs#L515-L533`](https://github.com/huggingface/candle/blob/59f8e903ca80a32ea7f8514b39748fc979e69e82/candle-transformers/src/models/llama.rs#L515-L533)），`tie_word_embeddings=true` 时 `lm_head` 直接复用 embedding 权重。另有独立的 `llama2_c.rs`（Karpathy llama2.c 格式，非 HF Llama 权重键名，官方训练示例用的就是它）。
- `qwen2.rs`：文件头标注支持 GQA、RMSNorm、RoPE 与量化（[`qwen2.rs#L1-L14`](https://github.com/huggingface/candle/blob/59f8e903ca80a32ea7f8514b39748fc979e69e82/candle-transformers/src/models/qwen2.rs#L1-L14)）。`Config` 含 `sliding_window`、`max_window_layers`、`use_sliding_window`、`hidden_act`、`tie_word_embeddings`（非 Option）等字段（[`qwen2.rs#L23-L39`](https://github.com/huggingface/candle/blob/59f8e903ca80a32ea7f8514b39748fc979e69e82/candle-transformers/src/models/qwen2.rs#L23-L39)），可用于 Qwen2 / Qwen2.5 稠密权重加载。注意 `prepare_causal_attention_mask` 的 causal/sliding-window 掩码通过 CPU 双重循环构造再 H2D 上传，且窗口判断只看 `j + self.sliding_window < i`（不看 `use_sliding_window` 开关与 `max_window_layers` 的分层组合，需对照具体 Qwen 型号验收，见 [`qwen2.rs#L297-L315`](https://github.com/huggingface/candle/blob/59f8e903ca80a32ea7f8514b39748fc979e69e82/candle-transformers/src/models/qwen2.rs#L297-L315)）。
- `qwen3.rs`：稠密 Qwen3 实现，带 per-head QK-Norm（`q_norm`、`k_norm`）与 `attention_bias` 配置；但 `use_sliding_window=true` 时构造直接 `bail!("sliding window is not supported")`（[`qwen3.rs#L127`](https://github.com/huggingface/candle/blob/59f8e903ca80a32ea7f8514b39748fc979e69e82/candle-transformers/src/models/qwen3.rs#L127)）。对开启了 sliding window 的 Qwen3 配置（如部分 Qwen3 规格）是明确缺口；标准 Qwen3 稠密配置中 `use_sliding_window` 通常为 false 时可加载。
- 另有 `qwen.rs`（早期 Qwen1 结构）、`quantized_qwen2.rs`、`quantized_qwen3.rs`、`quantized_llama.rs` 等量化模型（GGUF/ggml `QMatMul` 路线，不适合 Full SFT，与 LoRA 的 QLoRA 方向属于 Phase 3 范畴，不在 Phase 1 展开）。

#### 2.1.2 直接用于 SFT 的结构障碍（阻塞项）

1. **只输出末位置 logits**：
   - `llama::Llama::forward` 在过 `ln_f` 后执行 `let x = x.i((.., seq_len - 1, ..))?.contiguous()?;` 再过 `lm_head`（[`llama.rs#L503-L513`](https://github.com/huggingface/candle/blob/59f8e903ca80a32ea7f8514b39748fc979e69e82/candle-transformers/src/models/llama.rs#L503-L513)）；`forward_input_embed` 同样截取末位置（[`llama.rs#L486-L501`](https://github.com/huggingface/candle/blob/59f8e903ca80a32ea7f8514b39748fc979e69e82/candle-transformers/src/models/llama.rs#L486-L501)）。`Llama` 的 `wte`、`blocks`、`ln_f`、`lm_head` 均为私有字段，外部无法组合出全序列 logits 的训练 forward（[`llama.rs#L473-L478`](https://github.com/huggingface/candle/blob/59f8e903ca80a32ea7f8514b39748fc979e69e82/candle-transformers/src/models/llama.rs#L473-L478)）。
   - `qwen2::ModelForCausalLM::forward` 只返回 `.narrow(1, seq_len - 1, 1)` 后的 logits 且不接受 `attn_mask`（传 `None` 给 `base_model.forward`）（[`qwen2.rs#L391-L399`](https://github.com/huggingface/candle/blob/59f8e903ca80a32ea7f8514b39748fc979e69e82/candle-transformers/src/models/qwen2.rs#L391-L399)）。但 `qwen2::Model::forward(&mut self, input_ids, seqlen_offset, attn_mask)` 是 `pub` 且返回全序列 norm 后 hidden states（[`qwen2.rs#L340-L365`](https://github.com/huggingface/candle/blob/59f8e903ca80a32ea7f8514b39748fc979e69e82/candle-transformers/src/models/qwen2.rs#L340-L365)），只是 `base_model` 与 `lm_head` 在 `ModelForCausalLM` 中私有、`layers`/`lm_head` 在 `Model` 中私有，仍需外部自己持有 `lm_head` 或重写模型层。
   - `qwen3::ModelForCausalLM::forward` 同样只取末位置（[`qwen3.rs#L487-L495`](https://github.com/huggingface/candle/blob/59f8e903ca80a32ea7f8514b39748fc979e69e82/candle-transformers/src/models/qwen3.rs#L487-L495)）；`qwen3::Model::forward` 返回全序列 hidden states（[`qwen3.rs#L441`](https://github.com/huggingface/candle/blob/59f8e903ca80a32ea7f8514b39748fc979e69e82/candle-transformers/src/models/qwen3.rs#L441-L465)），但同样受内部 KV cache 与断梯度算子限制。
2. **KV cache 与训练前向耦合**：
   - `llama.rs` 有 `Cache::new(use_kv_cache: bool, ...)`，训练时可传 `false` 关闭 KV cache（[`llama.rs#L164-L190`](https://github.com/huggingface/candle/blob/59f8e903ca80a32ea7f8514b39748fc979e69e82/candle-transformers/src/models/llama.rs#L164-L190)），官方 `llama2-c` 训练示例正是 `Cache::new(false, ...)`（[`llama2-c/training.rs#L41`](https://github.com/huggingface/candle/blob/59f8e903ca80a32ea7f8514b39748fc979e69e82/candle-examples/examples/llama2-c/training.rs#L41)）。
   - `qwen2.rs` 的 `Attention` 没有禁用 KV cache 的开关，每次 forward 都执行 `self.kv_cache = Some((key_states.clone(), value_states.clone()))`（[`qwen2.rs#L185-L190`](https://github.com/huggingface/candle/blob/59f8e903ca80a32ea7f8514b39748fc979e69e82/candle-transformers/src/models/qwen2.rs#L185-L190)）；不清缓存连续训练下一个 batch 会把上一 batch 的 K/V 拼接到序列上（`Tensor::cat(&[prev_k, &key_states], 2)`，[`qwen2.rs#L177-L186`](https://github.com/huggingface/candle/blob/59f8e903ca80a32ea7f8514b39748fc979e69e82/candle-transformers/src/models/qwen2.rs#L177-L186)）。即使每个 step 调 `Model::clear_kv_cache()`，只要缓存张量参与拼接/存储，就要额外小心生命周期与计算图依赖。
   - `qwen3.rs` 使用 `ConcatKvCache`（`kv_cache: ConcatKvCache::new(2)`），每次 forward 都执行 `self.kv_cache.append(&k, &v)?`（[`qwen3.rs#L222-L224`](https://github.com/huggingface/candle/blob/59f8e903ca80a32ea7f8514b39748fc979e69e82/candle-transformers/src/models/qwen3.rs#L222-L224)）。而 `ConcatKvCache::append` 源码第一行注释就是 `// Detach inputs to break BackpropOp chain - KV caches are inference-only.`，对 `k`、`v` 做 `.detach()` 后缓存再 `.detach()`（[`kv_cache.rs#L725-L744`](https://github.com/huggingface/candle/blob/59f8e903ca80a32ea7f8514b39748fc979e69e82/candle-nn/src/kv_cache.rs#L725-L744)）。这意味着即便走 `forward_standard_attn`，**返回的 K、V 已与非变量缓存拼接/脱离梯度追踪，Q/K/V 投影拿不到经由注意力输出的有效梯度**；每次训练前必须 `clear_kv_cache()`，且 KV 仍被 detach。
3. **LoRA 无注入缝**：模型内部 attention/mlp 结构体均为私有类型，字段为私有 `with_tracing::Linear`（`with_tracing::Linear` 内部包装私有 `inner: candle_nn::Linear`，[`with_tracing.rs#L36-L47`](https://github.com/huggingface/candle/blob/59f8e903ca80a32ea7f8514b39748fc979e69e82/candle-transformers/src/models/with_tracing.rs#L36-L47)）。官方没有 model wrapper / adapter 注入 API（上游 issue [#3652](https://github.com/huggingface/candle/issues/3652)、[#3696](https://github.com/huggingface/candle/issues/3696)、[#3769](https://github.com/huggingface/candle/issues/3769) 全部 open）。

#### 2.1.3 Safetensors 与可训练变量加载（已有能力 + 需注意的细节）

- **Safetensors 读写是现成且类型完整的**：支持 `U8/U32/I16/I32/I64/BF16/F16/F32/F64/F8E4M3` 等 dtype 双向映射（[`safetensors.rs#L22-L64`](https://github.com/huggingface/candle/blob/59f8e903ca80a32ea7f8514b39748fc979e69e82/candle-core/src/safetensors.rs#L22-L64)），保存支持 safetensors crate 的 `serialize_to_file`（[`safetensors.rs#L421-L426`](https://github.com/huggingface/candle/blob/59f8e903ca80a32ea7f8514b39748fc979e69e82/candle-core/src/safetensors.rs#L421-L426)）。
- **多分片 mmap 加载与 dtype 自动转换**：`VarBuilder::from_mmaped_safetensors(paths, dtype, dev)` 接受路径切片，内部用 `MmapedSafetensors::multi(paths)` 建立跨文件 key 路由（[`var_builder.rs#L642-L650`](https://github.com/huggingface/candle/blob/59f8e903ca80a32ea7f8514b39748fc979e69e82/candle-nn/src/var_builder.rs#L642-L650)、[`safetensors.rs#L469`](https://github.com/huggingface/candle/blob/59f8e903ca80a32ea7f8514b39748fc979e69e82/candle-core/src/safetensors.rs#L469-L480)）。`Backend::get` 读取文件后统一执行 `.to_device(dev)?.to_dtype(dtype)`（[`var_builder.rs#L314`](https://github.com/huggingface/candle/blob/59f8e903ca80a32ea7f8514b39748fc979e69e82/candle-nn/src/var_builder.rs#L314)、[`var_builder.rs#L327`](https://github.com/huggingface/candle/blob/59f8e903ca80a32ea7f8514b39748fc979e69e82/candle-nn/src/var_builder.rs#L327)），所以 HF 常见的 BF16 safetensors 可以自动转成 F32 或 BF16 模型权重。此外还有 `from_slice_safetensors` / `from_buffered_safetensors`（单 buffer，适合本地小文件或单 adapter 文件，[`var_builder.rs#L652-L662`](https://github.com/huggingface/candle/blob/59f8e903ca80a32ea7f8514b39748fc979e69e82/candle-nn/src/var_builder.rs#L652-L662)）。
- **关键区分：从 safetensors 直接构建的 `VarBuilder` 返回的是普通 `Tensor`（`is_variable=false`），不是 `Var`，不会产出权重梯度。** Candle 的训练用 `VarBuilder` 是 `VarBuilder::from_varmap(&varmap, dtype, dev)`：它走 `SimpleBackend for VarMap` -> `VarMap::get` 创建 `Var` 并返回内部共享同一 `TensorId`/`is_variable=true` 的 `Tensor` 克隆（[`var_builder.rs#L340-L351`](https://github.com/huggingface/candle/blob/59f8e903ca80a32ea7f8514b39748fc979e69e82/candle-nn/src/var_builder.rs#L340-L351)、[`var_map.rs#L95-L116`](https://github.com/huggingface/candle/blob/59f8e903ca80a32ea7f8514b39748fc979e69e82/candle-nn/src/var_map.rs#L95-L116)、[`variable.rs#L27-L30`](https://github.com/huggingface/candle/blob/59f8e903ca80a32ea7f8514b39748fc979e69e82/candle-core/src/variable.rs#L27-L30)）。
- **把预训练 HF 权重放进 `VarMap` 的可行方法**：
  - `VarMap::load(path)` 只能加载**单个** safetensors 文件，而且遍历 `VarMap` 中已有的每个 key 去文件里 `data.load(name, ...)?`（[`var_map.rs#L43-L54`](https://github.com/huggingface/candle/blob/59f8e903ca80a32ea7f8514b39748fc979e69e82/candle-nn/src/var_map.rs#L43-L54)）：多分片模型直接调用单文件 `load` 会报缺 tensor 错误；LoRA 场景若 `VarMap` 里同时有冻结基座和 adapter key，也不能用只含 adapter 的文件直接 `load`（虽然 `load` 只更新 map 里已有的 key 并在缺失时报错，不是忽略缺失）。
  - `Var::set` 通过 `copy_strided_src` 原样复制字节到目标存储，**不做 dtype cast**：shape 不一致返回 `ShapeMismatchBinaryOp`（[`variable.rs#L130-L151`](https://github.com/huggingface/candle/blob/59f8e903ca80a32ea7f8514b39748fc979e69e82/candle-core/src/variable.rs#L130-L151)），CUDA dtype 不一致走到 `_ => Err(CudaError::InternalError("dtype mismatch in copy_strided op"))`（[`cuda_backend/mod.rs#L2533-L2536`](https://github.com/huggingface/candle/blob/59f8e903ca80a32ea7f8514b39748fc979e69e82/candle-core/src/cuda_backend/mod.rs#L2533-L2536)）。因此用 `VarMap::load` 恢复 checkpoint 前必须确保文件 dtype 与 `Var` dtype 完全一致。
  - **推荐做法（源码支持）**：预先用 `MmapedSafetensors::multi` 读出每个权重 `tensor.to_device(dev)?.to_dtype(dtype)?`，调用 `Var::from_tensor(&t)?` 转成变量，然后通过 `varmap.data().lock().unwrap().insert(name, var)` 预填充 `VarMap`（`VarMap::data()` 公开返回 `&Mutex<HashMap<String, Var>>`，[`var_map.rs#L118-L120`](https://github.com/huggingface/candle/blob/59f8e903ca80a32ea7f8514b39748fc979e69e82/candle-nn/src/var_map.rs#L118-L120)）；之后 `VarBuilder::from_varmap` 查询已存在的 key 时直接返回该变量而**不会触发随机初始化**（[`var_map.rs#L105-L111`](https://github.com/huggingface/candle/blob/59f8e903ca80a32ea7f8514b39748fc979e69e82/candle-nn/src/var_map.rs#L105-L111)）。或者构建 `HashMap<String, Tensor>` 用 `VarBuilder::from_tensors`（同设备同 dtype 时 `to_device`/`to_dtype` 都直接 `self.clone()` 返回，保留 `TensorId` 与变量标记，[`tensor.rs#L2396-L2399`](https://github.com/huggingface/candle/blob/59f8e903ca80a32ea7f8514b39748fc979e69e82/candle-core/src/tensor.rs#L2396-L2399)、[`tensor.rs#L2481-L2484`](https://github.com/huggingface/candle/blob/59f8e903ca80a32ea7f8514b39748fc979e69e82/candle-core/src/tensor.rs#L2481-L2484)）。原型中应用单元测试验证 `Var` 的 `id()` 与模型内部权重 `Tensor::id()` 一致。
  - `Var` 本身也支持 `set_one`（按名单个写回，[`var_map.rs#L57-L69`](https://github.com/huggingface/candle/blob/59f8e903ca80a32ea7f8514b39748fc979e69e82/candle-nn/src/var_map.rs#L57-L69)）。

### 2.2 Autodiff

#### 2.2.1 Autodiff 机制本身（已有能力）

- **变量追踪模型**：`Var` 是对内层 `Tensor` 的可变包装（`Tensor` 自身不可变），创建时 `is_variable=true`（[`variable.rs#L1-L30`](https://github.com/huggingface/candle/blob/59f8e903ca80a32ea7f8514b39748fc979e69e82/candle-core/src/variable.rs#L1-L30)）。普通 `Tensor` 若由 `Var` 经由带反向的算子派生，`BackpropOp` 记录计算图（`BackpropOp::new1/new2` 检查 `arg.track_op()`，而 `track_op()` 为 `self.is_variable || self.op.is_some()`，[`op.rs#L1100-L1122`](https://github.com/huggingface/candle/blob/59f8e903ca80a32ea7f8514b39748fc979e69e82/candle-core/src/op.rs#L1100-L1122)、[`tensor.rs#L592-L596`](https://github.com/huggingface/candle/blob/59f8e903ca80a32ea7f8514b39748fc979e69e82/candle-core/src/tensor.rs#L592-L596)）。
- **backward 语义**：`Tensor::backward()` 返回 `GradStore`（按 `TensorId` 索引的 `HashMap`）（[`backprop.rs#L165-L188`](https://github.com/huggingface/candle/blob/59f8e903ca80a32ea7f8514b39748fc979e69e82/candle-core/src/backprop.rs#L165-L188)、[`backprop.rs#L734-L809`](https://github.com/huggingface/candle/blob/59f8e903ca80a32ea7f8514b39748fc979e69e82/candle-core/src/backprop.rs#L734-L809)）。反向传播中默认对每个上游梯度调用 `.detach()`（[`backprop.rs#L181-L186`](https://github.com/huggingface/candle/blob/59f8e903ca80a32ea7f8514b39748fc979e69e82/candle-core/src/backprop.rs#L181-L186)），即默认只支持一阶梯度；设环境变量 `CANDLE_GRAD_DO_NOT_DETACH=1`（在线程局部变量首次初始化时读取一次）可保留反向图的依赖关系（[`backprop.rs#L17-L26`](https://github.com/huggingface/candle/blob/59f8e903ca80a32ea7f8514b39748fc979e69e82/candle-core/src/backprop.rs#L19-L28)）。源码注释明确二阶导数暂不在支持范围内（[`backprop.rs#L178-L180`](https://github.com/huggingface/candle/blob/59f8e903ca80a32ea7f8514b39748fc979e69e82/candle-core/src/backprop.rs#L178-L180)）。`GradStore::extend` 会把另一个 `GradStore` 的同名梯度相加并按同样规则 detach，可直接用于微批次梯度累积（[`backprop.rs#L779-L797`](https://github.com/huggingface/candle/blob/59f8e903ca80a32ea7f8514b39748fc979e69e82/candle-core/src/backprop.rs#L781-L797)）。
- **LLM 关键算子的反向覆盖**：
  - `Matmul`：反向 `grad.matmul(&rhs.t())` 与 `lhs.t().matmul(&grad)`（[`backprop.rs#L459-L470`](https://github.com/huggingface/candle/blob/59f8e903ca80a32ea7f8514b39748fc979e69e82/candle-core/src/backprop.rs#L459-L470)）。`Tensor::t()` 对 rank>=2 张量交换最后两维（[`tensor.rs#L2278-L2289`](https://github.com/huggingface/candle/blob/59f8e903ca80a32ea7f8514b39748fc979e69e82/candle-core/src/tensor.rs#L2278-L2289)），CUDA matmul 支持 strided-batched GEMM（见 2.4）。注意 `Linear` 在 3D 连续输入时先 reshape 成 2D 再 matmul（[`linear.rs#L58-L63`](https://github.com/huggingface/candle/blob/59f8e903ca80a32ea7f8514b39748fc979e69e82/candle-nn/src/linear.rs#L58-L63)）。
  - `Embedding` forward 用 `index_select`（[`embedding.rs#L29-L35`](https://github.com/huggingface/candle/blob/59f8e903ca80a32ea7f8514b39748fc979e69e82/candle-nn/src/embedding.rs#L29-L35)），`IndexSelect` 反向用 `index_add`（[`backprop.rs#L453-L458`](https://github.com/huggingface/candle/blob/59f8e903ca80a32ea7f8514b39748fc979e69e82/candle-core/src/backprop.rs#L453-L458)）；`Gather` 反向用 `scatter_add`（[`backprop.rs#L423-L426`](https://github.com/huggingface/candle/blob/59f8e903ca80a32ea7f8514b39748fc979e69e82/candle-core/src/backprop.rs#L423-L426)）。Embedding 词表梯度在大词表（Qwen ~151k、Llama3 128k）上的 `index_add`/`scatter_add` CUDA 性能与确定性需原型实测。
  - `ToDType`、`ToDevice`、`Transpose`、`Permute`、`Reshape`、`Cat`、`Narrow`、`SliceScatter0`、`Broadcast`、reduce `Sum/Max/Min`、`Silu`、`Gelu`、`GeluErf`、`Exp`、`Log`、`Sqr`、`Sqrt`、四则运算、`WhereCond` 均有反向分支（[`backprop.rs#L459-L725`](https://github.com/huggingface/candle/blob/59f8e903ca80a32ea7f8514b39748fc979e69e82/candle-core/src/backprop.rs#L459-L725)）。
  - `loss::cross_entropy` = 可微组合式 `ops::log_softmax` + `gather` + `sum_all` + `affine`（[`loss.rs#L31-L46`](https://github.com/huggingface/candle/blob/59f8e903ca80a32ea7f8514b39748fc979e69e82/candle-nn/src/loss.rs#L34-L47)、[`ops.rs#L31-L38`](https://github.com/huggingface/candle/blob/59f8e903ca80a32ea7f8514b39748fc979e69e82/candle-nn/src/ops.rs#L31-L38)），log-softmax 本身可微。但 **`nll` 直接对所有 target 位置求和并除以固定 `b_sz`**（[`loss.rs#L14-L32`](https://github.com/huggingface/candle/blob/59f8e903ca80a32ea7f8514b39748fc979e69e82/candle-nn/src/loss.rs#L14-L32)），**不支持 `ignore_index`（如 HF/PyTorch 的 `-100`）**：SFT 的 prompt mask / padding mask 必须由 Zerus 自行在 logits/target/权重掩码层处理并归一化有效 token 数，不能直接喂带 `-100` 的 label 给 `cross_entropy`（`u32` target 传入负值转换也会出问题）。

#### 2.2.2 阻塞项 A：融合算子 `no_bwd` 导致静默断梯度

这是本研究对 Candle 训练可行性影响最大的发现，且已获上游官方追踪 issue 证实：

1. **`apply_op*_no_bwd` 的语义**：`apply_op1_no_bwd` 直接返回 `BackpropOp::none()`（[`custom_op.rs#L157-L160`](https://github.com/huggingface/candle/blob/59f8e903ca80a32ea7f8514b39748fc979e69e82/candle-core/src/custom_op.rs#L157-L160)），而 `BackpropOp::none()` 就是 `BackpropOp(None)`（[`op.rs#L1096-L1098`](https://github.com/huggingface/candle/blob/59f8e903ca80a32ea7f8514b39748fc979e69e82/candle-core/src/op.rs#L1096-L1098)）。`backward()` 的 `sorted_nodes` 遍历依赖 `node.op()` 是否为 `Some`；`BackpropOp(None)` 且非 `Var` 的节点被当作无梯度叶节点，根本不进拓扑遍历（[`backprop.rs#L40-L53`](https://github.com/huggingface/candle/blob/59f8e903ca80a32ea7f8514b39748fc979e69e82/candle-core/src/backprop.rs#L40-L53)）。因此**梯度流到这里就静默终止，不会抛错**。
2. **具体受影响的 `candle-nn` 函数与源码位置**：

| 函数 | `no_bwd` 调用位置 | 是否实现 `bwd` | 现成可微替代（非融合慢速路径） |
| --- | --- | --- | --- |
| `ops::softmax_last_dim` | [`ops.rs#L437-L439`](https://github.com/huggingface/candle/blob/59f8e903ca80a32ea7f8514b39748fc979e69e82/candle-nn/src/ops.rs#L437-L439) | 无（`SoftmaxLastDim` 只有 fwd） | `ops::softmax(xs, D::Minus1)`：用 `max_keepdim`/`exp`/`sum_keepdim`/`broadcast_div` 组合，可微（[`ops.rs#L22-L29`](https://github.com/huggingface/candle/blob/59f8e903ca80a32ea7f8514b39748fc979e69e82/candle-nn/src/ops.rs#L22-L29)）。建议先 `.to_dtype(F32)` 再 softmax。 |
| `ops::rms_norm` | [`ops.rs#L674-L685`](https://github.com/huggingface/candle/blob/59f8e903ca80a32ea7f8514b39748fc979e69e82/candle-nn/src/ops.rs#L674-L685) | 无（`RmsNorm` `CustomOp2` 无 `bwd`） | `ops::rms_norm_slow`：F32 中间计算 + 基础算子，可微（[`ops.rs#L661-L672`](https://github.com/huggingface/candle/blob/59f8e903ca80a32ea7f8514b39748fc979e69e82/candle-nn/src/ops.rs#L661-L672)）；或直接用基础算子自写。 |
| `RmsNorm`（`Module`） | `xs.is_contiguous()` 时路由到 `ops::rms_norm`（[`layer_norm.rs#L219-L226`](https://github.com/huggingface/candle/blob/59f8e903ca80a32ea7f8514b39748fc979e69e82/candle-nn/src/layer_norm.rs#L219-L226)） | 连续输入时无反向 | 非连续输入走 `LayerNorm::forward`（`remove_mean=false` 分支）的慢速可微组合（[`layer_norm.rs#L116-L142`](https://github.com/huggingface/candle/blob/59f8e903ca80a32ea7f8514b39748fc979e69e82/candle-nn/src/layer_norm.rs#L116-L142)）；训练代码更稳妥的做法是直接调 `rms_norm_slow`，不依赖内存布局分叉。 |
| `rotary_emb::rope`（以及 `rope_i`、`rope_thd`） | [`rotary_emb.rs#L555-L580`](https://github.com/huggingface/candle/blob/59f8e903ca80a32ea7f8514b39748fc979e69e82/candle-nn/src/rotary_emb.rs#L555-L580)（第 580 行 `apply_op3_no_bwd`） | `rotary_emb.rs` 全文无任何 `fn bwd` | `rotary_emb::rope_slow`：`cat`/`narrow`/`broadcast_mul`/`rotate_half` 基础算子组合，可微（[`rotary_emb.rs#L583-L599`](https://github.com/huggingface/candle/blob/59f8e903ca80a32ea7f8514b39748fc979e69e82/candle-nn/src/rotary_emb.rs#L583-L599)）。 |
| `ops::sdpa` | [`ops.rs#L1308-L1322`](https://github.com/huggingface/candle/blob/59f8e903ca80a32ea7f8514b39748fc979e69e82/candle-nn/src/ops.rs#L1308-L1322)（`apply_op3_no_bwd`） | 无 | 无官方融合可微替代，用 `matmul` + 可微 `softmax` 自写。上游 #4214 也确认 `ops::sdpa` 无 backward。 |

3. **预置 Qwen/Llama 模型中触发的具体位置**：
   - `llama.rs`：非 flash 分支执行 `candle_nn::ops::softmax_last_dim(&att)`（[`llama.rs#L349`](https://github.com/huggingface/candle/blob/59f8e903ca80a32ea7f8514b39748fc979e69e82/candle-transformers/src/models/llama.rs#L349)），RoPE 调用 `candle_nn::rotary_emb::rope`（[`llama.rs#L264-L268`](https://github.com/huggingface/candle/blob/59f8e903ca80a32ea7f8514b39748fc979e69e82/candle-transformers/src/models/llama.rs#L264-L267)），block 归一化用 `with_tracing::RmsNorm`（内部 `candle_nn::RmsNorm`，连续输入走无反向路径，forward 中直接调用 `self.rms_1.forward`/`self.rms_2.forward`（[`llama.rs#L445-L448`](https://github.com/huggingface/candle/blob/59f8e903ca80a32ea7f8514b39748fc979e69e82/candle-transformers/src/models/llama.rs#L445-L448)））。后果：注意力 `softmax` 之后的 `att` 梯度不会流向 Q、K；RoPE 无反向；RMSNorm 及其 `weight` 参数在输入连续时无梯度。由于残差连接（`xs + residual`）和 V/O/MLP/embedding 仍在可微图上，`loss.backward()` 会成功返回、部分参数（如 MLP、`v_proj`、`o_proj`、`lm_head`、embedding）确实会更新，训练看起来“正常在跑”，但 Q/K/RMSNorm 梯度缺失或部分错误——这比直接报错更危险。
   - `qwen2.rs`：RoPE 同样调用 `candle_nn::rotary_emb::rope(&q.contiguous()?, ...)`（[`qwen2.rs#L74-L77`](https://github.com/huggingface/candle/blob/59f8e903ca80a32ea7f8514b39748fc979e69e82/candle-transformers/src/models/qwen2.rs#L74-L77)），注意力 softmax 用 `softmax_last_dim`（[`qwen2.rs#L203`](https://github.com/huggingface/candle/blob/59f8e903ca80a32ea7f8514b39748fc979e69e82/candle-transformers/src/models/qwen2.rs#L203)），RMSNorm 同样受影响。
   - `qwen3.rs`：RoPE 同样调 `candle_nn::rotary_emb::rope`（[`qwen3.rs#L66-L67`](https://github.com/huggingface/candle/blob/59f8e903ca80a32ea7f8514b39748fc979e69e82/candle-transformers/src/models/qwen3.rs#L66-L67)），标准注意力 fallback 用 `softmax_last_dim`（[`qwen3.rs#L345`](https://github.com/huggingface/candle/blob/59f8e903ca80a32ea7f8514b39748fc979e69e82/candle-transformers/src/models/qwen3.rs#L345)），且前面还有 `ConcatKvCache` 对 K/V 的 `.detach()`。综合起来，`qwen3` 标准注意力路径中 Q/K/V 几乎都无法收到经注意力的完整训练梯度。

4. **上游一手佐证（issues & PRs 实时状态，2026-12-24 核对）**：
   - 官方追踪 issue **[#4214](https://github.com/huggingface/candle/issues/4214)**（`Tracking: training through the fused candle-nn ops`，2026-12-04 创建，open）原文明确写出：*“The fused ops in candle-nn (`softmax_last_dim`, `rms_norm`, `layer_norm`, `rope`, `rope_i`, `rope_thd`) have no backward. `loss.backward()` returns Ok and nothing before the op gets a gradient. No error, no warning. `RmsNorm` and `LayerNorm` route into them, so this reaches nearly every model when fine-tuning.”* 并指出 `#3752` 中 192 个 GPT-2 LoRA 参数在 200 步后保持不变。
   - 长期未修的 issue：[#2168](https://github.com/huggingface/candle/issues/2168)（`No backward pass for RmsNorm if tensor is contiguous`，2024-05-07 创建，open）、[#2977](https://github.com/huggingface/candle/issues/2977)（`LayerNorm` 连续且 `remove_mean=true` 无反向，2025-06-01 创建，open）。
   - 修复 PR **截至 2026-12-24 仍全部 open、未合并**：
     - [#3823](https://github.com/huggingface/candle/pull/3823)（`Give the fused softmax_last_dim and layer_norm an analytic backward`）
     - [#4207](https://github.com/huggingface/candle/pull/4207)（`Fix RmsNorm silently dropping gradients`）
     - [#3612](https://github.com/huggingface/candle/pull/3612)（`Add backward pass to fused rope kernels`，2026-06-12 创建）
   - 我们也直接检查了 `origin/main`（`e3e84bd`）上的源码：`ops.rs` 第 438、684 行仍为 `apply_op1_no_bwd` / `apply_op2_no_bwd`，`rotary_emb.rs` 依旧无 `bwd`——说明即便选 `main` 也不能直接解决。
   - 补充：#4214 还列出了同一融合 kernel 的精度问题 PR（#4212 CPU half softmax 计算精度、#4213 CUDA f64 norm 统计精度），在修复合并前，融合算子的数值行为也应视作未定型。

#### 2.2.3 阻塞项 B：`flash-attn` 无 backward

- `candle-flash-attn` 的 `FlashAttn` 实现了 `candle::CustomOp3`，只提供 `name`、`cpu_fwd`（报错）和 `cuda_fwd`（仅支持 `F16`/`BF16`），**没有重写默认的 `bwd`**（[`candle-flash-attn/src/lib.rs#L223-L255`](https://github.com/huggingface/candle/blob/59f8e903ca80a32ea7f8514b39748fc979e69e82/candle-flash-attn/src/lib.rs#L223-L255)）。`CustomOp3` trait 默认 `bwd` 返回 `Err(crate::Error::BackwardNotSupported { op: self.name() })`（[`custom_op.rs#L143-L153`](https://github.com/huggingface/candle/blob/59f8e903ca80a32ea7f8514b39748fc979e69e82/candle-core/src/custom_op.rs#L143-L153)），`backward` 遇到 `CustomOp3` 直接 `c.bwd(...)?` 向上传播错误（[`backprop.rs#L681-L690`](https://github.com/huggingface/candle/blob/59f8e903ca80a32ea7f8514b39748fc979e69e82/candle-core/src/backprop.rs#L681-L690)）。
- 与上一节不同，这里如果进入反向图会**直接报错终止**（除非输入本身不 `track_op()` 被图优化掉，但 `q/k/v` 来自可训练投影时会 `track_op`）。
- `llama.rs` 在 `use_flash_attn=true` 时走 `candle_flash_attn::flash_attn`（[`llama.rs#L245-L253`](https://github.com/huggingface/candle/blob/59f8e903ca80a32ea7f8514b39748fc979e69e82/candle-transformers/src/models/llama.rs#L245-L253)、[`llama.rs#L329-L335`](https://github.com/huggingface/candle/blob/59f8e903ca80a32ea7f8514b39748fc979e69e82/candle-transformers/src/models/llama.rs#L329-L335)）。
- `qwen3.rs` 更严重：开启 `flash-attn` feature 后，只要不在 CPU 上就无条件走 `forward_flash_attn`（[`qwen3.rs#L231-L240`](https://github.com/huggingface/candle/blob/59f8e903ca80a32ea7f8514b39748fc979e69e82/candle-transformers/src/models/qwen3.rs#L231-L240)），连调用方关闭 `use_flash_attn` 的选择都没有。另外 `qwen3` 在未开启 `flash-attn` 时 CPU 默认走 `cpu_flash` 内核（[`qwen3.rs#L231-L234`](https://github.com/huggingface/candle/blob/59f8e903ca80a32ea7f8514b39748fc979e69e82/candle-transformers/src/models/qwen3.rs#L231-L234)），CPU 训练验证同样建议绕开默认 dispatcher 自写可微注意力。
- 上游 issue **[#4047](https://github.com/huggingface/candle/issues/4047)**（`Implement backward pass for flash attention`，2026-10-19 创建，open）要求实现 flash attention 反向；作者也指出当前行为给训练排错造成困难。检索 `repo:huggingface/candle type:pr is:open "flash attention backward"` 没有对应的 flash-attn backward 实现 PR（唯一命中为不相关的 auto-model PR #3439）。结论：**在 Candle 官方代码中不存在可微的 CUDA Flash Attention 实现**，训练只能用非融合的 `matmul + softmax`（自写可微注意力，显存占用为 O(B*H*S²) 级别，需关注长序列显存与性能）或未来自行集成外部 CUDA 反向 kernel（成本大、无现成 crate 支持）。

### 2.3 Optimizer、LR Scheduler 与梯度控制

#### 2.3.1 内置 Optimizer（基础更新已有能力，完整训练状态与功能需自行扩展）

`candle-nn/src/optim.rs` 全文只有 201 行，仅提供 `SGD` 和 `AdamW` 两个实现（[`optim.rs#L1-L201`](https://github.com/huggingface/candle/blob/59f8e903ca80a32ea7f8514b39748fc979e69e82/candle-nn/src/optim.rs#L1-L201)）。

- **`Optimizer` trait 接口**（[`optim.rs#L5-L29`](https://github.com/huggingface/candle/blob/59f8e903ca80a32ea7f8514b39748fc979e69e82/candle-nn/src/optim.rs#L5-L29)）：
  - 关联类型 `Config`；`new(vars: Vec<Var>, config)`、`step(&mut self, grads: &GradStore)`、`learning_rate()`、`set_learning_rate(lr)`。
  - 默认方法 `backward_step(&loss)`（直接 `loss.backward()?` 后 `step(&grads)`，不含梯度累积、裁剪或 all-reduce）、`from_slice`、`empty`。
  - 注意 trait 声明为 `pub trait Optimizer: Sized`（不能作为 `dyn Optimizer` trait object 使用，原型中要么泛型、要么枚举封装或定义自己的 trait）。
  - **没有任何 optimizer state（`state_dict` / `load_state_dict` / `save` / `load`）方法**，也没有 param group 结构（`new` 只接收扁平 `Vec<Var>`）。多参数组（如 decay / no-decay 分组不同 weight decay，或不同 LR）需要自行实例化多个 Optimizer 或自建 Optimizer。
- **`SGD`**：源码注释明确 `Contrary to the PyTorch implementation of SGD, this version does not support momentum.`（[`optim.rs#L31-L38`](https://github.com/huggingface/candle/blob/59f8e903ca80a32ea7f8514b39748fc979e69e82/candle-nn/src/optim.rs#L31-L38)）。实现为 `theta = theta - lr * grad`，无 momentum、无 weight decay、无 nesterov（[`optim.rs#L58-L65`](https://github.com/huggingface/candle/blob/59f8e903ca80a32ea7f8514b39748fc979e69e82/candle-nn/src/optim.rs#L58-L65)）。只接受 `var.dtype().is_float()` 的变量。提供 `into_inner` 和 `push`。
- **`AdamW`**：
  - `ParamsAdamW` 字段为 `lr`（默认 0.001）、`beta1`（0.9）、`beta2`（0.999）、`eps`（1e-8）、`weight_decay`（0.01）（[`optim.rs#L82-L101`](https://github.com/huggingface/candle/blob/59f8e903ca80a32ea7f8514b39748fc979e69e82/candle-nn/src/optim.rs#L82-L101)）。`set_params` / `params` 只能整体替换/读取超参结构，不含运行时状态（[`optim.rs#L194-L200`](https://github.com/huggingface/candle/blob/59f8e903ca80a32ea7f8514b39748fc979e69e82/candle-nn/src/optim.rs#L194-L200)）。
  - 内部结构 `VarAdamW { var, first_moment: Var, second_moment: Var }` 与 `AdamW { vars: Vec<VarAdamW>, step_t: usize, params }` 均私有，`first_moment`/`second_moment` 字段私有（[`optim.rs#L103-L115`](https://github.com/huggingface/candle/blob/59f8e903ca80a32ea7f8514b39748fc979e69e82/candle-nn/src/optim.rs#L103-L115)）。`AdamW` 外部只有 `new_lr`、`params`、`set_params` 三个额外方法，**拿不到 `m`、`v`、`step_t`，也改不了 `step_t`**。
  - **moment 与 bias correction 精度细节**：`first_moment` 和 `second_moment` 在初始化时用 `var.dtype()` 创建（[`optim.rs#L125-L135`](https://github.com/huggingface/candle/blob/59f8e903ca80a32ea7f8514b39748fc979e69e82/candle-nn/src/optim.rs#L125-L135)）。因此若 Full SFT 模型权重是 BF16，`m` 和 `v` 也是 BF16——低精度二阶矩在 `beta2=0.999` 下容易损失精度或下溢，且 `theta` 更新直接在 BF16 参数上做（`theta - lr * adjusted_grad`），存在小更新被舍入丢失（swamping）风险。PyTorch/LLaMA-Factory 混合精度 Full SFT 通常保留 F32 master weights 或至少 F32 moments，Candle 内置 AdamW 不做这层转换（除非模型权重本身就是 F32 而靠 autocast——但 Candle 也没有 autocast 机制，见 2.4）。这是 Full SFT BF16 数值精度上需要自行扩展（F32 moments + F32 master 权重）或严格实测验证的点。
  - `step` 公式为 decoupled weight decay：先算 `next_m = m*beta1 + g*(1-beta1)`、`next_v = v*beta2 + g^2*(1-beta2)`，bias correction `scale_m = 1/(1-beta1^t)`、`scale_v = 1/(1-beta2^t)`（`step_t` 先自增，所以首次 step `t=1`），`next_theta = theta*(1 - lr*weight_decay) - lr * (m_hat / (sqrt(v_hat) + eps))`（[`optim.rs#L152-L182`](https://github.com/huggingface/candle/blob/59f8e903ca80a32ea7f8514b39748fc979e69e82/candle-nn/src/optim.rs#L152-L182)）。公式与标准 AdamW 一致。
  - 参数跳过逻辑：`if let Some(g) = grads.get(theta)`（[`optim.rs#L165`](https://github.com/huggingface/candle/blob/59f8e903ca80a32ea7f8514b39748fc979e69e82/candle-nn/src/optim.rs#L165)）——没有梯度的参数跳过且不推进它自己的 moment，但 **`step_t` 全局统一自增**；对 LoRA 冻结权重如果把它们放进 `varmap.all_vars()`，虽然 `SGD/AdamW` 会过滤非 float，但对 float 的冻结权重若不在 `GradStore` 里则跳过更新，却仍在 `m`/`v` 分配空间并参与全局 `step_t`——**不应把冻结基座权重传给优化器，只传可训练 `Var`**。
- **上游相关 PR（补充证据）**：PR **[#3819](https://github.com/huggingface/candle/pull/3819)**（`candle-nn: add AdamW::step_t, set_step_t and moments so training runs can be checkpointed`，2026-08-01 创建）截至 2026-12-24 查询时 `state=open, merged=null`。其 PR 描述也独立确认：*“`VarMap::save` and `VarMap::load` serialize model weights. They do not serialize optimizer state, and with `AdamW` there is currently no way to reach it.”*，并说明恢复后 `m`、`v` 归零、`t` 重置为 1 会破坏 bias correction 连续性。

#### 2.3.2 LR Scheduler、梯度裁剪、梯度累积（需自行扩展）

- **LR Scheduler**：`candle-nn` 无任何学习率调度模块（`lib.rs` 模块列表中没有 `scheduler`，见 [`candle-nn/src/lib.rs`](https://github.com/huggingface/candle/blob/59f8e903ca80a32ea7f8514b39748fc979e69e82/candle-nn/src/lib.rs)）。`candle-transformers` 里的 `schedulers` 仅存在于 `stable_diffusion` 与 `z_image`（扩散模型采样噪声调度器，与大模型 SFT 的 LR schedule 无关）。搜索 `cosine`/`warmup` 在 `candle-nn/src` 无 LR scheduler 命中。因此 cosine with warmup / linear schedule 必须由 Zerus 自己按 step 计算并用 `set_learning_rate`（或自有 Optimizer 的 lr 字段）设置；状态本身只需记录 `step` 即可纯函数重建。
- **梯度裁剪**：`candle-core` / `candle-nn` 没有 `clip_grad_norm` 之类的函数（源码 grep 无 `clip_grad`/`clip_by`）。`Tensor` 提供 `norm()`（[`tensor.rs#L1453`](https://github.com/huggingface/candle/blob/59f8e903ca80a32ea7f8514b39748fc979e69e82/candle-core/src/tensor.rs#L1453)）和 `sqr`、`sum_all`、`sqrt`，可在 `step` 前遍历可训练参数的梯度计算全局 L2 norm、求缩放因子并对梯度张量 `affine` 缩放后写回 `GradStore`（`GradStore::remove`/`insert` 公开，[`backprop.rs#L754-L766`](https://github.com/huggingface/candle/blob/59f8e903ca80a32ea7f8514b39748fc979e69e82/candle-core/src/backprop.rs#L754-L766)）。多卡场景下全局梯度范数计算必须在 NCCL all-reduce 之后进行。
- **梯度累积**：`Optimizer` 无内置 accumulation steps；可用 `GradStore::extend`（或自建 `HashMap<TensorId, Tensor>` 累加器）累加多个 micro-batch 的 `loss.backward()?` 结果，最后一次 step 前统一做平均缩放、（DDP all-reduce）、裁剪与 `opt.step(&grads)`。注意 `Opt::step` 每次调用都会令 `AdamW.step_t += 1`，所以**只在累积窗口边界调用一次 `opt.step`**，中间 micro-batch 只做前向/反向与梯度累加，不做优化器步进。
- **验证集前向内存开销（证据引用）**：官方 `llama2-c` 训练示例在验证 loss 旁留了 TODO：`TODO: Add a way to deactivate the backprop graph tracking when computing the validation loss.`（[`llama2-c/training.rs#L54-L57`](https://github.com/huggingface/candle/blob/59f8e903ca80a32ea7f8514b39748fc979e69e82/candle-examples/examples/llama2-c/training.rs#L54-L57)）。Candle 没有 PyTorch 的 `torch.no_grad()` / inference mode 上下文开关；由于反向图只在 `track_op()` 为真时创建，对派生张量调用 `.detach()` 可以截断上游反向图（[`tensor.rs#L2378-L2390`](https://github.com/huggingface/candle/blob/59f8e903ca80a32ea7f8514b39748fc979e69e82/candle-core/src/tensor.rs#L2378-L2390)），但模型内部嵌入/线性层直接从共享 `Var` 权重派生时仍会挂接 `BackpropOp`（每次前向分配记录反向算子的结构体开销，梯度本身在不调用 `backward()` 时不计算，且 `loss` 被释放后中间张量也释放）。若自建模型层，可在前向中显式区分 train/eval 或使用非 `Var` 权重视图来降低验证开销——这是原型可顺手优化的小点。

### 2.4 CUDA 后端、数值精度与内存相关机制

- **cuBLAS GEMM 与 dtype 支持**：CUDA `matmul` 对 BF16、F16、F32、F64 分别调用 `gemm_strided_batched_bf16/f16/f32/f64`（[`cuda_backend/mod.rs#L2267-L2294`](https://github.com/huggingface/candle/blob/59f8e903ca80a32ea7f8514b39748fc979e69e82/candle-core/src/cuda_backend/mod.rs#L2267-L2294)），支持 batched 张量与 transpose/strided 布局（`gemm_config` 处理 strides）。`cudarc` features 同时包含 `cublas` 与 `cublaslt`。
- **BF16 硬件能力探测不准确**：`Device::supports_bf16()` 对 `Self::Cuda(_)` 直接返回 `true`，不检查具体 GPU compute capability（[`device.rs#L323-L327`](https://github.com/huggingface/candle/blob/59f8e903ca80a32ea7f8514b39748fc979e69e82/candle-core/src/device.rs#L323-L327)）。Phase 1 正式目标若是现代 NVIDIA 数据中心/消费卡（Ampere sm80+ 起）通常没问题，但代码不应拿 `supports_bf16()` 当硬件 BF16 能力门禁；Zerus 自己应通过 CUDA device properties 校验 sm80+（cuBLAS BF16 GEMM 在 < sm80 上支持受限）。
- **Reduced precision 开关默认保守**：`MM_F32_REDUCED_PRECISION`（TF32 for F32 GEMM）、`MM_F16_REDUCED_PRECISION`、`MM_BF16_REDUCED_PRECISION` 默认均为 `false`（[`cuda_backend/mod.rs#L2540-L2584`](https://github.com/huggingface/candle/blob/59f8e903ca80a32ea7f8514b39748fc979e69e82/candle-core/src/cuda_backend/mod.rs#L2541-L2584)）。即默认 F32 matmul 不开 TF32 加速。与 LLaMA-Factory/PyTorch 对比 loss 或吞吐量时，需要显式对齐 PyTorch 侧的 TF32 / cuBLAS reduced precision 设置，否则数值和吞吐基准不对齐。
- **无 autocast / 混合精度引擎**：Candle 没有 PyTorch AMP 那样的 autocast cast 上下文。混合精度要靠模型代码显式 `.to_dtype(...)`（如 `llama.rs` 非 flash 注意力把 Q/K/V 提升到 F32 计算注意力分数与 softmax 再 cast 回原 dtype，[`llama.rs#L336-L351`](https://github.com/huggingface/candle/blob/59f8e903ca80a32ea7f8514b39748fc979e69e82/candle-transformers/src/models/llama.rs#L336-L351)——这个 F32 中间计算本身是数值友好的设计，问题只出在最后的 `softmax_last_dim` 无反向）。`qwen2.rs` 标准注意力则直接在当前 dtype（如 BF16）下做 `query_states.matmul(&key_states.transpose(2, 3)?)` 与 `softmax_last_dim`（[`qwen2.rs#L199-L205`](https://github.com/huggingface/candle/blob/59f8e903ca80a32ea7f8514b39748fc979e69e82/candle-transformers/src/models/qwen2.rs#L199-L205)），没有像 `llama.rs` 那样提升到 F32。Zerus 自建模型层时应统一在 F32 下计算 attention scores 与 softmax。
- **激活重算（Activation / Gradient Checkpointing）缺失**：在 `candle-core/src` 与 `candle-nn/src` 中搜索 `gradient_checkpoint` / `activation_checkpoint` / `recompute` 无实现（只有无关的 `Precompute` 注释）。没有官方的 `checkpoint(|| ...)` 闭包重算 API。由于：
  1. Candle 前向计算图会持有中间激活直到 `backward()` 完成（DAG 节点持有输入 `Tensor` 引用）；
  2. 非融合可微注意力 `matmul + softmax` 相比 Flash-Attention 需要保留更大的 `(B, H, S, S)` 注意力矩阵（或者采用分块重算）；
  3. Full SFT 还有 AdamW `m` + `v` 两份额外显存（若 F32 moments 则每参数额外 8 字节），
  在中等以上模型（如 3B/7B）和长序列 Full SFT 时，**没有激活重算的显存压力与实现工作量是必须正视的缺口**。利用 `Var`/`Tensor` 原语理论上可以自写按 block 重算的反向流程（例如每个 block 前向用 `detach()` 截断外层图、外层 backward 到 block 输出梯度后再重放该 block 内层前向并 `backward`），但 Candle 没有现成工具帮你调度多次 `backward` 和 `GradStore` 合并，属于较高复杂度扩展，必须在原型中实测验证。
- **CUDA Graph / 其他**：`CudaDevice` 暴露了 `enable_cuda_graph_htod_cache` 等接口（[`cuda_backend/device.rs#L92`](https://github.com/huggingface/candle/blob/59f8e903ca80a32ea7f8514b39748fc979e69e82/candle-core/src/cuda_backend/device.rs#L92)），但无面向 LLM 训练循环的 CUDA Graph capture/replay 封装。原型阶段不必纳入。

### 2.5 NCCL 与单机数据并行（1/2/4/8 卡）

#### 2.5.1 Candle 官方提供的能力现状

1. **`candle-core` 无分布式封装模块**：`candle-core/src` 目录下没有 `distributed` 目录或文件；整个 `candle-core` 中 `nccl` 仅出现两处：`Cargo.toml` 的 feature 定义 `nccl = ["cuda", "cudarc/nccl"]`（[`candle-core/Cargo.toml#L52`](https://github.com/huggingface/candle/blob/59f8e903ca80a32ea7f8514b39748fc979e69e82/candle-core/Cargo.toml#L52)）和 `lib.rs` 文档列表里的一行描述（`//! - Distributed computing (NCCL).`）。在 `candle-core/src` 和 `candle-nn/src` 中 grep `nccl`、`Comm`、`all_reduce` 均无集合通信 API。该结论在最新 `origin/main`（`e3e84bd`）上也成立（`git grep -i nccl origin/main -- candle-core/src/` 仅命中 `lib.rs` 文档行）。
2. **唯一官方 NCCL 示例 `llama_multiprocess` 是 Tensor Parallel 推理示例，且当前源码无法编译**：
   - Cargo 配置要求 `required-features = ["cuda", "nccl", "flash-attn"]`（[`candle-examples/Cargo.toml#L100-L102`](https://github.com/huggingface/candle/blob/59f8e903ca80a32ea7f8514b39748fc979e69e82/candle-examples/Cargo.toml#L100-L102)）；`nccl` feature 在 examples 中同样只是 `["cuda", "cudarc/nccl", "dep:half"]`（[`candle-examples/Cargo.toml#L88`](https://github.com/huggingface/candle/blob/59f8e903ca80a32ea7f8514b39748fc979e69e82/candle-examples/Cargo.toml#L88)）。
   - **并行模式是 TP（张量并行），不是 DP**：示例自定义 `TensorParallelColumnLinear`（沿 dim 0 切权重）和 `TensorParallelRowLinear`（沿 dim 1 切权重）并使用 `ShardedSafeTensors` 加载权重分片（[`model.rs#L13-L33`](https://github.com/huggingface/candle/blob/59f8e903ca80a32ea7f8514b39748fc979e69e82/candle-examples/examples/llama_multiprocess/model.rs#L13-L33)、[`model.rs#L102-L138`](https://github.com/huggingface/candle/blob/59f8e903ca80a32ea7f8514b39748fc979e69e82/candle-examples/examples/llama_multiprocess/model.rs#L102-L138)），在 row-parallel 线性层输出上做 all-reduce 求和——这是 Megatron 式张量并行推理的前向通信，**不是各卡持有完整模型副本、同步梯度平均的 Data Parallel**。而且 `candle-examples` 的 `--num_shards` 切分维度在 `world_size=1/2/4/8` 非整除 head 数时还会出问题（`num_attention_heads / comm.world_size()`，见 [`model.rs#L286-L287`](https://github.com/huggingface/candle/blob/59f8e903ca80a32ea7f8514b39748fc979e69e82/candle-examples/examples/llama_multiprocess/model.rs#L286-L287)）。Phase 1 地图明确排除了张量并行、要求数据并行，因此该示例的模型切分逻辑不可用于 Phase 1。
   - **无反向通信**：示例中的 `AllReduce` 是自定义 `CustomOp1`，`cuda_fwd` 中直接 `self.comm.all_reduce(s, &mut dst, &ReduceOp::Sum)`（支持 BF16/F16，`s.as_cuda_slice::<T>()` 从 Candle `CudaStorage` 取 cudarc slice，证明 cudarc slice 与 Candle 存储可以直接互操作），但 forward 调用是 `self.linear.forward(x)?.apply_op1_no_bwd(&self.all_reduce)`（[`model.rs#L37-L91`](https://github.com/huggingface/candle/blob/59f8e903ca80a32ea7f8514b39748fc979e69e82/candle-examples/examples/llama_multiprocess/model.rs#L37-L91)、[`model.rs#L98`](https://github.com/huggingface/candle/blob/59f8e903ca80a32ea7f8514b39748fc979e69e82/candle-examples/examples/llama_multiprocess/model.rs#L98)），无 `bwd` 实现。而示例主体上下文纯属推理生成循环（`sample_len` token 生成）。
   - **源码 API 已失修，无法直接编译**：
     - `main.rs` 第 19 行 `use cudarc::driver::safe::CudaDevice;`，第 169-170 行 `let device = CudaDevice::new(rank)?; Comm::from_rank(device, rank, num_shards, id)`（[`main.rs#L19`](https://github.com/huggingface/candle/blob/59f8e903ca80a32ea7f8514b39748fc979e69e82/candle-examples/examples/llama_multiprocess/main.rs#L19)、[`main.rs#L168-L172`](https://github.com/huggingface/candle/blob/59f8e903ca80a32ea7f8514b39748fc979e69e82/candle-examples/examples/llama_multiprocess/main.rs#L168-L172)）。
     - 但在 workspace 指定的 `cudarc = "0.19.10"` 源码中，`driver::safe` 模块**已不存在 `CudaDevice` 类型**（cudarc 0.19 全面迁移到 `CudaContext`；`CudaDevice` 只残留在 nccl 的 doc comment 和无关 C 枚举名里），`Comm::from_rank` 第一个参数类型为 `stream: Arc<CudaStream>`（[cudarc `src/nccl/safe.rs#L186-L191`](https://github.com/chelsea0x3b/cudarc/blob/ec1cac71dab29498240704a9e4a264fbbec19495/src/nccl/safe.rs#L186-L191)）。`Cargo.lock` 未在仓库根目录提供兼容的旧版 cudarc 锁定（candle workspace `Cargo.toml` 明确要求 `0.19.10`）。
     - 对照 `origin/main`（`e3e84bd`），该文件第 19、169-170 行保持不变，仍未修复。这也印证了 `nccl` 不在 CI 编译/测试范围内。
   - **线程安全与启动方式粗糙**：
     - 示例为 `AllReduce` 手写 `unsafe impl Sync` 和 `unsafe impl Send`，并附注释：`/// This is actually not safe: https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/threadsafety.html`（[`model.rs#L35-L38`](https://github.com/huggingface/candle/blob/59f8e903ca80a32ea7f8514b39748fc979e69e82/candle-examples/examples/llama_multiprocess/model.rs#L35-L38)），且用 `Rc<Comm>` 持有通信器。
     - 通信器 ID 通过固定文件名 `nccl_id.txt` 轮询/写入（`comm.tgz` 临时改名）传递，且启动时若文件已存在直接 bail（[`main.rs#L83`](https://github.com/huggingface/candle/blob/59f8e903ca80a32ea7f8514b39748fc979e69e82/candle-examples/examples/llama_multiprocess/main.rs#L83)、[`main.rs#L104-L107`](https://github.com/huggingface/candle/blob/59f8e903ca80a32ea7f8514b39748fc979e69e82/candle-examples/examples/llama_multiprocess/main.rs#L104-L107)、[`main.rs#L150-L175`](https://github.com/huggingface/candle/blob/59f8e903ca80a32ea7f8514b39748fc979e69e82/candle-examples/examples/llama_multiprocess/main.rs#L150-L175)）。异常退出残留文件会导致下次启动失败，不适合直接搬作生产 launcher 协议。

#### 2.5.2 用 `cudarc` + Candle `GradStore` 自建单机数据并行（可行的扩展路径）

尽管 Candle 没有 DDP，底层 `cudarc 0.19.10` 的 NCCL safe API 是完整可用的，足以在 Rust 内自建 Phase 1 所需的单机 1/2/4/8 卡数据并行：

- **通信器创建**：`cudarc::nccl::safe::{Comm, Id, ReduceOp}`；`Id::new()` 由 rank 0 生成 128 字节 `ncclUniqueId`（[`cudarc/src/nccl/safe.rs#L20-L31`](https://github.com/chelsea0x3b/cudarc/blob/ec1cac71dab29498240704a9e4a264fbbec19495/src/nccl/safe.rs#L18-L31)），分发给同机其他 rank（自建 launcher 可通过子进程 `Command` 环境变量/继承 fd/本地 TCP 传输）。`Comm::from_rank(stream: Arc<CudaStream>, rank, world_size, id)` 用指定 stream 初始化 NCCL communicator（[`cudarc/src/nccl/safe.rs#L186-L205`](https://github.com/chelsea0x3b/cudarc/blob/ec1cac71dab29498240704a9e4a264fbbec19495/src/nccl/safe.rs#L186-L205)）。
- **Stream 一致性（关键工程点）**：Candle 的 `CudaDevice` 公开提供 `pub fn cuda_stream(&self) -> Arc<cudarc::driver::CudaStream>`（[`cuda_backend/device.rs#L288`](https://github.com/huggingface/candle/blob/59f8e903ca80a32ea7f8514b39748fc979e69e82/candle-core/src/cuda_backend/device.rs#L288)）。把**同一个** `Arc<CudaStream>` 传给 `Comm::from_rank`，就能保证 NCCL kernel 与 Candle 的张量计算跑在同一个 CUDA stream 上、按提交顺序自然同步（也避免 `Comm` 内部默认用 default stream 而 Candle `Device::new_cuda` 用的是 `context.per_thread_stream()`——见 [`cuda_backend/device.rs#L396-L399`](https://github.com/huggingface/candle/blob/59f8e903ca80a32ea7f8514b39748fc979e69e82/candle-core/src/cuda_backend/device.rs#L396-L399)，`new_cuda_with_stream` 用的是 `context.new_stream()` 见 [`cuda_backend/device.rs#L365-L368`](https://github.com/huggingface/candle/blob/59f8e903ca80a32ea7f8514b39748fc979e69e82/candle-core/src/cuda_backend/device.rs#L365-L368)——导致的跨 stream 隐式同步问题）。取显式 stream 时建议直接用 `Device::new_cuda_with_stream(ordinal)` 获得明确专用 `CudaStream`。
- **梯度 all-reduce 与平均**：`Comm` 提供：
  - `all_reduce<S: DevicePtr<T>, R: DevicePtrMut<T>, T: NcclType>(&self, sendbuff, recvbuff, &ReduceOp)`（[`cudarc/src/nccl/safe.rs#L328-L346`](https://github.com/chelsea0x3b/cudarc/blob/ec1cac71dab29498240704a9e4a264fbbec19495/src/nccl/safe.rs#L328-L346)）
  - `all_reduce_in_place<R: DevicePtrMut<T>, T: NcclType>(&self, buff, &ReduceOp)`（[`cudarc/src/nccl/safe.rs#L351-L369`](https://github.com/chelsea0x3b/cudarc/blob/ec1cac71dab29498240704a9e4a264fbbec19495/src/nccl/safe.rs#L351-L369)）
  - 对 `GradStore` 中每个可训练参数的梯度 `g`（取 `g.contiguous()` 后通过 `CudaStorage` 拿到 cudarc `CudaSlice` 或原地 buffer），在 `opt.step(&grads)` 之前做 `all_reduce_in_place`（`ReduceOp::Sum`）再按 `1/world_size` `affine` 缩放，然后用 `grads.insert(&var, synced_grad)` 写回 `GradStore`（[`backprop.rs#L759-L762`](https://github.com/huggingface/candle/blob/59f8e903ca80a32ea7f8514b39748fc979e69e82/candle-core/src/backprop.rs#L759-L762)）。`NcclType` 支持 `f32`、`f16`、`bf16`（示例 `model.rs` 已展示 BF16/F16 all_reduce，F32 是 cudarc NCCL 标准支持）。
  - **BF16 梯度通信精度**：直接 BF16 all-reduce 再平均在 PyTorch DDP 中也是常见做法（gradient as bucket view 默认与参数同 dtype），但与 F32 all-reduce 再平均存在微小舍入差异，对拍单卡 vs 多卡一致性时应放宽容差或在 F32 梯度缓冲上做 all-reduce（原型可对比两种方案）。
- **`Comm` 线程安全性与进程模型**：cudarc `Comm` 结构体包含裸指针 `comm: sys::ncclComm_t`（[`cudarc/src/nccl/safe.rs#L10-L15`](https://github.com/chelsea0x3b/cudarc/blob/ec1cac71dab29498240704a9e4a264fbbec19495/src/nccl/safe.rs#L10-L15)），源码没有为它写 `unsafe impl Send/Sync`——即 **`Comm` 自动为 `!Send` 且 `!Sync`**。它的文档明确建议多进程优于多线程（“threads are possible but not recommended”，并指出多线程控制多 GPU 的吞吐损失与线程安全注意事项，见 [`cudarc/src/nccl/safe.rs#L159-L164`](https://github.com/chelsea0x3b/cudarc/blob/ec1cac71dab29498240704a9e4a264fbbec19495/src/nccl/safe.rs#L160-L164)）。因此 Phase 1 采用**一进程一卡（每进程一个 rank 主线程独占 `Comm` 与 Candle `Device`）**最自然、最安全；由 CLI/启动器 fork/spawn 1/2/4/8 个子进程并管理退出码与信号清理。所有 rank 必须按**完全相同顺序**提交 collective，否则 NCCL 死锁。
- **重大隐蔽陷阱：`VarMap::all_vars()` 顺序在进程间不确定**：`VarMap` 内部是 `HashMap<String, Var>`，`all_vars()` 直接返回 `tensor_data.values().map(...).collect()`（[`var_map.rs#L13`](https://github.com/huggingface/candle/blob/59f8e903ca80a32ea7f8514b39748fc979e69e82/candle-nn/src/var_map.rs#L13)、[`var_map.rs#L25-L29`](https://github.com/huggingface/candle/blob/59f8e903ca80a32ea7f8514b39748fc979e69e82/candle-nn/src/var_map.rs#L25-L29)）。Rust 的 `HashMap` 默认用随机 `RandomState` 哈希种子，**不同进程各自创建的 `VarMap` 的 `values()` 迭代顺序不同**！官方示例 `AdamW::new(varmap.all_vars(), ...)` 在单进程无影响（优化器按 `Var` 索引梯度），但多卡 DDP 如果对按 `all_vars()` 顺序收集的梯度依次做 collective，就可能把 rank0 的第 5 个梯度加到 rank1 的第 7 个梯度上，造成静默错乱的梯度更新。**Zerus 的 DDP 梯度同步与优化器参数注册必须按排序后的参数名（canonical name -> `Var`）构建固定顺序列表，并在所有 rank 校验参数名列表 hash 一致。**这是原型第一天就要在架构里写死的不变量。
- **没有的 DDP 高级特性（需自行权衡投入）**：
  - 没有梯度 bucket 化（PyTorch DDP 默认 25MB 一桶），逐参数逐个 NCCL all-reduce 对 LLM 几百个小 tensor（LoRA 参数量小、张量数量多；Full SFT 大矩阵少但 norm/bias 小参数多）会有 kernel launch 与 NCCL 启动延迟开销。原型可先跑通逐参数版本测吞吐，再视差距自建扁平 bucket buffer（把所有梯度按固定顺序 pack 进 1 个或少量大 `Tensor` 做一次 all-reduce 再 unpack——Candle 的 `Tensor::cat` / `narrow` 可以表达 pack/unpack，但不能依赖自动反向图的共享缓冲原地改写语义，建议在 `backward()` 之后对独立梯度张量做 pack 最稳妥）。
  - 没有 backward 期间的 communication overlap（DPP bucket ready 即触发）。自建梯度 hook 需要改 autograd 或在 block 粒度分段 backward，复杂度高；原型应把“同步阶段一次 all-reduce（同步开销有多大）”实测清楚后再判断是否需要 overlap。
  - 没有分布式 sampler：各 rank 数据分片（`(global_sample_idx % world_size == rank)` 或按 rank 切连续块）与全局步数同步逻辑完全由 Zerus 数据层负责。

#### 2.5.3 单机数据并行结论

- 在 Candle 内：**无内置 DDP，无梯度通信 API，无分布式 sampler，无 DDP checkpoint 协调**。`nccl` feature 只是依赖透传。
- 在 `cudarc` 层：**NCCL 2.x safe wrapper（`Comm`/`Id`/`ReduceOp`/in-place & out-of-place all-reduce）齐全且与 Candle 的 CUDA slice、stream 可直接对接**。纯 Rust 无 Python 实现 1/2/4/8 卡数据并行技术路线成立，但属于明确的中等偏大型“需自行扩展”模块，并需实机测试多卡数值一致性与吞吐（尤其对比 LLaMA-Factory + PyTorch DDP）。

### 2.6 完整训练状态恢复（Checkpoint）

Phase 1 地图要求：**Checkpoint 与可部署模型产物分离；Checkpoint 覆盖模型、优化器、Scheduler、RNG 与数据位置**。Candle 现状与缺口拆解如下。

#### 2.6.1 模型 / LoRA 参数状态（部分已有能力）

- **Full SFT 模型权重**：若模型由自有模型代码构建、所有可训练权重都来自同一个 `VarMap`，`VarMap::save(path)` 用 `safetensors::tensor::serialize_to_file` 一次性写出 `HashMap<String, Var>` 中的所有 key（[`var_map.rs#L32-L37`](https://github.com/huggingface/candle/blob/59f8e903ca80a32ea7f8514b39748fc979e69e82/candle-nn/src/var_map.rs#L32-L37)），官方 `llama2-c` 示例也是用 `varmap.save("checkpoint.safetensors")` 保存（[`llama2-c/training.rs#L60-L62`](https://github.com/huggingface/candle/blob/59f8e903ca80a32ea7f8514b39748fc979e69e82/candle-examples/examples/llama2-c/training.rs#L60-L62)）。
  - 局限 1：`VarMap::save` 传出的 metadata 固定为 `None`，不附带自定义元数据（如训练步数、格式标识）；自定义元数据可直接用 `safetensors` crate 的 `serialize_to_file`。
  - 局限 2：若 `VarMap` 同时包含冻结基座权重和 LoRA 参数（LoRA 方案若复用同一 `VarMap` 装载基座），`VarMap::save` 会把全部参数一起写出（几 GB 到几十 GB 的基座权重），而 Phase 1 需要的 LoRA 训练 Checkpoint 通常只需保存 adapter 权重（恢复时再从基座加载冻结权重），或者需要显式区分保存。由于 `VarMap::data()` 公开（[`var_map.rs#L118-L120`](https://github.com/huggingface/candle/blob/59f8e903ca80a32ea7f8514b39748fc979e69e82/candle-nn/src/var_map.rs#L118-L120)），完全可以自己筛选 `lora_A`/`lora_B` 键值调用 `safetensors` crate 写出——属于容易自行扩展的部分。
  - 多卡 Full SFT（非分片，每卡全量副本）：各 rank 权重经 DDP 同步理论上相同，只需 rank 0 写模型 checkpoint（写之前要确保 optimizer step 已完成且 stream 同步，必要时先 `device.synchronize()`，[`device.rs#L511`](https://github.com/huggingface/candle/blob/59f8e903ca80a32ea7f8514b39748fc979e69e82/candle-core/src/device.rs#L511)）；恢复时所有 rank 加载同一 checkpoint 文件后重建 communicator 或先做参数一致性广播。Candle 不提供 sharded/分布式 checkpoint 保存，但 Phase 1 Full SFT 本就明确不要求模型/优化器 Sharding，因此**rank0 集中保存全量权重符合 Phase 1 范围**。
- **恢复加载注意点**：`VarMap::load` 只加载单文件且要求 map 内每个 key 在文件中存在、shape 和 dtype 精确匹配（见 2.1.3，`Var::set` 不 cast dtype）。只要保存和加载用同一 `VarMap`、同一 dtype、同一单文件，模型部分恢复可工作；若采用多分片导出或混合 dtype，应写自己的按 key 加载逻辑（`MmapedSafetensors` + `to_dtype` + `Var::set` 或重建 `VarMap`）。

#### 2.6.2 优化器状态（需自行扩展）

- 内置 `AdamW` 的 `first_moment`、`second_moment`、`step_t` 全部私有，外部无法读取或写回（见 2.3.1），无法直接用官方 `AdamW` 满足“覆盖优化器”的完整恢复验收。上游 PR [#3819](https://github.com/huggingface/candle/pull/3819) 试图补 `step_t()`、`set_step_t()` 和 `moments()` 访问器，至今未合并。
- **原型可行做法**：不依赖内置 `AdamW` 内部字段，**在 Zerus 侧自写 `AdamW` 实现**（Candle 的 `Tensor` 算术足够，内置版总共才约 30 行核心更新逻辑，[`optim.rs#L152-L182`](https://github.com/huggingface/candle/blob/59f8e903ca80a32ea7f8514b39748fc979e69e82/candle-nn/src/optim.rs#L152-L182)），将：
  - 每个可训练参数按**固定规范名**注册（同时决定参数遍历顺序，避免 2.5 的 `HashMap` 乱序问题）；
  - `m`、`v` 存为具名 `Var` 放进独立的 optimizer `VarMap`（或自建 `BTreeMap<String, Var>`），精度可显式选 F32（若做 BF16 混合精度 Full SFT）或与模型 dtype 相同；
  - `step_t`、`params` 存为 Rust 字段，连同 `Optimizer` trait 一起实现或自定义接口。
  - 保存时写 `optimizer.safetensors`（`m`/`v` 的 `Var` 可直接被 safetensors 序列化）+ `optimizer.json`（`step_t`、超参数、参数名到张量键的映射/顺序）。恢复时先加载 `m`/`v` 进 `Var` 再构造 Optimizer，并设置已保存的 `step_t`。这样才能严格满足“恢复后紧接着的一步与未中断轨迹一致”的验收。
  - 注意 bias correction 的 `powi(self.step_t as i32)` 实现（内置版 `step_t: usize` 转 `i32` 计算幂，[`optim.rs#L159-L160`](https://github.com/huggingface/candle/blob/59f8e903ca80a32ea7f8514b39748fc979e69e82/candle-nn/src/optim.rs#L159-L160)）：自写时可直接用 `f64::powf(step_t as f64)` 避免超大步数 `i32` 转换溢出。

#### 2.6.3 Scheduler、RNG、数据位置状态（均需自行扩展/集成）

- **Scheduler**：无内置实现，Zerus 自写后其完整状态就是 `(step, 超参数)`，随 `trainer_state.json` 保存/恢复即可，是闭环中最简单的一环。
- **RNG（限制明确，需要自管理 RNG）**：
  - **CUDA RNG**：`CudaDevice` 持有一个 `curand: Arc<Mutex<CudaRng>>` 和 `seed_value: Arc<RwLock<u64>>`（[`cuda_backend/device.rs#L66-L67`](https://github.com/huggingface/candle/blob/59f8e903ca80a32ea7f8514b39748fc979e69e82/candle-core/src/cuda_backend/device.rs#L66-L67)）。`set_seed(seed)` 的实现是**新建一个 `CudaRng`** 替换旧的，并更新 `seed_value`（[`cuda_backend/device.rs#L402-L409`](https://github.com/huggingface/candle/blob/59f8e903ca80a32ea7f8514b39748fc979e69e82/candle-core/src/cuda_backend/device.rs#L402-L409)）；`get_current_seed()` 只是返回 `seed_value` 里存的那个 seed（[`cuda_backend/device.rs#L411-L413`](https://github.com/huggingface/candle/blob/59f8e903ca80a32ea7f8514b39748fc979e69e82/candle-core/src/cuda_backend/device.rs#L411-L413)）。也就是说：
    - 可以从同一个 seed **重置** CUDA 随机流使其从初始状态重放；
    - **不能查询或恢复当前 curand 流已推进到的偏移/内部状态**（没有导出 cuRAND state 或 generator offset 的 API）；
    - 默认初始 seed 硬编码为 `299792458`（[`cuda_backend/device.rs#L376`](https://github.com/huggingface/candle/blob/59f8e903ca80a32ea7f8514b39748fc979e69e82/candle-core/src/cuda_backend/device.rs#L376)），若训练代码未显式 `device.set_seed` 就会用这个固定默认值。
  - **CPU RNG**：`CpuDevice` 的 `set_seed` 和 `get_current_seed` **直接 `bail!("cannot seed the CPU rng with set_seed")` / `bail!("cannot get the CPU rng seed with get_current_seed")`**（[`cpu_backend/mod.rs#L3184-L3190`](https://github.com/huggingface/candle/blob/59f8e903ca80a32ea7f8514b39748fc979e69e82/candle-core/src/cpu_backend/mod.rs#L3184-L3190)）。CPU 随机数生成内部用 `rand::rng()`（`rand` 0.9 的全局 thread-local RNG，每次调用独立获取），见 [`cpu_backend/mod.rs#L3192-L3196`](https://github.com/huggingface/candle/blob/59f8e903ca80a32ea7f8514b39748fc979e69e82/candle-core/src/cpu_backend/mod.rs#L3192-L3196)。所以 **macOS CPU 测试下不能靠 `Device::set_seed` 获得可复现随机序列**。
  - **`Dropout` 实现**：`candle_nn::ops::dropout` 在设备上直接 `Tensor::rand(0f32, 1f32, xs.shape(), xs.device())?` 生成全尺寸 mask（CUDA 走 curand，CPU 走全局 thread rng），注释也承认实现未优化、直接物化整个 mask（[`ops.rs#L244-L258`](https://github.com/huggingface/candle/blob/59f8e903ca80a32ea7f8514b39748fc979e69e82/candle-nn/src/ops.rs#L244-L258)）。如果调用了 `dropout`，恢复 seed 而不恢复流偏移将无法重现后续随机 mask。
  - **SFT 语境下的缓解事实与建议**：HF Llama/Qwen 稠密配置默认 attention dropout 为 0，且 `llama.rs`、`qwen2.rs`、`qwen3.rs` 前向中本来就没有 dropout 调用（LoRA dropout 若 Zerus 自行加入才会引入随机性）。因此要达到 Phase 1 “Checkpoint 覆盖 RNG”且可验收的确定性恢复，**推荐 Zerus 完全绕开 Candle 的全局 RNG**：
    1. 数据 shuffle/采样用 Zerus 自有的、可序列化状态的 `rand::rngs::StdRng`（或 `ChaCha8Rng`/`XorShiftRng` 等确定性 RNG，需把 `rand_core`/`rand_chacha` 加入自身依赖并确认 state serde feature）保存在 `checkpoint` 中；
    2. 若需要 LoRA dropout 或其他随机 mask，使用由 `(base_seed, global_step, micro_step, layer_idx)` 确定性派生种子的本地 RNG 生成 mask，这样恢复只需记录 `global_step`/`micro_step` 计数器即可严格重现；
    3. CUDA `device.set_seed(base_seed)` 仍可在启动/恢复时调用以覆盖任何漏网的 `Tensor::rand` 调用，同时把 seed 记入 checkpoint 元数据。
- **数据位置**：Candle 不提供通用 SFT Dataset/DataLoader（`candle-datasets` 主要是 MNIST、tch 格式、tinystories 等示例数据集，`Batcher`/`DatasetRandomIter` 是面向示例的迭代器，如 [`llama2-c/training.rs#L13`](https://github.com/huggingface/candle/blob/59f8e903ca80a32ea7f8514b39748fc979e69e82/candle-examples/examples/llama2-c/training.rs#L13)）。这与地图定位一致（数据、确定性顺序、可恢复数据位置本就由 Training Framework 层负责）。Checkpoint 里应由 Zerus 记录 `epoch`、`consumed_micro_batches` / `consumed_samples`、采样器种子/游标、数据集文件指纹（避免数据变化后静默错位）以及 DP rank 分片规则，恢复时精确 seek 到下一批次。
- **Checkpoint 原子性**：Candle 的 `VarMap::save` / `safetensors` `serialize_to_file` 直接写目标文件，**没有原子写保护**（写到一半进程崩溃或磁盘满会留下截断文件）。Zerus 的 Checkpoint 模块应自行写临时目录/临时文件、fsync、写 `manifest.json`（含各文件 sha256/size）后再原子 rename 目录并更新 `latest` 指针。这是纯 Rust 标准库/系统调用可完成的扩展。

#### 2.6.4 完整恢复能力小结

| Checkpoint 组成 | 官方现成支持度 | 结论 |
| --- | --- | --- |
| Full SFT 模型权重 | 有（`VarMap::save/load`，单文件 safetensors） | 基础可用，但原子写、metadata、多分片/混合 dtype 加载建议自建封装。 |
| LoRA 可训练参数 | 底层 safetensors 可写 | 需按 key 筛选保存与基座解耦加载（用 `VarMap::save` 会把基座也写进去）。 |
| 优化器 `m`/`v`/`step_t` | **无**（内置 AdamW 私有不可访问） | 需自行扩展（自写 AdamW 或等待/背上游 PR #3819——不建议把 Phase 1 押在未合并 PR 上）。 |
| Scheduler 状态 | **无** | 需自行扩展（自建 scheduler 的 step 计数器）。 |
| RNG 流状态 | **无**（只能重设 seed，CPU 连 seed 都不能设） | 需自行扩展（自管理 RNG + 确定性派生随机 mask + 保存自身 RNG state）。 |
| 数据位置 | **无**（引擎不管数据） | 由 Zerus 数据层自建，写入 Checkpoint 元数据。 |
| 多卡一致性 | **无**内置协调 | 需自行扩展（rank0 写共享张量 + 各 rank 校验 step 一致 + barrier/all_reduce 同步点）。 |

### 2.7 显存观测

- **Candle 自身没有显存观测 API**：在 `candle-core` 与 `candle-nn` 源码中检索 `mem_get_info`、`memory_usage`、`memory_stats`、`nvml` 均无任何命中。`CudaDevice` 的公开辅助方法主要是 `alloc`、`alloc_zeros`、`memcpy_*`、`cuda_stream`、`cublas_handle` 等（[`cuda_backend/device.rs#L80-L365`](https://github.com/huggingface/candle/blob/59f8e903ca80a32ea7f8514b39748fc979e69e82/candle-core/src/cuda_backend/device.rs#L76-L365)），没有 `memory_allocated()`、`max_memory_allocated()`、`memory_reserved()` 等 PyTorch 式统计接口。
- **可直接复用 `cudarc` 查询 `cuMemGetInfo`（已有原生依赖）**：
  - Candle `CudaDevice::cuda_stream()` 公开返回 `Arc<cudarc::driver::CudaStream>`（[`cuda_backend/device.rs#L288`](https://github.com/huggingface/candle/blob/59f8e903ca80a32ea7f8514b39748fc979e69e82/candle-core/src/cuda_backend/device.rs#L288)）。
  - `CudaStream` 公开提供 `context() -> &Arc<CudaContext>`（[cudarc `src/driver/safe/core.rs#L898-L901`](https://github.com/chelsea0x3b/cudarc/blob/ec1cac71dab29498240704a9e4a264fbbec19495/src/driver/safe/core.rs#L898-L901)），而 `CudaContext::mem_get_info(&self) -> Result<(usize, usize), DriverError>` 返回 `(free, total)` 字节数，内部先 `self.bind_to_thread()?` 再调 `result::mem_get_info()`（[cudarc `src/driver/safe/core.rs#L318-L325`](https://github.com/chelsea0x3b/cudarc/blob/ec1cac71dab29498240704a9e4a264fbbec19495/src/driver/safe/core.rs#L318-L325)）。
  - 因此不写任何 unsafe FFI 就能调用 `(free, total) = device.cuda_stream().context().mem_get_info()?`，由 `free/total` 算出该 GPU 当前已用显存。建议采样前先 `cuda_stream().synchronize()` 或 `device.synchronize()`，避免异步 kernel 尚未执行导致显存读数偏低。
- **分配器机制与观测精度局限**：
  - cudarc 通过 `CudaStream` 分配内存使用 **`cuMemAllocAsync`（stream-ordered memory pool）**（cudarc 文档注释 [`src/driver/safe/core.rs#L272`](https://github.com/chelsea0x3b/cudarc/blob/ec1cac71dab29498240704a9e4a264fbbec19495/src/driver/safe/core.rs#L272)，分配调用 `result::malloc_async` 见 [`src/driver/safe/core.rs#L1625-L1635`](https://github.com/chelsea0x3b/cudarc/blob/ec1cac71dab29498240704a9e4a264fbbec19495/src/driver/safe/core.rs#L1625-L1635)）。CUDA memory pool 会缓存已释放块供复用，`cuMemGetInfo` 的 free 值反映的是驱动层当前可用显存（包含池保留/缓存占用与 CUDA context 基础开销），不完全等于“张量实际净占用字节”。
  - Candle 没有维护自身张量字节数的实时统计。原型若需要“训练峰值显存”做 Phase 1 验收对比，可采用两条互补路径：
    1. 在训练循环固定点（step 开始、forward 后、backward 后、optimizer step 后、checkpoint 前后）记录 `mem_get_info` 的 `total - free`，作为外部可观测的设备显存占用曲线（采样点间峰值可能漏采）；
    2. 引入独立的纯 Rust NVML 绑定 crate（如 `nvml-wrapper`，需用户/主 session 确认新增依赖）做更高频的设备级显存/利用率采样与 `cuMemPoolGetAttribute`（若直接用 cudarc sys FFI）查询 pool 的 `USED_MEM_HIGH` 水位属性作为峰值指标。具体哪项指标能与 LLaMA-Factory 的 `torch.cuda.max_memory_allocated` 对齐，列为原型实测项。
- **日志指标集成**：地图要求 JSONL 指标覆盖 Loss、LR、Throughput、显存与 Checkpoint 事件。Candle 内部使用 `tracing`（workspace `tracing = "0.1.37"`）记录前向 span，但不直接输出训练 JSONL 指标；Zerus 用 `serde_json`（已是 workspace 依赖）+ 自写 JSONL writer 输出即可，外部可补 `tracing-subscriber` 的 JSON layer 或自管日志。这部分完全可控。

### 2.8 PEFT / Safetensors 产物与相关生态

- **LoRA 训练产物兼容 PEFT**：
  - Candle 没有 PEFT adapter 导出器、没有 `adapter_config.json` 生成器，也没有合并 LoRA 到基座 `merge_and_unload` 的工具函数——**需自行扩展**（上游 first-class LoRA issue #3652 仍 open 也印证官方尚未提供）。
  - 用底层 `safetensors` crate 完全可以写出 PEFT 兼容的 `adapter_model.safetensors` 和 `adapter_config.json`：
    - PEFT 键名约定（典型 `LoraModel` 输出）：`base_model.model.model.layers.{i}.self_attn.q_proj.lora_A.weight` 与 `...lora_B.weight`（前缀层数取决于目标 HF 模型类对 `base_model.model` 的包装层级——例如 Llama/Qwen2 在 PEFT 下通常以 `base_model.model.model.layers...` 呈现；**具体前缀必须在原型中用 `peft` 安装加载测试实测确认**，不能凭猜测写死）。
    - 张量布局与 PyTorch 对齐：Candle `Linear` 权重布局是 `(out_features, in_features)`（`forward` 中 `x.matmul(&self.weight.t())`，[`linear.rs#L49-L52`](https://github.com/huggingface/candle/blob/59f8e903ca80a32ea7f8514b39748fc979e69e82/candle-nn/src/linear.rs#L49-L52)），因此 `lora_A.weight` 为 `(r, in_features)`、`lora_B.weight` 为 `(out_features, r)`，正好与 PyTorch/PEFT 一致。
    - 数学缩放：PEFT 前向为 `x @ (W + (alpha/r) * B @ A)^T`（PEFT 默认把 `alpha/r` 乘在 `B @ A` 上，或在前向输出上缩放，二者等价）。若 Zerus 内部用 `delta_W = (lora_b.matmul(&lora_a)? * (alpha/r))?` 加到输出或权重上，导出时**不要**把 `alpha` 提前乘进 `lora_A`/`lora_B` 张量后又让 `adapter_config.json` 的 `lora_alpha` 再乘一遍（双重缩放是常见 bug）；保持导出的 `lora_A`/`lora_B` 为未乘缩放因子的原始因子，`adapter_config.json` 写真实的 `lora_alpha`、`r`（PEFT 字段名是 `"r"` 不是 `"rank"`）、`lora_dropout`、`target_modules`、`bias`、`task_type` 等。
    - Safetensors metadata：HF `safetensors` 生态常见 `metadata = {"format": "pt"}`。Candle 自己的 `VarMap::save` 和 `candle::safetensors::save` 都硬编码传 `None`（[`var_map.rs#L35`](https://github.com/huggingface/candle/blob/59f8e903ca80a32ea7f8514b39748fc979e69e82/candle-nn/src/var_map.rs#L35)、[`safetensors.rs#L421-L426`](https://github.com/huggingface/candle/blob/59f8e903ca80a32ea7f8514b39748fc979e69e82/candle-core/src/safetensors.rs#L421-L426)）。`VarMap::save` 内部调用的就是 `safetensors::tensor::serialize_to_file(data, None, path)`，说明第二个参数就是 metadata `Option<HashMap<String, String>>`——Zerus 导出时直接调 `safetensors` crate 传 `Some({"format": "pt"})`，避免 HF/PEFT 加载器因缺 metadata 报警或误判格式。
- **合并后 Safetensors 模型产物导出（可部署模型产物）**：
  - Phase 1 要求“可导出合并后的 Safetensors”（与可恢复 Checkpoint 分离）。在自有模型代码中，合并就是把目标 `Linear` 的 `weight` 在内存中计算 `merged_w = base_w + (alpha/r) * (B @ A)`（注意先做 F32 计算再 cast 到导出目标 dtype，如 BF16）后替换/写回，再把全部 `model.*`/`lm_head` 键收集成 `HashMap<String, Tensor>` 调 `safetensors` crate `serialize_to_file`（大模型单文件会很大，HF 支持多分片 safetensors + `model.safetensors.index.json`，Candle 不提供分片 index 生成工具，**多分片合并导出或 index.json 生成也需 Zerus 自写**；若 Phase 1 验收模型（如 1.5B/3B 单卡可放下）单文件 safetensors 足够，则导出逻辑很轻）。
  - 同时 HF `config.json`、`generation_config.json`、`tokenizer.json`、`tokenizer_config.json` 等配置文件 Candle 不会代写/复制，导出模块需负责把基础模型配置原样复制/修改后放到产物目录，并用固定 prompt 在 Candle 侧和（原型验证时）HF `transformers` 侧各做一次生成冒烟对比。
- **Tokenizer 与 Chat Template**：
  - `candle-core` 依赖 `tokenizers`（`0.23.1`，[`Cargo.toml#L95`](https://github.com/huggingface/candle/blob/59f8e903ca80a32ea7f8514b39748fc979e69e82/Cargo.toml#L95)），加载本地 `tokenizer.json`（`Tokenizer::from_file`）即可，纯 Rust 无 Python。
  - Chat Template 实现不在核心库：仓库里有一份用 `minijinja` 写的 helper，但位于 **`candle-examples/src/chat_template.rs`**（`use minijinja::{context, Environment};`，[`chat_template.rs#L35`](https://github.com/huggingface/candle/blob/59f8e903ca80a32ea7f8514b39748fc979e69e82/candle-examples/src/chat_template.rs#L35)，依赖声明在 [`candle-examples/Cargo.toml#L29`](https://github.com/huggingface/candle/blob/59f8e903ca80a32ea7f8514b39748fc979e69e82/candle-examples/Cargo.toml#L29)）。它不在 `candle-core`/`candle-transformers` 的公开库模块里，`candle-transformers` 本身不带 chat template 渲染器。建议 Zerus 直接在自己的数据/模板模块依赖 `minijinja`（并测试 Qwen/Llama 的 Jinja template 兼容性——HF 部分 chat_template 用到了 `strftime_now`、`tojson`、namespace 等 Jinja 扩展，Candle 示例只提供基础 loader，需原型验证）。Chat Template 严格来说属于地图数据/生态层而非 Training Engine 本身，此处作为生态边界补充证据列出。

## 3. 与 Zerus Phase 1 范围及验收项对照矩阵

下表把地图（Issue #1 Notes）中的 Phase 1 约束映射到 Candle 侧证据，**只做匹配度与工作量性质陈述，不做最终引擎决策**：

| Phase 1 要求（来自地图） | Candle 侧证据结论 | 落地性质 |
| --- | --- | --- |
| Rust-native，无 Python/PyTorch 运行时 | `candle-core`/`candle-nn` 纯 Rust；CUDA/cuBLAS/curand/NCCL 通过 `cudarc` 原生调用。训练主链路完全可不碰 `candle-pyo3`。 | 直接满足 |
| Linux NVIDIA CUDA，macOS 开发/CPU 测试 | CUDA 后端成熟（CI 跑 sm86 测试）；CPU 后端可跑模型与反向（`llama2-c` 等示例支持 CPU），但 macOS CPU 上注意 `Device::set_seed` 报错、`Device::supports_bf16()` 对 CPU 返回 false、慢速可微算子（`rms_norm_slow`/`rope_slow`/softmax）在 CPU 上均可用基础算子组合跑通。 | 直接满足（需绕开 CPU RNG 接口） |
| 单机 1/2/4/8 卡数据并行（非 TP/Sharding） | Candle 无 DDP；`nccl` 仅透传 `cudarc/nccl`；唯一 NCCL 示例为 TP 推理且已失修不可编译。 | 自行扩展（基于 `cudarc::nccl` + `cuda_stream` + `GradStore`，多进程 rank） |
| 稠密 Qwen/Llama，HF Safetensors 权重 | 权重加载/键名/dtype 转换原语齐全；但 `candle-transformers` 预置 `Llama`/`qwen2`/`qwen3` forward 是推理导向且内部断梯度（见阻塞项），`qwen3` 部分 sliding-window 配置 bail。 | **需自建训练模型层**（复用配置解析与权重键约定，不复用模型 forward）；不能依赖预置模型 forward 过 Full SFT 验收 |
| Full SFT（全参数可训练，非 sharding） | `Var`/`VarMap`/`AdamW` 支持全参数更新，无 sharding 也符合 Phase 1 范围；但直接用预置模型会漏掉 Q/K/RoPE/RMSNorm 梯度。显存上无激活重算、F32 moments 需自建，BF16 全参训练数值稳定性待验。 | 自建模型层 + 自建优化器/重算后可达接口要求；**显存与收敛须实机验证** |
| LoRA（冻结基座，训练低秩更新） | `candle-nn` 无 LoRA 模块、无注入接口；预置模型不可外部替换 `Linear`。在自有模型层中把目标 `Linear` 换成 `LoraLinear`（基座权重 `.detach()`）实现成本低。 | 自行扩展（在自有模型层内清晰可控） |
| 兼容 HF Tokenizer / Chat Template | Tokenizer crate 直接可用；Chat Template 核心库无内置实现（`candle-examples` 有 minijinja 参考代码）。 | Tokenizer 直接满足；Chat Template 在数据层自集成 `minijinja` |
| 完整恢复（模型、优化器、Scheduler、RNG、数据位置） | 模型 safetensors 可存；AdamW 状态不可访问（PR #3819 未合并）；无 Scheduler；CUDA curand 只记录 seed 不可读偏移、CPU `set_seed` 报错。 | **必须自建优化器状态导出、scheduler、RNG 与数据游标管理**（自写 AdamW + 自管 RNG 后可闭环） |
| PEFT 兼容 LoRA 产物 + 合并后 Safetensors | 底层 safetensors 支持完整；无 PEFT 键名/config/metadata 封装与 merge/index 工具。 | 自行扩展（工作量小且确定性高，需用 Python PEFT/HF 在测试环节验收加载——注意这仅是测试验证，不是产品运行时依赖） |
| 显存观测（JSONL 指标） | Candle 无内置统计 API；可用 `cuda_stream().context().mem_get_info()` 或外部 NVML crate。 | 自行扩展（封装较薄，峰值指标口径需实测校准） |
| 与 LLaMA-Factory/PyTorch 基线对比 | 自建可微注意力（非 Flash）+ F32 norm/rope 与 HF 默认 SDPA/Flash-Attention 的 kernel 路径不同，TF32 默认关闭。数值 loss 收敛趋势可对比，吞吐/memory 若不做 Flash 反向和激活重算可能差距明显。 | **原型关键实测项**：数值收敛差距与吞吐/显存差距必须实测拿数 |

## 4. 阻塞项、缺口与风险分级汇总

为便于地图后续决策，这里把“阻塞项”按适用边界说清：**下列阻塞项针对的是“直接使用 Candle 官方预置模型/默认融合算子路径”这一方案，而不是宣称 Candle 引擎底层在张量计算层面绝对无法训练 LLM。**

### 4.1 直接复用预置组件路径的阻塞项（若不绕开，训练必然错误或失败）

- **B1：融合算子无反向导致预置 Llama/Qwen 梯度错误（静默）。**
  - 影响：`candle-transformers` 的 `llama.rs`、`qwen2.rs`、`qwen3.rs` 的 attention/RMSNorm/RoPE；LoRA 若挂在 `q_proj`/`k_proj` 上，其梯度上游断在 softmax/RoPE/RMSNorm 处，adapter 几乎收不到有效梯度（上游 #3752 实测 192 个 LoRA 参数 200 步不变；#4214 追踪中）。
  - 状态：截至 2026-12-24，PR #3823、#4207、#3612 全部 open 未合并，`origin/main` 未修复。
  - 绕开方式：Zerus 在自有模型层中改用 `ops::softmax`（或 F32 手算 softmax）+ `ops::rms_norm_slow` + `rope_slow`（或自写可微版本），**不能调用 `candle-transformers` 的预置 `Block`/`Model::forward` 做训练**。同时要用“参数变化审计”测试确保没有任何一个预期可训练层静默零梯度。
- **B2：`candle-flash-attn` 无 backward。**
  - 影响：开启 `flash-attn` 后 `Llama`（`use_flash_attn=true`）和 `qwen3`（GPU 强制）训练 backward 报 `Error::BackwardNotSupported { op: "flash-attn" }`（issue #4047 open，无实现 PR）。
  - 绕开方式：训练构建**不开启** `candle-transformers/flash-attn` feature，训练模型层不用 flash-attn，用可微 `matmul + softmax`；推理冒烟测试若要低显存可单独在非训练路径用 flash-attn（或不使用）。
- **B3：预置模型 forward/缓存与 LoRA 注入结构不支持训练工作流。**
  - 影响：`Llama::forward` 和 `ModelForCausalLM::forward` 只输出末位置 token 的 logits（做不了全序列 SFT loss）；`qwen2` 内部 KV cache 无关闭开关、需每步手动 `clear_kv_cache()`；`qwen3` 的 `ConcatKvCache::append` 对 K/V `.detach()` 且注释明确 `inference-only`；`Llama`/`Model` 子模块私有，LoRA 无法替换 `Linear`；`qwen3` `use_sliding_window=true` 直接 bail。
  - 绕开方式：同上，必须在 Zerus 侧编写自有训练用模型结构（基于 `candle_nn` 的 `Linear`、`Embedding` 及可微基础算子），加载 HF 权重键名。虽然这让模型层变成 Zerus 自维护代码（Llama/Qwen2/Qwen3 三个稠密家族的 block 结构高度相似，代码量可控，估算几百行 Rust 每个家族），但它从根本上绕开了 B1/B3 且同时打开了 LoRA 注入缝——**因此 B1-B3 在“自建训练模型层”路线下是可以工程性消解的，真正留给原型验证的是性能、显存与数值收敛**。

### 4.2 需要自行扩展的能力缺口（无官方实现，需 Zerus 编写）

按工作量从大到小定性评估（仅相对规模，不做精确排期承诺）：

1. **完整训练态 Checkpoint 与恢复体系**：自写可序列化 `AdamW`（`m`/`v`/`step_t`、可选 F32 moments / F32 master 权重支持）、LR scheduler、自管理 RNG、数据游标、原子目录写入与 manifest、rank 协调。属于纯软件工程扩展，技术风险低，但测试要扎实（重点：N 步连续 vs 恢复后再 N 步轨迹一致）。
2. **NCCL 单机数据并行层**：进程启动器与 rendezvous、多卡 rank 生命周期与错误传播（任何 rank panic 其他 rank 不能死等在 NCCL）、`Comm` 与 Candle stream 绑定、规范参数顺序、梯度 all-reduce 平均、可选梯度 bucket 化。技术风险中等（主要死锁/竞态与通信数值精度），需要 Linux 多卡实机验证。
3. **激活重算（若显存需要）与分段 backward 集成**：Candle 无内置重算，自写 block 级重算涉及多次 `backward` 与 `GradStore` 累积/释放的正确调度。复杂度与风险较高，需原型先测“不开重算时 Full SFT 在目标模型规模/序列长度下的显存是否已可接受”，再决定是否要做。
4. **LoRA 层、PEFT 导出/合并、HF 产物目录导出**：纯张量运算 + safetensors 序列化，逻辑清晰，风险低；风险点只在 PEFT 键名/config 细节匹配（用真实 PEFT 加载做测试即可兜住）。
5. **梯度累积、全局梯度范数裁剪、loss mask/有效 token 归一化、显存观测**：薄封装，技术风险低。
6. **（若需要的）Chat Template 渲染封装**：属于数据层，`minijinja` 集成与 HF Jinja 模板兼容性测试，不在训练引擎核心阻塞面上。

### 4.3 必须在原型中实测才能回答的问题（源码研究无法给出确定答案）

1. **可微注意力（非 Flash）的训练吞吐与显存代价**：相比 LLaMA-Factory 使用的 SDPA/Flash-Attention-2，纯 `matmul + F32 softmax + matmul` 在 BF16 下的 kernel 效率、注意力中间矩阵显存占用（尤其 S=2048/4096 时）有多大差距？是否需要同时做激活重算才能跑目标模型规模？
2. **数值收敛对齐度**：Candle 的 cuBLAS GEMM（默认 TF32 关闭）、自写 F32 RoPE/RMSNorm/Softmax、`AdamW`（F32 moments / F32 master）组合下，与 LLaMA-Factory/PyTorch 在同模型、同数据、同硬件、同初始 seed 下对拍的：
   - 首步全序列 loss 差异（能否对齐到 bf16/f32 舍入量级）；
   - 短程（如 100~500 step）训练 loss 曲线与验证 loss 是否一致收敛；
   - `index_select` -> `index_add` 的 Embedding 大词表梯度在 CUDA 上是否正确且性能可接受。
3. **BF16 参数 + BF16 moments 的内置 AdamW 是否可直接用**：还是 Full SFT 必须自建 F32 moments（甚至 F32 master weights + BF16 compute cast）才能达到基线精度。内置 AdamW 在 BF16 权重下的 moment 舍入行为建议直接用对比测试给出答案。
4. **DDP 多卡吞吐与正确性**：逐参数 NCCL `all_reduce`（不做 bucket/overlap）在 2/4 卡上的通信占比与扩展效率；1 卡与 N 卡在相同全局 batch 下的单步权重更新误差；`cuMemAllocAsync` 与 NCCL 缓冲区共存时是否有额外同步或内存池预留影响。
5. **显存指标口径**：`mem_get_info` 结合固定点采样，与 PyTorch `max_memory_allocated` / `max_memory_reserved` 的差异有多大，能否满足 Phase 1 显存验收口径。

## 5. 最小 SFT/LoRA 原型所需模块清单

以下清单面向一个能直接回答第 4.3 节问题、并能检验 Phase 1 关键验收项的最小原型。**不设计完整框架产品，只列出原型必须有的模块、职责、依赖与验证点。**模型选型建议原型先用一个小到中等、在目标单卡能同时跑通 Full SFT 和 LoRA 的稠密模型（例如 Llama-3.2-1B/3B 或 Qwen2.5-0.5B/1.5B，具体由主 session/用户决定），并选第二个 Qwen 或 Llama 家族模型验证多架构适配。若验证 Qwen3，建议从 `use_sliding_window=false` 配置起步（若自建模型层，也可直接支持或不支持 sliding window mask）。

### 5.1 模块清单

| 编号 | 原型模块（建议 crate/module 名） | 职责与核心设计 | 直接复用的 Candle / 原生接口 | 关键实现要点 / 避坑约束 |
| --- | --- | --- | --- | --- |
| P1 | `hf_weights`（HF 权重与配置加载） | 解析本地 HF `config.json`（自定义 serde struct，只取 SFT 需要的字段，避免上游 `Config` 非 Option 字段或 sliding_window 限制）、读取多分片 safetensors，产出 `VarMap`（Full SFT）或基座冻结 `HashMap<String, Tensor>`（LoRA） | `candle::safetensors::MmapedSafetensors::multi`、`Var::from_tensor`、`VarMap` | 加载时先 `to_device(dev)?.to_dtype(model_dtype)?`；验证所有 `Var` 的 `Tensor::id()` 被模型内层引用；冻结基座一律用普通非 `Var` `Tensor`（必要时 `.detach()`），防止 LoRA 反向为基座权重生成无用梯度。 |
| P2 | `models::llama_sft` 与 `models::qwen_sft`（自有可训练稠密模型层） | 手写 Embedding + N 层 DecoderBlock（RMSNorm -> Attention(QKV proj, QK-Norm for Qwen3, RoPE, GQA repeat_kv, causal+padding mask, F32 softmax) -> SwiGLU MLP -> residual）+ final RMSNorm + `lm_head`，支持 `forward_train(&self, input_ids, attn_mask/labels_mask) -> logits [B, S, V]` | `candle_nn::{Linear, Embedding, linear_no_bias, linear_b}`、`ops::rms_norm_slow`（或显式 F32 基础算子）、`rope_slow` 或自写可微 RoPE、`ops::softmax`（输入先转 F32） | **严禁**调用 `ops::rms_norm`/`RmsNorm`（连续 fast path）、`ops::softmax_last_dim`、`rotary_emb::rope`、`ops::sdpa`、`candle_flash_attn`；不读写推理 KV cache（训练无状态，`index_pos=0`）；Q/K/V 权重可用 `Var` 派生张量。推理冒烟可另写一个简单逐 token 循环或独立 decode 路径（开启 KV cache 但 detach 缓存副本）与训练路径解耦。 |
| P3 | `lora`（LoRA 层与 PEFT 导出/合并） | `LoraLinear { base_weight: Tensor (detached), bias: Option<Tensor>, lora_a: Var, lora_b: Var, scale: f64 }` 实现 `Module`：输出 `x @ base_weight.T + scale * (x @ A.T @ B.T)`；支持 target module 列表（`q_proj`,`k_proj`,`v_proj`,`o_proj`,`gate_proj`,`up_proj`,`down_proj`）；导出 PEFT `adapter_model.safetensors` + `adapter_config.json`；合并 `merge_into_base() -> 全模型 safetensors` | `Linear::new` 或 `Tensor::matmul`、`Tensor::broadcast_add`、`safetensors::tensor::serialize_to_file`（传 `Some({"format":"pt"})`） | `lora_a` shape `(r, in)`，`lora_b` `(out, r)`；A 用随机初始化（注意别用 CPU `Device` rand，直接用自有 CPU `StdRng` 生成数组 `Tensor::from_vec` 再 `to_device`），B 初始化为全 0（保证训练起点 delta=0，与 PEFT 默认一致）；导出键名与 metadata 通过真实 PEFT 加载测试校准；merge 在 F32 下计算后 cast。 |
| P4 | `train_model::SftModel`（统一接口与参数命名注册） | 对 Full SFT / LoRA 两种模式统一暴露：`named_trainable_vars() -> Vec<(String, Var)>`（**按名字 BTreeMap/字典序固定排序**）、`forward_loss(&self, batch) -> Tensor`、`forward_eval` | `Var`、`VarMap`、`candle::Module` | 返回的参数 Vec 顺序必须在所有 rank 严格一致；启动时校验一次参数名列表 hash 并日志输出。`named_trainable_vars` 只含真正要更新的 `Var`（Full SFT 为全部模型权重 Var；LoRA 只含 A/B `Var`）。 |
| P5 | `optim::StatefulAdamW`（自写可序列化 AdamW） | 支持 `ParamsAdamW`（lr, betas, eps, weight_decay）、参数组（decay vs no-decay 两组即可）、F32 moments 选项（推荐默认可开 F32 moments；如做 BF16 混合精度 Full SFT 则含 F32 master 权重，原型可把 F32 全参作为 baseline、BF16+F32 moments 作为对比项）；暴露 `save` / `load` | `Var::zeros`、`Var::set`、`Tensor` 算术、`Optimizer`（可选实现官方 trait，或直接提供 `step(&self, &GradStore)` 自有接口） | 核心 `step` 只作用于 `grads.get(var)` 存在的参数；`step_t` 递增与 bias correction 用保存的 `step_t` 恢复；`m`/`v` 以规范参数名（加后缀如 `__m`、`__v`）存入独立 `VarMap` 或 `HashMap` 供 safetensors 序列化，并持久化 `step_t` 与 dtype 配置。 |
| P6 | `sched::LrScheduler`（warmup + cosine/linear） | 纯函数按当前 step 计算 LR，支持 linear warmup -> cosine decay 到 min_lr_ratio；`apply(&mut optimizer, step)` 调 `set_learning_rate` | `Optimizer::set_learning_rate`（或自有 Optimizer 方法） | 状态完全由 `(step, config)` 重建，把 `step` 和配置写入 `trainer_state.json`。 |
| P7 | `train::grad_utils`（梯度累积、裁剪与 masked SFT loss） | 自定义 SFT loss（shift labels、`ignore_index=-100` 过滤 mask、按有效 label token 数归一化）；跨 micro-batch 梯度累积；全局 L2 norm 计算与梯度缩放裁剪 | `ops::log_softmax`（F32 logits）+ `gather`（或 `index_select`）+ mask `mul` / `sum_all`、`GradStore::{get, insert, remove, extend}`、`Tensor::norm` | `candle_nn::loss::cross_entropy` 不支持 `ignore_index`，所以原型必须自己写 masked CE（逻辑短：`log_softmax` 后 reshape `(B*(S-1), V)`，用 `labels.clamp(0, vocab-1)` 安全索引 gather，乘 `mask` 权重后求和除以有效 token 数）。梯度累积只在窗口最后一步执行 optimizer step，且注意窗口结束时再统一做 DDP all-reduce（或每 micro-batch all-reduce——原型先选每累积窗口一次 all-reduce 减少通信次数，但要把各 micro-batch loss 按有效 token 数加权正确合并）。 |
| P8 | `ddp::NcclDp`（NCCL 数据并行与多进程启动） | 启动 1/2/4/8 个 worker 子进程（rank 环境变量/参数注入）；rank0 生成 NCCL `Id` 并通过 TCP loopback/本地 socket 或安全临时目录分发；每 rank 绑定 `Device::new_cuda_with_stream(rank)` 并以其 `cuda_stream()` 创建 `Comm`；训练循环对累积后梯度按规范参数顺序做 all-reduce 平均 | `cudarc`（feature `nccl`）`nccl::safe::{Comm, Id, ReduceOp}`、`Device::new_cuda_with_stream`、`CudaDevice::cuda_stream`、`CudaStorage::as_cuda_slice` | `Comm` 不是 `Send/Sync`：每个 rank 由单一 OS 进程的主训练线程持有，不要跨线程 `Arc<Comm>` 共享（避免示例里的 `unsafe impl Send/Sync`）；各 rank 子进程间任何错误/异常退出都要向 launcher 汇报并让 launcher kill 其余 rank，防止某 rank 退出而其他 rank 永久卡在 NCCL；所有 rank 用同步 barrier 或 collective 确保 checkpoint 阶段同步。 |
| P9 | `rng`（确定性 RNG 管理） | 自管 `StdRng`（用于数据 shuffle、LoRA A 初始化、以及若需要的 dropout mask）；支持导出/恢复 RNG 内部状态（`serde`）或基于 `(seed, step, micro_step)` 的确定性重派生 | `rand` / `rand_chacha`（原型自选纯 Rust RNG crate 并锁版本） | **不用** `Device::set_seed` 作为 CPU 确定性来源（CPU 会报错），也不依赖 `get_current_seed` 推断当前 curand 位置。 |
| P10 | `checkpoint`（原子 Checkpoint 读写与恢复编排） | 保存目录：`model/`（Full SFT 权重 或 LoRA adapter 文件）、`optimizer.safetensors` + `optimizer.json`、`trainer_state.json`（`step`、epoch、数据游标/样本偏移、数据集指纹、RNG state、seed、LR scheduler 参数）、`manifest.json`（sha256/字节数）；先写 `tmp-<id>` 目录，全部写完校验后原子 rename，更新 `latest` 软链接/文本指针；恢复编排严格按序加载模型 -> 优化器 m/v/step_t -> scheduler -> RNG/数据位置 | `safetensors` crate、`MmapedSafetensors` / `Var::set`（同 dtype）或重建 `VarMap`、`std::fs` | Full SFT 多卡仅 rank0 写共享权重和优化器状态（各 rank DDP 同步后优化器状态一致，但写之前做一次 barrier/确认；也可每个 rank 校验自身 step 一致），非共享的 RNG 状态按 rank 各存一份（`rng-rank{r}.json`）以保证多卡恢复后每 rank 随机序列精确继续。 |
| P11 | `telemetry`（显存与 JSONL 指标） | 在 step 各阶段与 checkpoint 事件采集时间戳、loss、lr、grad_norm、tokens/s、`cuMemGetInfo` free/used；写 JSONL 指标与控制台结构化日志 | `device.cuda_stream().context().mem_get_info()`、`device.synchronize()`、`serde_json`（可选外部 `nvml-wrapper` 测设备级指标） | 采样频率和同步开销要显式记录（避免为测显存每步多次 device synchronize 拖慢训练——可在固定采样间隔如每 N 步做一次同步采样）；JSONL 记录 free/total/used 原始值便于后处理。 |
| P12 | `eval_and_artifact_smoke`（验证 Loss 与生成冒烟、产物导出） | 计算确定性验证集 loss（每步 eval 前清理中间图引用，eval 不执行 `backward`）；用固定 prompt 做 greedy/低温生成冒烟；导出部署 Safetensors 目录（含 `config.json` 与 tokenizer 文件复制） | `Tensor` 推理前向（训练模型结构的推理分支）、`Tokenizer::from_file` | eval 前向若希望不占额外反向图内存，可以在自有模型里用“冻结权重副本 `detach()` 构建 eval 视图”或对输出及时 drop；更简单做法是先量测 eval 峰值显存确认可控。导出目录用于“重新加载后继续生成结果一致”验收。 |

### 5.2 原型必须包含的验证测试（直接对应静默断梯度与完整恢复风险）

这 6 项测试比“跑起来看 loss 会不会降”重要得多——因为 Candle 当前的坑恰恰表现为 **loss 会降但部分参数没学到东西**：

1. **逐参数梯度/更新审计测试（防 B1 静默断梯度）**：给定非零随机/真实 batch，跑 1 次 forward + backward，断言**每一个应训练参数**（Full SFT 下显式抽查 `q_proj`、`k_proj`、`v_proj`、`o_proj`、`input_layernorm.weight`、`post_attention_layernorm.weight`、`mlp`、embedding/`lm_head`；LoRA 下检查所有挂载层的 `lora_b` 首步即收到非零梯度、跑 2~3 步后 `lora_a` 与 `lora_b` 均发生非零更新（数学上首步因 `lora_b` 初始化为 0，`grad(lora_A) ∝ lora_b` 故首步 `lora_A` 梯度为 0，这是 LoRA 固有性质而非断梯度；因此 LoRA 的参数变化断言必须在第 2 步之后做，避免把首步 `lora_A` 未变误判为 bug））。同时断言非目标模块（LoRA 基座权重）完全不变。
2. **数值梯度检查（Gradient Check，小规模 F32）**：在极小维度自建单层/两层模型上，用 F32 做有限差分 `(L(θ+ε)-L(θ-ε))/(2ε)` 与 `autograd` 梯度对比，确认 `rms_norm_slow`、`rope_slow`、自定义 F32 softmax + mask + masked CE 组合梯度方向正确（容差按 F32 浮点误差设定）。
3. **基线对拍测试（对齐地图验收）**：与 LLaMA-Factory/PyTorch 同模型、同 tokenizer、同固定 batch、同初始权重（导出同一份 safetensors）、同超参：
   - 对拍**首步未更新前**每个 micro-batch 的 SFT loss（F32 下应接近到 1e-4~1e-3 级，具体容差原型按实测确定）；
   - 对拍 `q_proj.weight` 等关键参数的**首步梯度范数/余弦相似度**（这能一眼抓住 Q/K 断梯度）；
   - 连续训练固定步数对比 loss 曲线与验证 loss。
4. **完整恢复一致性测试（单卡 + 多卡）**：
   - 单卡：连续跑 `2N` 步得到参考权重与 loss 序列；另一次跑 `N` 步保存 Checkpoint，杀掉进程重建进程恢复 Checkpoint 再跑 `N` 步。对比两条轨迹的 `step` 后 LR、loss 序列与最终参数张量（F32 且关闭非确定性累加时应能位级或极紧容差一致；BF16 下设定明确容差并报告最大差异）。
   - 多卡（2 卡起步）：DDP 下同样在 `N` 步后保存恢复，验证各 rank 恢复后参数一致且后续 loss 轨迹一致。
5. **DP 单卡/多卡等效性测试**：固定全局 batch 与随机种子，比较“1 卡一次 step 全局 batch”与“2/4 卡各自切分 1/N 后梯度平均再 step”的单步更新结果差异（若数据逐样本 loss 独立、梯度数学可加，理论上只差浮点求和顺序与通信舍入）。
6. **PEFT 兼容与合并产物验收测试**：原型导出的 `adapter_model.safetensors` + `adapter_config.json` 用测试环境的 `peft.PeftModel.from_pretrained(base, adapter_dir)` 加载不报错；对同一输入比较 Candle 推理输出、HF PEFT adapter 推理输出、HF merge 后推理输出三者的一致性（允许 BF16 舍入级容差）；同样验证 Candle 导出的合并后 Safetensors 目录能被 HF `AutoModelForCausalLM.from_pretrained` 正常加载。

## 6. 证据缺口与留给主 session / 用户的未决问题

以下事项本研究不替用户拍板，仅把需要决策或后续票据跟进的问题明确列出：

1. **引擎选型本身留给 Burn vs Candle 统一矩阵与原型对比结果**。从 Candle 单侧证据看，它的角色更像“Rust 张量与 CUDA/Autodiff/Safetensors 原语库”：底层原语（`Var`/`GradStore`/cuBLAS GEMM/safetensors/cudarc NCCL）能支撑 Phase 1 的全部非功能性边界（无 Python 运行时、Rust 控制面与 Checkpoint），但**模型层、优化器状态、LR 调度、DDP、激活重算都要自己写**，而不是 LLaMA-Factory 式“换模型加载器就能训”的开箱体验。如果 Zerus Phase 1 团队希望自持有模型定义与训练栈（这也能为未来 DPO/GRPO 留扩展点），这些自建工作是可控的；如果期望直接复用 `candle-transformers` 的模型实现省掉模型维护成本，当前版本证据表明这条路在训练正确性上走不通。
2. **上游修复依赖策略**：不建议把 Phase 1 阻塞修复寄托在未合并 PR（#3823、#4207、#3612 反向算子，#3819 AdamW 状态访问器，#4047 Flash-attn 反向）上：
   - 前 4 个即便全部合并，也只解决了 `candle-nn` 融合算子与 AdamW 访问器，**解决不了**预置模型 forward 的 KV cache detach（Qwen3）、末位置 logits（Llama 等）、LoRA 注入缝与 Flash-attn 无反向；
   - 若团队倾向减少自维护代码，可以评估“fork Candle / patch 在本地维护少量改动（如给 RmsNorm/rope/softmax 加 `ModuleT` 或在自有模型用 slow 函数）+ git rev 固定依赖”的维护策略——这属于工程策略决策，应由 grilling/决策票据结合 Burn 对比结果决定。
3. **显存与吞吐门槛需要原型数据**：地图在 `Not yet specified` 中写明“基准环境与初步性能数据明确后，确定 Phase 1 的量化性能门槛”。Candle 这条路线在“非 Flash 可微注意力 + 可能的自写激活重算”下的性能/显存基线尤其需要先测出数，才能定合理门槛；同时 CUDA 卡型号（sm80/sm89/sm90）、目标验证模型尺寸与序列长度需由主 session 锁定后，原型模块清单中的 P2/P5/P7（精度策略、是否做激活重算）才能定稿。
4. **测试环境对 PEFT/HF 加载验证的边界**：Phase 1 产品本身无 Python/PyTorch 运行时，这一点在 Candle 路线下完全可满足；第 5.2 节第 6 项测试提到的 Python `peft`/`transformers` 仅出现在**离线 CI 验收测试/基线对比**中（地图也明确要求与 LLaMA-Factory/PyTorch 基线对比），不进入 Rust 训练产物运行时，不违背 Rust-native 约束。
