# LLaMA-Factory SFT/LoRA 工作流与 Zerus Phase 1 对照基准接入点研究

- 研究票据：[#5 梳理 LLaMA-Factory 的 SFT/LoRA 工作流与基准接入点](https://github.com/0xnicholas/Zerus/issues/5)
- 所属地图：[#1 [Wayfinder] Zerus Phase 1 技术规格与决策基线](https://github.com/0xnicholas/Zerus/issues/1)
- 研究日期：2026-12-24
- 研究性质：一手源码与官方文档核查，只提取功能与基准信息，不产出框架实现，不要求 Zerus 兼容 LLaMA-Factory 的 CLI、YAML 或 `dataset_info.json` 配置格式。
- 源码基准：LLaMA-Factory `main` 分支 commit [`6f0ec85c4aca070985c00aaf9f4984f6d84bc759`](https://github.com/hiyouga/LLaMA-Factory/commit/6f0ec85c4aca070985c00aaf9f4984f6d84bc759)（提交时间 `2026-12-11T10:27:04Z`，提交说明 `[model] Add Qwen4-35B-A3B support (#11064)`，`src/llamafactory/extras/env.py:22` 中 `VERSION = "0.9.6.dev0"`）。下文所有 `src/...` 行号均指该 commit，并附不可变 permalink。上游最新正式发布 tag 为 `v0.9.5`（发布于 `2026-05-30T15:57:58Z`，commit [`7af909522a951e3ad9f022ea6f88b6755257eaa5`](https://github.com/hiyouga/LLaMA-Factory/commit/7af909522a951e3ad9f022ea6f88b6755257eaa5)）；本研究的行号与 YAML 字段均基于 `6f0ec85...` 实测核对，若基准改用 `v0.9.5` 需重新核对字段。
- 关联依赖源码基准（用于核对 LLaMA-Factory 委托给上游的执行语义）：
  - Hugging Face `transformers` tag `v5.26.0`（commit `29794f6f32e02c53c7ef47e0435fe51e5dd569cb`，在 LLaMA-Factory 允许范围 `<=5.26.0` 内）。
  - Hugging Face `peft` tag `v0.18.1`（commit `e3398fc05c556f64a8e8dc248628bae657107488`，在允许范围 `0.18.0..0.18.1` 内）。
- 环境说明：本次研究环境无法直连 `huggingface.co`，因此文中模型 `model_revision` 不臆造 SHA，改为给出基准搭建时记录 `huggingface_hub.model_info(...).sha` 与权重/Tokenizer 文件 SHA-256 的可复现步骤。GitHub 仓库 commit、tag 与源码均通过 GitHub API 与原始文件接口逐一读取验证；未在 GPU 上执行训练实测（本研究只做源码/文档级研究与基准方案设计，基准实测数值待基准执行环境产生）。

## 0. 核心结论摘要

1. **默认 CLI 走的是经典 v0 路径，而 `docs/zh/feature-guide/` 与 `docs/zh/configuration/` 大部分新文档描述的是 v1 路径。** 未设 `USE_V1` 时，`llamafactory-cli train` 进入 `llamafactory/launcher.py` -> `train/tuner.py:run_exp` -> `train/sft/workflow.py:run_sft`（继承 HF `Seq2SeqTrainer`）；只有设 `USE_V1=1` 才进入 `llamafactory/v1/`。v1 的 `data_preparation.md` 明确写明 `eval_dataset` 已定义但评估流程尚未实现，因此 **Phase 1 需要验证 Loss 对照，基准必须固定在 v0 路径**（显式 `USE_V1=0`）。见 [cli.py:L16-L24](https://github.com/hiyouga/LLaMA-Factory/blob/6f0ec85c4aca070985c00aaf9f4984f6d84bc759/src/llamafactory/cli.py#L16-L24)、[data_preparation.md](https://github.com/hiyouga/LLaMA-Factory/blob/6f0ec85c4aca070985c00aaf9f4984f6d84bc759/docs/zh/feature-guide/data_preparation.md)。
2. **v0 完整恢复由 HF Trainer 实现，数据位置靠 `global_step` 推算并跳过批次，不持久化 sampler 游标。** `checkpoint-<step>` 在 `save_only_model: false`（默认）下包含模型（Full SFT 为 Safetensors，LoRA 为 `adapter_model.safetensors` + `adapter_config.json`）、`optimizer.pt`、`scheduler.pt`、`rng_state[_<rank>].pth`、`trainer_state.json`、`training_args.bin`。恢复时用 `global_step` 推出 epoch 与当前 epoch 已跑 micro-batch 数，调用 Accelerate `skip_first_batches` 快进 dataloader，并在快进后重新恢复 RNG。前提是 `world_size`、`per_device_train_batch_size`、`gradient_accumulation_steps`、数据集内容与顺序不变；`ignore_data_skip` 默认 `False`。
3. **v0 自动恢复只按目录名 `checkpoint-<最大数字>` 匹配，没有完成标记。** `get_last_checkpoint` 正则仅匹配 `^checkpoint\-(\d+)$`，不校验 `trainer_state.json` 是否写完或权重是否完整；训练中途崩在写 checkpoint 阶段时，`output_dir` 自动恢复可能选中半成品目录。v1 的 `TrainingCheckpointCoordinator` 引入了 `CHECKPOINT_COMPLETE` 标记、逐 rank `rng_state/rank_<rank>.pt` 和 `dataloader/rank_<rank>.pt`（有状态 batch generator 的 `state_dict()`），这些机制本身值得 Zerus Training Engine 在设计上参考。
4. **非 `pure_bf16` 的 `bf16: true` 混合精度下，LLaMA-Factory 会把可训练参数强制升到 FP32。** LoRA 只升 adapter 参数（基座冻结权重保持 `torch_dtype="auto"`，通常 BF16）；Full SFT 把所有可训练参数升到 FP32，前向在 BF16 autocast 下运行，优化器状态为 FP32。梯度检查点默认开启且 `use_reentrant_gc=True`、`use_cache=False`；注意力 `flash_attn` 默认 `auto`（在 CUDA 上不主动改 HF 默认注意力实现，通常落到 SDPA）。这些都是显存和吞吐对齐的一级变量。
5. **LoRA 的默认 `lora_alpha` 是 `2 * lora_rank`（不是 `lora_rank`），`lora_target: all` 的实际模块列表来自 Python `set` 迭代。** PEFT 中缩放为 `lora_alpha / r`（`use_rslora` 时为 `lora_alpha / sqrt(r)`），初始 `lora_A` 为 `kaiming_uniform_(a=sqrt(5))`、`lora_B` 为全零。跨引擎逐元素对照建议显式给出 `lora_rank`、`lora_alpha`、`lora_target` 列表和 `lora_dropout: 0.0`，并通过预先落盘的初始 adapter 权重对齐初始参数，避免依赖不同语言 RNG 初始化序列一致。
6. **Chat Template 在训练时与推理时的执行路径不同。** v0 训练编码用 LLaMA-Factory 自己的 slot `Formatter`（字符串走 `tokenizer.encode(..., add_special_tokens=False)`，`bos`/`eos` 槽位直接取 token id），不走 HF `apply_chat_template` 的 Jinja；但 `fix_jinja_template` 默认只在 `tokenizer.chat_template` 为空或 `replace_jinja_template=True` 时才替换 Jinja。因此推理冒烟测试用 `tokenizer.apply_chat_template` 时，必须与训练 `input_ids` 做抽样 token 级一致性核对，不能默认两者等价。`qwen` 模板还自带默认 system（`"You are Qwen, created by Alibaba Cloud. You are a helpful assistant."`），`qwen3` / `qwen3_nothink` / `llama3` 的 `default_system` 为空；`qwen3` 是 `ReasoningTemplate` 且 `enable_thinking` 默认 `True`（回复无 CoT 时会自动插入空思考块并计入 loss），官方 Qwen3 SFT 示例使用 `template: qwen3_nothink`。
7. **数据格式转换存在静默丢弃和隐式 prompt 注入。** `formatting: openai` 的转换器会给无 system 的样本注入 `"detailed thinking off"`（有 system 则追加到 system 尾部）；`sharegpt` 转换器无此注入，但严格校验 `user/assistant` 交替且总轮数为偶数（去掉 system 后），不合法样本在预处理后会被丢弃并打 warning。基准必须使用独立的 `dataset_dir`（内含专用 `dataset_info.json`），并断言零丢弃日志、预处理后样本数等于预期值。若要喂标准 OpenAI `{"messages":[{"role","content"}]}`，用 `sharegpt` + 显式 `columns`/`tags` 映射最干净。
8. **指标采集有若干默认值与统计口径陷阱。** `include_num_input_tokens_seen` 在 `transformers v5.26.0` 默认 `"no"`，不显式开启则 `trainer_log.jsonl` 没有 `throughput`/`total_tokens`，`log_history` 也没有 token 吞吐；而开启后非 padding 统计每个 micro-batch 都会做跨 rank `gather`，本身会扰动吞吐。`trainer_log.jsonl` 的 `throughput` 是“累计 token 数 / 本次启动后墙钟时间”，恢复训练后分子含续训前 token、分母只含续训后时间，会虚高（HF 自己的 `speed_metrics` 用会话增量修正了这一点）。`RECORD_VRAM=1` 记录的 `vram_allocated`/`vram_reserved` 是 rank 0 自启动以来的峰值（GiB，保留两位小数），不是逐步瞬时显存，也不反映其它 rank。`logging_nan_inf_filter` 默认 `True`，会把 NaN/Inf loss 替换成近期均值后写入日志。最终 `train_results.json` 不含 `train_tokens_per_second`（它只在周期 `log()` 里出现），但可在 `include_effective_tokens_per_second: true` 下获得 LLaMA-Factory 的 `effective_tokens_per_sec`。
9. **最干净的基准接入点是 Python API `run_exp(args: dict, callbacks=[...])`。** 它不修改上游源码即可注入 dict 配置和自定义 `TrainerCallback`（或在外层包装 `Trainer._save_checkpoint` / `Trainer.evaluate` 计时），拿到精确的优化器步时间、保存耗时、评估耗时和逐 rank 显存，弥补内置 `trainer_log.jsonl` 不记录 checkpoint/eval 耗时的问题。
10. **同模型/同数据/同硬件对照应拆成两级数据一致性与两条运行通道。** 先用 `tokenized_path`（或导出预处理后的 `input_ids`/`labels`）核对 Zerus 原生 JSONL+Chat Template 管线与 LLaMA-Factory 预处理结果逐样本相等（数据一致性），再在完全相同的 token 序列和顺序上比训练循环（引擎数值/吞吐一致性）；并把“吞吐/显存通道”（关闭周期 eval 和 checkpoint 保存）与“数值/恢复/验收通道”（开启 `logging_steps`、定期 eval、定期 save 并做断点续训）分开跑。`train_runtime` 包含循环内 eval 与 checkpoint 保存时间，不能直接当纯训练吞吐分母。

## 1. 版本、依赖边界与 v0/v1 双路径辨析

### 1.1 依赖版本边界（`pyproject.toml`）

| 依赖 | LLaMA-Factory 声明范围 | 说明与源码位置 |
|---|---|---|
| Python | `>=3.11.0` | [pyproject.toml](https://github.com/hiyouga/LLaMA-Factory/blob/6f0ec85c4aca070985c00aaf9f4984f6d84bc759/pyproject.toml) |
| torch / torchvision / torchaudio | `>=2.4.0` / `>=0.19.0` / `>=2.4.0` | `model/loader.py:310-325` 对 `torch 2.9.x` 且含 `Conv3D` 的模型直接抛错（纯文本 Qwen/Llama 无 Conv3D，不受此分支影响） |
| transformers | `>=4.55.0,<=5.26.0,!=4.57.0,!=5.6.0` | 跨 v4/v5 大版本兼容，字段与默认值存在差异（见下文） |
| datasets | `>=2.16.0,<=4.0.0` | 本地 JSON/JSONL 通过 `datasets.load_dataset("json", ...)` 读取 |
| accelerate | `>=1.3.0,<=1.11.0` | 负责 AMP autocast、DDP 包装、梯度累积同步和 `skip_first_batches` |
| peft | `>=0.18.0,<=0.18.1` | 当前 `main` 严格锁定 0.18.x（社区更新版本更高，安装时不要放开让 pip 升级） |
| trl | `>=0.18.0,<=0.24.0` | `model/loader.py:32` 模块顶层 `from trl import AutoModelForCausalLMWithValueHead`，跑纯 SFT 也必须装 trl |
| safetensors | 未限定版本 | `pyproject.toml` 核心依赖之一 |

`transformers` 大版本差异对基准配置和指标有直接影响（均按 `transformers v5.26.0` 源码核实）：

- `v5.26.0` 中 `TrainingArguments` **没有 `save_safetensors` 字段，也没有 `warmup_ratio` 字段**；传入 `save_safetensors` 会触发 LLaMA-Factory `_parse_args` 的 unknown args `ValueError`（除非 `ALLOW_EXTRA_ARGS=1`）。LLaMA-Factory 的 `_map_warmup_ratio` 会把 `warmup_ratio` 转成 `warmup_steps`（`warmup_steps` 在 v5 为 `float`，支持 `[0,1)` 比例或整数步数，见 [training_args.py:L798-L802](https://github.com/huggingface/transformers/blob/29794f6f32e02c53c7ef47e0435fe51e5dd569cb/src/transformers/training_args.py#L798-L802)、[parser.py:L155-L167](https://github.com/hiyouga/LLaMA-Factory/blob/6f0ec85c4aca070985c00aaf9f4984f6d84bc759/src/llamafactory/hparams/parser.py#L155-L167)）。
- `v5.26.0` 的默认优化器 `optim` 在 `torch>=2.8` 时变为 `"adamw_torch_fused"`，否则为 `"adamw_torch"`（[training_args.py:L806-L813](https://github.com/huggingface/transformers/blob/29794f6f32e02c53c7ef47e0435fe51e5dd569cb/src/transformers/training_args.py#L806-L813)）。基准必须显式指定 `optim`，不能依赖默认值。
- `v5.26.0` 中 `include_num_input_tokens_seen` 默认 `"no"`（[training_args.py:L1028-L1035](https://github.com/huggingface/transformers/blob/29794f6f32e02c53c7ef47e0435fe51e5dd569cb/src/transformers/training_args.py#L1028-L1035)）、`skip_memory_metrics` 默认 `True`（[training_args.py:L1475-L1479](https://github.com/huggingface/transformers/blob/29794f6f32e02c53c7ef47e0435fe51e5dd569cb/src/transformers/training_args.py#L1475-L1479)）、`average_tokens_across_devices` 默认 `True`（[training_args.py:L858-L864](https://github.com/huggingface/transformers/blob/29794f6f32e02c53c7ef47e0435fe51e5dd569cb/src/transformers/training_args.py#L858-L864)）、`logging_nan_inf_filter` 默认 `True`（[training_args.py:L1022-L1027](https://github.com/huggingface/transformers/blob/29794f6f32e02c53c7ef47e0435fe51e5dd569cb/src/transformers/training_args.py#L1022-L1027)）。
- 若基准改用 `transformers 4.56.2`（commit `04a6c04a33fd1fab9a12f95ccb9c6be0004e487a`），字段和默认值需另行按该 tag 核对；本文示例配置统一按已逐字段核实的 `transformers==5.26.0` 给出。

### 1.2 v0 与 v1 双路径对照

入口分岔在 [src/llamafactory/cli.py#L16-L24](https://github.com/hiyouga/LLaMA-Factory/blob/6f0ec85c4aca070985c00aaf9f4984f6d84bc759/src/llamafactory/cli.py#L16-L24)：`is_env_enabled("USE_V1")`（默认 `"0"`，判定规则为小写后属于 `{"true","y","1"}`，见 `extras/misc.py:289-291`）为真时走 `v1.launcher`，否则走经典 `launcher`。

| 维度 | v0（默认路径，基准采用） | v1（`USE_V1=1`） |
|---|---|---|
| 训练子命令与入口 | `llamafactory-cli train config.yaml` -> `train/tuner.py:run_exp`（[launcher.py:L154-L157](https://github.com/hiyouga/LLaMA-Factory/blob/6f0ec85c4aca070985c00aaf9f4984f6d84bc759/src/llamafactory/launcher.py#L154-L157)） | `llamafactory-cli sft config.yaml` 或 `train` -> `v1/trainers/sft_trainer.py:run_sft`（[v1/launcher.py:L142-L157](https://github.com/hiyouga/LLaMA-Factory/blob/6f0ec85c4aca070985c00aaf9f4984f6d84bc759/src/llamafactory/v1/launcher.py#L142-L157)） |
| Trainer 基座 | HF `Seq2SeqTrainer` 子类 `CustomSeq2SeqTrainer`（[train/sft/trainer.py:L48](https://github.com/hiyouga/LLaMA-Factory/blob/6f0ec85c4aca070985c00aaf9f4984f6d84bc759/src/llamafactory/train/sft/trainer.py#L48)） | 自研 `BaseTrainer` 子类 `SFTTrainer`（[v1/trainers/sft_trainer.py:L26-L72](https://github.com/hiyouga/LLaMA-Factory/blob/6f0ec85c4aca070985c00aaf9f4984f6d84bc759/src/llamafactory/v1/trainers/sft_trainer.py#L26-L72)） |
| 训练参数结构 | 平铺 `stage: sft`、`finetuning_type`、`model_name_or_path`、`dataset`、`template`、`per_device_train_batch_size` 等 | 嵌套 `model`、`train_dataset`、`peft_config`、`dist_config`、`micro_batch_size` 等 |
| LoRA 默认参数 | `r=8`、`alpha=2r`、`dropout=0.0`、`target=all`（[finetuning_args.py:L69-L101](https://github.com/hiyouga/LLaMA-Factory/blob/6f0ec85c4aca070985c00aaf9f4984f6d84bc759/src/llamafactory/hparams/finetuning_args.py#L69-L101)） | 示例默认 `r=16`、`alpha=32`、`dropout=0.05`、`target_modules=all`（[examples/v1/train_lora/train_lora_sft.yaml](https://github.com/hiyouga/LLaMA-Factory/blob/6f0ec85c4aca070985c00aaf9f4984f6d84bc759/examples/v1/train_lora/train_lora_sft.yaml)），参数默认值不同，勿混用 |
| 多轮监督范围 | 默认监督所有 assistant 轮次（`mask_history: false`） | 文档说明多轮对话展开为多条样本，每条只监督最后一个 assistant turn（[data_preparation.md](https://github.com/hiyouga/LLaMA-Factory/blob/6f0ec85c4aca070985c00aaf9f4984f6d84bc759/docs/zh/feature-guide/data_preparation.md)）——监督 token 集与 v0 不同 |
| 验证 Loss / 指标 | 支持 `do_eval`、`eval_dataset`、`val_size`、`eval_strategy`、`compute_accuracy`、可选 BLEU/ROUGE（[train/sft/workflow.py:L74-L87](https://github.com/hiyouga/LLaMA-Factory/blob/6f0ec85c4aca070985c00aaf9f4984f6d84bc759/src/llamafactory/train/sft/workflow.py#L74-L87)、[L146-L150](https://github.com/hiyouga/LLaMA-Factory/blob/6f0ec85c4aca070985c00aaf9f4984f6d84bc759/src/llamafactory/train/sft/workflow.py#L146-L150)） | `data_preparation.md` 明确写明“`eval_dataset` 字段已定义，评估流程尚未实现” |
| 独立 `eval` 子命令 | 直接 `raise NotImplementedError("Evaluation will be deprecated in the future.")`（[launcher.py:L146-L147](https://github.com/hiyouga/LLaMA-Factory/blob/6f0ec85c4aca070985c00aaf9f4984f6d84bc759/src/llamafactory/launcher.py#L146-L147)），训练内 `do_eval` 不受影响 | v1 `launcher.py` 无 `eval` 分支 |
| 恢复语义 | `resume_from_checkpoint`（路径或省略时自动检测最后 checkpoint） | 支持 `resume_from_checkpoint: auto`（[model_saving.md](https://github.com/hiyouga/LLaMA-Factory/blob/6f0ec85c4aca070985c00aaf9f4984f6d84bc759/docs/zh/feature-guide/model_saving.md)、[checkpoint.py:L142-L154](https://github.com/hiyouga/LLaMA-Factory/blob/6f0ec85c4aca070985c00aaf9f4984f6d84bc759/src/llamafactory/v1/core/utils/checkpoint.py#L142-L154)） |
| LoRA 合并导出 | `llamafactory-cli export export.yaml`（`model_name_or_path` + `adapter_name_or_path` + `export_dir`） | `llamafactory-cli merge merge.yaml`（`model` + `peft_config`）（[v1/launcher.py:L128-L131](https://github.com/hiyouga/LLaMA-Factory/blob/6f0ec85c4aca070985c00aaf9f4984f6d84bc759/src/llamafactory/v1/launcher.py#L128-L131)） |
| 环境信息子命令 | `llamafactory-cli env` 输出 torch/transformers/peft/accelerate/trl/deepspeed 版本、GPU 型号/数量/显存、git commit 等（[extras/env.py:L25-L118](https://github.com/hiyouga/LLaMA-Factory/blob/6f0ec85c4aca070985c00aaf9f4984f6d84bc759/src/llamafactory/extras/env.py#L25-L118)） | `env` 和 `version` 均 `raise NotImplementedError`（[v1/launcher.py:L133-L138](https://github.com/hiyouga/LLaMA-Factory/blob/6f0ec85c4aca070985c00aaf9f4984f6d84bc759/src/llamafactory/v1/launcher.py#L133-L138)） |
| 中文官方文档位置 | `data/README.md`、`examples/train_full/*`、`examples/train_lora/*` | `docs/zh/feature-guide/*`、`docs/zh/configuration/*` |

结论：v0 是成熟且具备验证 Loss、完整恢复、HF/PEFT 产物格式的默认路径，**作为 Phase 1 基准唯一指定对照路径（`USE_V1=0`）**。v1 的自研 Checkpoint 协调器在工程语义上有参考价值，见 §2.9。

## 2. v0 SFT/LoRA 工作流拆解（Phase 1 关注面）

### 2.1 启动、参数解析与端到端执行顺序

1. **配置读取与覆盖**：`read_args` 支持 `.yaml`/`.yml`（OmegaConf 加载后合并 `OmegaConf.from_cli(sys.argv[2:])` 的点键覆盖，例如 `learning_rate=5e-5`）或 `.json` 文件；否则把 `sys.argv[1:]` 作为参数列表交给 `HfArgumentParser`。传入 Python `dict` 时直接走 `parser.parse_dict`（见 [hparams/parser.py#L118-L133](https://github.com/hiyouga/LLaMA-Factory/blob/6f0ec85c4aca070985c00aaf9f4984f6d84bc759/src/llamafactory/hparams/parser.py#L118-L133)、[L170-L184](https://github.com/hiyouga/LLaMA-Factory/blob/6f0ec85c4aca070985c00aaf9f4984f6d84bc759/src/llamafactory/hparams/parser.py#L170-L184)）。未识别参数默认报错而非忽略。
2. **多卡自动转交 torchrun**：`llamafactory-cli train` 在 `get_device_count() > 1`（或 `FORCE_TORCHRUN=1` 或 `USE_MCA`/`USE_MEGATRON_BRIDGE`）且未启用 Ray/KT 时，重新执行：
   `torchrun --nnodes {NNODES|1} --node_rank {NODE_RANK|0} --nproc_per_node {NPROC_PER_NODE|设备数} --master_addr {MASTER_ADDR|127.0.0.1} --master_port {MASTER_PORT|自动找空闲端口} src/llamafactory/launcher.py <剩余参数>`。
   子进程通过 `if __name__ == "__main__": run_exp()` 直接运行（[launcher.py:L60-L134](https://github.com/hiyouga/LLaMA-Factory/blob/6f0ec85c4aca070985c00aaf9f4984f6d84bc759/src/llamafactory/launcher.py#L60-L134)、[L182-L185](https://github.com/hiyouga/LLaMA-Factory/blob/6f0ec85c4aca070985c00aaf9f4984f6d84bc759/src/llamafactory/launcher.py#L182-L185)）。弹性重启仅在设置 `RDZV_ID` 时启用，否则 `MAX_RESTARTS` 默认 `0`（非弹性）。
3. **启动器默认注入环境变量**：`OPTIM_TORCH` 默认 `"1"`，会强制设置 `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` 和 `TORCH_NCCL_AVOID_RECORD_STREAMS=1`（[launcher.py:L80-L83](https://github.com/hiyouga/LLaMA-Factory/blob/6f0ec85c4aca070985c00aaf9f4984f6d84bc759/src/llamafactory/launcher.py#L80-L83)）。若基准希望自定义 `PYTORCH_CUDA_ALLOC_CONF`，必须显式设 `OPTIM_TORCH=0` 防止被覆盖。
4. **单卡运行模式**：`get_device_count()==1` 且未设 `FORCE_TORCHRUN` 时不启动 torchrun，单进程执行（HF `parallel_mode` 为 `NOT_PARALLEL`）。`get_train_args` 只拒绝 `ParallelMode.NOT_DISTRIBUTED`（即多 GPU 单进程 DataParallel，提示用 `llamafactory-cli` 或 `torchrun` 启动），见 [parser.py:L506-L507](https://github.com/hiyouga/LLaMA-Factory/blob/6f0ec85c4aca070985c00aaf9f4984f6d84bc759/src/llamafactory/hparams/parser.py#L506-L507)。若显式用 `torchrun --nproc_per_node=1` 启动，则按 DDP 初始化进程组（NCCL）。
5. **Callback 装配**：`_training_function` 依次挂 `LogCallback()`、`PissaConvertCallback`（仅 PiSSA）、SwanLab（可选）、`EarlyStoppingCallback`（仅设 `early_stopping_steps` 时）、`TorchProfilerCallback`（可选）、`ModuleProfilerCallback`（可选），最后挂 `ReporterCallback`（把 `model_args/data_args/finetuning_args/generating_args` 的 `to_dict()` 写入 wandb/trackio/swanlab 配置，`report_to: none` 时基本不做事），然后 `stage == "sft"` 调 `run_sft`，结束时销毁进程组（[train/tuner.py#L69-L165](https://github.com/hiyouga/LLaMA-Factory/blob/6f0ec85c4aca070985c00aaf9f4984f6d84bc759/src/llamafactory/train/tuner.py#L69-L165)）。
6. **SFT 主流程严格顺序**（[train/sft/workflow.py#L49-L53](https://github.com/hiyouga/LLaMA-Factory/blob/6f0ec85c4aca070985c00aaf9f4984f6d84bc759/src/llamafactory/train/sft/workflow.py#L49-L53)）：
   `load_tokenizer(model_args)` -> `get_template_and_fix_tokenizer(tokenizer, data_args)` -> `get_dataset(template, ...)`（用修正后的 tokenizer/template 分词） -> `load_model(tokenizer, ..., is_trainable=do_train)`（`resize_vocab` 在此阶段执行） -> 构造 `SFTDataCollatorWith4DAttentionMask` -> 构造 `CustomSeq2SeqTrainer` -> `trainer.train(resume_from_checkpoint=...)` -> `trainer.save_model()` -> 记录并保存 `train` 指标 -> `trainer.save_state()` -> 可选画 loss 图 -> `do_eval` 则 `trainer.evaluate` -> `do_predict` 则生成预测。

### 2.2 模型、Tokenizer、混合精度与梯度检查点

#### Tokenizer 与 Processor

- `AutoTokenizer.from_pretrained(model_name_or_path, use_fast=use_fast_tokenizer（默认 True）, split_special_tokens, padding_side="right", trust_remote_code, cache_dir, revision=model_revision, token=...)`；捕获到 `ValueError` 时会用相反的 `use_fast` 重试一次（[model/loader.py#L61-L100](https://github.com/hiyouga/LLaMA-Factory/blob/6f0ec85c4aca070985c00aaf9f4984f6d84bc759/src/llamafactory/model/loader.py#L61-L100)）。`padding_side` 在训练加载时被固定为 `"right"`（推理引擎内部再切到 left）。
- `patch_tokenizer` 把 `tokenizer._pad` 重绑为 `PreTrainedTokenizerBase._pad`（保证 padding 一致性），并在设置 `add_tokens` / `add_special_tokens` 时添加 token；若有新增 token 会自动把 `model_args.resize_vocab` 改为 `True`（[model/patcher.py#L323-L345](https://github.com/hiyouga/LLaMA-Factory/blob/6f0ec85c4aca070985c00aaf9f4984f6d84bc759/src/llamafactory/model/patcher.py#L323-L345)）。
- 额外尝试 `AutoProcessor.from_pretrained`，仅当类名包含 `"Processor"` 时保留，否则丢弃为 `None`（[loader.py:L103-L123](https://github.com/hiyouga/LLaMA-Factory/blob/6f0ec85c4aca070985c00aaf9f4984f6d84bc759/src/llamafactory/model/loader.py#L103-L123)）。对纯文本模型该值通常为 `None`，此时 `CustomSeq2SeqTrainer` 不会关闭 `model_accepts_loss_kwargs`；只有 `processor is not None` 时才会设 `self.model_accepts_loss_kwargs = False`（[train/sft/trainer.py#L118-L121](https://github.com/hiyouga/LLaMA-Factory/blob/6f0ec85c4aca070985c00aaf9f4984f6d84bc759/src/llamafactory/train/sft/trainer.py#L118-L121)），后者会让梯度累积退回按 micro-batch 平均 loss 的归一化分支。基准前建议确认日志和 `processor` 加载结果符合预期（纯文本 Qwen/Llama 若本地 `AutoProcessor` 返回的是 Processor 包装类，需实测确认 `processor is None` 这一影响 loss 归一化的分支条件）。**这是源码中一处与模型词表/Processor 类名相关的隐含行为，应列入基准启动前检查项。**

#### 模型加载、注意力与 RoPE/KV cache

- `load_config` 用 `AutoConfig.from_pretrained`，随后 `patch_config` 设置 `compute_dtype`（未指定时 `bf16`/`fp16`/`pure_bf16` 已分别映射为 bfloat16/float16；都未设则用 `infer_optim_dtype` 在支持 BF16 的 GPU 上选 bfloat16，否则 fp16/fp32，见 `extras/misc.py:268-275`、`patcher.py:375-380`）、注意力实现、RoPE、量化、KV cache 等。
- `flash_attn` 枚举取值 `auto`（默认）、`disabled`（映射 eager）、`sdpa`、`fa2`、`fa3`（`extras/constants.py:149-154`）。在 CUDA 上 `auto` 分支直接 `return`，不修改 `config._attn_implementation`，交给 HF `AutoModelForCausalLM.from_pretrained` 默认策略（transformers 默认优先 SDPA，若安装并配置 FA2 也不会因 `auto` 自动切 FA2）；`sdpa`/`fa2`/`fa3` 分支显式写 `config._attn_implementation`（`fa2` 未安装时只打 warning 并 `return`，不报错——因此基准必须读回 `model.config._attn_implementation` 或检查日志确认真实生效的注意力后端）。见 [model/model_utils/attention.py#L32-L126](https://github.com/hiyouga/LLaMA-Factory/blob/6f0ec85c4aca070985c00aaf9f4984f6d84bc759/src/llamafactory/model/model_utils/attention.py#L32-L126)。
- `load_model` 调 `AutoModelForCausalLM.from_pretrained(..., torch_dtype="auto", config=config)`；`parser.py:688` 设置 `model_args.device_map = {"": get_current_device()}`（每个 rank 把整模型放到本进程对应 GPU，非模型并行切分）。`train_from_scratch` 可走 `from_config`，Phase 1 不涉及。训练时最后 `model.train()`，并打印 `trainable params / all params / trainable%`（[loader.py:L261-L355](https://github.com/hiyouga/LLaMA-Factory/blob/6f0ec85c4aca070985c00aaf9f4984f6d84bc759/src/llamafactory/model/loader.py#L261-L355)）。可用 `print_param_status: true` 打印每个参数的 `dtype/device/trainable`（仅 local rank 0），适合做参数可训练性核对。
- `patch_model` 会把 `generation_config.json` 中 `do_sample=False` 但 `temperature/top_p/typical_p` 非默认（1.0）的情况改成 `do_sample=True`（[patcher.py#L447-L453](https://github.com/hiyouga/LLaMA-Factory/blob/6f0ec85c4aca070985c00aaf9f4984f6d84bc759/src/llamafactory/model/patcher.py#L447-L453)）——做贪心冒烟测试时不要依赖未经检查的 `generation_config` 默认值，直接显式传 `do_sample=False` 并用干净的 `GenerationConfig`。
- 默认关闭的增强功能：`enable_liger_kernel=False`、`use_unsloth=False`、`shift_attn=False`、`upcast_layernorm=False`、`upcast_lmhead_output=False`、`resize_vocab=False`、`quantization_bit=None`、`trust_remote_code=False`（`model_args.py`，注意官方 Qwen3 示例设了 `trust_remote_code: true`，对内置 `qwen3`/`llama` 架构不必要；基准显式固定即可）。Liger kernel 和 Unsloth 会替换算子实现，基准必须与 Zerus 两边同时明确开/关，默认建议关。

#### 梯度检查点与混合精度（显存与吞吐一级变量）

- 梯度检查点默认开启：`disable_gradient_checkpointing=False`，`use_reentrant_gc=True`（`model_args.py:149-155`）。`prepare_model_for_training` 在 `disable_gradient_checkpointing=False` 时调用 `model.gradient_checkpointing_enable(...)` 并把 `model.config.use_cache = False`（[model/model_utils/checkpointing.py#L189-L203](https://github.com/hiyouga/LLaMA-Factory/blob/6f0ec85c4aca070985c00aaf9f4984f6d84bc759/src/llamafactory/model/model_utils/checkpointing.py#L189-L203)）。`use_reentrant_gc=True` 与 `False` 的显存占用和重计算图行为不同；基准 YAML 必须显式写 `disable_gradient_checkpointing` 和 `use_reentrant_gc` 并与 Zerus 对齐。
- 训练参数 dtype 决策在 `init_adapter`（[model/adapter.py#L337-L349](https://github.com/hiyouga/LLaMA-Factory/blob/6f0ec85c4aca070985c00aaf9f4984f6d84bc759/src/llamafactory/model/adapter.py#L337-L349)）：
  - 默认（非 `pure_bf16`、非量化、非 ZeRO-3）`cast_trainable_params_to_fp32 = True`，把可训练参数 `.data` 转 `torch.float32`。
  - 因此 `bf16: true` + `pure_bf16: false`（HF 标准 AMP）时：**Full SFT 的全部模型参数为 FP32**，前向由 Accelerate 的 BF16 autocast 计算；**LoRA 的 adapter 参数为 FP32，冻结基座参数保持加载时的 `torch_dtype="auto"`（通常 BF16）**；优化器 `exp_avg`/`exp_avg_sq` 在 FP32 参数上构建。开启 `pure_bf16: true` 则参数保持半精度（要求设备支持 BF16，且与 ZeRO-3 互斥，`parser.py:536-545`）。两种模式的参数显存和 AdamW 动量显存差异很大（FP32 master weights 模式约 4B/param 权重 + 4B grad + 8B Adam 状态，另有 autocast 低精度副本开销），必须与 Zerus 选择的数值精度模型一致后再比显存与吞吐。
  - `parser.py:682-685` 在 `bf16=True` 或 `pure_bf16=True` 时把 `model_args.compute_dtype` 设为 `torch.bfloat16`，`fp16=True` 设为 `torch.float16`；Collator 末尾把浮点输入张量转为 `compute_dtype`（`collator.py:570-572`）。
  - `parser.py:608-609` 在 `bf16` 和 `fp16` 都没开时打 warning 建议开启混合精度。

### 2.3 Full SFT 与 LoRA 的参数化、PEFT 兼容与模块范围

#### Full SFT

`_setup_full_tuning`（[model/adapter.py#L38-L55](https://github.com/hiyouga/LLaMA-Factory/blob/6f0ec85c4aca070985c00aaf9f4984f6d84bc759/src/llamafactory/model/adapter.py#L38-L55)）在 `is_trainable=True` 时遍历 `model.named_parameters()`，除 `get_forbidden_modules` 命中的模块名外全部保持可训练，并按上面的规则转 FP32。对稠密 Qwen2.5/Qwen3（非 MoE 纯文本）、Llama-3 这类 decoder-only 模型，`forbidden_modules` 默认无冻结层，对应 `finetuning_type: full` 即 Zerus GLOSSARY 中的 **Full SFT**（全参数可训练，不涉及模型或优化器 Sharding）。MoE 模型会走额外专家并行辅助逻辑，Phase 1 模型范围限定稠密即可避开。

#### LoRA 参数与 PEFT 映射

| 参数 | LF v0 默认值与规则 | 源码位置 |
|---|---|---|
| `finetuning_type` | 默认 `"lora"`（可选 `full`/`freeze`/`oft`）；Phase 1 LoRA 显式写 `"lora"` | `finetuning_args.py:472-474` |
| `lora_rank` (`r`) | 默认 `8` | `finetuning_args.py:77-79` |
| `lora_alpha` | 默认 `None`，`__post_init__` 变为 `lora_alpha or lora_rank * 2`，即 **默认 alpha/r = 2.0** | [finetuning_args.py#L618-L621](https://github.com/hiyouga/LLaMA-Factory/blob/6f0ec85c4aca070985c00aaf9f4984f6d84bc759/src/llamafactory/hparams/finetuning_args.py#L618-L621) |
| `lora_dropout` | 默认 `0.0`（PEFT 中作用于 LoRA 输入 `x` 的 dropout；开启后引入 RNG 消耗） | `finetuning_args.py:73-75` |
| `lora_target` | 字符串或逗号分隔列表，默认 `"all"`；`["all"]` 时调用 `find_all_linear_modules` | `finetuning_args.py:81-82,619`；`adapter.py:229-232` |
| `use_rslora` / `use_dora` / `pissa_init` | 均默认 `False`；`pissa_init` 会把 `init_lora_weights` 改为 `"pissa"`（或 `pissa_niter_*`） | `finetuning_args.py:99-112`；`adapter.py:263-264,288-295` |
| `additional_target` | 默认 `None`，映射 PEFT `modules_to_save`；若 `resize_vocab=True` 且未指定 `additional_target`，自动把 embedding/lm_head 名加入可训练并告警 | `adapter.py:246-255,265` |

`find_all_linear_modules`（[model/model_utils/misc.py#L28-L52](https://github.com/hiyouga/LLaMA-Factory/blob/6f0ec85c4aca070985c00aaf9f4984f6d84bc759/src/llamafactory/model/model_utils/misc.py#L28-L52)）扫描 `model.named_modules()`，挑选类名含 `"Linear"` 且不含 `"Embedding"` 的模块，排除名字含 `lm_head`（以及多模态 vision tower/projector 等）的项，最后 `return list(module_names)`——**`module_names` 是 `set`，转成 `list` 的顺序受 `PYTHONHASHSEED` 影响**。虽然 PEFT 按名称匹配模块时顺序不改变可训练参数集合，但初始化 RNG 的调用顺序会随模块遍历顺序变化，且 `print` 出的目标模块列表顺序不稳定。因此基准应显式指定 `lora_target: q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj`（或显式列出所需子集），并核对日志中实际命中模块名与可训练参数量。

`lora_target` 显式列表直接传给 PEFT `LoraConfig(target_modules=...)`，PEFT 会按模块叶子名匹配（`target_modules` 为列表时匹配叶子后缀名）。构建配置（[model/adapter.py#L257-L308](https://github.com/hiyouga/LLaMA-Factory/blob/6f0ec85c4aca070985c00aaf9f4984f6d84bc759/src/llamafactory/model/adapter.py#L257-L308)）：

```python
LoraConfig(
    task_type=TaskType.CAUSAL_LM,
    inference_mode=False,
    r=..., lora_alpha=..., lora_dropout=..., target_modules=...,
    use_rslora=..., use_dora=..., modules_to_save=additional_target,
)
# -> peft.get_peft_model(model, peft_config)
```

PEFT `v0.18.1` 侧已核实的数值语义（[src/peft/tuners/lora/layer.py](https://github.com/huggingface/peft/blob/e3398fc05c556f64a8e8dc248628bae657107488/src/peft/tuners/lora/layer.py#L195-L265)）：

- 缩放系数：`use_rslora=True` 时为 `lora_alpha / sqrt(r)`，否则为 `lora_alpha / r`（`layer.py:201-203`）。合并导出 `merge_and_unload` 后的权重为 `W_base + scaling * (B @ A)` 方向的增量（等价于增量矩阵乘 `scaling`）。Zerus LoRA 与 PEFT 产物合并时必须使用同一缩放公式，并在导出 PEFT adapter 时保持 `lora_alpha` 与 `r` 写入 `adapter_config.json` 一致。
- 默认初始化（`init_lora_weights=True`）：`lora_A.weight` 为 `nn.init.kaiming_uniform_(a=math.sqrt(5))`（与 `nn.Linear` 默认一致），`lora_B.weight` 为 `torch.zeros_`（`layer.py:248-261`）；未传 `bias` 参数时 PEFT `LoraConfig.bias` 默认 `"none"`。因为 `B` 初始为零，第 0 个优化步输出增量 `B@A=0`，该步梯度中 `∂L/∂A` 为零（`weight_decay=0` 时只更新 `B`），第 1 步起 `A` 才开始变化——调试逐元素对齐时应利用这一性质定位问题。
- 初始 `lora_A` 的数值由初始化时的全局 RNG 和模块遍历顺序决定。若要求 Zerus 与 LF 从完全相同的 LoRA 初值出发做 step-by-step loss/权重对照，最可靠的方式是先用固定种子生成并导出一份初始 PEFT adapter（`adapter_config.json` + `adapter_model.safetensors`），在 LF v0 中设 `adapter_name_or_path: <初始 adapter 目录>`（`create_new_adapter` 默认 `False`）使 LF 通过 `PeftModel.from_pretrained(..., is_trainable=True)` 加载这批给定初值，而不是新建随机 adapter（见 `adapter.py:181-218`；此时 `r`/`alpha`/`dropout` 以该目录的 `adapter_config.json` 为准，须与两边一致）。Zerus 侧在测试工具中直接读取对应 `lora_A`/`lora_B` Safetensors 张量注入即可，不要求 Zerus 产品功能支持任意 adapter 续训（地图 Out of scope）。

#### 其他 LoRA 相关行为

- **DDP 参数查找**：当分布式训练且 `finetuning_type == "lora"` 且用户未设 `ddp_find_unused_parameters` 时，自动设为 `False`（[parser.py#L638-L644](https://github.com/hiyouga/LLaMA-Factory/blob/6f0ec85c4aca070985c00aaf9f4984f6d84bc759/src/llamafactory/hparams/parser.py#L638-L644)）。LoRA 基准可显式写 `ddp_find_unused_parameters: false`。
- **`adapter_name_or_path` 与 `resume_from_checkpoint` 的区别**（容易混淆）：
  - `adapter_name_or_path` 属于 `ModelArguments`，在**建模阶段**加载 adapter 权重（多个路径时前 `N-1` 个依次 `merge_and_unload()` 合并进基座，最后一个在 `is_trainable=True` 且 `create_new_adapter=False` 时作为可训练 adapter 加载，`adapter.py:181-226`）。它**不恢复**优化器、scheduler、RNG 或 `global_step`。
  - `resume_from_checkpoint` 属于训练循环参数，走 HF Trainer 完整恢复：LoRA 时从 checkpoint 目录加载 `adapter_model.safetensors`（`model.load_adapter(..., is_trainable=True)`，见 [hf trainer.py:L3748-L3777](https://github.com/huggingface/transformers/blob/29794f6f32e02c53c7ef47e0435fe51e5dd569cb/src/transformers/trainer.py#L3748-L3777)），并恢复 optimizer/scheduler/RNG/`global_step`。Phase 1 “完整恢复”对应后者；Zerus 地图中“加载任意现有 PEFT Adapter 继续训练”在 Out of scope 中，指的是前一种产品功能，不影响用前者作为基准实验的初值注入手段。
- **LoRA 产物兼容**：HF Trainer 对 `PeftModel` 调 `save_pretrained` 后写出 `adapter_config.json` + `adapter_model.safetensors`（含 `lora_A.weight`、`lora_B.weight` 键，PEFT 标准命名），基座权重不重复保存。Zerus 产出的 adapter 若要兼容 PEFT，须核对 `adapter_config.json` 的 `peft_type: "LORA"`、`task_type: "CAUSAL_LM"`、`r`、`lora_alpha`、`lora_dropout`、`target_modules`、`base_model_name_or_path`（以及 `use_rslora`/`use_dora` 标志），并用 PEFT `PeftModel.from_pretrained` 加载做一次双向交叉验证（LLaMA-Factory adapter -> Zerus 加载校验数值；Zerus adapter -> PEFT 加载合并校验数值）。

### 2.4 数据加载、格式转换、Chat Template 与 Collator

#### 数据集发现与本地文件读取

- v0 的 `dataset` / `eval_dataset` 参数填写的是**数据集名称列表**（逗号分隔），`get_dataset_list` 到 `<dataset_dir>/dataset_info.json` 中查表（`DATA_CONFIG = "dataset_info.json"`，`extras/constants.py:37`；默认 `dataset_dir: "data"`）。本地文件在 `dataset_info.json` 中以 `"file_name"` 指定，路径为 `os.path.join(dataset_dir, dataset_name)`；文件必须是相同扩展名，否则报错。支持扩展名来自 `FILEEXT2TYPE`（`data/README.md:5` 列出 `json`、`jsonl`、`csv`、`parquet`、`arrow`），本地文件走 `load_dataset(path=..., data_files=..., split=..., num_proc=..., cache_dir=...)`（[data/loader.py#L51-L91](https://github.com/hiyouga/LLaMA-Factory/blob/6f0ec85c4aca070985c00aaf9f4984f6d84bc759/src/llamafactory/data/loader.py#L51-L91)、[L131-L141](https://github.com/hiyouga/LLaMA-Factory/blob/6f0ec85c4aca070985c00aaf9f4984f6d84bc759/src/llamafactory/data/loader.py#L131-L141)）。`dataset_dir` 参数本身默认是字符串路径（`data_args.py:38-41`），为隔离基准数据，直接新建专用目录并在其中放基准专用的 `dataset_info.json`，`dataset_dir` 指向该目录即可，**不要修改上游仓库的 `data/dataset_info.json`**。
- `num_samples`（`dataset_info.json` 字段）会调用 `np.random.permutation` 抽样，样本不足时 `np.random.choice` 重复补足（[loader.py#L145-L155](https://github.com/hiyouga/LLaMA-Factory/blob/6f0ec85c4aca070985c00aaf9f4984f6d84bc759/src/llamafactory/data/loader.py#L145-L155)），不宜用于严格同数据对照；`max_samples`（`data_args.max_samples`）则是确定性的 `dataset.select(range(min(max_samples, len)))`（取文件前 N 条，[loader.py#L157-L159](https://github.com/hiyouga/LLaMA-Factory/blob/6f0ec85c4aca070985c00aaf9f4984f6d84bc759/src/llamafactory/data/loader.py#L157-L159)）。最稳妥是预生成固定行数与固定 SHA-256 的 `train.jsonl`/`val.jsonl`，不设 `num_samples`，`max_samples` 留 `null` 或设为显式整数。
- 多数据集混合默认 `mix_strategy: concat`（`concatenate_datasets` 按给定顺序拼接；非流式模式不建议 `interleave_*`）。基准建议每个臂只用单一训练文件和单一验证文件，消除混合顺序变量。
- 验证集两种来源互斥：`eval_dataset`（独立数据集名称）或 `val_size > 0`（非流式时 `dataset.train_test_split(test_size=val_size, seed=seed)`，整数当条数、浮点当比例；`data_utils.py:99-117`）。两者同时设置抛 `ValueError`。推荐用独立的 `val.jsonl` + `eval_dataset` 并在 `val_size: 0.0` 下运行（默认值），避免 train_test_split 重排训练集索引。

#### 三种格式转换器的行为与陷阱（`data/converter.py`）

统一转换目标格式为 `_prompt`（消息列表）、`_response`（assistant 消息列表）、`_system`、`_tools` 等。SFT `SupervisedDatasetProcessor` 会丢弃 `_prompt` 长度非奇数或 `_response` 长度不为 1 的样本并打 `Dropped invalid example` warning（[supervised.py#L112-L117](https://github.com/hiyouga/LLaMA-Factory/blob/6f0ec85c4aca070985c00aaf9f4984f6d84bc759/src/llamafactory/data/processor/supervised.py#L112-L117)）；若某次 `map` 批次结果为空，数据预处理不报错但少样本（只有 `next(iter(dataset))` 完全无数据时才抛 `RuntimeError: Cannot find valid samples...`，见 `loader.py:263-271`）。

| `formatting` | 列与标签默认值 | 关键转换行为 | 源码 |
|---|---|---|---|
| `alpaca`（默认） | `instruction`、`input`（query）、`output`、`system`、`history` | `history` 展开为若干 user/assistant 对放在前面（history 的 assistant 回复也参与 loss）；当前 query 为 `instruction` 与 `input` 用 `"\n".join(...)` 拼接（跳过空值）；最后 `prompt = 历史 + 当前 user`，`response = [assistant]`。`columns` 可改列名 | [converter.py#L85-L132](https://github.com/hiyouga/LLaMA-Factory/blob/6f0ec85c4aca070985c00aaf9f4984f6d84bc759/src/llamafactory/data/converter.py#L85-L132)；`data/README.md:47-76` |
| `sharegpt` | `messages: conversations`，`role_tag: from`、`content_tag: value`，`user_tag: human`、`assistant_tag: gpt`，`system_tag: system` | 若首条消息 role == `system_tag`（`"system"`），抽出其 content 作为 `system` 并移除该消息；随后严格按 `odd_tags=(user_tag, observation_tag)`、`even_tags=(assistant_tag, function_tag)` 检查逐位交替；非 ranking 要求消息总数为偶数；正常 SFT 分支取 `prompt = aligned[:-1]`、`response = aligned[-1:]`。**无额外文本注入**；转换不合格时输出空 `_prompt`/`_response`，后续被 preprocessor 丢弃 | [converter.py#L135-L229](https://github.com/hiyouga/LLaMA-Factory/blob/6f0ec85c4aca070985c00aaf9f4984f6d84bc759/src/llamafactory/data/converter.py#L135-L229) |
| `openai` | 同 sharegpt 的 `tags`/`columns` 机制 | 角色检查逻辑类似，但末尾有额外逻辑：`short_system_prompt = "detailed thinking off"`；当样本无 system 且无 tools 时设 `system = "detailed thinking off"`，有 system 且无 tools 时追加 `"\ndetailed thinking off"` | [converter.py#L231-L370](https://github.com/hiyouga/LLaMA-Factory/blob/6f0ec85c4aca070985c00aaf9f4984f6d84bc759/src/llamafactory/data/converter.py#L231-L370)，注入见 `L343-L357` |

**基准选型建议**：喂标准 `{"messages": [{"role": "user", "content": ...}, {"role": "assistant", "content": ...}]}` JSONL 时，使用 `formatting: sharegpt` 并在专用 `dataset_info.json` 中显式声明：

```json
{
  "bench_train": {
    "file_name": "train.jsonl",
    "formatting": "sharegpt",
    "columns": { "messages": "messages" },
    "tags": {
      "role_tag": "role",
      "content_tag": "content",
      "user_tag": "user",
      "assistant_tag": "assistant",
      "observation_tag": "observation",
      "function_tag": "function",
      "system_tag": "system"
    }
  },
  "bench_eval": {
    "file_name": "val.jsonl",
    "formatting": "sharegpt",
    "columns": { "messages": "messages" },
    "tags": {
      "role_tag": "role",
      "content_tag": "content",
      "user_tag": "user",
      "assistant_tag": "assistant",
      "observation_tag": "observation",
      "function_tag": "function",
      "system_tag": "system"
    }
  }
}
```

上述 `columns` 只写 `messages`（不把 `system` 映射为独立列），system prompt 如有则作为 `messages[0]` 的 `{"role": "system", "content": "..."}`，由 `system_tag` 分支干净提取；不写 `tools` 列则 `_tools` 为 `""`。用 `sharegpt` 而非 `openai` 的原因就是避开 `"detailed thinking off"` 注入。`DatasetAttr.join` 支持的 `columns` 键包括 `prompt, query, response, history, messages, system, tools, images, videos, audios, chosen, rejected, kto_tag`，`tags` 键为 `role_tag, content_tag, user_tag, assistant_tag, observation_tag, function_tag, system_tag`（[parser.py#L69-L90](https://github.com/hiyouga/LLaMA-Factory/blob/6f0ec85c4aca070985c00aaf9f4984f6d84bc759/src/llamafactory/data/parser.py#L69-L90)），上面写的键全部合法。基准运行日志中必须确认不出现 `Invalid role tag`、`Invalid message count`、`Skipping this abnormal example`、`Dropped invalid example` 等 warning。

#### Chat Template 与 Tokenizer 修正

1. **模板选择与解析**：`get_template_and_fix_tokenizer`（[template.py#L1133-L1186](https://github.com/hiyouga/LLaMA-Factory/blob/6f0ec85c4aca070985c00aaf9f4984f6d84bc759/src/llamafactory/data/template.py#L1133-L1186)）：
   - `data_args.template` 显式给出时查 `TEMPLATES` 注册表（不存在抛错）；未指定时若 `tokenizer.chat_template` 是字符串则 `parse_template(tokenizer)` 尝试反解，否则退回 `"empty"` 模板（`empty` 模板只有 `format_assistant="{{content}}"`，无任何角色包装，不能用于 SFT 对照）。**基准必须显式指定 `template`，禁止走自动解析或 `empty` 回退。**
   - 随后调用 `template.fix_special_tokens(tokenizer)` 与 `template.fix_jinja_template(tokenizer)`。
2. **`fix_special_tokens`**（[template.py#L196-L222](https://github.com/hiyouga/LLaMA-Factory/blob/6f0ec85c4aca070985c00aaf9f4984f6d84bc759/src/llamafactory/data/template.py#L196-L222)）：
   - `replace_eos=True` 时把 `tokenizer.eos_token` 替换为 `stop_words[0]`，剩余 `stop_words` 加入 `additional_special_tokens`（若新增 token 数 `num_added_tokens > 0`，打印 warning 提醒设置 `resize_vocab: True`）。
   - 若原 `tokenizer.eos_token_id is None` 则尝试用 `<|endoftext|>` 补齐；若 `pad_token_id is None` 则设 `pad_token = eos_token`。
   - 对 `qwen` / `qwen3_nothink`：`eos` 变为 `<|im_end|>`；对 `llama3`：`stop_words=["<|eot_id|>", "<|eom_id|>"]` 且 `replace_eos=True`，`eos` 变为 `<|eot_id|>`，`additional_special_tokens` 加入 `<|eom_id|>`。由于这些 token 本就在对应模型词表中，正常不会新增 embedding 行，但基准应检查日志无 `"New tokens have been added"`，保持 `resize_vocab: false`。
3. **训练编码不走 Jinja `apply_chat_template`**：`Template._encode`（[template.py#L133-L177](https://github.com/hiyouga/LLaMA-Factory/blob/6f0ec85c4aca070985c00aaf9f4984f6d84bc759/src/llamafactory/data/template.py#L133-L177)）用 slot 模板逐条拼 `elements`；`_convert_elements_to_ids` 对字符串调用 `tokenizer.encode(elem, add_special_tokens=False)`（避免 tokenizer 自动插入 BOS/EOS 造成重复），`{"bos_token"}`/`{"eos_token"}` 集合槽位直接取 `tokenizer.bos_token_id`/`eos_token_id`（`template.py:114-131`）。
   - `fix_jinja_template`（[template.py#L280-L286](https://github.com/hiyouga/LLaMA-Factory/blob/6f0ec85c4aca070985c00aaf9f4984f6d84bc759/src/llamafactory/data/template.py#L280-L286)）只在 `tokenizer.chat_template is None` 或 `replace_jinja_template=True` 时覆盖 `tokenizer.chat_template`（后者由模板生成简化 Jinja，`template.py:252-278`）。`qwen`、`qwen3_nothink`、`llama3` 的 `replace_jinja_template` 默认 `False`，因此模型 checkpoint 自带的 Jinja `chat_template` 原样保留给推理使用，而训练用的是 slot 序列化。**两者换行、默认 system、思考标签位置等细节可能不完全一致，必须做 token 级抽样对齐测试（见 §3.4/§3.7）。**
4. **代表模板的精确槽位与默认值**：

| `template` 名称 | 关键槽位与 system | stop words / eos 行为 | 特殊点与源码 |
|---|---|---|---|
| `qwen` | user：`<|im_start|>user\n{{content}}<|im_end|>\n<|im_start|>assistant\n`；assistant：`{{content}}<|im_end|>\n`；system：`<|im_start|>system\n{{content}}<|im_end|>\n` | `stop_words=["<|im_end|>"]`，`replace_eos=True`，`efficient_eos=False` | `default_system="You are Qwen, created by Alibaba Cloud. You are a helpful assistant."`（样本无 system 时自动插入！）；无 `format_prefix`（不插 BOS）。[template.py#L2563-L2575](https://github.com/hiyouga/LLaMA-Factory/blob/6f0ec85c4aca070985c00aaf9f4984f6d84bc759/src/llamafactory/data/template.py#L2563-L2575) |
| `qwen3` | 与 `qwen3_nothink` 相同的 ChatML 槽位，`default_system=""` | `stop_words=["<|im_end|>"]`，`replace_eos=True` | `template_class=ReasoningTemplate`，`enable_thinking` 默认 `True`（`data_args.py:124-126`）：回复没有 `<think>` 时会在 `response_ids` 前插入空思考块 token（`get_thought_word_ids`）并**计入 loss**。官方 Qwen3 SFT 示例不用它 | [template.py#L2580-L2592](https://github.com/hiyouga/LLaMA-Factory/blob/6f0ec85c4aca070985c00aaf9f4984f6d84bc759/src/llamafactory/data/template.py#L2580-L2592)；`ReasoningTemplate` 见 `template.py:525-592` |
| `qwen3_nothink` | user/assistant/system 同 `qwen` 的 ChatML 格式 | `stop_words=["<|im_end|>"]`，`replace_eos=True`，`default_system=""` | 普通 `Template`，不插入思考块。官方 `examples/train_full/qwen3_full_sft.yaml` 与 `examples/train_lora/qwen3_lora_sft.yaml` 均用 `template: qwen3_nothink` | [template.py#L2597-L2608](https://github.com/hiyouga/LLaMA-Factory/blob/6f0ec85c4aca070985c00aaf9f4984f6d84bc759/src/llamafactory/data/template.py#L2597-L2608) |
| `llama3` | user：`<|start_header_id|>user<|end_header_id|>\n\n{{content}}<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n`；assistant：`{{content}}<|eot_id|>`；system：`<|start_header_id|>system<|end_header_id|>\n\n{{content}}<|eot_id|>` | `stop_words=["<|eot_id|>", "<|eom_id|>"]`，`replace_eos=True` | `format_prefix=EmptyFormatter(slots=[{"bos_token"}])`：序列开头固定放一个 BOS；`default_system=""` | [template.py#L1986-L2014](https://github.com/hiyouga/LLaMA-Factory/blob/6f0ec85c4aca070985c00aaf9f4984f6d84bc759/src/llamafactory/data/template.py#L1986-L2014) |

- `system` 解析优先级：样本 `_system` 非空则用样本值，否则用模板 `default_system`（`data_args.default_system` 非 `None` 时覆盖模板 `default_system`，`template.py:1165-1167`；`system = system or self.default_system`，`template.py:145`）。基准不设置 `data_args.default_system`（保持默认 `None`），并固定测试数据是否带 system 消息。
- `train_on_prompt` 默认 `False`：`source_ids` 的 label 全部填 `IGNORE_INDEX = -100`（`extras/constants.py:50`），`target_ids` 的 label 为 `target_ids` 本身（含 assistant 文本与结尾 eos）；当 `template.efficient_eos=True` 时多轮第 2 轮起 source 第一个 label 是 eos id（`qwen`/`qwen3_nothink`/`llama3` 的 `efficient_eos` 均为 `False`，走纯 `-100` 分支，见 [supervised.py#L83-L100](https://github.com/hiyouga/LLaMA-Factory/blob/6f0ec85c4aca070985c00aaf9f4984f6d84bc759/src/llamafactory/data/processor/supervised.py#L83-L100)）。`train_on_prompt` 与 `mask_history` 互斥（`data_args.py:191-192`）。
- **截断规则 `cutoff_len`**（默认 `2048`，`data_args.py:46-49`）：按 prompt/target 对（多轮逐轮处理）贪心加入序列，`infer_seqlen(source_len, target_len, remaining)` 规则为：若 `target_len * 2 < remaining` 则目标不额外受限（全保留 target，剩余给 source）；若 `source_len * 2 < remaining` 则优先保留 source；否则按 source/target 比例分配剩余预算（[processor_utils.py#L76-L88](https://github.com/hiyouga/LLaMA-Factory/blob/6f0ec85c4aca070985c00aaf9f4984f6d84bc759/src/llamafactory/data/processor/processor_utils.py#L76-L88)）。达到 `cutoff_len` 后停止后续轮次。超长截断会改变 label token 分布，因此基准数据最好先控制长度分布，使绝大多数样本自然长度远小于 `cutoff_len`（或报告截断样本比例），并把 `cutoff_len` 固定一致。

#### 预处理缓存、流式与 Collator

- 预处理用 `dataset.map(batched=True, batch_size=preprocessing_batch_size（默认 1000）, num_proc=preprocessing_num_workers, remove_columns=原始列, load_from_cache_file=(not overwrite_cache) or (local_process_index != 0))`（[loader.py#L248-L261](https://github.com/hiyouga/LLaMA-Factory/blob/6f0ec85c4aca070985c00aaf9f4984f6d84bc759/src/llamafactory/data/loader.py#L248-L261)）。`overwrite_cache` 默认 `False`——如果修改了 `template` 或数据文件而 fingerprint 未正确变化（或复用 `tokenized_path`），可能读到旧缓存。**基准每次干净运行建议设 `overwrite_cache: true`（或使用全新缓存目录），预处理时间本身在 `trainer.train()` 计时起点之前，不污染 `train_runtime`。**
- `tokenized_path`（`data_args.py:141-150`）：若路径已是非空目录，直接 `load_from_disk` 并**忽略其它数据参数**（`loader.py:287-296`）；若不存在则预处理完成后 `save_to_disk`（`loader.py:330-334`），保存内容为 `DatasetDict`，`train` split 的键在 `get_dataset_module` 中映射为 `train_dataset`，`validation` 映射为 `eval_dataset`（`data_utils.py:134-155`）。它非常适合做“同一份预分词结果”喂给 PyTorch 参考脚本与跨引擎比对。
- `streaming` 默认 `False`：流式模式在切分验证集前对 `dataset.shuffle(buffer_size, seed=seed)`，训练顺序与样本索引不再简单固定，且 `max_samples` 与 streaming 互斥、`max_steps == -1` 与 streaming 互斥（`parser.py:512-513`）。**Phase 1 对照关闭 streaming。**
- Collator `SFTDataCollatorWith4DAttentionMask`（继承 HF `DataCollatorForSeq2Seq`，[collator.py#L506-L574](https://github.com/hiyouga/LLaMA-Factory/blob/6f0ec85c4aca070985c00aaf9f4984f6d84bc759/src/llamafactory/data/collator.py#L506-L574)）：
  - 训练时 `pad_to_multiple_of = 8 if training_args.do_train else None`（`workflow.py:65`）——即使关闭 packing，训练 batch 序列长度也会被右填充补齐到 **8 的倍数**；验证/评估 batch 不补齐到 8。Zerus 若对齐吞吐与显存，填充规则也必须一致（或用固定长度数据消除差异）。
  - `label_pad_token_id = -100 if ignore_pad_token_for_loss else pad_token_id`；`ignore_pad_token_for_loss` 默认 `True`（`data_args.py:96-99`），所以 pad 位置的 label 也是 `-100`。非 pad 位置的 prompt label 已是 `-100`，只有 assistant target（及结尾 eos）参与 loss。
  - Packing 默认关闭（SFT 下 `data_args.packing` 默认 `None` -> `False`，`parser.py:687`）。若开 packing，`DataArguments.__post_init__` 会把 `cutoff_len` 减 1，并按 `greedy_knapsack` 打包成 `cutoff_len + 1` 长度；`neat_packing` 会构造块对角 4D mask（非 FA2）或 FA2 下置 `attention_mask=None` 去 padding（`collator.py:546-558`）。**Phase 1 基准两边都应设 `packing: false, neat_packing: false`。**

### 2.5 单机数据并行与 Loss 归一化

- **多进程数据并行拓扑**：多卡时由 `torchrun` 拉起 `N` 个进程，每个进程 `device_map={"": 本rank GPU}` 持有完整模型副本，经 Accelerate 包装为 PyTorch DDP，梯度在反向后按数据并行通信组做 AllReduce（NCCL backend）。`ddp_timeout` 在官方示例中设为 `180000000`（秒级数值的长时间超时），基准建议设正常有限超时（如 `1800`）以便死锁快速暴露。`get_train_args` 禁止非 `DISTRIBUTED` 的 `NOT_DISTRIBUTED` 模式（即拒绝单进程多卡 DataParallel），但不拒绝单进程单卡 `NOT_PARALLEL`（`parser.py:506-507`）。
- **全局有效 batch**：`global_batch_samples = per_device_train_batch_size * gradient_accumulation_steps * world_size`（DeepSpeed JSON 中 `"train_batch_size": "auto"` 即按此式推导；不开 DeepSpeed 时 HF Trainer 同样按此打印 `Total train batch size (w. parallel, distributed & accumulation)`，`hf trainer.py` 日志行）。做 1/2/4/8 卡扩展性测试时要区分**强扩展（固定 global batch，调整 `per_device` 或 `ga`）**与**弱扩展（固定每卡 batch）**，两者都要记录实际 batch 组成与 token 数。
- **Batch 顺序与 sampler**：
  - 默认 `disable_shuffling: false`，`CustomSeq2SeqTrainer._get_train_sampler` 走 HF 默认逻辑（`group_by_length=False`、`train_sampling_strategy="random"` 默认），在 DDP 下由 Accelerate 切分并设置 epoch；sampler 种子来自 `seed` 或独立指定的 `data_seed`（`data_seed` 默认 `None` 则用 `seed`，[training_args.py#L1293-L1297](https://github.com/huggingface/transformers/blob/29794f6f32e02c53c7ef47e0435fe51e5dd569cb/src/transformers/training_args.py#L1293-L1297)）。
  - 若设 `disable_shuffling: true`，LLaMA-Factory 直接返回 `torch.utils.data.SequentialSampler(self.train_dataset)`（[train/sft/trainer.py#L193-L198](https://github.com/hiyouga/LLaMA-Factory/blob/6f0ec85c4aca070985c00aaf9f4984f6d84bc759/src/llamafactory/train/sft/trainer.py#L193-L198)）。`SequentialSampler` 本身不带 rank 分片属性，后续跨 rank 分配依赖 Accelerate 对 dataloader 的包装（默认 `even_batches` 切 batch）。因此**不要仅凭 `disable_shuffling: true` 就假设 PyTorch/Zerus 各 rank 拿到的样本索引与 LF 完全一致**；应在训练脚本中记录前若干步每个 rank 的样本 id 或 `input_ids` 哈希，验证两边 rank×micro-batch 序列严格一致后再比较逐 step loss。
  - 更简单的确定性方案：预先离线生成**固定顺序（例如已固定 seed 洗好）的 `train.jsonl`**，所有对照方按同一顺序顺序读取（或设 `data_seed`/`seed` 后仍做实际批次顺序断言），把“数据顺序一致”变成可断言的事实，而不是靠同名超参推测。
  - `dataloader_num_workers` 固定为同一整数（确定性顺序对照建议 `0` 或固定小值并验证顺序；worker 数会影响 CPU 侧预取与 worker RNG）。`remove_unused_columns` 在 `parser.py:629` 被强制设为 `False`。
- **Loss 归一化（数值对齐核心，源码逐行核实于 `transformers v5.26.0`）**：
  - 对纯文本 `model_accepts_loss_kwargs=True`（且 `processor is None`）时，`Trainer` 用 `_get_num_items_in_batch` 统计当前**梯度累积窗口内所有 micro-batch 的 `labels[..., 1:]` 中不等于 `-100` 的元素个数**（shift 后位置计数，[trainer.py:L2343-L2388](https://github.com/huggingface/transformers/blob/29794f6f32e02c53c7ef47e0435fe51e5dd569cb/src/transformers/trainer.py#L2343-L2388)）。
  - 当 `average_tokens_across_devices=True`（v5.26 默认 `True`）且 `world_size > 1` 时，`num_items_in_batch` 通过 `accelerator.gather(...).sum()` 汇总为**全局 token 数**；模型内部 causal LM loss 以该全局 token 数作分母，随后 `compute_loss` 把 loss 乘 `world_size`（`self.args.n_gpu` 在单进程单卡映射下为 1，DDP 下 `self.args.n_gpu <= 1` 走 `loss *= loss_scale`，`loss_scale = num_processes // tp_size = world_size`），使得随后 DDP 对梯度求平均后等价于**全局监督 token 加权平均 CE**（[trainer.py:L2145-L2157](https://github.com/huggingface/transformers/blob/29794f6f32e02c53c7ef47e0435fe51e5dd569cb/src/transformers/trainer.py#L2145-L2157)、[L2244-L2253](https://github.com/huggingface/transformers/blob/29794f6f32e02c53c7ef47e0435fe51e5dd569cb/src/transformers/trainer.py#L2244-L2253)）。
  - 若不满足上述条件（例如 `processor is not None` 或 `average_tokens_across_devices=False`），梯度累积按 `loss / current_gradient_accumulation_steps` 缩放（`trainer.py:2148-2157`），即退化为各 micro-batch mean 的均值，每个 micro-batch 的 token 数权重不同会导致数值差异。**Zerus 要复现对照曲线，应对齐“全局有效 label token 数加权平均”这一口径，并确认 `processor`/`model_accepts_loss_kwargs` 分支条件与 `average_tokens_across_devices` 显式一致。**
  - 日志里的 `loss` 不是单步原始 CE：`training_step` 返回 `loss.detach()`，累积进 `self._tr_loss`，在 `_maybe_log_save_evaluate` 中先跨进程求均值（`nested_gather(tr_loss, self.args.parallel_mode).mean().item()`）再除以距上次日志的优化器步数，即 `logs["loss"] = tr_loss_scalar / (global_step - _globalstep_last_logged)`（[trainer.py:L2288-L2301](https://github.com/huggingface/transformers/blob/29794f6f32e02c53c7ef47e0435fe51e5dd569cb/src/transformers/trainer.py#L2288-L2301)）。因此它是 `logging_steps` 窗口内优化器步 loss 的均值，且若 `logging_nan_inf_filter=True`（默认），NaN/Inf 会先被替换成近期均值再计入。对比单步 loss 应设 `logging_steps: 1` 与 `logging_nan_inf_filter: false`，或自行用探针回调记录每个 micro-batch 未平滑的 loss。
- **DeepSpeed / FSDP 的位置**：LLaMA-Factory 支持通过 `deepspeed: examples/deepspeed/ds_z{0,2,3}[_offload].json` 接入 DeepSpeed ZeRO（`ds_z0` 为 stage 0 不切分参数/梯度/优化器；`z2` 切分梯度与优化器状态；`z3` 切分参数），也支持 FSDP。这些属于 sharding 路线，地图 Phase 1 明确“Full SFT 不要求模型或优化器 Sharding”并把 FSDP 等列入 Out of scope。为使 PyTorch/LLaMA-Factory 基线与 Zerus 的 DDP 内存和数值模型一致，**主基准臂省略 `deepspeed` 字段（纯 DDP）**；如需另跑 DeepSpeed 臂，把它标记为独立参照（ZeRO-3 还与 `predict_with_generate`、`pure_bf16`、unsloth 等互斥，`parser.py:523-525,544-545,574-575`），不要与纯 DDP 臂混作同一性能基线。

### 2.6 Checkpoint 保存、完整恢复与数据位置

#### 保存触发与目录内容（纯 DDP / 单卡，无 DeepSpeed/FSDP）

- 触发：HF `save_strategy` 默认 `"steps"`（`save_steps` 默认 500），也可 `"epoch"` 或 `"no"`；`save_total_limit` 控制保留最近几个 checkpoint（超出后删最旧）。训练结束后 `run_sft` 还会调 `trainer.save_model()`（保存最终权重到 `output_dir` 根目录，不写 `checkpoint-*` 目录）、`save_metrics` 和 `save_state()`（`workflow.py:121-141`）。`load_best_model_at_end` 默认 `False`（若开启会在训练结束时加载最优 checkpoint，改变最终导出权重，基准验收应显式设 `false` 或明确处理）。
- 当 `save_only_model: false`（默认，`training_args.py:1171`；LLaMA-Factory 官方 YAML 也显式写 `save_only_model: false`）时，`checkpoint-<global_step>/` 内容如下（源码依据：[trainer.py:L3407-L3455](https://github.com/huggingface/transformers/blob/29794f6f32e02c53c7ef47e0435fe51e5dd569cb/src/transformers/trainer.py#L3407-L3455)、[L3565-L3625](https://github.com/huggingface/transformers/blob/29794f6f32e02c53c7ef47e0435fe51e5dd569cb/src/transformers/trainer.py#L3565-L3625)、[L3514-L3564](https://github.com/huggingface/transformers/blob/29794f6f32e02c53c7ef47e0435fe51e5dd569cb/src/transformers/trainer.py#L3514-L3564)）：

| 类别 | Full SFT（非量化） | LoRA（非量化） | 说明 |
|---|---|---|---|
| 模型权重 | `model.safetensors` 或 `model-0000x-of-0000y.safetensors` + `model.safetensors.index.json`；`config.json`、`generation_config.json` | `adapter_model.safetensors`、`adapter_config.json`（基座权重不在 checkpoint 内） | HF `save_pretrained` 默认 safetensors；transformers v5 不再通过 `save_safetensors` 字段控制。仅 `args.should_save`（rank 0）保存模型文件 |
| Tokenizer | `tokenizer.json`、`tokenizer_config.json`、`special_tokens_map.json` 等 | 同左（HF Trainer `_save` 一并保存 processing_class） | 已包含训练时 `fix_special_tokens` 的修正（如替换后的 eos） |
| 优化器 | `optimizer.pt`（torch AdamW `state_dict()`，rank 0 保存） | `optimizer.pt`（仅 adapter 可训练参数的状态，体积远小于 Full SFT） | `optimizer.pt` 或 `optimizer.bin` 分支判断见 `trainer.py:3954-3966` |
| Scheduler | `scheduler.pt` | `scheduler.pt` | `lr_scheduler.state_dict()` |
| AMP Scaler | bf16 通常为 `None` 不生成；fp16 生成 `scaler.pt` | 同左 | `trainer.py` `_save_scaler` |
| RNG 状态 | `world_size == 1`：`rng_state.pth`；`world_size > 1`：每 rank 写 `rng_state_<process_index>.pth` | 同左 | 含 `python`、`numpy`、`cpu`；CUDA 在 `ParallelMode.DISTRIBUTED` 时存 `torch.cuda.random.get_rng_state_all()`（本机所有卡的状态列表），单卡存单个 tensor |
| Trainer 状态与参数 | `trainer_state.json`、`training_args.bin` | 同左 | `trainer_state.json` 含 `global_step`、`epoch`、`max_steps`、`log_history`、`num_input_tokens_seen`、`best_global_step` 等；`training_args.bin` 是序列化的 TrainingArguments |

若 `save_only_model: true`，`optimizer.pt`、`scheduler.pt`、`scaler.pt`、`rng_state*.pth` **都不会保存**（`if not self.args.save_only_model:` 跳过，[trainer.py:L3442-L3447](https://github.com/huggingface/transformers/blob/29794f6f32e02c53c7ef47e0435fe51e5dd569cb/src/transformers/trainer.py#L3442-L3447)），不能用于 Phase 1 完整恢复对照。LoRA checkpoint 只存 adapter，恢复/加载时必须用同一个基座 `model_name_or_path` 与 `model_revision`。

#### 自动恢复与恢复顺序

1. **自动恢复触发条件**（[parser.py#L654-L670](https://github.com/hiyouga/LLaMA-Factory/blob/6f0ec85c4aca070985c00aaf9f4984f6d84bc759/src/llamafactory/hparams/parser.py#L654-L670)）：SFT（非 RM/PPO）中若 `resume_from_checkpoint is None` 且 `do_train=True` 且 `output_dir` 已存在且 `overwrite_output_dir=False`：
   - 调 `get_last_checkpoint(output_dir)` 找 `checkpoint-*`；
   - 若没有 `checkpoint-*` 但目录里有 `CHECKPOINT_NAMES`（`adapter_model.safetensors`、`.bin`、`model.safetensors` 及 index 等，`constants.py:26-34`）中的任何文件，抛 `ValueError("Output directory already exists and is not empty. Please set overwrite_output_dir.")`；
   - 若找到最新 `checkpoint-*`，自动赋给 `training_args.resume_from_checkpoint` 并打日志。
   - 注意 `overwrite_output_dir` 在 LLaMA-Factory `TrainingArguments` 默认 `False`（`training_args.py:146-149`），官方示例常写 `overwrite_output_dir: true`（写 `true` 会关掉自动恢复并允许重跑覆盖目录，`LogCallback` 还会删除旧 `trainer_log.jsonl`）。**基准实验每个 run 使用全新独立 `output_dir` 并显式写 `overwrite_output_dir: false`；续训测试再显式传 `resume_from_checkpoint`（或有意复用目录触发自动恢复），两种路径分开测。**
   - `get_last_checkpoint` 本身只匹配目录名正则 `^checkpoint\-(\d+)$` 取最大数字目录，**不检查目录内文件完整性，也没有 `CHECKPOINT_COMPLETE` 标记**（[trainer_utils.py:L267-L279](https://github.com/huggingface/transformers/blob/29794f6f32e02c53c7ef47e0435fe51e5dd569cb/src/transformers/trainer_utils.py#L267-L279)）。若进程在写 checkpoint 中途被 SIGKILL，自动恢复可能选中未写完的目录并报错（通常表现为缺文件或 safetensors 解析错误，而不是回退到上一个完好 checkpoint）。这一点应作为 Zerus Phase 1 Checkpoint 设计的对照改进点。
2. **`trainer.train(resume_from_checkpoint=...)` 内部顺序**（HF `transformers v5.26.0` `trainer.py`）：
   - 从 `trainer_state.json` 恢复 `TrainerState`（含 `global_step`、`log_history`、`num_input_tokens_seen` 等），并检查 checkpoint 的 transformers 版本与当前是否一致（不一致打 warning）。
   - `_load_from_checkpoint`：Full SFT 从 CPU 读 safetensors（未分片或 `load_sharded_checkpoint`）`load_state_dict`；LoRA 通过 `model.load_adapter(resume_from_checkpoint, active_adapter, is_trainable=True)` 加载 adapter 权重（[trainer.py:L3654-L3785](https://github.com/huggingface/transformers/blob/29794f6f32e02c53c7ef47e0435fe51e5dd569cb/src/transformers/trainer.py#L3654-L3785)）。
   - `_load_optimizer_and_scheduler`：`torch.load(optimizer.pt, map_location="cpu", weights_only=True)` 后 `optimizer.load_state_dict`（Accelerate 包装后映射回设备），`scheduler.pt` `load_state_dict`（[trainer.py:L3938-L4005](https://github.com/huggingface/transformers/blob/29794f6f32e02c53c7ef47e0435fe51e5dd569cb/src/transformers/trainer.py#L3938-L4005)）。
   - 计算数据位置（`ignore_data_skip=False` 默认）：`epochs_trained = global_step // num_update_steps_per_epoch`，`steps_trained_in_current_epoch = (global_step % num_update_steps_per_epoch) * gradient_accumulation_steps`（[trainer.py:L1721-L1728](https://github.com/huggingface/transformers/blob/29794f6f32e02c53c7ef47e0435fe51e5dd569cb/src/transformers/trainer.py#L1721-L1728)）。
   - 在每个 epoch 迭代开始时：若处于恢复 epoch 且待跳过 micro-batch 数 `> 0` 且未设 `ignore_data_skip`，调用 `get_resumed_dataloader`（默认实现为 `accelerate.utils.skip_first_batches(dataloader, num_batches)`，`trainer.py:936-951`）快进数据迭代器，并设 `rng_to_sync=True`；跳过完成后（进入 micro-batch 前）调用 `_load_rng_state(resume_from_checkpoint)` 重新写回 python/numpy/cpu/cuda RNG 状态（若无需跳过则直接恢复 RNG），见 [trainer.py:L1885-L1901](https://github.com/huggingface/transformers/blob/29794f6f32e02c53c7ef47e0435fe51e5dd569cb/src/transformers/trainer.py#L1885-L1901)。`_load_rng_state` 支持每 rank 的 `rng_state_<rank>.pth`（[trainer.py:L3893-L3938](https://github.com/huggingface/transformers/blob/29794f6f32e02c53c7ef47e0435fe51e5dd569cb/src/transformers/trainer.py#L3893-L3938)）。
   - 启动时还会调 `compare_trainer_and_checkpoint_args` 并打 checkpoint epoch/global_step 日志（`trainer.py:1643-1663`），`LogCallback` 的 `start_time` 则重置为本次 `on_train_begin` 的 `time.time()`。
3. **对“完整恢复 / 数据位置”的功能启示**：
   - LF v0 没有持久化的“数据游标文件”，恢复精确性依赖：`global_step` -> epoch/batch 算术正确 + sampler 顺序由 seed 确定性重现 + 快进 `skip_first_batches` 正确 + 快进后恢复 RNG。因此恢复时若改变 `world_size`、`per_device_train_batch_size`、`gradient_accumulation_steps`、数据集行数或顺序，数据位置会错位（不应期待跨拓扑重分片恢复时仍逐样本一致）。
   - 梯度累积中途（非优化器步边界）没有 `checkpoint-*`（保存都发生在优化器步完成后），恢复点天然对齐到 `global_step`（优化器步）边界，这也是 Zerus 验收协议应采用的恢复点定义。
   - Zerus 地图要求 Checkpoint 覆盖“模型、优化器、Scheduler、RNG 与数据位置”。对照 LF v0，Zerus 若要做得更强，可以把数据位置做成显式持久化的状态（epoch + 已消费样本/批次位置或 sampler 状态），并在 checkpoint 目录加入原子提交标记（参考 v1 `CHECKPOINT_COMPLETE`），而不必复刻“跳过前 N 批”的慢速快进方式（大规模 epoch 中途恢复时快进是纯 IO 开销）。

### 2.7 训练指标、日志文件与监控接入点

#### 产物中的日志与指标文件清单

| 文件（位于 `output_dir` 或 checkpoint 目录） | 产生方与时机 | 主要字段与口径 | 源码 |
|---|---|---|---|
| `trainer_log.jsonl`（常量 `TRAINER_LOG`） | LLaMA-Factory `LogCallback` 在 `on_log` 时通过单线程线程池 append 一行 JSON；仅 `args.should_save`（rank 0）写入。`overwrite_output_dir=True` 时在 `on_init_end` 删除旧文件 | 基础键：`current_steps`（global_step）、`total_steps`（max_steps）、`loss`、`eval_loss`、`predict_loss`、`reward`、`accuracy`（取 `rewards/accuracies`，SFT 无此键被剔除）、`lr`（取 `learning_rate`）、`epoch`、`percentage`（0-100，两位小数）、`elapsed_time`/`remaining_time`（`H:MM:SS` 字符串，`timedelta(seconds=int(...))`）。非空才写入。`state.num_input_tokens_seen` 非零时加 `throughput`、`total_tokens`；设环境变量 `RECORD_VRAM` 时加 `vram_allocated`、`vram_reserved` | [train/callbacks.py#L182-L318](https://github.com/hiyouga/LLaMA-Factory/blob/6f0ec85c4aca070985c00aaf9f4984f6d84bc759/src/llamafactory/train/callbacks.py#L182-L318) |
| `trainer_state.json` | HF Trainer 在每次 checkpoint 保存以及训练结束 `trainer.save_state()` 时由 rank 0 写出 | `global_step`、`max_steps`、`epoch`、`num_input_tokens_seen`（`TrainerState` 字段默认 0）、`log_history`（完整 dict 列表，含 `loss`、`grad_norm`、`learning_rate`、`epoch`、可选 `num_input_tokens_seen`/`train_tokens_per_second`、以及 eval 阶段的 `eval_loss`/`eval_accuracy`/`eval_runtime` 等；每条通常带 `step` 键）、`best_model_checkpoint`、`best_metric` | `hf trainer_pt_utils.py:1282`（`save_state`）；`trainer_callback.py:103-105` |
| `train_results.json`、`eval_results.json`、`all_results.json` | `run_sft` 调 `trainer.save_metrics("train", ...)`、`save_metrics("eval", ...)`（`save_metrics` 同时更新合并的 `all_results.json`）；仅 `is_world_process_zero()` 写出 | `train_results.json` 含 `train_runtime`、`train_loss`（本段运行累计 loss / 优化器步数）、`train_samples_per_second`、`train_steps_per_second`、`total_flos`，开启 `include_effective_tokens_per_second` 后额外加 `effective_tokens_per_sec`。`eval_results.json` 含 `eval_loss`、可选 `eval_accuracy`、`eval_runtime`、`eval_samples_per_second`、`eval_steps_per_second`。注意 `_finalize_training` 调 `speed_metrics` 时**没有传 `num_tokens`**，因此最终 `train_results.json` **不含 `train_tokens_per_second`** | `run_sft` 见 `workflow.py:124-150`；`_finalize_training` 见 [trainer.py:L2044-L2058](https://github.com/huggingface/transformers/blob/29794f6f32e02c53c7ef47e0435fe51e5dd569cb/src/transformers/trainer.py#L2044-L2058)；`save_metrics` 见 [trainer_pt_utils.py:L1243-L1265](https://github.com/huggingface/transformers/blob/29794f6f32e02c53c7ef47e0435fe51e5dd569cb/src/transformers/trainer_pt_utils.py#L1243-L1265)；`speed_metrics` 见 `trainer_utils.py:531-558` |
| 最终模型与 `checkpoint-*` 子目录 | `trainer.save_model()`（最终）与周期 `on_save` | 见 §2.6 | `workflow.py:123`、`trainer.py:3407-3440` |
| `training_loss.png` 等曲线图 | `plot_loss: true` 时（`should_save` rank）调 `plot_loss(output_dir, keys=["loss", "eval_loss", ...])` | 需要 matplotlib（`_check_extra_dependencies` 会校验）；依赖 Loss 图渲染环境，基准建议 `plot_loss: false` 直接消费数值文件 | `workflow.py:132-141`、`extras/ploting.py` |

#### 关键指标的精确定义与陷阱

1. **`include_num_input_tokens_seen` 与 `train_tokens_per_second` / `throughput`**：
   - 值合法为 `"all"`、`"non_padding"`、`"no"`（或布尔值，`True` 转 `"all"`，`False` 转 `"no"`，见 `training_args.py:1554-1555`）。
   - 设 `"non_padding"` 时每个 micro-batch 计算 `inputs["attention_mask"].sum()`（不含 pad）；设 `"all"` 时计算 `input_ids.numel()`（含 pad）。两者都通过 `self.accelerator.gather(input_tokens).sum().item()` 跨进程求和后累加到 `self.state.num_input_tokens_seen`（[trainer.py:L2760-L2792](https://github.com/huggingface/transformers/blob/29794f6f32e02c53c7ef47e0435fe51e5dd569cb/src/transformers/trainer.py#L2760-L2792)）。`training_args.py` 帮助文本明确提示分布式下 gather 可能变慢——**token 统计本身会给每个 micro-batch 引入一次额外的 AllGather，在吞吐对照中必须两边统一是否开启，或用外部方法统计 token。**
   - 周期 `log()` 中 `train_tokens_per_second` 的计算：`current_session_num_tokens = state.num_input_tokens_seen - self._initial_num_input_tokens_seen`，`speed_metrics("train", start_time, num_tokens=current_session_num_tokens)`（`speed_metrics` 中 `train_tokens_per_second = num_tokens / runtime` 且 runtime 用本次 `_inner_training_loop` 的 `start_time`），所以**跨多次 `log()` 看，它也是自本次 `train()` 调用以来的累计平均吞吐，而非区间吞吐**（`trainer.py:4247-4251`、`trainer_utils.py:531-558`）。
   - `trainer_log.jsonl` 的 `throughput`：`state.num_input_tokens_seen / (time.time() - self.start_time)`（`callbacks.py:299-301`），分子是全局累计非 pad token 数（多卡时含所有 rank，因为是 gather 求和），分母是 rank 0 本次 `on_train_begin` 起算的墙钟秒数。**恢复训练后 `start_time` 被重置但 `state.num_input_tokens_seen` 从 checkpoint 恢复为非零旧值，导致分子混入续训前 token、分母只有续训后秒数，恢复初期 `throughput` 严重虚高。** 计算区间吞吐应取相邻两条记录的 `num_input_tokens_seen`（需用 HF `trainer_state.json` 或探针拿累计值）差值除以墙钟差值，或用外部探针按窗口内实际 `input_ids`/`attention_mask` 计数。
2. **`effective_tokens_per_sec`（`include_effective_tokens_per_second: true`）**：`run_sft` 在 `trainer.train()` 返回后计算（`workflow.py:124-127`），`calculate_tps` 遍历整个 `train_dataset` 把 `len(data["input_ids"])`（预分词后的单条长度，不含 batch 间 padding，但含 prompt token）累加，乘 `train_result.metrics["epoch"]` 再除以 `train_runtime`，若 `dist.is_initialized()` 再除以 `world_size`（[extras/misc.py#L121-L131](https://github.com/hiyouga/LLaMA-Factory/blob/6f0ec85c4aca070985c00aaf9f4984f6d84bc759/src/llamafactory/extras/misc.py#L121-L131)）。所以它是**每设备平均非 pad 输入 token/秒**，包含只作 prompt（label 被 mask）的 token，分母 `train_runtime` 包含循环内的 eval 与 checkpoint 保存。与 `include_num_input_tokens_seen` 互不依赖（不开 token tracking 也能算出）。
3. **Loss 与 `eval_loss`**：训练 `loss` 是窗口内优化器步均值的跨 rank 均值（§2.5）。`eval_loss` 由 `trainer.evaluate` 产出（训练结束时若 `do_eval` 也会执行，写入 `eval_results.json`；周期评估则在 `eval_strategy` 触发并写入 `log_history`），`eval_runtime` 同样只衡量评估循环本身（`trainer.py:3224` 附近 `speed_metrics`）。
4. **Token 准确率 `eval_accuracy`**：仅当 `finetuning_args.compute_accuracy: true` 时启用（与 `predict_with_generate` 互斥，`parser.py:527-528`）。`eval_logit_processor` 先把 logits 取 `argmax(dim=-1)` 降成 token id 以降低内存；`ComputeAccuracy.__call__` 对每个样本 `i` 计算 `pred[i, :-1]` 与 `labels[i, 1:]` 在 `label != -100` 位置上的平均正确率，最后 `float(np.mean(score_dict["accuracy"]))` 跨样本取均值（[train/sft/metric.py#L47-L85](https://github.com/hiyouga/LLaMA-Factory/blob/6f0ec85c4aca070985c00aaf9f4984f6d84bc759/src/llamafactory/train/sft/metric.py#L47-L85)）。**即它是“先按样本内 label token 平均、再按样本平均”的两级均值，而不是全局正确 token 数 / 全局 label token 数**。若 Zerus 计算的是全局 token 准确率，直接对比 `eval_accuracy` 会有口径偏差——建议两边各自记录清楚，或统一用离线评估脚本在相同 `val` token 流上重算全局正确率。
5. **显存指标**：
   - `RECORD_VRAM`：`get_peak_memory()` 返回 `(torch.cuda.max_memory_allocated(), torch.cuda.max_memory_reserved())`，`LogCallback` 各除以 `1024**3` 转成 GiB 并 `round(..., 2)`（`callbacks.py:303-306`、`misc.py:247-260`）。`max_memory_*` 是累计峰值（`TrainerMemoryTracker` 默认关闭不会主动重置，见下），且只在 rank 0（`should_save`）采集，不能代表其它 rank 或当前 step 结束时的瞬时占用。
   - HF `skip_memory_metrics` 默认 `True`（因为拖慢训练）：不打开时 `train_results.json` 没有 HF 的显存指标；若打开 `skip_memory_metrics: false`，`TrainerMemoryTracker` 会在阶段开始与结束调用 `gc.collect()` 和 `torch.cuda.empty_cache()` 并开后台线程轮询显存（[trainer_utils.py:L594-L635](https://github.com/huggingface/transformers/blob/29794f6f32e02c53c7ef47e0435fe51e5dd569cb/src/transformers/trainer_utils.py#L594-L635)、[L699-L735](https://github.com/huggingface/transformers/blob/29794f6f32e02c53c7ef47e0435fe51e5dd569cb/src/transformers/trainer_utils.py#L699-L735)），会扰动显存分配器状态。
   - **基准推荐**：外部用 `nvidia-smi --query-gpu=index,timestamp,memory.used,utilization.gpu,power.draw --format=csv -lms 100`（或 DCGM）在独立进程持续采样所有卡，叠加探针回调记录每 rank 的 `torch.cuda.max_memory_allocated` / `max_memory_reserved`（按需 `reset_peak_memory_stats` 在测量窗口起点清零）。静态参数量级估算（FP32 权重 + FP32 AdamW m/v + 梯度）可用来交叉验证显存读数是否处于合理量级。
6. **生成类指标 `ComputeSimilarity`**（`predict_with_generate: true`）：计算 ROUGE-1/2/L（`rouge_chinese`，中文先 `jieba` 分词，F 值乘 100 四舍五入到 4 位小数）和 BLEU-4（NLTK `sentence_bleu` + `SmoothingFunction().method3`，乘 100），见 [metric.py#L88-L134](https://github.com/hiyouga/LLaMA-Factory/blob/6f0ec85c4aca070985c00aaf9f4984f6d84bc759/src/llamafactory/train/sft/metric.py#L88-L134)；需安装 `jieba`、`nltk`、`rouge_chinese`（`parser.py:341-345` 强制校验）。`predict` 结果还会写到 `output_dir/generated_predictions.jsonl`（`prompt`/`predict`/`label` 三列，`trainer.py:241-280`）。`workflow.py:154` 源码注释警告批量生成很慢（建议用 `scripts/vllm_infer.py`）。这属于完整评测能力而非 Phase 1 核心对照——Phase 1 只需 `eval_loss`（+ 可选 token 准确率）与固定 Prompt 贪心冒烟测试即可，保持 `predict_with_generate: false`。
7. **内置 Profiler**：`enable_torch_profiler: true` 触发 `TorchProfilerCallback`（按 `profiler_wait_steps`/`warmup_steps`/`active_steps`/`repeat` 调度 `torch.profiler.profile`，trace 写到 `<profiler_output_dir or output_dir/profiler>/rank_<N>/` 的 Chrome/TensorBoard JSON，`profile_memory`/`record_shapes`/`with_stack` 默认 `True`，见 `train/callbacks.py:351-440` 和 `training_args.py:68-117`）；`profile_modules: "*.layers.0.self_attn,*.layers.0.mlp"` 触发 `ModuleProfilerCallback`，用 CUDA Event 测匹配模块的前向/反向耗时并在 `on_log` 打印均值（`train/callbacks.py:501-642`）。注意 `profile_modules` 每次 `on_log` 后清空累计数组，且 `on_step_end` 调用 `torch.cuda.synchronize()`/`synchronize()`（`callbacks.py:610`），有明显测量开销，只能做诊断工具，不用于正式吞吐成绩。
8. **最优基准接入点：Python API + 自定义 `TrainerCallback` / 轻包装**：
   - `llamafactory.train.tuner.run_exp(args: Optional[dict], callbacks: Optional[list[TrainerCallback]])` 同时支持传入已构造好的 `args` dict 和外部 callbacks 列表（`tuner.py:167-177`），不需要写 YAML 也不需要改上游源码。
   - `TrainerCallback` 的钩子（`on_train_begin`、`on_step_begin`、`on_step_end`、`on_log`、`on_evaluate`、`on_save`、`on_train_end`）足以采集步耗时、学习率、`global_step`、checkpoint 事件时间戳和显存。
   - 若要精确区分“纯优化器步耗时 / eval 耗时 / checkpoint 保存耗时”，最稳妥是在自定义 runner 脚本里对 `Trainer._save_checkpoint` 和 `Trainer.evaluate` 包一层计时 wrapper（或用回调记录 `on_step_end` 到 `on_step_end` 的间隔并单独扣减 `_save_checkpoint` 与 eval 实测段），然后调用 `run_exp(args=cfg, callbacks=[probe])`。在计时包装处注意 CUDA 异步性：用墙钟 `time.perf_counter()` 时，在需要精确边界的时间点调用 `torch.cuda.synchronize()`（或在所有对比方采用同一同步策略），并注明开启同步对 steady-state 吞吐的影响。具体脚本骨架见 §3.5。

### 2.8 验证与产物导出

#### 验证

- 训练内周期验证：`eval_strategy: steps`（或 `epoch`），`eval_steps` 未设时回退到 `logging_steps`（`training_args.py:1571-1580`），`per_device_eval_batch_size` 独立设置。周期验证指标进 `trainer_state.json` 的 `log_history`（键 `eval_loss`、`eval_runtime`、可选 `eval_accuracy`），并会触发 `LogCallback.on_log` 把当时的 `eval_loss` 写进 `trainer_log.jsonl`（注意 `LogCallback` 把 `log_history[-1]` 的 `eval_loss` 填进字段，`loss` 取不到则为 `None` 被过滤）。
- 训练后独立验证：`training_args.do_eval` 为 `True` 时，`run_sft` 在保存模型后调用 `trainer.evaluate(metric_key_prefix="eval", **gen_kwargs)` 并 `save_metrics("eval", ...)` 写 `eval_results.json`（[workflow.py#L147-L150](https://github.com/hiyouga/LLaMA-Factory/blob/6f0ec85c4aca070985c00aaf9f4984f6d84bc759/src/llamafactory/train/sft/workflow.py#L147-L150)）。`do_eval` 在 `eval_strategy != "no"` 时会被 HF `TrainingArguments.__post_init__` 自动设为 `True`（`training_args.py:1571-1572`），因此**只要设了周期 `eval_strategy: steps`，训练结束后还会自动多跑一次完整 `trainer.evaluate`**；如果只想测周期验证或只想训练后验证一次，应在基准配置中显式规划（例如验收通道设 `eval_strategy: "no"` + 训练后 `do_eval` 由配置控制，或周期评估间隔拉大并在吞吐统计中扣除）。`get_train_args` 校验 `do_eval=True` 时必须提供 `eval_dataset` 或 `val_size > 0`（`parser.py:518-521`）。
- 模型加载与 `eval()` 模式：HF `Trainer.evaluate` 内部把模型置 `eval()`（关闭 dropout）并禁用梯度（`torch.no_grad()` / `inference_mode`），在 `compute_dtype`/AMP autocast 上下文下算 CE。因此**做纯验证集对照（例如对导出的最终权重算 reference val loss）时，可加载同一份导出模型到干净的 HF `AutoModelForCausalLM` 中跑完全相同的 `val` 序列，交叉验证 Zerus 的验证 Loss 不依赖 Trainer 封装。** 对于 Phase 1 验收中“验证 Loss”指标，离线对导出产物的固定验证集 CE（监督 token 加权平均）是可重复性最高、跨引擎口径最透明的指标；训练中周期 `eval_loss` 作为过程曲线记录。

#### 产物导出（v0 `llamafactory-cli export`）

入口：`launcher.py:149-152` -> `export_model()`（[train/tuner.py#L180-L284](https://github.com/hiyouga/LLaMA-Factory/blob/6f0ec85c4aca070985c00aaf9f4984f6d84bc759/src/llamafactory/train/tuner.py#L180-L284)）。参数来自 `get_infer_args`（`model_args`、`data_args`、`finetuning_args`、`generating_args`），必填 `export_dir`（缺省抛 `ValueError`）。

- 加载顺序：`load_tokenizer` -> `get_template_and_fix_tokenizer` -> `load_model(tokenizer, model_args, finetuning_args)`（`is_trainable` 未传默认 `False` -> `init_adapter` 加载 adapter 或基座，`loader.py` 末尾 `model.requires_grad_(False); model.eval()`）。
- LoRA 合并：`model_args.adapter_name_or_path` 非空时（支持逗号分隔多个路径，`__post_init__` `split_arg` 成列表），`adapter.py:163-202` 在非量化模型上按列表顺序执行 `PeftModel.from_pretrained(model, adapter)` 后 `merge_and_unload()` 依次合并进基座（`merge_and_unload` 在 PEFT 内部已乘 `scaling = alpha/r`，基座 dtype 转换在合并前由加载时的 `torch_dtype` 决定，导出前 `export_model` 再统一把合并后的模型转 `output_dtype`）。
  - 顺序合并多个 adapter 是顺序作用于权重（`W = W + d1` 再 `W = W + d2`），数学上与合并单个相加增量一致，只是浮点舍入顺序有微小差异。Phase 1 单 adapter 无此问题。
  - 保护性限制：不能合并到已量化模型（`quantization_method` 非空且带 adapter 时 `ValueError`，`tuner.py:195-196`）；`export_quantization_bit` 与 `adapter_name_or_path` 同时设置时抛错（必须先合并再量化，`tuner.py:186-187`）。这些约束印证了 Phase 1 导出规则：先以高精度基座合并 LoRA，再做格式序列化。
- 导出 dtype（`infer_dtype`，默认 `"auto"`，`model_args.py:185-187`）：
  - 非量化模型且 `infer_dtype == "auto"`：取 `model.config.torch_dtype`，若为 `torch.float32` 则调 `infer_optim_dtype(torch.bfloat16)`（当前环境支持 bf16 则为 `torch.bfloat16`，否则 fp16/fp32）——然后 `setattr(model.config, "torch_dtype", output_dtype)` 并 `model = model.to(output_dtype)`（`tuner.py:201-213`）。
  - 指定 `float16`/`bfloat16`/`float32` 时直接 `getattr(torch, model_args.infer_dtype)` 转换。
  - 对基座本身就是 bf16（如 Qwen/Llama 常见配置）的场景，`infer_dtype: auto` 导出就是 bf16；为了与 Zerus 导出的精度完全一致，**基准显式写 `infer_dtype: bfloat16`（或与训练/导出约定一致的精度），不要依赖 `auto` 隐式转换**。若 Zerus 训练参数为 FP32 master weights 而导出 bf16，导出后模型权重与 LF 的 bf16 导出之间会因量化舍入存在 ULP 级差异，对照 val loss 和生成时应以各自导出后实际加载的权重计算。
- 序列化格式与分片：`model.save_pretrained(save_directory=export_dir, max_shard_size=f"{export_size}GB", ...)`（`export_size` 默认 `5` GB，`export_device` 默认 `"cpu"`，`get_infer_args` 在 `export_device == "cpu"` 时设 `device_map = {"": torch.device("cpu")}`，`parser.py:736-741`）。`transformers <5.0.0` 传 `safe_serialization=not export_legacy_format`；`transformers >=5.0.0` 省略该参数（默认 safetensors，`tuner.py:215-224`；`export_legacy_format` 为 `True` 在 v5 不再生效）。失败时源码捕获 `NotImplementedError` 并提示 transformers>=5.0 权重反向转换问题（`tuner.py:225-231`）。
- Tokenizer 与附加文件：导出时把 `tokenizer.padding_side` 恢复为 `"left"` 并写入 `init_kwargs["padding_side"]="left"` 后 `tokenizer.save_pretrained(export_dir)`（多模态还有 `processor.save_pretrained`），同时写一个 `Modelfile`（Ollama 格式，含从 template 生成的 TEMPLATE/SYSTEM 段，`tuner.py:266-284`）。Zerus 验收产物只需对齐 HF 部署必需文件（`config.json`、`generation_config.json`、分片 `model*.safetensors` 及 `model.safetensors.index.json`、tokenizer 文件、以及必要的 `chat_template`），`Modelfile` 不属于 Phase 1 对齐项。
- **Full SFT 导出**：Full SFT 的 `save_model()` 本身已是标准 HF 目录；官方也提供 `examples/merge_lora/qwen3_full_sft.yaml`（`model_name_or_path` 指向 Full SFT 保存目录，不带 `adapter_name_or_path`）走 `export` 重新按指定 `export_size`/`infer_dtype` 导出。Zerus 侧 Full SFT 部署产物导出应与可恢复 Checkpoint 分离（对应地图“可恢复 Checkpoint 与可部署模型产物分离”）。
- **与 `export_model` 的 Python 调用**：也可直接调 `export_model(args_dict)`（`tuner.py:180-181` 接受 dict）做批量自动化导出，不必起子进程跑 CLI（不过 CLI 起子进程隔离显存/进程状态对批量基准更干净）。

### 2.9 v1 路径中值得 Zerus 借鉴的 Checkpoint 机制（补充参考）

虽然基准选 v0，但当前源码树中 `v1` 的自研 Checkpoint 设计直接回应了 Phase 1“完整恢复”和“Checkpoint 与产物分离”的几个痛点，可在架构决策时参考（均为源码事实，不要求采用其接口形态）：

- **完成标记与原子性识别**：`CHECKPOINT_COMPLETE = "CHECKPOINT_COMPLETE"`；`find_latest_checkpoint` 只认含该标记的 `checkpoint-*` 目录；`rotate_checkpoints` 只保留指定数量的完整目录并清理不完整残留；`TrainingCheckpointCoordinator.save` 在全部状态落盘并 `DistributedInterface().sync()` 后由 rank 0 `mark_checkpoint_complete(ckpt_dir)`（[v1/core/utils/checkpoint.py#L35-L75](https://github.com/hiyouga/LLaMA-Factory/blob/6f0ec85c4aca070985c00aaf9f4984f6d84bc759/src/llamafactory/v1/core/utils/checkpoint.py#L35-L75)、[L265-L315](https://github.com/hiyouga/LLaMA-Factory/blob/6f0ec85c4aca070985c00aaf9f4984f6d84bc759/src/llamafactory/v1/core/utils/checkpoint.py#L265-L315)）。注意它的“原子性”边界是“先写完再写标记文件、恢复时只认带标记目录”，写入目录本身的替换策略仍需依赖文件系统落盘持久性。
- **显式批次生成器状态与逐 rank RNG**：每个 rank 把 `self._t.train_batch_generator.state_dict()` 存到 `dataloader/rank_<rank>.pt`，恢复时 `load_state_dict` 直接恢复 batch 生成器位置（不需要 skip 前 N 批）；每 rank 把 `python`/`numpy`/`torch`/`accelerator` RNG 存到 `rng_state/rank_<rank>.pt`；进度存 `metadata.json`（`global_step`、`epoch`、`num_training_steps`）（[checkpoint.py#L115-L140](https://github.com/hiyouga/LLaMA-Factory/blob/6f0ec85c4aca070985c00aaf9f4984f6d84bc759/src/llamafactory/v1/core/utils/checkpoint.py#L115-L140)、[L250-L343](https://github.com/hiyouga/LLaMA-Factory/blob/6f0ec85c4aca070985c00aaf9f4984f6d84bc759/src/llamafactory/v1/core/utils/checkpoint.py#L250-L343)）。
- **可恢复训练状态与可部署权重分离**：单设备/DDP 下默认 checkpoint 的 `model/` 子目录保存 HF 格式权重，优化器存 `optimizer/state_dict.pt`（不依赖 `optimizer.pt` 顶层名）；`save_ckpt_as_hf` 选项在分布式 sharding 后端下额外聚合导出 HF 模型目录（`model_saving.md`）。Zerus 地图的“可恢复 Checkpoint 与可部署模型产物分离”与此思路一致。
- **v1 SFT loss 公式参考**：`v1/trainers/sft_trainer.py:53-56` 为 `loss = (-log_probs * shift_loss_weights).sum() / (shift_loss_weights.sum() + 1e-6)`（按当前 micro-batch 的 `loss_weight` 求和归一化，外加 `1e-6` 防除零），与 v0/HF 的全局 `num_items_in_batch` token 加权归一化不同——若误用 v1 做基准，多轮样本展开和 loss 归一化都会引入偏差。

## 3. 同模型、同数据、同硬件的 PyTorch / LLaMA-Factory 对照基准搭建方案

目标：给 Zerus Phase 1（Rust-native Training Engine、Full SFT 与 LoRA、单机 1/2/4/8 卡数据并行、完整恢复、结构化日志 + JSONL 指标、验证 Loss 与固定 Prompt 生成冒烟测试）提供可重复、可审计的外部基线。LLaMA-Factory/PyTorch 仅作为外部参照进程运行，不进入 Zerus 运行时依赖。

### 3.1 对照臂划分与测量通道分离

建议设置三个实现臂（前三者使用完全相同的模型权重快照、Tokenizer 文件、预处理 token 序列与 batch 超参）：

| 臂 | 实现 | 角色 |
|---|---|---|
| A | LLaMA-Factory v0（`USE_V1=0`），commit `6f0ec85c4aca070985c00aaf9f4984f6d84bc759` | 功能、数值与性能主基线；代表成熟 HF Trainer + PEFT + Accelerate 行为 |
| B | 极简纯 PyTorch / HF 参考训练循环（`torch.optim.AdamW` + `torch.distributed` DDP + `torch.autocast("cuda", dtype=bfloat16)` + 标准 LR scheduler），直接消费同一份预分词序列 | 隔离 HF Trainer / LLaMA-Factory 框架开销与特殊默认行为；当 A 与 Zerus 出现差异时，用 B 做第三方裁判（确定差异来自模板、Trainer 逻辑还是 Engine 实现） |
| C | Zerus 被测实现 | 待验收对象 |

**两级数据一致性验证（在跑 loss/吞吐对比之前先做）**：

1. **Level 1 — 原生数据与模板管线一致性**（对应 Zerus Training Framework 数据职责）：
   让 Zerus 从同一份原始 `train.jsonl`/`val.jsonl` 经自己的 JSONL 解析 + HF Chat Template 渲染 + Tokenizer 分词，产出样本级 `input_ids` 与 `labels`（-100 mask）；与 LF 预处理后的 `tokenized_path` 数据集逐样本比对。要求每条样本的 `input_ids` 序列完全一致、label 中非 `-100` 的位置与 token id 完全一致、样本总数一致、截断样本数一致。若不完全一致，列出前 10 个不一致样本的 decode 文本和 diff 位置——最常见原因是：BOS 重复/缺失、`qwen` 默认 system 差异、模板 `replace_eos` 后 eos id 不同、Jinja `chat_template` 与 LF slot 的尾换行差异、以及 LF 的 `infer_seqlen` 截断策略差异。先修齐这一层，后面的 loss 差才有意义。
2. **Level 2 — 同 token 流下的训练引擎一致性**（对应 Training Engine 数值与更新逻辑）：
   把 LF `tokenized_path` 保存（或导出的固定顺序 tokenized JSONL/二进制文件，字段为 `input_ids` 与 `labels` 两个 `int64` 序列）作为三臂共同的输入，保证 Level 2 的输入张量逐 bit 一致。Zerus 原生 JSONL 数据管线的正确性已由 Level 1 独立保证，Level 2 就纯粹测量前向/反向/LoRA 更新/优化器/通信/恢复的数值与性能差异。

**两条运行通道分离**（避免性能测量混入 Checkpoint/Eval 开销）：

- **通道 P（吞吐与显存基准）**：跑固定 `max_steps`（例如 100 步：前 20 步 warmup 弃掉，后 80 步计入稳态），设 `save_strategy: "no"`、`eval_strategy: "no"`、`do_eval: false`、`plot_loss: false`、`report_to: "none"`、`logging_steps: 10`（或只用外部探针计时，内置日志设大间隔减小同步扰动）、`enable_torch_profiler: false`、不设 `profile_modules`。用外部探针记录每个优化器步的精确墙钟与 CUDA 同步边界、每步实际输入非 pad token 数和监督 label token 数，计算稳态 token/s、样本/s、step 时间分位数与显存峰值。`train_results.json` 的 `train_runtime` 只作参考交叉核对。
- **通道 V（数值曲线、验证 Loss、Checkpoint 与恢复验收）**：跑固定 epoch 或固定步数（例如 `num_train_epochs` 固定 + 整数 `max_steps` 固定小步数），开启 `save_strategy: steps`、`save_steps: K`（K 能整除或不整除后续续训分段）、定期 eval（`eval_strategy: steps, eval_steps: K`），`save_only_model: false`、`logging_steps: 1`（做严格逐步 loss 对齐时）或固定窗口（做长曲线对齐时），`include_num_input_tokens_seen: "non_padding"`（若用于曲线观察，需知会其 gather 开销；正式数值比对以探针离线统计为准）。配合断点续训脚本对比“一次跑完”与“跑到第 N 步中断 -> 从 `checkpoint-N` 恢复跑到结束”。

### 3.2 软件、模型与硬件环境锁定（可复现清单）

#### LLaMA-Factory 与 Python 依赖固定

| 组件 | 推荐固定值 | 验证依据 / 备注 |
|---|---|---|
| LLaMA-Factory | git commit `6f0ec85c4aca070985c00aaf9f4984f6d84bc759` | 本文所有源码行号与 YAML 字段均核对该 commit；如用 release tag `v0.9.5`（commit `7af909522a951e3ad9f022ea6f88b6755257eaa5`）须重新核对 `parser.py`/`workflow.py` 字段 |
| 运行分支环境变量 | `USE_V1=0` | 强制走 `llamafactory/launcher.py`（v0） |
| Python | `3.11.x` 或 `3.12.x`（固定补丁版本） | `pyproject.toml` 要求 `>=3.11.0`；记录 `python --version` |
| torch / torchvision / torchaudio | `torch==2.8.0`、`torchvision==0.23.0`、`torchaudio==2.8.0`（固定同一 CUDA wheel 版本，如 `cu128`） | 官方 tag 已核实存在：`pytorch/pytorch` `v2.8.0`（commit `ba56102387ef21a3b04b357e5b183d48f0afefc7`）、`pytorch/vision` `v0.23.0`、`pytorch/audio` `v2.8.0`。torch 2.8.0 满足 `>=2.4.0`，且避开 `loader.py` 对 torch 2.9.x Conv3D 的拒绝分支 |
| transformers | `5.26.0`（tag `v5.26.0` commit `29794f6f32e02c53c7ef47e0435fe51e5dd569cb`） | 在声明范围 `<=5.26.0` 内，本文 YAML 字段已按该版本核对 |
| accelerate | `1.11.0`（tag `v1.11.0` commit `284d0345ada64c7071d5cbc9271c80af358d4bc5`） | 声明范围上限 `<=1.11.0` |
| peft | `0.18.1`（tag `v0.18.1` commit `e3398fc05c556f64a8e8dc248628bae657107488`） | 声明范围 `0.18.0..0.18.1` 上限；严禁让安装器升级到 0.19+ |
| trl | `0.24.0`（tag `v0.24.0` 存在） | 声明范围上限 `<=0.24.0`；顶层导入需要 trl |
| datasets | `4.0.0`（tag `4.0.0` commit `b0de7a8d787b83c1fe0780e4960364e2171c8c36`） | 声明范围上限 `<=4.0.0`；本地 JSON/JSONL 加载可用 |
| flash-attn | 二选一并固定：不安装（两边统一 `flash_attn: sdpa`），或安装固定版本 `flash-attn==<pin>`（两边统一 `flash_attn: fa2`） | 注意 `flash_attn: auto` 在 CUDA 上不改 HF 默认注意力实现；`fa2` 未装时 LF 只打 warning 不抛错，必须用日志断言真实注意力后端 |
| DeepSpeed | 主基准不安装 / 不设置 `deepspeed` 字段 | 纯 PyTorch DDP，无 ZeRO sharding；若单独测 DS 臂再固定 `deepspeed` 版本 |

可复现环境搭建命令示例（在独立 Linux x86_64 + NVIDIA CUDA 机器上）：

```bash
# 1. 获取 LLaMA-Factory 源码并固定 commit（ssh 或 https 按环境可达性选择）
git clone https://github.com/hiyouga/LLaMA-Factory.git /opt/LLaMA-Factory
cd /opt/LLaMA-Factory
git checkout 6f0ec85c4aca070985c00aaf9f4984f6d84bc759

# 2. 用独立 venv/uv 环境；先装仓库依赖，再覆盖锁定核心版本，避免 pip 把 peft 等升到范围外
python3.11 -m venv /opt/venvs/lmf-bench
source /opt/venvs/lmf-bench/bin/activate
python -m pip install --upgrade pip
pip install -e /opt/LLaMA-Factory
pip install \
  torch==2.8.0 torchvision==0.23.0 torchaudio==2.8.0 \
  transformers==5.26.0 accelerate==1.11.0 peft==0.18.1 \
  datasets==4.0.0 trl==0.24.0
# 若使用 CUDA 特定 wheel index，torch/vision/audio 三行需加同一 --index-url，并确认 pip 没有把 CUDA runtime 版本拉乱

# 3. 记录完整环境指纹（必须随基准结果一起归档）
pip check
pip freeze > /results/venv/pip_freeze.txt
llamafactory-cli env > /results/venv/llamafactory_env.txt
python - <<'PY'
import torch, transformers, peft, accelerate, datasets, trl, json
print(json.dumps({
  "torch": torch.__version__, "cuda_build": torch.version.cuda,
  "cudnn": torch.backends.cudnn.version(),
  "nccl": torch.cuda.nccl.version() if torch.cuda.is_available() else None,
  "transformers": transformers.__version__, "peft": peft.__version__,
  "accelerate": accelerate.__version__, "datasets": datasets.__version__, "trl": trl.__version__,
}, indent=2))
PY
# 记录内核、驱动与 GPU 信息：
uname -a > /results/venv/uname.txt
nvidia-smi -q > /results/venv/nvidia_smi_q.txt
nvcc --version > /results/venv/nvcc.txt 2>&1 || true
```

说明：`pip install` 直连 PyPI 的包版本建议以 lock 文件（如 `uv pip compile` 生成带 hash 的 requirements lock）最终固化。上面的 `pip freeze` 是运行后兜底记录手段。

#### 模型与 Tokenizer 快照固定

- 选择固定 HF 模型仓库与固定 commit（在可访问 HF 的基准准备机器上用 `huggingface_hub.model_info(repo_id).sha` 获取真实 `revision` SHA，绝不写死未经查询的猜测 SHA）。推荐基准模型组合：
  - 小规模快速数值对齐：`Qwen/Qwen2.5-1.5B-Instruct`（`template: qwen`）与 `meta-llama/Llama-3.2-1B-Instruct`（`template: llama3`）——同时覆盖 Qwen 与 Llama 两族、两种模板和两种特殊 token/EOS 规则。若 HF 模型仓库对 Llama 有访问授权要求，准备机器提前用授权 token 拉取本地快照，离线基准不再访问 Hub。
  - 与 LF 官方示例对齐的中等规模：`Qwen/Qwen3-4B-Instruct-2507`（`template: qwen3_nothink`，`model_revision` 固定）。
  - 8B 级 Full SFT 验收压力规模（按显存可用情况选）：`Qwen/Qwen2.5-7B-Instruct`（`template: qwen`）或 `meta-llama/Llama-3.1-8B-Instruct`（`template: llama3`）。
- 下载后记录每个文件（尤其 `config.json`、`generation_config.json`、`tokenizer.json`、`tokenizer_config.json`、`*chat_template*`、`model*.safetensors`、`model.safetensors.index.json`）的 SHA-256，形成 `model_manifest.json`；运行时把模型放在本地只读目录，`model_name_or_path` 直接写该本地路径，`model_revision` 可留默认（本地路径不需要 Hub revision，但 `model_manifest.json` 中保存原 Hub repo id 与 commit SHA 供审计）。
- **Tokenizer 配置一致性**：LF 加载后会对 `tokenizer` 做 `fix_special_tokens`（如替换 eos）并把 `tokenizer.json`/`tokenizer_config.json` 存到 checkpoint 或导出目录。Zerus 若从原始基座 tokenizer 出发，必须确认 `eos_token_id`、`pad_token_id`、`additional_special_tokens_ids`、`chat_template` 的最终状态与 LF 训练时一致；最终验证导出产物时还要确认 Zerus 导出的 tokenizer 文件与 LF 导出目录的 tokenizer 行为等价（解码相同 token id 序列结果一致）。

#### 硬件与驱动/CUDA 环境固定

- 同一次对照的所有臂必须在**同一台物理机、同一组 GPU、同一驱动**上跑（地图要求 Linux x86_64 + NVIDIA CUDA 正式目标）。
- 固定 `CUDA_VISIBLE_DEVICES` 到具体 GPU 序号；多卡时确保 GPU 间拓扑相同（同 PCIe 交换树或同 NVLink 域），可用 `nvidia-smi topo -m` 存档。避免跑基准时其它进程共用 GPU（先检查 `nvidia-smi --query-compute-apps`）。
- 关闭或固定 GPU 频率/功率策略（若环境允许，记录 `nvidia-smi -q -d CLOCK,POWER`；不允许改系统设置则记录运行前后温度与功耗，防止降频污染 A/B 对比）。采用交叉/交错跑序（如 A1 -> C1 -> A2 -> C2 多轮重复，取中位数，至少 3 轮独立重复），而不是先连跑 5 次 A 再连跑 5 次 C。
- 固定 CUDA 数值与库后端相关环境变量/设置：
  - `PYTORCH_CUDA_ALLOC_CONF`：若希望自定义 allocator 参数，设 `OPTIM_TORCH=0` 并在三臂统一显式传 `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`（或统一不设置）；默认不设 `OPTIM_TORCH` 时 LF 启动器会设 `expandable_segments:True` 和 `TORCH_NCCL_AVOID_RECORD_STREAMS=1`。PyTorch 参考臂 B 若不经 LF 启动器，必须显式继承同样两个环境变量，否则 allocator 行为不一致。
  - `TOKENIZERS_PARALLELISM=false`：避免 Rust `tokenizers` 在 DataLoader 多进程下 fork 时产生警告与潜在并行争用（基准日志更干净）。
  - `PYTHONHASHSEED`：固定（如 `0`），同时避免依赖 `lora_target: all` 的 `set` 顺序。
  - `NCCL_*` 通信参数：非必要不改默认；如为排查 PCIe/NCCL 问题调整（例如 `NCCL_IB_DISABLE`、`NCCL_SOCKET_IFNAME`、`NCCL_P2P_DISABLE`），必须在所有臂相同设置并记录到 `env.json`。记录 NCCL 实际通信算法/协议信息可通过 `NCCL_DEBUG=WARN`（平时用 `WARN` 减少日志噪音）。
  - TF32 / cuDNN 行为：HF `TrainingArguments` 有 `tf32` 参数（默认未显式开启时沿用 PyTorch 默认）；若开启 TF32 或 cuDNN benchmark，Zerus 侧对应 GEMM 精度设置也须明确。对 BF16 训练，建议显式记录 `torch.backends.cuda.matmul.allow_tf32`、`torch.backends.cudnn.benchmark` 状态。

### 3.3 固定变量清单（对齐矩阵）

下表按影响优先级列出**必须显式固定（或验证相等）的变量**。右列“基准推荐值”对应 §3.4 的可复现 YAML。

| 类别 | 变量 | LLaMA-Factory v0 对应键 / 默认 | 不一致时的影响与对齐要求 |
|---|---|---|---|
| 路径选择 | `USE_V1` | 默认 unset（走 v0） | 显式 `USE_V1=0`，防环境残留切到 v1 |
| 模型 | `model_name_or_path`、`model_revision` | `model_revision` 默认 `"main"`（`model_args.py:105`） | 指向同一本地快照目录并核对文件 SHA-256；不要留 `"main"` 浮动引用 |
| 模型 | `trust_remote_code` | 默认 `False`，官方 Qwen3 示例写 `True` | 对内置 Qwen2.5/Qwen3/Llama 建议统一 `False`（若用 `True` 两边一致，且锁定代码版本） |
| Tokenizer | `use_fast_tokenizer`、`padding_side` | 默认 `True`；LF 强制 `padding_side="right"` 训练加载 | Zerus 训练 padding 必须在右侧；推理 `generate` 时左 padding 是 HF 惯例但单 prompt 或按位置对齐时不影响 logits |
| Tokenizer | `resize_vocab`、新增特殊 token | 默认 `False` | 确保 LF `fix_special_tokens` 未触发新增 token（日志无 `New tokens have been added`），否则词表扩大改变 embedding/lm_head 形状 |
| 模板 | `template`、`default_system` | `qwen` 默认 system 非空；`qwen3_nothink`/`llama3` 默认 system 空 | 显式指定模板名；不覆盖 `default_system` 时确认样本 system 与模板默认 system 的叠加规则一致 |
| 模板 | `enable_thinking` / `qwen3` vs `qwen3_nothink` | `qwen3` 默认思考开启并插入空 CoT token | 非思考 SFT 用 `qwen3_nothink`（或 `qwen` 于 Qwen2.5），避免 LLaMA-Factory 自动加 `<think></think>` token |
| 数据 | 文件内容、列映射、格式 | `sharegpt` + 显式 `columns`/`tags` | 固定 `train.jsonl`/`val.jsonl` SHA-256；禁止 `openai` 格式隐式注入的 `"detailed thinking off"`；确认零丢弃样本 |
| 数据 | `train_on_prompt`、`mask_history` | 均默认 `False` | 决定 label `-100` 范围；两边都显式 `False` 并验证监督 token 位置集合逐样本一致 |
| 数据 | `ignore_pad_token_for_loss` | 默认 `True`（`label_pad_token_id=-100`） | 固定 `True` |
| 数据 | `cutoff_len` 与截断策略 | 默认 `2048`；`infer_seqlen` 比例截断 | 固定 `cutoff_len`；报告被截断样本比例与每样本 token 数总和（Level 1 已保证逐样本 token 相等即截断结果也相等） |
| 数据 | `packing`、`neat_packing`、`streaming` | 默认 `False`（SFT） | 全部显式 `false` |
| 数据 | `max_samples`、`num_samples`、混合策略 | `max_samples` 前 N 条；`num_samples` 随机抽样；`mix_strategy` 默认 `concat` | 只用预生成固定 JSONL；`max_samples: null`（或显式整数）；不设 `num_samples`；单训练文件不混合 |
| 数据 | `eval_dataset` / `val_size` | 二者互斥 | 用独立 `eval_dataset` + `val_size: 0.0` |
| 数据 | `overwrite_cache` / `tokenized_path` | `overwrite_cache` 默认 `False` | 原生数据管线测试设 `overwrite_cache: true`；Level 2 固定 token 流测试用只读 `tokenized_path` 或预导出 token 文件 |
| 精度 | `bf16`、`fp16`、`pure_bf16` | `bf16` 示例为 `true`，`pure_bf16` 默认 `False` | 建议 `bf16: true, fp16: false, pure_bf16: false`（FP32 master weights + AdamW FP32 states + BF16 autocast），Zerus 数值类型体系必须明确对应哪一种 |
| 精度 | `compute_dtype` 与基座加载 dtype | 由 `bf16/fp16` 决定 `compute_dtype`；`load_model` 用 `torch_dtype="auto"` | LoRA 时冻结基座是 `config.torch_dtype`（通常 bf16）——Zerus LoRA 若把基座常驻成 FP32 再跑 autocast，显存和 kernel 形状都会不同，需记录并保持一致 |
| 算子 | `flash_attn`、`enable_liger_kernel`、`use_unsloth`、`shift_attn` | `flash_attn` 默认 `auto`；其余默认 `False` | `flash_attn` 显式写 `sdpa` 或 `fa2`；确认日志/`config._attn_implementation` 生效值；其余全 `false` |
| 显存/重算 | `disable_gradient_checkpointing`、`use_reentrant_gc` | 默认 GC 开启、`use_reentrant_gc=True`、`use_cache=False` | 显式写出并保持两边一致；Zerus 重计算若不区分 reentrant，优先对齐到 `use_reentrant_gc: false` 或同时测开/关 GC 两档 |
| Batch | `per_device_train_batch_size`、`gradient_accumulation_steps`、卡数 `world_size` | 全局 batch = 三者乘积 | 逐卡 micro-batch 形状与 GA 步数两边严格一致（决定 padding 后形状、cuBLAS tile、数值舍入与梯度同步次数） |
| Batch | 右填充粒度 | 训练 `pad_to_multiple_of=8`（`workflow.py:65`） | Zerus 训练 batch 若要对齐显存/token 计数，同样 pad 到 8 的倍数（或在 Level 2 直接传入已预 padding 的张量） |
| Sampler | `disable_shuffling` / `train_sampling_strategy`、`seed`、`data_seed` | `disable_shuffling` 默认 `False`；HF `train_sampling_strategy` 默认 `"random"`；`seed=42`、`data_seed=None` | 显式设置 `seed` 与 `data_seed`；用探针断言每个 rank 每步输入 `input_ids` 哈希与参考一致，而不是只看配置值 |
| Dataloader | `dataloader_num_workers` | 示例 `4` | 顺序严格性测试建议 `0`（或固定值并验证顺序）；性能测试固定值两边一致 |
| Loss | `average_tokens_across_devices` 与 `model_accepts_loss_kwargs` | `average_tokens_across_devices` 默认 `True` | 显式 `average_tokens_across_devices: true` 并在基准前确认 `processor` 未把 `model_accepts_loss_kwargs` 改为 `False`；统一按全局 label token 数归一化 |
| Loss | `label_smoothing_factor`、`logging_nan_inf_filter` | `label_smoothing_factor` 默认 `0.0`；`logging_nan_inf_filter` 默认 `True` | 设 `label_smoothing_factor: 0.0`、`logging_nan_inf_filter: false` |
| 优化器 | `optim`、`adam_beta1`、`adam_beta2`、`adam_epsilon` | v5.26 默认 `optim` 随 torch 版本变（`torch>=2.8` 为 `adamw_torch_fused`）；beta 0.9/0.999、eps 1e-8 | 显式指定 `optim`（如 `adamw_torch` 或 `adamw_torch_fused`，二选一固定）与三个超参；Zerus 的 AdamW 需对齐 decoupled weight decay 与 epsilon 位置（bias correction 放在分母还是乘更新量，两种等价写法浮点微差） |
| 优化器 | `weight_decay` 与参数分组 | 默认 `0.0`；非零时 `get_decay_parameter_names` 排除含 `bias`、norm 名称的参数（`trainer.py:1423-1432`） | 建议先设 `weight_decay: 0.0` 消除分组差异；若测试非零 wd，明确 LoRA 的 A/B 矩阵与 Full SFT 的 norm/embedding 参数哪些参与 decay |
| 优化器 | `max_grad_norm` | 默认 `1.0`（>0 时启用裁剪并记录 `grad_norm`） | 显式固定（`1.0`）；初值/单步梯度对齐诊断时可另跑 `max_grad_norm: 0.0` 组排除裁剪掩盖的梯度尺度差异 |
| LR | `learning_rate`、`lr_scheduler_type`、warmup | `lr_scheduler_type` 默认 `linear`（HF 默认）；示例用 `cosine` | 显式固定（如 `cosine`）；warmup 用整数 `warmup_steps` 而非比例，避免比例乘 `max_steps` 的舍入差异；固定 `max_steps`（优先级高于 `num_train_epochs`）或固定 `num_train_epochs` |
| LoRA | `lora_rank`、`lora_alpha`、`lora_dropout`、`lora_target`、`use_rslora`、`use_dora`、`pissa_init`、`additional_target` | 默认 `r=8`、`alpha=2r`、`dropout=0.0`、`target=all` | 全显式：建议 `dropout: 0.0`、`rslora/dora/pissa` 全 `false`、`additional_target: null`、显式 `lora_target` 列表、显式 `lora_alpha` |
| LoRA 初值 | `lora_A`/`lora_B` 初始张量 | `lora_A` kaiming_uniform、`lora_B` 零，按 RNG 顺序 | 严格数值对齐时用共享预生成初始 adapter 权重（见 §2.3），或只做分布与统计指标对比而不强求初始 bit 级一致 |
| Checkpoint | `save_strategy`、`save_steps`、`save_only_model`、`save_total_limit`、`load_best_model_at_end` | `save_only_model` 默认 `False` | 完整恢复必须 `save_only_model: false`；确保 `save_total_limit` 不会把测试要恢复的 `checkpoint-N` 删掉；`load_best_model_at_end: false` |
| 恢复 | `resume_from_checkpoint`、`overwrite_output_dir`、`ignore_data_skip` | `ignore_data_skip` 默认 `False` | `ignore_data_skip: false` 显式固定；全新 run 用新目录；恢复 run 显式传 checkpoint 路径；保持拓扑与 batch 参数不变 |
| 日志/汇报 | `report_to`、`logging_steps`、`plot_loss` | `report_to` 在 HF 默认 `all`（会尝试初始化 tensorboard/wandb）！ | **必须显式 `report_to: "none"`**，否则多卡下 wandb/tensorboard 初始化会造成网络挂起或额外开销；`plot_loss: false` |

特别补充一个容易踩坑的默认值：**`report_to` 若不指定，HF `TrainingArguments.report_to` 默认是 `"all"`**（自动启用环境中所有可用的集成，如 tensorboard/wandb）。LF 官方示例都写了 `report_to: none` 来关闭它。基准配置务必显式写 `report_to: none`（字符串 `none` 在 YAML 中不会被解析成 null，但 `save_strategy`/`eval_strategy` 用的 `"no"` **必须加引号**，因为 OmegaConf/PyYAML 会把不加引号的 `no` 当 YAML 1.1 布尔 `False`）。

### 3.4 可复现 LLaMA-Factory v0 基准配置与运行命令

以下 YAML 的每一个键都对照 `LLaMA-Factory@6f0ec85...` 的 dataclass 定义与 `transformers==5.26.0` `TrainingArguments` 字段核实过（不含 v5 已移除的 `save_safetensors` / `warmup_ratio`，也不含未定义键）。**运行前把 `<...>` 占位符替换为具体绝对路径与整数**。所有臂把配置原样复制后只改 `output_dir`、`resume_from_checkpoint` 和明确指定的测试变量。

#### 数据目录约定（示例）

```text
/bench_data/
  dataset_info.json     # 见 §2.4 的 bench_train / bench_eval 配置
  train.jsonl           # 固定行数（例如 4096 行），每行 {"messages":[{"role":"user","content":"..."},{"role":"assistant","content":"..."}]}
  val.jsonl             # 固定行数（例如 256 行），同 schema，顺序固定
/model_snapshot/        # 预先下载并记录 SHA-256 的 HF 模型 + Tokenizer 本地目录
```

`train.jsonl` 行格式约束（保证 LF 不丢样本）：可选首条 `{"role":"system","content":"..."}`；其后严格 `user` -> `assistant` 交替，且最后一条必须是 `assistant`（即去掉 system 后消息数为偶数、至少 2 条）。建议预先过滤或截断文本使分词后自然长度绝大多数不超过 `cutoff_len`。JSONL 文件为 UTF-8 编码、每行一个合法 JSON 对象。

#### 通道 P：吞吐与显存基准配置（`bench_lora_perf.yaml`）

```yaml
# model & tokenizer
model_name_or_path: /abs/path/to/model_snapshot
trust_remote_code: false
use_fast_tokenizer: true
resize_vocab: false
model_revision: main
flash_attn: sdpa
disable_gradient_checkpointing: false   # 若显存允许做峰值吞吐臂，可改 true 并同步改 Zerus；两边必须一致
use_reentrant_gc: true
enable_liger_kernel: false
use_unsloth: false
shift_attn: false
upcast_layernorm: false
upcast_lmhead_output: false

# method: LoRA（Full SFT 改动见表后）
stage: sft
finetuning_type: lora
lora_rank: 16
lora_alpha: 32
lora_dropout: 0.0
lora_target: q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj
use_rslora: false
use_dora: false
pissa_init: false
additional_target: null
pure_bf16: false

# dataset
dataset: bench_train
dataset_dir: /abs/path/to/bench_data
template: qwen                          # Qwen2.5 用 qwen；Qwen3 用 qwen3_nothink；Llama 用 llama3
cutoff_len: 2048
train_on_prompt: false
mask_history: false
ignore_pad_token_for_loss: true
streaming: false
packing: false
neat_packing: false
max_samples: null
overwrite_cache: true
preprocessing_num_workers: 4
val_size: 0.0
predict_with_generate: false

# train loop (no eval / no checkpoint save in perf channel)
do_train: true
do_eval: false
do_predict: false
eval_strategy: "no"                     # 引号必须保留
save_strategy: "no"
save_only_model: false
load_best_model_at_end: false
per_device_train_batch_size: 4
gradient_accumulation_steps: 4
max_steps: 100                          # max_steps > 0 覆盖 num_train_epochs
learning_rate: 1.0e-4                   # Full SFT 建议另定，如 1.0e-5
optim: adamw_torch                      # 显式固定，避免 torch>=2.8 默认 fused 差异
adam_beta1: 0.9
adam_beta2: 0.999
adam_epsilon: 1.0e-8
weight_decay: 0.0
max_grad_norm: 1.0
lr_scheduler_type: cosine
warmup_steps: 5                         # 整数 warmup 步数
seed: 42
data_seed: 42
disable_shuffling: true                 # 顺序读取预打乱或固定顺序数据；仍需核对各 rank 实际批次
dataloader_num_workers: 0
ddp_timeout: 1800

# precision & distributed
bf16: true
fp16: false
average_tokens_across_devices: true
# 不设置 deepspeed：使用纯 PyTorch DDP

# output & logging
output_dir: /abs/path/to/runs/perf_lora_w4_a1   # 每个 run 独立全新目录
overwrite_output_dir: false
logging_strategy: steps
logging_steps: 20
logging_nan_inf_filter: false
disable_tqdm: true
report_to: "none"
plot_loss: false
include_num_input_tokens_seen: "non_padding"
include_effective_tokens_per_second: true
enable_torch_profiler: false
compute_accuracy: false
```

运行方式（多卡示例，卡数 `W` 替换为 1/2/4/8；设 `USE_V1=0`）：

```bash
export USE_V1=0
export OPTIM_TORCH=0                                  # 不让 launcher 覆盖我们显式给出的 allocator 设置
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TORCH_NCCL_AVOID_RECORD_STREAMS=1
export TOKENIZERS_PARALLELISM=false
export PYTHONHASHSEED=0
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
# 可选：RECORD_VRAM=1（仅观察 rank0 累计峰值，不作为主吞吐依据）；正式吞吐测量由外部探针采集

# 单卡：
llamafactory-cli train /abs/path/to/bench_lora_perf.yaml > stdout.log 2> stderr.log

# 多卡（llamafactory-cli 在可见 GPU > 1 时自动用 torchrun 重启；也可显式指定卡数 NPROC_PER_NODE）：
NPROC_PER_NODE=4 llamafactory-cli train /abs/path/to/bench_lora_perf.yaml > stdout.log 2> stderr.log
# 或直接等价调用（不走 launcher 二次重启，直接起 torchrun，参数相同）：
USE_V1=0 torchrun --nnodes=1 --nproc-per-node=4 --master_addr=127.0.0.1 --master_port=29501 \
  /opt/LLaMA-Factory/src/llamafactory/launcher.py /abs/path/to/bench_lora_perf.yaml
```

- 全局 batch（上例）为 `4 * 4 * W`；比较 1/2/4/8 卡时如固定全局 batch，应调整 `per_device_train_batch_size`（优先）或 `gradient_accumulation_steps` 使乘积不变，并在报告中同时列出实际全局 token 数分布。
- Full SFT 通道改动：设 `finetuning_type: full`，**删除所有 `lora_*` / `use_rslora` / `use_dora` / `pissa_init` / `additional_target` 键**（或留 `additional_target: null` 亦可，LoRA 参数在 full 下大部分不生效但删掉最干净），`learning_rate` 改为单独约定的 Full SFT 学习率（例如 `1.0e-5`），`output_dir` 换名，并确认全参数 `bf16` 混合精度下 FP32 master weights + AdamW 状态的显存预算可放入目标 GPU（不足时可单独记录 GC 开启臂，不与未开 GC 的臂混比）。
- 若使用 `torchrun ... /opt/LLaMA-Factory/src/llamafactory/launcher.py <yaml>`，执行的是 `launcher.py` 文件末尾 `__main__` 分支直接 `run_exp()`（`launcher.py:182-185`），不会再次触发多卡重启循环（已验证 `read_args` 直接处理 `sys.argv` 中的 YAML 路径）。

#### 通道 V：数值曲线、验证 Loss 与断点恢复配置（`bench_lora_accept.yaml`）

与 `bench_lora_perf.yaml` 的差异项（其余模型/模板/LoRA/精度/优化器/数据键保持完全一致）：

```yaml
# 差异覆盖（合并到完整配置使用）
output_dir: /abs/path/to/runs/accept_lora_w4_b1
overwrite_output_dir: false
max_steps: 60                           # 固定小步数便于对照；或设 max_steps: -1 配合固定 num_train_epochs
num_train_epochs: 2.0
logging_steps: 1                        # 逐步输出原始窗口（每步）loss，验证 loss 曲线对齐
save_strategy: steps
save_steps: 20                          # 在第 20、40、60 步保存完整 checkpoint
save_only_model: false
save_total_limit: 10                    # 足够大，保证测试目标 checkpoint-20/40 不被轮转删除
eval_dataset: bench_eval                # 必须提供，否则 do_eval=True 时 parser.py:518-521 抛 ValueError
val_size: 0.0
eval_strategy: steps
eval_steps: 20
do_eval: true                           # eval_strategy=steps 时本就自动为 true；训练后还会额外 evaluate 一次并写 eval_results.json
per_device_eval_batch_size: 8           # 固定评估 batch，减少 eval padding 变化
compute_accuracy: false                 # 默认关闭；若开启需知道 eval_accuracy 是逐样本平均的口径
include_num_input_tokens_seen: "non_padding"
```

Fresh run 命令同上（不带 `resume_from_checkpoint`）。恢复 run 只改以下三项（或加 CLI 覆盖，但写入归档配置时建议直接生成新的 resolved 配置副本保存）：

```bash
# 方式一：OmegaConf CLI 点键覆盖（LLaMA-Factory read_args 原生支持，见 parser.py:123-126）
USE_V1=0 OPTIM_TORCH=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  llamafactory-cli train /abs/path/to/bench_lora_accept.yaml \
  output_dir=/abs/path/to/runs/accept_lora_w4_resume \
  resume_from_checkpoint=/abs/path/to/runs/accept_lora_w4_b1/checkpoint-20

# 方式二（更推荐审计）：直接复制一份 yaml 修改上述字段后用独立新 output_dir 启动。
# 若要测试“原目录自动恢复”，则把 output_dir 保持为原目录、overwrite_output_dir 保持 false、resume_from_checkpoint 不设（parser.py:654-670 自动找最后 checkpoint）。
```

注意：恢复 run 的 `output_dir` 若使用全新目录，写入的新日志与最终权重都在新目录里，便于与 fresh run 的目录逐个文件比对；`trainer_log.jsonl` 在新目录从头开始记录（但 `global_step`/`current_steps` 从 checkpoint 的 20 继续递增）。

#### 预分词产物固化与 Level 1 一致性检查

1. 先跑一次预处理固化（`do_train: false` 也可触发 `get_dataset` 预处理并落盘，因为 `loader.py:301-333` 对数据加载/切分/分词不受 `do_train` 开关限制，且 `tokenized_path` 在 `should_save` 时 `save_to_disk`）：
   在 `bench_lora_perf.yaml` 的副本中设 `do_train: false`、`do_eval: false`、`output_dir: /tmp/lf_pre_tokenize_out`、`tokenized_path: /abs/path/to/tokenized_v1`（注意该参数属于 `DataArguments`，YAML 顶层键名即 `tokenized_path`），用 `llamafactory-cli train` 执行（若担心单卡/多卡 `should_save` 行为，直接用单卡执行此预处理命令）。成功后 `/abs/path/to/tokenized_v1` 是 Hugging Face `save_to_disk` 数据集目录，包含 `dataset_dict.json` 及 `train/`、`validation/` 子目录。
   - 注意：`tokenized_path` 目录非空后再传给 LF 会**忽略其它数据参数直接加载**（`loader.py:288-290`），所以要修改数据或模板时必须换一个全新路径。
2. 用下述脚本把 LF 的预分词样本导出为普通 JSONL，供 Zerus 与 PyTorch 参考臂直接读取（`label` 中的 `-100` 保持原样）：

```python
# export_lf_tokens.py
import json
from datasets import load_from_disk

ds = load_from_disk("/abs/path/to/tokenized_v1")
for split_name, out_path in [("train", "/abs/path/to/lf_train_tokens.jsonl"),
                             ("validation", "/abs/path/to/lf_val_tokens.jsonl")]:
    if split_name in ds:
        with open(out_path, "w", encoding="utf-8") as f:
            for i, row in enumerate(ds[split_name]):
                f.write(json.dumps({
                    "idx": i,
                    "input_ids": list(row["input_ids"]),
                    "labels": list(row["labels"]),
                    "attention_mask": list(row["attention_mask"]),
                }) + "\n")
        print(split_name, len(ds[split_name]))
```

3. Level 1 比对（Zerus 原生数据管线输出同一 schema 的 JSONL）：逐行比较 `input_ids` 与 `labels` 是否完全相等，且行数与 `load_from_disk` 各 split 行数一致。比对脚本只需 Python 标准库，几行即可完成；对不一致样本打印 `idx`、首个不同 token 下标及 `tokenizer.decode` 上下文。

### 3.5 自定义 Probe 脚本（Python API `run_exp` + 包装计时）

该脚本作为独立 runner 放在基准目录中运行（`python bench_runner.py config.json`），**不修改 LLaMA-Factory 源码文件**，通过 `run_exp(args=dict, callbacks=[...])` 注入配置和探针，并包装 `Trainer.get_batch_samples`、`Trainer._save_checkpoint`、`Trainer.evaluate` 以获得精确的分段耗时。

时序依据（已核对 `transformers v5.26.0` `trainer.py:1915-2010` 与 `_maybe_log_save_evaluate`）：

- `get_batch_samples` 在外层优化器步循环顶部先取齐一个 GA 窗口的 micro-batches（含 dataloader 迭代）；
- 第一个 micro-batch 前触发 `on_step_begin`；
- `optimizer.step()` 与 `zero_grad` 之后、`_maybe_log_save_evaluate`（内部执行 `log` / `evaluate` / `_save_checkpoint`）之前触发 `on_step_end`；
- 因此把运行时间拆成 `data_fetch`（`get_batch_samples` 前后）、`compute_update`（`on_step_begin` -> `on_step_end`）、`save`（`_save_checkpoint` 包装）、`eval`（`evaluate` 包装）四段即可完整覆盖，不需要侵入 Trainer 内部。

```python
# bench_runner.py  （在激活的 lmf-bench 环境中运行；每个进程由 torchrun 或 LF 启动器拉起时直接调用）
import json
import os
import time
import torch
from transformers import Trainer
from llamafactory.train.tuner import run_exp

OUT = os.environ["PROBE_OUT_DIR"]
RANK = int(os.environ.get("RANK", "0"))
os.makedirs(OUT, exist_ok=True)
log_path = os.path.join(OUT, f"probe_rank_{RANK}.jsonl")

_orig_get_batch_samples = Trainer.get_batch_samples
_orig_save_checkpoint = Trainer._save_checkpoint
_orig_evaluate = Trainer.evaluate

def _emit(obj):
    obj["wall_time"] = time.time()
    obj["rank"] = RANK
    with open(log_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(obj) + "\n")
        f.flush()

def get_batch_samples_timed(self, *args, **kwargs):
    t0 = time.perf_counter()
    out = _orig_get_batch_samples(self, *args, **kwargs)
    t1 = time.perf_counter()
    # 记录该窗口 micro-batch 的非 pad token 与监督 label token 数（本 rank 本地值，无额外跨卡通信）
    batch_list = out[0]
    nonpad_tokens = sum(int(b["attention_mask"].sum().item()) for b in batch_list if "attention_mask" in b)
    label_tokens = sum(int((b["labels"][..., 1:] != -100).sum().item()) for b in batch_list if "labels" in b)
    _emit({"event": "get_batch_samples", "dt_ms": (t1 - t0) * 1000,
           "local_nonpad_tokens": nonpad_tokens, "local_label_tokens": label_tokens})
    return out

def save_checkpoint_timed(self, *args, **kwargs):
    t0 = time.perf_counter()
    _emit({"event": "save_begin", "global_step": self.state.global_step})
    try:
        return _orig_save_checkpoint(self, *args, **kwargs)
    finally:
        t1 = time.perf_counter()
        # 本进程线程内完成 _save_checkpoint 调用的耗时；含内部 barrier 等待
        _emit({"event": "save_end", "global_step": self.state.global_step, "dt_ms": (t1 - t0) * 1000})

def evaluate_timed(self, *args, **kwargs):
    t0 = time.perf_counter()
    out = _orig_evaluate(self, *args, **kwargs)
    t1 = time.perf_counter()
    _emit({"event": "evaluate", "dt_ms": (t1 - t0) * 1000,
           "metrics": {k: float(v) for k, v in out.metrics.items() if isinstance(v, (int, float))}})
    return out

Trainer.get_batch_samples = get_batch_samples_timed
Trainer._save_checkpoint = save_checkpoint_timed
Trainer.evaluate = evaluate_timed

from transformers import TrainerCallback

class ProbeCallback(TrainerCallback):
    def on_train_begin(self, args, state, control, **kwargs):
        torch.cuda.synchronize()
        _emit({"event": "train_begin", "max_steps": state.max_steps})

    def on_step_begin(self, args, state, control, **kwargs):
        _emit({"event": "step_begin", "global_step": state.global_step})

    def on_step_end(self, args, state, control, **kwargs):
        # 不在此强制 synchronize，避免破坏异步流水；如需单步纯设备耗时可在所有臂统一加同步策略
        _emit({
            "event": "step_end",
            "global_step": state.global_step,
            "epoch": state.epoch,
            "cuda_mem_alloc_mb": round(torch.cuda.memory_allocated() / 1024**2, 2),
            "cuda_mem_reserved_mb": round(torch.cuda.memory_reserved() / 1024**2, 2),
            "cuda_max_mem_alloc_mb": round(torch.cuda.max_memory_allocated() / 1024**2, 2),
        })

    def on_log(self, args, state, control, logs=None, **kwargs):
        _emit({"event": "log", "global_step": state.global_step, "logs": logs or {}})

    def on_train_end(self, args, state, control, **kwargs):
        torch.cuda.synchronize()
        _emit({"event": "train_end", "global_step": state.global_step})

if __name__ == "__main__":
    with open(os.sys.argv[1], "r", encoding="utf-8") as f:
        cfg = json.load(f)
    run_exp(args=cfg, callbacks=[ProbeCallback()])
```

使用方式与注意事项：

- 多卡启动时直接用 `torchrun --nproc_per_node=4 bench_runner.py config.json` 拉起（`run_exp` 内部会走 `get_train_args`，`torchrun` 环境下 `parallel_mode` 为 `DISTRIBUTED`）；单卡非 torchrun 环境直接 `python bench_runner.py config.json` 即可（`local_rank=-1`、单进程 `NOT_PARALLEL`，`parser.py:506` 不会拒绝）。如果单卡也想走 DDP 路径测试，加 `FORCE_TORCHRUN=1` 用 torchrun 起 1 个进程即可。
- 窗口稳态吞吐计算：取 warmup 结束后的 `step_begin(global_step=W0)` 到 `train_end`（或第 `W1` 步结束）对应的窗口，在窗口起点与终点各做一次 `torch.cuda.synchronize()` 测一次总墙钟 `T_window`（可在脚本首尾插入带同步的特殊 marker 事件），`非 pad token 吞吐 = 窗口内所有 rank 的 local_nonpad_tokens 总和 / T_window`，`监督 label token 吞吐 = 窗口内 local_label_tokens 总和 / T_window`，`优化器步吞吐 = (W1 - W0) / T_window`。这样**不需要每个 micro-batch 都做 `include_num_input_tokens_seen` 的跨卡 gather**，对性能测量的扰动最小。注意 `get_batch_samples` 是预取一个 GA 窗口，窗口起止对齐到优化器步边界后把整窗 micro-batch token 数求和即可精确对齐该窗口的优化器步。
- 续训场景的窗口对齐：恢复 run 的 `step_begin(global_step=20)` 对应的是续训后新开始的优化器步，窗口起点应选恢复后的首个完整优化器步，避免把恢复前 checkpoint 里的 token 数算进来。
- 外部显存与 SM 利用率旁路采集仍然需要（探针只测了本 rank `memory_allocated` 在 step 结束时的快照和峰值，不含 CUDA context、NCCL buffer 等 allocator 外开销）：`nvidia-smi --query-gpu=index,timestamp,memory.used,utilization.gpu,power.draw --format=csv -lms 100 > nvidia_smi.csv`。

### 3.6 可采集指标汇总与计算口径

| 指标组 | 指标名称（建议 Zerus JSONL 与基线统一命名） | LLaMA-Factory / PyTorch 侧来源与计算公式 | 注意事项 |
|---|---|---|---|
| 配置与版本 | `run_manifest` | LLaMA-Factory commit、`git rev-parse HEAD`、`pip freeze`、`llamafactory-cli env`、GPU 型号/数量/驱动/CUDA/NCCL 版本、模型 `model_revision` 与文件 SHA-256、`train/val` 数据文件 SHA-256、完整 resolved 配置、全部环境变量快照、`nvidia-smi topo -m` | 缺任何一项则该组基准结果不可归档为正式对照数据 |
| 数据 | `num_samples_train`、`num_samples_eval`、`tokens_nonpad_total`、`tokens_supervised_total`、`truncated_samples`、每样本长度 p50/p90/p99 | LF `tokenized_path` 数据集或 `export_lf_tokens.py` 导出后离线统计；监督 token = `sum((labels != -100).sum())` | `include_num_input_tokens_seen: "non_padding"` 只数 `attention_mask` 非 pad，**包含 prompt token**；与监督 label token 数是两个不同指标，报告必须分开写清 |
| 训练 Loss | `loss_raw_step`（每优化器步未跨窗平滑 loss）与 `loss_log_window`（窗口均值） | 窗口均值：HF `trainer_state.json` -> `log_history[*].loss`（或 `trainer_log.jsonl` 的 `loss` 字段，二者同值，差在 `trainer_log` 无 `grad_norm`）。未平滑单步/micro-batch loss：用探针包装 `Trainer.training_step` 返回值逐 micro-batch 记录（本 rank 值需跨 rank 按监督 token 加权汇总才是全局 loss） | 必须设 `logging_nan_inf_filter: false`；比较时统一窗口对齐（同 `global_step` 区间均值），不要拿窗口均值去对单步点值 |
| 梯度与 LR | `learning_rate`、`grad_norm`、梯度裁剪触发率 | `trainer_state.json` `log_history` 的 `learning_rate` 与 `grad_norm`（`trainer_log.jsonl` 里叫 `lr` 且无 `grad_norm`）；裁剪触发率 = `count(grad_norm > max_grad_norm) / num_logged_steps` | `grad_norm` 在 `max_grad_norm=0` 时 HF 仍会调 `_get_grad_norm`（`trainer.py:1973-1974`），仍可采集 |
| 验证指标 | `eval_loss`、`eval_token_accuracy`、离线参考 `val_ce` | 过程 `eval_loss` 在 `log_history` 与 `trainer_log.jsonl` 的 `eval_loss`；最终一次 `trainer.evaluate` 在 `eval_results.json` 的 `eval_loss`；`compute_accuracy: true` 时 `eval_accuracy` 为逐样本平均口径 | 验收建议同时报一个**离线统一参考 CE**：同一批固定 `val` token 流在导出的最终模型上算“全部监督 token 的 CE 之和 / 监督 token 总数”（两边用同一段参考计算代码复核各自导出产物） |
| 吞吐 | `samples_per_sec`、`nonpad_tokens_per_sec`、`label_tokens_per_sec`、`optimizer_steps_per_sec`、纯 `compute_update` ms/step、`data_fetch` ms/step | 通道 P 探针窗口：固定窗口内总样本数、总非 pad token 数、总监督 token 数分别除以窗口墙钟（窗口首尾同步）；`compute_update` 用 `on_step_begin`->`on_step_end` 无额外同步墙钟差（反映异步流水下发射节奏，统计 p50/p90/p99）；交叉核对 `train_results.json` 的 `train_samples_per_second`、`train_steps_per_second` | 明确注明 `train_runtime` 含循环内 eval/save（通道 P 已关闭二者故接近纯训练时间，但仍含 `on_train_begin` 后少量初始化）；不要用 `trainer_log.jsonl` 的 `throughput` 做续训后吞吐结论 |
| 显存 | 每 rank `max_memory_allocated` / `max_memory_reserved`（MiB 或 GiB）、整机 `nvidia-smi` `memory.used` 峰值与 p95、GPU 利用率与功耗 | 探针记录 `torch.cuda.max_memory_allocated` / `max_memory_reserved`（可在测量窗口起点 `torch.cuda.reset_peak_memory_stats()` 清零，窗口终点读数才是干净窗口峰值）；`nvidia-smi` 外部采样 | LF 内置 `vram_allocated`/`vram_reserved` 是 GiB 保留两位小数的累计峰值且只有 rank 0，仅作参考 |
| Checkpoint | 保存耗时、文件清单与字节数、恢复加载耗时、可恢复状态覆盖检查 | 探针 `save_begin`/`save_end`（含所有 rank 事件时间戳，取最大-最小跨度反映全局落盘完成时间）与 `train` 内 resume 前包装 `Trainer._load_from_checkpoint` / `_load_optimizer_and_scheduler` 的加载耗时；`os.walk` 统计文件数与总字节 | `trainer_state.json` 的 `global_step` 与文件名 `checkpoint-N` 一致；`save_only_model: false` 下必须有 `optimizer.pt` 与 `scheduler.pt` |
| 扩展性 | 加速比 `S(W) = T(1) / T(W)`（固定全局 batch 强扩展下）与并行效率 `E(W) = S(W) / W`；弱扩展效率 | 同 global batch、同 token 序列总集合下对比 `W=1,2,4,8` 的稳态步时或固定步数吞吐 | 1->2 卡时若每卡 micro-batch 减半，shape 改变会同时改变 cuBLAS 效率，报告中说明每个 W 的 `per_device_train_batch_size` 与 `ga` |
| 生成冒烟 | 首 token argmax 一致率、贪心 token 序列 exact match 比例、平均前缀一致长度、非空率/正常 EOS 停止率、固定参考回复的 perplexity 差 | 对固定 prompt 集合用各自导出模型做贪心生成，比较 token id 序列（不先 decode 字符串）；离线 perplexity 用统一参考脚本算 | 跨框架/跨 kernel 贪心解码不保证 bit 级一致，需设定合理判据（见 §3.9） |

### 3.7 固定 Prompt 生成冒烟测试与导出产物验收方法

目标对应地图的“验证 Loss、固定 Prompt 生成冒烟测试”和“LoRA 产物兼容 PEFT，并可导出合并后的 Safetensors”。

1. **生成环境独立性**：冒烟测试在训练进程退出后单独运行（避免训练态显存占用和 Trainer wrapper 影响），使用干净的 HF 参考加载器加载双方导出的部署产物目录（Zerus 导出目录 vs LF `export` 目录），模型 `.eval()`、`torch.no_grad()`、统一 dtype（例如两边都加载为 `bfloat16` 到同一 GPU）。
2. **固定输入**：准备固定的 `smoke_prompts.json`（含文件 SHA-256），例如 5 个覆盖不同指令类型的中文/英文 prompt，每条指定是否带 system 消息。统一用 `tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True, return_tensors="pt")` 生成 prompt `input_ids`（因为验收对象是“部署后的模型 + HF Tokenizer + Chat Template”组合，部署推理本就使用 tokenizer 的 Jinja `chat_template`）。把渲染出的 prompt `input_ids` 列表和解码文本都写入结果文件，供审计 Zerus 侧模板渲染是否与 HF `apply_chat_template` 输出 token 级一致。
3. **确定性解码参数**：不要直接用 LF `GeneratingArguments` 默认值（`do_sample=True, temperature=0.95, top_p=0.7, top_k=50`）。在干净的 HF `GenerationConfig` 上显式指定：
   - `do_sample=False`
   - `max_new_tokens=128`（固定整数）
   - `num_beams=1`
   - `temperature=None` / 不设置（或按 HF `GenerationConfig(do_sample=False)` 默认清理，避免 `temperature` 非默认值触发警告或 LF `patch_model` 改回采样）
   - `eos_token_id`：显式固定列表（例如模型的 `eos_token_id` 加上模板对应结束 token：Qwen `<|im_end|>`、Llama `<|eot_id|>` 和 `<|end_of_text|>` 对应 id，从各自导出目录 `tokenizer`/`generation_config` 核对并统一成相同数值列表）
   - `pad_token_id`：显式指定模型 pad token id；`use_cache=True`；`repetition_penalty=1.0`（默认）
   - 批量生成时左侧 padding（`padding_side="left"`），或者逐条单样本 batch=1 生成（**基准冒烟建议 batch=1 逐条生成**，彻底消除批量左 padding 对位置/边界的影响，使两边对比最纯粹；性能测试另测批量吞吐）。
4. **导出产物交叉验证清单**：
   - Full SFT 目录包含 `config.json`、Safetensors（单文件或分片 + `index.json`）、`generation_config.json`、完整 tokenizer 文件；`safetensors.safe_open` 读取的所有 tensor key 集合与 dtype 形状符合原模型 `AutoConfig`（无意外缺失或多余 `lora_` key）。检查索引 `total_size` 与实际权重字节数合理。
   - LoRA PEFT adapter 目录包含 `adapter_config.json` 与 `adapter_model.safetensors`；用 HF `peft.PeftModel.from_pretrained(base_model, adapter_dir)` 在干净参考环境成功加载、无 missing/unexpected key 异常（若 `modules_to_save` 非空则 base 还需额外处理，本方案 `additional_target: null` 所以只有纯 adapter 权重），合并（`merge_and_unload()`）后模型能跑通前向与生成。
   - 合并后模型目录（`llamafactory-cli export` 输出 vs Zerus 合并导出）也做同样的 key/shape 与 `AutoModelForCausalLM.from_pretrained` 加载测试。
   - 数值交叉复核：把 Zerus 导出的合并模型权重与 LF 导出的合并模型权重加载到**同一个** HF/PyTorch 前向函数里计算固定 `val` 集 CE 差和固定 prompt 的首 token logits 余弦相似度/max-abs-diff；反之亦然（把 LF 导出模型喂给 Zerus 前向做一次 val CE——若 Zerus Training Engine 提供模型加载/推理评估接口）。这能把“权重保存格式错误”与“前向算子数值差异”干净分离。

### 3.8 完整恢复验收实验协议（对应 Phase 1 Checkpoint 验收）

以下协议针对 LF v0 基线与 Zerus 对称执行，用于给出“完整恢复是否等效”的对照判据（Zerus 自身实现另需满足地图规定的模型/优化器/Scheduler/RNG/数据位置覆盖要求）：

1. **基线连续运行 R_ref**：固定 `seed`/`data_seed`、固定 `train.jsonl`、固定 `world_size`、固定 `per_device_train_batch_size` 与 `gradient_accumulation_steps`，`dropout` 设两类分别测：
   - 子项 1：`lora_dropout: 0.0`（或 Full SFT 本身模型内 dropout 为 0 的配置——先核对模型 `config` 的 dropout 参数；Llama/Qwen 默认 attention_dropout 常为 0.0）跑固定 `max_steps = 60` 一次到底，保存 `checkpoint-20`、`checkpoint-40`、`checkpoint-60`。
   - 子项 2：另开一组 `lora_dropout: 0.1`（故意引入 RNG 依赖）验证 RNG 恢复是否真正生效。
2. **中断恢复运行 R_resume**：相同初始配置跑 `max_steps: 60`，在第 20 步自然保存 `checkpoint-20` 后停止进程（干净退出验证“从 checkpoint 恢复”；再补一个测试：在 `save_checkpoint` 完成后通过外部脚本立即终止进程以模拟任务被调度系统杀死——注意测试点必须在 checkpoint 完整落盘之后，因为 LF v0 对写盘中途崩溃的目录没有完成标记保护，见 §2.6）。随后用 `resume_from_checkpoint=<...>/checkpoint-20`（或原 `output_dir` 自动恢复路径，两者分别验证）继续跑到第 60 步。可在 resume 后同样跑到 `max_steps`（HF 恢复时 `max_steps` 应保持原总目标值 60，不要改回 40 导致 total steps 重算；或者验收设计成按 `num_train_epochs` 固定总 epoch 恢复，记录实际 `max_steps` 是否一致——HF Trainer 恢复时若 `num_train_epochs` 不变则 `max_steps` 不变，这也是固定 epoch 的好处）。**建议恢复测试用固定 `num_train_epochs`（如 2.0）而不是改 `max_steps`，避免人为改变 `max_steps` 导致 cosine scheduler 的 `T_max` 在恢复后重算不一致！**
   - **关键核对**：Cosine/Linear scheduler 的 `LambdaLR` state_dict 包含 `base_lrs`、`last_epoch`、`_step_count` 等；只要 `num_training_steps` 在两次运行中相同，scheduler 状态就能无缝衔接。如果 fresh run 用 `max_steps=60` 而 resume run 改成 `max_steps=40`，调度器曲线就变了——所以 resume 配置必须保持 `max_steps`/`num_train_epochs` 等调度总长参数完全不变。`run_sft` 的 `trainer.train(resume_from_checkpoint=...)` 会自动从 checkpoint 的 `global_step=20` 跑到 `max_steps=60`。
3. **逐点比对项**：
   - `checkpoint-40` 与 `checkpoint-60` 中的 `trainer_state.json`：`global_step`、`epoch`（浮点允许极小舍入差）、`log_history` 中 `global_step > 20` 的 `loss` / `learning_rate` 序列长度一致且 `learning_rate` 完全相等（或 `<1e-12` 差），`loss` 差在选定精度阈值内（见下）。
   - 数据位置一致性：对 `global_step > 20` 的每个优化器步，用探针或 `input_ids` 哈希验证 R_resume 与 R_ref 在每个 rank 上消费的 micro-batch token 序列完全相同（证明跳过的样本数、epoch 边界和 sampler 顺序无重复/无遗漏）。这是“数据位置恢复”的直接证据，比只看 loss 接近更硬。
   - RNG 与模型状态：在子项 2（有 dropout）中，恢复后紧接的第一个优化器步若 RNG 完全恢复，其单步原始 loss 与 R_ref 同 `global_step` 步应高度接近；`lora_A`/`lora_B`（LoRA）或全部模型权重（Full SFT）在 `checkpoint-60` 的各张量最大绝对差/相对差应接近 bf16 数值容差（同硬件同库版本下 LF 自我恢复一般能非常接近，若存在 `skip_first_batches` 消耗额外 RNG 后已重新同步，通常能恢复到近乎一致；实测值即为基线自身恢复噪声上界，Zerus 的容差可参考“LF 自恢复噪声 + 跨框架实现噪声”制定）。
   - 优化器与调度器加载完整性：确认没有报 optimizer state 缺失警告（如 `optimizer.pt` 不存在导致随机起点），且 `scheduler` 的 `last_epoch` 与恢复步数一致。
   - 改变拓扑的非等价恢复：额外跑一组 `W=2` 保存、`W=4` 恢复的负向/边界测试，记录 LF 的行为（数据跳过算术按新 `world_size` 下的 `num_update_steps_per_epoch` 重算，`rng_state_<rank>.pth` 在新 rank 数下的加载情况——`get_rng_state_all` 存的是本机所有设备列表，`load_rng_state` 时设回所有设备，跨卡数恢复不被视为精确等价恢复）。Phase 1 验收不要求跨拓扑恢复（地图未要求），但规格中应明确写出“精确恢复仅限相同数据并行拓扑与 batch 几何”这一边界，与 LF 基线一致。

### 3.9 建议的对照判据框架（供规格决策参考，非既定决策）

地图 #1 的 `Not yet specified` 明确包含“基准环境与初步性能数据明确后，确定 Phase 1 的量化性能门槛”。因此这里**不替主地图拍板具体数值门槛**，只给出可操作的判据形式与推荐标定方法；下面的括号示例值仅作为讨论起点：

1. **数据与模板一致性（前置硬门槛，建议零容忍）**：
   - 预处理样本数 = 预期样本数，丢弃样本数 = 0。
   - 固定抽样（或全量）样本的 `input_ids` 与监督 label 位置集合 100% 一致；至少验证单轮无 system、单轮带 system、多轮带 system、含特殊字符/换行、接近 `cutoff_len` 边界共五类样本。
2. **初始状态与单步梯度一致性（建议硬核对）**：
   - Full SFT 初始权重 tensor key/dtype/shape 一一对应，基座权重 sha/数值相等；LoRA 注入相同初始 A/B 后初始参数逐元素 `max_abs_diff == 0`。
   - 固定同一 batch（关 dropout、`max_grad_norm=0`、`weight_decay=0` 单步测试）首个优化步的 loss 相对误差处于浮点精度合理范围（bf16 autocast 下通常 `<1e-3` 量级，视算子差异实测标定），梯度范数 `grad_norm` 同量级一致。
3. **训练数值与验证 Loss 收敛一致性**：
   - 在相同 token 流和相同超参下，`K` 步训练的平均 `loss` 曲线趋势与量级一致：建议用“前 N 个非 warmup 步的平均 loss 相对偏差”与“末端窗口平均 loss 相对偏差”两个指标（例如候选阈值 `<2%` 相对偏差，最终由实测定），同时报告 Pearson 相关系数。
   - 最终导出模型的离线固定验证集 CE（全局监督 token 加权平均）相对偏差（候选起点 `<1%`–`2%`），且两者都显著优于基座模型初始 val CE（证明确实学到了任务，而非训练空转）。
4. **完整恢复等价性**：
   - 恢复后消费的数据批次序列与连续运行 100% 一致（硬门槛）；
   - 恢复后的 LR 序列与连续运行一致（硬门槛）；
   - 续训结束后权重张量 `max_abs_diff` / 末端窗口 loss 偏差不超过同环境自恢复基线噪声的约定倍数，且验证 Loss 与连续运行满足第 3 条同档容差。
5. **导出与生成冒烟**：
   - 所有导出文件结构、Safetensors key/shape、PEFT adapter 兼容加载测试 100% 通过（硬门槛）。
   - 固定 5 个 prompt 的 batch=1 贪心生成：非空率 100%、无 NaN/inf logits、首 token argmax 与基线一致（或一致率 ≥ 约定比例，如 ≥80%）、完整 token 序列不要求跨引擎 bit-exact 但语义回答符合预期格式（例如都给出正确格式答案/非乱码），长序列允许因 ULP 差异分叉——这也是为什么不建议把“跨框架贪心字符串 100% 全字匹配”设为唯一硬门槛，而应配合首 token logits/CE 一致性指标。
6. **性能与显存基线比值（待初步数据后定门槛）**：
   - 固定全局 batch 的稳态 `nonpad_tokens_per_sec` 与 `label_tokens_per_sec`（建议以 label token 口径为主，因它不受 prompt 长度和 padding 比例波动影响，辅助报非 pad 口径）相对 LLaMA-Factory 纯 DDP 臂（A）和纯 PyTorch 臂（B）的比值；
   - 1/2/4/8 卡强扩展并行效率曲线；
   - 峰值显存比值 `max_mem_alloc(Zerus) / max_mem_alloc(LF)`（在 GC、`use_reentrant`、精度模式完全对齐的前提下测量）；
   - 采集指标本身的开销：对比开关监控/JSONL 日志前后的吞吐差（例如要求监控开销 < 1%–2%，作为候选讨论值）。Zerus 的监控项（Loss、LR、Throughput、显存、Checkpoint 事件）与上述字段天然对齐。

## 4. 对 Zerus Phase 1 的功能映射与不照搬点

按 GLOSSARY 的边界词汇归纳 LLaMA-Factory 中可借鉴的功能职责分布（仅为功能参照映射，不预设 Zerus 最终模块决策）：

| GLOSSARY 概念 | 在 LLaMA-Factory v0 中对应实现 | 对 Zerus Phase 1 的功能参照结论 |
|---|---|---|
| Training Framework（用户定义任务、供给数据、编排工作流的边界） | CLI/YAML 解析与覆盖（`parser.py`）、`dataset_info.json` 数据注册表与 `converter.py`、`template.py` Chat 格式化与 token 修正、`split_dataset`、导出任务编排（`tuner.py`/`workflow.py`） | Zerus 负责单 YAML + CLI 覆盖、本地 JSON/JSONL 读取、HF Tokenizer/Chat Template 兼容、确定性顺序与可恢复数据位置、训练/验证/导出与冒烟工作流编排。**只需功能等价，不需要兼容 `dataset_info.json` 注册表或 LF 配置字段名**；Zerus 数据配置可直接指向本地 JSON/JSONL 文件路径 |
| Training Engine（模型更新、优化、分布式协调与 Checkpoint 的执行边界） | `CustomSeq2SeqTrainer`（HF Trainer + Accelerate 包装）、`init_adapter`（Full/LoRA 参数与 FP32 cast）、优化器与 scheduler 构建（`trainer_utils.py`）、DDP loss 归一化（`num_items_in_batch` + `average_tokens_across_devices`）、`resume_from_checkpoint` 恢复链 | Zerus 需要明确的 Training Engine 语义契约：参数可训练集合与可训练参数 FP32 策略（与 `pure_bf16` 区分）、全局 label token 加权 loss 归一化、梯度裁剪与 AdamW 参数分组规则、梯度累积、DDP 梯度同步边界、Checkpoint 状态完备集（模型、优化器、Scheduler、RNG、显式数据位置）以及原子完成标记 |
| Hardware Backend（设备、张量运算与集合通信边界） | PyTorch CUDA device 分配（`device_map={"": current_device}`）、NCCL（经 `torchrun`/`torch.distributed`/Accelerate）、`PYTORCH_CUDA_ALLOC_CONF` 与 NCCL 环境变量、Attention kernel（SDPA/FA2/eager） | 对照基准必须锁定同一组 GPU 拓扑、NCCL 版本与通信环境变量、注意力算子后端和 CUDA allocator 配置；Rust-native 不依赖 Python 运行时的 Zerus 在外部基线对比中以独立进程产物指标对齐 |
| Full SFT / LoRA 与可部署产物 | Full SFT 的 `save_pretrained` Safetensors；LoRA 的 PEFT `LoraConfig` + `adapter_model.safetensors`；合并导出 `merge_and_unload` + `infer_dtype` 转换 + 分片 Safetensors | 对齐 PEFT 默认的 `scaling = alpha/r`（除非显式 rsLoRA）、`bias="none"`、默认模块集合显式化、合并时先基座后 adapter 增量转导出 dtype；导出 tokenizer 的 `eos`/`padding_side` 行为要与基座 HF 生态约定一致 |

**明确不应照搬的设计**（与地图 Out of scope 一致）：

- LLaMA-Factory 的配置键命名、YAML 结构、`dataset_info.json` 间接寻址和 CLI 子命令集合（`stage: sft` 等）均不作为 Zerus 接口要求。
- 多数据集 `interleave_*`、streaming 云存储/Hub 数据集、多模态 dummy image 注入与 4D mask 特殊逻辑、packing 背包装包算法、PiSSA/DoRA/LoRA+/GaLore/Muon 等衍生变体、PPO/DPO/RM/KTO 分支均不进入 Phase 1 基线范围。
- v0 `get_last_checkpoint` 无完成标记校验的隐患不应带入 Zerus；Zerus 采用原子完成标记与显式数据位置状态（如 v1 思路）是更稳妥的工程方向，同时保持对“相同拓扑与 batch 几何下精确恢复”语义的清晰定义。

## 5. 一手来源索引

所有源码链接均为不可变 commit permalink；文档与配置链接对应 LLaMA-Factory commit `6f0ec85c4aca070985c00aaf9f4984f6d84bc759`。

### 5.1 LLaMA-Factory（commit `6f0ec85c4aca070985c00aaf9f4984f6d84bc759`）

- 仓库 commit 与版本：
  - commit 页面：https://github.com/hiyouga/LLaMA-Factory/commit/6f0ec85c4aca070985c00aaf9f4984f6d84bc759
  - release `v0.9.5`（commit `7af909522a951e3ad9f022ea6f88b6755257eaa5`）：https://github.com/hiyouga/LLaMA-Factory/releases/tag/v0.9.5
  - `pyproject.toml`（依赖范围、Python >=3.11、entry points `llamafactory-cli`/`lmf`）：https://github.com/hiyouga/LLaMA-Factory/blob/6f0ec85c4aca070985c00aaf9f4984f6d84bc759/pyproject.toml
  - `src/llamafactory/extras/env.py`（`VERSION = "0.9.6.dev0"` 与 `print_env`）：https://github.com/hiyouga/LLaMA-Factory/blob/6f0ec85c4aca070985c00aaf9f4984f6d84bc759/src/llamafactory/extras/env.py
- 入口与主流程：
  - `src/llamafactory/cli.py`（`USE_V1` 分岔）：https://github.com/hiyouga/LLaMA-Factory/blob/6f0ec85c4aca070985c00aaf9f4984f6d84bc759/src/llamafactory/cli.py
  - `src/llamafactory/launcher.py`（torchrun 重启、命令分派、`OPTIM_TORCH`）：https://github.com/hiyouga/LLaMA-Factory/blob/6f0ec85c4aca070985c00aaf9f4984f6d84bc759/src/llamafactory/launcher.py
  - `src/llamafactory/train/tuner.py`（`_training_function`、`run_exp`、`export_model`）：https://github.com/hiyouga/LLaMA-Factory/blob/6f0ec85c4aca070985c00aaf9f4984f6d84bc759/src/llamafactory/train/tuner.py
  - `src/llamafactory/train/sft/workflow.py`（`run_sft`）：https://github.com/hiyouga/LLaMA-Factory/blob/6f0ec85c4aca070985c00aaf9f4984f6d84bc759/src/llamafactory/train/sft/workflow.py
  - `src/llamafactory/train/sft/trainer.py`（`CustomSeq2SeqTrainer`）：https://github.com/hiyouga/LLaMA-Factory/blob/6f0ec85c4aca070985c00aaf9f4984f6d84bc759/src/llamafactory/train/sft/trainer.py
  - `src/llamafactory/train/sft/metric.py`（`ComputeAccuracy`、`ComputeSimilarity`）：https://github.com/hiyouga/LLaMA-Factory/blob/6f0ec85c4aca070985c00aaf9f4984f6d84bc759/src/llamafactory/train/sft/metric.py
  - `src/llamafactory/train/callbacks.py`（`LogCallback`、`TorchProfilerCallback`、`ModuleProfilerCallback`、`ReporterCallback`）：https://github.com/hiyouga/LLaMA-Factory/blob/6f0ec85c4aca070985c00aaf9f4984f6d84bc759/src/llamafactory/train/callbacks.py
  - `src/llamafactory/train/trainer_utils.py`（`create_custom_optimizer` / `create_custom_scheduler`）：https://github.com/hiyouga/LLaMA-Factory/blob/6f0ec85c4aca070985c00aaf9f4984f6d84bc759/src/llamafactory/train/trainer_utils.py
- 参数：
  - `src/llamafactory/hparams/parser.py`：https://github.com/hiyouga/LLaMA-Factory/blob/6f0ec85c4aca070985c00aaf9f4984f6d84bc759/src/llamafactory/hparams/parser.py
  - `src/llamafactory/hparams/model_args.py`：https://github.com/hiyouga/LLaMA-Factory/blob/6f0ec85c4aca070985c00aaf9f4984f6d84bc759/src/llamafactory/hparams/model_args.py
  - `src/llamafactory/hparams/data_args.py`：https://github.com/hiyouga/LLaMA-Factory/blob/6f0ec85c4aca070985c00aaf9f4984f6d84bc759/src/llamafactory/hparams/data_args.py
  - `src/llamafactory/hparams/finetuning_args.py`：https://github.com/hiyouga/LLaMA-Factory/blob/6f0ec85c4aca070985c00aaf9f4984f6d84bc759/src/llamafactory/hparams/finetuning_args.py
  - `src/llamafactory/hparams/training_args.py`：https://github.com/hiyouga/LLaMA-Factory/blob/6f0ec85c4aca070985c00aaf9f4984f6d84bc759/src/llamafactory/hparams/training_args.py
  - `src/llamafactory/hparams/generating_args.py`：https://github.com/hiyouga/LLaMA-Factory/blob/6f0ec85c4aca070985c00aaf9f4984f6d84bc759/src/llamafactory/hparams/generating_args.py
- 模型与适配器：
  - `src/llamafactory/model/loader.py`：https://github.com/hiyouga/LLaMA-Factory/blob/6f0ec85c4aca070985c00aaf9f4984f6d84bc759/src/llamafactory/model/loader.py
  - `src/llamafactory/model/adapter.py`：https://github.com/hiyouga/LLaMA-Factory/blob/6f0ec85c4aca070985c00aaf9f4984f6d84bc759/src/llamafactory/model/adapter.py
  - `src/llamafactory/model/patcher.py`：https://github.com/hiyouga/LLaMA-Factory/blob/6f0ec85c4aca070985c00aaf9f4984f6d84bc759/src/llamafactory/model/patcher.py
  - `src/llamafactory/model/model_utils/misc.py`（`find_all_linear_modules`）：https://github.com/hiyouga/LLaMA-Factory/blob/6f0ec85c4aca070985c00aaf9f4984f6d84bc759/src/llamafactory/model/model_utils/misc.py
  - `src/llamafactory/model/model_utils/attention.py`：https://github.com/hiyouga/LLaMA-Factory/blob/6f0ec85c4aca070985c00aaf9f4984f6d84bc759/src/llamafactory/model/model_utils/attention.py
  - `src/llamafactory/model/model_utils/checkpointing.py`：https://github.com/hiyouga/LLaMA-Factory/blob/6f0ec85c4aca070985c00aaf9f4984f6d84bc759/src/llamafactory/model/model_utils/checkpointing.py
- 数据与模板：
  - `src/llamafactory/data/loader.py`、`parser.py`、`converter.py`、`template.py`、`formatter.py`、`collator.py`、`data_utils.py`：
    - https://github.com/hiyouga/LLaMA-Factory/blob/6f0ec85c4aca070985c00aaf9f4984f6d84bc759/src/llamafactory/data/loader.py
    - https://github.com/hiyouga/LLaMA-Factory/blob/6f0ec85c4aca070985c00aaf9f4984f6d84bc759/src/llamafactory/data/parser.py
    - https://github.com/hiyouga/LLaMA-Factory/blob/6f0ec85c4aca070985c00aaf9f4984f6d84bc759/src/llamafactory/data/converter.py
    - https://github.com/hiyouga/LLaMA-Factory/blob/6f0ec85c4aca070985c00aaf9f4984f6d84bc759/src/llamafactory/data/template.py
    - https://github.com/hiyouga/LLaMA-Factory/blob/6f0ec85c4aca070985c00aaf9f4984f6d84bc759/src/llamafactory/data/formatter.py
    - https://github.com/hiyouga/LLaMA-Factory/blob/6f0ec85c4aca070985c00aaf9f4984f6d84bc759/src/llamafactory/data/collator.py
    - https://github.com/hiyouga/LLaMA-Factory/blob/6f0ec85c4aca070985c00aaf9f4984f6d84bc759/src/llamafactory/data/data_utils.py
  - `src/llamafactory/data/processor/supervised.py`、`processor_utils.py`：
    - https://github.com/hiyouga/LLaMA-Factory/blob/6f0ec85c4aca070985c00aaf9f4984f6d84bc759/src/llamafactory/data/processor/supervised.py
    - https://github.com/hiyouga/LLaMA-Factory/blob/6f0ec85c4aca070985c00aaf9f4984f6d84bc759/src/llamafactory/data/processor/processor_utils.py
  - `data/README.md`（官方数据格式说明）与 `data/dataset_info.json`：
    - https://github.com/hiyouga/LLaMA-Factory/blob/6f0ec85c4aca070985c00aaf9f4984f6d84bc759/data/README.md
    - https://github.com/hiyouga/LLaMA-Factory/blob/6f0ec85c4aca070985c00aaf9f4984f6d84bc759/data/dataset_info.json
- 示例与 DeepSpeed 配置：
  - `examples/train_lora/qwen3_lora_sft.yaml`：https://github.com/hiyouga/LLaMA-Factory/blob/6f0ec85c4aca070985c00aaf9f4984f6d84bc759/examples/train_lora/qwen3_lora_sft.yaml
  - `examples/train_full/qwen3_full_sft.yaml`：https://github.com/hiyouga/LLaMA-Factory/blob/6f0ec85c4aca070985c00aaf9f4984f6d84bc759/examples/train_full/qwen3_full_sft.yaml
  - `examples/merge_lora/qwen3_lora_sft.yaml`：https://github.com/hiyouga/LLaMA-Factory/blob/6f0ec85c4aca070985c00aaf9f4984f6d84bc759/examples/merge_lora/qwen3_lora_sft.yaml
  - `examples/merge_lora/qwen3_full_sft.yaml`：https://github.com/hiyouga/LLaMA-Factory/blob/6f0ec85c4aca070985c00aaf9f4984f6d84bc759/examples/merge_lora/qwen3_full_sft.yaml
  - `examples/deepspeed/ds_z0_config.json` / `ds_z2_config.json`：https://github.com/hiyouga/LLaMA-Factory/blob/6f0ec85c4aca070985c00aaf9f4984f6d84bc759/examples/deepspeed/ds_z0_config.json 、https://github.com/hiyouga/LLaMA-Factory/blob/6f0ec85c4aca070985c00aaf9f4984f6d84bc759/examples/deepspeed/ds_z2_config.json
  - `examples/inference/qwen3.yaml`：https://github.com/hiyouga/LLaMA-Factory/blob/6f0ec85c4aca070985c00aaf9f4984f6d84bc759/examples/inference/qwen3.yaml
- v1 路径与中文文档：
  - `src/llamafactory/v1/launcher.py`、`v1/trainers/sft_trainer.py`、`v1/core/utils/checkpoint.py`、`v1/utils/callbacks/logging_callback.py`、`v1/plugins/model_plugins/peft.py`：
    - https://github.com/hiyouga/LLaMA-Factory/blob/6f0ec85c4aca070985c00aaf9f4984f6d84bc759/src/llamafactory/v1/launcher.py
    - https://github.com/hiyouga/LLaMA-Factory/blob/6f0ec85c4aca070985c00aaf9f4984f6d84bc759/src/llamafactory/v1/trainers/sft_trainer.py
    - https://github.com/hiyouga/LLaMA-Factory/blob/6f0ec85c4aca070985c00aaf9f4984f6d84bc759/src/llamafactory/v1/core/utils/checkpoint.py
    - https://github.com/hiyouga/LLaMA-Factory/blob/6f0ec85c4aca070985c00aaf9f4984f6d84bc759/src/llamafactory/v1/utils/callbacks/logging_callback.py
    - https://github.com/hiyouga/LLaMA-Factory/blob/6f0ec85c4aca070985c00aaf9f4984f6d84bc759/src/llamafactory/v1/plugins/model_plugins/peft.py
  - 官方文档页：
    - v1 数据准备（含 `loss_weight`、多轮展开、`eval_dataset` 未实现说明）：https://github.com/hiyouga/LLaMA-Factory/blob/6f0ec85c4aca070985c00aaf9f4984f6d84bc759/docs/zh/feature-guide/data_preparation.md
    - v1 模型保存与恢复（`resume_from_checkpoint: auto`、`save_ckpt_as_hf`）：https://github.com/hiyouga/LLaMA-Factory/blob/6f0ec85c4aca070985c00aaf9f4984f6d84bc759/docs/zh/feature-guide/model_saving.md
    - v1 模型导出（`llamafactory-cli merge`、`peft_config`）：https://github.com/hiyouga/LLaMA-Factory/blob/6f0ec85c4aca070985c00aaf9f4984f6d84bc759/docs/zh/feature-guide/model_export.md
    - v1 SFT 示例配置（`train_lora_sft.yaml`）：https://github.com/hiyouga/LLaMA-Factory/blob/6f0ec85c4aca070985c00aaf9f4984f6d84bc759/examples/v1/train_lora/train_lora_sft.yaml
    - v1 LoRA 导出配置（`export_lora.yaml`）：https://github.com/hiyouga/LLaMA-Factory/blob/6f0ec85c4aca070985c00aaf9f4984f6d84bc759/examples/v1/train_lora/export_lora.yaml
    - 英文 `docs/en/training/sft.md` 与 `docs/en/data-preparation/data-processing.md`（当前为“页面尚未提供英文版”占位）：https://github.com/hiyouga/LLaMA-Factory/blob/6f0ec85c4aca070985c00aaf9f4984f6d84bc759/docs/en/training/sft.md

### 5.2 Hugging Face Transformers 与 PEFT

- Transformers `v5.26.0`（commit `29794f6f32e02c53c7ef47e0435fe51e5dd569cb`，tag `v5.26.0`）：
  - `src/transformers/trainer.py`（checkpoint 保存/加载、RNG、数据跳过、`num_items_in_batch`、loss 聚合、token 统计）：https://github.com/huggingface/transformers/blob/29794f6f32e02c53c7ef47e0435fe51e5dd569cb/src/transformers/trainer.py
  - `src/transformers/training_args.py`（默认值与字段列表、`get_warmup_steps`、`parallel_mode`）：https://github.com/huggingface/transformers/blob/29794f6f32e02c53c7ef47e0435fe51e5dd569cb/src/transformers/training_args.py
  - `src/transformers/trainer_utils.py`（`get_last_checkpoint`、`speed_metrics`、`TrainerMemoryTracker`）：https://github.com/huggingface/transformers/blob/29794f6f32e02c53c7ef47e0435fe51e5dd569cb/src/transformers/trainer_utils.py
  - `src/transformers/trainer_pt_utils.py`（`save_metrics` 写 `<split>_results.json` 与 `all_results.json`、`save_state`）：https://github.com/huggingface/transformers/blob/29794f6f32e02c53c7ef47e0435fe51e5dd569cb/src/transformers/trainer_pt_utils.py
  - `src/transformers/trainer_callback.py`（`TrainerState` 的 `num_input_tokens_seen`、`log_history`）：https://github.com/huggingface/transformers/blob/29794f6f32e02c53c7ef47e0435fe51e5dd569cb/src/transformers/trainer_callback.py
- PEFT `v0.18.1`（commit `e3398fc05c556f64a8e8dc248628bae657107488`）：
  - `src/peft/tuners/lora/layer.py`（`scaling = alpha/r` 或 `alpha/sqrt(r)`、`lora_A` kaiming_uniform 与 `lora_B` zeros 初始化）：https://github.com/huggingface/peft/blob/e3398fc05c556f64a8e8dc248628bae657107488/src/peft/tuners/lora/layer.py

## 6. 复核命令（只读）

```bash
# 核对 LLaMA-Factory main HEAD 与 release tag（如远端后续推进，本研究引用仍为上方固定 commit）
gh api repos/hiyouga/LLaMA-Factory/commits/6f0ec85c4aca070985c00aaf9f4984f6d84bc759 --jq '{sha, date: .commit.committer.date, msg: .commit.message}'
gh api repos/hiyouga/LLaMA-Factory/git/ref/tags/v0.9.5 --jq '.object.sha'
gh api repos/hiyouga/LLaMA-Factory/releases/tags/v0.9.5 --jq '{tag_name, published_at}'

# 在线读取任意被引文件原文（不依赖本地 clone）：
gh api "repos/hiyouga/LLaMA-Factory/contents/src/llamafactory/train/sft/workflow.py?ref=6f0ec85c4aca070985c00aaf9f4984f6d84bc759" \
  -H "Accept: application/vnd.github.raw+json"
```
