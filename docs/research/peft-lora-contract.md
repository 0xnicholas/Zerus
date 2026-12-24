# PEFT LoRA 互操作格式与训练语义研究

- **对应票据**：[拆解 PEFT LoRA 的互操作格式与训练语义（Zerus #4）](https://github.com/0xnicholas/Zerus/issues/4)
- **所属地图**：[Zerus Phase 1 技术规格与决策基线（Zerus #1）](https://github.com/0xnicholas/Zerus/issues/1)
- **研究日期**：2026-12-24
- **范围**：Phase 1 新建 LoRA 训练（稠密 Qwen/Llama Decoder-only）、导出 PEFT 兼容 Adapter（`PeftModel.from_pretrained` 可直接加载与 `merge_and_unload` 合并），以及导出合并后的标准 Hugging Face Safetensors 模型目录。
- **不在范围**：DoRA、QLoRA（bitsandbytes/GPTQ 等量化基座）、加载任意已有 PEFT Adapter 继续训练（DoRA/QLoRA 字段仅在说明“必须关闭/排除的兼容项”时作为边界提及）。本研究也不依赖 Zerus 运行 Python/PyTorch 训练：Rust 侧只需读写 safetensors 与 JSON，Python 仅出现在第 8 节的外部验收脚本中。
- **研究方法与限制**：通过 `gh api` 拉取指定 commit/tag 的 Hugging Face PEFT 与 Transformers 源码和官方文档进行静态逐行核对。本机未安装 `torch`/`peft`，且直连 HTTPS 拉取 tarball 失败，因此未在本 session 内执行真实 PyTorch 前向/训练；第 8 节给出的是可直接在验收环境运行的脚本，其中涉及的数值容差均为**建议起点**，已在文中明确标出。

### 标注约定

- **【事实】**：源码或官方文档直接规定的行为，附版本/commit 与永久链接（`#Lx-Ly`）。
- **【版本差异】**：不同 PEFT/Transformers 版本之间已核实的差异；未核实具体引入 tag 的地方只写已核实的存在性区间。
- **【建议】**：基于上述事实为 Zerus Phase 1（Rust-native 训练与导出）给出的工程选择，不代表 PEFT 的强制约束。

## 1. 版本基线与结论速览

### 1.1 本研究核对的版本基线

| 组件 | 版本/Tag | Commit SHA | 日期（UTC） | 说明与来源 |
| --- | --- | --- | --- | --- |
| PEFT 当前 `main` | `1.0.0.dev0`（包版本） | `ffbece50fa9bb146853a28e92e5cc4cb9f4a31af` | 2026-12-23 | [`__version__`](https://github.com/huggingface/peft/blob/ffbece50fa9bb146853a28e92e5cc4cb9f4a31af/src/peft/__init__.py#L15)；`setup.py` 要求 `torch>=2.6.0`、`transformers>=5.6.0`（[L68-L75](https://github.com/huggingface/peft/blob/ffbece50fa9bb146853a28e92e5cc4cb9f4a31af/setup.py#L68-L75)） |
| PEFT 最新稳定发布版 | `v0.22.0`（GitHub 最新 release） | `0ea6d9656692aacf3f2e996cb156bcdfeaa63963` | 2026-11-19（发布于 2026-11-19） | [`__version__`](https://github.com/huggingface/peft/blob/0ea6d9656692aacf3f2e996cb156bcdfeaa63963/src/peft/__init__.py#L15)；`setup.py` 仍写 `torch>=1.13.0`、未限定 `transformers` 下限（[L68-L75](https://github.com/huggingface/peft/blob/0ea6d9656692aacf3f2e996cb156bcdfeaa63963/setup.py#L68-L75)） |
| Transformers 最新稳定发布版 | `v5.27.1` | `7c10499824af65dad91c0f7e0122ab6282d5994c` | 2026-12 | [`integrations/peft.py`](https://github.com/huggingface/transformers/blob/7c10499824af65dad91c0f7e0122ab6282d5994c/src/transformers/integrations/peft.py#L47) 的 `MIN_PEFT_VERSION = "0.22.0"`；`from_pretrained` 使用 `dtype` 参数（`torch_dtype` 仅为兼容保留，[L4205-L4206](https://github.com/huggingface/transformers/blob/7c10499824af65dad91c0f7e0122ab6282d5994c/src/transformers/modeling_utils.py#L4205-L4206)） |
| Transformers v4 对照版本 | `v4.57.1` | `8cb5963cc22174954e7dca2c0a3320b7dc2f4edc` | 2025 | `max_shard_size` 默认 `"5GB"`（[L3778](https://github.com/huggingface/transformers/blob/8cb5963cc22174954e7dca2c0a3320b7dc2f4edc/src/transformers/modeling_utils.py#L3778)）；原生集成最低 PEFT 版本不同（见第 7 节） |

> 说明：下文未单独标注 tag 的 PEFT 源码行号链接均指向当前 `main` 的固定 commit `ffbece50fa9bb146853a28e92e5cc4cb9f4a31af`；凡在 `v0.22.0` 与 `main` 之间有差异的点均单独用 `v0.22.0` commit 链接标出。凡未标注 tag 的 Transformers 链接均指向 `v5.27.1` commit `7c10499824af65dad91c0f7e0122ab6282d5994c`（这些模型文件与 main `46bde5f` 内容完全一致）。

### 1.2 一页速览：Zerus Phase 1 PEFT 最小契约（建议汇总）

Phase 1 导出的 Adapter 目录应满足（**【建议】**，各条对应的事实来源见后文对应章节）：

1. **目录与文件**：目录根放 `adapter_config.json` 和 `adapter_model.safetensors` 两个文件即可被加载（`README.md` 模型卡可选，不需要）；不使用非默认 adapter 子目录。
2. **`adapter_config.json`**：显式写出关键字段，核心为：
   - `"peft_type": "LORA"`、`"task_type": "CAUSAL_LM"`、`"inference_mode": true`
   - `"r": <R>`、`"lora_alpha": <ALPHA>`（**必须显式写**，不能靠默认值）
   - `"target_modules": ["q_proj", ...]`（显式字符串数组，不写 `null`）
   - `"lora_dropout": <训练值>`（纯推理无影响）、`"bias": "none"`、`"fan_in_fan_out": false`
   - `"use_rslora": false`、`"use_dora": false`、`"modules_to_save": null`、`"init_lora_weights": true`
   - 建议写 `"base_model_name_or_path"`（基座模型 ID 或路径）、`"revision": null`；`rank_pattern`/`alpha_pattern` 写 `{}` 或省略。
   - 不写 `runtime_config`；`lora_bias`、`peft_version` 建议省略（或 `lora_bias: false`），减少旧版本 warning。
3. **权重键名**：对每个被适配模块在基座 HF 模型中的模块路径 `<mod>`（例如 `model.layers.0.self_attn.q_proj`），恰好写入两个张量：
   - `base_model.model.<mod>.lora_A.weight`，形状 `[r, in_features]`（如 `[r, hidden_size]`）
   - `base_model.model.<mod>.lora_B.weight`，形状 `[out_features, r]`（注意 GQA 下 `k_proj`/`v_proj` 的 `out_features = num_key_value_heads * head_dim`，不一定等于 `hidden_size`）
   - 键中**不含** adapter 名段 `.default`，也不含 `base_layer` 段；张量保存的是**未乘 scaling 的原始 A、B 因子**（PEFT 在前向和合并时自行乘 `lora_alpha / r`）。
4. **权重格式**：标准 safetensors 单文件，`metadata = {"format": "pt"}`，张量连续且无共享内存别名；dtype 建议 `F32`（`BF16`/`FP16` 也可被 PEFT 加载，PEFT 默认在加载时把 FP16/BF16 提升到 F32）。
5. **合并后模型目录**：标准 HF Safetensors（`model.safetensors` 或分片 + `model.safetensors.index.json`）、干净的基座 `config.json`（无 `peft_type` 等字段）、`generation_config.json`（若基座有）和 tokenizer 文件；键名为标准 HF 命名（如 `model.layers.0.self_attn.q_proj.weight`），无任何 `.lora_` 键。
6. **验收闭环**：同时验证两条链——(a) `Zerus adapter 目录` → PEFT `PeftModel.from_pretrained` 前向 + `merge_and_unload`；(b) `Zerus 合并目录` → HF `AutoModelForCausalLM.from_pretrained`，且两者 logits 在容差内一致（脚本见第 8 节）。

---

## 2. Adapter 目录与文件契约

### 2.1 必需文件与可选文件

- **【事实】** 官方文档明确写出：把外部格式转换为 PEFT 格式时，“require both the `adapter_model.safetensors` (or `adapter_model.bin`) file and the `adapter_config.json` file”。见 [`docs/source/developer_guides/checkpoint.md` L74-L77](https://github.com/huggingface/peft/blob/ffbece50fa9bb146853a28e92e5cc4cb9f4a31af/docs/source/developer_guides/checkpoint.md#L74-L77)。
- **【事实】** `PeftModel.save_pretrained` 默认 `safe_serialization: bool = True`，用 `safetensors.torch.save_file` 写 `adapter_model.safetensors`，并带 `metadata={"format": "pt"}`（`src/peft/utils/constants.py` 中 `SAFETENSORS_WEIGHTS_NAME = "adapter_model.safetensors"`：[L386](https://github.com/huggingface/peft/blob/ffbece50fa9bb146853a28e92e5cc4cb9f4a31af/src/peft/utils/constants.py#L386)；保存代码 [`peft_model.py` L284-L287、L406-L410](https://github.com/huggingface/peft/blob/ffbece50fa9bb146853a28e92e5cc4cb9f4a31af/src/peft/peft_model.py#L284-L410)）。
- **【事实】** 非默认 adapter 名的目录布局不同：当 adapter 名不等于 `"default"` 时，PEFT 把该 adapter 的配置和权重写到 `save_directory/<adapter_name>/` 子目录，只有 `"default"` 直接放在 `save_directory` 根下（[`peft_model.py` L360-L362](https://github.com/huggingface/peft/blob/ffbece50fa9bb146853a28e92e5cc4cb9f4a31af/src/peft/peft_model.py#L360-L362)；`checkpoint.md` 也专门提示了这一点：[L139-L140](https://github.com/huggingface/peft/blob/ffbece50fa9bb146853a28e92e5cc4cb9f4a31af/docs/source/developer_guides/checkpoint.md#L139-L140)）。加载方可以通过 `subfolder` 指定子目录，但直接 `PeftModel.from_pretrained(base, dir)` 默认找 `dir` 根目录。
- **【事实】** `README.md` 模型卡：PEFT 保存时会在目录根部调用 `create_or_update_model_card`（[`peft_model.py` L347-L350](https://github.com/huggingface/peft/blob/ffbece50fa9bb146853a28e92e5cc4cb9f4a31af/src/peft/peft_model.py#L347-L350)），但官方文档明确说明 `README.md` “is not needed to load the model”（[`checkpoint.md` L70-L72](https://github.com/huggingface/peft/blob/ffbece50fa9bb146853a28e92e5cc4cb9f4a31af/docs/source/developer_guides/checkpoint.md#L70-L72)）。
- **【事实】** 加载文件优先级（`load_peft_weights`）：本地路径下若 `adapter_model.safetensors` 存在就用它，否则用 `adapter_model.bin`；远程 Hub 上则先查 `adapter_model.safetensors` 是否存在，存在则优先下载，否则回退 `adapter_model.bin`（[`save_and_load.py` L781-L833](https://github.com/huggingface/peft/blob/ffbece50fa9bb146853a28e92e5cc4cb9f4a31af/src/peft/utils/save_and_load.py#L781-L833)）。
- **【事实】** `adapter_model.bin` 走 pickle，加载时用 `torch.load(filename, map_location=..., weights_only=True)`；safetensors 用 `safetensors.torch.load_file` 直接读张量，不依赖 pickle（[`save_and_load.py` L835-L853](https://github.com/huggingface/peft/blob/ffbece50fa9bb146853a28e92e5cc4cb9f4a31af/src/peft/utils/save_and_load.py#L835-L853)）。
- **【事实】** PEFT 自带的 `load_peft_weights` 不检查 safetensors 的 metadata（[`save_and_load.py` L835-L851](https://github.com/huggingface/peft/blob/ffbece50fa9bb146853a28e92e5cc4cb9f4a31af/src/peft/utils/save_and_load.py#L835-L851)），Transformers 原生 `load_adapter` 的候选文件名也固定按 `["adapter_model.safetensors", "adapter_model.bin"]` 查找（[`integrations/peft.py` L262-L288](https://github.com/huggingface/transformers/blob/7c10499824af65dad91c0f7e0122ab6282d5994c/src/transformers/integrations/peft.py#L262-L288)）。
- **【建议】** Phase 1 只导出根目录下的 `adapter_config.json` + `adapter_model.safetensors`（`safe_open`/Rust `safetensors` crate 均可读），写入 `metadata={"format": "pt"}` 以对齐 PEFT 原生 `save_pretrained` 产物；不生成 `adapter_model.bin`（避免 pickle 与二进制不可 diff 的问题）。建议 adapter 目录同时放一份 Zerus 自己的训练元数据文件（例如 `zerus_train_meta.json`）时放在别处或确认 PEFT 忽略它——已核对 `PeftConfig.from_pretrained` 和 `load_peft_weights` 只按固定文件名读文件，目录里多出其他文件不影响加载，但不要把 Zerus 内部训练 state_dict 命名为 `adapter_model.safetensors`。

---

## 3. `adapter_config.json` 字段契约

### 3.1 加载与反序列化机制（决定字段能不能省、写错会怎样）

- **【事实】** `PeftModel.from_pretrained` 先读取配置：调用 `PeftConfig._get_peft_type(model_id)` 读 `adapter_config.json` 里的 `"peft_type"` 字段值，再去 `PEFT_TYPE_TO_CONFIG_MAPPING[peft_type]` 找对应配置类（`LORA` → `LoraConfig`），最后调用该类的 `.from_pretrained(...)`（[`peft_model.py` L541-L553](https://github.com/huggingface/peft/blob/ffbece50fa9bb146853a28e92e5cc4cb9f4a31af/src/peft/peft_model.py#L541-L553)）。
  - **推论（【事实】）**：JSON 里的 `"peft_type"` 必须在 `PEFT_TYPE_TO_CONFIG_MAPPING` 中且为 `"LORA"`；它决定了在 `LoraConfig(**kwargs)` 实例化之前用哪个配置类。尽管 `LoraConfig.__post_init__` 里也有 `self.peft_type = PeftType.LORA`（[`lora/config.py` L1296-L1297](https://github.com/huggingface/peft/blob/ffbece50fa9bb146853a28e92e5cc4cb9f4a31af/src/peft/tuners/lora/config.py#L1296-L1297)），那发生在类已经选好之后，写错 `"peft_type"` 会走错整个 tuners 分支。
- **【事实】** `PeftConfigMixin.from_peft_type` 对未知字段有容错：先用 `config_cls(**kwargs)` 实例化；若抛出的 `TypeError` 文本含 `"got an unexpected keyword argument"`，会删掉 `__init__` 签名之外的 kwargs 重试，并打印 warning。`MIN_EXPECTED_CONFIG_KEYS = {"peft_type"}`（[`src/peft/config.py` L33-L55、L195-L257](https://github.com/huggingface/peft/blob/ffbece50fa9bb146853a28e92e5cc4cb9f4a31af/src/peft/config.py#L33-L257)）。
  - 后果：高版本 PEFT 写出的新字段，在低版本 PEFT 上通常表现为“warning 后被静默丢弃”，**而不是报错**。如果该字段改变数学语义（典型如 `use_rslora=True` 在 PEFT < 0.8.0 被丢弃后 scaling 从 `alpha/sqrt(r)` 变成 `alpha/r`），就会出现**静默算错**。
- **【事实】** `from_json_file` 会检查 `runtime_config`：若 JSON 里含 `runtime_config`，会 `warnings.warn("The configuration file contains a runtime_config key. This is ignored...")` 并删除它（[`config.py` L319-L325](https://github.com/huggingface/peft/blob/ffbece50fa9bb146853a28e92e5cc4cb9f4a31af/src/peft/config.py#L319-L325)）；同时 `LoraConfig.to_dict()` 在保存时也主动 `pop("runtime_config")`（[`lora/config.py` L1287-L1293](https://github.com/huggingface/peft/blob/ffbece50fa9bb146853a28e92e5cc4cb9f4a31af/src/peft/tuners/lora/config.py#L1287-L1293)）。因此 **`adapter_config.json` 不应包含 `runtime_config`**。
- **【事实】** 保存 JSON 时的序列化规则（`PeftConfigMixin.save_pretrained`）：
  - 调 `to_dict()`（`asdict`）；顶层值为 `set` 的字段转成 `list`（`target_modules` 就属于此类，因为 `LoraConfig.__post_init__` 把 list 转成了 `set`，见 [`lora/config.py` L1307-L1309](https://github.com/huggingface/peft/blob/ffbece50fa9bb146853a28e92e5cc4cb9f4a31af/src/peft/tuners/lora/config.py#L1307-L1309)）；
  - 写 UTF-8 JSON，`indent=2`，dict 键按字母排序，但 `rank_pattern`、`alpha_pattern`（及 `paca_indices_pattern`）内部的键顺序被刻意保留——因为多个 pattern 匹配同一个模块时**第一个匹配的键生效**（[`config.py` L36-L69、L160-L192](https://github.com/huggingface/peft/blob/ffbece50fa9bb146853a28e92e5cc4cb9f4a31af/src/peft/config.py#L36-L192)）。
- **【事实】** 官方文档 `checkpoint.md` 给出的“最小配置”示例只有：
  ```json
  { "target_modules": ["query", "value"], "peft_type": "LORA" }
  ```
  文档紧接着建议尽量多写 `r`、`base_model_name_or_path` 等（[`checkpoint.md` L189-L200](https://github.com/huggingface/peft/blob/ffbece50fa9bb146853a28e92e5cc4cb9f4a31af/docs/source/developer_guides/checkpoint.md#L189-L200)）。
  - **【建议】不要照搬这个两字段最小示例**。源码里 `LoraConfig` 的默认值是 `r=8`（[`lora/config.py` L885](https://github.com/huggingface/peft/blob/ffbece50fa9bb146853a28e92e5cc4cb9f4a31af/src/peft/tuners/lora/config.py#L885)）和 `lora_alpha=8`（[`L905`](https://github.com/huggingface/peft/blob/ffbece50fa9bb146853a28e92e5cc4cb9f4a31af/src/peft/tuners/lora/config.py#L905)）。如果实际训练 `r=16, alpha=32`，照抄最小示例会导致：`r` 不符 → `lora_A` 形状 `(8, in)` 与文件 `(16, in)` 不匹配而抛 shape 错误；即使 `r` 恰好是 8，`lora_alpha` 写错（如默认 8 而实际 32）**不会触发任何形状检查，只会静默把更新缩小 4 倍**。此外省略 `task_type` 会让 `PeftModel.from_pretrained` 回退到通用基类 `PeftModel` 而非 `PeftModelForCausalLM`（见 3.3）。

### 3.2 字段逐项说明与 Phase 1 建议取值

| 字段 | PEFT 默认值 / 来源 | 类型与合法取值 | 对加载、前向与合并的作用（事实） | Zerus Phase 1 建议（【建议】） |
| --- | --- | --- | --- | --- |
| `peft_type` | `None`（`PeftConfig`） | `"LORA"` | 决定 `PEFT_TYPE_TO_CONFIG_MAPPING` 选中的配置类；也是 `MIN_EXPECTED_CONFIG_KEYS` 唯一要求的键（[`config.py` L34](https://github.com/huggingface/peft/blob/ffbece50fa9bb146853a28e92e5cc4cb9f4a31af/src/peft/config.py#L34)、[`config.py` L224-L226](https://github.com/huggingface/peft/blob/ffbece50fa9bb146853a28e92e5cc4cb9f4a31af/src/peft/config.py#L224-L226)） | 必填 `"LORA"` |
| `task_type` | `None`（[`config.py` L407](https://github.com/huggingface/peft/blob/ffbece50fa9bb146853a28e92e5cc4cb9f4a31af/src/peft/config.py#L407)） | `"CAUSAL_LM"`、`"SEQ_CLS"` 等（须为 `TaskType` 枚举值，否则 `__post_init__` 报错，[`config.py` L115-L120](https://github.com/huggingface/peft/blob/ffbece50fa9bb146853a28e92e5cc4cb9f4a31af/src/peft/config.py#L115-L120)） | 非空且映射到 `MODEL_TYPE_TO_PEFT_MODEL_MAPPING` 时，`PeftModel.from_pretrained` 实例化子类（`"CAUSAL_LM"` → `PeftModelForCausalLM`）；为 `None` 时实例化通用基类 `PeftModel`（[`peft_model.py` L643-L658](https://github.com/huggingface/peft/blob/ffbece50fa9bb146853a28e92e5cc4cb9f4a31af/src/peft/peft_model.py#L643-L658)）。`AutoPeftModelForCausalLM` 还要求 `task_type` 匹配，或在 `task_type=None` 时依赖 `auto_mapping` 否则直接报错（[`auto.py` L128-L155](https://github.com/huggingface/peft/blob/ffbece50fa9bb146853a28e92e5cc4cb9f4a31af/src/peft/auto.py#L128-L155)） | 必填 `"CAUSAL_LM"` |
| `inference_mode` | `False`（[`config.py` L408](https://github.com/huggingface/peft/blob/ffbece50fa9bb146853a28e92e5cc4cb9f4a31af/src/peft/config.py#L408)） | bool | PEFT 自己的 `save_pretrained` 落盘前临时把它设成 `True` 保存（再恢复原值），见 [`peft_model.py` L461-L466](https://github.com/huggingface/peft/blob/ffbece50fa9bb146853a28e92e5cc4cb9f4a31af/src/peft/peft_model.py#L461-L466)。加载时会被 `config.inference_mode = not is_trainable` 覆盖（[`peft_model.py` L617](https://github.com/huggingface/peft/blob/ffbece50fa9bb146853a28e92e5cc4cb9f4a31af/src/peft/peft_model.py#L617)）；`inference_mode=True` 决定激活 adapter 是否冻结 `requires_grad=False`（[`tuners_utils.py` L2193-L2205](https://github.com/huggingface/peft/blob/ffbece50fa9bb146853a28e92e5cc4cb9f4a31af/src/peft/tuners/tuners_utils.py#L2193-L2205)） | 写 `true`（与 PEFT 落盘习惯一致；`from_pretrained` 默认 `is_trainable=False` 本来就推理冻结） |
| `r` | `8`（[`lora/config.py` L885](https://github.com/huggingface/peft/blob/ffbece50fa9bb146853a28e92e5cc4cb9f4a31af/src/peft/tuners/lora/config.py#L885)） | int，须 `>0`（`update_layer` 检查 `r <= 0` 报错，[`lora/layer.py` L252-L253](https://github.com/huggingface/peft/blob/ffbece50fa9bb146853a28e92e5cc4cb9f4a31af/src/peft/tuners/lora/layer.py#L252-L253)） | 决定 `lora_A`/`lora_B` 的 rank 维度：`lora_A` 为 `(r, in_features)`，`lora_B` 为 `(out_features, r)`（[`lora/layer.py` L275-L277](https://github.com/huggingface/peft/blob/ffbece50fa9bb146853a28e92e5cc4cb9f4a31af/src/peft/tuners/lora/layer.py#L275-L277)），同时进入 scaling `alpha/r` | **必填实际 rank** |
| `lora_alpha` | `8`（[`lora/config.py` L905](https://github.com/huggingface/peft/blob/ffbece50fa9bb146853a28e92e5cc4cb9f4a31af/src/peft/tuners/lora/config.py#L905)） | int（源码类型注解为 `int`，docstring 提醒传 float 虽常可用但违反类型签名、可能被生态工具拒绝，[L705-L708](https://github.com/huggingface/peft/blob/ffbece50fa9bb146853a28e92e5cc4cb9f4a31af/src/peft/tuners/lora/config.py#L705-L708)） | 进入 `scaling = lora_alpha / r`（`use_rslora=False`）；不影响张量形状，写错**只改缩放、不报 shape 错**（[`lora/layer.py` L291-L294](https://github.com/huggingface/peft/blob/ffbece50fa9bb146853a28e92e5cc4cb9f4a31af/src/peft/tuners/lora/layer.py#L291-L294)） | **必填实际 alpha（整数）** |
| `lora_dropout` | `0.0`（[`lora/config.py` L906](https://github.com/huggingface/peft/blob/ffbece50fa9bb146853a28e92e5cc4cb9f4a31af/src/peft/tuners/lora/config.py#L906)） | float（0~1 概率） | `lora_dropout > 0` 时创建 `nn.Dropout(p=...)`，否则 `nn.Identity`（[`lora/layer.py` L268-L271](https://github.com/huggingface/peft/blob/ffbece50fa9bb146853a28e92e5cc4cb9f4a31af/src/peft/tuners/lora/layer.py#L268-L271)）；只作用在前向输入 `x` 上、不含可学习参数，不写进权重文件；`eval()` 与 merge 时不起作用 | 写训练时的真实值（如 `0.0` 或 `0.05`），保留审计信息 |
| `bias` | `"none"`（[`lora/config.py` L911-L913](https://github.com/huggingface/peft/blob/ffbece50fa9bb146853a28e92e5cc4cb9f4a31af/src/peft/tuners/lora/config.py#L911-L913)） | `"none"`、`"all"`、`"lora_only"` | 控制基座 bias 是否可训练及是否写入 adapter 文件；`"none"` 时只保存 LoRA 因子（[`tuners_utils.py` L1658-L1681](https://github.com/huggingface/peft/blob/ffbece50fa9bb146853a28e92e5cc4cb9f4a31af/src/peft/tuners/tuners_utils.py#L1658-L1681)）。非 `"none"` 时即使 `disable_adapter()` 结果也不等于原始基座（[`lora/config.py` L714-L717](https://github.com/huggingface/peft/blob/ffbece50fa9bb146853a28e92e5cc4cb9f4a31af/src/peft/tuners/lora/config.py#L714-L717)） | 写 `"none"` |
| `fan_in_fan_out` | `False`（[`lora/config.py` L907-L910](https://github.com/huggingface/peft/blob/ffbece50fa9bb146853a28e92e5cc4cb9f4a31af/src/peft/tuners/lora/config.py#L907-L910)） | bool | `True` 时 `get_delta_weight` 把 `B @ A` 转置（`transpose(weight, fan_in_fan_out)`，`other.py` [L1375-L1381](https://github.com/huggingface/peft/blob/ffbece50fa9bb146853a28e92e5cc4cb9f4a31af/src/peft/utils/other.py#L1375-L1381)），用于 GPT-2 `Conv1D` 的 `(fan_in, fan_out)` 存储；Qwen/Llama 的 `nn.Linear.weight` 是 `(out_features, in_features)`，不需要转置 | 写 `false` |
| `target_modules` | `None`（[`lora/config.py` L886-L900](https://github.com/huggingface/peft/blob/ffbece50fa9bb146853a28e92e5cc4cb9f4a31af/src/peft/tuners/lora/config.py#L886-L900)） | `list[str]`、`str`（正则或 `"all-linear"`）或 `None` | 决定往基座哪些模块注入 LoRA；`None` 时按 `model_type` 查 PEFT 默认表（Llama/Qwen2/Qwen3 都是 `["q_proj","v_proj"]`），查不到报错（[`lora/model.py` L840-L850](https://github.com/huggingface/peft/blob/ffbece50fa9bb146853a28e92e5cc4cb9f4a31af/src/peft/tuners/lora/model.py#L840-L850)） | **必填显式字符串数组**（如 `["q_proj","k_proj","v_proj","o_proj"]` 或训练实际模块后缀集合） |
| `use_rslora` | `False`（[`lora/config.py` L914-L924](https://github.com/huggingface/peft/blob/ffbece50fa9bb146853a28e92e5cc4cb9f4a31af/src/peft/tuners/lora/config.py#L914-L924)） | bool | `True` 用 `alpha / sqrt(r)`，否则 `alpha / r`（[`lora/layer.py` L291-L294](https://github.com/huggingface/peft/blob/ffbece50fa9bb146853a28e92e5cc4cb9f4a31af/src/peft/tuners/lora/layer.py#L291-L294)） | 写 `false`（普通 LoRA；Phase 1 不引入 RS-LoRA） |
| `modules_to_save` | `None`（[`lora/config.py` L925-L932](https://github.com/huggingface/peft/blob/ffbece50fa9bb146853a28e92e5cc4cb9f4a31af/src/peft/tuners/lora/config.py#L925-L932)） | `list[str]` 或 `null` | 非空时把指定模块整份参数（如 `lm_head` 权重）以 `<模块路径>.<参数>` 形式存进同一个 `adapter_model.safetensors`（见 4.4），加载和合并时由 `ModulesToSaveWrapper` 处理（[`save_and_load.py` L302-L314、L659-L673](https://github.com/huggingface/peft/blob/ffbece50fa9bb146853a28e92e5cc4cb9f4a31af/src/peft/utils/save_and_load.py#L302-L314)） | 写 `null`（纯 LoRA） |
| `init_lora_weights` | `True`（[`lora/config.py` L933-L983](https://github.com/huggingface/peft/blob/ffbece50fa9bb146853a28e92e5cc4cb9f4a31af/src/peft/tuners/lora/config.py#L933-L983)） | `bool` 或字符串（`"gaussian"`、`"pissa"`、`"olora"`、`"eva"` 等） | 普通 `True`/`"gaussian"`/`False` 只影响**加载权重之前**的初始化（随后 `load_state_dict` 覆盖 A、B），所以加载已有 adapter 后其值本身不影响输出；**但** `"pissa"`/`"olora"`/`"corda"`/`"lora_ga"` 等会在初始化时**修改基座权重本身**（见 6.1） | 写 `true`，严禁写会改基座的变体字符串 |
| `use_dora` | `False`（[`lora/config.py` L1107-L1119](https://github.com/huggingface/peft/blob/ffbece50fa9bb146853a28e92e5cc4cb9f4a31af/src/peft/tuners/lora/config.py#L1107-L1119)） | bool | `True` 启用 DoRA（额外 magnitude 向量，checkpoint 键后缀 `lora_magnitude_vector`） | 写 `false`（也可省略） |
| `lora_bias` | `False`（[`lora/config.py` L1217-L1226](https://github.com/huggingface/peft/blob/ffbece50fa9bb146853a28e92e5cc4cb9f4a31af/src/peft/tuners/lora/config.py#L1217-L1226)） | bool（PEFT `v0.14.0` 起引入） | `True` 时 `lora_B` 自带可训练 bias 并另存 `...lora_B.bias` 张量，合并到基座 bias；基座无 bias 的层无法合并（[`lora/layer.py` L255-L260、L1166-L1170](https://github.com/huggingface/peft/blob/ffbece50fa9bb146853a28e92e5cc4cb9f4a31af/src/peft/tuners/lora/layer.py#L255-L260)） | 建议省略；若写则必须 `false` |
| `rank_pattern` / `alpha_pattern` | `{}`（[`lora/config.py` L999-L1016](https://github.com/huggingface/peft/blob/ffbece50fa9bb146853a28e92e5cc4cb9f4a31af/src/peft/tuners/lora/config.py#L999-L1016)） | `dict`（正则/模块键后缀 → 该层的 r 或 alpha） | 对特定模块覆盖 `r` 或 `alpha`（[`lora/model.py` L442-L445](https://github.com/huggingface/peft/blob/ffbece50fa9bb146853a28e92e5cc4cb9f4a31af/src/peft/tuners/lora/model.py#L442-L445)）；一旦用了非空 `rank_pattern`，不同层的 `lora_A` 第一维可能各不相同 | 写 `{}`（Phase 1 统一 rank/alpha） |
| `layers_to_transform` / `layers_pattern` | `None` / `None` | list[int]、int、str 或 `null` | `layers_to_transform` 只在 `target_modules` 是 list 时生效；当 `target_modules` 是 `str`（含正则或 `"all-linear"`）时同时设 `layers_to_transform` 或 `layers_pattern` 会直接抛 `ValueError`（[`config.py` L122-L127](https://github.com/huggingface/peft/blob/ffbece50fa9bb146853a28e92e5cc4cb9f4a31af/src/peft/config.py#L122-L127)、[`lora/config.py` L1335-L1341](https://github.com/huggingface/peft/blob/ffbece50fa9bb146853a28e92e5cc4cb9f4a31af/src/peft/tuners/lora/config.py#L1335-L1341)） | 省略或写 `null` |
| `exclude_modules` | `None` | list[str]、str 或 `null` | 优先于 `target_modules` 排除模块（[`tuners_utils.py` L2566-L2573](https://github.com/huggingface/peft/blob/ffbece50fa9bb146853a28e92e5cc4cb9f4a31af/src/peft/tuners/tuners_utils.py#L2566-L2573)） | 省略或写 `null`（若训练用了则如实写） |
| `target_parameters` | `None`（[`lora/config.py` L1227-L1244](https://github.com/huggingface/peft/blob/ffbece50fa9bb146853a28e92e5cc4cb9f4a31af/src/peft/tuners/lora/config.py#L1227-L1244)） | list[str] 或 `null` | 直接对 `nn.Parameter`（如 MoE 专家矩阵参数）做 LoRA，而非模块；与稠密 Qwen/Llama `nn.Linear` 路径不同 | 省略或写 `null` |
| `loftq_config` | `{}`（[`lora/config.py` L1057-L1059](https://github.com/huggingface/peft/blob/ffbece50fa9bb146853a28e92e5cc4cb9f4a31af/src/peft/tuners/lora/config.py#L1057-L1059)） | dict | 非空但 `init_lora_weights != "loftq"` 时会被重置为 `{}` 并 warning（[`lora/config.py` L1355-L1357](https://github.com/huggingface/peft/blob/ffbece50fa9bb146853a28e92e5cc4cb9f4a31af/src/peft/tuners/lora/config.py#L1355-L1357)） | 写 `{}` 或省略 |
| `base_model_name_or_path` | `None`（[`config.py` L402](https://github.com/huggingface/peft/blob/ffbece50fa9bb146853a28e92e5cc4cb9f4a31af/src/peft/config.py#L402)） | str 或 `null` | PEFT 保存时会自动填入基座 `name_or_path`（若原本为空，[`peft_model.py` L426-L431](https://github.com/huggingface/peft/blob/ffbece50fa9bb146853a28e92e5cc4cb9f4a31af/src/peft/peft_model.py#L426-L431)）。`AutoPeftModelForCausalLM.from_pretrained(adapter_dir)` 用它去 `from_pretrained` 拉基座模型（[`auto.py` L120-L121、L157-L159](https://github.com/huggingface/peft/blob/ffbece50fa9bb146853a28e92e5cc4cb9f4a31af/src/peft/auto.py#L120-L159)）；手动 `PeftModel.from_pretrained(model, adapter_dir)` 不校验传入 `model` 与它是否一致 | 建议写基座 Hub repo id（如 `"Qwen/Qwen2.5-7B-Instruct"`）或验收环境可访问的基座路径；避免写只对单机有效的临时绝对路径 |
| `revision` | `None`（[`config.py` L405](https://github.com/huggingface/peft/blob/ffbece50fa9bb146853a28e92e5cc4cb9f4a31af/src/peft/config.py#L405)） | str 或 `null` | `AutoPeftModel` 拉基座时传给 `from_pretrained`（[`auto.py` L158](https://github.com/huggingface/peft/blob/ffbece50fa9bb146853a28e92e5cc4cb9f4a31af/src/peft/auto.py#L158)） | 若基座按 revision 固定则写 commit hash，否则 `null` |
| `peft_version` | `None`（[`config.py` L113](https://github.com/huggingface/peft/blob/ffbece50fa9bb146853a28e92e5cc4cb9f4a31af/src/peft/config.py#L113)） | str | `v0.18.0` 起自动写入当前 PEFT 版本；JSON 缺失时加载会把它设为当前 PEFT 版本并记私有属性 `_peft_version_missing = True`（不写入下一次保存的 JSON，[`config.py` L129-L152、L298-L302](https://github.com/huggingface/peft/blob/ffbece50fa9bb146853a28e92e5cc4cb9f4a31af/src/peft/config.py#L129-L152)）。LoRA 里唯一读它做行为调整的地方是 `nn.MultiheadAttention` 的 `out_proj` 兼容修正（[`lora/model.py` L1389-L1416](https://github.com/huggingface/peft/blob/ffbece50fa9bb146853a28e92e5cc4cb9f4a31af/src/peft/tuners/lora/model.py#L1389-L1416)），与普通 `nn.Linear` 无关 | 建议省略（让加载端自填）；若要写就写真实 PEFT 发布版本如 `"0.22.0"`，不要伪造 `"0.x"` 或写 `"1.0.0.dev0@UNKNOWN"` 以外的假值 |
| `auto_mapping` | `None`（[`config.py` L110](https://github.com/huggingface/peft/blob/ffbece50fa9bb146853a28e92e5cc4cb9f4a31af/src/peft/config.py#L110)） | dict 或 `null` | 仅当 `task_type is None` 时由 PEFT `save_pretrained` 自动生成 `{base_model_class, parent_library}`，供 `AutoPeftModel` 推断基座类（[`peft_model.py` L432-L444、L464](https://github.com/huggingface/peft/blob/ffbece50fa9bb146853a28e92e5cc4cb9f4a31af/src/peft/peft_model.py#L432-L444)、[`auto.py` L136-L146](https://github.com/huggingface/peft/blob/ffbece50fa9bb146853a28e92e5cc4cb9f4a31af/src/peft/auto.py#L136-L146)）；`task_type="CAUSAL_LM"` 时不需要 | 省略（`task_type` 已写 `"CAUSAL_LM"`） |

### 3.3 推荐的完整 `adapter_config.json` 示例（【建议】）

以稠密 Qwen2/Llama 上训练 `r=16, lora_alpha=32`、适配 4 个注意力投影、dropout `0.05` 为例，写出下面这份配置即可被 PEFT `v0.8.0` 到当前 `main`（`1.0.0.dev0`）加载（其中 `lora_bias`、`peft_version` 均省略，规避了只在较新版本才存在的字段）：

```json
{
  "alpha_pattern": {},
  "base_model_name_or_path": "Qwen/Qwen2.5-7B-Instruct",
  "bias": "none",
  "fan_in_fan_out": false,
  "inference_mode": true,
  "init_lora_weights": true,
  "layers_pattern": null,
  "layers_to_transform": null,
  "loftq_config": {},
  "lora_alpha": 32,
  "lora_dropout": 0.05,
  "megatron_config": null,
  "megatron_core": "megatron.core",
  "modules_to_save": null,
  "peft_type": "LORA",
  "r": 16,
  "rank_pattern": {},
  "revision": null,
  "target_modules": [
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj"
  ],
  "task_type": "CAUSAL_LM",
  "use_dora": false,
  "use_rslora": false
}
```

**【建议】** 也可以进一步精简到核心 12 个字段（`peft_type`、`task_type`、`inference_mode`、`r`、`lora_alpha`、`lora_dropout`、`bias`、`fan_in_fan_out`、`target_modules`、`use_rslora`、`modules_to_save`、`init_lora_weights`，加 `base_model_name_or_path`），其余字段在 PEFT 里的默认值与之完全一致（`rank_pattern={}`、`alpha_pattern={}`、`layers_*`/`layers_pattern=None`、`loftq_config={}`、`use_dora=False`）。上面写全的版本更接近 PEFT 原生 `save_pretrained` 落盘的结构（例如默认 LoRA BERT 示例见 [`checkpoint.md` L154-L187](https://github.com/huggingface/peft/blob/ffbece50fa9bb146853a28e92e5cc4cb9f4a31af/docs/source/developer_guides/checkpoint.md#L154-L187)），方便直接对照调试。

---

## 4. 权重文件与参数命名、形状和 dtype

### 4.1 键名推导规则（含为什么 Llama/Qwen2 有两个 `model.`）

- **【事实】** PEFT 内存中的模块层级是：`PeftModel.base_model` = `LoraModel`（`BaseTuner.model` 指向传入的原始基座 HF 模型，`tuners_utils.py` [L332](https://github.com/huggingface/peft/blob/ffbece50fa9bb146853a28e92e5cc4cb9f4a31af/src/peft/tuners/tuners_utils.py#L332)），而原始基座 `Qwen2ForCausalLM` / `LlamaForCausalLM` 内部的 `LlamaModel` / `Qwen2Model` 子模块属性名恰好也叫 `model`（`Qwen2ForCausalLM.model`：[`modeling_qwen2.py` L408](https://github.com/huggingface/transformers/blob/7c10499824af65dad91c0f7e0122ab6282d5994c/src/transformers/models/qwen2/modeling_qwen2.py#L408)；`LlamaForCausalLM.model`：[`modeling_llama.py` L420](https://github.com/huggingface/transformers/blob/7c10499824af65dad91c0f7e0122ab6282d5994c/src/transformers/models/llama/modeling_llama.py#L420)）。所以在 `PeftModel.state_dict()` 里，基座各层 `nn.Linear` 的外层路径是 `base_model.model.model.layers...`。
- **【事实】** LoRA 因子存放在以 adapter 名为 key 的 `ModuleDict` 中：`self.lora_A[adapter_name] = nn.Linear(self.in_features, r, bias=False)`，`self.lora_B[adapter_name] = nn.Linear(r, self.out_features, bias=lora_bias)`（[`lora/layer.py` L276-L277](https://github.com/huggingface/peft/blob/ffbece50fa9bb146853a28e92e5cc4cb9f4a31af/src/peft/tuners/lora/layer.py#L276-L277)）。因此内存中完整参数名是：
  `base_model.model.model.layers.0.self_attn.q_proj.lora_A.default.weight`
- **【事实】** 保存时 `get_peft_model_state_dict` 会移除 adapter 名段（`tuner_cls._remove_adapter_name_from_key`，[`save_and_load.py` L402-L405](https://github.com/huggingface/peft/blob/ffbece50fa9bb146853a28e92e5cc4cb9f4a31af/src/peft/utils/save_and_load.py#L402-L405)；docstring 明确举例 `'model.q_proj.lora_A.default.weight' -> 'model.q_proj.lora_A.weight'`，[L219-L222](https://github.com/huggingface/peft/blob/ffbece50fa9bb146853a28e92e5cc4cb9f4a31af/src/peft/utils/save_and_load.py#L219-L222)）。具体去名函数 `_remove_adapter_name_from_state_dict_key` 只删 `lora_A` 后面的那一段 `.<adapter_name>`，最后保留 `.weight` 后缀（[`tuners_utils.py` L1812-L1830](https://github.com/huggingface/peft/blob/ffbece50fa9bb146853a28e92e5cc4cb9f4a31af/src/peft/tuners/tuners_utils.py#L1812-L1830)）。
- **【事实】** 官方 `checkpoint.md` 明确要求转换格式时保留 `base_model.model.` 前缀（“When converting to the PEFT format, it is required to add these prefixes”，[`checkpoint.md` L130](https://github.com/huggingface/peft/blob/ffbece50fa9bb146853a28e92e5cc4cb9f4a31af/docs/source/developer_guides/checkpoint.md#L130)）。加载端 `_remap_adapter_state_dict_for_load` 按内存中带 adapter 名的 `model_key` 生成反向表 `checkpoint_key -> model_key`，并兼容无 `base_model.model.` 前缀键的映射（[`tuners_utils.py` L1701-L1734](https://github.com/huggingface/peft/blob/ffbece50fa9bb146853a28e92e5cc4cb9f4a31af/src/peft/tuners/tuners_utils.py#L1701-L1734)），随后用 `model.load_state_dict(..., strict=False)` 灌入（[`save_and_load.py` L724](https://github.com/huggingface/peft/blob/ffbece50fa9bb146853a28e92e5cc4cb9f4a31af/src/peft/utils/save_and_load.py#L724)）。
  - **注意一个陷阱（【事实】）**：虽然加载端写了无 `base_model.model.` 前缀时的兼容分支，但那是在 `checkpoint_key`（本身仍以 `base_model.model.` 开头）找不到映射后走的 `.get(k, k)` 原样透传（[`tuners_utils.py` L1734](https://github.com/huggingface/peft/blob/ffbece50fa9bb146853a28e92e5cc4cb9f4a31af/src/peft/tuners/tuners_utils.py#L1734)）。对 `PeftModel` 包装模型，透传后的裸键 `model.layers.0...` 在模型 state_dict 里并不存在（模型真实键是 `base_model.model.model.layers...`），因此会落入 `unexpected_keys` 而全部 missing！Transformers 原生集成（`inject_adapter_in_model` 路径）确实会在加载转换时把 `base_model.model.` 去掉，但 PEFT `PeftModel.from_pretrained` 路径必须使用带 `base_model.model.` 前缀的标准键。**结论：Phase 1 一律写带 `base_model.model.` 前缀的标准键。**
- **【建议】键名生成公式**（不要死记“双 `model`”，而是从基座模块相对名推导）：
  - 令 `<rel>` 为被适配 `nn.Linear` 在原始 HF 基座模型（如 `Qwen2ForCausalLM`）中的模块名，例如 `model.layers.0.self_attn.q_proj`（在 `Qwen2ForCausalLM` 下是 `model.layers...`）；
  - 则保存键为 `base_model.model.` + `<rel>` + `.lora_A.weight` 与 `base_model.model.` + `<rel>` + `.lora_B.weight`；
  - 例：`q_proj` 在第 0 层的键为 `base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight`；若训练目标包含顶层 `lm_head`（相对名 `lm_head`），其键则是 `base_model.model.lm_head.lora_A.weight`（只有一层 `model.` 后接 `lm_head`）。用公式生成可避免硬编码双 `model` 导致 `lm_head` 等非 `model.*` 子模块写错。

### 4.2 各目标模块的张量键名与精确形状（Qwen2 / Llama 稠密）

`lora_A` 是 `nn.Linear(in_features, r, bias=False)`（`weight` 形状 `[r, in_features]`），`lora_B` 是 `nn.Linear(r, out_features, bias=False)`（`weight` 形状 `[out_features, r]`），来源 [`lora/layer.py` L275-L277](https://github.com/huggingface/peft/blob/ffbece50fa9bb146853a28e92e5cc4cb9f4a31af/src/peft/tuners/lora/layer.py#L275-L277)。

以下维度来自 Transformers `v5.27.1` 中 Qwen2 和 Llama 的实现：

- Qwen2：`gate_proj/up_proj` `(hidden_size → intermediate_size, bias=False)`，`down_proj` `(intermediate_size → hidden_size, bias=False)`（[`modeling_qwen2.py` L41-L43](https://github.com/huggingface/transformers/blob/7c10499824af65dad91c0f7e0122ab6282d5994c/src/transformers/models/qwen2/modeling_qwen2.py#L41-L43)）；`q_proj` `hidden_size → num_attention_heads * head_dim`（`bias=True`），`k_proj/v_proj` `hidden_size → num_key_value_heads * head_dim`（`bias=True`），`o_proj` `num_attention_heads * head_dim → hidden_size`（`bias=False`）（[L181-L184](https://github.com/huggingface/transformers/blob/7c10499824af65dad91c0f7e0122ab6282d5994c/src/transformers/models/qwen2/modeling_qwen2.py#L181-L184)）。
- Llama：`gate/up/down_proj` 由 `config.mlp_bias` 控制（[L158-L160](https://github.com/huggingface/transformers/blob/7c10499824af65dad91c0f7e0122ab6282d5994c/src/transformers/models/llama/modeling_llama.py#L158-L160)），`q/k/v/o_proj` 由 `config.attention_bias` 控制，k/v 同样为 `num_key_value_heads * head_dim`（[L219-L229](https://github.com/huggingface/transformers/blob/7c10499824af65dad91c0f7e0122ab6282d5994c/src/transformers/models/llama/modeling_llama.py#L219-L229)）；`LlamaConfig` 默认 `attention_bias=False`、`mlp_bias=False`（[`configuration_llama.py` L80-L82](https://github.com/huggingface/transformers/blob/7c10499824af65dad91c0f7e0122ab6282d5994c/src/transformers/models/llama/configuration_llama.py#L80-L82)）。

令 `H = hidden_size`、`I = intermediate_size`、`HQ = num_attention_heads * head_dim`、`HKV = num_key_value_heads * head_dim`：

| 目标模块 | `<rel>` 示例（第 i 层） | 权重文件中 `lora_A.weight` 形状 | 权重文件中 `lora_B.weight` 形状 |
| --- | --- | --- | --- |
| `q_proj` | `model.layers.{i}.self_attn.q_proj` | `[r, H]` | `[HQ, r]` |
| `k_proj` | `model.layers.{i}.self_attn.k_proj` | `[r, H]` | **`[HKV, r]`**（GQA 下 `HKV < HQ`） |
| `v_proj` | `model.layers.{i}.self_attn.v_proj` | `[r, H]` | **`[HKV, r]`**（GQA 下 `HKV` 不一定等于 `H`） |
| `o_proj` | `model.layers.{i}.self_attn.o_proj` | `[r, HQ]` | `[H, r]` |
| `gate_proj` | `model.layers.{i}.mlp.gate_proj` | `[r, H]` | `[I, r]` |
| `up_proj` | `model.layers.{i}.mlp.up_proj` | `[r, H]` | `[I, r]` |
| `down_proj` | `model.layers.{i}.mlp.down_proj` | `[r, I]` | `[H, r]` |

对应文件键名示例（第 0 层 `q_proj` 与 `v_proj`）：
- `base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight` → `[r, H]`
- `base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight` → `[HQ, r]`
- `base_model.model.model.layers.0.self_attn.v_proj.lora_A.weight` → `[r, H]`
- `base_model.model.model.layers.0.self_attn.v_proj.lora_B.weight` → `[HKV, r]`

> **常见坑提醒（【建议】）**：GQA 模型（Qwen2、Llama-2-70B、Llama-3 等）`num_key_value_heads != num_attention_heads`，k/v 的 `out_features` 是 `num_key_value_heads * head_dim`（比如 `1024`），不是 `hidden_size`（如 `4096`）。Rust 侧生成 `lora_B` 形状或做合并 `B @ A` 时必须逐模块读基座 `weight` 形状，不能拿统一的 `(hidden, hidden)` 假设套所有投影层。

### 4.3 权重文件里**不应该**出现的键

- **【事实】** PEFT 的 `lora_dropout` 是 `nn.Dropout` / `nn.Identity` 包装器，不含参数，不出现在 state_dict 中（`adapter_layer_names` 只包含参数容器，[`lora/layer.py` L122-L130](https://github.com/huggingface/peft/blob/ffbece50fa9bb146853a28e92e5cc4cb9f4a31af/src/peft/tuners/lora/layer.py#L122-L130)）。
- **【事实】** `bias: "none"` 时 `_get_learnable_bias_state_dict` 返回空 dict（[`tuners_utils.py` L1662-L1664](https://github.com/huggingface/peft/blob/ffbece50fa9bb146853a28e92e5cc4cb9f4a31af/src/peft/tuners/tuners_utils.py#L1662-L1664)），因此**纯 LoRA 适配器的 checkpoint 里没有任何基座 `bias` 或 `base_layer.weight`**。基座的 `weight` 和 `bias`（如 Qwen2 `q_proj.bias`）由基座模型自己提供。
- **【事实】** 加载时模型侧 adapter 的 `lora_A`/`lora_B` 用文件张量覆盖；若文件里混入了 `...base_layer.weight` 这类基座权重键，`_remap_adapter_state_dict_for_load` 对不在映射表里的键做透传（[`tuners_utils.py` L1734](https://github.com/huggingface/peft/blob/ffbece50fa9bb146853a28e92e5cc4cb9f4a31af/src/peft/tuners/tuners_utils.py#L1734)），会把基座权重也覆盖/变成 `unexpected_keys` 警告，违背“adapter 只含增量因子”的契约。
- **【事实】** 非 DoRA 模型**不得**写入 `lora_magnitude_vector`（DoRA 专用，且 PEFT 在 checkpoint 中特意保持它以 `lora_magnitude_vector` 结尾而**不带** `.weight`，[`lora/model.py` L1357-L1385](https://github.com/huggingface/peft/blob/ffbece50fa9bb146853a28e92e5cc4cb9f4a31af/src/peft/tuners/lora/model.py#L1357-L1385)；出现这些键在非 DoRA 配置下只会被当成 unexpected keys）。
- **边界说明（【事实】）**：如果适配的是 `nn.Embedding`（Phase 1 最小契约不建议做），PEFT 用的不是 `lora_A.weight`/`lora_B.weight`，而是 `lora_embedding_A` / `lora_embedding_B`（裸 `nn.ParameterDict` 参数，键以 `.lora_embedding_A.weight` **以外**的形式结尾——直接以 `.lora_embedding_A` 结尾、无 `.weight` 后缀，见 `_remove_adapter_name_from_state_dict_key` 对 Parameter 分支的说明 [`tuners_utils.py` L1823-L1825](https://github.com/huggingface/peft/blob/ffbece50fa9bb146853a28e92e5cc4cb9f4a31af/src/peft/tuners/tuners_utils.py#L1823-L1825) 及 `LoraLayer` 的 `ParameterDict` 声明 [`lora/layer.py` L150-L151](https://github.com/huggingface/peft/blob/ffbece50fa9bb146853a28e92e5cc4cb9f4a31af/src/peft/tuners/lora/layer.py#L150-L151)）。Phase 1 把 `target_modules` 限定在上述 `nn.Linear` 投影上即可完全避开这套 Embedding 特例。

### 4.4 `modules_to_save` 与非默认配置产生的额外键（供互操作识别）

- **【事实】** 若配置含 `modules_to_save=["lm_head"]`，`get_peft_model_state_dict` 还会追加被 `ModulesToSaveWrapper` 包装的模块完整参数：键形如 `base_model.model.lm_head.weight`（外层拼 `f"{name}.{k}"`，[`save_and_load.py` L302-L314](https://github.com/huggingface/peft/blob/ffbece50fa9bb146853a28e92e5cc4cb9f4a31af/src/peft/utils/save_and_load.py#L302-L314)，`ModulesToSaveWrapper.adapter_state_dict` 返回内部模块自身的 `state_dict` 键如 `"weight"`，[`other.py` L839-L845](https://github.com/huggingface/peft/blob/ffbece50fa9bb146853a28e92e5cc4cb9f4a31af/src/peft/utils/other.py#L839-L845)）。加载时再通过 `adapter_state_dict_load_map` 映射回 `modules_to_save.<adapter_name>.weight`（[`other.py` L828-L834](https://github.com/huggingface/peft/blob/ffbece50fa9bb146853a28e92e5cc4cb9f4a31af/src/peft/utils/other.py#L828-L834)）。
- **【建议】** Phase 1 固定 `modules_to_save: null`、`bias: "none"`，保持 `adapter_model.safetensors` 中每个目标模块严格只有 `lora_A.weight` 和 `lora_B.weight` 两个键。若未来需要训练 `lm_head`，建议走合并后模型或单独全量层导出，而不是混进纯 LoRA adapter。

### 4.5 张量连续性、别名与 dtype

- **【事实】** safetensors 不允许共享内存（tensor aliasing）。PEFT `save_pretrained` 在写 safetensors 前会检测 `id_tensor_storage` 相同的张量并克隆多余副本，并把非 contiguous 的张量转为 `.contiguous()`（[`peft_model.py` L364-L405](https://github.com/huggingface/peft/blob/ffbece50fa9bb146853a28e92e5cc4cb9f4a31af/src/peft/peft_model.py#L364-L405)）。
- **【事实】** PEFT 保存 adapter 权重时**不改变 dtype**，而是按当前参数 dtype 原样写入 safetensors（`save_pretrained` 直接对 `get_peft_model_state_dict` 返回的张量调 `safe_save_file`，[`peft_model.py` L354-L359、L406-L410](https://github.com/huggingface/peft/blob/ffbece50fa9bb146853a28e92e5cc4cb9f4a31af/src/peft/peft_model.py#L354-L410)）。
- **【事实】** PEFT 训练与加载默认会把 FP16/BF16（以及可用的 FP8 类型）的 adapter 参数提升为 FP32：构造 `PeftModel` / `from_pretrained` / `load_adapter` 的 `autocast_adapter_dtype` 默认均为 `True`（[`peft_model.py` L174-L176、L507-L510](https://github.com/huggingface/peft/blob/ffbece50fa9bb146853a28e92e5cc4cb9f4a31af/src/peft/peft_model.py#L507-L510)），底层 `cast_adapter_dtype` 收集 `{torch.float16, torch.bfloat16}`（外加 `UPCAST_DTYPES` 里的浮点类型）转成 `float32`（[`tuners_utils.py` L2919-L2942](https://github.com/huggingface/peft/blob/ffbece50fa9bb146853a28e92e5cc4cb9f4a31af/src/peft/tuners/tuners_utils.py#L2919-L2942)）。
  - 例外细节：若加载时传 `low_cpu_mem_usage=True`，`load_state_dict` 使用 `assign=True`，之后 `_move_adapter_to_device_of_base_layer` 会把权重移到对应设备（[`save_and_load.py` L695-L722](https://github.com/huggingface/peft/blob/ffbece50fa9bb146853a28e92e5cc4cb9f4a31af/src/peft/utils/save_and_load.py#L695-L722)）。不影响标准加载语义。
- **【建议】** Zerus 训练侧若以 FP32 作为 LoRA A/B 主权重（或 BF16 训练），导出 PEFT adapter 时**推荐写 `F32` safetensors**（前提是训练主权重即 FP32；若训练主权重是 BF16 则如实写 BF16 或转 F32 均可被加载，转 F32 不会丢 BF16 已有精度之外的额外信息）。F32 与 PEFT 默认 `autocast_adapter_dtype=True` 加载后的计算 dtype 完全一致，减少 `BF16` 权重经 BF16→FP32 转换后再合并时的舍入层级差异。导出前确保 A、B 各自独立连续、无共享 storage。

---

## 5. `target_modules` 匹配语义与 Qwen/Llama 取值

### 5.1 三种 `target_modules` 形式的精确匹配规则

来源：`check_target_module_exists`（[`tuners_utils.py` L2553-L2615](https://github.com/huggingface/peft/blob/ffbece50fa9bb146853a28e92e5cc4cb9f4a31af/src/peft/tuners/tuners_utils.py#L2553-L2615)）、`match_target_against_key`（[`other.py` L1580-L1585](https://github.com/huggingface/peft/blob/ffbece50fa9bb146853a28e92e5cc4cb9f4a31af/src/peft/utils/other.py#L1580-L1585)）。

**【事实】** 匹配键 `key` 是模块在基座 HF 模型中的相对路径（如 `model.layers.0.self_attn.q_proj`，不带 `base_model.model.`——因为 `BaseTuner.inject_adapter` 遍历的是内部基座 `model.named_modules()`）：

1. **`target_modules` 为 `list[str]`**（如 `["q_proj", "v_proj"]`）：
   - 先判断 `key in target_modules`（完整模块名精确相等，例如 `"model.layers.0.self_attn.q_proj"`）；
   - 否则判断任意 `key.endswith("." + target_key)`（**带小数点的段边界后缀匹配**）。
   - 因此 `"q_proj"` 能匹配所有 `*.q_proj`；`"self_attn.q_proj"` 也能匹配；而裸 `"proj"` **匹配不到** `q_proj`（因为要求 `.proj` 结尾，而 `q_proj` 的结尾是 `_proj` 而非 `.proj`）。
2. **`target_modules` 为 `str`**：
   - `"all-linear"`（比较时 `.lower()`，常量定义 `INCLUDE_LINEAR_LAYERS_SHORTHAND = "all-linear"`，[`constants.py` L390](https://github.com/huggingface/peft/blob/ffbece50fa9bb146853a28e92e5cc4cb9f4a31af/src/peft/utils/constants.py#L390)、[`tuners_utils.py` L2641-L2646](https://github.com/huggingface/peft/blob/ffbece50fa9bb146853a28e92e5cc4cb9f4a31af/src/peft/tuners/tuners_utils.py#L2641-L2646)）是特殊简写，不是正则。
   - 其他字符串一律按 `re.fullmatch(target_pattern, key)` 处理（**全串匹配**，不是 `re.search` 或子串匹配）。所以把 `target_modules` 写成字符串 `"q_proj"` 会匹配**零个**模块（`"q_proj"` 与 `"model.layers.0.self_attn.q_proj"` 不全等），必须写成 `".*q_proj"` 或 `"model\\.layers\\..*\\.self_attn\\.q_proj"` 这样的正则。若匹配结果为空，PEFT 还可能因无目标模块报错。
3. **`target_modules` 为 `None`**：
   - `LoraModel._prepare_adapter_config` 按 `model.config["model_type"]` 查 `TRANSFORMERS_MODELS_TO_LORA_TARGET_MODULES_MAPPING`（[`lora/model.py` L840-L850](https://github.com/huggingface/peft/blob/ffbece50fa9bb146853a28e92e5cc4cb9f4a31af/src/peft/tuners/lora/model.py#L840-L850)）。
   - **【事实】** PEFT 对 Qwen/Llama 的默认 target_modules **只有 `q_proj` 和 `v_proj`**：映射表中 `"llama": ["q_proj", "v_proj"]`、`"qwen2": ["q_proj", "v_proj"]`、`"qwen3": ["q_proj", "v_proj"]`、`"mistral": ["q_proj", "v_proj"]`（[`constants.py` L70-L89](https://github.com/huggingface/peft/blob/ffbece50fa9bb146853a28e92e5cc4cb9f4a31af/src/peft/utils/constants.py#L70-L89)）。
4. **排除优先级（【事实】）**：`exclude_modules` 非空且命中时优先返回排除；`modules_to_save` 中的模块也会被显式排除，不会被 `target_modules` 注入 LoRA（[`tuners_utils.py` L2566-L2580](https://github.com/huggingface/peft/blob/ffbece50fa9bb146853a28e92e5cc4cb9f4a31af/src/peft/tuners/tuners_utils.py#L2566-L2580)）。当 `target_modules` 是 list 时还会叠加 `layers_to_transform` 索引过滤（[`tuners_utils.py` L2594-L2613](https://github.com/huggingface/peft/blob/ffbece50fa9bb146853a28e92e5cc4cb9f4a31af/src/peft/tuners/tuners_utils.py#L2594-L2613)）。

### 5.2 `"all-linear"` 的真实展开与 `adapter_config.json` 中为何常见短后缀

- **【事实】** `all-linear` 在注入前由 `_maybe_include_all_linear_layers` 展开为模型中所有 `nn.Linear` 和 `Conv1D` 模块的**完整相对模块名集合**，并从其中排除：
  - 对 `PreTrainedModel`，排除 `model.get_output_embeddings()` 对应的模块名（对 Qwen2/Llama 就是顶层 `lm_head`，[`modeling_qwen2.py` L410](https://github.com/huggingface/transformers/blob/7c10499824af65dad91c0f7e0122ab6282d5994c/src/transformers/models/qwen2/modeling_qwen2.py#L410)、[`modeling_llama.py` L422](https://github.com/huggingface/transformers/blob/7c10499824af65dad91c0f7e0122ab6282d5994c/src/transformers/models/llama/modeling_llama.py#L422)），或在分类任务下排除分类头；
  - 排除已有 `BaseTunerLayer` 内部的嵌套子模块（[`tuners_utils.py` L2648-L2692](https://github.com/huggingface/peft/blob/ffbece50fa9bb146853a28e92e5cc4cb9f4a31af/src/peft/tuners/tuners_utils.py#L2648-L2692)）。
  - 对标准稠密 Qwen2/Llama，`nn.Linear` 模块就是每层的 `q/k/v/o_proj`、`gate/up/down_proj` 以及顶层 `lm_head`，所以 `"all-linear"` 展开后 = **每层 7 个线性投影，不含 `lm_head`，也不含 `embed_tokens`（Embedding 不是 Linear）**。
- **【事实】** 注入流程中（`tuners_utils.py` [L993-L1015](https://github.com/huggingface/peft/blob/ffbece50fa9bb146853a28e92e5cc4cb9f4a31af/src/peft/tuners/tuners_utils.py#L993-L1015)）：
  1. 先用 `_maybe_include_all_linear_layers` 把 `"all-linear"` 原地改写成 `target_modules` 集合（所以**PEFT 保存出来的 `adapter_config.json` 里不会保留字符串 `"all-linear"`**，而是展开后的列表）；
  2. 若列表长度 `>= MIN_TARGET_MODULES_FOR_OPTIMIZATION`（值为 **20**，[`constants.py` L399](https://github.com/huggingface/peft/blob/ffbece50fa9bb146853a28e92e5cc4cb9f4a31af/src/peft/utils/constants.py#L399)），调用 `_find_minimal_target_modules` 尝试把目标列表压缩成更短的无冲突后缀（前提是压缩后不误伤其他非目标模块，注释明确说这是为避免 `all-linear` 产生几百个完整路径的优化，[L1000-L1015](https://github.com/huggingface/peft/blob/ffbece50fa9bb146853a28e92e5cc4cb9f4a31af/src/peft/tuners/tuners_utils.py#L1000-L1015)）。
  - 推论：用 `"all-linear"` 训练 32 层 Llama/Qwen2（224 个模块 ≥ 20）后，`save_pretrained` 保存出的 `target_modules` 往往就是压缩后的短后缀列表 `["down_proj", "gate_proj", "k_proj", "o_proj", "q_proj", "up_proj", "v_proj"]`；而在一个只有 2 层的小测试模型上（14 个模块 < 20）可能保留完整模块路径列表。两者在加载端 `check_target_module_exists` 下都合法且命中相同模块。

### 5.3 对 Zerus 的建议

- **【建议】** Zerus `adapter_config.json` 中的 `target_modules` **直接写显式短后缀数组**（如 4 模块 `["q_proj","k_proj","v_proj","o_proj"]` 或 7 模块 `["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"]`，或训练实际选定的子集），不要写 `null`，也不要依赖 `"all-linear"` 字符串。
- **【建议】** Phase 1 配置层把 `all-linear` 之类的简写收敛成明确列表写入 Zerus 训练配置与产物：理由是 PEFT 默认（`None`）只含 `q_proj, v_proj`（不含 `k_proj, o_proj` 和 MLP），若 Zerus 文档/配置宣称“标准 LoRA”而用户以为 PEFT 默认会覆盖全注意力或 MLP，就会出现训练范围认知偏差。验收基线对比（地图要求与 LLaMA-Factory/PyTorch 基线对比）时，双方必须使用完全相同的显式 `target_modules` 列表，不能用一边的 `"all"`/`"all-linear"` 对另一边的默认值。
- **【建议】** 对导出后的 `target_modules`，不要在同一数组里混入可能跨层误撞的宽泛后缀。例如想要所有 `q_proj` 用 `"q_proj"` 即可；只有需要指定个别层时才写完整路径如 `"model.layers.3.self_attn.q_proj"`。同时保持 Phase 1 `layers_to_transform = null`、`exclude_modules = null`，让“配置 `target_modules`”与“实际注入模块集合”一一对应、易于在 Rust 侧和 Python 侧各自独立复核。

---

## 6. 训练、前向、缩放与合并语义

### 6.1 初始化语义与“会改基座权重”的陷阱

- **【事实】** 默认 `init_lora_weights=True` 调用 `reset_lora_parameters`：`lora_A.weight` 用 `nn.init.kaiming_uniform_(..., a=math.sqrt(5))`（与 `nn.Linear` 默认初始化一致），`lora_B.weight` 用 `nn.init.zeros_` 全零（若 `lora_bias=True` 其 bias 也置零）（[`lora/layer.py` L372-L388](https://github.com/huggingface/peft/blob/ffbece50fa9bb146853a28e92e5cc4cb9f4a31af/src/peft/tuners/lora/layer.py#L372-L388)）。因为 B=0，初始 `ΔW = B @ A = 0`，**未训练的 adapter 是恒等 no-op**。
- **【事实】** `init_lora_weights="gaussian"` 时 A 用 `nn.init.normal_(..., std=1/r)`、B 仍为零；`init_lora_weights=False` 则 A、B 都保留随机初始化（非 no-op，仅调试用途）（[`lora/layer.py` L376-L385](https://github.com/huggingface/peft/blob/ffbece50fa9bb146853a28e92e5cc4cb9f4a31af/src/peft/tuners/lora/layer.py#L376-L385)、[`lora/config.py` L933-L983](https://github.com/huggingface/peft/blob/ffbece50fa9bb146853a28e92e5cc4cb9f4a31af/src/peft/tuners/lora/config.py#L933-L983)）。
- **【事实】** 关键边界：某些字符串初始化会**修改基座模型权重 `W_base`**（PiSSA、CorDA、aSTRA、OLoRA、LoRA-GA、LoftQ 等分支在 `layer.py` 初始化中先对 `base_layer.weight` 做 SVD/量化重构再分解出 A、B，见 [`lora/layer.py` L300-L329](https://github.com/huggingface/peft/blob/ffbece50fa9bb146853a28e92e5cc4cb9f4a31af/src/peft/tuners/lora/layer.py#L300-L329)）。PEFT `save_pretrained` 的 docstring 直接点明：PiSSA 等方法的 checkpoint 默认依赖改动后的基座权重，只有调用 `save_pretrained(..., path_initial_model_for_weight_conversion=...)` 额外计算初始模型前后差值，才能转换成“不要求改动基座模型”的标准 LoRA adapter（[`peft_model.py` L318-L327](https://github.com/huggingface/peft/blob/ffbece50fa9bb146853a28e92e5cc4cb9f4a31af/src/peft/peft_model.py#L318-L327)）。
- **【建议】** Zerus Phase 1 自建 LoRA 应遵循：
  1. 训练初始化 A 为非零随机矩阵（如与 PEFT 一致的 Kaiming uniform 或 Gaussian `std=1/r`），**B 严格初始化为 0**（保证第 0 步 LoRA 分支为 0、不改变基座行为、不污染初始 loss）；
  2. **绝不修改冻结的基座权重**（LoRA 的定义即 GLOSSARY 中的“keeping the pre-trained weights frozen”）；
  3. 导出 `adapter_config.json` 固定 `"init_lora_weights": true`。加载时 PEFT 虽先按该字段初始化 A/B，但随后 `set_peft_model_state_dict` 会把训练后的 A、B 完整覆盖（形状匹配时），所以导出值写 `true` 与加载结果自洽，且保证加载器永远不会因为初始化分支去动基座权重。

### 6.2 参数冻结、`bias` 与 `lora_bias` 训练语义

- **【事实】** `get_peft_model` / PEFT 注入后，`_mark_only_adapters_as_trainable` 把不属于 adapter 前缀、也不在辅助模块（如 `ModulesToSaveWrapper`）里的参数全部置 `requires_grad = False`（基座冻结），只有 `lora_A`、`lora_B`（以及配置 `bias != "none"` 时对应的基座 bias）可训练（[`tuners_utils.py` L516-L549](https://github.com/huggingface/peft/blob/ffbece50fa9bb146853a28e92e5cc4cb9f4a31af/src/peft/tuners/tuners_utils.py#L516-L549)）。
- **【事实】** `lora_A` 和 `lora_B` 默认都是 `bias=False` 的 `nn.Linear`（除非 `lora_bias=True` 让 `lora_B` 带 bias）（[`lora/layer.py` L276-L277](https://github.com/huggingface/peft/blob/ffbece50fa9bb146853a28e92e5cc4cb9f4a31af/src/peft/tuners/lora/layer.py#L276-L277)）。
- **【事实】** `bias` 与 `lora_bias` 是两个不同开关：
  - `bias="all"` / `"lora_only"`：训练基座原始模块的 `bias`，checkpoint 中保存的是这些模块**完整的 bias 值**（键形如 `base_model.model.model.layers.0.self_attn.q_proj.base_layer.bias` 或 `bias="all"` 下的其他 `.bias` 张量），加载时直接覆盖 `base_layer.bias`（[`tuners_utils.py` L1658-L1681](https://github.com/huggingface/peft/blob/ffbece50fa9bb146853a28e92e5cc4cb9f4a31af/src/peft/tuners/tuners_utils.py#L1658-L1681)、[`save_and_load.py` L1701-L1734 对应 remap 透传](https://github.com/huggingface/peft/blob/ffbece50fa9bb146853a28e92e5cc4cb9f4a31af/src/peft/tuners/tuners_utils.py#L1734)）。注释与 docstring 明确警告：开启后即使禁用 adapter，输出也不再等于无 adapter 的基座模型（[`lora/config.py` L714-L717](https://github.com/huggingface/peft/blob/ffbece50fa9bb146853a28e92e5cc4cb9f4a31af/src/peft/tuners/lora/config.py#L714-L717)）。合并卸载只还原 `base_layer` 本身（bias 已被原地训练），不会额外做数学合并。
  - `lora_bias=True`：给 `lora_B` 这个低秩投影本身加一个长度为 `out_features` 的 bias，checkpoint 额外保存 `base_model.model.<rel>.lora_B.bias`，合并时往基座 bias 上加 `lora_B.bias * scaling`；若基座层原本 `bias is None`（如 Qwen2 `o_proj`），`merge` 会抛 `RuntimeError`（[`lora/layer.py` L1166-L1170](https://github.com/huggingface/peft/blob/ffbece50fa9bb146853a28e92e5cc4cb9f4a31af/src/peft/tuners/lora/layer.py#L1166-L1170)）。
- **【建议】** Phase 1 固定 `bias: "none"` 且 `lora_bias` 省略（或为 `false`）。对带基座 bias 的 Qwen2 `q_proj/k_proj/v_proj`（`bias=True`）：这些 bias 冻结在基座权重文件里，`lora_A/lora_B` 只学 `weight` 的低秩增量；基座前向 `Wx + b` 与增量 `s·BAx` 线性叠加得到 `(W + s·BA)x + b`，因此 `bias="none"` 下**合并对 Qwen2 的 bias 天然精确无近似**（只需改 `weight`、不动 `bias`）。

### 6.3 前向公式与 scaling（训练与推理的统一公式）

- **【事实】** `lora.Linear.forward` 在未合并且 adapter 启用时执行（[`lora/layer.py` L1265-L1290](https://github.com/huggingface/peft/blob/ffbece50fa9bb146853a28e92e5cc4cb9f4a31af/src/peft/tuners/lora/layer.py#L1265-L1290)）：
  1. `result = self.base_layer(x, *args, **kwargs)`（基座 `nn.Linear` 正常计算 `Wx + b`）；
  2. 记录 `torch_result_dtype = result.dtype`；`x_lora = self._cast_input_dtype(x, lora_A.weight.dtype)`（把输入转成 A 权重的 dtype；`cast_input_dtype_enabled` 默认 `True`，[`tuners_utils.py` L2368-L2375](https://github.com/huggingface/peft/blob/ffbece50fa9bb146853a28e92e5cc4cb9f4a31af/src/peft/tuners/tuners_utils.py#L2368-L2375)）；
  3. vanilla LoRA 分支计算 **`result = result + lora_B(lora_A(dropout(x_lora))) * scaling`**；
  4. 最后 `result = result.to(torch_result_dtype)` 转回基座输出 dtype。
- **【事实】** scaling 的计算（[`lora/layer.py` L291-L294](https://github.com/huggingface/peft/blob/ffbece50fa9bb146853a28e92e5cc4cb9f4a31af/src/peft/tuners/lora/layer.py#L291-L294)）：
  - `use_rslora=False`（默认）：`scaling = lora_alpha / r`
  - `use_rslora=True`：`scaling = lora_alpha / sqrt(r)`（RS-LoRA）
- **【事实】** dropout 作用位置在 `lora_A` **之前**（`dropout(x)` → `lora_A` → `lora_B` → `* scaling`）。`nn.Dropout` 在 `.eval()` 下为恒等；合并后的模型不再含 LoRA 分支，自然也不再有 dropout。
- **【事实】** checkpoint 里的 `lora_A`、`lora_B` 存的是**未乘 `scaling` 的原始权重**（保存直接取模型参数，[`save_and_load.py` L247、L354-L359](https://github.com/huggingface/peft/blob/ffbece50fa9bb146853a28e92e5cc4cb9f4a31af/src/peft/utils/save_and_load.py#L354-L359)），PEFT 每次前向和合并时才乘 `scaling`。
  - **【建议】** Zerus 导出时**不要把 `alpha/r` 预乘进 `lora_B` 或 `lora_A`**（否则 PEFT 会再乘一次 `alpha/r`，导致缩放被应用两次）。若 Zerus 训练 kernel 内部为融合方便把 scaling 折叠进某个缓冲因子，导出 safetensors 前必须还原成纯 A、B（保持 `scaling * B @ A` 成立），并在第 8 节的数值验收中验证。

用矩阵形式写出 Phase 1 标准公式（`fan_in_fan_out=false`）：
- 前向（eval/推理）：`y = x W^T + b + s * (x A^T) B^T`，其中 `s = lora_alpha / r`（按 PyTorch `Linear` 行向量约定：`y = (B A x) * s` 等价于 `x @ (s * B @ A)^T`）。展开成权重增量即 `ΔW = s * (B @ A)`，形状 `(out_features, in_features)`，与基座 `weight` 完全同形。

### 6.4 层级覆盖 `rank_pattern` / `alpha_pattern`（Phase 1 建议关闭）

- **【事实】** `_create_and_replace` 中每个目标层计算：`r_key = get_pattern_key(lora_config.rank_pattern.keys(), current_key)`，`r = lora_config.rank_pattern.get(r_key, lora_config.r)`，`alpha` 同理（[`lora/model.py` L441-L445](https://github.com/huggingface/peft/blob/ffbece50fa9bb146853a28e92e5cc4cb9f4a31af/src/peft/tuners/lora/model.py#L441-L445)）。`get_pattern_key` 用 `re.match(rf"(.*\.)?({key})$", key_to_match)` 做匹配并返回第一个命中的 pattern（[`other.py` L1588-L1596](https://github.com/huggingface/peft/blob/ffbece50fa9bb146853a28e92e5cc4cb9f4a31af/src/peft/utils/other.py#L1588-L1596)），这也是 JSON 保存时 `rank_pattern`/`alpha_pattern` 字典内部顺序必须保留的原因（[`config.py` L36-L40](https://github.com/huggingface/peft/blob/ffbece50fa9bb146853a28e92e5cc4cb9f4a31af/src/peft/config.py#L36-L40)）。
- **【建议】** Phase 1 统一 `r` 和 `lora_alpha`，导出 `rank_pattern: {}`、`alpha_pattern: {}`。这样所有层的 `lora_A` 第 0 维都等于配置中的 `r`，Rust 导出与加载校验逻辑最简单。

### 6.5 PEFT 合并语义（`merge_and_unload` 与 `get_delta_weight`）

- **【事实】** `merge_and_unload(progressbar=False, safe_merge=False, adapter_names=None)` 定义在 `BaseTuner`（`LoraModel` 继承）上；`PeftModel` 自身通过 `__getattr__` 把未定义属性委托给 `self.base_model`（[`peft_model.py` L975-L984](https://github.com/huggingface/peft/blob/ffbece50fa9bb146853a28e92e5cc4cb9f4a31af/src/peft/peft_model.py#L975-L984)），因此用户调 `peft_model.merge_and_unload()` 走的就是 `BaseTuner.merge_and_unload`（[`tuners_utils.py` L820-L858](https://github.com/huggingface/peft/blob/ffbece50fa9bb146853a28e92e5cc4cb9f4a31af/src/peft/tuners/tuners_utils.py#L820-L858)）。
- **【事实】** 合并过程（`_unload_and_optionally_merge`，[`tuners_utils.py` L752-L818](https://github.com/huggingface/peft/blob/ffbece50fa9bb146853a28e92e5cc4cb9f4a31af/src/peft/tuners/tuners_utils.py#L752-L818)）：
  1. 先调 `_check_merge_allowed`（例如 GPTQ 量化基座、`layer_replication` 配置会拒绝合并，[`lora/model.py` L829-L837](https://github.com/huggingface/peft/blob/ffbece50fa9bb146853a28e92e5cc4cb9f4a31af/src/peft/tuners/lora/model.py#L829-L837)）；
  2. 对每个 `BaseTunerLayer` 子模块调用 `target.merge(safe_merge=..., adapter_names=...)`，然后把该 wrapper 模块原地替换回 `target.get_base_layer()`（原始 `nn.Linear`），所以合并后模型里**没有任何 `LoraLayer` 模块**；
  3. 删除模型上的 `peft_config` 属性（[`tuners_utils.py` L794-L797](https://github.com/huggingface/peft/blob/ffbece50fa9bb146853a28e92e5cc4cb9f4a31af/src/peft/tuners/tuners_utils.py#L794-L797)）；
  4. 返回 `self.model`（原始 HF `PreTrainedModel`）。docstring 特意强调：“It is important to assign the returned model to a variable and use it, this is not an in-place operation!”（指必须接收返回值 `merged = model.merge_and_unload()`，而不是以为 `model` 变量名本身变成了裸基座）。
- **【事实】** 合并哪些 adapter：`adapter_names=None` 时由 `check_adapters_to_merge` 取 `module.active_adapters`（即当前激活的 adapter；单个 adapter 默认就是刚加载的 `"default"`），且跳过已经合并过的 adapter 并 warning（[`tuners_utils.py` L2696-L2720](https://github.com/huggingface/peft/blob/ffbece50fa9bb146853a28e92e5cc4cb9f4a31af/src/peft/tuners/tuners_utils.py#L2696-L2720)）。因此若用户加载了多个 adapter 并同时激活了多个，`merge_and_unload()` 会把它们**全部合并进去**；Phase 1 只导出一个 adapter，天然单 active adapter。
- **【事实】** `Linear.get_delta_weight(adapter)` 的精确计算（[`lora/layer.py` L1220-L1249](https://github.com/huggingface/peft/blob/ffbece50fa9bb146853a28e92e5cc4cb9f4a31af/src/peft/tuners/lora/layer.py#L1220-L1249)）：
  1. 取 `lora_B.weight`（形状 `(out, r)`）和 `lora_A.weight`（形状 `(r, in)`）；若权重在 CPU 且 dtype 为 FP16/BF16，先把 A、B 都转 FP32 计算；
  2. `output_tensor = transpose(weight_B @ weight_A, self.fan_in_fan_out)`；`fan_in_fan_out=False` 时 `transpose` 原样返回（[`other.py` L1375-L1381](https://github.com/huggingface/peft/blob/ffbece50fa9bb146853a28e92e5cc4cb9f4a31af/src/peft/utils/other.py#L1375-L1381)），即 `ΔW = B @ A`；
  3. `output_tensor.mul_(self.scaling[adapter])`（乘 `alpha/r`，在 CPU 半精度分支下此乘法仍在 FP32 下完成）；
  4. CPU 半精度分支再把结果转回 adapter 原 dtype。
- **【事实】** 普通（`safe_merge=False`）合并写回基座：`base_layer.weight.data += delta_weight`（[`lora/layer.py` L1181-L1184](https://github.com/huggingface/peft/blob/ffbece50fa9bb146853a28e92e5cc4cb9f4a31af/src/peft/tuners/lora/layer.py#L1181-L1184)）。PyTorch 原地 `+=` 会把结果 cast 回左操作数 `base_layer.weight` 的 dtype（即基座权重的 dtype）。`safe_merge=True` 则先 clone 基座权重为 `orig_weight`（保持原 dtype），做 `orig_weight += delta_weight.to(orig_dtype)` 并检查 `torch.isfinite`（发现 NaN/Inf 抛 `ValueError`），最后 `copy_` 回去（[`lora/layer.py` L1149-L1179](https://github.com/huggingface/peft/blob/ffbece50fa9bb146853a28e92e5cc4cb9f4a31af/src/peft/tuners/lora/layer.py#L1149-L1179)）。
  - **数值精度结论（【事实】）**：
    - 若基座权重是 BF16，PEFT 合并后的权重就是 **BF16 舍入后的 `W_base + ΔW`**；而未合并 LoRA 前向里 LoRA 分支（FP32 权重计算）加进基座输出后再 cast 回 BF16。二者数学等价，但浮点运算顺序不同（“先合权重再 matmul” vs “两次 matmul 分别算完再相加”），加上 BF16 舍入，**logits 不会 bit 级相等，只会在浮点容差内接近**。
    - 若基座权重是 FP32（如 `AutoModelForCausalLM.from_pretrained(..., dtype=torch.float32)`），PEFT 默认 `autocast_adapter_dtype=True` 也让 A、B 为 FP32，此时合并权重与逐层矩阵差 `W_merged - W_base` 的误差在 FP32 精度范围内很小（建议验证阈值见第 8 节）。

### 6.6 合并后的 Safetensors 导出契约

Zerus Phase 1 要同时交付“PEFT 兼容 Adapter”和“合并后的 Safetensors”两类产物。两者的关系与外部格式如下：

- **【事实】** PEFT 官方文档给出的合并导出方式（[`checkpoint.md` L202-L213](https://github.com/huggingface/peft/blob/ffbece50fa9bb146853a28e92e5cc4cb9f4a31af/docs/source/developer_guides/checkpoint.md#L202-L213)）：
  ```python
  merged_model = model.merge_and_unload()
  merged_model.save_pretrained(...)
  ```
  得到的模型已没有 PEFT 包装功能，不能再调用 unmerge、切换 adapter 或 disable adapter。
- **【事实】** Transformers `PreTrainedModel.save_pretrained` 在标准路径下写出：
  - 模型权重 safetensors（键为标准 HF 模型键，如 `model.layers.0.self_attn.q_proj.weight`、`model.embed_tokens.weight`、`lm_head.weight`、`model.norm.weight`）；
  - `metadata["format"] = "pt"` 写入 safetensors（[`modeling_utils.py` L3437](https://github.com/huggingface/transformers/blob/7c10499824af65dad91c0f7e0122ab6282d5994c/src/transformers/modeling_utils.py#L3437)）；
  - 当模型总大小超过 `max_shard_size` 时自动分片并生成 `model.safetensors.index.json`，否则写单文件 `model.safetensors`；`max_shard_size` 默认值在 `v4.57.1` 是 `"5GB"`（[`modeling_utils.py` L3778](https://github.com/huggingface/transformers/blob/8cb5963cc22174954e7dca2c0a3320b7dc2f4edc/src/transformers/modeling_utils.py#L3778)），在 `v5.27.1` 变为 `"50GB"`（[`modeling_utils.py` L3328](https://github.com/huggingface/transformers/blob/7c10499824af65dad91c0f7e0122ab6282d5994c/src/transformers/modeling_utils.py#L3328)）。Zerus 合并导出自己决定单文件还是分片即可（例如大模型按 5GB 分片），只要满足 HF `from_pretrained` 的命名规范（单文件 `model.safetensors`，或 `model-00001-of-0000N.safetensors` 配套 `model.safetensors.index.json` 中的 `weight_map` 与可选 `metadata.total_parameters`/`metadata.total_size`）；
  - `config.json`（当 `_hf_peft_config_loaded` 为 False 时，`model_to_save.config.save_pretrained(save_directory)`）和 `generation_config.json`（若 `can_generate()`）在模型目录保存（[`modeling_utils.py` L3459-L3463](https://github.com/huggingface/transformers/blob/7c10499824af65dad91c0f7e0122ab6282d5994c/src/transformers/modeling_utils.py#L3459-L3463)）。`_hf_peft_config_loaded` 为 False 时，`save_pretrained` **不会**把 `peft_config` 写进 `config.json`。
- **【事实】防坑警告（针对用 Transformers 原生注入路径做对照验证的人）**：如果模型不是 `PeftModel` 包装，而是通过 Transformers 原生 `model.load_adapter(...)`（内部调 `inject_adapter_in_model`）注入了 LoRA，那么基座模型上会被设置 `_hf_peft_config_loaded = True`（[`integrations/peft.py` L244、L259-L260](https://github.com/huggingface/transformers/blob/7c10499824af65dad91c0f7e0122ab6282d5994c/src/transformers/integrations/peft.py#L244-L260)）。此时直接调 `model.save_pretrained(...)`，由于 `save_peft_format=True` 默认开启，会打印 `"Detected adapters on the model, saving the model in the PEFT format, only adapter weights will be saved"` 并**只保存 adapter 权重**（键前拼 `base_model.model.`），且不保存 `config.json`！（[`modeling_utils.py` L3464-L3482](https://github.com/huggingface/transformers/blob/7c10499824af65dad91c0f7e0122ab6282d5994c/src/transformers/modeling_utils.py#L3464-L3482)）。因此生成“合并后的完整 HF Safetensors”参照物时，必须用 `PeftModel.from_pretrained(...).merge_and_unload()` 返回的模型来 `save_pretrained`（此时 `_hf_peft_config_loaded` 为默认 `False`），或由 Zerus 自己写出完整基座权重 + `config.json`。
- **【建议】** Zerus 在 Rust 侧独立执行合并导出（符合地图“不依赖 Python/PyTorch 运行时”约束）：
  1. 对非目标模块，直接流式复制基座 safetensors 张量与字节（保证未适配层与基座**逐字节/bit 完全一致**，包括 `embed_tokens`、`lm_head`、`norm`、所有基座 `bias`）；
  2. 对目标模块，从基座 `weight`（形状 `(out, in)`）和 adapter `lora_A.weight`（`(r, in)`）、`lora_B.weight`（`(out, r)`）计算 `W_merged = W_base + (lora_alpha / r) * (lora_B @ lora_A)`；建议**用 FP32 做 `B @ A` 和累加**（先 `A_f32 = cast(A, f32)`、`B_f32 = cast(B, f32)` 算 `(B_f32 @ A_f32) * s`，再与 cast 成 f32 的 `W_base` 相加，最后按目标输出 dtype 一次 cast），避免 bf16 中间量多次舍入；若基座权重为 BF16 且希望合并后仍是 BF16，最后 cast 回 BF16 并把 `config.json` 原样复制（dtype 字段与权重 dtype 一致）。若输出 FP32 权重，注意同步更新 `config.json` 的 dtype 字段（`torch_dtype`/`dtype`），否则用户加载时会按 config 期望类型转换。
  3. 复制基座的 `config.json`（必须保持干净、不含 `peft_type`、`auto_mapping` 等 adapter 字段）、`generation_config.json`（若存在），以及完整的 tokenizer 文件（`tokenizer_config.json`、`tokenizer.json`、以及词表相关 `vocab.json`/`merges.txt` 等基座实际包含的文件）。Zerus 合并产物默认不要导出 `adapter_config.json`/`adapter_model.safetensors`（避免和整模型权重混在同一目录造成误加载）。`AutoModelForCausalLM.from_pretrained(merged_dir)` 只需要 `config.json` + safetensors 权重就能加载模型；tokenizer 文件是为了该目录能直接用于推理冒烟测试。
  4. 注意权重共享（tied weights）：若基座 `config.tie_word_embeddings=True`（部分 Qwen/Llama 小模型默认开启），HF safetensors 加载本身允许处理 `lm_head.weight` 与 `embed_tokens.weight` 绑定关系。由于 Phase 1 的 `target_modules` 不包含 `lm_head`/`embed_tokens`，两者权重保持不变，按基座原样复制即可，无需额外改动 tie 配置。

---

## 7. 版本差异与常见不兼容点

### 7.1 已核实的 PEFT / Transformers 版本差异

下表中每一项都在对应 tag 的 commit 源码中核对过文件内容或字段存在性：

| 差异点 | 版本与 commit 证据 | 影响（事实 → 对 Zerus 的建议） |
| --- | --- | --- |
| `save_pretrained` 默认写 safetensors（`safe_serialization=True`） | **`v0.7.0` 起默认 True**（[`2665f80` `peft_model.py` L158-L162](https://github.com/huggingface/peft/blob/2665f80a1738b315dce42da8f1a9c7fe793aa9ca/src/peft/peft_model.py#L158-L162)）；**`v0.6.2` 默认 False**（[`32357c2` `peft_model.py` L156-L160](https://github.com/huggingface/peft/blob/32357c2dd2bab768da554d0b1b7dc15825689eb2/src/peft/peft_model.py#L156-L160)） | **【事实】** 旧版默认落 `adapter_model.bin`；但所有已查版本加载端都同时支持两种文件名。**【建议】** Zerus 始终导出 `adapter_model.safetensors`，与新旧版本兼容。 |
| `use_rslora` 字段 | **`v0.8.0` 引入**（[`30889ef` `lora/config.py` L129](https://github.com/huggingface/peft/blob/30889ef260a78573d3233c662daf5d278357d64b/src/peft/tuners/lora/config.py#L129)）；`v0.7.0`（`2665f80`）`LoraConfig` 无此字段 | **【事实】** 若某个 adapter 真用了 `use_rslora=true` 却拿给 PEFT `<0.8.0` 加载，`from_peft_type` 会把未知 kwargs 剔除并 warning（[`config.py` L230-L256](https://github.com/huggingface/peft/blob/ffbece50fa9bb146853a28e92e5cc4cb9f4a31af/src/peft/config.py#L230-L256)），导致缩放静默从 `alpha/sqrt(r)` 退化为 `alpha/r`。**【建议】** Phase 1 固定 `use_rslora: false`，消除该风险。 |
| `use_dora` 字段 | **`v0.9.0` 引入**（[`7e5335d` `lora/config.py` L234](https://github.com/huggingface/peft/blob/7e5335d093bef57ed332e6354282f84995700bb1/src/peft/tuners/lora/config.py#L234)）；`v0.8.2`（`e37bff6`）`LoraConfig` 无此字段 | Phase 1 固定 `use_dora: false`（或不写）。 |
| `lora_bias` 字段 | **`v0.14.0` 引入**（[`de88c70` `lora/config.py` L398](https://github.com/huggingface/peft/blob/de88c703065fdd3a05521da1054c0463d16ea33c/src/peft/tuners/lora/config.py#L398)）；`v0.13.0`（`f0b066e`）`LoraConfig` 无此字段 | **【建议】** Phase 1 `lora_bias` 省略或写 `false`；省略可避免在 `<0.14.0` 上出现 unknown kwarg 警告（值本来就是默认 `False`）。 |
| `peft_version` 写入 `adapter_config.json` | **`v0.18.0` 起字段存在并自动填充**（[`77daa8d` `config.py` L93](https://github.com/huggingface/peft/blob/77daa8d3b7decf2b40238ab47e2c1bd0f26c7749/src/peft/config.py#L93)）；`v0.17.0`（`48f6493`）无此字段。缺失时 `_peft_version_missing=True`（[`config.py` L298-L301](https://github.com/huggingface/peft/blob/ffbece50fa9bb146853a28e92e5cc4cb9f4a31af/src/peft/config.py#L298-L301)） | **【事实】** `peft_version` 的唯一 LoRA 加载行为修正是针对 **`nn.MultiheadAttention` 的 `out_proj`**：PEFT `<0.22.0`（及缺失版本字段的旧配置）曾因重复应用 `out_proj` delta 而在加载时把 `lora_B` 翻倍（[`lora/model.py` L1389-L1416](https://github.com/huggingface/peft/blob/ffbece50fa9bb146853a28e92e5cc4cb9f4a31af/src/peft/tuners/lora/model.py#L1389-L1416)）。**普通 Qwen2/Llama 的 `nn.Linear`（`q_proj` 等）不受此逻辑影响**，因为匹配键限定为 `.base_layer.out_proj.lora_B.<adapter>.weight` 且模块类型须为 `MultiheadAttention`。 |
| Transformers v5 权重转换接入 | `v0.22.0`（[`save_and_load.py` 对应版本文件](https://github.com/huggingface/peft/blob/0ea6d9656692aacf3f2e996cb156bcdfeaa63963/src/peft/utils/save_and_load.py)）与当前 `main` 都在 `set_peft_model_state_dict` 调用 `convert_peft_adapter_state_dict_for_transformers`（[`main` `save_and_load.py` L644-L654](https://github.com/huggingface/peft/blob/ffbece50fa9bb146853a28e92e5cc4cb9f4a31af/src/peft/utils/save_and_load.py#L644-L654)）；在 `v0.16.0` 与 `v0.18.0` 的 `save_and_load.py` 中均无此调用 | **【事实】** 该转换主要服务 Transformers v5 相对 v4 的架构级权重重排（代码注释说明主要影响 MoE 模型如 Mixtral，[`transformers_weight_conversion.py` L536-L558](https://github.com/huggingface/peft/blob/ffbece50fa9bb146853a28e92e5cc4cb9f4a31af/src/peft/utils/transformers_weight_conversion.py#L536-L558)）。当基座没有注册架构级 `get_model_conversion_mapping` 时**原样返回 state_dict**（[L622-L626](https://github.com/huggingface/peft/blob/ffbece50fa9bb146853a28e92e5cc4cb9f4a31af/src/peft/utils/transformers_weight_conversion.py#L622-L626)）。**【建议】** Phase 1 限定标准稠密 Llama / Qwen2（未融合成单个 `qkv_proj` 权重的独立 `q/k/v_proj` `nn.Linear`）即可避开权重融合转换问题；若未来适配 Qwen3-MoE 等融合模块需重新核对键映射。 |
| `strict_adapter_check` 参数 | **`v0.22.0` 引入**：`v0.22.0` 的 `from_pretrained` / `load_adapter` 签名含 `strict_adapter_check: Literal["warn", "error", "ignore"] = "warn"`（[`0ea6d96` `peft_model.py` L493、L1563、L1703](https://github.com/huggingface/peft/blob/0ea6d9656692aacf3f2e996cb156bcdfeaa63963/src/peft/peft_model.py#L493-L493)）；`v0.21.3`（`599e264`）及更早版本 `peft_model.py` 中**无此参数** | **【事实】** 默认 `"warn"` 意味着加载缺键/多键只发 warning、不抛异常！在 `<0.22.0` 上虽然调用 `from_pretrained(..., strict_adapter_check="error")` 会经由 `**kwargs` 传入但因不被识别而无法启用该检查。**【建议】** 验收脚本按 `peft.__version__ >= 0.22.0` 条件传参，并且**无论哪个版本都自行做“模型内 LoRA 参数 ↔ 文件键”双向集合比对与加载后数值比对**（脚本见 8.2，完全不依赖 `strict_adapter_check` 也能抓出所有键遗漏/多余）。 |
| PEFT 包版本号与依赖下限 | `main`（`ffbece50`）`__version__ = "1.0.0.dev0"`，`setup.py` 要求 `torch>=2.6.0`、`transformers>=5.6.0`（[L73-L74](https://github.com/huggingface/peft/blob/ffbece50fa9bb146853a28e92e5cc4cb9f4a31af/setup.py#L73-L74)）；`v0.22.0`（`0ea6d96`）`setup.py` 只要求 `torch>=1.13.0`、`transformers`（无版本约束，[L73-L74](https://github.com/huggingface/peft/blob/0ea6d9656692aacf3f2e996cb156bcdfeaa63963/setup.py#L73-L74)） | **【版本差异】** 当前 `main` 已切到 `1.0.0` 开发线并强制 Transformers v5；稳定版 `v0.22.0` 允许更老 Torch/Transformers（因此具体兼容性取决于用户环境里实际安装的 Transformers 版本）。**【建议】** Phase 1 验收基线固定为稳定发布组合 `peft==0.22.0` + `transformers==5.27.1`（以及可选加测 PEFT `main` 固定 commit），不要把未固定 commit 的 PEFT `main` 当默认依赖。 |
| Transformers 原生 `model.load_adapter()` 集成对 PEFT 的版本要求 | Transformers `v5.27.1` `PeftAdapterMixin.MIN_PEFT_VERSION = "0.22.0"`（[`integrations/peft.py` L47](https://github.com/huggingface/transformers/blob/7c10499824af65dad91c0f7e0122ab6282d5994c/src/transformers/integrations/peft.py#L47)），`load_adapter` 内多处 `check_peft_version(min_version=MIN_PEFT_VERSION)` | **【事实】** 原生路径不包装 `PeftModel`，而是 `inject_adapter_in_model` 注入后用 `build_peft_weight_mapping` 把 `base_model.model.` 前缀映射到原模型键（[`integrations/peft.py` L230-L244](https://github.com/huggingface/transformers/blob/7c10499824af65dad91c0f7e0122ab6282d5994c/src/transformers/integrations/peft.py#L230-L244)），同样读取根目录 `adapter_model.safetensors`（[L262-L265](https://github.com/huggingface/transformers/blob/7c10499824af65dad91c0f7e0122ab6282d5994c/src/transformers/integrations/peft.py#L262-L265)）。**【建议】** 同一套标准 Zerus adapter 目录天然兼容 PEFT `PeftModel.from_pretrained` 和 Transformers 原生 `load_adapter`，可把后者作为附加冒烟测试；验收主基准仍以票据要求的 PEFT 官方 `PeftModel.from_pretrained` + `merge_and_unload` 为准。 |

### 7.2 常见不兼容点与静默失败模式清单

> 下面把“会不会报错”说清楚：**PEFT 里真正危险的不是会报错的格式错误，而是只 warning 甚至不 warning 的静默错误。**

| 常见错误 | PEFT 的实际表现（【事实】） | 后果与规避建议（【建议】） |
| --- | --- | --- |
| 键名漏了 `base_model.model.` 前缀（只写 `model.layers...`） | 键无法映射到 `PeftModel` 内层参数名，落入 `unexpected_keys`；所有预期 `lora_A/lora_B` 落入 `missing_keys`。`strict_adapter_check` 默认 `"warn"`，只发 warning 不抛异常（[`peft_model.py` L1638-L1657](https://github.com/huggingface/peft/blob/ffbece50fa9bb146853a28e92e5cc4cb9f4a31af/src/peft/peft_model.py#L1638-L1657)、[`tuners_utils.py` L1734](https://github.com/huggingface/peft/blob/ffbece50fa9bb146853a28e92e5cc4cb9f4a31af/src/peft/tuners/tuners_utils.py#L1734)）。 | **静默失效高危**：`lora_B` 初始为零，未加载成功的 adapter 前向输出与基座**完全一样**，用户以为“加载成功但没效果”。规避：键名严格按 4.1 公式生成；验证必须跑 8.2 的键集合与参数值断言。 |
| 键里带了 adapter 名 `.default`（直接 dump 了 `PeftModel.state_dict()` 的 LoRA 子集而未调 `get_peft_model_state_dict`） | 文件键形如 `...lora_A.default.weight`，而加载映射表里的 checkpoint 键不含 `.default`；仅当加载时传入的 `adapter_name` 恰好等于文件里写死的段名（默认是 `"default"`）时才能靠 `.get(k, k)` 透传碰巧对上模型真实参数名，换 adapter 名加载即失败（[`tuners_utils.py` L1721-L1734](https://github.com/huggingface/peft/blob/ffbece50fa9bb146853a28e92e5cc4cb9f4a31af/src/peft/tuners/tuners_utils.py#L1721-L1734)）。 | 导出时显式构造 `.lora_A.weight` / `.lora_B.weight` 键，**绝不**把训练时内存中的 `.lora_A.default.weight` 键直接写进文件。 |
| `adapter_config.json` 漏写 `r` 或 `lora_alpha`（照抄 `checkpoint.md` 两字段最小示例） | 取默认 `r=8`、`lora_alpha=8`。`r` 不符时默认抛 `load_state_dict` 形状不匹配 `RuntimeError`（因为 `ignore_mismatched_sizes` 默认 False，[`save_and_load.py` L690-L692、L724](https://github.com/huggingface/peft/blob/ffbece50fa9bb146853a28e92e5cc4cb9f4a31af/src/peft/utils/save_and_load.py#L690-L724)）；但 `lora_alpha` 不符**永远不报形状错误**。 | **静默算错高危**：`alpha` 错了只改变缩放比例。规避：显式写 `r` 和整数 `lora_alpha`，并用 8.2 的 `ΔW` 逐层数值断言验证。 |
| 开启 `ignore_mismatched_sizes=True` 加载 LoRA | `set_peft_model_state_dict` 调 `_find_mismatched_keys` 把形状不匹配的 checkpoint 条目**删掉**再 `load_state_dict(strict=False)`（只 warning，[`save_and_load.py` L413-L442、L690-L692](https://github.com/huggingface/peft/blob/ffbece50fa9bb146853a28e92e5cc4cb9f4a31af/src/peft/utils/save_and_load.py#L413-L442)）。 | 部分层保留初始 A/B 而其余层加载训练值，模型能跑但行为不可预期。**加载/验收 LoRA 永远不要传 `ignore_mismatched_sizes=True`**。 |
| 把 `lora_alpha / r` 预乘进 A 或 B，或者 A/B 因子方向写反、做了转置 | PEFT 存的是未缩放原始因子，前向和 merge 都再乘一次 `scaling`（[`lora/layer.py` L1243-L1244、L1279](https://github.com/huggingface/peft/blob/ffbece50fa9bb146853a28e92e5cc4cb9f4a31af/src/peft/tuners/lora/layer.py#L1243-L1279)）。转置在非方阵层触发 shape error，但预乘 scaling **不报任何错**。 | 存储保持纯 A `(r, in)` 与纯 B `(out, r)`；scaling 只在配置 `lora_alpha` 和 `r` 中表达一次。 |
| `fan_in_fan_out` 误设为 `true` | 合并时 `transpose(B @ A, True)` 把 `ΔW` 转置（[`lora/layer.py` L1243](https://github.com/huggingface/peft/blob/ffbece50fa9bb146853a28e92e5cc4cb9f4a31af/src/peft/tuners/lora/layer.py#L1243)、[`other.py` L1375-L1381](https://github.com/huggingface/peft/blob/ffbece50fa9bb146853a28e92e5cc4cb9f4a31af/src/peft/utils/other.py#L1375-L1381)）。 | 对 `nn.Linear` 多数非方阵层在 merge 时报 shape 错，方阵层则静默转置。固定 `false`。 |
| `target_modules` 写成字符串当子串匹配（如 `"q_proj"`），或 list 里写 `"proj"`、`"q"` 等不带点边界的短串 | `str` 走 `re.fullmatch`（`"q_proj"` 匹配不到 `model.layers.0.self_attn.q_proj`）；list 走 `key in list` 或 `key.endswith("." + t)`（`"proj"` 匹配不到 `.q_proj`，`"q"` 也匹配不到 `.q_proj`）。若匹配为空而模型类型又无默认或空目标，注入模块数与预期不符。 | Phase 1 导出显式后缀 list（如 `"q_proj"`），需要正则时写 `".*q_proj"`。验收断言“注入的 `LoraLayer` 集合 == 训练时目标模块集合”。 |
| 训练时用了 `init_lora_weights="pissa"` / `"olora"` 等改基座的初始化，直接按普通 LoRA 导出 A/B 合并 | 这类 adapter 的 `ΔW` 是相对于**被初始化过程修改过的基座 `W_init'`** 的增量；PEFT 加载时会再次执行该初始化去改基座（[`lora/layer.py` L300-L329](https://github.com/huggingface/peft/blob/ffbece50fa9bb146853a28e92e5cc4cb9f4a31af/src/peft/tuners/lora/layer.py#L300-L329)），而外部工具若把 A/B 直接加到**原始预训练 `W_base`** 上就少算了基座本身的改动（[`peft_model.py` L318-L327](https://github.com/huggingface/peft/blob/ffbece50fa9bb146853a28e92e5cc4cb9f4a31af/src/peft/peft_model.py#L318-L327)）。 | Phase 1 固定 `init_lora_weights: true`（B 置零、A 标准随机），基座权重始终不变。Zerus 内部训练若将来引入其他初始化，导出前也必须满足“原始基座 `W_base` 不变”这一前提。 |
| `bias != "none"`、`lora_bias=True` 或 `modules_to_save` 非空 | checkpoint 多出 bias 或整层权重键；`bias` 非 none 时 `disable_adapter()` 不等于基座（[`lora/config.py` L714-L717](https://github.com/huggingface/peft/blob/ffbece50fa9bb146853a28e92e5cc4cb9f4a31af/src/peft/tuners/lora/config.py#L714-L717)）；`lora_bias=True` 遇到无 bias 的基座层 merge 报错。 | Phase 1 固定 `bias: "none"`、`lora_bias` 省略/false、`modules_to_save: null`。 |
| 拿错基座模型加载 adapter（例如层数/隐藏维/kv 头数不同） | `PeftModel.from_pretrained(base, adapter_dir)` 不检查 `base` 是否等于配置里的 `base_model_name_or_path`；键名对得上的层会正常灌入，维度不同的层报 shape 错（若层数更少则多余键只 warning）。 | 验收记录并核对基座 repo id + `revision` + 关键 config 维度（`num_hidden_layers`、`hidden_size`、`num_attention_heads`、`num_key_value_heads`、`intermediate_size`）。 |
| 非默认 adapter 名导致文件落在子目录，或目录里只有 `adapter_model.bin` 而 loader 找 safetensors | PEFT `load_peft_weights` 在本地会先查 `safetensors` 再查 `bin`，不会找不到 `bin`（[`save_and_load.py` L781-L786](https://github.com/huggingface/peft/blob/ffbece50fa9bb146853a28e92e5cc4cb9f4a31af/src/peft/utils/save_and_load.py#L781-L786)）；但若文件放进了 `<dir>/<non-default-name>/` 而调用方没传 `subfolder`，根目录没有 `adapter_config.json` 就会直接报 `Can't find 'adapter_config.json'`（[`config.py` L284-L292](https://github.com/huggingface/peft/blob/ffbece50fa9bb146853a28e92e5cc4cb9f4a31af/src/peft/config.py#L284-L292)）。 | 统一默认 adapter 名 `"default"`，文件放导出目录根部。 |
| 对第三方非 PEFT 命名格式（如带 `lora_up`/`lora_down`、`lora_unet_...` 扁平下划线名、或已含 `.default` 的 raw state_dict）直接改名前缀硬凑 | PEFT 的结构化 remap 以模型真实存在的 `lora_A`/`lora_B` 参数为基准反查键名；不匹配的文件键不会自动做 `up -> B`、`down -> A` 语义映射（`key_mapping` 只是额外的正则 `re.subn` 重命名映射，[`save_and_load.py` L855-L880](https://github.com/huggingface/peft/blob/ffbece50fa9bb146853a28e92e5cc4cb9f4a31af/src/peft/utils/save_and_load.py#L855-L880)）。 | Phase 1 只声明自家 Zerus 原生导出格式与 PEFT 标准 checkpoint 格式，不承诺自动转换 LyCORIS/kohya 格式；若未来提供转换工具，必须显式处理矩阵转置、命名与前缀剥离，并用本报告第 8 节方法验收。 |

---

## 8. 导出后由 PEFT 加载和合并的验证方法

验收分四层：**A. 文件与 JSON 静态自检（纯 Rust 可执行）** → **B. PEFT 严格加载与键/权重双向断言** → **C. 前向 logits 与逐层 `ΔW` 合并数学断言** → **D. `merge_and_unload` 产物与 Zerus 合并 Safetensors 的双向对齐与重载**。

### 8.1 A 层：文件与 JSON 静态自检（【建议】每次导出后自动执行，无需 Python）

在 Rust 侧用 `safetensors` crate（与训练引擎无关）和 `serde_json` 完成以下断言：

1. `adapter_config.json` 能被 UTF-8 JSON 解析；断言不变量：
   - `peft_type == "LORA"`、`task_type == "CAUSAL_LM"`；
   - `bias == "none"`、`fan_in_fan_out == false`、`use_rslora == false`、`use_dora == false`；
   - `modules_to_save` 为 `null`、`init_lora_weights == true`；
   - `lora_alpha` 为整数、`r` 为正整数，且与训练任务配置一致；
   - `target_modules` 为非空字符串数组（非 `null`、非正则字符串）；不存在 `runtime_config` 键。
2. `adapter_model.safetensors`：
   - header 可被 safetensors 解析，元数据 `format`（若写入）为 `"pt"`；
   - 文件键集合恰好是训练时确定的“基座相对模块名集合 `<rel>`”对应的 `base_model.model.<rel>.lora_A.weight` 与 `.lora_B.weight`，一一配对、无多余键（尤其没有 `.default` 段、没有 `.base_layer.` 段、没有 `lora_magnitude_vector`）；
   - 每个 `lora_A` 形状为 `[r, in_features]`，`lora_B` 形状为 `[out_features, r]`，其中 `in_features` 与 `out_features` 直接从**基座模型对应 Linear 层 `weight` 的 safetensors 形状**读出（不要手算 `hidden_size`，天然兼容 GQA 的 `HKV`）；注意基座 `weight` 在 HF safetensors 里形状为 `[out_features, in_features]`，所以 `lora_A.shape == [r, W.shape[1]]`、`lora_B.shape == [W.shape[0], r]`；
   - dtype 为 `F32`（或声明的 `BF16`），无 0 长度维度，所有元素有限（无 NaN/Inf，导出前在 Rust 侧扫描验证）；
   - 每个 `lora_B` 至少不全为零（训练后的非平凡性冒烟检查；若训练 0 步全零除外）。
3. 合并后的模型目录静态自检：
   - 存在 `config.json` 与 `model.safetensors`（或 `model.safetensors.index.json` 指向的所有分片文件均存在）；
   - 合并权重键集合与基座模型 safetensors 键集合完全一致（或满足 HF tied-weight 省略约定，由于 Phase 1 不动 embedding/lm_head，直接要求与基座键集合一致最严格）；
   - **不含任何含 `.lora_`、`lora_magnitude_vector` 或 `base_model.model.` 前缀的键**；
   - 非目标模块张量与基座张量 dtype、shape 完全一致且数值相等（建议直接对比字节或逐位值）；目标模块 `weight` 与基座 shape、dtype 一致，bias 与基座完全一致。

### 8.2 B–D 层：PEFT 加载、前向与合并验证脚本（【建议】验收环境执行）

环境建议（**【建议】**）：锁定 `peft==0.22.0` + `transformers==5.27.1`（对应本报告固定核对版本）+ 匹配 CUDA 的 `torch`（PEFT `v0.22.0` `setup.py` 写 `torch>=1.13.0`）。先跑 `dtype=torch.float32` 的严格数值测试，再跑 `dtype=torch.bfloat16` 的部署精度测试。

下面脚本故意采用**不依赖特定 PEFT 版本私有特性**的自检逻辑：
- 用 `peft_model.named_parameters()` 中的实际 `lora_A.default.weight`/`lora_B.default.weight` 反向推出标准 checkpoint 键名（逆运算就是 PEFT 自己的去 adapter 名规则），与 safetensors 文件键集合做**精确集合相等断言**，同时断言每个文件张量形状等于模型参数形状；
- 加载后再逐个比较“模型内 LoRA 参数值”与“文件张量值”，从数值上证明权重确实写进了参数、没有被静默跳过；
- 通过保存基座 `W0` 再比对合并后的 `W_merged - W0` 与 `s * B @ A`，直接验证 `r`、`lora_alpha`、`scaling`、合并矩阵乘法全部正确。

```python
# -*- coding: utf-8 -*-
"""
Zerus Phase 1 PEFT LoRA 互操作验收参考脚本
基线: peft==0.22.0, transformers==5.27.1 (亦兼容 PEFT >=0.8.0 的主要检查逻辑)
运行: python verify_peft_contract.py
"""
import json
import warnings
from pathlib import Path

import peft
import torch
from packaging.version import Version
from peft import PeftModel
from peft.tuners.lora.layer import LoraLayer
from safetensors import safe_open
from safetensors.torch import load_file
from transformers import AutoModelForCausalLM, AutoTokenizer

# ===== 按实际验收任务填写 =====
BASE_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"      # 或 "meta-llama/Llama-3.2-1B-Instruct"，必须与训练基座完全一致
BASE_REVISION = None                           # 若基座固定了 commit revision，这里写同一个 revision
ZERUS_ADAPTER_DIR = Path("./out/adapter")      # Zerus 导出的 PEFT adapter 目录
ZERUS_MERGED_DIR = Path("./out/merged")        # Zerus 导出的合并后 HF Safetensors 目录（如已生成）
EXPECTED_TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj"]  # 训练时约定的目标模块后缀
EXPECTED_R = 16
EXPECTED_ALPHA = 32
PROMPTS = [
    "Give a brief summary of low-rank adaptation.",
    "请用一句话解释什么是 LoRA 微调，并给出一个例子。",
]

# 建议起始容差（非 PEFT 官方保证值，需在目标模型与硬件上确认后固化到 CI）
FP32_W_ATOL, FP32_W_RTOL = 1e-5, 1e-5
FP32_LOGIT_ATOL, FP32_LOGIT_RTOL = 1e-4, 1e-4
BF16_W_ATOL, BF16_W_RTOL = 2e-2, 1e-2
BF16_LOGIT_ATOL, BF16_LOGIT_RTOL = 5e-2, 5e-2


def run_dtype(dtype: torch.dtype, strict_tol: bool):
    tag = str(dtype)
    print(f"\n=== 验证 dtype={tag} ===")
    adapter_cfg_path = ZERUS_ADAPTER_DIR / "adapter_config.json"
    cfg = json.loads(adapter_cfg_path.read_text(encoding="utf-8"))

    # ---------- A. JSON 与 safetensors 文件层检查 ----------
    assert cfg["peft_type"] == "LORA" and cfg["task_type"] == "CAUSAL_LM", cfg
    assert cfg.get("bias", "none") == "none", cfg
    assert cfg.get("fan_in_fan_out", False) is False, cfg
    assert cfg.get("use_rslora", False) is False, cfg
    assert cfg.get("use_dora", False) is False, cfg
    assert cfg.get("modules_to_save") is None, cfg
    assert "runtime_config" not in cfg, cfg
    assert cfg["r"] == EXPECTED_R and cfg["lora_alpha"] == EXPECTED_ALPHA, cfg
    assert isinstance(cfg["target_modules"], list) and cfg["target_modules"], cfg

    st_file = ZERUS_ADAPTER_DIR / "adapter_model.safetensors"
    assert st_file.is_file(), st_file
    with safe_open(str(st_file), framework="pt") as f:
        meta = f.metadata() or {}
        file_keys = set(f.keys())
    assert meta.get("format", "pt") == "pt", f"unexpected safetensors metadata: {meta}"
    tensors = load_file(str(st_file))
    for k in file_keys:
        assert ".default." not in k and "base_layer" not in k, f"bad key segment: {k}"
        assert k.endswith(".lora_A.weight") or k.endswith(".lora_B.weight"), f"non-LoRA key: {k}"
        assert k.startswith("base_model.model."), f"missing base_model.model. prefix: {k}"
        t = tensors[k]
        assert t.ndim == 2 and all(d > 0 for d in t.shape), (k, tuple(t.shape))
        assert torch.isfinite(t.float()).all(), f"non-finite values in {k}"

    # ---------- 加载基座并记录基座参考（注意 PeftModel.from_pretrained 会原地修改传入 model！） ----------
    load_kw = {"dtype": dtype}
    if BASE_REVISION:
        load_kw["revision"] = BASE_REVISION
    base = AutoModelForCausalLM.from_pretrained(BASE_MODEL, **load_kw).eval()
    tok = AutoTokenizer.from_pretrained(BASE_MODEL, **({"revision": BASE_REVISION} if BASE_REVISION else {}))

    enc = tok(PROMPTS, return_tensors="pt", padding=True, truncation=True, max_length=128).to(base.device)
    with torch.no_grad():
        logits_base = base(**enc).logits.float()

    # 基座内所有匹配 target_modules 的 nn.Linear 模块（与 PEFT list[str] 匹配规则一致）
    target_rel_names = set()
    W0 = {}
    for name, mod in base.named_modules():
        if isinstance(mod, torch.nn.Linear) and (
            name in cfg["target_modules"] or any(name.endswith("." + t) for t in cfg["target_modules"])
        ):
            target_rel_names.add(name)
            W0[name] = mod.weight.detach().clone()
    assert target_rel_names, "target_modules matched zero nn.Linear modules in base model"

    # ---------- B. PEFT 官方加载 + 版本无关的键/形状/数值双向断言 ----------
    peft_kwargs = {}
    if Version(peft.__version__.partition("@")[0]) >= Version("0.22.0"):
        peft_kwargs["strict_adapter_check"] = "error"

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        peft_model = PeftModel.from_pretrained(
            base, str(ZERUS_ADAPTER_DIR), adapter_name="default", is_trainable=False, **peft_kwargs
        )
        suspicious = [
            str(w.message) for w in caught
            if any(s in str(w.message).lower() for s in ("missing adapter", "unexpected adapter", "unexpected keyword argument"))
        ]
    assert not suspicious, f"unexpected PEFT load warnings: {suspicious}"
    assert type(peft_model).__name__ == "PeftModelForCausalLM", type(peft_model).__name__

    # 1) 实际注入的 LoraLayer 模块集合与训练目标一致
    injected_rel_names = {
        name.removeprefix("base_model.model.")
        for name, m in peft_model.named_modules()
        if isinstance(m, LoraLayer) and "default" in m.lora_A
    }
    assert injected_rel_names == target_rel_names, (
        f"injected target mismatch: only-in-model={injected_rel_names - target_rel_names}, "
        f"only-expected={target_rel_names - injected_rel_names}"
    )

    # 2) 由模型实际参数名反推 checkpoint 键名（与 get_peft_model_state_dict 的去 adapter 名规则互逆）
    model_lora_params = {
        name: p
        for name, p in peft_model.named_parameters()
        if (".lora_A." in name or ".lora_B." in name) and ".default." in name
    }
    expected_ckpt_to_param = {}
    for pname in model_lora_params:
        ckey = pname.replace(".lora_A.default.weight", ".lora_A.weight").replace(".lora_B.default.weight", ".lora_B.weight")
        expected_ckpt_to_param[ckey] = pname

    assert set(expected_ckpt_to_param) == file_keys, (
        f"checkpoint key set mismatch:\n"
        f"  missing in file: {sorted(set(expected_ckpt_to_param) - file_keys)[:10]}\n"
        f"  unexpected in file: {sorted(file_keys - set(expected_ckpt_to_param))[:10]}"
    )
    for ckey, pname in expected_ckpt_to_param.items():
        assert tuple(tensors[ckey].shape) == tuple(model_lora_params[pname].shape), (ckey, tensors[ckey].shape, model_lora_params[pname].shape)
        # 3) 参数值与文件张量一致（autocast_adapter_dtype=True 把 fp16/bf16 升到 fp32 后数值应完全相等）
        torch.testing.assert_close(
            model_lora_params[pname].detach().cpu().float(), tensors[ckey].float(), atol=0, rtol=0,
            msg=f"loaded param differs from file tensor: {ckey}",
        )

    # 4) 权重非零冒烟：确认不是全零 adapter
    b_norm_sum = sum(tensors[k].float().pow(2).sum().item() for k in file_keys if k.endswith(".lora_B.weight"))
    assert b_norm_sum > 0.0, "all lora_B tensors are zero (adapter is a no-op)"

    # ---------- C. 前向对齐与 merge_and_unload 数学断言 ----------
    peft_model.eval()
    with torch.no_grad():
        logits_peft = peft_model(**enc).logits.float()

    # 每个被注入模块的 forward 是 base_out + s*(B@A)x，未合并与合并在数学上等价
    # 也断言训练后 adapter 与纯基座输出有差异（非平凡权重）
    assert not torch.equal(logits_peft, logits_base), "LoRA output identical to base output despite non-zero B"

    merged = peft_model.merge_and_unload(safe_merge=True)  # safe_merge=True 额外做 NaN/Inf 检查
    assert not isinstance(merged, PeftModel)
    assert not any(isinstance(m, LoraLayer) for m in merged.modules()), "LoraLayer remained after merge_and_unload"
    assert not hasattr(merged, "peft_config"), "peft_config not cleaned on merged model"
    assert not getattr(merged, "_hf_peft_config_loaded", False), "merged model marked with _hf_peft_config_loaded"

    w_atol, w_rtol = (FP32_W_ATOL, FP32_W_RTOL) if strict_tol else (BF16_W_ATOL, BF16_W_RTOL)
    l_atol, l_rtol = (FP32_LOGIT_ATOL, FP32_LOGIT_RTOL) if strict_tol else (BF16_LOGIT_ATOL, BF16_LOGIT_RTOL)

    named = dict(merged.named_modules())
    for rel in sorted(target_rel_names):
        a = tensors[f"base_model.model.{rel}.lora_A.weight"].float().cpu()
        b = tensors[f"base_model.model.{rel}.lora_B.weight"].float().cpu()
        scaling = EXPECTED_ALPHA / a.shape[0]
        expected_w = (W0[rel].float().cpu() + scaling * (b @ a))
        actual_w = named[rel].weight.detach().float().cpu()
        try:
            torch.testing.assert_close(actual_w, expected_w, atol=w_atol, rtol=w_rtol)
        except AssertionError as e:
            raise AssertionError(f"Merged delta weight mismatch at layer {rel}: {e}") from e

    with torch.no_grad():
        logits_merged = merged(**enc).logits.float()
    torch.testing.assert_close(logits_merged, logits_peft, atol=l_atol, rtol=l_rtol)
    print(f"  [{tag}] PEFT merge & forward OK; max|peft-merged|={(logits_peft - logits_merged).abs().max().item():.3e}, "
          f"max|base-peft|={(logits_base - logits_peft).abs().max().item():.3e}")

    # 贪心下一步 token 一致冒烟（部署常见指标）
    next_base = logits_base[:, -1, :].argmax(dim=-1)
    next_peft = logits_peft[:, -1, :].argmax(dim=-1)
    next_merged = logits_merged[:, -1, :].argmax(dim=-1)
    assert torch.equal(next_peft, next_merged), f"greedy next-token differs peft vs merged: {next_peft} vs {next_merged}"
    print(f"  [{tag}] next-token peft vs merged match: {next_peft.tolist()} (base was {next_base.tolist()})")

    # ---------- D. PEFT 合并产物重载 & Zerus 合并 Safetensors 互相对齐 ----------
    peft_merged_dir = ZERUS_ADAPTER_DIR.parent / f"peft_merged_ref_{tag}"
    merged.save_pretrained(peft_merged_dir, safe_serialization=True)
    tok.save_pretrained(peft_merged_dir)
    reloaded_peft_merged = AutoModelForCausalLM.from_pretrained(peft_merged_dir, dtype=dtype).eval()
    with torch.no_grad():
        logits_reloaded_peft = reloaded_peft_merged(**enc).logits.float()
    torch.testing.assert_close(logits_reloaded_peft, logits_merged, atol=l_atol, rtol=l_rtol)

    if ZERUS_MERGED_DIR.is_dir():
        # Zerus Rust 侧写出的合并目录必须能被 HF 直接加载（验证 config、index/shard 命名、权重键名）
        zerus_merged_model = AutoModelForCausalLM.from_pretrained(ZERUS_MERGED_DIR, dtype=dtype).eval()
        with torch.no_grad():
            logits_zerus_merged = zerus_merged_model(**enc).logits.float()
        # 两条独立实现（Rust merge vs PEFT merge）在合并权重上应当数值接近：
        torch.testing.assert_close(logits_zerus_merged, logits_merged, atol=l_atol, rtol=l_rtol)
        torch.testing.assert_close(logits_zerus_merged, logits_peft, atol=l_atol, rtol=l_rtol)
        # 非目标层必须与纯基座 bit 级一致
        assert torch.equal(
            zerus_merged_model.get_input_embeddings().weight.detach().cpu(),
            reloaded_peft_merged.get_input_embeddings().weight.detach().cpu(),
        ), "Zerus merged embedding weights differ from base!"
        print(f"  [{tag}] Zerus merged directory loads via AutoModelForCausalLM and matches PEFT merge.")
    else:
        print(f"  [{tag}] ZERUS_MERGED_DIR not found, skipped Zerus merged cross-check.")


if __name__ == "__main__":
    run_dtype(torch.float32, strict_tol=True)
    if torch.cuda.is_available():
        run_dtype(torch.bfloat16, strict_tol=False)
```

**关于脚本与容差的几点说明（【事实】与【建议】分开）：**

- **【事实】** `PeftModel.from_pretrained(model, ...)` 的官方 docstring 明确写明传入的 `model` “may be modified inplace”（[`peft_model.py` L485-L486](https://github.com/huggingface/peft/blob/ffbece50fa9bb146853a28e92e5cc4cb9f4a31af/src/peft/peft_model.py#L485-L486)）。脚本在包装**之前**先计算 `logits_base` 并 clone 保存了目标层 `W0`，避免基座参照被原地替换后失效。
- **【事实】** 上面用 `Version(peft.__version__.partition("@")[0]) >= Version("0.22.0")` 判断是否传 `strict_adapter_check`：PEFT 的 dev 版本字符串形如 `0.23.0.dev0` 或 `1.0.0.dev0@<hash>`（`_get_peft_version` 会拼 `@git_hash`，[`config.py` L133-L152](https://github.com/huggingface/peft/blob/ffbece50fa9bb146853a28e92e5cc4cb9f4a31af/src/peft/config.py#L133-L152)），先去掉 `@...` 再交给 `packaging.version.Version` 解析不会抛 `InvalidVersion`。
- **【建议】容差依据**：FP32 分支下 `W_merged - W0` 是逐元素矩阵级断言（`atol=1e-5, rtol=1e-5` 对典型 `r=16` 低秩乘积在 FP32 累加下通常绰绰有余；若层维度极大或 alpha 很大，可放宽到 `atol=1e-4` 并打印实测最大误差）。logits 的容差需要给整条 Transformer 网络深度留误差累积空间，文中 `1e-4` / `5e-2` 是建议初始值，应通过跑真实 Qwen2/Llama 基线记录实测最大偏差后再在 CI 固化，避免拍脑袋阈值导致假失败。BF16 下额外用 greedy next-token 一致性与固定 prompt 生成冒烟测试作为语义级补充（地图 #1 本身也要求固定 Prompt 生成冒烟测试）。
- **【建议】** 上述验收只需在开发机或 CI 的 Python 环境执行（验收外部生态兼容性）；Zerus 自身 Rust 二进制和训练流程运行时不需要 Python。Rust 仓库内可以把 A 层静态自检做成纯 Rust 单元测试/集成测试（用合成的小矩阵已知 A、B、W 构造 safetensors，验证合并公式 `W + sBA` 与文件键形状规则），把 B–D 层作为发布前的跨生态验收任务。

---

## 9. 面向 Zerus Phase 1 规格的决策建议清单（供主 session 决策引用）

以下为**【建议】**汇总，便于后续 Training Engine API v0 / LoRA 模块与验收标准决策直接引用（本研究不直接修改地图的 `Decisions so far`）：

1. **契约锁定**：以 PEFT 稳定版 **`v0.22.0`**（commit `0ea6d96`）作为 Phase 1 LoRA 互操作的首要兼容基线；兼容性声明写成“符合 PEFT `v0.22.0` 加载与合并格式（兼容 PEFT >= 0.8.0 的标准 LoRA 读取路径）”，不绑定未固定的 PEFT `main`。
2. **配置字段最小集**：导出 `adapter_config.json` 至少包含 `peft_type="LORA"`、`task_type="CAUSAL_LM"`、`r`、`lora_alpha`、`lora_dropout`、`bias="none"`、`fan_in_fan_out=false`、`target_modules`（显式数组）、`use_rslora=false`、`use_dora=false`、`modules_to_save=null`、`init_lora_weights=true`、`inference_mode=true`，建议加 `base_model_name_or_path` 与 `rank_pattern={}`、`alpha_pattern={}`；省略 `lora_bias`、`peft_version` 与 `runtime_config`。
3. **target_modules 显式化**：Zerus 训练配置支持显式模块列表（推荐 Phase 1 默认 `["q_proj","k_proj","v_proj","o_proj"]` 或明确文档化的子集，不隐式继承 PEFT 的 `["q_proj","v_proj"]` 默认值）；若提供 `all-linear` 别名，在解析配置时即展开为明确的 7 个 Linear 后缀列表并写入落盘配置和 `adapter_config.json`。
4. **张量存储约定**：Rust 内部 `lora_A` 形状 `[r, in_features]`、`lora_B` 形状 `[out_features, r]`（与 PyTorch `nn.Linear.weight` 一致，`y += (B @ (A @ x)) * (alpha/r)`）；持久化 A、B 为未乘 scaling 的因子，scaling 在 forward 中显式乘。GQA 下 `k_proj`/`v_proj` 的 `out_features` 从基座 `weight.shape[0]` 取得，不写死 `hidden_size`。
5. **Adapter 导出**：默认 adapter 名 `"default"`，根目录写 `adapter_config.json` + `adapter_model.safetensors`（`metadata.format="pt"`，FP32 或 BF16 视训练主权重而定），键严格为 `base_model.model.<基座相对模块路径>.lora_{A,B}.weight`。与 Zerus 可恢复训练 Checkpoint（含优化器、Scheduler、RNG、数据游标）**分目录/分格式存放**，PEFT adapter 目录不塞训练状态。
6. **合并 Safetensors 导出**：由 Rust 独立完成 `W_merged = W_base + (lora_alpha / r) * (lora_B @ lora_A)`（内部 FP32 累加计算 delta），原样保留基座非目标权重与全部基座 bias，输出标准 HF safetensors（单文件 `model.safetensors` 或分片 + `model.safetensors.index.json`，`metadata.format="pt"`），连同基座干净 `config.json`、`generation_config.json`、tokenizer 文件一起输出；合并输出 dtype 与 `config.json` dtype 声明保持一致。
7. **验收标准纳入地图验收项**：
   - Rust 侧静态契约测试（键名、shape、无多余键、`config.json` 不变量、非目标层 bit-identical）；
   - 外部 Python 验收脚本通过：PEFT `v0.22.0` `PeftModel.from_pretrained`（零缺失/多余键警告 + 参数值与文件一致断言）、`merge_and_unload` 前后 logits 一致与逐层 `ΔW` 断言；
   - Zerus 导出的合并 Safetensors 目录被 `AutoModelForCausalLM.from_pretrained` 正常加载，且与 PEFT 合并结果 logits 在容差内一致、固定 Prompt 贪心生成一致。
