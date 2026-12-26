# GLM-5.3 Flash 训推一致性的代码改动对照与性能优化

## 概览

**12/26 最终选版**　沿用减层优化前的修复版 PyTorch 采样实现。四机固定 2,048 token 对照中，整步耗时 −4.19%，Rollout 耗时 +8.11%，一致版 10 步均严格零差。[性能表](../README.md#perf2k) · [实测版本与复算](../experiments/2026-12-26_01_glm53-45l-288e_4node-fixed-2k/README.md)

本文对照 GLM-5.3 Flash 的训练实现 **Slime / Megatron** 和推理实现 **SGLang / Ascend**。固定权重、图像、提示词和真实回复 token，两端分别前向计算，核对所选 token 的 FP32 对数概率（logprob）。

[历次定位与验收](#checks) · [12/21 门控修复](#gate32) · [四机训练适配](#memory32) · [八机基线与四机最终一致版的 32 步对比](#results32)

[12/22 四机自然采样 100 步](#results100) · [代码取舍](../experiments/2026-12-22_01_glm53-45l-288e_4node-pytorch-100/README.md#changes) · [日志与启动参数](../experiments/2026-12-22_01_glm53-45l-288e_4node-pytorch-100/README.md#launch)

各节保留原实验的实现说明和源码链接。标有 **12/21 当前实现** 的段落记录本次变动。模型修复与四机资源适配分开列出。

**2026-12-17 更新。** 当前全层实现以 12 月 16 日八机实跑的 `f16snap` 为准。推理侧把 KDA 的 FP32 历史按值维分块，预填充直接读写请求槽，保存中间快照时只计算一次前缀。训练侧在单层激活重算中复用 KDA、稀疏注意力和 MoE 的对齐前向结果，保留原生可微分支。八机五步和双机续训前 50 步的日志均为 **`logpdiff=0`**。[当前源码索引](#snapshot) · [运行配方](#recipe16) · [性能对比](#perf16)

**2026-12-21 更新。** 训练端修复了 KDA 输出门控在反向求导前覆盖输入的问题。四机一致版 32 步的日志分差均为零。本次基线为八机原生版，含 SGLang PR #56222。[代码路径](#gate32) · [运行配置](#recipe32) · [完整实验记录](../experiments/2026-12-20_01_glm53-45l-288e_4node-vs-8node/README.md)

**证据范围。** 11 月 27 日八机对初始策略及两次权重同步后的策略做过逐 token 审计，384 条回复、464,535 个有效回复 token 的 FP32 位差数均为 0。同期独立 601 题评测中，原生答对 455 题，一致版答对 454 题。12 月的整步日志记录平均绝对差，未对新快照重做这两项完整审计。[逐 token 审计][audit] · [训练指标][trainsteps] · [配对答题结果][quality]

**本次验证范围。** 12 月 20–21 日比较两版各自的前 32 步。在线训练奖励和每步日志分差单独报告，未重跑 11 月的独立验证集与逐 token 位型审计。

| 模块 | 训练侧改了什么 | 推理侧改了什么 | 主要对齐方向 |
|---|---|---|---|
| [1. 视觉编码器](#vision) | 残差归一化与视觉注意力复用推理 BI 前向，二维 RoPE 复用推理建表 | 沿用视觉块、注册的 BI 算子及旋转表 | 训练采用推理已有实现 |
| [2. KDA 线性注意力](#kda) | 每条样本独立递推，重算时复用短卷积和归一化前的 BF16 值 | 四点窗口合批、FP32 分块、直接 prefill、快照续算 | 保留请求边界、BV32 运算顺序和舍入点 |
| [3. Indexer 与稀疏注意力](#sparse) | 共用投影和分页前向，重算时复用冻结索引与对齐输出 | 共用投影，修正压缩键写入和前缀恢复 | 固定索引顺序和页布局 |
| [4. FFN / MoE](#moe) | 层内复用专家权重，等长收集，避免重复分发和重算 | 路由按训练顺序舍入，共享专家 TP1，小批量本地融合求和 | 保留 rank 0 加法和源 rank 累加次序 |
| [5. mHC、语言头与采样](#score) | 多流均值与词表 log-softmax 用 BI 实现 | 保留 BF16 语言头，采样与 prefill 重评分统一词表归约 | 双端分别计算自己的 logits 和分数 |
| [6. 反向与运行配方](#backward) | 单层重算保存对齐值，原生图承担反向 | BI 注册、确定性推理和 decode 图 | 区分运行配置和算子修改 |
| [7. 性能优化](#perf) | 减少重复对齐计算与嵌套重算 | 减少重复编译、状态搬运和前缀重放 | 分开报告设备、四层消融和八机整步 |
| [8.5 八机与四机对照](#results32) | [KDA 门控保留求导输入](#gate32)，[四机分块搬运梯度](#memory32) | 每个引擎保留 TP16 / Attention DP16 / EP16 | 将反向正确性、在线奖励和不同拓扑的耗时分开判断 |

### 验证范围与对照版本

| 项目 | 本文采用的范围 |
|---|---|
| 全量拓扑 | 45 层、288 个路由专家、每 token 激活 8 个，BF16。训练 64 卡，TP1 / PP4 / CP1 / DP16 / EP16 / ETP1，流水段为 12/11/11/11 层。推理为 4 个双机引擎，每引擎 16 卡，TP16 / Attention DP16 / EP16，模型 DP1，注意力实际 TP1。 |
| 八机验收负载 | 每步 16 道 Geo3K 题，每题 8 条回复。提示、回复、总上下文上限分别为 2,048、2,048、4,096 token。审计只统计有效回复位置，逐项核对框架差值、最大绝对差及 FP32 位差数。[实际配方][fullreport] · [审计原件][audit] |
| 12/01 历史对照 | 在四卡 4 层、保留 288 专家的模型上固定每步 32 条回复，每条 512 token。每项都以紧邻的已对齐版本为对照，结果见[第 8 章](#checks)。[实验设计][cross] · [交错配对][inter] |
| 12/14–16 性能实验 | 四层用 16 题 × 8 条 × 固定 2,048 输出 token 做消融。八机全层按 EOS 自然结束，最多 2,048 token。两种负载分别统计。 |
| 12/17 双机长跑 | 同一全层快照，训练 PP1 / DP16 / EP16，更新 mHC 混合参数与 LM Head，推理用一个双机引擎。本文固定分析前 50 步。 |
| [12/20–21 全层对照](#results32) | 八机基线使用 PP4 和 4 个引擎，四机最终一致版使用 PP2 和 2 个引擎。训练指标取第 1–32 步，性能取第 3–32 步。 |
| [12/22 全层 100 步](#results100) | 四机 PP2，PyTorch 自然采样。与同机原生 10 步及 12/20 八机基线 60 步分别比较。 |

<details>
<summary>代码版本、来源与术语</summary>

| 代码仓 | 改前提交 | 历史对齐或优化提交 | 代码职责 |
|---|---|---|---|
| Slime | `a772cc9` | `a372254` · [PR #19][pr-sl] | 模型插件、训练前向及反向、Actor 评分 |
| SGLang | `7a36e40` | `9d5900d` · [PR #15][pr-sg] | NPU 推理、请求状态、专家通信与采样 |
| slime-ascend | `cd5f8b2` | `279c29b` · [PR #6][pr-asc] | 两端运行开关、八机配方与恢复入口 |
| SGLang 解码优化 | 已达成一致的 `9d5900d` | `f3c0ec2` · [PR #16][pr-opt] | 12/01 新基线上两项 KDA 单 token decode 优化，附[实验源码指纹][opt-source] |

**12/17 版本记录**

**如何查代码。** 下文 GitHub 源码链接定位当时发布的实现。后续改动按运行快照的文件、函数和 SHA-256 标识，见[第 7 章](#snapshot)。`f16snap` 是快照名，权重仍为 BF16。日志仓原有实验附件截至 12 月 4 日，后续实测在第 8 章列出任务标识和数据，本次文档更新未附新源码或原始日志。

**12/21 增补。** 原始源码链接仍指向各次实验所用的实现。门控修复前后的文件指纹见[快照增补](#snapshot32)。本次补充[逐步数据](../experiments/2026-12-20_01_glm53-45l-288e_4node-vs-8node/steps.csv)、[参数摘录](../experiments/2026-12-20_01_glm53-45l-288e_4node-vs-8node/config.json)和[复算方法](../experiments/2026-12-20_01_glm53-45l-288e_4node-vs-8node/README.md#verify)。

**BI**（Batch Invariance，批次不变性）固定请求和权重，改变同批其他请求、顺序或批大小，检查该请求的输出。**PD**（Prefill/Decode 一致性）固定相同历史，在预填充和逐 token 解码到达同一位置时，检查输出及状态。**训推前向一致**固定策略与真实回复轨迹，比较训练 Actor 独立重算和推理 rollout 的分数。

**TP / PP / CP / DP / EP** 分别是张量、流水、上下文、数据和专家并行，**ETP** 是单个专家内部的张量并行。**rank** 是通信组内进程编号。一个推理引擎的 TP16、Attention DP16 和 EP16 在同一组 16 个 rank 上工作。**BF16 / FP32** 分别指脑浮点 16 位和单精度 32 位浮点格式。**RL** 是强化学习，**Actor** 是被更新的策略模型。**RMSNorm** 是均方根归一化。术语“升精”在本文指显式转为 FP32。

训练由 `--spec` 加载 `slime_plugins.models.glm5_next`。该目录的 `zero_mismatch/` 提供训练侧适配。其中有些函数直接导入 SGLang 的实现，因此读代码时要区分“在哪个进程执行”和“算子定义在哪个仓”。[训练模型入口][sl-model] · [层规格][sl-layer-spec] · [两端开关][asc-switch]

</details>

### 两端如何核对同一个 token

```mermaid
flowchart LR
    W["同一版本权重、图像、提示词"] --> R["SGLang rollout<br/>采样并记录回复 ID、logprob"]
    W --> A["Slime Actor<br/>用自己的权重独立前向"]
    R -->|"冻结实际回复 ID"| A
    R -->|"同一轨迹"| P["SGLang prefill 重评分<br/>用于区分 P 与 D"]
    R --> C["以请求和回复位置为键<br/>核对 FP32 位型"]
    P --> C
    A --> C
```

以下按模型执行顺序展开。每个改动都列出训练侧与推理侧的调用、对齐方向和代码位置。图中蓝色为训练、绿色为推理，虚线指向需要核对的张量或状态。图比较的是改动前的代码路径及已有参照实现。实际启用的开关以各次运行配方为准。结构参考 [DeepSeek V4.1 Flash 代码改动对照][reference]。

<a id="vision"></a>

## 1. 视觉编码器

Geo3K 的图像先经过视觉 Transformer。训练和推理若在这一段产生了不同的图像嵌入，即使后面使用相同的提示词和回复 ID，语言模型收到的输入也已不同。

<a id="p1-1"></a>

### 1.1 残差相加与 RMSNorm

**训练对齐推理 · BI。** 同一残差结果一份流向下一层，一份用于归一化。两条支路读到的值都需要核对。

- **训练侧修改点**　原先在视觉块里直接调用 `npu_add_rms_norm`。对齐分支改调 SGLang 的 `npu_add_rms_norm_batch_invariant`。它先显式算出模型精度的 `r = x + residual`，再把同一个 `r` 交给 `npu_rms_norm`，同时把 `r` 返回给残差支路。 [原调用][vis-old] → [训练适配][sl-vision-norm]
- **推理侧修改点**　视觉块仍调用 `self.norm2(x2d, residual=attn2d)`。在 NPU 批次不变模式下，相加与归一化由已有的 BI 封装实现。推理侧提供了训练要复用的计算顺序。 [视觉块][sg-vit-block] → [BI 封装][sg-bi-rms]

只比较归一化输出会漏掉残差支路的差异。定位时对同一图像位置分别比较 `r` 和 `norm(r)`。

*改前对照。*

```mermaid
flowchart TB
    accTitle: 1.1 残差相加与 RMSNorm的对照路径
    subgraph T["训练侧"]
        direction TB
        T1["视觉块的两个输入"] --> T2["融合 add_rms_norm"]
    end
    subgraph I["推理侧"]
        direction TB
        I1["视觉块的两个输入"] --> I2["BI 残差加法与 RMSNorm"]
    end
    T2 -.-> C["核对残差和归一化输出"]
    I2 -.-> C
    classDef train fill:#e7f1fa,stroke:#48718a,color:#172d3c
    classDef infer fill:#ebf4e9,stroke:#527851,color:#233727
    classDef check fill:#fff4dc,stroke:#997234,color:#3e321b
    class T1,T2 train
    class I1,I2 infer
    class C check
```

<a id="p1-2"></a>

### 1.2 视觉注意力前向与显式反向

**训练对齐推理 · BI。** 同一张图可以单独编码，也可以和其他图的 patch 一起打包。融合注意力的批次执行路径会影响浮点结果。

- **训练侧修改点**　原 `_VisionFIA.forward` 调用普通 `npu_fused_infer_attention_score`。对齐开关打开且输入为 BF16 时，改调 `npu_fused_infer_attention_score_batch_invariant`。Q、K、V、缩放系数与每张图的序列边界仍由训练提供。有梯度时，既有 `backward` 按图用保存的 Q/K/V 重算注意力，再求三者梯度。 [普通 FIA][fia-old] → [新前向与既有反向][sl-vision-fia-full]
- **推理侧修改点**　保留视觉注意力的 FIA（融合推理注意力）入口。批次不变模式把对应的 `torch_npu` 和 `torch.ops.npu` 调用绑定到 BI 实现。这里不需要另写一套推理注意力。 [视觉模型][sg-vision] · [NPU 算子注册][sg-bi-wiring]

验收时应保持图像、图中位置与单图边界相同，再改变同批其他图像。训练和推理各自计算这张图的输出。

*改前对照。*

```mermaid
flowchart TB
    accTitle: 1.2 视觉注意力前向与显式反向的对照路径
    subgraph T["训练侧"]
        direction TB
        T1["按图给出 Q、K、V"] --> T2["普通融合注意力"]
    end
    subgraph I["推理侧"]
        direction TB
        I1["按图给出 Q、K、V"] --> I2["BI 融合注意力"]
    end
    T2 -.-> C["比较同一图像位置的输出"]
    I2 -.-> C
    classDef train fill:#e7f1fa,stroke:#48718a,color:#172d3c
    classDef infer fill:#ebf4e9,stroke:#527851,color:#233727
    classDef check fill:#fff4dc,stroke:#997234,color:#3e321b
    class T1,T2 train
    class I1,I2 infer
    class C check
```

<a id="p1-3"></a>

### 1.3 二维 RoPE 的生成与查表

**训练对齐推理 · 训推前向。** 旋转位置编码（RoPE）用图像行、列坐标取正余弦系数。频率表在什么设备上、以什么精度生成，都会影响后续 Q/K。

- **训练侧修改点**　原先由训练视觉模块在 CPU 上计算逆频率 `inv_freq`，将其搬回模块所在设备，再沿训练路径生成位置系数。新 `Glm5NextVisionRotaryEmbedding` 在目标 NPU 上复用 SGLang 的 `RotaryEmbedding` 生成 FP32 正余弦表，转为 BF16 缓存，然后用 patch 的二维坐标查表并重组。模块迁移设备或改变精度时会重建缓存。 [原频率构造][old-vis-table] → [训练二维 RoPE 与缓存][sl-vision-rope]
- **推理侧修改点**　沿用视觉模型的 `get_rope` 和 `RotaryEmbedding` 建表路径。训练按同一规则取系数，推理仍独立编码图像。 [视觉 RoPE 调用][sg-vision] · [公共建表函数][sg-rope]

双机固定异常图片的复验中，仅替换训练侧位置表，就使三幅图的视觉输出恢复逐位一致。[双机记录][dualnew]

*改前对照。*

```mermaid
flowchart TB
    accTitle: 1.3 二维 RoPE 的生成与查表的对照路径
    subgraph T["训练侧"]
        direction TB
        T1["训练视觉频率生成器"] --> T2["按二维坐标取训练表"]
    end
    subgraph I["推理侧"]
        direction TB
        I1["SGLang 旋转位置编码"] --> I2["按二维坐标取推理表"]
    end
    T2 -.-> C["先比正余弦系数再比图像嵌入"]
    I2 -.-> C
    classDef train fill:#e7f1fa,stroke:#48718a,color:#172d3c
    classDef infer fill:#ebf4e9,stroke:#527851,color:#233727
    classDef check fill:#fff4dc,stroke:#997234,color:#3e321b
    class T1,T2 train
    class I1,I2 infer
    class C check
```

<details>
<summary>第 1 章源码索引 · 视觉编码器</summary>

| 改动点 | 训练侧源码或对照记录 | 推理侧源码或对照记录 |
|---|---|---|
| [1.1 残差相加与 RMSNorm](#p1-1) | [原调用][vis-old] → [训练适配][sl-vision-norm] | [视觉块][sg-vit-block] → [BI 封装][sg-bi-rms] |
| [1.2 视觉注意力前向与显式反向](#p1-2) | [普通 FIA][fia-old] → [新前向与既有反向][sl-vision-fia-full] | [视觉模型][sg-vision] · [NPU 算子注册][sg-bi-wiring] |
| [1.3 二维 RoPE 的生成与查表](#p1-3) | [原频率构造][old-vis-table] → [训练二维 RoPE 与缓存][sl-vision-rope] | [视觉 RoPE 调用][sg-vision] · [公共建表函数][sg-rope] |

</details>

<a id="kda"></a>

## 2. KDA 线性注意力

KDA（Kimi Delta Attention）为每个请求维护两类历史。短卷积保存每个通道最近三个投影值。递推则保存一张累积历史键值关系的矩阵，记作 `S`。分块前后，这两类历史都要对应同一请求和同一逻辑位置。

<a id="p2-1"></a>

### 2.1 Q、K、V 的因果短卷积

**训练对齐推理 · PD 输入。** 四点因果卷积只读取本通道的当前值和前三个值。训练把不同题目打包以后，题目之间仍有独立的历史边界。

**12/22 四机实跑。** `kda_slot_conv.py` 删除未调用的 `pack_history`、`unpack_history` 和 `canonical_sequence`。剩余顶层函数和类的语法树与旧版一致。跨槽卷积、历史状态读写和补齐槽保护保留。训练门控反向和推理 KDA 后端的代码指纹未变。[文件核对](../experiments/2026-12-22_01_glm53-45l-288e_4node-pytorch-100/code-comparison.json)

- **训练侧修改点**　原 `KimiDeltaAttention.forward` 分别做三次投影、三次训练短卷积，BF16 NPU 有 AscendC 路径。新 `project_and_convolve` 保留各自权重，把三个 `[B,T,C]` 投影沿通道拼成 `[B,T,3C]`，卷积权重按同一顺序拼接。按 `cu_seqlens` 切出每个请求后转为 `[B,3C,L]`，调服务侧 `causal_conv1d_fn_native`，最后拆回 Q、K、V 并还原头维。 [原训练前向][sl-old-attn] · [AscendC 短卷积][sl-old-conv] → [按序列拼拆][sl-kda-input]
- **推理侧修改点**　原 Ascend 后端分别用预填充和解码模式调用原生因果卷积。对齐预填充进入带请求边界和历史信息的 NPU 路径，初版对齐解码逐槽准备四点窗口，再做逐通道卷积与 SiLU。当前 decode 合批处理独立窗口，符合条件的 2、4、8 槽使用步幅 4，见 [7.2](#p7-2)。 [原 Ascend 路径][sg-old-prefill] → [预填充卷积][sg-p-conv] · [逐槽解码][slot-old]

例如两题 A、B 已拼在同一训练张量里，B 的第一个 token 应读“零、零、零、B₀”。沿通道合并 Q/K/V 可以减少派发，沿时间跨题执行则会把 A 的末尾带入 B。

**当前训练重算。** 在 BF16、64 头、头维 128、长度 1–4,096 且有单层重算记录时，`project_and_convolve` 按样本边界保存对齐卷积结果。重算核对模块、边界、设备和形状后取回，Q/K/V 原生卷积仍为梯度建图。

*改前对照。*

```mermaid
flowchart TB
    accTitle: 2.1 Q、K、V 的因果短卷积的对照路径
    subgraph T["训练侧"]
        direction TB
        T1["训练 Q、K、V 三路投影"] --> T2["三套训练短卷积"]
    end
    subgraph I["推理侧"]
        direction TB
        I1["请求投影与卷积历史"] --> I2["Ascend 预填充或解码卷积"]
    end
    T2 -.-> C["比较同一 token 各通道和历史"]
    I2 -.-> C
    classDef train fill:#e7f1fa,stroke:#48718a,color:#172d3c
    classDef infer fill:#ebf4e9,stroke:#527851,color:#233727
    classDef check fill:#fff4dc,stroke:#997234,color:#3e321b
    class T1,T2 train
    class I1,I2 infer
    class C check
```

<a id="p2-2"></a>

### 2.2 预填充、解码和训练使用同一递推顺序

**推理 P 对齐 D，训练对齐推理。** 预填充可以并行处理一段 token，解码每次通常只推进一个。两种算法即使满足同一递推公式，也可能在中间舍入处产生位差。

- **训练侧修改点**　原先用训练的 `chunk_kda`。最终 `shared_kda` 在启用对齐的 BF16 NPU 打包、CP1 路径上，按独立样本切片，给每条样本清零一个临时 FP32 状态槽，把自身的 Q/K/V 和原始门控 `a、b` 送入 `TritonKDAKernel.decode`。需要反传时仍构建原生训练图。 [原训练递推][sl-old-attn] → [训练分派][sl-new-attn] · [共享递推][sl-kda-recur]
- **推理侧修改点**　原生 Ascend prefill 在核外准备门控及归一化的 Q/K，再走 `chunk_kda_fwd`，算法内部分块为 64 token。早期对齐分支进入 `_zero_mismatch_prefill`，将每个请求本段长度 `L`、偏移 `[0,L]` 和真实状态槽交给 `TritonKDAKernel.decode`。decode 对单 token 传 `[0,1]`，两侧共用 Triton 递推核。当前全层分块路径中，prefill 直接调用 `fused_sigmoid_gating_delta_rule_update`，decode 由 `single_step` 按本地行数分派。两端保持相同的递推顺序，详见 [7.7](#p7-7)。 [原分块算法][sg-old-chunk] → [预填充分派][sg-p-guard] · [逐请求递推][sg-p-recur] · [decode 入参][sg-decode]

从单头看，先用遗忘门衰减旧状态，再用当前键 `k` 读出预测值，以写入门 `β` 加权“实际值减预测值”并更新状态，最后用查询 `q` 读取新状态。早期 FP32 布局为 `[槽, 值头, 值维, 键维]`。全层分块池按每头 4 个连续的 `[128 键, 32 值]` 块寻址。做逐位对照前先还原为同一逻辑布局。当前 BF16 输出相等时，也要比较状态位型，因为下一步还会读它。[递推计算][sg-recur] · [状态写回][sg-state]

以单头状态矩阵 `S` 的行表示键维、列表示值维，归一化后的键为 `k`，数学习惯下的一步为

$$
S'_t=\operatorname{diag}(\exp(g_t))S_{t-1},\qquad S_t=S'_t+k_t\big[\beta_t(v_t-{S'_t}^{\top}k_t)\big]^{\top},\qquad o_t=S_t^{\top}q_t .
$$

源码把状态池传给 `initial_state_source`，把请求槽号传给 `initial_state_indices`，把 token 起止偏移传给 `cu_seqlens`。公式写的是键维 × 值维，设备存储按值维 × 键维排布。[内核参数传递][sg-decode] · [更新与读出][sg-recur]

*改前对照。*

```mermaid
flowchart TB
    accTitle: 2.2 预填充、解码和训练使用同一递推顺序的对照路径
    subgraph T["训练侧"]
        direction TB
        T1["打包训练序列"] --> T2["chunk_kda"]
    end
    subgraph I["推理侧"]
        direction TB
        I1["在线预填充与解码"] --> I2["分块算法与状态递推两条路"]
    end
    T2 -.-> C["比较递推输出及 FP32 状态"]
    I2 -.-> C
    classDef train fill:#e7f1fa,stroke:#48718a,color:#172d3c
    classDef infer fill:#ebf4e9,stroke:#527851,color:#233727
    classDef check fill:#fff4dc,stroke:#997234,color:#3e321b
    class T1,T2 train
    class I1,I2 infer
    class C check
```

<a id="p2-3"></a>

### 2.3 分块续接与前缀快照

**推理状态管理 · PD。** 服务调度允许同一提示分多次进入 prefill，还允许下一请求命中已有前缀。恢复状态时，保存位置和恢复位置必须相同。

- **训练侧修改点**　打包重算仍以每条样本的起点作为零状态，沿冻结的 token ID 读完整前缀。训练用自己的临时状态，没有在线请求槽或前缀树。这一项的持久化代码在推理侧。 [训练临时状态槽][sl-kda-recur]
- **推理侧修改点**　预填充续块和解码都把同一个 `cache_indices` 传给递推核，`ssm_states` 持有状态池。当前分块路径对块内快照先计算到目标位置，复制实时槽到跟踪槽，再从实时槽接算后缀。非分块路径仍从块初状态复制到跟踪槽并重放前缀。目标在块末时直接复制最终状态。在线请求继续持有自己的卷积历史和 SSM。 [快照边界][sg-snapshot] · [块内重放和块末复制][sg-p-recur] · [解码状态入口][sg-decode]

**新请求的初态。** `_zero_mismatch_prefill` 仅对有效前缀长度为 0 且本段非空的请求清零对应 FP32 槽，避免复用槽位时读到上一请求的历史。缓存命中和后续分块保留已有状态。

例如一条 700-token 提示按 512 和 188 分两块。第二块读位置 511 后留下的状态，更新到位置 699。位置 699 的 logits 已给第一个回复 token 评分。decode 将这个已采样 token 作为位置 700 的输入，从同一槽再推进一步，给第二个回复 token 评分。这里的 512 是该配方每条注意力通道的调度预算。

*改前对照。*

```mermaid
flowchart TB
    accTitle: 2.3 分块续接与前缀快照的对照路径
    subgraph T["训练侧"]
        direction TB
        T1["从样本起点重算"] --> T2["读到指定逻辑位置"]
    end
    subgraph I["推理侧"]
        direction TB
        I1["分块推进并缓存前缀"] --> I2["按槽和跟踪点恢复"]
    end
    T2 -.-> C["比较同一前缀末尾的两类历史"]
    I2 -.-> C
    classDef train fill:#e7f1fa,stroke:#48718a,color:#172d3c
    classDef infer fill:#ebf4e9,stroke:#527851,color:#233727
    classDef check fill:#fff4dc,stroke:#997234,color:#3e321b
    class T1,T2 train
    class I1,I2 infer
    class C check
```

<a id="p2-4"></a>

### 2.4 输出门控 RMSNorm

**训练对齐推理 · 训推前向。** 递推输出还会归一化并经过输出门，然后才投影回隐藏维。这个输出门控制“读出多少”，递推中的遗忘门和写入门控制“保存什么”。

#### 12/16 及以前的实现

- **训练侧修改点**　原 `FusedRMSNormGated` 已封装过底层门控归一化函数。最终选择 `SharedGatedNorm`，用推理高层入口 `rms_norm_gated(..., activation="sigmoid")` 计算前向值。有梯度时，原训练门控归一化图接收上游梯度。 [原门控][sl-old-norm] → [选择新模块][sl-kda-norm-select] · [SharedGatedNorm][sl-kda-norm]
- **推理侧修改点**　模型继续调用已有的门控 RMSNorm。共用实现给 CUDA 的 PDL 检查增加 NPU 设备保护。对齐使用相同的输入布局、激活和输出写回行为。 [模型接入][sg-norm-model] · [公共封装][sg-norm-wrapper] · [输出缓冲区][sg-norm-buffer]

**重算前保存哪一个值。** `shared_kda` 在原地门控归一化之前用 `serving.detach().clone()` 保存独立的 BF16 副本。只用 `detach()` 会共享存储，重算可能读到已归一化的值并再次归一化。回放核对序列边界、形状、设备与类型，取出后仍用原生 `chunk_kda` 和门控分支求导。

对每个头，输出是 `RMSNorm(o) × sigmoid(z)`。`z = g_b_proj(g_a_proj(x))`。归一化、门函数、乘法的顺序都影响 `o_proj` 的输入。公共函数可复用输入缓冲，前向验收和梯度核验的边界见 6.2。

*改前对照。*

```mermaid
flowchart TB
    accTitle: 2.4 输出门控 RMSNorm的对照路径
    subgraph T["训练侧"]
        direction TB
        T1["递推输出与输出门"] --> T2["训练门控归一化封装"]
    end
    subgraph I["推理侧"]
        direction TB
        I1["递推输出与输出门"] --> I2["服务侧门控 RMSNorm"]
    end
    T2 -.-> C["比较送入输出投影的值"]
    I2 -.-> C
    classDef train fill:#e7f1fa,stroke:#48718a,color:#172d3c
    classDef infer fill:#ebf4e9,stroke:#527851,color:#233727
    classDef check fill:#fff4dc,stroke:#997234,color:#3e321b
    class T1,T2 train
    class I1,I2 infer
    class C check
```

<a id="gate32"></a>

#### 12/21 当前实现 · 保留反向需要的原始输入

**修改位置**　`slime_plugins/models/glm5_next/zero_mismatch/kda.py` 的 `SharedGatedNorm.forward`。

原实现先在 `torch.no_grad()` 中调用推理门控，再通过 `ServingValue.apply` 将前向值与训练图连接。推理函数可以原位写回 `x`，因此后续训练图可能拿到已归一化、已门控的值。即使推理和训练返回相同的前向分数，反向也可能在错误的输入上求导。

| 调用条件 | 12/21 实际路径 | 对输入与梯度的影响 |
|---|---|---|
| NPU 已开启梯度记录，且 `x`、`gate`、`weight` 至少一项需要求导 | 直接调用训练融合实现 `super().forward(x, gate)` | 独立写出结果，保留归一化前的输入和 RMS 倒数，供反向使用 |
| NPU 关闭梯度记录，或三项均无需梯度 | 沿用 `rms_norm_gated` 和 sigmoid 激活 | 保留推理路径及其原位写回行为 |
| 非 NPU | 沿用父类实现 | 路径不变 |

本次修改仅涉及输出门控。KDA 递推与门控前 BF16 副本的使用方式见 [6.2 反向](#p6-2) 和 [7.8 重算](#p7-8)。局部回归中，84/84 例前向输出与推理参考逐位一致，144/144 个应返回的梯度与训练参考逐位一致。[回归条件及范围](../experiments/2026-12-20_01_glm53-45l-288e_4node-vs-8node/README.md#kda)

<details>
<summary>第 2 章源码索引 · KDA 线性注意力</summary>

| 改动点 | 训练侧源码或对照记录 | 推理侧源码或对照记录 |
|---|---|---|
| [2.1 Q、K、V 的因果短卷积](#p2-1) | [原训练前向][sl-old-attn] · [AscendC 短卷积][sl-old-conv] → [按序列拼拆][sl-kda-input] | [原 Ascend 路径][sg-old-prefill] → [预填充卷积][sg-p-conv] · [逐槽解码][slot-old] |
| [2.2 预填充、解码和训练使用同一递推顺序](#p2-2) | [原训练递推][sl-old-attn] → [训练分派][sl-new-attn] · [共享递推][sl-kda-recur] | [原分块算法][sg-old-chunk] → [预填充分派][sg-p-guard] · [逐请求递推][sg-p-recur] · [decode 入参][sg-decode] |
| [2.3 分块续接与前缀快照](#p2-3) | [训练临时状态槽][sl-kda-recur] | [快照边界][sg-snapshot] · [块内重放和块末复制][sg-p-recur] · [解码状态入口][sg-decode] |
| [2.4 输出门控 RMSNorm](#p2-4) | [原门控][sl-old-norm] → [选择新模块][sl-kda-norm-select] · [SharedGatedNorm][sl-kda-norm] | [模型接入][sg-norm-model] · [公共封装][sg-norm-wrapper] · [输出缓冲区][sg-norm-buffer] |
| [2.4 · 12/21 当前实现](#gate32) | `SharedGatedNorm.forward` 根据求导需要选择入口 · [修复文件指纹](../experiments/2026-12-20_01_glm53-45l-288e_4node-vs-8node/provenance.json) | 无梯度路径保留[推理门控][sg-norm-wrapper] |

</details>

<a id="sparse"></a>

## 3. Indexer、压缩键缓存与稀疏注意力

Indexer 先给历史位置评分并筛选候选，稀疏注意力再读取入选位置的 KV（键和值）。先核对候选 ID、再核对读出的 KV，可以分辨误差产生在“选哪些位置”还是“怎样计算注意力”。

<a id="p3-1"></a>

### 3.1 Indexer 的 Q、K 与压缩门投影

**两端共用 BI 矩阵乘。** 训练一次处理很多 token，在线解码可能只有一行。相同线性投影若按行数进入不同的矩阵乘实现，误差可能在选池之前就已产生。

- **训练侧修改点**　原先分别调用 `nn.Linear` 等训练投影。对齐分支把 Q、K 和压缩门的输入送到公共 `project_rows`，整理成连续二维行，用同一入口处理转置权重，再恢复原形状。K 仍执行 FP32 LayerNorm，结果转回模型精度。 [原训练索引器][sl-old-index] → [训练接入][sl-index]
- **推理侧修改点**　原先经 `ReplicatedLinear` 等推理线性层执行。目标 NPU 分支改接同一个 `project_rows`，最终使用 `npu_mm_batch_invariant`。在线缓存仍由推理维护。 [原推理索引器][sg-old-index-forward] → [推理接入][sg-index] · [共用 BI 投影][sg-index-common]

Q 决定查询方向，压缩门决定历史键在池中的权重。只对齐最终 Top-K 无法修复它们输入侧已经产生的位差。

*改前对照。*

```mermaid
flowchart TB
    accTitle: 3.1 Indexer 的 Q、K 与压缩门投影的对照路径
    subgraph T["训练侧"]
        direction TB
        T1["训练 nn.Linear"] --> T2["查询、键与压缩门"]
    end
    subgraph I["推理侧"]
        direction TB
        I1["推理 ReplicatedLinear"] --> I2["查询、键与压缩门"]
    end
    T2 -.-> C["比较三组投影及归一化后的 K"]
    I2 -.-> C
    classDef train fill:#e7f1fa,stroke:#48718a,color:#172d3c
    classDef infer fill:#ebf4e9,stroke:#527851,color:#233727
    classDef check fill:#fff4dc,stroke:#997234,color:#3e321b
    class T1,T2 train
    class I1,I2 infer
    class C check
```

<a id="p3-2"></a>

### 3.2 每头打分权重的投影、缩放和舍入

**两端共用 BI 矩阵乘。** 每个查询头对最终索引分数的贡献有独立权重。接近筛选阈值的两个历史位置可能只相差最后几个有效位。

- **训练侧修改点**　原生已用 FP32 线性投影计算头权重，乘 `1/√H` 后转 BF16，`H` 是参与缩放的头数。改为 `project_head_weights`，保留缩放和类型转换的位置，投影改走公共行矩阵乘。 [原头权重][sl-old-index] → [训练调用][sl-index] · [选池][sl-index-topk]
- **推理侧修改点**　原先在推理索引器里独立完成同样的 FP32 投影、缩放和转型。现在同样进入 `project_head_weights`。后续池评分仍按索引器的打分规则处理头维缩放与候选。 [原投影][sg-old-index-linear] → [共享投影与缩放][sg-index-common] · [推理选池][sg-index-topk]

排查时先固定 Q、K 比较每头权重，再比较候选 ID。公式相同只说明实数运算相同，实际调用与舍入位置仍需核验。

*改前对照。*

```mermaid
flowchart TB
    accTitle: 3.2 每头打分权重的投影、缩放和舍入的对照路径
    subgraph T["训练侧"]
        direction TB
        T1["训练独立的 FP32 投影"] --> T2["缩放后转 BF16"]
    end
    subgraph I["推理侧"]
        direction TB
        I1["推理独立的 FP32 投影"] --> I2["缩放后转 BF16"]
    end
    T2 -.-> C["比较头权重再核对入选 ID"]
    I2 -.-> C
    classDef train fill:#e7f1fa,stroke:#48718a,color:#172d3c
    classDef infer fill:#ebf4e9,stroke:#527851,color:#233727
    classDef check fill:#fff4dc,stroke:#997234,color:#3e321b
    class T1,T2 train
    class I1,I2 infer
    class C check
```

<a id="p3-3"></a>

### 3.3 K-pool 单 token 写入与压缩地址

**推理侧 · PD。** K-pool 把相邻 K 个 token 的 Indexer 键压缩为一个代表键。增量解码必须在组闭合时读齐本组，且写入该请求页表指定的位置。

- **训练侧修改点**　训练保留按独立样本生成池化键和选择候选的前向。训练可一次看到本段输入，给在线逐 token 写入提供对照值。 [训练池选择入口][sl-index-topk]
- **推理侧修改点**　原 decode 调 `kpool_decode_update_and_maybe_write_cache`。最终 BF16 单 token 分支用 `K+1` 个环形尾槽保存键和压缩分数，将请求槽索引转为 `int64`，显式求出目标缓存行，再调 `kpool_write_tail_and_maybe_compress`。先写当前 token，组闭合时加池内位置偏置、按通道做组内 softmax，再加权汇总键。 [原增量写入][old-sg-pool] → [尾环分配][sg-tail] · [写入与地址计算][sg-kpool] · [请求状态和压缩缓存][sg-kpool-storage]

以 K=4、每页装两个代表键为例。位置 4、5、6、7 的原键和分数写入五槽环的 4、0、1、2。组闭合后只把一个代表键写进压缩缓存。若逻辑页 0 映射到物理页 7，则第 1 号池写入展平行 `7×2+1=15`。注意力自己的 KV 页仍保存各 token 的表示，供选中后读取。

*改前对照。*

```mermaid
flowchart TB
    accTitle: 3.3 K-pool 单 token 写入与压缩地址的对照路径
    subgraph T["训练侧"]
        direction TB
        T1["按样本生成池化键"] --> T2["比较完整池的结果"]
    end
    subgraph I["推理侧"]
        direction TB
        I1["原 decode 增量写入"] --> I2["在线尾槽及压缩键缓存"]
    end
    T2 -.-> C["核对本组的四个输入和代表键地址"]
    I2 -.-> C
    classDef train fill:#e7f1fa,stroke:#48718a,color:#172d3c
    classDef infer fill:#ebf4e9,stroke:#527851,color:#233727
    classDef check fill:#fff4dc,stroke:#997234,color:#3e321b
    class T1,T2 train
    class I1,I2 infer
    class C check
```

<a id="p3-4"></a>

### 3.4 Radix 前缀复用与压缩页边界

**推理侧 · PD。** 前缀树复用旧请求的历史。对混合注意力模型，一个可复用的前缀还需要同位置的 KDA 状态和完整的压缩缓存页。

- **训练侧修改点**　训练独立重算同一前缀，没有跨请求前缀缓存。验证时可用固定前缀从头算出的状态和候选键作为参照。 [训练参考前向][sl-kda-recur] · [训练选池][sl-index-topk]
- **推理侧修改点**　原实现先取最后跟踪长度，完成请求时才另选快照。最终版在启用额外状态缓冲时为已完成请求先选出可用快照及其 `cache_len`，进行中请求取实际跟踪长度。然后统一检查该长度是否落在 `index_kpool × index_page_size` 的完整压缩页边界，满足条件后才插入 Radix 树。块内快照按 [2.3](#p2-3) 的规则生成。当前分块池直接保存前缀终点状态。 [原前缀插入][old-sg-radix] → [快照选择][sg-snapshot] · [插入时检查][sg-radix] · [页对齐长度计算][sg-radix-page]

若已经对外声明可复用前 512 个 token，而保存的 SSM 对应更短前缀，后续会从错误的历史状态继续计算。检查实际快照长度可在复用前发现这类错位。

*改前对照。*

```mermaid
flowchart TB
    accTitle: 3.4 Radix 前缀复用与压缩页边界的对照路径
    subgraph T["训练侧"]
        direction TB
        T1["完整前缀输入"] --> T2["从头独立重算"]
    end
    subgraph I["推理侧"]
        direction TB
        I1["Radix 记录可复用前缀"] --> I2["恢复递推和压缩缓存"]
    end
    T2 -.-> C["同时核对状态位置和有效压缩页"]
    I2 -.-> C
    classDef train fill:#e7f1fa,stroke:#48718a,color:#172d3c
    classDef infer fill:#ebf4e9,stroke:#527851,color:#233727
    classDef check fill:#fff4dc,stroke:#997234,color:#3e321b
    class T1,T2 train
    class I1,I2 infer
    class C check
```

<a id="p3-5"></a>

### 3.5 训练稀疏注意力改走分页 KV 前向

**训练对齐推理 · 训推前向。** 两端可能选中了同一组 token，却用不同的 KV 内存布局和模式进入稀疏注意力算子。

- **训练侧修改点**　原 `npu_sparse_flash_attention` 用打包 `TND` 布局和 `sparse_mode=0`。最终按序列把有效索引换算为样本内位置，保持顺序并移走无效项，把 KV 整理为 `[页数,64,1,维度]` 并构造 `block_table`。Q 仍为 TND，KV 改用 `PA_BSND`，参数为 `sparse_mode=3`、`attention_mode=2`。训练保留原生梯度路径。 [原训练算子][sl-old-sfa] → [索引整理][sl-sfa-compact] · [分页前向及梯度桥接][sl-sfa]
- **推理侧修改点**　推理继续用已有的分页稀疏注意力，根据本请求的页表和稀疏索引访问缓存。训练复用它的算子分支，输入由训练激活临时构造。 [服务分页算子][sg-paged-sfa]

**当前训练重算。** `attention.py` 在 CP1、BF16 NPU、长度不超过 4,096 且无 dropout 的匹配路径保存冻结 Indexer 的索引。`training_sparse_attention` 同时保留分页前向输出。重算先检查层、打包对象、Q/KV 形状和样本边界，再取回这两项。原生稀疏注意力仍为 Q/KV 建图，未缓存可训练投影的脱离梯度副本。

例如第二条样本在打包缓冲区从第 100 行开始，候选全局行 105 对应样本内位置 5。传入分页算子的应是位置 5 和这条样本的页表。训练的 64 是临时页长，与服务调度的 512-token 预填充预算分别控制不同对象。

*改前对照。*

```mermaid
flowchart TB
    accTitle: 3.5 训练稀疏注意力改走分页 KV 前向的对照路径
    subgraph T["训练侧"]
        direction TB
        T1["打包的 TND 查询与 KV"] --> T2["稀疏模式 0"]
    end
    subgraph I["推理侧"]
        direction TB
        I1["查询、KV 页和页表"] --> I2["分页稀疏注意力"]
    end
    T2 -.-> C["按同一逻辑位置比较读到的 KV 和输出"]
    I2 -.-> C
    classDef train fill:#e7f1fa,stroke:#48718a,color:#172d3c
    classDef infer fill:#ebf4e9,stroke:#527851,color:#233727
    classDef check fill:#fff4dc,stroke:#997234,color:#3e321b
    class T1,T2 train
    class I1,I2 infer
    class C check
```

<details>
<summary>第 3 章源码索引 · Indexer、压缩键缓存与稀疏注意力</summary>

| 改动点 | 训练侧源码或对照记录 | 推理侧源码或对照记录 |
|---|---|---|
| [3.1 Indexer 的 Q、K 与压缩门投影](#p3-1) | [原训练索引器][sl-old-index] → [训练接入][sl-index] | [原推理索引器][sg-old-index-forward] → [推理接入][sg-index] · [共用 BI 投影][sg-index-common] |
| [3.2 每头打分权重的投影、缩放和舍入](#p3-2) | [原头权重][sl-old-index] → [训练调用][sl-index] · [选池][sl-index-topk] | [原投影][sg-old-index-linear] → [共享投影与缩放][sg-index-common] · [推理选池][sg-index-topk] |
| [3.3 K-pool 单 token 写入与压缩地址](#p3-3) | [训练池选择入口][sl-index-topk] | [原增量写入][old-sg-pool] → [尾环分配][sg-tail] · [写入与地址计算][sg-kpool] · [请求状态和压缩缓存][sg-kpool-storage] |
| [3.4 Radix 前缀复用与压缩页边界](#p3-4) | [训练参考前向][sl-kda-recur] · [训练选池][sl-index-topk] | [原前缀插入][old-sg-radix] → [快照选择][sg-snapshot] · [插入时检查][sg-radix] · [页对齐长度计算][sg-radix-page] |
| [3.5 训练稀疏注意力改走分页 KV 前向](#p3-5) | [原训练算子][sl-old-sfa] → [索引整理][sl-sfa-compact] · [分页前向及梯度桥接][sl-sfa] | [服务分页算子][sg-paged-sfa] |

</details>

<a id="moe"></a>

## 4. 前馈网络与混合专家

全量模型每个 MoE 层有 288 个路由专家，每个 token 选 8 个，另有共享专家。EP16 把路由专家分给 16 个组内进程（rank），每个持有 18 个完整专家。决定选谁、在本卡怎么算、跨卡如何加，是三个可分别核对的边界。

<a id="p4-1"></a>

### 4.1 路由器投影与 Top-8 权重

**推理对齐训练 · 训推前向。** 专家 ID 全相同也可能得出不同的 MoE 输出，因为每个专家的输出还要乘自己的路由权重。

- **训练侧修改点**　对齐前向以 BF16 激活和权重先得到 BF16 路由投影，然后把 logits 转 FP32，执行含校正偏置的 sigmoid Top-8 与权重归一化。训练给出了这一步的舍入顺序，`serving_forward_ep16` 使用 `npu_moe_gating_top_k` 选取专家和权重。 [训练 EP16 路由器与 Top-K][sl-ep16]
- **推理侧修改点**　原路径可以先把激活和权重都转 FP32，再做 `F.linear`。最终在本模型 BF16 路由分支中改为 `F.linear(hidden, weight).float()`。矩阵乘先产生模型精度的结果，之后才升精处理路由。Top-8 的选取规则保留。 [原投影][sg-old-router] → [最终 BF16 投影][sg-router]

固定第一处分歧处的输入后，原有 8 个已选专家权重中的 1 个不同，切换投影舍入位置后 8 个均相同。核对时应同时保存全局专家 ID 和浮点权重。[定位记录][fullreport]

*改前对照。*

```mermaid
flowchart TB
    accTitle: 4.1 路由器投影与 Top-8 权重的对照路径
    subgraph T["训练侧"]
        direction TB
        T1["BF16 激活与路由权重"] --> T2["BF16 投影后升精"]
    end
    subgraph I["推理侧"]
        direction TB
        I1["先提升激活与权重"] --> I2["FP32 路由投影"]
    end
    T2 -.-> C["逐项比较 Top-8 的 ID 和权重"]
    I2 -.-> C
    classDef train fill:#e7f1fa,stroke:#48718a,color:#172d3c
    classDef infer fill:#ebf4e9,stroke:#527851,color:#233727
    classDef check fill:#fff4dc,stroke:#997234,color:#3e321b
    class T1,T2 train
    class I1,I2 infer
    class C check
```

<a id="p4-2"></a>

### 4.2 EP16 的本地编号、分发与专家矩阵乘

**训练复用推理计算，推理修正本地参数。** 同一个全局专家 ID 在拥有它的 rank 上有本地编号。拿全局专家数初始化仅包含本地权重的计算，会混淆分桶和权重索引的范围。

- **训练侧修改点**　原生 Megatron `MoELayer` 自己分发、执行、合并。对齐模式构建 `AlignedMoELayer`，前向进入 `serving_forward_ep16`，按 EP 组收集 token 行。当前等长分块路径沿用外层已补齐的长度，直接收集各 rank 的块，其他路径仍先交换长度。用 `local_id = global_id − 18 × rank` 映射，仅本地范围 0–17 参与。随后执行路由分桶、`GroupedMatmul(w13)`、激活、`GroupedMatmul(w2)`，按路由权重将结果还原到 token 行。原生 MoE 图保留给反向。 [原生建层][sl-old-moe-builder] → [对齐建层][sl-moe-builder] · [前反向分派][sl-moe-entry] · [本地执行][sl-ep-local]
- **推理侧修改点**　原 dispatcher 已能映射本地 ID。最终对匹配的 BF16、288 专家、Top-8、EP16 组合，Ascend runner 用每卡 18 个专家初始化本地路由和分组计算。引擎仍通过自己的 dispatcher 把工作送到对应 rank。 [原 runner][old-sg-runner] → [本地布局检查][sg-local-ep-check] · [dispatcher][sg-dispatch] → [Ascend runner][sg-runner]

**当前训练实现。** `prepare_serving_weights` 在本层本次前向的分块循环外整理一次本地 FC1/FC2，所有 512-token 块共享这两组权重，下一次前向重新构造。等长收集只省去重复的长度交换，仍需汇集激活、分发专家和执行有序归约。[重算细节](#p7-8)

例如 rank 2 持有全局专家 36–53，某 token 选中全局 41 时，执行本卡第 5 组权重。比对某个专家输出前，应先确认 token 身份、全局 ID、本地行号三者一致。

*改前对照。*

```mermaid
flowchart TB
    accTitle: 4.2 EP16 的本地编号、分发与专家矩阵乘的对照路径
    subgraph T["训练侧"]
        direction TB
        T1["Megatron 全局路由"] --> T2["训练分发及专家层"]
    end
    subgraph I["推理侧"]
        direction TB
        I1["服务 dispatcher 映射到本地"] --> I2["原 runner 以全局数量初始化"]
    end
    T2 -.-> C["比较同一专家和同一 token 的局部输出"]
    I2 -.-> C
    classDef train fill:#e7f1fa,stroke:#48718a,color:#172d3c
    classDef infer fill:#ebf4e9,stroke:#527851,color:#233727
    classDef check fill:#fff4dc,stroke:#997234,color:#3e321b
    class T1,T2 train
    class I1,I2 infer
    class C check
```

<a id="p4-3"></a>

### 4.3 限幅 SwiGLU 的计算精度与融合入口

**两端共用 BF16 激活算子。** 每个专家的前馈层先生成 gate 和 up，再用门函数调制 up。在哪种精度下裁剪、在何处舍入，会影响下一层 down 投影。

- **训练侧修改点**　原路径可先把 gate/up 升至 FP32，分别执行限幅、`SiLU(gate) × up`，再回到 BF16。对齐路径直接在 BF16 输入上对 gate 作上限裁剪、对 up 作双边裁剪，按 gate、up 顺序拼回，调用 `npu_swiglu`。 [原训练激活][sl-old-swiglu] → [BF16 限幅与融合][sl-swiglu]
- **推理侧修改点**　原路由专家也有分步 FP32 计算，共享专家另有 `npu_clipped_swiglu` 入口。最终匹配分支采用与训练相同的 BF16 裁剪和 `npu_swiglu`。两端在进入 down 投影前有相同的舍入边界。 [原推理激活][sg-old-swiglu] → [路由专家][sg-swiglu] · [共享专家][sg-shared-activation]

*改前对照。*

```mermaid
flowchart TB
    accTitle: 4.3 限幅 SwiGLU 的计算精度与融合入口的对照路径
    subgraph T["训练侧"]
        direction TB
        T1["训练 gate 和 up"] --> T2["升精后分步激活"]
    end
    subgraph I["推理侧"]
        direction TB
        I1["推理 gate 和 up"] --> I2["路由与共享可走不同入口"]
    end
    T2 -.-> C["比较 down 投影之前的中间激活"]
    I2 -.-> C
    classDef train fill:#e7f1fa,stroke:#48718a,color:#172d3c
    classDef infer fill:#ebf4e9,stroke:#527851,color:#233727
    classDef check fill:#fff4dc,stroke:#997234,color:#3e321b
    class T1,T2 train
    class I1,I2 infer
    class C check
```

<a id="p4-4"></a>

### 4.4 共享专家从 TP16 分片切到完整 TP1

**推理配方选择，训练配套 · 推理质量。** 此处对照的是排查中的 TP16 共享专家候选。一个路由专家归哪张卡，和共享专家自己的矩阵是否切分，是两项独立配置。

- **训练侧修改点**　当配方启用完整共享专家时，对齐前向用完整的 gate/up/down 计算共享贡献，并由组内 rank 0 计入结果。训练还保留其他布局的路径，实际选择取决于运行开关。 [训练共享专家及加法分支][sl-ep16-add]
- **推理侧修改点**　TP16 候选把共享专家的中间维切成 16 份，各卡得出部分输出再相加。最终配方启用已有的 `SGLANG_SHARED_EXPERT_TP1=1`，各副本持完整投影权重。EP16 仍按每卡 18 个路由专家工作。 [共享专家构建][sg-shared] · [最终配方开关][asc-shared-tp1]

配对 Geo3K 601 题，TP16 候选答对 447 题，最终 TP1 版答对 454 题，原生答对 455 题。此项由独立答题质量选定。[候选与逐题结果][quality-root]

*改前对照（TP16 共享专家候选）。*

```mermaid
flowchart TB
    accTitle: 4.4 共享专家从 TP16 分片切到完整 TP1的对照路径
    subgraph T["训练侧"]
        direction TB
        T1["训练模拟共享投影切片"] --> T2["各分片贡献"]
    end
    subgraph I["推理侧"]
        direction TB
        I1["推理候选 TP16"] --> I2["分片输出后合并"]
    end
    T2 -.-> C["固定题集核对答题得分"]
    I2 -.-> C
    classDef train fill:#e7f1fa,stroke:#48718a,color:#172d3c
    classDef infer fill:#ebf4e9,stroke:#527851,color:#233727
    classDef check fill:#fff4dc,stroke:#997234,color:#3e321b
    class T1,T2 train
    class I1,I2 infer
    class C check
```

<a id="p4-5"></a>

### 4.5 共享专家在 rank 0 的加法位置

**训练对齐推理的 FFN 边界。** 共享贡献只能计入一次。即使只加一次，放在路由和的 BF16 舍入之前或之后，也会改变结果。

- **训练侧修改点**　中间候选先跨卡加总路由贡献，转回 BF16，再加共享输出。最终在 rank 0 先将共享输出加入已乘路由缩放的 BF16 本地部分和，其他 rank 只提交路由部分和，然后一起归约。 [训练缩放、共享相加与归约][sl-ep16-add]
- **推理侧修改点**　GLM 的实际路径经 `ffn_boundary.finish()`。复制的共享结果只在选定 rank 计入，路由缩放、共享相加、进入 FFN 归约的先后关系与训练一致。定位时要在这个实际边界取值。 [复制贡献的 rank 选择][sg-replicated-partial] · [共享相加][sg-shared-add] → [FFN 边界][sg-ffn]

例如，两卡路由贡献为 256、−256，共享贡献为 1。先抵消再加共享得到 1。先在 rank 0 计算 `BF16(256+1)` 会舍入到 256，最后抵消得 0。新基线“归约后加共享”候选首步仍有 `logpdiff=0.02473731`。[排查记录][fullreport]

*改前对照（归约后加共享的训练候选）。*

```mermaid
flowchart TB
    accTitle: 4.5 共享专家在 rank 0 的加法位置的对照路径
    subgraph T["训练侧"]
        direction TB
        T1["中间候选先归约路由和"] --> T2["转 BF16 再加共享"]
    end
    subgraph I["推理侧"]
        direction TB
        I1["GLM 路由局部贡献"] --> I2["所在 rank 先加共享"]
    end
    T2 -.-> C["比较进入 FFN 归约的各 rank 部分和"]
    I2 -.-> C
    classDef train fill:#e7f1fa,stroke:#48718a,color:#172d3c
    classDef infer fill:#ebf4e9,stroke:#527851,color:#233727
    classDef check fill:#fff4dc,stroke:#997234,color:#3e321b
    class T1,T2 train
    class I1,I2 infer
    class C check
```

<a id="p4-6"></a>

### 4.6 跨 rank 交换与固定顺序 FP32 归约

**两端共用有序归约。** 集合通信可以用不同的树形或分段顺序求和。只提高累加精度，仍无法保证两端每次按同样的结合顺序计算。

- **训练侧修改点**　训练将每个目的 rank 应得的 token 行数及本 rank 的 BF16 部分和送入 `reduce_rank_order`。每个目的 rank 收齐本地行的所有贡献后，按源 rank 0 到 15 的顺序转 FP32 逐项累加，最后转 BF16。 [训练调用][sl-ep16-add] → [公共有序累加][sg-ordered]
- **推理侧修改点**　原 FFN 出口按行数选择等长或不等长的 `dp_reduce_scatter` / `dp_reduce_scatterv`。最终让实际执行的两个出口进入同一公共归约。底层 `all_to_all_single` 按各目的行数交换分块（AllToAllV），收端按 `[源 rank, 本地行, hidden]` 排列后才求和。 [原归约][sg-old-dp-reduce] → [GLM 出口][sg-exit] → [公共实现][sg-ordered]

**当前推理实现。** 交换完成后，若设备为 Ascend arch35、输入 BF16、组大小 2 或 16、本地 1–32 行并提供匹配的连续输出缓冲，`reduce_rank_order` 调用 `ordered_sum_npu.sum_into`。单个 Triton 核按源 rank 依次累加 FP32，最后写回 BF16。训练 `serving_forward_ep16` 未传输出缓冲，沿用逐源加法。该融合不改变跨卡交换。[本地计时](#p7-9)

旧基线双机固定轨迹，样本平均 `logpdiff` 从 BF16 ReduceScatter 的 0.0316585662 降至 FP32 ReduceScatter 的 0.0069070889。固定交换后的加法顺序后为 0。这组数字属于双机冻结前向。[冻结轨迹和三组对照][frozen]

*改前对照。*

```mermaid
flowchart TB
    accTitle: 4.6 跨 rank 交换与固定顺序 FP32 归约的对照路径
    subgraph T["训练侧"]
        direction TB
        T1["训练专家局部贡献"] --> T2["训练归约"]
    end
    subgraph I["推理侧"]
        direction TB
        I1["推理专家局部贡献"] --> I2["等长或不等长 ReduceScatter"]
    end
    T2 -.-> C["核对每个来源的部分和及最终结果"]
    I2 -.-> C
    classDef train fill:#e7f1fa,stroke:#48718a,color:#172d3c
    classDef infer fill:#ebf4e9,stroke:#527851,color:#233727
    classDef check fill:#fff4dc,stroke:#997234,color:#3e321b
    class T1,T2 train
    class I1,I2 infer
    class C check
```

<a id="p4-7"></a>

### 4.7 历史对照 · 32 专家模型的 EP2 修复

**训练对齐推理 · 仅 EP2 缩比阶段。** 早期单机用 32 个专家、每引擎两卡复现专家分片。这个阶段帮助确认了“先形成每卡的部分和，再跨卡相加”这一定位方向。

- **训练侧修改点**　`serving_ep2_forward` 检查 EP=2，按推理的两个 rank 拆分专家和共享投影，分别形成 `routed × scale + shared_output`，最后计算 `partials[0] + partials[1]`。在 EP16 全量配方中使用 4.2–4.6 的实现。 [历史 EP2 训练实现][ep2-old]
- **推理侧修改点**　保留当时双卡 EP2 引擎的原有计算。两张卡分别贡献自身的路由和共享分片，训练以这两个中间结果为复现目标。 [双卡推理拓扑和验收][early32]

三步诊断更新覆盖 727,902 个有效回复 token，均逐位一致。自然奖励当时为零，另设诊断奖励以检验权重真实更新后的结果。[EP2 三步实验][early32]

*改前对照（32 专家 EP2 修复前）。*

```mermaid
flowchart TB
    accTitle: 4.7 历史对照 · 32 专家模型的 EP2 修复的对照路径
    subgraph T["训练侧"]
        direction TB
        T1["原训练 EP2 合并"] --> T2["训练的舍入顺序"]
    end
    subgraph I["推理侧"]
        direction TB
        I1["真实双卡推理"] --> I2["每卡先形成部分贡献"]
    end
    T2 -.-> C["比较 rank 0、1 及最终加和"]
    I2 -.-> C
    classDef train fill:#e7f1fa,stroke:#48718a,color:#172d3c
    classDef infer fill:#ebf4e9,stroke:#527851,color:#233727
    classDef check fill:#fff4dc,stroke:#997234,color:#3e321b
    class T1,T2 train
    class I1,I2 infer
    class C check
```

<details>
<summary>第 4 章源码索引 · 前馈网络与混合专家</summary>

| 改动点 | 训练侧源码或对照记录 | 推理侧源码或对照记录 |
|---|---|---|
| [4.1 路由器投影与 Top-8 权重](#p4-1) | [训练 EP16 路由器与 Top-K][sl-ep16] | [原投影][sg-old-router] → [最终 BF16 投影][sg-router] |
| [4.2 EP16 的本地编号、分发与专家矩阵乘](#p4-2) | [原生建层][sl-old-moe-builder] → [对齐建层][sl-moe-builder] · [前反向分派][sl-moe-entry] · [本地执行][sl-ep-local] | [原 runner][old-sg-runner] → [本地布局检查][sg-local-ep-check] · [dispatcher][sg-dispatch] → [Ascend runner][sg-runner] |
| [4.3 限幅 SwiGLU 的计算精度与融合入口](#p4-3) | [原训练激活][sl-old-swiglu] → [BF16 限幅与融合][sl-swiglu] | [原推理激活][sg-old-swiglu] → [路由专家][sg-swiglu] · [共享专家][sg-shared-activation] |
| [4.4 共享专家从 TP16 分片切到完整 TP1](#p4-4) | [训练共享专家及加法分支][sl-ep16-add] | [共享专家构建][sg-shared] · [最终配方开关][asc-shared-tp1] |
| [4.5 共享专家在 rank 0 的加法位置](#p4-5) | [训练缩放、共享相加与归约][sl-ep16-add] | [复制贡献的 rank 选择][sg-replicated-partial] · [共享相加][sg-shared-add] → [FFN 边界][sg-ffn] |
| [4.6 跨 rank 交换与固定顺序 FP32 归约](#p4-6) | [训练调用][sl-ep16-add] → [公共有序累加][sg-ordered] | [原归约][sg-old-dp-reduce] → [GLM 出口][sg-exit] → [公共实现][sg-ordered] |
| [4.7 历史对照 · 32 专家模型的 EP2 修复](#p4-7) | [历史 EP2 训练实现][ep2-old] | [双卡推理拓扑和验收][early32] |

</details>

<a id="score"></a>

## 5. 多流输出、语言头与采样评分

核对最后一层时，先比较输入语言头的隐藏状态，再核对同一行的完整词表 logits，最后比较实际生成 token 的 logprob。这样可以定位分歧最早出现在哪一步。

<a id="p5-1"></a>

### 5.1 末层 mHC 多流均值

**两端共用 BI 归约。** mHC（多流超连接）在最后一层把多条隐藏状态流收缩为一条向量。数学上每条流权重相同，浮点实现还取决于沿哪一维、按什么顺序读取并累加。

- **训练侧修改点**　原先将隐藏状态展开为多流，升 FP32 后直接 `mean` 并转回模型精度。最终 `final_stream_mean` 通过公共 `npu_mean_batch_invariant` 取均值。反向仍是普通均值的导数，每条流分到上游梯度的 `1/流数`。 [原训练 mean][mean-old] → [调用点][sl-mean-call] · [最终前反向][sl-mean]
- **推理侧修改点**　确定性模式下的单轴均值走同一 BI 封装。该封装把目标流维移到最后并整理为连续内存，再对最后一维求均值，按调用者需要恢复输出形状。 [移轴与连续化][sg-bi-mean] · [BI 注册][sg-bi-wiring]

*改前对照。*

```mermaid
flowchart TB
    accTitle: 5.1 末层 mHC 多流均值的对照路径
    subgraph T["训练侧"]
        direction TB
        T1["展开训练隐藏状态流"] --> T2["原生 FP32 mean"]
    end
    subgraph I["推理侧"]
        direction TB
        I1["模型末层隐藏状态流"] --> I2["BI 均值路径"]
    end
    T2 -.-> C["比较送入语言头的隐藏状态"]
    I2 -.-> C
    classDef train fill:#e7f1fa,stroke:#48718a,color:#172d3c
    classDef infer fill:#ebf4e9,stroke:#527851,color:#233727
    classDef check fill:#fff4dc,stroke:#997234,color:#3e321b
    class T1,T2 train
    class I1,I2 infer
    class C check
```

<a id="p5-2"></a>

### 5.2 语言头的 BF16 投影与独立质量对照

**最终配方选择 · 推理质量。** 语言头（LM Head）用最后隐藏状态乘词表权重生成 logits。排查答题精度时，试过全 FP32 以及固定分块 FP32 的投影候选。

**12/22 四机实跑。** 清理未调用的 `glm53_zero_mismatch/fp32_head.py` 和 `zero_mismatch/lm_head.py` 两个实验文件。实跑继续使用 BF16 词表投影和 DP LM Head。

- **训练侧修改点**　最终训练保留 BF16 语言头投影。取得完整词表 logits 后，再独立进行 5.3 的 FP32 评分。升精的位置位于评分边界。 [训练模型入口][sl-model] · [最终训练配方][fullreport]
- **推理侧修改点**　最终继续用 BF16 `ParallelLMHead`。启用 DP LM Head 后，它隶属注意力 TP 组。本配方 Attention TP1，每条注意力通道持完整词表权重，计算本地 token 的完整 logits。两种 FP32 语言头候选均未通过独立质量验收。 [LM Head 构建][sg-lm-head] → [交给 logits processor][sg-lm-call] · [质量对照][quality-root]

八机验收保留 BF16 语言头，并选定了 4.4 的共享专家 TP1。四卡模块消融中单列的 LM Head 项衡量其 BF16 投影的 BI 矩阵乘。两者的对照对象不同。[八机质量候选][quality-root] · [四卡模块实验][module]

*改前对照（FP32 语言头质量候选）。*

```mermaid
flowchart TB
    accTitle: 5.2 语言头的 BF16 投影与独立质量对照的对照路径
    subgraph T["训练侧"]
        direction TB
        T1["训练末层隐藏状态"] --> T2["BF16 词表投影"]
    end
    subgraph I["推理侧"]
        direction TB
        I1["推理质量候选"] --> I2["普通或固定分块 FP32 投影"]
    end
    T2 -.-> C["同一隐藏状态先比词表 logits"]
    I2 -.-> C
    classDef train fill:#e7f1fa,stroke:#48718a,color:#172d3c
    classDef infer fill:#ebf4e9,stroke:#527851,color:#233727
    classDef check fill:#fff4dc,stroke:#997234,color:#3e321b
    class T1,T2 train
    class I1,I2 infer
    class C check
```

<a id="p5-3"></a>

### 5.3 选中 token 的 logprob 与 prefill 重评分

**两端共用 BI log-softmax · BI、PD、训推前向。** 对于目标词 y，分数是 `logits[y] − log(Σⱼ exp(logits[j]))`。即使目标词的 logit 相同，词表归约算出的分母不同，最终也可能有位差。

- **训练侧修改点**　原训练走原生词表评分。对齐的 NPU、词表 TP1 分支将 Actor **自己算出的** logits 转 FP32，按需要处理词表掩码，再用 `npu_log_softmax_batch_invariant` 沿词表归约，并 gather 真实生成的 ID。原生路径仍提供熵和训练梯度。 [原训练评分][score-old] → [BI 评分与原生梯度][sl-logp]
- **推理侧修改点**　Ascend 采样器仍先以本轮温度缩放 logits 并采样 token。在请求返回分数且未启用 original-logprob 模式时，对自己的缩放后 logits 调用同一个 BI log-softmax，再提取已选 ID 的分数。对固定回复做 prefill 重评分时，关闭快速 logsumexp 路径，让 `log_softmax` 经 BI 注册使用同一词表归约。 [采样返回分数][sg-logp] · [prefill 快速路径开关][sg-prefill-logp] · [BI 注册][sg-bi-wiring]

第一条回复的第一个 token 由提示词末位评分，以后每个 token 由它的前一位置评分。`--use-rollout-logprobs` 影响 RL 损失采用的旧策略分数。11/27 开启此项时另做了 Actor 独立重算审计。12/03 五步对照两版均关闭，一致版五步仍为零。[三步审计][audit] · [五步配置与日志][five]

12 月 16 日八机两版都关闭 `--use-rollout-logprobs`。推理仍返回选中 token 的分数供核对。原生使用 `pytorch` 采样，一致版使用 `ascend` 采样。后端选择是启动配置，BI 评分是代码路径。

**固定长度压测的评分约束。** 12/10 四层独立推理同时设置 `ignore_eos=true` 和 `min_new_tokens=2048` 时，即使回复 ID 相同，仍有 65,290 / 65,536 个位置的 FP32 分数与冻结 Actor 不同。保留 `ignore_eos`，移除生成长度下限后，全部 65,536 个位置位差为 0。对齐前应核对采样器与 Actor 的词表掩码。八机自然结束的实验不使用这一固定长度配方。

**12/20–21 运行核对。** 两版均允许自然结束，关闭 `--use-rollout-logprobs`。原生版使用 `pytorch` 采样，一致版使用 `ascend`。一致版开启确定性推理后，Slime 按组内序号为每题的 8 个回答分配 42–49。此处记录实际生效的配置，采样种子逻辑沿用原实现。[采样路径与长度观察](../experiments/2026-12-20_01_glm53-45l-288e_4node-vs-8node/README.md#sampling)

**12/22 四机实跑。** 普通请求不再按题重用 42–49，显式传入的 seed 保留。训练 seed 522、rollout seed 42 与推理确定性不变。采样后端设为 `pytorch`，Attention 后端仍为 `ascend`。温度 1、top-p 1、top-k −1 的普通无 seed 路径用原生概率抽样，并从缩放后的 FP32 logits 计算 BI log-softmax，避免从已舍入的概率反算。100 步均满足日志 logpdiff=0。[实际启动参数](../experiments/2026-12-22_01_glm53-45l-288e_4node-pytorch-100/launch/scripts/pytorch/options.json)

*改前对照。*

```mermaid
flowchart TB
    accTitle: 5.3 选中 token 的 logprob 与 prefill 重评分的对照路径
    subgraph T["训练侧"]
        direction TB
        T1["训练自己的 logits"] --> T2["原生词表评分"]
    end
    subgraph I["推理侧"]
        direction TB
        I1["推理自己的 logits"] --> I2["采样评分或快速 prefill 评分"]
    end
    T2 -.-> C["按请求和目标 ID 对 FP32 位型"]
    I2 -.-> C
    classDef train fill:#e7f1fa,stroke:#48718a,color:#172d3c
    classDef infer fill:#ebf4e9,stroke:#527851,color:#233727
    classDef check fill:#fff4dc,stroke:#997234,color:#3e321b
    class T1,T2 train
    class I1,I2 infer
    class C check
```

<details>
<summary>第 5 章源码索引 · 多流输出、语言头与采样评分</summary>

| 改动点 | 训练侧源码或对照记录 | 推理侧源码或对照记录 |
|---|---|---|
| [5.1 末层 mHC 多流均值](#p5-1) | [原训练 mean][mean-old] → [调用点][sl-mean-call] · [最终前反向][sl-mean] | [移轴与连续化][sg-bi-mean] · [BI 注册][sg-bi-wiring] |
| [5.2 语言头的 BF16 投影与独立质量对照](#p5-2) | [训练模型入口][sl-model] · [最终训练配方][fullreport] | [LM Head 构建][sg-lm-head] → [交给 logits processor][sg-lm-call] · [质量对照][quality-root] |
| [5.3 选中 token 的 logprob 与 prefill 重评分](#p5-3) | [原训练评分][score-old] → [BI 评分与原生梯度][sl-logp] | [采样返回分数][sg-logp] · [prefill 快速路径开关][sg-prefill-logp] · [BI 注册][sg-bi-wiring] |

</details>

<a id="backward"></a>

## 6. 反向传播与部署配方

前向逐位一致、梯度正确性、作业可以恢复是三项不同的验收。以下条目交代训练和推理各自实际执行的代码，便于从源码追到启动配方。

<a id="p6-1"></a>

### 6.1 确定性等级与 BI 注册

**两端启用运行条件。** 确定性等级规定设备运行模式。某个模型调用是否真正进入 BI 算子，还要检查训练分派和推理注册。

- **训练侧修改点**　共享开关检查 `GLM53_ZERO_MISMATCH=1`，NPU 配置调用并核验 `torch_npu.npu.set_deterministic_level(3)`。八机实跑 Megatron 的全局 `batch_invariant_mode=False`，训练插件仍在前述模块显式调用相应 BI 算子。 [公共开关与设备配置][asc-switch] · [训练模型规格][sl-layer-spec]
- **推理侧修改点**　启动带 `--sglang-enable-deterministic-inference`。`ModelRunner.maybe_enable_batch_invariant_mode` 执行 BI 注册。开了对齐模式却未完成注册时会报错。视觉 FIA、矩阵乘、均值、log-softmax 等由实际注册表分派。 [模型运行器核验注册][sg-bi-enable] → [注册表][sg-bi-wiring] · [启动命令][asc-recompute]

*改前对照。*

```mermaid
flowchart TB
    accTitle: 6.1 确定性等级与 BI 注册的对照路径
    subgraph T["训练侧"]
        direction TB
        T1["原训练设置"] --> T2["框架默认或模型自有入口"]
    end
    subgraph I["推理侧"]
        direction TB
        I1["原推理设置"] --> I2["按原配方注册"]
    end
    T2 -.-> C["核对模型开关和实际算子入口"]
    I2 -.-> C
    classDef train fill:#e7f1fa,stroke:#48718a,color:#172d3c
    classDef infer fill:#ebf4e9,stroke:#527851,color:#233727
    classDef check fill:#fff4dc,stroke:#997234,color:#3e321b
    class T1,T2 train
    class I1,I2 infer
    class C check
```

<a id="p6-2"></a>

### 6.2 推理前向值如何参与训练反向

**训练侧梯度桥接。** 推理内核往往只有前向。KDA、分页注意力与 MoE 要把对齐前向交给损失，同时给训练参数保留可微路径。

- **训练侧修改点**　训练用同一组自己的输入和参数计算 `serving` 前向值，并在需要梯度时用原生算子构建 `native` 图。`ServingValue.apply(native, serving)` 的前向返回 `serving`。反向把上游梯度交给 `native`，给 `serving` 返回 `None`。视觉 FIA 另有显式 backward，使用保存的 Q/K/V 重算后求导。 [ServingValue 实现][sl-autograd] · [KDA][sl-kda-all] · [稀疏注意力][sl-sfa] · [MoE][sl-moe-entry]
- **推理侧修改点**　在线 rollout 和 prefill 重评分只计算并返回前向输出或状态。推理侧无需为这些调用新建训练图，也不会把服务进程的激活送给训练做反向。 [递推前向][sg-decode] · [门控前向][sg-norm-model]

**当前重算范围。** Megatron 的 `checkpointed_forward` 在单层、非 FP8/FP4 且模型显式支持的重算闭包里创建 `checkpoint_values`。`glm5_next.py` 分开传递 `kda`、`sfa` 和 `moe` 记录。它们只在本层本次前向与反向之间有效，不跨微批或参数更新，也不写入训练断点。

**12/03 诊断记录**

11/27 三步都有非零 loss 与梯度。另一次 12/03 五步对照中，裁剪前梯度范数原生为 0.176–0.300，一致版为 423.45–1,751.80，后者五步均触发裁剪。归档尚未定位首个分歧参数。门控 RMSNorm 可复用输入缓冲，核对训练梯度时应保存原输入并分别比较输入、门、权重的梯度。[五步梯度复核][grad] · [缓冲选择][sg-norm-buffer]

**12/21 当前实现 · 梯度路径。** `shared_kda` 的递推输出仍通过 `ServingValue` 对接原生 `chunk_kda` 的反向。输出门控改为[按求导条件选择计算路径](#gate32)，不再先改写输入再建训练图。验证时固定输入及上游梯度，分别核对输入、门和权重的梯度。45 层注意力与 mHC 串联测试中，修复后 mHC 参数梯度相对原生的方向余弦中位数为 0.999864。该测试省略了 FFN 和视觉模块。[四组探针数据](../experiments/2026-12-20_01_glm53-45l-288e_4node-vs-8node/gradient_probe.csv)

*改前对照。*

```mermaid
flowchart TB
    accTitle: 6.2 推理前向值如何参与训练反向的对照路径
    subgraph T["训练侧"]
        direction TB
        T1["训练原生前向"] --> T2["原生计算图提供梯度"]
    end
    subgraph I["推理侧"]
        direction TB
        I1["服务侧前向"] --> I2["返回推理输出"]
    end
    T2 -.-> C["分别验证前向位型和参数梯度"]
    I2 -.-> C
    classDef train fill:#e7f1fa,stroke:#48718a,color:#172d3c
    classDef infer fill:#ebf4e9,stroke:#527851,color:#233727
    classDef check fill:#fff4dc,stroke:#997234,color:#3e321b
    class T1,T2 train
    class I1,I2 infer
    class C check
```

<a id="p6-3"></a>

### 6.3 重计算、服务就绪与图执行

**两端配方与服务管理。** 训练要留出反向显存。四个服务引擎还要在各自的 Attention DP 组就绪后承接请求。这些是部署条件，各有自己的控制入口。

- **训练侧修改点**　11 月长跑配方将原用的 `full/uniform/1` 改为 `full/block/8`，按流水段和层块选择激活重计算。训练原生 AscendC KDA 的前向与反向另把按头处理的默认块缩到 4，使重计算时的临时张量更小。这里切的是 head 维，与 2.2 的 token 分块不同。 [运行配方][asc-recompute] · [AscendC 前向头分块][sl-kda-head-fwd] · [反向头分块][sl-kda-head-bwd]
- **推理侧修改点**　Slime 内管理 SGLang 的就绪判断把 `attn_dp_size` 也计入，NPU 上按实际并行组同步元数据。11 月验收配方显式关闭 prefill 图，保留 decode NPU Graph。启动脚本提供多个图档位，该次八机归档实际捕获批大小 1、2、4。 [服务元数据同步][sl-ready] · [图配置][asc-recompute] · [实跑记录][fullreport]

<a id="recipe16"></a>

**12 月 16 日八机配方。** 原生使用 `5633687a` 加 [SGLang PR #56222](https://github.com/sgl-project/sglang/pull/56222) 的 `3081bfd5`，一致版使用 [`f16snap`](#snapshot)。两版从同一 BF16 权重开始，冻结视觉编码器。按各自完整配方比较，存在以下配置差异。

| 项目 | 原生 + PR #56222 | 一致版 |
|---|---|---|
| R3 路由回放 | 开 | 关 |
| NPU 确定性等级 3、SGLang 确定性推理 | 都关 | 都开 |
| 推理 MoE 通信后端 | `deepep` | `none`，使用有序交换和求和 |
| 采样后端 | `pytorch` | `ascend` |
| 线性注意力 decode、Mamba 状态 | 原生默认 | `triton`、`float32` |

- **训练共同项**　`full / uniform / 1` 逐层重算，每 rank 最多 4,096 token，动态组批，全局批量 128，微批量 1。Adam 学习率 1e-6，梯度裁剪阈值 1.0，优化器 CPU 卸载。关闭 rollout logprobs、权重相等检查和 profiler。
- **推理共同项**　调度重叠和 prefill 图关闭，decode 图开启，配置档位 1、2、4、8、16、24、32、64。每引擎最多 64 个运行请求，DP LM Head 开启，Dense TP1。静态内存比例 0.65，Mamba 比例 1.0，KV 为 BF16，页大小与跟踪间隔均为 512。脚本均未额外指定 `TRITON_CACHE_DIR`，这不保证已有缓存内容相同。
- **一致版分块**　`GLM53_MOE_DISPATCH_CHUNK_SIZE=512` 控制分发块，`GLM53_EXPERT_TOKEN_CHUNK_SIZE=1024` 控制专家内部块。二者与推理的 KV 页大小分别配置。

<a id="recipe32"></a>

**12/20–21 实际运行配方。** 两版从同一 BF16 权重开始，冻结视觉模块并开启 `--freeze-indexer`。两版都保留 45 层、288 个专家，每步 16 题，每题 8 条回答。四机保留了八机的可训练参数范围。[训练端与引擎配置](../experiments/2026-12-20_01_glm53-45l-288e_4node-vs-8node/config.json)

| 项目 | 八机基线，含 PR #56222 | 四机最终一致版 |
|---|---|---|
| 训练流水线 | PP4，12 / 11 / 11 / 11 层 | PP2，23 / 22 层 |
| 流水段内并行 | TP1 / CP1 / DP16 / EP16 / ETP1 | TP1 / CP1 / DP16 / EP16 / ETP1 |
| 推理 | 4 个 16 卡引擎 | 2 个 16 卡引擎 |
| R3 路由回放 | 开 | 关 |
| NPU 确定性等级 3、SGLang 确定性推理 | 都关 | 都开 |
| 推理 MoE 交换后端 | `deepep` | `none` |
| 采样后端 | `pytorch` | `ascend` |
| 线性注意力后端、Mamba 状态 | `triton`、未显式指定 | `triton`、`float32` |

每个引擎均为 TP16 / Attention DP16 / EP16，模型 DP1，启用 DP LM Head。训练都采用逐层重算、Adam、学习率 1e−6、梯度裁剪阈值 1.0 和 CPU 卸载。关闭权重相等检查。四机对临时梯度内存的修改见[下节](#memory32)。

*改前对照。*

```mermaid
flowchart TB
    accTitle: 6.3 重计算、服务就绪与图执行的对照路径
    subgraph T["训练侧"]
        direction TB
        T1["原重计算配方"] --> T2["uniform 每块一层"]
    end
    subgraph I["推理侧"]
        direction TB
        I1["原服务就绪逻辑"] --> I2["以模型 DP 为主判断"]
    end
    T2 -.-> C["查启动配置与实际捕获记录"]
    I2 -.-> C
    classDef train fill:#e7f1fa,stroke:#48718a,color:#172d3c
    classDef infer fill:#ebf4e9,stroke:#527851,color:#233727
    classDef check fill:#fff4dc,stroke:#997234,color:#3e321b
    class T1,T2 train
    class I1,I2 infer
    class C check
```

<a id="p6-4"></a>

### 6.4 检查点、恢复与性能采集

**工程配套 · 实验可复核。** 三步对齐验收与后续长跑需要不同的保存和采集策略，单次检查点恢复还要保持权重版本与 rollout 进度对应。

- **训练侧修改点**　原生三步入口从初始权重运行。长跑入口使用 `torch_dist` 分片保存模型、Adam 优化器、随机数发生器状态和训练进度，用 `--start-rollout-id` 衔接下一轮。性能采集可选择不同流水段的代表 rank。 [检查点和恢复参数][asc-ckpt] · [采集配置][asc-profile]
- **推理侧修改点**　推理从训练同步后的策略继续下一轮 rollout。检查点和性能采集的主体在训练及启动脚本，推理侧继续使用同一模型前向实现。 [部署入口][asc-run] · [实跑配方与权重同步][fullreport]

<a id="memory32"></a>

**12/21 当前实现 · 四机内存适配。** PP4 合并成 PP2 后，每个流水段承载的层数增加。首次四机训练时，一台主机内存占用达到 2,148.83 / 2,261.49 GB，超过 Ray 的 95% 保护阈值。后续保留该阈值，仅在四机实验环境使用以下改动。

| 修改位置 | 原有行为 | 四机当前实现 |
|---|---|---|
| `launch_common.sh`、`param_and_grad_buffer.py`、`pp2_grad_region.py` | 参数和梯度缓冲区均做 CPU 备份 | `actor.yaml` 中设 `disable_grad_buffers_cpu_backup: true`。给下一步会清零的梯度缓冲区单独分配无备份内存池，参数备份仍保留 |
| `hybrid_optimizer.py` | 沿用原 CPU 优化器搬运流程 | 对已裁剪的 FP32 梯度按原参数顺序分块搬运并复用暂存区，常规块上限 134,217,728 个元素（512 MiB）。单个超大参数单独处理 |
| `env.sh` | 加载原 Megatron 目录 | 加载四机实验的独立 Megatron 目录，隔离上述内存改动 |
| `optimizer.py`、`hybrid_optimizer.py` | 常规训练指标 | 额外打印 rank 0 的裁剪前主梯度范数以及暂存块信息，仅用于诊断 |

**12/22 四机实跑。** 删除上述两处诊断打印。`optimizer.py` 仅移除裁剪前主梯度范数输出和对应的 rank 0 条件，`hybrid_optimizer.py` 仅移除暂存块输出。梯度池、梯度裁剪、分块暂存、参数 CPU 备份和常规 `train/grad_norm` 保留。[Actor 参数](../experiments/2026-12-22_01_glm53-45l-288e_4node-pytorch-100/logs/actor.yaml) · [代码对照](../experiments/2026-12-22_01_glm53-45l-288e_4node-pytorch-100/code-comparison.json)

**12/20–21 保存与计时。** 八机基线在日志 ID 20 保存，设置了 `no_save_optim=True`。四机一致版在 32 步内无保存记录。统计时保留第 21 步，并另列两组同时剔除这一步的均值。[计时结果](#perf32)

*改前对照。*

```mermaid
flowchart TB
    accTitle: 6.4 检查点、恢复与性能采集的对照路径
    subgraph T["训练侧"]
        direction TB
        T1["原三步训练"] --> T2["初始权重直接启动"]
    end
    subgraph I["推理侧"]
        direction TB
        I1["推理引擎"] --> I2["按本轮权重采样"]
    end
    T2 -.-> C["恢复后先核对策略版本和 rollout 序号"]
    I2 -.-> C
    classDef train fill:#e7f1fa,stroke:#48718a,color:#172d3c
    classDef infer fill:#ebf4e9,stroke:#527851,color:#233727
    classDef check fill:#fff4dc,stroke:#997234,color:#3e321b
    class T1,T2 train
    class I1,I2 infer
    class C check
```

<details>
<summary>第 6 章源码索引 · 反向传播与部署配方</summary>

| 改动点 | 训练侧源码或对照记录 | 推理侧源码或对照记录 |
|---|---|---|
| [6.1 确定性等级与 BI 注册](#p6-1) | [公共开关与设备配置][asc-switch] · [训练模型规格][sl-layer-spec] | [模型运行器核验注册][sg-bi-enable] → [注册表][sg-bi-wiring] · [启动命令][asc-recompute] |
| [6.2 推理前向值如何参与训练反向](#p6-2) | [ServingValue 实现][sl-autograd] · [KDA][sl-kda-all] · [稀疏注意力][sl-sfa] · [MoE][sl-moe-entry] | [递推前向][sg-decode] · [门控前向][sg-norm-model] |
| [6.3 重计算、服务就绪与图执行](#p6-3) | [运行配方][asc-recompute] · [AscendC 前向头分块][sl-kda-head-fwd] · [反向头分块][sl-kda-head-bwd] | [服务元数据同步][sl-ready] · [图配置][asc-recompute] · [实跑记录][fullreport] |
| [6.4 检查点、恢复与性能采集](#p6-4) | [检查点和恢复参数][asc-ckpt] · [采集配置][asc-profile] | [部署入口][asc-run] · [实跑配方与权重同步][fullreport] |
| [12/21 四机适配](#memory32) | 梯度内存池、CPU 搬运、诊断输出与保存策略 | [双引擎配置](#recipe32) |

</details>

<a id="perf"></a>

## 7. 一致性达成后的性能优化

[7.1](#p7-1) 和 [7.2](#p7-2) 追溯 12/01 两项 KDA 优化，[7.3–7.6](#p7-3) 保留 11 月 16 专家实验。当前全层实现见 [7.7 KDA 状态](#p7-7)、[7.8 训练重算](#p7-8) 和 [7.9 编译与求和](#p7-9)。各阶段分别使用自己的对照。

<a id="p7-1"></a>

### 7.1 跨请求槽合批，减少每 token 的重复派发

**仅推理侧 · 新基线直接对照。** 已经对齐的 decode 由主机逐请求切片、调短卷积、调递推、再拼接。各请求历史相互独立，主机循环却重复支付了多次派发成本。

- **训练侧修改点**　四卡两组实验使用相同训练代码、数据和更新流程。训练仍按样本准备独立的前向状态。 [对照组训练与输入][cross]
- **推理侧修改点**　新增跨槽分支，一次传入多行 Q/K/V、门控和真实槽号，每行只推进一个 token。先批量准备每槽的四点卷积窗口，然后一次调用 Triton 递推。例如 A、B 使用槽 `[3,0]`，打包偏移为 `[0,1,2]`。槽 0 是真实槽，Graph 的负数填充槽跳过写回。每个请求继续只更新自己的卷积历史和 FP32 SSM。 [改前逐槽][slot-old] → [新合批条件与偏移][slot-guard] · [跨槽递推][slot-recur]

该分支检查 BF16 四点短卷积、三点历史、FP32 状态和 Triton 后端等条件。四槽单卡含主机派发的同步计时，短卷积 1.3870→0.2367 ms，递推 0.4982→0.1182 ms。四卡固定负载下，rollout 24.710→8.132 s，RL 整步 38.313→24.170 s，下降 **36.91%**。[单卡和整步配对][cross]

*改前对照（12/01 已对齐的逐槽版）。*

```mermaid
flowchart TB
    accTitle: 7.1 跨请求槽合批，减少每 token 的重复派发的对照路径
    subgraph T["训练侧"]
        direction TB
        T1["固定训练实现与回复数"] --> T2["独立重算并更新"]
    end
    subgraph I["推理侧"]
        direction TB
        I1["原对齐 decode"] --> I2["主机逐槽调用卷积和递推"]
    end
    T2 -.-> C["按槽比较输出和状态，再测整步"]
    I2 -.-> C
    classDef train fill:#e7f1fa,stroke:#48718a,color:#172d3c
    classDef infer fill:#ebf4e9,stroke:#527851,color:#233727
    classDef check fill:#fff4dc,stroke:#997234,color:#3e321b
    class T1,T2 train
    class I1,I2 infer
    class C check
```

<a id="p7-2"></a>

### 7.2 四点卷积窗口沿通道连续写入

**仅推理侧 · 在 7.1 上继续优化。** 跨槽合批后，准备卷积窗口仍有明显设备耗时。旧打包路径分四次跨通道写入四个时间点，写入布局与下一步读取的窗口不够匹配。

- **训练侧修改点**　保持 7.1 的训练代码与每步 16,384 个回复 token 的固定工作量，继续独立核验更新后 logprob。 [固定负载训练与逐步日志][inter]
- **推理侧修改点**　12/01 的 Triton 打包内核按 512 个通道分块，令每个通道的 `[h0,h1,h2,x]` 连续写入，并将下一步历史写为 `[h1,h2,x]`。仅在 `is_npu_arch35()`、2 或 4 行、24,576 通道时进入专用路径。随后仍调用分组 `F.conv1d` 和单独的 `F.silu`，保留二者之间 BF16 输出的舍入点。 [打包内核][slot-pack] · [形状条件、卷积和 SiLU][slot-conv] · [性能 PR #16][pr-opt]

四槽设备打包 138.459→5.212 μs，含打包、卷积与激活的范围 221.894→88.920 μs。四卡正反顺序配对，RL 整步 23.759→21.884 s，下降 **7.89%**。7.1 和 7.2 的百分比分母取自各自对照。[交错配对、设备计时与位型验证][inter]

**当前实现。** `slot_conv_step` 对 24,576 通道、BF16、无偏置、权重和缓存步幅匹配的 arch35 输入，把每个请求的四点窗口按通道连续排好。2、4 槽用 1,024 通道块，8 槽用 512 通道块。分组卷积采用 `stride=4`，相邻请求的窗口不重叠。单槽另走独立打包路径。负槽不写回历史，0 号槽有效。

12/10 四层独立推理每轮 128 条 × 2,048 token。修正新请求初态后，从 4 槽到 8 槽的耗时为 107.79 → 68.74 s，固定 8 槽再改连续写入为 68.74 → 61.08 s。两项合计 −43.34% 是整批推理结果，不能用于预测单请求时延或 RL 整步。

*改前对照（12/01 已对齐的跨槽版）。*

```mermaid
flowchart TB
    accTitle: 7.2 四点卷积窗口沿通道连续写入的对照路径
    subgraph T["训练侧"]
        direction TB
        T1["沿用跨槽版训练"] --> T2["固定相同 token 数"]
    end
    subgraph I["推理侧"]
        direction TB
        I1["跨槽版窗口打包"] --> I2["四个时间点分别写入"]
    end
    T2 -.-> C["核对窗口、卷积输出、历史及递推状态"]
    I2 -.-> C
    classDef train fill:#e7f1fa,stroke:#48718a,color:#172d3c
    classDef infer fill:#ebf4e9,stroke:#527851,color:#233727
    classDef check fill:#fff4dc,stroke:#997234,color:#3e321b
    class T1,T2 train
    class I1,I2 infer
    class C check
```

<a id="p7-3"></a>

### 7.3 历史优化 · 独立序列的 KDA 合批

**训练与推理 · 11/18 全层 16 专家。** 早期对齐实现分别对每条序列派发递推。可合并相互独立的序列，但每条序列内部的因果顺序和状态归属需要保持。

- **训练侧修改点**　将可打包的独立训练序列组织到一次递推调用，保留每条序列自己的起止偏移及初始状态，结果按原序列拆回。这样减少按样本重复启动内核的开销。 [历史 Slime 合批 PR][pr-sl-kda]
- **推理侧修改点**　对满足条件的独立请求组织打包递推，带入各自的请求状态与偏移。设计参考 Kimi K3.1 的 CF-BI v7 对独立序列和算术顺序的处理。该阶段已有单独的训练、推理 PR。 [历史 SGLang 合批 PR][pr-sg-kda]

全层 16 专家版本复验覆盖 22,996 个回复 token，逐位相同。12/01 的 7.1 专门处理新基线上真实请求槽的单 token decode，两项有独立的实现提交和实测记录。[历史复验][early16] · [设计参考][kimi-cfbi]

*改前对照（11/18 独立序列合批前）。*

```mermaid
flowchart TB
    accTitle: 7.3 历史优化 · 独立序列的 KDA 合批的对照路径
    subgraph T["训练侧"]
        direction TB
        T1["原训练按序列递推"] --> T2["逐条发起内核"]
    end
    subgraph I["推理侧"]
        direction TB
        I1["原推理按请求递推"] --> I2["逐条发起内核"]
    end
    T2 -.-> C["核对每条独立序列的输出和状态"]
    I2 -.-> C
    classDef train fill:#e7f1fa,stroke:#48718a,color:#172d3c
    classDef infer fill:#ebf4e9,stroke:#527851,color:#233727
    classDef check fill:#fff4dc,stroke:#997234,color:#3e321b
    class T1,T2 train
    class I1,I2 infer
    class C check
```

<a id="p7-4"></a>

### 7.4 历史优化 · TP8 部分和的 FP32 累加融合

**训练与推理 · 11/20 全层 16 专家。** 为了复现 TP8 的舍入顺序，先前需要逐项累加来自 8 个 rank 的部分和。多个小操作带来派发开销。

- **训练侧修改点**　把固定 rank 顺序的 FP32 累加放入融合内核，保持原先逐项加法和最终转回模型精度的位置。 [有序融合核及实现][tune-sum-kernel] · [公共归约提交][tune-commit-sum]
- **推理侧修改点**　小形状走固定顺序融合，仅对受支持的最多 32 个 token 行启用。较大的动态 prefill 回到既有路径，避免为小批优化而增加大批延迟。 [推理小形状选择条件][tune-sum-guard]

该阶段的三处优化合并做了固定回放验收，汇总数据见第 8 章。历史 TP8 部分和的融合与当前 EP16 的 AllToAllV 处理不同的通信布局。

*改前对照（11/20 TP8 融合前）。*

```mermaid
flowchart TB
    accTitle: 7.4 历史优化 · TP8 部分和的 FP32 累加融合的对照路径
    subgraph T["训练侧"]
        direction TB
        T1["训练模拟 TP8 部分和"] --> T2["逐项 FP32 累加"]
    end
    subgraph I["推理侧"]
        direction TB
        I1["推理 TP8 部分和"] --> I2["多次操作完成有序累加"]
    end
    T2 -.-> C["比较每行结果并分形状计时"]
    I2 -.-> C
    classDef train fill:#e7f1fa,stroke:#48718a,color:#172d3c
    classDef infer fill:#ebf4e9,stroke:#527851,color:#233727
    classDef check fill:#fff4dc,stroke:#997234,color:#3e321b
    class T1,T2 train
    class I1,I2 infer
    class C check
```

<a id="p7-5"></a>

### 7.5 历史优化 · 训练长序列零初态与值维分块

**训练侧 · 11/20 全层 16 专家。** 新训练样本的初始递推状态是已知的零。长序列训练可利用这个已知条件减少状态读写。

- **训练侧修改点**　对本轮已验证的 64 个头、打包长度至少 1,024 token 的形状，进入零初态路径并选择值维分块 64，减少不必要的初态读写及内核开销。 [训练长序列分派][tune-kda-train]
- **推理侧修改点**　公共内核增加可选参数，服务请求续接时继续读取真实在线状态。12/01 单 token decode 另测过值维 64，最终保留 32。两次测量的形状与状态条件不同。 [公共递推内核参数][tune-kda-tile]

*改前对照（11/20 零初态优化前）。*

```mermaid
flowchart TB
    accTitle: 7.5 历史优化 · 训练长序列零初态与值维分块的对照路径
    subgraph T["训练侧"]
        direction TB
        T1["训练新序列"] --> T2["显式读取零初态"]
    end
    subgraph I["推理侧"]
        direction TB
        I1["在线服务请求"] --> I2["持久化非零状态"]
    end
    T2 -.-> C["区分新序列首块与在线续块"]
    I2 -.-> C
    classDef train fill:#e7f1fa,stroke:#48718a,color:#172d3c
    classDef infer fill:#ebf4e9,stroke:#527851,color:#233727
    classDef check fill:#fff4dc,stroke:#997234,color:#3e321b
    class T1,T2 train
    class I1,I2 infer
    class C check
```

<a id="p7-6"></a>

### 7.6 历史优化 · 合并专家的 gate/up 分组矩阵乘

**训练侧 · 11/20 全层 16 专家。** 训练复现推理 TP8 算术时，gate/up 投影曾逐份启动。相同输入上的投影可一次发出，再恢复后续所需的分片。

- **训练侧修改点**　将原先 8 次 gate/up 分组矩阵乘组织为一次，再拆回 8 份中间激活。随后的 down 投影和路由合并仍使用各自的分片，保留原来的加法顺序。 [合并投影与拆分][tune-moe-source]
- **推理侧修改点**　沿用当时 TP8 推理专家前向，作为训练复现的参照。这一项减少的是训练投影的派发次数。 [历史配方与算子验证][historic]

*改前对照（11/20 合并投影前）。*

```mermaid
flowchart TB
    accTitle: 7.6 历史优化 · 合并专家的 gate/up 分组矩阵乘的对照路径
    subgraph T["训练侧"]
        direction TB
        T1["训练八份 gate/up"] --> T2["多次分组矩阵乘"]
    end
    subgraph I["推理侧"]
        direction TB
        I1["TP8 专家前向"] --> I2["原有分片激活和投影"]
    end
    T2 -.-> C["比较拆回后的每份激活及专家输出"]
    I2 -.-> C
    classDef train fill:#e7f1fa,stroke:#48718a,color:#172d3c
    classDef infer fill:#ebf4e9,stroke:#527851,color:#233727
    classDef check fill:#fff4dc,stroke:#997234,color:#3e321b
    class T1,T2 train
    class I1,I2 infer
    class C check
```

<a id="p7-7"></a>

### 7.7 全层 KDA 的 FP32 历史分块、直接预填充和快照续算

**推理侧修改点。** KDA 的每个头维护 128 × 128 个 FP32 元素。当前实现把值维分成 4 个连续的 128 × 32 块，沿键维保持原来的归约顺序。每个头仍占 16,384 个元素。启用条件包括 45 层、隐藏维 4,096、64 个头、头维 128、arch35、确定性推理、非投机解码和 Triton 后端。状态布局不随请求数或图档位切换。分块池若收到不兼容输入，会报错，防止用错误布局读写历史。

| 阶段 | 旧路径中的额外工作 | 当前实现 |
|---|---|---|
| Decode | 不同值块重复准备同一头的归一化与门控 | `pair32` 让两个 BV32 子块共享准备结果。本地 1–3 行在核内准备，4 行单独预计算。8 行走 `decode_values_32`。两个子块仍分别更新。 |
| Prefill | 早期分块候选先把单槽转回原布局，算完再转回 | `tiled_kda_history=True` 直接使用 FP32 原槽、真实槽跨度和请求偏移。 |
| 块内快照 | 为快照单独重放前缀，再为实时请求重算整段 | 先推进至目标位置并复制状态，再从原槽推进剩余 token。块末快照仍只复制一次。 |

**训练侧修改点。** 训练使用按样本清零的临时状态，不读取在线槽。对照训练和推理时核对逻辑状态、输出及下一步续算结果。训练的主要节省来自 [7.8](#p7-8)。

```mermaid
flowchart LR
    A["实时槽初态"] --> B["递推前缀一次"]
    B --> C["复制到跟踪槽"]
    C --> D["实时槽继续递推后缀"]
    D --> E["拼接两段输出"]
    C -.-> F["前缀命中后恢复"]
```

<a id="p7-8"></a>

### 7.8 单层重算复用与 MoE 分块

**训练侧修改点。** 早期整层重算会重复执行部分对齐前向，MoE 内层分块还可能再做一次原生前向。当前实现将复用范围限制在一个激活检查点内。

| 保存或省去的计算 | 首次前向 | 反向重算 |
|---|---|---|
| KDA 短卷积、递推 | 保留按样本计算的卷积输出，对递推结果在门控归一化前单独复制 | 校验边界和形状后取回，原生卷积、递推与门控仍提供梯度 |
| Indexer、稀疏注意力 | 保留冻结 Indexer 的索引及分页前向输出 | 检查微批与序列边界，复用索引与对齐值，重建原生可微分支 |
| MoE 对齐结果 | 每层整理一次权重，按块保存有序归约后的只读 BF16 输出 | 按层、长度、块大小、设备和类型核对，复用输出，重建每块的原生可微分支 |
| MoE 原生分发与重算 | 满足条件时，首块保留初始化，后续块保留路由，跳过无梯度阶段未被使用的原生分发、专家矩阵乘和合并 | 在受限的单层回放内直接构建原生图，省去块内嵌套检查点的再次回放 |

复用依赖无 dropout、无路由回放等条件。MoE 去嵌套路径还要求分发块 512、补齐长度 1–4,096、隐藏维 4,096、288 专家、Top-8 和 full 重算。跳过无梯度分发另要求关闭共享专家重叠等条件。未满足条件时保留常规计算，回放签名不匹配会报错。

**推理侧修改点。** 无需传递缓存到训练进程。训练在自己的输入和参数上产生对齐值，`ServingValue` 只负责选择前向结果和梯度来源。

**12/21 当前实现 · 重算边界。** 保留上表中的门控前 BF16 副本，供重算阶段取回递推输出。重算启动后，本次门控求导还需要未归一化的输入，由[训练融合实现](#gate32)保留。两处分别保护跨重算的缓存和单次求导的输入。

<a id="p7-9"></a>

### 7.9 减少 Triton 重复编译与小批量有序求和

**推理侧修改点。** 三处改动减少相同计算因运行时长度不同产生的内核变体。分配器把长度上界至少设为 2,048，实际读写保留长度掩码。递推核对 `T`、有序求和核对 `width` 使用 `do_not_specialize`。源 rank 数仍为编译期常量。单独推理测试中，三个内核的缓存条目从 23 个降到 4 个，新形状首次执行平均 9.468 → 4.053 s，重复形状 2.535 → 2.555 s。收益主要出现在新形状首次执行时。

**12/22 四机实跑。** `allocator_npu.py` 继续复用短扩展编译规格。原 Triton 分支只在 `GLM53_ZERO_MISMATCH=1`、页长为 512、实际新增长度为 1–2,047 时才把编译上界改为 2,048，其余配置走普通上界。此改动不增加实际分配长度。实跑没有单独测量该项节省的时间。

**两端归约边界。** 小批量融合仅覆盖 [4.6](#p4-6) 中交换后的本地累加。模拟 16 个来源、每 rank 8 行、隐藏维 4,096 时，设备中位数从 34.92 降至 2.27 μs。8 组形状共 5,898,240 个 BF16 输出逐位相同。该时间不含通信，训练大块归约也未采用此核。

<a id="snapshot"></a>

**12/16 快照记录**

**当前全层快照与源码索引。** `f16snap` 的 `snapshot.json` 记录 8,055 个文件，清单 SHA-256 为 `34d867122bad6a7b8e4c4e366180893eaebc57b4b73bff4fa8634a34f0209663`。以下 13 个文件相对 12/11 八机版本发生变化，均按快照核验。表中为文件哈希前 12 位，可配合文件名查找。Slime 相对路径从 `slime_plugins/models/glm5_next/` 起，SGLang 从 `python/sglang/` 起。

<details>
<summary>展开 13 个文件的改动、入口和 SHA-256</summary>

| 仓库 | 文件 | 主要改动 | SHA-256 前缀 |
|---|---|---|---|
| Megatron-LM | `megatron/core/recompute.py` | 单层闭包创建并传入 checkpoint_values | `6a6b1e6992ec` |
| SGLang | `kernels/ops/attention/linear/fused_sigmoid_gating_recurrent.py` | T 减少特化，按真实槽跨度直接访问分块状态 | `66b9f6374597` |
| SGLang | `srt/hardware_backend/npu/allocator_npu.py` | 统一小请求的分配内核循环上界 | `cf889f143145` |
| SGLang | `srt/layers/attention/linear/kda_backend.py` | 选择分块池，直接 prefill 与快照续算 | `be7ab15500f6` |
| SGLang | `srt/layers/attention/linear/kda_slot_conv.py` | 四点窗口、单槽打包、pair32 递推 | `0dd782180bd7` |
| SGLang | `srt/zero_mismatch/ordered_sum_npu.py` | 固定来源顺序，避免按宽度重复编译 | `5a22c01df5e2` |
| Slime | `attention.py` | 传递 KDA 重算记录，保存和校验 Indexer 索引 | `54f6edaf69ab` |
| Slime | `glm5_next.py` | 按子模块隔离单层记录 | `7786360246de` |
| Slime | `moe_chunking.py` | 复用对齐块，减少重复分发和嵌套回放 | `6e7173f4f096` |
| Slime | `zero_mismatch/ep16.py` | prepare_serving_weights 与等长收集 | `bdad49b6af5f` |
| Slime | `zero_mismatch/kda.py` | 保存归一化前的私有副本 | `6d372a17a10d` |
| Slime | `zero_mismatch/kda_inputs.py` | 重算复用按样本切分的卷积输出 | `1383b2888dac` |
| Slime | `zero_mismatch/sparse_attention.py` | 复用分页注意力输出，保留原生梯度 | `b8846e403107` |

</details>

<a id="snapshot32"></a>

**12/21 当前实现 · KDA 文件指纹。** 下表补充原快照中发生变化的模型文件。四机专用的梯度内存适配另见 [6.4](#memory32)。

| 文件 | 12/16 SHA-256 前缀 | 12/21 SHA-256 前缀 | 变动 |
|---|---|---|---|
| Slime `zero_mismatch/kda.py` | `6d372a17a10d` | `45c6ed945c27` | 保留门控前副本，新增[有梯度时使用独立输出的路径](#gate32) · [完整指纹](../experiments/2026-12-20_01_glm53-45l-288e_4node-vs-8node/provenance.json) |

<details>
<summary>第 7 章源码索引 · 一致性达成后的性能优化</summary>

| 改动点 | 训练侧源码或对照记录 | 推理侧源码或对照记录 |
|---|---|---|
| [7.1 跨请求槽合批，减少每 token 的重复派发](#p7-1) | [对照组训练与输入][cross] | [改前逐槽][slot-old] → [新合批条件与偏移][slot-guard] · [跨槽递推][slot-recur] |
| [7.2 四点卷积窗口沿通道连续写入](#p7-2) | [固定负载训练与逐步日志][inter] | [打包内核][slot-pack] · [形状条件、卷积和 SiLU][slot-conv] · [性能 PR #16][pr-opt] |
| [7.3 历史优化 · 独立序列的 KDA 合批](#p7-3) | [历史 Slime 合批 PR][pr-sl-kda] | [历史 SGLang 合批 PR][pr-sg-kda] |
| [7.4 历史优化 · TP8 部分和的 FP32 累加融合](#p7-4) | [有序融合核及实现][tune-sum-kernel] · [公共归约提交][tune-commit-sum] | [推理小形状选择条件][tune-sum-guard] |
| [7.5 历史优化 · 训练长序列零初态与值维分块](#p7-5) | [训练长序列分派][tune-kda-train] | [公共递推内核参数][tune-kda-tile] |
| [7.6 历史优化 · 合并专家的 gate/up 分组矩阵乘](#p7-6) | [合并投影与拆分][tune-moe-source] | [历史配方与算子验证][historic] |
| [7.7 分块状态与前缀续算](#p7-7) | 样本独立零初态 | `_uses_tiled_history`、`single_step`、`_zero_mismatch_prefill` |
| [7.8 单层重算复用](#p7-8) | `checkpointed_forward`、`_aligned_moe_forward`、`shared_kda` | 不跨进程复用 |
| [7.9 编译与小批量归约](#p7-9) | 保留有序逐源求和 | `alloc_extend_kernel` 调用点、`_sum_in_rank_order` |

</details>

<a id="checks"></a>

## 8. 定位过程、验收结果与性能消融

### 8.1 从第一个分歧到八机验收

| 阶段 | 模型与运行方式 | 定位结果或验收结论 |
|---|---|---|
| 11/16 减层 | 4 层、保留 288 专家，两卡 | 用短序列起步并增加长度，覆盖 KDA 与稀疏注意力，704 个回复 token 零位差。[记录][early4] |
| 11/18 全层减专家 | 45 层、16 专家，训练 PP4/DP2/EP2，推理 TP8/EP1 | 真实 Geo3K 更新前及首次同步后 28,453 个有效回复 token 零位差。独立序列合批后另验 22,996 个 token。[记录][early16] |
| 11/23 缩比专家并行 | 45 层、32 专家，推理四个双卡 EP2 引擎 | 训练复现双卡部分和。三步诊断更新共 727,902 个回复 token 零位差。[记录][early32] |
| 11/24–26 双机全量 | 45 层、288 专家，一个真实双机引擎，训练 PP1/DP16/EP16 | 用冻结回复在单个完整 EP16 组定位。旧基线 155,095 个 token 零位差。新基线双机在线三步 113,952 个 token 零位差，此次双机训练只更新 mHC 和语言头。[冻结前向][frozen] · [新基线双机][dualnew] |
| 11/27 八机全量 | 全模型，训练四段流水，推理四个 16 卡引擎 | 三个策略版本的有效回复 token 分别为 154,642、153,169、156,724，合计 464,535。三步框架差值、最大绝对差、FP32 位差数均为 0，三步 loss 和梯度均非零。[逐 token 审计][audit] · [逐步训练指标][trainsteps] |
| 12/03–04 八机复验 | 全模型，原生与一致版各五步，各自从初始权重自然生成 | 一致版五步 `logpdiff=0`，原生范围 0.004939–0.006212。两版实际生成轨迹不同。[原生 driver][native-log] · [一致版 driver][aligned-log] · [逐步数据][five] |
| 12/16 八机 `f16snap` | 45 层、288 专家，PP4，原生含 PR #56222 | 一致版 5/5 步 `train/train_rollout_logprob_abs_diff=0`，梯度范数均非零。原生范围 0.004866–0.006097。见[八机对比](#perf16)。 |
| 12/17 双机 `f16snap` | PP1，仅更新 mHC 混合参数与 LM Head | 首段 1–18 步，恢复后续接 19–50 步。按日志 ID 0–49 计，50/50 步差值为 0，梯度范数均非零。 |
| [12/20–21 全层对照](#results32) | 八机基线 PP4，四机最终一致版 PP2 | 各取前 32 步，在线 reward 分别为 69.04% 和 75.66%。四机一致版 32/32 步日志 logpdiff=0。 |
| [12/22 全层在线训练](#results100) | 四机 PP2，原生 10 步、一致版 100 步 | 同机前 10 步训练奖励 72.11% 与 70.63%。一致版全程奖励 82.36%，100/100 步 logpdiff=0。 |
| [12/26 全层固定输出 2K](../experiments/2026-12-26_01_glm53-45l-288e_4node-fixed-2k/README.md#performance) | 四机 PP2，含 PR #56222 的基线和最终一致版各 10 步 | 第 6–10 步整步 278.616 → 266.947 秒，Rollout 77.697 → 84.001 秒。一致版 10/10 步 logpdiff=0。 |

11 月独立推理精度采用同一批 601 题及相同评分规则。原生 **455/601（75.7072%）**，当时的一致版 **454/601（75.5408%）**，差 **−0.1664 个百分点**，在预设的 1 个百分点容差内。双机固定轨迹定位、八机在线 logprob、独立答题得分分别验证算术边界、真实权重更新和模型答题能力。[质量原件][quality] · [完整八机 driver][three-log]

**双机训练奖励。** 12/10 原生与 12/17 一致版第 1–10 步的 `rollout/raw_reward` 均值分别为 70.86% 和 71.64%，差 +0.78 个百分点。两版各领先 5 步，第 4 步差 +7.81 个百分点，其余 9 步差值合计为 0。这里使用 12/10 原生记录，和下文八机含 PR #56222 的对照分开统计。训练奖励无法单独证明验证集精度提升。

### 8.2 12/01 两项 KDA 优化的直接配对

| 已对齐版本之间的直接对照 | 计时范围 | 改前 → 改后 | 耗时变化 | 样本 |
|---|---|---:|---:|---|
| 逐槽派发 → 跨槽合批 | 四卡 rollout | 24.710 → 8.132 s | −67.09% | 各 3 个热步 |
| 逐槽派发 → 跨槽合批 | 四卡 RL 整步 | 38.313 → 24.170 s | **−36.91%** | 同组 `perf/step_time` |
| 跨槽合批 → 连续写入 | 四槽设备打包内核 | 138.459 → 5.212 μs | −96.2% | 仅设备打包，完整短卷积范围为 221.894 → 88.920 μs |
| 跨槽合批 → 连续写入 | 四卡 RL 整步 | 23.759 → 21.884 s | **−7.89%** | 正反顺序两组，各版共 6 个热步，两组分别省 3.568 s、0.183 s |

![两组四卡 RL 热步配对。逐槽到跨槽为 38.313 到 24.170 秒，跨槽到连续写入为 23.759 到 21.884 秒。](images/glm53-kda-fixed-workload.png)

四卡模型训练为 PP2/DP2/EP2，推理有两个 TP2/Attention DP2/EP2 引擎。每步固定 4 题 × 每题 8 条 × 512 回复 token，为 **16,384 token**。测试覆盖换序、真实槽 0、重复负数填充槽、全填充、跨步续接与 NPU Graph 重放。12/01 版在交错启动的 8 步、独立复测的 5 步以及使用诊断奖励产生非零梯度的 3 步中，均记录 `logpdiff=0`。四层固定负载的自然奖励为零。[跨槽对照][cross] · [交错试验与原始记录][inter] · [独立复测][warm]

### 8.3 为什么淘汰其他候选

| 候选改法 | 实测现象 | 决定 |
|---|---|---|
| 只把卷积窗口的通道块调为 512 | 四槽省 25.63 μs，双槽增加 11.57 μs | 采用 7.2 的连续写入，并限制设备和形状 |
| 把打包、卷积或 SiLU 进一步融合 | 初筛省约 151–153 μs。扩大 BF16 输入分布后，两版各有 15,014 个输出位差。另一轮真实权重复验修正正负零后仍有 2 个实质位差 | 保留独立 BF16 卷积输出和 SiLU |
| 单 token decode 的递推值维分块调到 64 | 四槽初筛省 8.15 μs，单槽、双槽及全填充退化 | 交付的 decode 保留 32 |
| 12/14 的 BV64 候选 | 四层相邻版本整步曾降低 1.55%，后续关闭 BV64 的组合也有改善 | 当前全层采用两个独立 BV32 子块共享准备计算，未把 BV64 的历史收益计入当前版本 |
| 12/16 在四层分块版上再叠加 MoE 权重复用和分发去重候选 | 两组卡上整步分别增加 1.127 s、减少 0.023 s，合计均值增加 0.552 s | 四层对照保留仅加 KDA 分块的版本。全层实际保留的 MoE 分支以 [7.8](#p7-8) 的源码条件为准 |

先用同一输入逐位比较卷积输出、历史、递推输出及 FP32 状态，再按实际形状计时，最后看完整 RL 热步。本轮参考了 Kimi 对独立序列算术顺序的处理，以及 CANNBot 的设备分块和访存分析方法。[候选筛选记录][inter] · [Kimi KDA 设计][kimi-cfbi] · [CANNBot 性能分析流程][cannbot]

### 8.4 单项、整组与八机整步如何解释

| 对照范围 | 观测结果 | 可以归因到什么 |
|---|---|---|
| 11/20 全层 16 专家，64 条固定轨迹 | 各作业两个中间稳态步的中位数分别为原生 93.319 s，调优前一致版 117.690 s，三项调优后一致版 111.142 s。比调优前省 5.56%，比原生耗时高 19.10% | 7.4–7.6 三项合用的结果，没有每项独立整步收益。[记录][historic] |
| 四卡减层，单独启用 Attention 对齐改动 | 首轮相对同轮原生的整步耗时 +49.89%。加入两项 decode 优化后，复测相对该轮原生为 +4.59% | 每轮有独立的原生对照。四卡另一组交错实验原生 22.507 s、最终版 21.884 s，但两对顺序结果方向相反，尚无稳定的相对原生加速结论。[首轮七模块消融][module] · [Attention 复测][module-new] · [交错实验][inter] |
| 12/03–04 八机全量，两套完整配方各五步 | 包含各自首步，原生 319.002 s、一致版 329.633 s，耗时 +3.33%。各剔除首步，原生 305.657 s、一致版 278.285 s，耗时 −8.96% | 后四步实际回复均长原生 1,295.06、一致版 1,262.35 token，配置还有 MoE 通信、路由回放和采样后端差异。八机两项 KDA 改动各自的收益仍需固定工作量单项配对。[完整配置与计时][five] |

<a id="perf16"></a>

**12/16 八机全层。** 任务 `rl_8x8_1216_2005`，先原生后对齐，各连续跑 5 步。主表去掉各自 ID 0，按 ID 1–4 求算术平均。整步只读取 `perf/step_time`。分项分别读取 `perf/rollout_time`、`perf/actor_train_time` 和 `perf/update_weights_time`，各项计时有重叠。变化率统一为 `(一致版均值 / 原生均值 − 1) × 100%`，负值表示用时减少。

| 指标（秒/步） | 原生 + PR #56222 | 一致版 f16snap | 变化 | 仅 ID 3–4 的变化 |
|---|---:|---:|---:|---:|
| **RL 整步** | **379.740** | **265.337** | **−30.13%** | **+3.95%** |
| Rollout | 88.997 | 76.302 | −14.26% | −13.17% |
| Actor 训练 | 167.498 | 108.500 | −35.22% | +1.84% |
| 权重同步 | 88.753 | 38.916 | −56.15% | +61.37% |

| 日志 ID | 0（预热） | 1 | 2 | 3 | 4 |
|---|---:|---:|---:|---:|---:|
| 原生整步（秒） | 1,299.578 | 640.357 | 421.096 | 255.644 | 201.863 |
| 一致版整步（秒） | 1,406.534 | 356.005 | 229.776 | 255.838 | 219.727 |

**如何解释差异。** 原生 ID 1 的权重同步耗时 280.541 s，期间记录了两个引擎恢复。ID 2 的 Actor 耗时 319.317 s，原因未确定。只看 ID 3–4，原生 228.754 s、一致版 237.783 s，同步多用 14.196 s。仅两步的结果用来检查异常步影响。现有数据无法证明优化能稳定节省 30.13%，也无法从整套配方中分离单项代码收益。

- **推理工作量**　后四步原生生成 662,500 个 token，一致版生成 646,325 个。有效输出吞吐分别为 1,861.02 和 2,117.64 token/s。若只比较 ID 2–4，吞吐仅差 +0.17%。两版自然结束的轨迹不同。
- **梯度与精度**　后四步平均梯度范数原生 0.18885、一致版 1,035.78。12/16 一致版与 12/11 一致版逐步比较，loss、梯度范数、训练奖励、平均回答长度和 logpdiff 共 25 个日志值相同。仍需逐参数核对裁剪和实际更新量，不能从 `logpdiff=0` 推断两版梯度或任务精度相同。

**12/14 四层固定负载消融。** 每步 16 题 × 8 条 × 2,048 个输出 token，训练 PP2 / DP2 / EP2，推理两套 TP2 / Attention DP2 / EP2 引擎。每版各跑 4 步，取后 3 步。表中按合入顺序与上一行比较，首行是优化前的一致版。每项百分比都使用相邻对照，不能相加。

| 当时的累计版本 | 新增改动 | 整步 s | Rollout s | Actor s | 整步变化 |
|---|---|---:|---:|---:|---:|
| `ref4` | 已对齐的对照 | 124.653 | 63.611 | 55.103 | — |
| `aligned` | MoE 层内权重复用、等长收集和减少重复编译 | 114.979 | 63.223 | 45.745 | −7.76% |
| `conv_only` | 步幅 4 的四点短卷积 | 113.121 | 61.117 | 46.051 | −1.62% |
| `moe_replay` | 复用 MoE 对齐值 | 112.540 | 60.849 | 45.826 | −0.51% |
| `long_moe` | BV64 递推，历史候选 | 110.795 | 60.251 | 44.116 | −1.55% |
| `private_kda` | 保存归一化前的独立副本 | 108.757 | 59.550 | 43.378 | −1.84% |
| `single_moe` | 省去 MoE 分块嵌套重算 | 105.294 | 59.295 | 40.220 | −3.18% |

该阶段一致版整步累计减少 19.359 s（−15.53%），相对同轮原生 97.266 s 仍多 8.25%。首组改动缺少逐项 RL 对照。四层固定负载的真实奖励和梯度为零，另做了三步非零梯度诊断。该表中含后来未保留的 BV64，不能把累计降幅直接套用到全层版本。

**12/16 四层分块复测。** 在同机两组四卡分别预热 1 步，各取 3 步。仅加入 KDA 历史分块（`s7blend` → `s7d16ki`）后，整步 105.979 → 102.841 s（−2.96%），Rollout 61.218 → 57.877 s（−5.46%），Actor 39.268 → 39.195 s。6 对热步的整步和 Rollout 都缩短。此处没有同场重跑原生。

**12/16 全层 KDA 单算子。** Ascend 950 同卡交替计时，72 组算例、776 对测量，检查的输出及状态逐位差异为 0。下列数值为设备时间中位数，每行使用自己的对照。Decode 使用全层模型 34 个 KDA 层的真实短卷积权重和固定种子输入。

| 范围 | 对照条件 | 改前 → 改后（μs） | 耗时变化 |
|---|---|---:|---:|
| Decode 短卷积和递推，1 槽 | 分块前 → 分块并共享准备 | 54.67 → 41.15 | −24.73% |
| 同上，2 槽 | 同卡同条件 | 80.34 → 54.03 | −32.75% |
| 同上，4 槽 | 同卡同条件 | 120.59 → 70.19 | −41.80% |
| Prefill 512 token | 临时转换单槽 → 直接读取分块 | 4,618.62 → 4,553.50 | −1.41% |
| Prefill 2,048 token | 同上，槽跨度为 3 倍 | 18,159.70 → 18,044.24 | −0.64% |
| 中间快照 | 第一条 513 token，在 512 处存快照，第二条 41 token。重复前缀 → 只算后缀 | 9,998.20 → 5,539.66 | −44.59% |

中间快照为构造场景，实际收益取决于命中次数与前缀长度。不能把设备耗时差乘以层数或生成长度来估算 RL 整步。

<details>
<summary>12 月增补数据的复核索引（工作区内的记录名）</summary>

| 范围 | 记录 |
|---|---|
| 12/10–11 独立推理 | `rollout_tune_1210_120544/四层rollout优化.md`、`moe_ordered/replay.json` |
| 12/14 四层消融 | `opt_1214_node26/cache_parity/pm/final/steps.csv` |
| 12/16 四层复测、全层算子 | `opt_1216_pm7/results/report.md`、`dual_node_full_perf_1216/report/operator.csv` |
| 12/16 八机 | `rl_8x8_1216_2005` 中的 `native-metric-lines.log`、`aligned-metric-lines.log`、`native-timing-events.json` 与 `snapshots/f16snap/delta-from-1211.json` |
| 双机训练 | 12/10 的 `d10_native_cont_1796866819/node1/launcher.log`、12/17 的 `dual_node_long_1217/steps.csv`，选用 `g53_1217_am01` 和从第 18 步恢复的 `g53_1217_pm04` |

</details>

复现定位流程时，先冻结权重、图像和真实回复 ID，再依次比较视觉嵌入、各层输入输出、请求状态或稀疏候选、每个专家的局部贡献、归约结果和词表分数。双机可保留一个完整推理引擎与单段训练 EP16 的算术。八机在线更新则覆盖四段流水和多个引擎。这样，发现第一个位差后，可以回到前面相应条目的训练和推理调用分别复核。[双机分层记录][frozen] · [八机审计][audit] · [全部实验索引][archive]

<a id="results32"></a>

### 8.5 12/20–21 八机基线与四机最终一致版的 32 步对比

本次使用同一套 Geo3K 训练数据和初始 BF16 权重。八机基线含 PR #56222，四机最终一致版已修复 KDA 门控反向问题。两组均取第 1–32 步，和前面各次实验分开统计。[本次运行配方](#recipe32)

本轮先检查前向和反向，再比较在线训练。固定输入和上游梯度后，门控回归覆盖连续和跨步布局、直接计算和重算，以及输入、门与权重的不同求导组合。在线阶段再跟踪每次权重更新后的分数和梯度。[门控修复过程](../experiments/2026-12-20_01_glm53-45l-288e_4node-vs-8node/README.md#kda)

| 第 1–32 步 | 基线 · 8 机 | 一致版 · 4 机 |
|---|---:|---:|
| 训练 reward | 69.04% | 75.66% |
| 截断率 | 26.64% | 18.80% |
| 裁剪前梯度范数中位数 | 0.169662 | 0.264589 |
| 训练 loss 均值 | −0.011752 | −0.013358 |
| 日志 logpdiff 严格为零 | 0 / 32 | 32 / 32 |

每版均为 4,096 条在线回答，没有独立验证集分数。日志的 `train/train_rollout_logprob_abs_diff` 为每步汇总，不能替代独立的逐 token 位型检查。[分段奖励与训练曲线](../experiments/2026-12-20_01_glm53-45l-288e_4node-vs-8node/README.md#quality)

<a id="perf32"></a>

#### 性能与保存开销

计时取第 3–32 步，单位为秒/步。整步直接读取 `perf/step_time`。变化为一致版均值相对基线均值的变化。

| 项目 | 基线 · 8 机 | 一致版 · 4 机 | 变化 |
|---|---:|---:|---:|
| RL 整步 | 284.782 | 222.848 | −21.75% |
| Rollout | 66.705 | 79.436 | +19.08% |
| Actor 训练 | 121.520 | 100.051 | −17.67% |
| 权重同步 | 37.069 | 30.389 | −18.02% |

基线第 21 步保存 checkpoint 用了 1,325.148 秒。两版同时剔除该步时，29 步均值分别为 241.136 和 223.038 秒，变化为 −7.51%。训练 PP、推理引擎数、输出长度与梯度搬运均有差异，不能单独归因于一致性代码。[性能口径和完整分项](../experiments/2026-12-20_01_glm53-45l-288e_4node-vs-8node/README.md#performance)

[逐步数据](../experiments/2026-12-20_01_glm53-45l-288e_4node-vs-8node/steps.csv) · [离线复算](../experiments/2026-12-20_01_glm53-45l-288e_4node-vs-8node/README.md#verify) · [历史技术记录](https://github.com/RuiningWANG/zero_mismatch_logs/blob/75137d3c1976d98c8f79a1d355085a798dc63f49/docs/glm53-flash-zero-mismatch.md#checks) · [返回首页](../README.md)

<a id="results100"></a>

### 8.6 12/22 四机自然采样 100 步

一致版采用 `pack_808ac9e166249ae3`。训练 PP2（23+22 层）、DP16、EP16，推理为两套 16 卡引擎。训练 KDA 前向和反向头分块显式设置为 1 和 64。保留 NPU 确定性等级 3、EP16 固定顺序规约和门控反向修复。只合入已核对的清理项，未整体切换到清理候选 D。

| 统计范围 | RL 整步（秒） | Rollout（秒） | Actor（秒） | 训练奖励 | logpdiff=0 |
|---|---:|---:|---:|---:|---:|
| 同机原生，第 1–10 步 | 370.127 | 96.712 | 209.488 | 72.11% | 0/10 |
| 四机一致，第 1–10 步 | 376.449 | 91.605 | 225.814 | 70.63% | 10/10 |
| 四机一致，第 1–100 步 | 207.171 | 74.182 | 94.570 | 82.36% | 100/100 |

同机第 6–10 步实测 `perf/step_time` 从 250.006 降至 229.092 秒（−8.37%）。同时去掉第 9 步后变为 +3.49%。该窗口 Rollout 耗时 +13.41%，输出量 +15.32%。与八机基线前 60 步对照时，还需考虑拓扑和保存差异。本次未运行独立验证集，未按单项拆分清理收益。

[分窗口性能](../experiments/2026-12-22_01_glm53-45l-288e_4node-pytorch-100/README.md#performance) · [精度口径](../experiments/2026-12-22_01_glm53-45l-288e_4node-pytorch-100/README.md#quality) · [五项趋势](../experiments/2026-12-22_01_glm53-45l-288e_4node-pytorch-100/trends.png) · [启动脚本](../experiments/2026-12-22_01_glm53-45l-288e_4node-pytorch-100/launch/scripts/pytorch/run.sh) · [脱敏主日志](../experiments/2026-12-22_01_glm53-45l-288e_4node-pytorch-100/logs/driver.log)

[audit]: <../experiments/2026-11-27_02_glm53-45l-288e_8node-online-aligned/verification/strict-token-comparison.json>
[trainsteps]: <../experiments/2026-11-27_02_glm53-45l-288e_8node-online-aligned/step-summary.json>
[quality]: <../experiments/2026-11-27_01_glm53-45l-288e_8node-quality/aligned-shared-tp1/paired-quality-comparison.json>
[fullreport]: <../experiments/2026-11-27_02_glm53-45l-288e_8node-online-aligned/reports/GLM5.3-flash报告1130.md>
[cross]: <../experiments/2026-12-01_01_glm53-4l-288e_kda-slot-optimization/cross-slot/KDA跨槽优化实测.md>
[inter]: <../experiments/2026-12-01_01_glm53-4l-288e_kda-slot-optimization/interleaved/KDA四卡优化与原生基线复测.md>
[pr-sl]: <https://github.com/RuiningWANG/slime/pull/19>
[pr-sg]: <https://github.com/RuiningWANG/sglang/pull/15>
[pr-asc]: <https://github.com/RuiningWANG/slime-ascend/pull/6>
[pr-opt]: <https://github.com/RuiningWANG/sglang/pull/16>
[opt-source]: <../experiments/2026-12-01_01_glm53-4l-288e_kda-slot-optimization/interleaved/records/optimized2_source.json>
[sl-model]: <https://github.com/RuiningWANG/slime/blob/a372254cfd0fc0c190855e3918cd452f64bf09eb/slime_plugins/models/glm5_next/model.py#L117-L132>
[sl-layer-spec]: <https://github.com/RuiningWANG/slime/blob/a372254cfd0fc0c190855e3918cd452f64bf09eb/slime_plugins/models/glm5_next/glm5_next.py#L110-L165>
[asc-switch]: <https://github.com/RuiningWANG/slime-ascend/blob/279c29b9846715b3c0e80be4f8fd7c4ec00c0359/glm53_zero_mismatch/__init__.py>
[reference]: <https://github.com/EliasKaslan/dsv4.1-flash-zero-mismatch/blob/main/DeepSeek%20V4.1%20Flash%20%E4%BB%A3%E7%A0%81%E6%94%B9%E5%8A%A8%E5%AF%B9%E7%85%A7.md>
[vis-old]: <https://github.com/RuiningWANG/slime/blob/a772cc9dd642d431f66bb45bd7b880d2df205514/slime_plugins/models/glm5_next/vision.py#L55-L74>
[sl-vision-norm]: <https://github.com/RuiningWANG/slime/blob/a372254cfd0fc0c190855e3918cd452f64bf09eb/slime_plugins/models/glm5_next/vision.py#L59-L78>
[sg-vit-block]: <https://github.com/RuiningWANG/sglang/blob/9d5900ddba5ae9681ad19647e4cea8b35f372868/python/sglang/srt/models/glm_ocr.py#L132-L146>
[sg-bi-rms]: <https://github.com/RuiningWANG/sglang/blob/9d5900ddba5ae9681ad19647e4cea8b35f372868/python/sglang/srt/hardware_backend/npu/batch_invariant_ops/npu_batch_invariant_ops.py#L55-L69>
[fia-old]: <https://github.com/RuiningWANG/slime/blob/a772cc9dd642d431f66bb45bd7b880d2df205514/slime_plugins/models/glm5_next/vision_attention.py#L15-L34>
[sl-vision-fia-full]: <https://github.com/RuiningWANG/slime/blob/a372254cfd0fc0c190855e3918cd452f64bf09eb/slime_plugins/models/glm5_next/vision_attention.py#L16-L74>
[sg-vision]: <https://github.com/RuiningWANG/sglang/blob/9d5900ddba5ae9681ad19647e4cea8b35f372868/python/sglang/srt/models/glm5_next.py#L267-L365>
[sg-bi-wiring]: <https://github.com/RuiningWANG/sglang/blob/9d5900ddba5ae9681ad19647e4cea8b35f372868/python/sglang/srt/batch_invariant_ops/batch_invariant_ops.py#L1414-L1439>
[sl-vision-rope]: <https://github.com/RuiningWANG/slime/blob/a372254cfd0fc0c190855e3918cd452f64bf09eb/slime_plugins/models/glm5_next/vision.py#L156-L194>
[sg-rope]: <https://github.com/RuiningWANG/sglang/blob/9d5900ddba5ae9681ad19647e4cea8b35f372868/python/sglang/srt/layers/rotary_embedding/base.py#L91>
[dualnew]: <../experiments/2026-11-26_01_glm53-45l-288e_release-dual-pp1/README.md>
[sl-old-attn]: <https://github.com/RuiningWANG/slime/blob/a772cc9dd642d431f66bb45bd7b880d2df205514/slime_plugins/models/glm5_next/attention.py#L77-L94>
[sl-old-conv]: <https://github.com/RuiningWANG/slime/blob/a772cc9dd642d431f66bb45bd7b880d2df205514/slime_plugins/models/glm5_next/ascendc_conv1d.py#L47-L129>
[sl-kda-input]: <https://github.com/RuiningWANG/slime/blob/a372254cfd0fc0c190855e3918cd452f64bf09eb/slime_plugins/models/glm5_next/zero_mismatch/kda_inputs.py#L5-L31>
[sg-old-prefill]: <https://github.com/RuiningWANG/sglang/blob/7a36e4014e01ed4e59549d094fcc0442ff0e905e/python/sglang/srt/hardware_backend/npu/attention/ascend_kda_backend.py#L233-L337>
[sg-p-conv]: <https://github.com/RuiningWANG/sglang/blob/9d5900ddba5ae9681ad19647e4cea8b35f372868/python/sglang/srt/layers/attention/linear/kda_backend.py#L1087-L1127>
[slot-old]: <https://github.com/RuiningWANG/sglang/blob/9d5900ddba5ae9681ad19647e4cea8b35f372868/python/sglang/srt/layers/attention/linear/kda_backend.py#L981-L1006>
[sl-new-attn]: <https://github.com/RuiningWANG/slime/blob/a372254cfd0fc0c190855e3918cd452f64bf09eb/slime_plugins/models/glm5_next/attention.py#L85-L143>
[sl-kda-recur]: <https://github.com/RuiningWANG/slime/blob/a372254cfd0fc0c190855e3918cd452f64bf09eb/slime_plugins/models/glm5_next/zero_mismatch/kda.py#L8-L33>
[sg-old-chunk]: <https://github.com/RuiningWANG/sglang/blob/7a36e4014e01ed4e59549d094fcc0442ff0e905e/python/sglang/srt/hardware_backend/npu/attention/ascend_kda_backend.py#L41-L89>
[sg-p-guard]: <https://github.com/RuiningWANG/sglang/blob/9d5900ddba5ae9681ad19647e4cea8b35f372868/python/sglang/srt/hardware_backend/npu/attention/ascend_kda_backend.py#L246-L264>
[sg-p-recur]: <https://github.com/RuiningWANG/sglang/blob/9d5900ddba5ae9681ad19647e4cea8b35f372868/python/sglang/srt/layers/attention/linear/kda_backend.py#L1336-L1380>
[sg-decode]: <https://github.com/RuiningWANG/sglang/blob/9d5900ddba5ae9681ad19647e4cea8b35f372868/python/sglang/srt/layers/attention/linear/kernels/kda_triton.py#L129-L162>
[sg-recur]: <https://github.com/RuiningWANG/sglang/blob/9d5900ddba5ae9681ad19647e4cea8b35f372868/python/sglang/kernels/ops/attention/linear/fused_sigmoid_gating_recurrent.py#L475-L535>
[sg-state]: <https://github.com/RuiningWANG/sglang/blob/9d5900ddba5ae9681ad19647e4cea8b35f372868/python/sglang/kernels/ops/attention/linear/fused_sigmoid_gating_recurrent.py#L568-L580>
[sg-snapshot]: <https://github.com/RuiningWANG/sglang/blob/9d5900ddba5ae9681ad19647e4cea8b35f372868/python/sglang/srt/zero_mismatch/kda_radix.py#L4-L22>
[sl-old-norm]: <https://github.com/RuiningWANG/slime/blob/a772cc9dd642d431f66bb45bd7b880d2df205514/slime_plugins/models/glm5_next/gated_rmsnorm.py#L7-L48>
[sl-kda-norm-select]: <https://github.com/RuiningWANG/slime/blob/a372254cfd0fc0c190855e3918cd452f64bf09eb/slime_plugins/models/glm5_next/attention.py#L70-L76>
[sl-kda-norm]: <https://github.com/RuiningWANG/slime/blob/a372254cfd0fc0c190855e3918cd452f64bf09eb/slime_plugins/models/glm5_next/zero_mismatch/kda.py#L35-L44>
[sg-norm-model]: <https://github.com/RuiningWANG/sglang/blob/9d5900ddba5ae9681ad19647e4cea8b35f372868/python/sglang/srt/models/glm5_next.py#L737-L753>
[sg-norm-wrapper]: <https://github.com/RuiningWANG/sglang/blob/9d5900ddba5ae9681ad19647e4cea8b35f372868/python/sglang/kernels/ops/attention/fla/fused_norm_gate.py#L434-L460>
[sg-norm-buffer]: <https://github.com/RuiningWANG/sglang/blob/9d5900ddba5ae9681ad19647e4cea8b35f372868/python/sglang/kernels/ops/attention/fla/fused_norm_gate.py#L213-L252>
[sl-old-index]: <https://github.com/RuiningWANG/slime/blob/a772cc9dd642d431f66bb45bd7b880d2df205514/slime_plugins/models/glm5_next/attention.py#L125-L175>
[sl-index]: <https://github.com/RuiningWANG/slime/blob/a372254cfd0fc0c190855e3918cd452f64bf09eb/slime_plugins/models/glm5_next/attention.py#L160-L190>
[sg-old-index-forward]: <https://github.com/RuiningWANG/sglang/blob/7a36e4014e01ed4e59549d094fcc0442ff0e905e/python/sglang/srt/layers/attention/dsa/dsa_indexer_kpool.py#L1873-L1917>
[sg-index]: <https://github.com/RuiningWANG/sglang/blob/9d5900ddba5ae9681ad19647e4cea8b35f372868/python/sglang/srt/layers/attention/dsa/dsa_indexer_kpool.py#L1875-L1934>
[sg-index-common]: <https://github.com/RuiningWANG/sglang/blob/9d5900ddba5ae9681ad19647e4cea8b35f372868/python/sglang/srt/zero_mismatch/indexer.py#L5-L15>
[sl-index-topk]: <https://github.com/RuiningWANG/slime/blob/a372254cfd0fc0c190855e3918cd452f64bf09eb/slime_plugins/models/glm5_next/sglang_kpool.py#L55-L106>
[sg-old-index-linear]: <https://github.com/RuiningWANG/sglang/blob/7a36e4014e01ed4e59549d094fcc0442ff0e905e/python/sglang/srt/layers/linear.py#L387-L392>
[sg-index-topk]: <https://github.com/RuiningWANG/sglang/blob/9d5900ddba5ae9681ad19647e4cea8b35f372868/python/sglang/srt/hardware_backend/npu/attention/ascend_dsa_backend.py#L348-L405>
[sg-tail]: <https://github.com/RuiningWANG/sglang/blob/9d5900ddba5ae9681ad19647e4cea8b35f372868/python/sglang/srt/hardware_backend/npu/memory_pool_npu.py#L857-L870>
[sg-kpool]: <https://github.com/RuiningWANG/sglang/blob/9d5900ddba5ae9681ad19647e4cea8b35f372868/python/sglang/srt/hardware_backend/npu/attention/ascend_dsa_backend.py#L487-L551>
[sg-kpool-storage]: <https://github.com/RuiningWANG/sglang/blob/9d5900ddba5ae9681ad19647e4cea8b35f372868/python/sglang/srt/hardware_backend/npu/memory_pool_npu.py#L924-L1002>
[sg-radix]: <https://github.com/RuiningWANG/sglang/blob/9d5900ddba5ae9681ad19647e4cea8b35f372868/python/sglang/srt/mem_cache/unified_cache/components/mamba.py#L981-L1020>
[sg-radix-page]: <https://github.com/RuiningWANG/sglang/blob/9d5900ddba5ae9681ad19647e4cea8b35f372868/python/sglang/srt/mem_cache/unified_radix_cache.py#L237-L250>
[sl-old-sfa]: <https://github.com/RuiningWANG/slime/blob/a772cc9dd642d431f66bb45bd7b880d2df205514/slime_plugins/models/glm5_next/ascendc_sparse_attention.py#L95-L155>
[sl-sfa-compact]: <https://github.com/RuiningWANG/slime/blob/a772cc9dd642d431f66bb45bd7b880d2df205514/slime_plugins/models/glm5_next/ascendc_sparse_attention.py#L32-L43>
[sl-sfa]: <https://github.com/RuiningWANG/slime/blob/a372254cfd0fc0c190855e3918cd452f64bf09eb/slime_plugins/models/glm5_next/zero_mismatch/sparse_attention.py#L13-L58>
[sg-paged-sfa]: <https://github.com/RuiningWANG/sglang/blob/9d5900ddba5ae9681ad19647e4cea8b35f372868/python/sglang/srt/hardware_backend/npu/attention/ascend_backend.py#L1904-L1925>
[sl-ep16]: <https://github.com/RuiningWANG/slime/blob/a372254cfd0fc0c190855e3918cd452f64bf09eb/slime_plugins/models/glm5_next/zero_mismatch/ep16.py#L44-L73>
[sg-old-router]: <https://github.com/RuiningWANG/sglang/blob/7a36e4014e01ed4e59549d094fcc0442ff0e905e/python/sglang/srt/models/deepseek_v2.py#L565-L590>
[sg-router]: <https://github.com/RuiningWANG/sglang/blob/9d5900ddba5ae9681ad19647e4cea8b35f372868/python/sglang/srt/models/deepseek_v2.py#L575-L602>
[sl-old-moe-builder]: <https://github.com/RuiningWANG/slime/blob/a772cc9dd642d431f66bb45bd7b880d2df205514/slime_plugins/models/glm5_next/glm5_next.py#L143-L150>
[sl-moe-builder]: <https://github.com/RuiningWANG/slime/blob/a372254cfd0fc0c190855e3918cd452f64bf09eb/slime_plugins/models/glm5_next/glm5_next.py#L155-L166>
[sl-moe-entry]: <https://github.com/RuiningWANG/slime/blob/a372254cfd0fc0c190855e3918cd452f64bf09eb/slime_plugins/models/glm5_next/moe_chunking.py#L275-L287>
[sl-ep-local]: <https://github.com/RuiningWANG/slime/blob/a372254cfd0fc0c190855e3918cd452f64bf09eb/slime_plugins/models/glm5_next/zero_mismatch/ep16_local.py#L18-L40>
[sg-local-ep-check]: <https://github.com/RuiningWANG/sglang/blob/9d5900ddba5ae9681ad19647e4cea8b35f372868/python/sglang/srt/layers/moe/fused_moe_triton/layer.py#L185-L208>
[sg-dispatch]: <https://github.com/RuiningWANG/sglang/blob/9d5900ddba5ae9681ad19647e4cea8b35f372868/python/sglang/srt/layers/moe/token_dispatcher/standard.py#L224-L267>
[sg-runner]: <https://github.com/RuiningWANG/sglang/blob/9d5900ddba5ae9681ad19647e4cea8b35f372868/python/sglang/srt/layers/moe/moe_runner/ascend.py#L387-L410>
[sl-old-swiglu]: <https://github.com/RuiningWANG/slime/blob/a772cc9dd642d431f66bb45bd7b880d2df205514/slime_plugins/models/glm5_next/ops.py#L9-L14>
[sl-swiglu]: <https://github.com/RuiningWANG/slime/blob/a372254cfd0fc0c190855e3918cd452f64bf09eb/slime_plugins/models/glm5_next/ops.py#L12-L22>
[sg-old-swiglu]: <https://github.com/RuiningWANG/sglang/blob/7a36e4014e01ed4e59549d094fcc0442ff0e905e/python/sglang/srt/hardware_backend/npu/moe/activation.py#L32-L43>
[sg-swiglu]: <https://github.com/RuiningWANG/sglang/blob/9d5900ddba5ae9681ad19647e4cea8b35f372868/python/sglang/srt/hardware_backend/npu/moe/activation.py#L30-L46>
[sg-shared-activation]: <https://github.com/RuiningWANG/sglang/blob/9d5900ddba5ae9681ad19647e4cea8b35f372868/python/sglang/srt/models/deepseek_v2.py#L485-L506>
[sl-ep16-add]: <https://github.com/RuiningWANG/slime/blob/a372254cfd0fc0c190855e3918cd452f64bf09eb/slime_plugins/models/glm5_next/zero_mismatch/ep16.py#L73-L87>
[sg-shared]: <https://github.com/RuiningWANG/sglang/blob/9d5900ddba5ae9681ad19647e4cea8b35f372868/python/sglang/srt/models/deepseek_v2.py#L895-L923>
[asc-shared-tp1]: <https://github.com/RuiningWANG/slime-ascend/blob/279c29b9846715b3c0e80be4f8fd7c4ec00c0359/script/run-glm5.3-flash-300B-8nodes-geo3k-long150-sharedtp1-fixedckpt.sh#L1-L14>
[quality-root]: <../experiments/2026-11-27_01_glm53-45l-288e_8node-quality/README.md>
[sg-replicated-partial]: <https://github.com/RuiningWANG/sglang/blob/9d5900ddba5ae9681ad19647e4cea8b35f372868/python/sglang/srt/layers/moe/utils.py#L915-L923>
[sg-shared-add]: <https://github.com/RuiningWANG/sglang/blob/9d5900ddba5ae9681ad19647e4cea8b35f372868/python/sglang/srt/models/deepseek_v2.py#L1367-L1380>
[sg-ffn]: <https://github.com/RuiningWANG/sglang/blob/9d5900ddba5ae9681ad19647e4cea8b35f372868/python/sglang/srt/models/glm5_next.py#L1057-L1080>
[sg-ordered]: <https://github.com/RuiningWANG/sglang/blob/9d5900ddba5ae9681ad19647e4cea8b35f372868/python/sglang/srt/zero_mismatch/ordered_moe.py#L6-L22>
[sg-old-dp-reduce]: <https://github.com/RuiningWANG/sglang/blob/7a36e4014e01ed4e59549d094fcc0442ff0e905e/python/sglang/srt/layers/layer_boundary/ops.py#L306-L323>
[sg-exit]: <https://github.com/RuiningWANG/sglang/blob/9d5900ddba5ae9681ad19647e4cea8b35f372868/python/sglang/srt/layers/layer_boundary/exit.py#L403-L425>
[frozen]: <../experiments/2026-11-24_01_glm53-45l-288e_dual-ep16-frozen/双机EP16复现与路径核对.md>
[ep2-old]: <https://github.com/RuiningWANG/slime/blob/2829aac970fbfd54566d45679b4b3798c49f42eb/slime_plugins/models/glm5_next/moe_parity.py#L99>
[early32]: <../experiments/2026-11-23_02_glm53-45l-32e_four-engine-rl/README.md>
[mean-old]: <https://github.com/RuiningWANG/slime/blob/a772cc9dd642d431f66bb45bd7b880d2df205514/slime_plugins/models/glm5_next/glm5_next.py#L93-L102>
[sl-mean-call]: <https://github.com/RuiningWANG/slime/blob/a372254cfd0fc0c190855e3918cd452f64bf09eb/slime_plugins/models/glm5_next/glm5_next.py#L99-L107>
[sl-mean]: <https://github.com/RuiningWANG/slime/blob/a372254cfd0fc0c190855e3918cd452f64bf09eb/slime_plugins/models/glm5_next/zero_mismatch/final_mean.py#L7-L17>
[sg-bi-mean]: <https://github.com/RuiningWANG/sglang/blob/9d5900ddba5ae9681ad19647e4cea8b35f372868/python/sglang/srt/hardware_backend/npu/batch_invariant_ops/npu_batch_invariant_ops.py#L17-L36>
[sg-lm-head]: <https://github.com/RuiningWANG/sglang/blob/9d5900ddba5ae9681ad19647e4cea8b35f372868/python/sglang/srt/models/glm5_next.py#L1374-L1396>
[sg-lm-call]: <https://github.com/RuiningWANG/sglang/blob/9d5900ddba5ae9681ad19647e4cea8b35f372868/python/sglang/srt/models/glm5_next.py#L1768-L1778>
[module]: <../experiments/2026-11-30_01_glm53-4l-288e_4card-module-ablation/README.md>
[score-old]: <https://github.com/RuiningWANG/slime/blob/a772cc9dd642d431f66bb45bd7b880d2df205514/slime/utils/ppo_utils.py#L511-L531>
[sl-logp]: <https://github.com/RuiningWANG/slime/blob/a372254cfd0fc0c190855e3918cd452f64bf09eb/slime/utils/ppo_utils.py#L534-L556>
[sg-logp]: <https://github.com/RuiningWANG/sglang/blob/9d5900ddba5ae9681ad19647e4cea8b35f372868/python/sglang/srt/layers/sampler.py#L731-L742>
[sg-prefill-logp]: <https://github.com/RuiningWANG/sglang/blob/9d5900ddba5ae9681ad19647e4cea8b35f372868/python/sglang/srt/layers/logprob_processor.py#L497-L507>
[five]: <../experiments/2026-12-03_04_glm53-45l-288e_8node-five-step/八机五步RL对比报告.md>
[sg-bi-enable]: <https://github.com/RuiningWANG/sglang/blob/9d5900ddba5ae9681ad19647e4cea8b35f372868/python/sglang/srt/model_executor/model_runner.py#L887-L901>
[asc-recompute]: <https://github.com/RuiningWANG/slime-ascend/blob/279c29b9846715b3c0e80be4f8fd7c4ec00c0359/script/run-glm5.3-flash-300B-8nodes-geo3k-long150-sharedtp1-fastio-profile-first.sh#L80-L112>
[sl-autograd]: <https://github.com/RuiningWANG/slime/blob/a372254cfd0fc0c190855e3918cd452f64bf09eb/slime_plugins/models/glm5_next/zero_mismatch/autograd.py#L4-L11>
[sl-kda-all]: <https://github.com/RuiningWANG/slime/blob/a372254cfd0fc0c190855e3918cd452f64bf09eb/slime_plugins/models/glm5_next/zero_mismatch/kda.py#L8-L44>
[grad]: <../experiments/2026-12-03_04_glm53-45l-288e_8node-five-step/八机五步-grad_norm核对.md>
[sl-kda-head-fwd]: <https://github.com/RuiningWANG/slime/blob/a372254cfd0fc0c190855e3918cd452f64bf09eb/slime_plugins/models/glm5_next/ascendc_kda.py#L173-L181>
[sl-kda-head-bwd]: <https://github.com/RuiningWANG/slime/blob/a372254cfd0fc0c190855e3918cd452f64bf09eb/slime_plugins/models/glm5_next/ascendc_kda.py#L275-L283>
[sl-ready]: <https://github.com/RuiningWANG/slime/blob/a372254cfd0fc0c190855e3918cd452f64bf09eb/slime/backends/sglang_utils/sglang_engine.py#L49>
[asc-ckpt]: <https://github.com/RuiningWANG/slime-ascend/blob/279c29b9846715b3c0e80be4f8fd7c4ec00c0359/script/run-glm5.3-flash-300B-8nodes-geo3k-long150-sharedtp1-fastio-profile-first.sh#L60-L73>
[asc-profile]: <https://github.com/RuiningWANG/slime-ascend/blob/279c29b9846715b3c0e80be4f8fd7c4ec00c0359/script/run-glm5.3-flash-300B-8nodes-geo3k-long150-sharedtp1-fastio-profile-first.sh#L122-L133>
[asc-run]: <https://github.com/RuiningWANG/slime-ascend/blob/279c29b9846715b3c0e80be4f8fd7c4ec00c0359/script/run-glm5.3-flash-300B-8nodes-geo3k-npu.sh#L37-L110>
[slot-guard]: <https://github.com/RuiningWANG/sglang/blob/f3c0ec271749418b9307a2295a4769508856a358/python/sglang/srt/layers/attention/linear/kda_backend.py#L981-L1015>
[slot-recur]: <https://github.com/RuiningWANG/sglang/blob/f3c0ec271749418b9307a2295a4769508856a358/python/sglang/srt/layers/attention/linear/kda_backend.py#L1066-L1086>
[slot-pack]: <https://github.com/RuiningWANG/sglang/blob/f3c0ec271749418b9307a2295a4769508856a358/python/sglang/srt/layers/attention/linear/kda_slot_conv.py#L10-L36>
[slot-conv]: <https://github.com/RuiningWANG/sglang/blob/f3c0ec271749418b9307a2295a4769508856a358/python/sglang/srt/layers/attention/linear/kda_slot_conv.py#L39-L49>
[pr-sl-kda]: <https://github.com/RuiningWANG/slime/pull/17/files>
[pr-sg-kda]: <https://github.com/RuiningWANG/sglang/pull/7/files>
[early16]: <../experiments/2026-11-18_02_glm53-45l-16e_quality-and-parity/README.md>
[kimi-cfbi]: <https://github.com/Inferact/zero-mismatch-rl/blob/136aca87d8158adae94b5a272fa4a8a6d5cd6939/cases/kimi-k3.1/reports/kda-cfbi-design.md>
[tune-sum-kernel]: <https://github.com/RuiningWANG/sglang/blob/1426f4d1cfb2359512686038fbcd67796eb03fe6/python/sglang/srt/hardware_backend/npu/glm53_ordered_reduce.py#L9>
[tune-commit-sum]: <https://github.com/RuiningWANG/sglang/commit/1426f4d1cfb2359512686038fbcd67796eb03fe6>
[tune-sum-guard]: <https://github.com/RuiningWANG/sglang/blob/1426f4d1cfb2359512686038fbcd67796eb03fe6/python/sglang/srt/hardware_backend/npu/glm53_parity.py#L32>
[tune-kda-train]: <https://github.com/RuiningWANG/slime/blob/c11024e9b0d27a27d05b28f9326baae664ba1c3b/slime_plugins/models/glm5_next/npu_backend.py#L263>
[tune-kda-tile]: <https://github.com/RuiningWANG/sglang/blob/0817393b9423ec38d0a7be4f34ca100c24a73e61/python/sglang/kernels/ops/attention/fla/fused_sigmoid_gating_recurrent.py#L381>
[tune-moe-source]: <https://github.com/RuiningWANG/slime/blob/bb69cbc779a558bc28cd8f24aac633082513e9bc/slime_plugins/models/glm5_next/moe_parity.py#L70>
[historic]: <../experiments/2026-11-20_01_glm53-45l-16e_fixed-replay-tuning/全层16专家固定负载RL单步调优报告.md>
[early4]: <../experiments/2026-11-16_01_glm53-4l-288e_synthetic-parity/README.md>
[native-log]: <../experiments/2026-12-03_04_glm53-45l-288e_8node-five-step/native-driver.log>
[aligned-log]: <../experiments/2026-12-03_04_glm53-45l-288e_8node-five-step/aligned-driver.log>
[three-log]: <../experiments/2026-11-27_02_glm53-45l-288e_8node-online-aligned/job-driver-glm53-full-20261127_align8_sharedtp1_fastio_first3_02.log>
[warm]: <../experiments/2026-12-01_02_glm53-4l-288e_kda-warm-recheck/README.md>
[cannbot]: <https://gitcode.com/cann/cannbot-knowledge/blob/1b0928fd739485e9544002d89ae83aa239146a8c/.agents/skills/knowledge-query/modes/performance-optimization/MODE.md>
[module-new]: <../experiments/2026-12-01_03_glm53-4l-288e_attention-ablation-recheck/README.md>
[archive]: <../README.md>
[old-vis-table]: <https://github.com/RuiningWANG/slime/blob/a772cc9dd642d431f66bb45bd7b880d2df205514/slime_plugins/models/glm5_next/vision.py#L148-L161>
[old-sg-pool]: <https://github.com/RuiningWANG/sglang/blob/7a36e4014e01ed4e59549d094fcc0442ff0e905e/python/sglang/srt/hardware_backend/npu/attention/ascend_dsa_backend.py#L491-L520>
[old-sg-radix]: <https://github.com/RuiningWANG/sglang/blob/7a36e4014e01ed4e59549d094fcc0442ff0e905e/python/sglang/srt/mem_cache/unified_cache/components/mamba.py#L981-L1015>
[old-sg-runner]: <https://github.com/RuiningWANG/sglang/blob/7a36e4014e01ed4e59549d094fcc0442ff0e905e/python/sglang/srt/layers/moe/moe_runner/ascend.py#L386-L404>
