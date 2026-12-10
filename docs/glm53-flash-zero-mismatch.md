# GLM-5.3 Flash 训推一致性的代码改动对照与性能优化

在八机 64 张昇腾 NPU 上，45 层、288 路由专家的 BF16 模型完成了三步真实 Geo3K 强化学习（RL）。Actor 用自己的权重重算真实生成的回答，**384 条回复、464,535 个有效回复 token 的 FP32 logprob 与推理端逐位相同**。三个策略版本都通过，三步 loss 和梯度范数均非零。单独用相同的 601 道图文题测初始策略，原生版答对 **455** 道，一致版答对 **454** 道，差 **−0.1664 个百分点**。[逐 token 审计][audit] · [训练逐步指标][trainsteps] · [配对答题结果][quality]

达成零差用了三种不同的修改方向。视觉注意力和 KDA 让训练复用推理前向，MoE 路由器让推理采用训练的投影舍入位置，跨卡专家求和则让两端调用同一个有序归约实现。随后在**四卡、4 层、每条回复固定 512 token** 的对照中，两次 KDA decode 优化分别让 RL 整步耗时下降 **36.91%** 和 **7.89%**。两次各有自己的对照组。[跨槽配对][cross] · [连续写入配对][inter]

## 1. 对照版本、执行路径和验收口径

| 代码仓 | 11 月 27 日发布基线 | 对照实现 | 负责什么 |
|---|---|---|---|
| Slime | `a772cc9` | `a372254` · [PR #19][pr-sl] | Megatron 模型插件、Actor 前向与反向、词表评分 |
| SGLang | `7a36e40` | `9d5900d` · [PR #15][pr-sg] | 昇腾推理、请求状态、专家通信、采样评分 |
| slime-ascend | `cd5f8b2` | `279c29b` · [PR #6][pr-asc] | 两端运行开关、八机并行、部署与检查点 |
| SGLang 后续性能提交 | 已对齐的 `9d5900d` | `f3c0ec2` · [PR #16][pr-opt] | 在上述推理版本上优化 KDA 单 token decode |

代码索引固定到提交。11 月 27 日的数据来自当时的八机运行归档，12 月 1 日的性能部分另有最终源码指纹。训练入口通过 `--spec` 加载 `slime_plugins.models.glm5_next`，按层规格构建实际模块。`glm5_next/zero_mismatch/` 是 Slime 里为该模型新增的适配代码，`slime-ascend` 提供两端读取的运行开关。[模型入口][sl-model] · [层规格][sl-layer-spec] · [运行开关][asc-switch] · [性能实验源码指纹][opt-source]

| 数值目标 | 固定什么、改变什么 | 应比较的量 |
|---|---|---|
| BI，批次不变性 | 固定一个请求的输入和权重，改变同批的其他请求、批大小或顺序 | 按该请求的逻辑 token 取回输出，检查位模式 |
| PD，预填充 / 解码一致性 | 固定历史 token，以整段或分块预填充（prefill）及逐 token 解码（decode）到达同一位置 | 比较该位置的输出、卷积历史、递推状态与有效缓存 |
| 训推前向一致性 | 固定策略版本、图像、提示词和实际生成的 token ID，Actor 与 SGLang 独立前向 | 对每个有效回复位置比较 FP32 选中词 logprob，同时核对框架 `train/train_rollout_logprob_abs_diff`、最大绝对差和位差数 |

`logprob` 指模型给**实际选中的 token** 的条件对数概率。第一个回复 token 由提示词最后位置的 logits 评分，以后每个 token 以此前的真实回复为条件。审计按样本身份、回复位置和掩码对齐，排除提示词和填充。独立答题精度用同图同题同评分器计算，回答的是另一个问题。[正式审计][audit] · [独立评测][quality]

```mermaid
flowchart TD
    X["策略 θ、图像与提示词"] --> R["SGLang rollout<br/>实际采样并记录回复 ID 和分数"]
    X --> A["Slime / Megatron Actor<br/>用自身权重做前向"]
    R -->|"同一串回复 ID"| A
    R -->|"冻结轨迹"| P["SGLang prefill 重评分<br/>排查 prefill 与 decode 分歧"]
    R --> C["按请求和回复位置核对 FP32 位型"]
    A -->|"独立重算分数"| C
    P -->|"定位用的第三路分数"| C
    A --> U["梯度更新与权重同步"]
    U --> N["下一轮使用更新后的策略复验"]
```

### 各模块的修改方向

| 模型或执行边界 | 训练侧改动 | 推理侧改动 | 对齐对象 |
|---|---|---|---|
| [视觉编码器](#vision) | 残差归一化、注意力前向用推理 BI 入口，二维旋转编码复用推理查表 | 提供已有视觉实现和 BI 算子 | BI、训推前向 |
| [KDA 线性注意力](#kda) | 按样本做短卷积，递推与输出门控复用推理前向，保留原生反向 | 普通 BF16 prefill 用 decode 的递推内核推进状态，按请求维护快照 | PD、训推前向 |
| [Indexer、K-pool、稀疏注意力](#sparse) | 共用投影，训练 KV 改排成分页算子输入 | 共用投影，修正压缩键写址、尾环与前缀复用边界 | BI、PD、训推前向 |
| [前馈网络与混合专家](#moe) | EP16 本地专家使用推理算子，按同一位置加入共享输出 | 路由投影对齐训练，启用完整共享专家，两侧固定跨 rank 加和顺序 | 训推前向、推理质量 |
| [mHC、语言头、采样评分](#score) | 多流均值与选中词评分改用公共 BI 入口 | 保留 BF16 语言头，采样与 prefill 重评分统一词表归约 | BI、PD、训推前向 |
| [部署与反向](#backward) | 按模块启用对齐前向，保留原生梯度来源 | 设置确定性、同步服务元数据，分别控制 prefill 和 decode 的图执行 | 运行条件、更新后复验 |
| [KDA 解码性能](#perf) | 四卡两次直接对照使用相同训练实现 | 跨请求槽合批，随后优化四点卷积窗口写入 | 在已对齐的前向上降低耗时 |

<a id="vision"></a>

## 2. 视觉塔的三处改动如何影响第一个文本层

Geo3K 同时输入题图和文本。固定题图与权重后，若视觉嵌入已经不同，后面即使读取同一批文本 token 也在执行不同的前向。双机排查曾在异常图片上固定其余条件，单独换旋转编码表后，三幅图的视觉输出恢复逐位一致。[双机新基线验收][dualnew] · [分层排查记录][fullreport]

| 边界 | 基线调用 | 对齐实现及原因 |
|---|---|---|
| 残差相加与 RMSNorm（均方根归一化） | 训练用融合的 `npu_add_rms_norm`，同时产出残差和归一化值 | 训练复用推理侧 `npu_add_rms_norm_batch_invariant`。显式求 `r=x+residual`，返回同一个 `r` 供残差支路，并对它调用 `npu_rms_norm`。加法结果在两条支路的舍入位置相同。此处复用的是已有算子的组合。[原训练调用][vis-old] · [对齐调用][sl-vision-norm] · [封装实现][sg-bi-rms] |
| 视觉注意力 | 训练 `_VisionFIA.forward` 调普通 `npu_fused_infer_attention_score` | BF16 分支将函数换成批次不变的融合推理注意力评分（FIA）。Q/K/V、各图的序列边界及缩放由训练侧提供。有梯度时沿用现有显式反向，用保存的 Q/K/V 按图重算无因果掩码、无 dropout 的注意力，再取 Q/K/V 梯度。[原 FIA][fia-old] · [前向与反向][sl-vision-fia-full] |
| 二维 RoPE（旋转位置编码） | 训练用视觉模型自身的频率生成路径，推理用 SGLang 的旋转表 | 训练在目标 NPU 上用 SGLang `RotaryEmbedding` 生成 FP32 正余弦表，转为 BF16 缓存，再按图像的二维位置取表、重组。设备或 dtype 改变时清空缓存。这里对齐了系数的生成、舍入和取址。[训练查表][sl-vision-rope] · [推理视觉实现][sg-vision] |

<a id="kda"></a>

## 3. KDA 如何在分块 prefill、逐 token decode 和训练重算中推进同一状态

KDA（Kimi Delta Attention）每层为每个请求保存两类历史。**短卷积历史**保存每通道最近三个投影值，用来组成下一个四点窗口。**状态空间模型（SSM）的递推矩阵**保存此前 token 累积的键值关联，交付路径为 FP32，物理布局为 `[槽, 值头, 值维, 键维]`。二者必须属于同一请求、停在同一逻辑位置。[短卷积输入][sl-kda-input] · [内核状态读写][sg-recur] · [最终写回][sg-state]

| 步骤 | 基线 | 最终调用与原因 |
|---|---|---|
| 训练 Q/K/V 短卷积 | `KimiDeltaAttention.forward` 分别投影并执行三套训练短卷积，BF16 NPU 使用 AscendC 路径 | `project_and_convolve` 保留各自的参数。将三路 `[B,T,C]` 沿通道拼接为 `[B,T,3C]`，按同样顺序拼权重，再按 `cu_seqlens` 切出每条样本。转为通道优先后调用服务侧 `causal_conv1d_fn_native`，最后拆回 Q/K/V。逐通道卷积允许合并派发，按样本切开则防止上一道题的尾部污染下一题。[原训练][sl-old-attn] · [原短卷积][sl-old-conv] · [新调用][sl-kda-input] |
| 推理 prefill 与 decode | 原生 Ascend prefill 在核外处理门控及 Q/K 归一化，走 `chunk_kda_fwd` 的 64-token 内部分块。decode 则用请求状态做递推 | 开启对齐的普通 BF16 prefill 时，Ascend 子类分派到 `_zero_mismatch_prefill`。每条请求的 Q/K/V、原始门控 `a/b`、状态槽和 `[0,L]` 偏移交给 `TritonKDAKernel.decode`，一次调用顺序处理本段 L 个 token。单 token 解码在同一递推规则下更新一项。该前向递推是 Triton 实现。[原 prefill][sg-old-prefill] · [原 64-token 算法][sg-old-chunk] · [新分派][sg-p-guard] · [逐请求递推][sg-p-recur] · [decode 入口][sg-decode] |
| 训练递推及输出门 | 训练走原生 `chunk_kda` 和 `FusedRMSNormGated` | `shared_kda` 在 BF16 NPU、打包批次和 CP1 配方上为每条独立样本清零临时 FP32 槽，输入自身投影，调用同一 `decode`。`SharedGatedNorm` 用服务侧高层 `rms_norm_gated(..., activation="sigmoid")`，最后 `o_proj`。原训练门控已复用过底层归一化函数，本次统一了高层调用和写回路径。[原门控][sl-old-norm] · [训练入口][sl-new-attn] · [递推及门控][sl-kda-all] · [推理门控][sg-norm-model] |

`TritonKDAKernel.decode()` 将三个参数原样交给融合递推核。这几行同时解释了**上一块状态从哪里读**和**本次要处理多少个 token**。[参数传递源码][sg-decode]

```python
initial_state_source=ssm_states,
initial_state_indices=cache_indices,
cu_seqlens=query_start_loc,
```

前两项选择状态池及其中的请求槽，第三项给出打包序列的起止偏移。下一块继续传相同的槽号，第一块写回的状态就成为下一块的初始条件。

**为什么要逐位检查 FP32 状态。** 把单头状态按数学记号写成键维 × 值维的矩阵 `S`。归一化后的键为 `k`，查询 `q` 含查询缩放。每个 token 先用遗忘门衰减旧状态得到 `S′`，用 `S′ᵀk` 预测当前值，再把带权预测误差写回。查询读出的是已经更新的状态。数学上可概括为

$$
S'_t=\operatorname{diag}(\exp(g_t))S_{t-1},\qquad
S_t=S'_t+k_t\big[\beta_t(v_t-{S'_t}^\top k_t)\big]^\top,\qquad
o_t=S_t^\top q_t .
$$

式中 `k`、`v` 和 `q` 都按列向量书写。`g` 控制遗忘，`β` 控制写入，输出端另有 `sigmoid(z)` 乘在 RMSNorm 结果上。即使本步 BF16 输出碰巧相同，状态低位也可能在后续 token 上变成可见差异。因此 PD 验收同时比较输出和状态。[递推运算与读出][sg-recur] · [输出门与投影][sl-new-attn]

```mermaid
flowchart TD
    P1["请求 A · prefill 第 1 块<br/>位置 0 至 511"] --> S1["A 的在线槽<br/>卷积历史与 SSM 对应位置 511"]
    S1 --> P2["同一请求下一个块<br/>例如位置 512 至 699"]
    P2 --> S2["A 的在线槽更新到位置 699"]
    S2 --> D["首个回复 token 已由提示末位评分<br/>decode 把它作为位置 700 的输入"]
    D --> S3["读取 A 的槽并写回位置 700<br/>输出用于评分下一个 token"]
    S1 -.-> R["可复用前缀另存跟踪槽<br/>按实际快照长度恢复"]
```

图中 700-token 提示是示例。八机配方每条注意力 lane 的 prefill 预算为 512 token，末块可以更短。续块读取本请求已有的状态。没有缓存前缀的新请求和每条独立训练样本都从零状态开始。若快照点在块内，代码先复制块初状态到跟踪槽，再重放到快照点。快照在块末时直接复制最终状态。512 是服务调度预算，64 是原生 chunk 内核的算法分块。[快照选择][sg-snapshot] · [块内重放与块末复制][sg-p-recur] · [八机运行配置][fullreport]

<a id="sparse"></a>

## 4. 稀疏注意力的历史位置选择与分页计算

模型的 Indexer 为候选历史打分，K-pool 把一组 token 的 Indexer 键压缩成代表键，稀疏注意力最后读取被选中的 token 的 KV（键和值）。排查按这三步走。若两端已经选中不同的位置，比较最后一次注意力矩阵乘很难定位首个偏差。[训练侧选择与注意力入口][sl-sfa-call] · [推理侧 Top-K][sg-index-topk]

| 对照点 | 修改前 | 修改后及其数值意义 |
|---|---|---|
| Q、K、压缩门与每头评分权重 | 训练分别调用 `nn.Linear` 或 `F.linear`，推理经 `ReplicatedLinear` 等入口。每头权重原先两端都在 FP32 投影、乘 `1/√H` 后转 BF16 | 双端进入 `project_rows`，整理成连续二维行，共用 `npu_mm_batch_invariant`。`project_head_weights` 保留原来的缩放与 BF16 转换次序，K 的 LayerNorm 在 FP32 完成。这样批大小改变时，两端仍用相同投影。接近 Top-K 边界时，一次舍入足以换掉入选位置。[原训练][sl-old-index] · [原推理][sg-old-index-forward] · [共享投影][sg-index-common] · [训练接入][sl-index] · [推理接入][sg-index] |
| 增量压缩和前缀复用 | 服务侧 decode 用 `kpool_decode_update_and_maybe_write_cache`，Radix 前缀树另行处理快照 | 对齐分支用 `kpool_write_tail_and_maybe_compress`。用 `K+1` 槽先写当前 token 的键与压缩分数，请求槽索引转 int64，组闭合时按页表显式求压缩键的目标地址。Radix 选出实存的状态快照，再检验是否到完整压缩页边界。命中前缀后，代表键与递推状态应对应同一段历史。[写入与有效行检查][sg-kpool] · [尾槽分配][sg-tail] · [Radix 插入][sg-radix] |
| 稀疏注意力前向 | Slime 用打包的 TND（token、头、头维）KV 和 `sparse_mode=0` 调 `npu_sparse_flash_attention` | 训练保留算子名和自己的 Q/KV。按样本将全局稀疏索引改成样本内索引，保留有效项顺序、移走无效项，再将 KV 填充成页。传 `block_table`、`layout_kv="PA_BSND"`、`sparse_mode=3`、`attention_mode=2`，走推理分页分支。有梯度时保留原生反向。这使训练按推理的布局、索引和模式访问同一批 token。[原训练][sl-old-sfa] · [分页适配][sl-sfa] · [推理算子调用][sg-paged-sfa] |

**地址示例。** 设每池 4 个 token、每压缩页 2 个池，当前请求的第 0 张逻辑页映射到物理页 7。收到位置 7 时，逻辑位置 4、5、6、7 在 5 槽尾环中的槽号依次为 4、0、1、2。算子按这些位置读取 K 和压缩分数，对每个通道把分数与池内位置偏置相加、做 softmax，再加权汇总 K。得到的第 1 号池代表键写在物理页 7 的槽 1，即展平后的行 15。后续 Indexer 读取这行选池，而注意力用自己的 KV 页表读取选中的 token。训练分页适配内部使用的 64 槽临时页、此例的 2 池压缩页、服务端的 512-token 调度预算各有不同用途。[存储分配][sg-kpool-storage] · [写址实现][sg-kpool] · [训练临时页][sl-sfa]

<a id="moe"></a>

## 5. MoE 的专家选择、共享输出与跨卡加法顺序

全量模型每个 MoE（混合专家）层有 288 个路由专家，每个 token 激活 8 个，另有共享专家。一个 EP16 专家并行组有 16 个 rank（组内进程），每个持有 18 个完整路由专家。推理 TP16 是引擎的基础张量并行组宽，Attention DP16 下每条注意力 lane 的实际 Attention TP 为 1。路由专家的归属、共享专家的 TP 切分、最后的跨卡加法是三个独立决策。[训练 EP16 约束与所有权][sl-ep16] · [实际拓扑][fullreport]

| 边界 | 基线或中间候选 | 对齐实现 |
|---|---|---|
| 路由投影与 Top-8 | 推理有把激活和权重先升为 FP32 再做 `F.linear` 的分支。专家 ID 相同，路由权重仍可能有位差 | 推理对齐训练的 BF16 投影，先得到 BF16 logits，再转 FP32 执行带校正偏置、归一化的 sigmoid Top-8。探针中原有 1 个权重不同，改后 8 个权重全部相同。[原推理路由][sg-old-router] · [新路由][sg-router] · [训练 Top-K][sl-ep16] |
| 路由分发和本地专家 | Megatron 原生层使用自己的分发与合并。SGLang 的 dispatcher 能映射到本地 ID，但原 Ascend runner 初始化按全局专家数计数 | 训练 `AlignedMoELayer → serving_forward_ep16` 收集各 rank 的有效激活行，保留来源与长度。两端对齐本地编号和权重栈，`local_id=global_id−18×rank`，超出本地范围标为 `−1`。按本地 18 个专家做路由初始化、分组矩阵乘 `w13`、激活、分组矩阵乘 `w2`、按原 token 与路由权重回收。训练仍有原生图负责反向。[原训练层][sl-old-moe-builder] · [训练适配][sl-moe-entry] · [本地执行][sl-ep-local] · [推理 runner][sg-runner] |
| 限幅 SwiGLU 激活 | 两端存在把 gate/up 提至 FP32、限幅后分开执行 SiLU 与乘法的路径，共享专家还可进另一融合入口 | 训练与推理在 BF16 输入上对 gate 做上限裁剪，对 up 做双边裁剪，按 gate、up 顺序拼回，统一调用 `npu_swiglu`。统一了融合算子的输入值和舍入边界。[原训练][sl-old-swiglu] · [原推理][sg-old-swiglu] · [训练入口][sl-swiglu] · [推理入口][sg-swiglu] |
| 共享专家权重布局 | TP16 候选把 gate/up/down 按中间维切成 16 份，部分积各自舍入。候选独立评分 447/601 | 推理启用完整的共享专家 TP1，将完整的三个投影留在每个副本。最终配对得分 454/601，原生为 455/601。早期两种 FP32 语言头候选未通过质量门槛，最终保留 BF16 语言头。[共享专家构建][sg-shared] · [TP1 启动入口][asc-shared-tp1] · [质量候选与逐题记录][quality-root] |
| 共享输出相加、跨卡归约 | 一版训练先加总路由部分和、转回 BF16，最后才加共享输出。推理实际在 GLM 的 FFN（前馈网络）边界先计入共享输出再归约 | 两端在组内 rank 0 将共享输出加入**已缩放的 BF16 路由部分和**，只加一次。按目标 lane 的实际行数交换部分和，再按固定源 rank 次序以 FP32 相加，末尾转回 BF16。训练与推理调用相同的 `reduce_rank_order`。[训练加法][sl-ep16-add] · [推理加法][sg-shared-add] · [GLM 的 FFN 调用][sg-ffn] · [实际归约入口][sg-exit] · [公共实现][sg-ordered] |

```mermaid
flowchart TD
    A["rank 0 · 本地路由部分和 R0"] --> B["先加共享输出，再舍入为 BF16"]
    C["rank 1 至 15 · 各自的 BF16 路由部分和"] --> T["AllToAllV 按目标 token 行数交换"]
    B --> T
    T --> L["每个目的 rank 收到本地 token 的 16 份贡献"]
    L --> SUM["依源 rank 0 → 15 顺序逐项升至 FP32 并相加"]
    SUM --> F["末尾转 BF16 · 返回本注意力 lane"]
```

**为什么只升到 FP32 还不够。** AllToAllV 允许不同目的 rank 接收不同数量的 token 行，交换本身不做加法。`all_to_all_single` 先按 `sizes` 切分，接收端整理为 `[源 rank, 本地 token 行, hidden]`，再决定加法次序。比如两份路由贡献为 `256`、`−256`，共享贡献为 `1`。先把路由抵消再加共享，得到 1。按推理顺序先算 `BF16(256+1)`，它舍入为 256，最后抵消为 0。**共享输出加在哪里**与**跨卡以什么顺序加**都能单独改变结果。[原 ReduceScatter][sg-old-dp-reduce] · [有序交换与累加][sg-ordered]

在旧基线的全量双机冻结轨迹上，BF16 ReduceScatter、升为 FP32 的 HCCL（昇腾集合通信库）ReduceScatter、有序交换后累加，三种方案的样本平均 `logpdiff` 依次为 **0.0316585662 → 0.0069070889 → 0**。在新基线另一次接入中，训练“归约后加共享”的候选首步仍为 **0.02473731**，因此还必须对齐加法位置。最终源码显式检查 EP16、288 个专家、本地连续 18 个专家与 Top-8。早期 Top32 的 EP2 修复有独立实现和独立实验记录。[双机冻结实验][frozen] · [新基线排查记录][fullreport] · [历史 EP2 实现][ep2-old]

<a id="score"></a>

## 6. 从最后一层 hidden state 到回复分数

| 边界 | 修改前 | 修改后与核验办法 |
|---|---|---|
| 最终 mHC 多流超连接 | 训练对多条隐藏状态流转 FP32 后直接 `mean`，再转回模型 dtype | 两端共用 `npu_mean_batch_invariant`。沿指定流维移轴、转成连续的末维再求均值，结果转回 BF16。训练保留原均值的导数，每条流分到上游梯度的 `1/流数`。先比语言头输入的 hidden state，可识别此处已经出现的位差。[原训练][mean-old] · [训练收缩][sl-mean] · [归约布局][sg-bi-mean] |
| LM Head（词表投影层） | 普通或固定分块的 FP32 投影曾作为质量候选 | 八机最终版保留 BF16 LM Head。可在同一 hidden state 上先比词表 logits，再比目标 token 的 logprob。四卡消融里的“LM Head”单项测的是其 BF16 投影的 BI 矩阵乘，验收口径独立。[质量候选][quality-root] · [模块对照][module] |
| 采样返回分数及 Actor 重算 | 训练沿用原生词表评分，采样与 prefill 重评分分别计算，后者可走快速 logsumexp 路径 | NPU、词表 TP1 时，训练将**自己的** logits 转 FP32，按需要应用词表掩码，调用 `npu_log_softmax_batch_invariant`，再 gather 实际回复 ID。推理采样也用自己的 logits 算分，prefill 重评分关闭快速分支并经 BI 注册使用相同归约。熵和训练梯度沿用原路径。[原训练评分][score-old] · [训练评分][sl-logp] · [推理采样][sg-logp] · [prefill 开关][sg-prefill-logp] · [BI 注册][sg-bi-register] |

对词表 logits `z` 和实际选中词 `y`，分数是 `z[y] − log(Σ exp(z[j]))`，求和范围为有效词表。即使 `z[y]` 相同，只要分母走了不同的浮点归约，就可能出现最后一位差异。`--use-rollout-logprobs` 决定 RL 损失使用哪份旧策略分数。11 月 27 日八机验收开启该参数，并另外核验 Actor 独立重算。12 月 3 日八机五步对照两版都关闭该参数，一致版五步仍然为零。[八机三步配置与审计][fullreport] · [八机五步实跑配置][five]

<a id="backward"></a>

## 7. 训练如何反向，实验如何保证走到目标代码

**`ServingValue` 的两个输入各有用途。** 以 KDA 为例，训练先用自己的输入和权重得到服务侧算法的前向值，同时在需要梯度时用原生 `chunk_kda` 建训练图。`ServingValue.apply(native, serving)` 的 `forward` 返回 `serving`，`backward` 把上游梯度交给 `native`，给 `serving` 返回 `None`。分页稀疏注意力和 EP16 MoE 也复用该机制。视觉 FIA 则由自定义 `backward` 重算注意力后求梯度。训练框架的激活重计算是独立的设置，用于权衡显存与计算量。[桥接源码][sl-autograd] · [KDA][sl-kda-all] · [稀疏注意力][sl-sfa] · [MoE][sl-moe-entry] · [视觉反向][sl-vision-fia-full]

逐 token 零差验收的是**前向值**。八机五步对照的裁剪前梯度范数为原生 **0.176–0.300**、一致版 **423.45–1,751.80**，后一组五步均触发裁剪。现有记录未定位第一个有差异的参数。门控归一化的公共高层函数可复用输入缓冲，而训练适配随后才建立原生归一化图。要判断对梯度的影响，需要保留同一份原始输入分别核对 `dx`、门梯度与权重梯度。[五步梯度核对][grad] · [门控适配][sl-kda-all] · [缓冲区选择][sg-norm-buffer]

正式八机配方使用训练 TP1 / PP4 / CP1 / DP16 / EP16 / ETP1，流水段层数 `12/11/11/11`。推理为 4 个双机引擎，每个 TP16 / Attention DP16 / EP16，启用 DP LM Head。PP 是流水并行，CP 是上下文并行，DP 是数据并行，ETP 是单个专家内部的张量并行。Geo3K 每步 16 题 × 8 条回复，提示、回复、总上下文上限为 2,048 / 2,048 / 4,096 token。[八机脚本][asc-run] · [实际运行配置][fullreport]

`GLM53_ZERO_MISMATCH=1` 选择相应源码分支，并在配置函数里调用、核验 `torch_npu.npu.set_deterministic_level(3)`。推理启用确定性注册。该次训练记录中 Megatron 的全局 `batch_invariant_mode=False`，Slime 仍在上述模块显式选择 BI 实现。验收配方中 prefill 用 eager 即时执行，decode 保留 NPU Graph，捕获 1、2、4 三种批大小。Attention DP 也纳入服务就绪时的元数据同步条件。检查点、训练重计算 `full/block/8` 及采集配置分别服务于恢复、显存和测量，对应的运行记录列在归档内。[开关实现][asc-switch] · [环境与脚本][asc-env] · [服务元数据][sl-ready] · [正式验收][fullreport]

<a id="perf"></a>

## 8. KDA 性能优化中的重复派发与设备访存

四卡固定 512-token 消融中，最早只启用 Attention 的对齐改动时，相对当轮原生基线的 RL 整步为 **+49.89%**。应用后面的两项优化后，Attention 整组复测相对其同轮原生基线为 **+4.59%**。两轮各有自己的原生对照，逐项优化收益取下表的直接配对。设计参考了 Kimi K3.1 对独立序列状态和运算次序的处理，以及 CANNBot 对设备分块、写入布局和融合边界的分析方法。[首次消融][module] · [Attention 复测][module-new] · [Kimi KDA 设计][kimi-cfbi] · [CANNBot 性能分析流程][cannbot]

### 8.1 跨请求槽合批，让一次派发推进多个独立请求

对齐版 decode 原先在主机逐请求切片，再分别调用短卷积和递推，最后拼接。假设当前只有请求 A、B，各自使用槽 3、0，每个只推进一个 token。新实现一次传入 `slots=[3,0]`、`offsets=[0,1,2]`。短卷积为两行分别取自己的三个 BF16 历史值，组成四点窗口，同时更新各自的历史。之后执行分组卷积和 SiLU，再把两行 Q/K/V、门控和槽号交给一次 Triton 递推。B 使用的真实槽 0 有效。Graph 中重复的负数填充槽跳过状态写回，各真实请求内部的时间依赖保持原顺序。[基线的逐槽 decode][slot-old] · [合批条件与偏移][slot-guard] · [批量递推][slot-recur] · [逐槽读写与掩码][slot-pack]

此分支要求**一行一个 token、四点卷积、三点 BF16 历史与 BF16 权重、FP32 SSM、Triton decode**。Graph 可复用偏移缓存，超过已有档位的 eager batch 在设备上生成足够长的偏移。在四槽单卡、含主机发起开销的同步测量中，短卷积 **1.3870 → 0.2367 ms**，递推 **0.4982 → 0.1182 ms**。在四卡固定工作量下，rollout **24.710 → 8.132 s**，RL 整步 **38.313 → 24.170 s**。[单卡探针与整步同日对照][cross]

### 8.2 连续写入四点窗口，保留卷积与激活之间的舍入

合批后，在一套双卡引擎的热步采样窗口中，历史读取、移位与打包约占打包、卷积、SiLU、递推四个设备算子累计时间的 **44%**。原先对每个 tap 分别跨通道写一次。最终 Triton 内核让每通道的 `[h0,h1,h2,x]` 在内存中相邻，按 512 个通道组成一块，一次连续写入整块窗口。历史仍写回 `[h1,h2,x]`。该分支仅用于 `is_npu_arch35()`、2 或 4 行、24,576 通道。其他形状使用原跨槽打包方式。[打包内核][slot-pack] · [设备和形状条件][slot-conv] · [设备耗时记录][inter]

窗口准备好后仍执行现有 `F.conv1d(..., groups=channels)`，其 BF16 输出再交给单独的 `F.silu`。保留这个中间值的精度很重要。把卷积和激活直接合进同一内核的候选虽然在微基准更快，但真实权重的位模式复验淘汰了该方案。[最终卷积与激活][slot-conv] · [候选试验记录][inter]

![两项 KDA 优化的四卡 RL 热步配对比较。逐槽到跨槽为 38.313 到 24.170 秒，跨槽到连续写入为 23.759 到 21.884 秒。](images/glm53-kda-fixed-workload.png)

| 直接对照与计时范围 | 基线 → 候选 | 耗时变化 | 复核方式 |
|---|---:|---:|---|
| 逐槽 → 跨槽，四卡 rollout | 24.710 → 8.132 s | −67.09% | 相同输入、种子与固定回复长度，每版 3 个热步 |
| 逐槽 → 跨槽，四卡 RL 整步 | 38.313 → 24.170 s | **−36.91%** | 同一组真实 `perf/step_time`，每版独立启动并剔除首步 |
| 跨槽 → 连续写入，四槽历史打包 | 138.459 → 5.212 μs | −96.2% | 设备单核。含打包、卷积与激活的短卷积范围为 221.894 → 88.920 μs |
| 跨槽 → 连续写入，四卡 RL 整步 | 23.759 → 21.884 s | **−7.89%** | 正反顺序两组，每版 6 个热步，两对分别节省 3.568 s 和 0.183 s |

每步均用 4 道 Geo3K 题 × 每题 8 条 × 固定 512 个回复 token，即 **16,384 个生成 token/步**。模型为 4 层、288 专家，训练 PP2/DP2/EP2，推理为两个 TP2/Attention DP2/EP2 引擎。图中两组基线分别来自各自的启动。四卡同一批交错实验另有原生 **22.507 s** 对最终版 **21.884 s**，两对方向相反。这组数据不足以判定相对原生稳定加速。[跨槽原始对照][cross] · [交错配对、原生对照与日志][inter]

| 淘汰的候选 | 为什么淘汰 |
|---|---|
| 只把通道块改为 512 | 四槽省 25.63 μs，双槽反而多 11.57 μs |
| 融合历史打包与卷积，再试加上 SiLU | 初筛四槽省约 151–153 μs。扩大 BF16 分布后，两版各出现 15,014 个输出位差。另一轮三层真实权重复验修正正负零后，仍有 2 个非正负零位差 |
| 把递推值维分块改为 64 | 四槽初筛省 8.15 μs，单槽、双槽和全填充均退化，最终保留分块 32 |

验证逐项比较卷积输出、卷积历史、递推输出和 FP32 递推状态，覆盖请求换序、真实槽 0、重复负槽、全填充、跨步续接与图重放。最终版在交错启动的 8 个 RL 步、独立复测的 5 个 RL 步以及另行构造非零梯度的 3 个诊断步均记录 `logpdiff=0`。四层固定负载的自然奖励均为零，诊断奖励只用于检验发生真实更新后仍保持零差。全量模型的答题精度另见第 9 节。[交错与非零更新验证][inter] · [独立复测][warm]

### 8.3 早期全层 16 专家模型的优化

11 月 18 日的 45 层、16 专家版本已经做过训练打包序列递推与推理 KDA 合批，复验覆盖 22,996 个回复 token。11 月 20 日继续优化三处，分别是保留 rank 顺序的 TP8 FP32 累加融合、64 个 head 且序列至少 1,024 token 时省去训练零初始状态读写并用值维分块 64，以及合并 MoE 的 gate/up 分组矩阵乘。TP8 的推理融合限定在最多 32 个 token 行的小形状，全形状启用曾拖慢动态 prefill。[历史训练合批 PR][pr-sl-kda] · [历史推理合批 PR][pr-sg-kda] · [TP8 融合][tune-sum-kernel] · [训练递推][tune-kda-train] · [MoE 合并投影][tune-moe-source]

同一组 64 条固定轨迹上，每个作业两个中间稳态步的**中位数**为原生 **93.319 s**、调优前一致版 **117.690 s**、三项调优后一致版 **111.142 s**。调优后比此前一致版快 **5.56%**，相对原生耗时仍高 **19.10%**。这是较早的 TP8/EP1 推理实验。12 月 1 日的两项增量则针对新基线上的单 token decode，从四卡全专家减层模型取得独立测量。[16 专家固定回放、算子与在线复验][historic]

## 9. 从缩比定位到八机确认

| 阶段 | 模型及并行要点 | 这次实验回答了什么 |
|---|---|---|
| 11/16 减层 | 4 层、保留 288 专家，两卡 | 合成短长序列共 704 个回复 token 零位差，先覆盖 KDA 与稀疏注意力两条路径。[减层验收][early4] |
| 11/18 全层减专家 | 45 层、16 专家，训练 PP4/DP2/EP2，推理 TP8/EP1 | 真实 Geo3K 在更新前和首次权重同步后，共 28,453 个有效回复 token 零位差。[初次与合批复验][early16] |
| 11/23 缩比专家并行 | 45 层、32 专家，单机四个 TP2/Attention DP2/EP2 引擎 | EP2 局部加和修正，三步诊断更新覆盖 727,902 个回复 token。自然奖励全零，另设诊断奖励产生非零梯度。[三步记录][early32] |
| 11/24–26 双机全量 | 45 层、288 专家，16 卡，一个真实推理引擎，训练 PP1/DP16/EP16 | 冻结轨迹回放保留每 rank 18 个专家与跨机归约，旧基线 155,095 个回复 token 零位差。切到新基线后在线三步 113,952 个回复 token 零位差，该双机在线配置只更新 mHC 和 LM Head。[冻结对照][frozen] · [新基线双机][dualnew] |
| 11/27 八机全量 | 45 层、288 专家，训练 PP4/DP16/EP16，推理四个 16 卡引擎 | 每步 128 条回复，三步有效 token 分别为 154,642、153,169、156,724。框架差值、最大绝对差和 FP32 位差数均为 0。独立 601 题原生 75.7072%、一致版 75.5408%，差值在预设 1 个百分点内。[审计原件][audit] · [质量原件][quality] |
| 12/03–04 八机五步 | 同规模和并行布局，各自从原始权重启动，均自然生成 | 一致版五步 `logpdiff` 均为 0，原生范围为 0.004939–0.006212。剔除各自首步，真实整步均值为原生 **305.657 s**、一致版 **278.285 s**（−8.96%）。[原生驱动日志][native-log] · [一致版驱动日志][aligned-log] · [逐步对照][five] |

**八机性能的解释边界。** 五步计入首步时，原生 **319.002 s/步**，一致版 **329.633 s/步**（+3.33%）。后四步的实际回复均长分别为 **1,295.06** 和 **1,262.35** token，尽管二者都允许最多生成 2,048 token。两套配方的 MoE 通信、采样后端和 R3（路由回放）开关也有差异。该对照衡量整套配方的实际时间。八机上两项 KDA 优化各自的独立收益，仍需同工作量、只切换单项的配对数据。[五步命令与计时][five] · [实验总表][archive]

复用这条路径时，可先冻结真实回复 ID、权重和图像，在同一请求与逻辑位置比较**视觉嵌入 → 每层输入输出 → KDA 状态或稀疏候选 → MoE 本地贡献与归约 → 词表分数**。双机能完整保留一个 16 卡推理引擎和单段训练 EP16，在 PP1 下按目标层边界定位。四段流水之间的传输、四个引擎的调度及真实更新后的再生成，则由八机在线回合验收。发现热点后先比较输入、输出、状态的位模式，再做固定工作量热步计时。[双机全量记录][frozen] · [八机完整驱动日志][three-log]

本文的对照结构参考 DeepSeek V4.1 Flash 案例。算子、提交、运行配置和实测数据均对应本仓的 GLM-5.3 Flash 实验。[参考文档][reference] · [GLM 实验总索引][archive]

[audit]: ../experiments/2026-11-27_02_glm53-45l-288e_8node-online-aligned/verification/strict-token-comparison.json
[trainsteps]: ../experiments/2026-11-27_02_glm53-45l-288e_8node-online-aligned/step-summary.json
[quality]: ../experiments/2026-11-27_01_glm53-45l-288e_8node-quality/aligned-shared-tp1/paired-quality-comparison.json
[cross]: ../experiments/2026-12-01_01_glm53-4l-288e_kda-slot-optimization/cross-slot/KDA跨槽优化实测.md
[inter]: ../experiments/2026-12-01_01_glm53-4l-288e_kda-slot-optimization/interleaved/KDA四卡优化与原生基线复测.md
[pr-sl]: https://github.com/RuiningWANG/slime/pull/19
[pr-sg]: https://github.com/RuiningWANG/sglang/pull/15
[pr-asc]: https://github.com/RuiningWANG/slime-ascend/pull/6
[pr-opt]: https://github.com/RuiningWANG/sglang/pull/16
[sl-model]: https://github.com/RuiningWANG/slime/blob/a372254cfd0fc0c190855e3918cd452f64bf09eb/slime_plugins/models/glm5_next/model.py#L117-L132
[sl-layer-spec]: https://github.com/RuiningWANG/slime/blob/a372254cfd0fc0c190855e3918cd452f64bf09eb/slime_plugins/models/glm5_next/glm5_next.py#L110-L165
[asc-switch]: https://github.com/RuiningWANG/slime-ascend/blob/279c29b9846715b3c0e80be4f8fd7c4ec00c0359/glm53_zero_mismatch/__init__.py
[opt-source]: ../experiments/2026-12-01_01_glm53-4l-288e_kda-slot-optimization/interleaved/records/optimized2_source.json
[dualnew]: ../experiments/2026-11-26_01_glm53-45l-288e_release-dual-pp1/README.md
[fullreport]: ../experiments/2026-11-27_02_glm53-45l-288e_8node-online-aligned/reports/GLM5.3-flash报告1130.md
[vis-old]: https://github.com/RuiningWANG/slime/blob/a772cc9dd642d431f66bb45bd7b880d2df205514/slime_plugins/models/glm5_next/vision.py#L55-L74
[sl-vision-norm]: https://github.com/RuiningWANG/slime/blob/a372254cfd0fc0c190855e3918cd452f64bf09eb/slime_plugins/models/glm5_next/vision.py#L59-L78
[sg-bi-rms]: https://github.com/RuiningWANG/sglang/blob/9d5900ddba5ae9681ad19647e4cea8b35f372868/python/sglang/srt/hardware_backend/npu/batch_invariant_ops/npu_batch_invariant_ops.py#L55-L69
[fia-old]: https://github.com/RuiningWANG/slime/blob/a772cc9dd642d431f66bb45bd7b880d2df205514/slime_plugins/models/glm5_next/vision_attention.py#L15-L34
[sl-vision-fia-full]: https://github.com/RuiningWANG/slime/blob/a372254cfd0fc0c190855e3918cd452f64bf09eb/slime_plugins/models/glm5_next/vision_attention.py#L16-L74
[sl-vision-rope]: https://github.com/RuiningWANG/slime/blob/a372254cfd0fc0c190855e3918cd452f64bf09eb/slime_plugins/models/glm5_next/vision.py#L156-L194
[sg-vision]: https://github.com/RuiningWANG/sglang/blob/9d5900ddba5ae9681ad19647e4cea8b35f372868/python/sglang/srt/models/glm5_next.py#L267-L365
[sl-kda-input]: https://github.com/RuiningWANG/slime/blob/a372254cfd0fc0c190855e3918cd452f64bf09eb/slime_plugins/models/glm5_next/zero_mismatch/kda_inputs.py#L5-L31
[sg-recur]: https://github.com/RuiningWANG/sglang/blob/9d5900ddba5ae9681ad19647e4cea8b35f372868/python/sglang/kernels/ops/attention/linear/fused_sigmoid_gating_recurrent.py#L475-L535
[sg-state]: https://github.com/RuiningWANG/sglang/blob/9d5900ddba5ae9681ad19647e4cea8b35f372868/python/sglang/kernels/ops/attention/linear/fused_sigmoid_gating_recurrent.py#L568-L580
[sl-old-attn]: https://github.com/RuiningWANG/slime/blob/a772cc9dd642d431f66bb45bd7b880d2df205514/slime_plugins/models/glm5_next/attention.py#L77-L94
[sl-old-conv]: https://github.com/RuiningWANG/slime/blob/a772cc9dd642d431f66bb45bd7b880d2df205514/slime_plugins/models/glm5_next/ascendc_conv1d.py#L47-L129
[sg-old-prefill]: https://github.com/RuiningWANG/sglang/blob/7a36e4014e01ed4e59549d094fcc0442ff0e905e/python/sglang/srt/hardware_backend/npu/attention/ascend_kda_backend.py#L233-L337
[sg-old-chunk]: https://github.com/RuiningWANG/sglang/blob/7a36e4014e01ed4e59549d094fcc0442ff0e905e/python/sglang/srt/hardware_backend/npu/attention/ascend_kda_backend.py#L41-L89
[sg-p-guard]: https://github.com/RuiningWANG/sglang/blob/9d5900ddba5ae9681ad19647e4cea8b35f372868/python/sglang/srt/hardware_backend/npu/attention/ascend_kda_backend.py#L246-L264
[sg-p-recur]: https://github.com/RuiningWANG/sglang/blob/9d5900ddba5ae9681ad19647e4cea8b35f372868/python/sglang/srt/layers/attention/linear/kda_backend.py#L1336-L1380
[sg-decode]: https://github.com/RuiningWANG/sglang/blob/9d5900ddba5ae9681ad19647e4cea8b35f372868/python/sglang/srt/layers/attention/linear/kernels/kda_triton.py#L129-L162
[sl-old-norm]: https://github.com/RuiningWANG/slime/blob/a772cc9dd642d431f66bb45bd7b880d2df205514/slime_plugins/models/glm5_next/gated_rmsnorm.py#L7-L48
[sl-new-attn]: https://github.com/RuiningWANG/slime/blob/a372254cfd0fc0c190855e3918cd452f64bf09eb/slime_plugins/models/glm5_next/attention.py#L85-L143
[sl-kda-all]: https://github.com/RuiningWANG/slime/blob/a372254cfd0fc0c190855e3918cd452f64bf09eb/slime_plugins/models/glm5_next/zero_mismatch/kda.py#L8-L44
[sg-norm-model]: https://github.com/RuiningWANG/sglang/blob/9d5900ddba5ae9681ad19647e4cea8b35f372868/python/sglang/srt/models/glm5_next.py#L737-L753
[sg-snapshot]: https://github.com/RuiningWANG/sglang/blob/9d5900ddba5ae9681ad19647e4cea8b35f372868/python/sglang/srt/zero_mismatch/kda_radix.py#L4-L22
[sl-sfa-call]: https://github.com/RuiningWANG/slime/blob/a372254cfd0fc0c190855e3918cd452f64bf09eb/slime_plugins/models/glm5_next/attention.py#L229-L270
[sg-index-topk]: https://github.com/RuiningWANG/sglang/blob/9d5900ddba5ae9681ad19647e4cea8b35f372868/python/sglang/srt/hardware_backend/npu/attention/ascend_dsa_backend.py#L348-L405
[sl-old-index]: https://github.com/RuiningWANG/slime/blob/a772cc9dd642d431f66bb45bd7b880d2df205514/slime_plugins/models/glm5_next/attention.py#L125-L175
[sg-old-index-forward]: https://github.com/RuiningWANG/sglang/blob/7a36e4014e01ed4e59549d094fcc0442ff0e905e/python/sglang/srt/layers/attention/dsa/dsa_indexer_kpool.py#L1873-L1917
[sg-index-common]: https://github.com/RuiningWANG/sglang/blob/9d5900ddba5ae9681ad19647e4cea8b35f372868/python/sglang/srt/zero_mismatch/indexer.py#L5-L15
[sl-index]: https://github.com/RuiningWANG/slime/blob/a372254cfd0fc0c190855e3918cd452f64bf09eb/slime_plugins/models/glm5_next/attention.py#L160-L190
[sg-index]: https://github.com/RuiningWANG/sglang/blob/9d5900ddba5ae9681ad19647e4cea8b35f372868/python/sglang/srt/layers/attention/dsa/dsa_indexer_kpool.py#L1875-L1934
[sg-kpool]: https://github.com/RuiningWANG/sglang/blob/9d5900ddba5ae9681ad19647e4cea8b35f372868/python/sglang/srt/hardware_backend/npu/attention/ascend_dsa_backend.py#L487-L551
[sg-tail]: https://github.com/RuiningWANG/sglang/blob/9d5900ddba5ae9681ad19647e4cea8b35f372868/python/sglang/srt/hardware_backend/npu/memory_pool_npu.py#L857-L870
[sg-radix]: https://github.com/RuiningWANG/sglang/blob/9d5900ddba5ae9681ad19647e4cea8b35f372868/python/sglang/srt/mem_cache/unified_cache/components/mamba.py#L981-L1020
[sl-old-sfa]: https://github.com/RuiningWANG/slime/blob/a772cc9dd642d431f66bb45bd7b880d2df205514/slime_plugins/models/glm5_next/ascendc_sparse_attention.py#L95-L155
[sl-sfa]: https://github.com/RuiningWANG/slime/blob/a372254cfd0fc0c190855e3918cd452f64bf09eb/slime_plugins/models/glm5_next/zero_mismatch/sparse_attention.py#L13-L58
[sg-paged-sfa]: https://github.com/RuiningWANG/sglang/blob/9d5900ddba5ae9681ad19647e4cea8b35f372868/python/sglang/srt/hardware_backend/npu/attention/ascend_backend.py#L1904-L1925
[sg-kpool-storage]: https://github.com/RuiningWANG/sglang/blob/9d5900ddba5ae9681ad19647e4cea8b35f372868/python/sglang/srt/hardware_backend/npu/memory_pool_npu.py#L924-L1002
[sl-ep16]: https://github.com/RuiningWANG/slime/blob/a372254cfd0fc0c190855e3918cd452f64bf09eb/slime_plugins/models/glm5_next/zero_mismatch/ep16.py#L44-L73
[sg-old-router]: https://github.com/RuiningWANG/sglang/blob/7a36e4014e01ed4e59549d094fcc0442ff0e905e/python/sglang/srt/models/deepseek_v2.py#L565-L590
[sg-router]: https://github.com/RuiningWANG/sglang/blob/9d5900ddba5ae9681ad19647e4cea8b35f372868/python/sglang/srt/models/deepseek_v2.py#L575-L602
[sl-old-moe-builder]: https://github.com/RuiningWANG/slime/blob/a772cc9dd642d431f66bb45bd7b880d2df205514/slime_plugins/models/glm5_next/glm5_next.py#L143-L150
[sl-moe-entry]: https://github.com/RuiningWANG/slime/blob/a372254cfd0fc0c190855e3918cd452f64bf09eb/slime_plugins/models/glm5_next/moe_chunking.py#L275-L287
[sl-ep-local]: https://github.com/RuiningWANG/slime/blob/a372254cfd0fc0c190855e3918cd452f64bf09eb/slime_plugins/models/glm5_next/zero_mismatch/ep16_local.py#L18-L40
[sg-runner]: https://github.com/RuiningWANG/sglang/blob/9d5900ddba5ae9681ad19647e4cea8b35f372868/python/sglang/srt/layers/moe/moe_runner/ascend.py#L387-L410
[sl-old-swiglu]: https://github.com/RuiningWANG/slime/blob/a772cc9dd642d431f66bb45bd7b880d2df205514/slime_plugins/models/glm5_next/ops.py#L9-L14
[sg-old-swiglu]: https://github.com/RuiningWANG/sglang/blob/7a36e4014e01ed4e59549d094fcc0442ff0e905e/python/sglang/srt/hardware_backend/npu/moe/activation.py#L32-L43
[sl-swiglu]: https://github.com/RuiningWANG/slime/blob/a372254cfd0fc0c190855e3918cd452f64bf09eb/slime_plugins/models/glm5_next/ops.py#L12-L22
[sg-swiglu]: https://github.com/RuiningWANG/sglang/blob/9d5900ddba5ae9681ad19647e4cea8b35f372868/python/sglang/srt/hardware_backend/npu/moe/activation.py#L30-L46
[sg-shared]: https://github.com/RuiningWANG/sglang/blob/9d5900ddba5ae9681ad19647e4cea8b35f372868/python/sglang/srt/models/deepseek_v2.py#L895-L923
[asc-shared-tp1]: https://github.com/RuiningWANG/slime-ascend/blob/279c29b9846715b3c0e80be4f8fd7c4ec00c0359/script/run-glm5.3-flash-300B-8nodes-geo3k-long150-sharedtp1-fixedckpt.sh#L1-L14
[quality-root]: ../experiments/2026-11-27_01_glm53-45l-288e_8node-quality/README.md
[sl-ep16-add]: https://github.com/RuiningWANG/slime/blob/a372254cfd0fc0c190855e3918cd452f64bf09eb/slime_plugins/models/glm5_next/zero_mismatch/ep16.py#L73-L87
[sg-shared-add]: https://github.com/RuiningWANG/sglang/blob/9d5900ddba5ae9681ad19647e4cea8b35f372868/python/sglang/srt/models/deepseek_v2.py#L1367-L1380
[sg-ffn]: https://github.com/RuiningWANG/sglang/blob/9d5900ddba5ae9681ad19647e4cea8b35f372868/python/sglang/srt/models/glm5_next.py#L1057-L1080
[sg-exit]: https://github.com/RuiningWANG/sglang/blob/9d5900ddba5ae9681ad19647e4cea8b35f372868/python/sglang/srt/layers/layer_boundary/exit.py#L403-L425
[sg-ordered]: https://github.com/RuiningWANG/sglang/blob/9d5900ddba5ae9681ad19647e4cea8b35f372868/python/sglang/srt/zero_mismatch/ordered_moe.py#L6-L22
[sg-old-dp-reduce]: https://github.com/RuiningWANG/sglang/blob/7a36e4014e01ed4e59549d094fcc0442ff0e905e/python/sglang/srt/layers/layer_boundary/ops.py#L306-L323
[frozen]: ../experiments/2026-11-24_01_glm53-45l-288e_dual-ep16-frozen/双机EP16复现与路径核对.md
[ep2-old]: https://github.com/RuiningWANG/slime/blob/2829aac970fbfd54566d45679b4b3798c49f42eb/slime_plugins/models/glm5_next/moe_parity.py#L99
[mean-old]: https://github.com/RuiningWANG/slime/blob/a772cc9dd642d431f66bb45bd7b880d2df205514/slime_plugins/models/glm5_next/glm5_next.py#L93-L102
[sl-mean]: https://github.com/RuiningWANG/slime/blob/a372254cfd0fc0c190855e3918cd452f64bf09eb/slime_plugins/models/glm5_next/zero_mismatch/final_mean.py#L7-L17
[sg-bi-mean]: https://github.com/RuiningWANG/sglang/blob/9d5900ddba5ae9681ad19647e4cea8b35f372868/python/sglang/srt/hardware_backend/npu/batch_invariant_ops/npu_batch_invariant_ops.py#L17-L36
[module]: ../experiments/2026-11-30_01_glm53-4l-288e_4card-module-ablation/README.md
[score-old]: https://github.com/RuiningWANG/slime/blob/a772cc9dd642d431f66bb45bd7b880d2df205514/slime/utils/ppo_utils.py#L511-L531
[sl-logp]: https://github.com/RuiningWANG/slime/blob/a372254cfd0fc0c190855e3918cd452f64bf09eb/slime/utils/ppo_utils.py#L534-L556
[sg-logp]: https://github.com/RuiningWANG/sglang/blob/9d5900ddba5ae9681ad19647e4cea8b35f372868/python/sglang/srt/layers/sampler.py#L731-L742
[sg-prefill-logp]: https://github.com/RuiningWANG/sglang/blob/9d5900ddba5ae9681ad19647e4cea8b35f372868/python/sglang/srt/layers/logprob_processor.py#L497-L507
[sg-bi-register]: https://github.com/RuiningWANG/sglang/blob/9d5900ddba5ae9681ad19647e4cea8b35f372868/python/sglang/srt/batch_invariant_ops/batch_invariant_ops.py#L1414-L1430
[five]: ../experiments/2026-12-03_04_glm53-45l-288e_8node-five-step/八机五步RL对比报告.md
[sl-autograd]: https://github.com/RuiningWANG/slime/blob/a372254cfd0fc0c190855e3918cd452f64bf09eb/slime_plugins/models/glm5_next/zero_mismatch/autograd.py#L4-L11
[grad]: ../experiments/2026-12-03_04_glm53-45l-288e_8node-five-step/八机五步-grad_norm核对.md
[sg-norm-buffer]: https://github.com/RuiningWANG/sglang/blob/9d5900ddba5ae9681ad19647e4cea8b35f372868/python/sglang/kernels/ops/attention/fla/fused_norm_gate.py#L213-L252
[asc-run]: https://github.com/RuiningWANG/slime-ascend/blob/279c29b9846715b3c0e80be4f8fd7c4ec00c0359/script/run-glm5.3-flash-300B-8nodes-geo3k-npu.sh#L37-L110
[asc-env]: https://github.com/RuiningWANG/slime-ascend/blob/279c29b9846715b3c0e80be4f8fd7c4ec00c0359/script/env.sh#L96-L102
[sl-ready]: https://github.com/RuiningWANG/slime/blob/a372254cfd0fc0c190855e3918cd452f64bf09eb/slime/backends/sglang_utils/sglang_engine.py#L49
[module-new]: ../experiments/2026-12-01_03_glm53-4l-288e_attention-ablation-recheck/README.md
[kimi-cfbi]: https://github.com/Inferact/zero-mismatch-rl/blob/136aca87d8158adae94b5a272fa4a8a6d5cd6939/cases/kimi-k3.1/reports/kda-cfbi-design.md
[cannbot]: https://gitcode.com/cann/cannbot-knowledge/blob/1b0928fd739485e9544002d89ae83aa239146a8c/.agents/skills/knowledge-query/modes/performance-optimization/MODE.md
[slot-old]: https://github.com/RuiningWANG/sglang/blob/9d5900ddba5ae9681ad19647e4cea8b35f372868/python/sglang/srt/layers/attention/linear/kda_backend.py#L981-L1006
[slot-guard]: https://github.com/RuiningWANG/sglang/blob/f3c0ec271749418b9307a2295a4769508856a358/python/sglang/srt/layers/attention/linear/kda_backend.py#L981-L1015
[slot-recur]: https://github.com/RuiningWANG/sglang/blob/f3c0ec271749418b9307a2295a4769508856a358/python/sglang/srt/layers/attention/linear/kda_backend.py#L1066-L1086
[slot-pack]: https://github.com/RuiningWANG/sglang/blob/f3c0ec271749418b9307a2295a4769508856a358/python/sglang/srt/layers/attention/linear/kda_slot_conv.py#L10-L36
[slot-conv]: https://github.com/RuiningWANG/sglang/blob/f3c0ec271749418b9307a2295a4769508856a358/python/sglang/srt/layers/attention/linear/kda_slot_conv.py#L39-L49
[warm]: ../experiments/2026-12-01_02_glm53-4l-288e_kda-warm-recheck/README.md
[pr-sl-kda]: https://github.com/RuiningWANG/slime/pull/17/files
[pr-sg-kda]: https://github.com/RuiningWANG/sglang/pull/7/files
[tune-sum-kernel]: https://github.com/RuiningWANG/sglang/blob/1426f4d1cfb2359512686038fbcd67796eb03fe6/python/sglang/srt/hardware_backend/npu/glm53_ordered_reduce.py#L9
[tune-kda-train]: https://github.com/RuiningWANG/slime/blob/c11024e9b0d27a27d05b28f9326baae664ba1c3b/slime_plugins/models/glm5_next/npu_backend.py#L263
[tune-moe-source]: https://github.com/RuiningWANG/slime/blob/bb69cbc779a558bc28cd8f24aac633082513e9bc/slime_plugins/models/glm5_next/moe_parity.py#L70
[historic]: ../experiments/2026-11-20_01_glm53-45l-16e_fixed-replay-tuning/全层16专家固定负载RL单步调优报告.md
[early4]: ../experiments/2026-11-16_01_glm53-4l-288e_synthetic-parity/README.md
[early16]: ../experiments/2026-11-18_02_glm53-45l-16e_quality-and-parity/README.md
[early32]: ../experiments/2026-11-23_02_glm53-45l-32e_four-engine-rl/README.md
[native-log]: ../experiments/2026-12-03_04_glm53-45l-288e_8node-five-step/native-driver.log
[aligned-log]: ../experiments/2026-12-03_04_glm53-45l-288e_8node-five-step/aligned-driver.log
[archive]: ../README.md
[three-log]: ../experiments/2026-11-27_02_glm53-45l-288e_8node-online-aligned/job-driver-glm53-full-20261127_align8_sharedtp1_fastio_first3_02.log
[reference]: https://github.com/EliasKaslan/dsv4.1-flash-zero-mismatch/blob/main/DeepSeek%20V4.1%20Flash%20%E4%BB%A3%E7%A0%81%E6%94%B9%E5%8A%A8%E5%AF%B9%E7%85%A7.md
