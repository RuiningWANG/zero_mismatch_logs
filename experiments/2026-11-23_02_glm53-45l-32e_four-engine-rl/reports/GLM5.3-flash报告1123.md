# GLM-5.3-Flash 以小验大训推一致性

更新于 2026-11-26。面向需要在 Ascend 上对齐 Megatron 训练与 SGLang rollout 的同事。

**11 月 26 日新基线结论。** GLM-5.3-Flash 全 45 层、288 个路由专家、BF16，在 **双机 16 卡**上完成三步 Geo3K 在线 RL。关闭 R3，SGLang 真实生成，Megatron 按自身 logits 独立评分。三步均为 **`logpdiff=0`，96 条回复、113,952 个生成 token 全部逐位一致**。前两步有非零梯度与 LM Head 权重变化，第三步在第二次更新后的策略上继续保持零差。优化器范围限定为 mHC 和 LM Head，作业正常退出，两台机器共 16 张 NPU 均已释放。新基线的八机 PP4 和全参数更新仍待验收。

**11 月 24–25 日旧基线进展。** 双机保留真实 EP16 后，用固定源 rank 顺序归约使 155,095 个生成 token 的冻结评分归零，随后旧基线在八机 PP4 上完成三步在线零差。该结果归属旧基线，11 月 26 日的结果归属新发布基线。

**11 月 23 日结论。** 45 层、288 专家 BF16 全模型在 **8 台服务器、64 张 NPU** 上完成了 Geo3K 端到端 RL。最后一次逐层定位运行的 `logpdiff=0.02552878`，已将首处分叉收窄到第一个 MoE 层内。随后用 **1 机 8 卡、45 层 32 专家**保留四引擎并发，按 EP2 的实际求和顺序对齐训练前向。三步诊断实验完成 **3 次非零梯度更新**，384 条回复的 **727,902 个有效回复 token 全部逐位一致**。其中 491,599 个 token 来自第一次和第二次更新后的策略。第三次更新和同步完成后作业结束。[八机实测][report-full] · [三步审计][audit-three] · [权重连续性][st-three]

**11 月 18 日达成范围**是 GLM-5.3-Flash 全 45 层、16 个路由专家、BF16 的原型模型。在真实 Geo3K 图文数据上，原配置 TP8、NPU Graph 和 Radix 开启时，更新前后两步均达成 `logpdiff=0`，覆盖 28,453 个有效回复 token。KDA 合批优化后，同一验收流程再通过，覆盖 22,996 个有效回复 token。[第 21 次严格验收][gate21] · [KDA 合批验收][gate03]

**11 月 20 日更新。** 在 KDA 已合批的一致性版 C2 上，继续优化 TP8 有序归约、训练 KDA 零初始状态及 MoE gate/up 投影。固定相同 Geo3K 负载后，稳态 **RL 整步从 117.690 秒降至 111.142 秒（−5.56%）**，其中 **rollout 从 73.227 秒降至 70.665 秒（−3.50%）**。调优实验版通过更新前后两步真实在线数值验收。与原生代码相比，本次同负载的调优版整步耗时仍增加 **19.10%**，rollout 耗时增加 **23.94%**。两组的 NPU 确定性等级分别为原生 0、调优版 3。 [11 月 20 日调优报告][tune20] · [在线验收][tune-online]

## 一、以小验大的路线

| 阶段 | 模型和输入 | 验证目标 | 已完成结果 |
| --- | --- | --- | --- |
| 4 层定位 | 前 4 层，保留 288 个路由专家，BF16。合成文本，2 张 NPU。 | 保留 KDA、稀疏注意力、稠密 MLP 和 MoE 的代表性路径。用可控的短输入逐个定位算子差异，再增加生成长度。 | 短、较长两组共 704 个有效回复 token 逐位一致。已对齐训练算子、评分和 SGLang 的 prefill/decode。 |
| 全层图文验收 | 原型 45 层、16 个路由专家，BF16。真实 Geo3K 图文，8 张 NPU。 | 恢复完整层深、流水线并行和图像输入。检验权重同步之后是否仍然一致。 | 迁移 4 层所得对齐路径后，额外修复 **ViT 残差与 RMSNorm**、**训练侧 KDA 的 Q/K/V 短卷积**。64 和 256 token 两档均通过。 |
| 全层长序列 TP8 | 延用全 45 层、16 个路由专家的 BF16 检查点和真实 Geo3K，恢复原脚本的 TP8、NPU Graph、Radix。 | 在回复上限 2,048 token 下比较训练、prefill 重算和真实 rollout 三路，覆盖第一次权重更新并同步。 | 第 21 次复跑通过两步验收，KDA 合批优化随后完成独立复验。 |
| 全层固定负载性能调优 | 45 层、16 个路由专家、BF16。单机 8 张 NPU，每步使用同一批 64 条 Geo3K 轨迹。 | 固定输入、输出和奖励，比较 RL 各阶段。对候选算子先做配对微基准，再用固定负载和真实在线 rollout 复验。 | 三项调优合开后，较 C2 稳态整步下降 5.56%，rollout 下降 3.50%。固定负载前后对照和真实在线两步数值均通过。 |
| 八机全模型首次定位（截至 11 月 23 日） | 45 层、288 专家，4 个 16 卡推理引擎。 | 在原始专家规模和 TP16/DP16/EP16 下检查完整 RL。 | 四引擎加载、图捕获、生成、训练和权重回推成功。该阶段最后一轮的差异落在首个 MoE 层内，后续 EP16 验收见下方。 |
| 单机 Top32 缩比 | 45 层、32 专家，4 个双卡引擎。 | 保留每个 DP 分组的负载，复现多引擎路由和专家分片聚合，再跨越实际权重更新点。 | EP2 修复后两个配对轮次的位差均归零。另一次三步实验在有非零梯度的条件下完成更新，三轮独立评分逐位一致。 |
| 双机全量 EP16（11 月 24 日） | 45 层、288 路由专家，双机各 8 卡。一个 16 卡 SGLang 引擎，训练 PP1 / EP16。 | 保留八机单个推理引擎和单个训练流水段的真实跨机并行宽度，隔离 MoE 局部贡献和归约舍入。 | 固定源 rank 顺序后，128 条回复、155,095 个生成 token 逐位一致。 |
| 旧基线八机在线验收（11 月 24–25 日） | 45 层、288 路由专家，8 机 64 卡、训练 PP4、4 个推理引擎。 | 验证实际流水调度、在线生成、非零梯度更新和权重同步。 | 三步框架 `logpdiff` 均为 0。 |
| 新基线双机迁移与在线验收（11 月 26 日） | 同一全量 BF16 权重，发布版 Conda/CANN，双机 EP16、训练 PP1。 | 逐项复核新后端调用、缓存、数值路径及更新后的策略评分。 | 短序列冻结复核 1,024 token、三步在线复核 113,952 token，均零位差。 |

减层和全层使用各自的 BF16 检查点。4 层模型用于排查算子，45 层减专家模型用于验证这些计算在完整图文流程和更新后权重下的组合效果。 [4 层实现][four] · [11 月 17 日全层报告][old]

## 二、全层模型与减专家模型的实测结果

### TP1 短序列验收

| 回复上限 | 验收阶段 | 实际提示长度（token） | 有效回复 token | FP32 逐位不一致 | 原生 `logpdiff` | 最大绝对差 |
| ---: | --- | --- | ---: | ---: | ---: | ---: |
| 64 | 更新前 | 265 / 398 | 13 | 0 | 0 | 0 |
| 64 | 第一次权重同步后 | 168 / 445 | 84 | 0 | 0 | 0 |
| 256 | 更新前 | 265 / 398 | 13 | 0 | 0 | 0 |
| 256 | 第一次权重同步后 | 168 / 445 | 276 | 0 | 0 | 0 |
| 256 | 第二次权重同步后 | 189 / 359 | 556 | 0 | 0 | 0 |

- 64 档共 97 个有效回复 token。256 档共 845 个有效回复 token、12 条回答，其中 3 条达到 256 token 上限。两组均完成有效训练更新和权重同步，Ray 状态为 `SUCCEEDED`，退出码为 0。
- **辅助 prefill 回放**中，256 档有 11 条回答共 811 个有效 token 与真实 decode 逐位一致。另 1 条 34-token 回答因多模态位置编码长度 392/393 不匹配，回放返回 HTTP 500。该条回答已纳入真实 rollout 对训练前向的主验收，34 个有效 token 全部相等。
- **测量口径**以真实 rollout 返回的 FP32 logprob 为推理侧证据，以 Megatron 带梯度的 actor 前向为训练侧证据。分别保存两端分数、token ID 和有效回复 mask，检查位模式和绝对差，同时核对原生指标及梯度范数。本节 16 专家 TP1 短档配置开启 `--use-rollout-logprobs`，它用于设置 loss 的旧策略分数，当前训练分数仍由 Megatron 自己的 logits 独立计算。4 层阶段另行验收了旧 logprob 的无梯度重算。

### TP8 逐步验收

| 版本 | 训练步 | 回复条数 | Prompt tokens | 有效 Response tokens | 合计 tokens | 原生 `logpdiff` | 三路位差 token / 最大绝对差 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| 第 21 次对齐 | 0 · 初始权重 | 64 | 16,832 | 13,850 | 30,682 | 0.0 | 0 / 0.0 |
| 第 21 次对齐 | 1 · 首次权重同步后 | 64 | 10,016 | 14,603 | 24,619 | 0.0 | 0 / 0.0 |
| KDA 合批优化 | 0 · 初始权重 | 64 | 16,832 | 11,885 | 28,717 | 0.0 | 0 / 0.0 |
| KDA 合批优化 | 1 · 首次权重同步后 | 64 | 10,016 | 11,111 | 21,127 | 0.0 | 0 / 0.0 |

每步 8 题，每题采样 8 条回复。Prompt tokens 按 64 条实际请求累计，logprob 逐位审计统计有效回复 token。第 21 次的真实长样本含 359 个 prompt token 和 2,048 个回复 token，45 层共 90 个输入输出边界逐位一致。合批版也通过 90 个层边界检查。两版均完成实际反向和首次优化器更新。合批版另有一个 Indexer 内部诊断字段缺失，覆盖详见归档。 [第 21 次逐样本记录][rows21a] · [第 21 次更新后记录][rows21b] · [合批版逐样本记录][rows03a] · [合批版更新后记录][rows03b] · [诊断覆盖][coverage]

### 11 月 20 日调优版数值复验

| 试验 | 样本及有效回复 token | 数值验收 |
| --- | --- | --- |
| 调优版真实在线 RL，Step 0 / Step 1 | 各 64 条回复，有效回复 token 分别为 9,876 / 9,228，共 **19,104** | 更新前及权重同步后两步 `logpdiff=0`。实际带梯度 actor 与 rollout 返回的 FP32 logprob 逐位一致。 |
| C2 与调优版固定轨迹对照，Step 0 / Step 1 | 各步 64 条，11,885 个有效回复 token，两步共 **23,770** | 训练评分在两版之间逐位一致，rollout 评分在两版之间也逐位一致。两步的奖励、loss、entropy 和梯度范数均一致。 |

两项验收均覆盖至少一次实际优化器更新。真实在线验收使用模型实际生成的回复，固定轨迹对照使用相同 checkpoint、请求和预定回复 token。独立的两路 FP32 审计与 11 月 18 日包含 prefill 重算的三路验收分别记录。 [真实在线验收][tune-online] · [调优前后逐位对照][tune-accuracy]

### 288 专家全模型 · 截至 11 月 23 日的八机端到端结果

四组为独立启动的作业，下表各取该作业的首步。`logpdiff` 为训练器的 `train/train_rollout_logprob_abs_diff`；“位差 / 有效回复 token”从单独导出的 FP32 分数计算。横线表示该行仅引用官方指标或逐层探针。

| 作业 | 回复数 | 官方 `logpdiff` | 位差 / 有效回复 token | 证据 |
|---|---:|---:|---|---|
| 首次完整 RL | 128 | 0.02600341 | — | [启动器日志][full-log0] |
| 逐 token 评分复跑 | 128 | 0.02545626 | 132,057 / 144,974 | [逐 token 审计][full-aud1] |
| 沿用 KDA 合批等对齐实现（C2） | 128 | 0.02465919 | 133,592 / 146,734 | [逐 token 审计][full-aud2] |
| 末次逐层定位 | 128 | 0.02552878 | — | [启动器日志][full-log3] |

在固定图文提示词的同一采样位置，前三个稠密层的注意力、MLP 和层输出均逐位一致。第 4 个解码器层（零起始索引 3）是首个 MoE 层，16/16 组配对的注意力输出相同，16/16 组层输出出现差异，最大绝对差均为 0.00390625。SGLang 在层内将 DP 本地 token 汇入全局缓冲，旧探针按本地行号取值，无法据此确认内部同一 token 的首个差异。后续 EP16 复验应在 DP gather 前及 scatter 后采集同一 token，再拆分专家输出与归约结果。[探针边界复核][report-full] · [末轮逐层张量对照][full-trace]

### 32 专家 · EP2 修复前后的配对结果

| 轮次 | 每轮回复数 | 有效回复 token | 修复前 `logpdiff` | 修复前位差 token | 修复后 `logpdiff` | 修复后位差 token |
|---|---:|---:|---:|---:|---:|---:|
| Step 0 | 128 | 236,303 | 0.06876250 | 236,148 | 0 | 0 |
| Step 1 | 128 | 243,183 | 0.06349955 | 242,923 | 0 | 0 |

两轮均使用正式 2,048 token 回复上限。在另行逐项配对的 128 条样本上，修复前后的生成 token 和推理端 FP32 logprob 一致，变化落在训练侧重算结果。[修复前后记录][sim-comp] · [修复后两轮审计][sim-gate]

**自然奖励长跑。** 旧节点完成 54 轮、6,912 条回复、13,178,626 个有效回复 token，按截止时间停止。换节点后独立启动的作业完成 6 轮、768 条回复、1,451,923 个有效回复 token，在第七轮生成时依要求停止。两场作业的完整轮次均为 `logpdiff=0`、位差 0，原始奖励、loss 和梯度范数也均为 0。两场分别计数；相同种子下的重复轨迹不用于扩大独立样本覆盖。[54 轮审计][sim-54] · [6 轮停止记录][sim-stop]

### 32 专家 · 三步非零梯度更新验收

每步先用当前权重生成 128 条回复，再用同版本 Megatron 权重做带梯度前向；本步末尾执行优化器更新并同步到推理端。表中 Step 从 0 起计，token 仅统计回复掩码内的有效位置。

| Step | rollout 权重 | 训练 loss | 梯度范数 | 有效回复 token | `logpdiff` / 位差 token | 本步抽样中改变的 BF16 参数元素 |
|---:|---|---:|---:|---:|---:|---:|
| 0 | 初始权重 | -1.586800 | 238,739.15625 | 236,303 | 0 / 0 | 22,876 |
| 1 | 第 1 次更新并同步后 | -1.623751 | 99,594.55469 | 244,529 | 0 / 0 | 22,623 |
| 2 | 第 2 次更新并同步后 | -1.620280 | 312,388.81250 | 247,070 | 0 / 0 | 23,853 |

8 个训练 rank 每步合计抽查 4,194,304 个 BF16 参数元素（含并行副本），各 rank 均记录到优化器成功返回及参数改变。两次相邻步骤之间，前一步更新后的 64 组参数哈希与下一步更新前均为 64/64 相同。日志共记录 4 次同步，含初始化一次和训练后三次。严格审计覆盖末级流水段的两个 DP rank、全部 384 条回复；跨过前两次更新的 Step 1、2 合计 491,599 个有效回复 token。第三次更新后的策略需下一轮 rollout 才能验收其前向。该实验以第六章的诊断奖励构造梯度，未保存新的 checkpoint。[逐步梯度与分数][audit-three] · [结束状态和权重哈希][st-three]

### 288 专家全模型 · 11 月 24–25 日旧基线

| 验收 | 配置与样本 | 实测结果 |
| --- | --- | --- |
| 双机冻结前向 | 16 卡，单推理引擎 TP16 / Attention DP16 / EP16，训练 PP1 / EP16，开启 R3，128 条回复。 | BF16 HCCL 归约、FP32 HCCL ReduceScatter、AllToAllV + 固定顺序累加三版的样本平均 `logpdiff` 依次为 0.0316585662、0.0069070889、0。最终版 155,095 个生成 token 全部逐位一致。 |
| 八机在线三步 | 64 卡，四个 16 卡推理引擎，训练 PP4 / EP16，关闭 R3，每步 128 条回复。 | 框架日志三步 `logpdiff` 均为 0，生成 token 数依次为 146,790、153,016、155,003。三步有非零 loss 和梯度，后两轮使用更新并同步后的策略生成。 |

### 288 专家全模型 · 11 月 26 日新基线双机

**冻结评分。** `20261126_release_rollout13` 真实生成 32 条 Geo3K 回复，`20261126_release_score14` 用同一冻结权重独立评分。提示词长度 133–373 token，各回复 32 token。1,024 个生成 token 的 FP32 logprob 全部逐位一致，最大绝对差为 0。

**在线三步。** 修复前对照为 `20261126_update_parity_02`，修复后为 `20261126_vision_rope_e2e3_01`。表内 `logpdiff` 按回复内有效 token 求平均绝对差，再对本步样本取平均。修复后框架原生字段与独立审计均为 0。

| 步骤 | 生成策略 | 修复前 `logpdiff` | 修复后 `logpdiff` | 逐位一致 / 生成 token | `train/loss` | `train/grad_norm` | `rollout/raw_reward` |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Step 0 | 初始同步后 | 0 | **0** | 37,531 / 37,531 | 0.00213497 | 0.08108752 | 0.75000 |
| Step 1 | 首次实际更新后 | 0.0024799500 | **0** | 37,770 / 37,770 | −0.00140234 | 0.01966007 | 0.71875 |
| Step 2 | 第二次实际更新后 | 0.0024404027 | **0** | 38,651 / 38,651 | 0 | 0 | 0.68750 |
| 合计 | 96 条回复 | — | **三步均为 0** | **113,952 / 113,952** | — | — | — |

分阶段独立审计覆盖 prefill 后首 token 96 个、decode 第 1–511 个位置 47,745 个、第 512 个位置及以后 66,111 个，FP32 位差和最大绝对差均为 0。Step 2 的 16 道题各生成两条回答，其中 11 组奖励为 `[1,1]`，5 组为 `[0,0]`。组内奖励相同，GRPO 优势为 0，因此该步 loss 和梯度范数为 0。

## 三、算子与计算结构修改

下表按引入阶段记录算子和数值结构修改。实现位置对应 GitHub 的 `20261118_zero_mismatch` 分支，11 月 20 日条目固定到对应提交。Ascend 数值和性能使用服务器运行快照；同日推送的源码版通过静态检查和本地 CPU 回归，Ascend 实机复验待完成。

| 修改类 | 阶段 | 具体修改 | 目的与修改后效果 | 实现位置 |
| --- | --- | --- | --- | --- |
| **推理侧 NPU BI** | 4 层沿用 | SGLang 为 NPU 注册 BI `mm`、`matmul`、mean 和 log-softmax 等实现。 | 固定混批下的矩阵乘与归约算术。 | [NPU BI 注册][bi-register] · [单轴 BI mean][bi-mean] |
| **ViT 残差相加与 RMSNorm** | **全层新增** | 将训练 ViT 的融合 `npu_add_rms_norm` 替换为与 SGLang 一致的两步计算。先以 BF16 执行 `x + residual`，再对相加结果单独执行 `npu_rms_norm`，并保留同一个加法结果作为下一次残差输入。 | 固定加法边界和舍入位置，避免视觉特征在进入文本解码器前分叉。真实运行中，更新前后的图像特征逐位一致。更新前的首轮 13 个回复位置随之归零。 | [Slime ViT 调用][vit-impl] · [SGLang BI 组合][bi-add] |
| **训练 KDA 的 Q/K/V 短卷积** | **全层新增** | 保持 Q/K/V 线性投影，拼接投影结果与三路 depthwise Conv1d 权重。按 packed 序列边界逐条运行 SGLang 的 `causal_conv1d_fn_native(..., activation="silu")`，随后拆回 Q、K、V。反向继续通过训练端原生 AscendC 卷积。 | 第一次权重同步后，前 36 层边界仍一致。第 37 层（索引 36）卷积后的递推 Q 首次出现差异，涉及 509 个位置中的一个图像 token。修复后追踪样本的 45 层共 90 个输入、输出边界均逐位一致，64 和 256 档的真实训推全部归零。 | [Slime 短卷积前向][train-conv] · [AscendC 反向][train-conv-bwd] |
| **训练 KDA 递推** | 4 层沿用 | 训练侧按 packed 序列边界将 Q/K/V、gate 与原始 `beta_logits` 交给 SGLang 的递推核。独立序列从零开始，递推状态用 FP32。前向值对齐，反向沿用训练侧 KDA。 | 统一 beta 处理、递推顺序和状态精度。4 层固定 50 token 回放中，KDA 核心逐位一致。 | [Slime 递推前向][train-recur] · [SGLang 递推核][recur-kernel] |
| **KDA 输出门控 RMSNorm** | 4 层沿用 | 前向复用 SGLang 的 `rms_norm_gated`，统一 RMSNorm 与 sigmoid 门控的计算路径。原生训练实现提供反向。 | 补齐 KDA 递推之后的数值路径。4 层回放中，核心一致后残留的 KDA 注意力输出差异归零。 | [Slime 门控归一化][train-gated] · [SGLang 门控核][sg-gated] |
| **稀疏注意力 Q/KV RMSNorm** | 4 层沿用 | 对 NPU BF16 输入，训练侧的 Q、KV 投影归一化采用与推理相同的 `torch_npu.npu_rms_norm`。 | 固定相同注意力输入时，4 层模型的稀疏注意力有 1 个输出位置存在差异，改后为 0。 | [Slime BF16 RMSNorm][mla-norm] |
| **SwiGLU** | 4 层沿用 | 在 BF16 输入上对 gate 与 up 分别做与 SGLang 一致的 clamp，再调用 `torch_npu.npu_swiglu`。 | 对齐中间精度与激活顺序。4 层固定回放中，第 0 层稠密 MLP 的 2 个差异位置归零。 | [Slime BF16 clamp 和 SwiGLU][swiglu] |
| **MoE 路由、专家矩阵乘和合并** | 4 层沿用 | 对齐 BF16 路由投影及 NPU sigmoid/top-k。前向使用当前 EP 分片权重，按 SGLang 路径做分组矩阵乘和 SwiGLU。在第二次投影后用路由权重归并，再缩放并加共享专家输出。保留原生 Megatron MoE 反向。 | 路由投影舍入可能改变 top-k，合并和缩放的次序也会改变 BF16 结果。4 层回放中 FP32、BF16 投影有 3/50 个位置选中不同专家，对齐后 50 个 MoE 输出全部相等。 | [Slime MoE 路由和专家前向][moe-forward] |
| **token logprob** | 4 层沿用 | 在 NPU、TP=1 时，用训练自身的 logits 执行与 SGLang 相同的 NPU 批次不变 log-softmax，再 gather 同一个已生成 token 的分数。梯度和熵走原评分路径。 | 消除词表归约算法引入的最后一点误差。4 层的同 logits 对照中原评分有 1/49 个位置不同，对齐后全部相等。 | [Slime token 评分][train-logp] · [SGLang BI log-softmax][bi-logp] |
| **SGLang KDA prefill 与 decode** | 4 层沿用 | prefill 按请求用同一递推核，状态以 FP32 存入请求槽。增量解码逐请求复用 prefill 卷积并单独递推，每步读写对应的卷积和 SSM 缓存槽。 | 统一同一段 token 分块处理与逐 token 处理的数值路径。4 层长回复的 decode 差异据此归零。45 层 Geo3K 的辅助回放中，256 档成功回放的 811 个有效回复位置与真实 decode 全部相等。 | [SGLang prefill][kda-prefill] · [SGLang decode][kda-decode] |
| **行并行投影与 MoE 归并** | **全层 TP8 新增** | KDA、稀疏 MLA 输出投影及前三层 dense MLP down projection 按推理 TP8 的 8 个分片计算 BF16 部分积，按 rank 顺序 FP32 累加后转回 BF16。MoE 对齐路由专家与共享专家的分片、缩放、相加和 TP 归并。 | 补齐 TP1 训练与 TP8 推理的分片舍入差异。 | [Slime 注意力投影][train-proj] · [Slime 稠密投影][train-dense] · [SGLang 投影入口][serve-row] · [有序归并][proj] · [MoE 训练分片][moeshard] · [MoE 推理归并][serve-moe] |
| **训练 Indexer 与分页 SFA** | **全层 TP8 新增** | 冻结的 Indexer 按文档边界复用 SGLang 分页池化与 `npu_lightning_indexer`，稀疏注意力前向共用 `PA_BSND` 分页 SFA。 | 统一 Top-K KV 位置、分页布局和注意力前向。 | [Slime Indexer][tidx] · [分页 SFA][paged] · [原训练 SFA 反向][paged-vjp] |
| **KDA 状态与压缩池化** | **全层 TP8 新增** | Graph 路径读写每个请求的卷积及 FP32 SSM 状态。普通 decode 共用 online-softmax 池化。Unified Radix 的共享和 checkpoint 对齐完整压缩页，每页覆盖 256 个原始 token。 | 前缀命中后从正确状态继续递推，隔离请求分叉后的压缩页。 | [SGLang Graph 短卷积][kdagraph] · [SSM 状态快照][kdaradix] · [压缩池化][pool] · [Radix 页对齐][poolcache] |
| **最终 mHC mean 与采样返回评分** | **全层 TP8 新增** | 两端使用相同 BI mean 合并 mHC stream。Prefill 重算和原 PyTorch sampler 的返回 logprob 共用 BI log-softmax，保留原采样概率处理及 RNG。 | 固定最终归约、舍入和 FP32 评分算术。 | [Slime mHC mean][mean] · [SGLang mHC 合并][sg-final-mean] · [prefill 评分][prefill-logp] · [sampler 评分][sampler] |
| **Decode Indexer head 权重** | **全层 TP8 新增** | 将 decode 独立融合投影换为 prefill 的 `_get_logits_head_gate_npu`，对齐 BI 投影、缩放及 BF16 转换。 | 固定真实 query、pooled key 和页表时，旧路径在绝对位置 2,226 改变 Top-K，与真实 rollout 首个评分差异吻合。修复后第 21 次两步归零。 | [SGLang decode 权重投影][didx] |
| **KDA 递推与短卷积合批** | **11 月 18 日性能优化** | 将独立序列合并到一次递推调用。Decode 短卷积批量构造历史窗口、执行 Conv1d + SiLU、更新各请求状态。 | 减少逐请求发起开销，保留原前向数值和训练反向，完整验收通过。 | [Slime 训练递推合批][train-grouped] · [SGLang prefill 递推合批][grouped-prefill] · [SGLang decode 短卷积合批][grouped] |
| **TP8 有序 FP32 归约融合** | **11 月 20 日性能优化** | 将 8 份 BF16 部分积的转换、rank 0→7 FP32 加和及 BF16 转回合到一次 kernel 发起。训练对齐前向启用。推理保留 `all_gather`，仅对最多 32 个 token 行启用融合。 | 保留原加和顺序和精度边界，减少小形状的发起开销。较大的动态 prefill 走 C2 有序归约，避免全形状融合试跑中的退化。 | [SGLang 融合 kernel][tune-sum-kernel] · [推理形状分支][tune-sum-guard] |
| **训练 KDA 零初始状态与 value 分块** | **11 月 20 日性能优化** | 在 64 heads、packed token 轴长度至少 1,024 时，复用 SGLang 递推核的无显式初始状态路径，保留文档边界；value tile 由 32 调至 64。 | 避免分配、读取和写回训练对齐前向无需保留的外部状态缓存。短形状保留 C2 路径，梯度继续走原生 KDA。 | [Slime 训练入口][tune-kda-train] · [SGLang value tile 接口][tune-kda-tile] |
| **训练 MoE gate/up 合并 Grouped GEMM** | **11 月 20 日性能优化** | 对支持的 BF16 NPU 输入，用完整的专家 gate/up 权重执行一次分组矩阵乘和 SwiGLU，再切成 8 份供原虚拟 TP 分片使用。 | gate/up 发起次数由 8 次降为 1 次。各分片的 down projection、路由加权、缩放和共享专家相加的次序保持一致。 | [Slime MoE 分片前向][tune-moe-source] |
| **训练 MoE 的 EP2 缩放与求和** | **11 月 21 日，32 专家** | 对每个 rank 只保留落在其专家区间内的 Top8 编号，并取共享专家 gate/up/down 的对应分片。先在 BF16 下计算各自的 `routed × scale + shared`，再相加两个 rank 的部分和；`ServingValue` 将梯度交给原生 Megatron 前向计算图。 | 固定 136-token 真实输入的第 135 号位置，原训练首个 MoE 输出有 2,132/4,096 个元素不同，最大绝对差 0.03125。改变聚合次序后，该位置与 SGLang 全部位相同。 | [实跑实现][sim-source] · [算子探针][moe-probe] · [GitHub 源码][gh-ep2] |

**11 月 20 日代码量口径。** 服务器实验版的前向计算涉及 7 个 Python 文件，共 +319 / −5 行，其中 190 行为 KDA 本地调用封装。GitHub 源码版直接扩展现有调用，Slime 与 SGLang 合计 5 个计算文件，共 +99 / −8 行。Slime-Ascend 另更新 Slime 依赖和启动说明。 [实验版调用差异][tune-diff] · [源码版本与提交](#11-月-20-日直接提交)

**反向计算。** KDA 递推、短卷积、门控 RMSNorm、MoE、分页 SFA 和共享评分等用 `ServingValue` 返回对齐前向值，把上游梯度传给原训练计算图。KDA 递推由 AscendC `chunk_kda_bwd` 算梯度，短卷积由 `npu_causal_conv1d_bwd` 算输入和权重梯度。ViT 拆分 AddRmsNorm、MLA RMSNorm 等直接使用 PyTorch/torch_npu autograd。Megatron 激活重算负责重建训练前向和中间量，梯度仍由相应原生反向计算。 [前向值与梯度桥接][ops] · [KDA AscendC 反向][kda-bwd] · [合批实现][grouped] · [Indexer 回放证据][idx]


### 11 月 20 日至 23 日的启动、路由与观测修改

| 修改类 | 实际修改 | 验证效果 |
|---|---|---|
| 八机 KDA 解码图捕获 | 复用设备端序列偏移，单 token 短卷积使用静态计算路径，消除捕图期间从 NPU 读取标量的操作。 | 四个 16 卡引擎完成图捕获和生成健康检查。[八机修复时间线][report-full] |
| 八机权重卸载 | TMS（权重卸载所用的显存管理组件）在锁页主机内存分配失败时，回退到普通主机内存并分块传输。 | 针对原故障大小的回归通过，八机的权重卸载和同步均完成。[八机卸载验证][report-full] |
| 四引擎 R3 路由回放 | 启动入口开启 `GLM53_R3_DIRECT_WORKERS=1`。Slime 从网关取得 worker 列表，再按会话或样本稳定分配到 worker，直发生成请求，保留推理实际选中的专家编号。 | 解决网关转发时专家路由字段丢失，使训练前向和反向重算能回放实际路由。[直连实现][gh-direct] · [启动开关][gh-run23] |
| 逐 token 审计与归档 | 记录有效回复掩码、FP32 位差、绝对差和样本覆盖。按节点、日期及作业保存结果，校验器识别 Ray 的 `was stopped` 终态。 | 已完成轮次的数值结果与整项作业是否跑完可分别追溯。[训练审计][gh-audit23] · [作业校验器][gh-verify23] |
| 非零更新诊断 | 独立的奖励处理钩子生成组内训练信号；另一个钩子围绕 `optimizer.step()` 记录抽样参数的值变更计数和前后哈希。 | 在自然评分全零时仍能验证真实参数更新、权重同步和下一轮前向。[本次实跑钩子][hooks-three] · [参数观测][st-three] |

### 11 月 24–26 日的 EP16、新基线迁移与视觉修复

| 改动阶段 | 修改侧与方式 | 具体改动及效果 |
| --- | --- | --- |
| 旧基线 EP16 数值对齐 | 训练侧复用推理的本地专家算法，两端共用跨 rank 规约 | 每 rank 保持 18 个路由专家，训练按 TP16 布局切分共享专家。两侧在 BF16 形成局部贡献，用 AllToAllV 交换分段，在目的 rank 按源 rank 0 到 15 顺序做 FP32 累加，末尾转回 BF16。分开规定通信与加法顺序，解决 FP32 HCCL 归约仍有的舍入差异。 |
| 新基线迁移 | 训练前向复用推理实现，涉及 BI 的路径统一到共用实现 | 迁入 ViT 残差相加与 BI RMSNorm、KDA 短卷积与递推、Indexer BI 投影、分页稀疏注意力、限幅 SwiGLU、末层 mHC BI mean 与 BI log-softmax。训练和推理各自产生 logits，再走同一评分算子。训练保留新基线融合 Q/KV 投影，以及 KDA、稀疏注意力、EP16 MoE 和评分的原生反向来源。 |
| 新基线 FFN 规约接入 | 两端迁入同一固定顺序规约 | 推理由旧版 mHC scatter 接入点迁到新版 FFN 出口 `src/sglang/python/sglang/srt/layers/layer_boundary/exit.py`。共享规约实现是同一源码树的 `zero_mismatch/ordered_moe.py`。 |
| EP16 本地路由 | 推理改布局与参数，保留路由算子 | `StandardDispatcher` 将全局专家 ID 转为 0–17，远端路由置为 -1。Ascend runner 使用本地专家数 18 初始化，对齐路由计数与分组矩阵乘的权重布局。实现位于 SGLang `layers/moe/fused_moe_triton/layer.py`、`layers/moe/moe_runner/ascend.py` 和 `zero_mismatch/moe_layout.py`。 |
| K-pool 解码尾缓存 | 推理改缓存与算子调用条件 | BF16 单 token 写入压缩核在压缩前先写入，尾缓存增为 `index_kpool + 1`，请求索引使用 `int64`。位置在 SGLang `hardware_backend/npu/memory_pool_npu.py`、`hardware_backend/npu/attention/ascend_dsa_backend.py`。 |
| Radix / Mamba 前缀状态 | 推理改缓存元数据 | 先选实际保存的状态快照，再检查是否对齐压缩页长度，使前缀键、递推状态、压缩页指向同一 token 边界。实现在 SGLang `mem_cache/unified_cache/components/mamba.py`。 |
| 视觉 FIA | 训练前向换用推理已启用的 BI 算子 | Slime `slime_plugins/models/glm5_next/vision_attention.py` 将普通 FIA 切换为 `npu_fused_infer_attention_score_batch_invariant`，修正冻结复验的视觉 embedding 偏差，保留原显式反向。 |
| Ascend KDA 调度 | 推理把实际执行入口接到已迁入的对齐实现 | SGLang `hardware_backend/npu/attention/ascend_kda_backend.py` 的 BF16 decode 和普通 prefill 按条件转发到父类，接上逐序列递推与前缀状态路径。 |
| MoE router 舍入 | 推理按训练的精度顺序执行 | SGLang `models/deepseek_v2.py` 对 BF16 router 先执行 `F.linear(hidden_states, self.weight, None)`，再转 FP32 做 TopK。固定输入探针的 Top8 ID 已相同，8 个权重中原有 1 个不同。修改后权重全部一致，冻结评分归零。 |
| 视觉 RoPE | 在线阶段新增，训练侧复用推理已有旋转位置编码类 | Slime `slime_plugins/models/glm5_next/vision.py` 的 `Glm5NextVisionRotaryEmbedding` 在目标 NPU 用 SGLang `RotaryEmbedding` 构造完整 FP32 表，转成激活 dtype，按相同二维坐标取值。BF16 `sin/cos` 表存入模块独享、非持久化 buffer，设备或 dtype 切换时重建。三步在线全部归零。 |

迁入方案里，KDA、分页稀疏注意力、MoE 和 logprob 通过训练侧 `ServingValue` 桥接前反向。前向向下游提供对齐结果。有梯度时，反向把上游梯度交给训练原生计算图。视觉 FIA 保留独立的显式反向，视觉 RoPE 表是固定常量。

视觉 RoPE 修复的核心是把生成整张表、BF16 舍入和索引这三步统一到 SGLang 路径。下面摘出 Slime 一致性分支的关键代码，省略初始化检查。

```python
head_dim = x.shape[-1] // self.config.num_attention_heads
with torch.device(x.device):
    rope = RotaryEmbedding(
        head_size=head_dim,
        rotary_dim=head_dim // 2,
        max_position_embeddings=8192,
        base=10000.0,
        is_neox_style=True,
        dtype=x.dtype,
    )
self._serving_cache = rope.cos_sin_cache.to(x.dtype)
cos, sin = self._serving_cache[position_ids.to(x.device)].chunk(2, dim=-1)
return self.recomposition_frequencies(cos), self.recomposition_frequencies(sin)
```

## 四、验证计划与实际实施顺序

1. **建立可追踪的 4 层基线。** 选含 KDA、稀疏注意力、稠密 MLP 和 MoE 的最小层段。使用固定 BF16 权重，从短合成文本开始。先验证同一个请求单跑与混批、prefill 与 decode，再比较 Megatron 和 SGLang。每次改变一个算子，用固定输入核对该算子及下游层输出。
2. **迁移到完整层深和真实图文。** 保留原型 45 层、16 专家的检查点，运行真实 Geo3K。固定样本、token、图片张量和 grid，再分别比较 ViT 输出和解码器层边界。实际在两端发现融合残差归一化的数值路径不同，先对齐 ViT。
3. **必须跨过权重同步点。** 只对齐 ViT 时，更新前是 0/13，但第一次权重同步后仍有 **72/93** 个位置不一致。该对照的原生 `logpdiff=0.00904659`，按有效 token 汇总为 `0.00609456`，两种统计口径分别保存。用相同生成序列做 prefill 回放，两轮共 106 个已记录位置逐位一致，先把问题范围缩到训练前向。
4. **找首个差异，修复并重跑。** 比较带图样本的 ViT 特征，再逐层找第一次差异。实际定位到第 37 层，进一步拆 Q/K/V 投影和短卷积，最终只对齐短卷积的前向。重跑 64 档，通过首轮和更新后两轮，保存全部层边界和逐 token 日志。
5. **扩大生成覆盖后再验收。** 用相同模型和对齐路径把回复上限提至 256，检查第一、第二次权重同步后的新 rollout。每轮同时验证原生 `logpdiff=0`、FP32 位差为 0、最大绝对差为 0，以及训练更新、同步和作业正常完成。辅助回放异常保留样本和错误日志，主验收使用其真实生成分数。
6. **恢复原脚本 TP8、Graph 和缓存。** 先对齐八分片投影、训练 Indexer、分页 SFA 和最终评分。用真实长样本比较训练、prefill 重算、实际 decode 的共同边界。定位到 Decode Indexer 权重投影后，复用 prefill 投影，重新执行优化器更新前后的两步全批验收。
7. **在同一题集上验证精度。** 固定初始 checkpoint、采样和评分口径。原生测三轮，一致性测一轮，按约定以原生最低一轮为基准。原始命令、环境及评分回执已归档。
8. **降低 KDA 调用开销并重跑。** 合并彼此独立的递推和 decode 短卷积请求，在真实变长输入、Graph padding、Radix 状态快照上回归，再跑两步完整数值验收。完成固定输出长度的推理配对、KDA 四组消融与 C2 的 100 步在线逐位审计。
9. **基于固定负载继续调优整步。** 分别筛选有序归约、KDA 和 MoE 三个候选。实际跑通后发现全形状归约融合拖慢 prefill，将推理融合收窄到小形状。用相同输入、回复及奖励重新计时，再分别执行固定轨迹对照和真实在线两步审计。 [整步复测记录][tune-matrix] · [全形状试跑][tune-trial]
10. **全模型先跑通一整步，再缩小差异区间。** 用 8 机、4 个 16 卡引擎运行原始 288 专家权重。修复图捕获和卸载后，保留实际输入 token、图片及回复前缀，采集 SGLang 与 Megatron 的同一层边界，定位到第一个 MoE 层。[全模型记录][report-full]
11. **用单机复现多引擎并发与专家分片。** 用现成 Top32 检查点维持四引擎和每个 DP 分组的负载。启用 R3 直连，固定首个 MoE 层的输入，分别重放全局汇总与分 rank 汇总；以实测 SGLang 输出判定 BF16 运算顺序，再用相同配方完成两轮全负载复验。[EP2 修复对照][sim-comp]
12. **单独验证非零梯度更新。** 自然奖励长跑可检验多轮前向稳定性。为补足参数变化证据，保留原始分数并单独构造组内诊断奖励。逐轮核对梯度、BF16 参数变化、权重同步和下一轮训练／推理分数。[三步设置差异][cfg-three] · [逐轮验收][audit-three]

13. **保留单引擎和单流水段的真实并行宽度。** 双机直接使用 288 专家原权重。推理保留 TP16 / Attention DP16 / EP16，训练将四个流水段合为 PP1，但仍在 16 rank 上执行 EP16。对齐分片、BF16 局部贡献和固定源 rank 归约后，旧基线双机冻结复核归零，再在八机 PP4 上完成三步在线验证。
14. **将数值路径逐项迁入新基线。** 保留新基线的融合 Q/KV 和反向路径，核对 SGLang 的 FFN、KDA、Radix 实际调用位置。双机依次修复本地 EP16 路由、缓存接入、视觉 FIA、Ascend KDA 与 router 舍入。冻结复核中样本平均差从约 0.08828 经 0.06430、0.03934 降至 0。中途含重新生成的轨迹，这些差值表示定位进展。
15. **跨真实更新点复查。** 首轮联机在内存切换管理接口返回 HTTP 403，打通认证后跑完三步。Step 0 为零，Step 1/2 非零。四个同步版本中，训练与推理各 16 个 rank 的 271 个受检张量指纹相同。只关闭 prefill 分块仍精确复现原差异，并保持全部生成 token 和推理 logprob 相同。
16. **以相同图像做单变量实验。** RGB、`pixel_values`、`image_grid_thw` 两端一致。三个异常视觉网格 `[1,32,62]`、`[1,32,68]`、`[1,18,58]` 的首个差异来自 BF16 RoPE `sin` 表，最大绝对差为 `9.5367431640625e-7`。单卡仅交换位置编码表，三条异常图像和四条控制图像的最终视觉输出全部逐位一致。全流程修复前后 96 条 prompt、图像、生成 token 与推理 logprob 对应相同，独立评分全部归零。

**新基线后续验收。** 在八机原配置上核对 PP4 段间传输、四引擎联机调度、全参数更新及权重同步，再做同负载性能和独立 Geo3K 质量配对。

## 五、实际运行配置

| 项目 | 45 层 Geo3K TP1 短档（11 月 17 日） | 45 层 Geo3K TP8 长档（11 月 18 日） |
| --- | --- | --- |
| 节点与软件 | `**.42.23.**`，8 张 Ascend 950DT（物理 0–7），CANN 9.2.0，Ascend 驱动 26.2.0.b020。 | 同一单机，沿用 GLM-5.3-Flash Native CANN/Conda 环境。 |
| 权重与数据 | 45 层、16 个路由专家、top-k=8、BF16，`/mnt/weight/GLM-5.3-moe16_geo3k/glm53_geo3k_sft/iter_0000400_bf16`。数据为 `/mnt/share/r30009656/dataset/glm53_rl/train.jsonl`。 | 同一初始检查点、同一 173 条 Geo3K 图文文件。 |
| Megatron 并行 | `TP1 / PP4 / CP1 / EP2 / DP2`，层数 `12+11+11+11`。每步 2 题 × 2 回复，global batch 4、micro batch 1。 | 并行与层数相同。在线 RL 每步 8 题 × 8 回复，global batch 64、micro batch 1。 |
| 训练 | GRPO、REINFORCE，Adam，学习率 `1e-6`，冻结视觉权重，优化器 CPU offload。启用 `--use-rollout-logprobs` 和 `--use-rollout-routing-replay`。 | 相同训练目标与优化器设置，激活重算 `full / uniform / 1`。原 CLI 保留 `--use-rollout-routing-replay`，当前策略分数来自带梯度的 actor 前向，旧策略分数按框架原路径处理。 |
| SGLang | 单引擎单卡，`TP1 / DP1 / EP1`，Ascend attention，BF16 KV cache、FP32 SSM，关闭 Graph、Radix 和 overlap。 | 单引擎 8 卡，`TP8 / DP1 / EP1`，Ascend attention，BF16 KV cache、FP32 SSM。开启 decode NPU Graph 和 Radix，关闭 overlap，最大活跃请求 32、chunked prefill 1,024。 |
| 长度与采样 | Prompt / context 上限 1,024 / 2,048，回复上限 64 / 256，分别跑 2 / 3 步。Temperature 1、top-p 1、seed 522。 | Prompt / 回复 / context 上限 1,024 / 2,048 / 4,096。PyTorch sampler，temperature 1、top-p 1、seed 522。精度评估使用 top-k=-1。 |
| 确定性 | 训练、推理 worker 设置并回读 `torch_npu.npu.set_deterministic_level(3)`，SGLang 启用 deterministic inference。 | 同为 NPU 等级 3。SGLang 保留原配置 `enable_deterministic_inference=False`，一致性侧单独注册 NPU BI 分发。 [训练侧确定性设置][npu-train] · [推理侧确定性设置][npu-serving] |
| KDA 合批 | 当时采用逐请求调用。 | 合批版分别设置 `GLM53_KDA_GROUPED_RECURRENCE=1`、`GLM53_KDA_GROUPED_CONV=1`。 |

实际命令、环境及作业日志保存在各轮 `jobs/` 下。[严格复跑配置][strictcfg] · [精度脚本和日志目录][evalfolder]

### 11 月 20 日固定负载调优配置

| 项目 | 实际配置 |
| --- | --- |
| 节点和模型 | `**.42.24.**`，单机 8 张 Ascend 950DT，CANN 9.2.0，驱动 26.2.0.b020。同一全 45 层、16 专家 BF16 检查点。 |
| 并行及长度 | 训练 TP1 / PP4 / CP1 / EP2 / DP2，推理 TP8 / DP1 / EP1。Prompt / 回复 / 总上下文上限 1,024 / 2,048 / 4,096。 |
| 固定轨迹 | 每步 8 题 × 8 条实际请求，合计 16,832 个输入 token、11,885 个输出 token。三版使用相同 token 和奖励。 |
| 训练与推理 | 同一 CPU Adam offload、激活重算和 NPU Graph，`use_rollout_routing_replay=True`、`use_rollout_logprobs=False`。各版保留自己的前缀缓存边界。 |
| 确定性 | 原生组使用等级 0，调优前 C2 和调优版都读回等级 3。因此原生与调优版的比较包含确定性设置和原生缓存路径差异。 |
| 调优开关 | `GLM53_TUNE_ORDERED_SUM=1`、`GLM53_TUNE_KDA_ZERO_STATE=1`、`GLM53_TUNE_KDA_TILE=64`、`GLM53_TUNE_MOE_UP=1`。GitHub 源码版的优化路径默认关闭，以上参数可在 aligned TP8 入口启用。 |

[运行配置与计时][tune20] · [实际参数日志][tune-log-flags] · [GitHub 启动说明][tune-launch-source]

### 八机 288 专家与单机 Top32 的并行配置

| 配置项 | 288 专家全模型 | Top32 并发模拟 |
|---|---|---|
| 权重 | `/mnt/weight/GLM-5.3-Flash-BF16` | `/mnt/weight/GLM-5.3-Flash-BF16-top32` |
| 结构与精度 | 45 层、288 路由专家、每 token 选 8、BF16 | 45 层、32 路由专家、每 token 选 8、BF16 |
| 资源和引擎 | 8 台 × 8 卡，4 个引擎 × 16 卡 | 1 台 × 8 卡，4 个引擎 × 2 卡 |
| 推理 TP / DP / EP | 16 / 16 / 16，每 EP rank 18 个路由专家 | 2 / 2 / 2，每 EP rank 16 个路由专家 |
| 注意力及 LM head | DP Attention、DP LM head，dense TP1 | 同左 |
| 每引擎最大请求 / 分块 prefill | 64 个请求 / 4,096 token | 8 个请求 / 512 token |
| 折合每个 DP 分组 | 4 个请求 / 256 个 prefill token | 4 个请求 / 256 个 prefill token |
| 解码图捕获 batch size | 1、2、4、8、16、24、32、64 | 1、2、4 |
| 训练 TP / PP / CP / DP；EP / ETP | 1 / 4 / 1 / 16；16 / 1 | 1 / 4 / 1 / 2；2 / 1 |
| 流水线层数与 batch | 12+11+11+11，global batch 128，micro batch 1 | 同左 |
| 每轮采样 | 16 道 Geo3K 图文题 × 8 条回复，temperature 1、top-p 1、seed 522 | 同左 |
| prompt / response / context 上限 | 2,048 / 2,048 / 4,096 token | 同左 |

TP、DP、EP 分别表示张量、数据和专家并行，PP 为流水线并行，CP 为上下文并行，ETP 为专家内部的张量并行。两套配置沿用同一 Geo3K 文件 `/mnt/share/l00804615/datasets/geo3k_imgurl/train.jsonl`，与 11 月 18 日 16 专家实验的 173 题文件分开记录。[八机实际命令][full-command] · [Top32 三步实际命令][cmd-three]

选择 32 专家是为了让单机 EP2 的每 rank 专家数（16）接近真实 EP16（18），同时保留四引擎和每个 DP 分组的请求数。两条链路的跨 rank 归约规模分别为 2 和 16。Top32 是从原始 288 专家权重裁出的独立检查点；11 月 18 日 Top16 用的是 Geo3K 监督微调第 400 步的导出权重，两者的质量数据各自归档。[Top32 专家映射][sim-weights] · [运行配置][sim-state]

Top32 使用可独立评分的训练前向（`use_rollout_logprobs=False`）、R3、确定性等级 3 和已有 KDA 合批优化。训练使用 GRPO、REINFORCE、CPU Adam offload、学习率 `1e-6`。三步诊断将轮数设为 3，增加奖励与参数观测钩子，梯度裁剪阈值为 1.0。[三步配置差异][cfg-three] · [启动命令][cmd-three]

### 11 月 26 日新基线双机与八机交付配置

两套入口均使用 45 层、288 路由专家、TopK8 的 `/mnt/weight/GLM-5.3-Flash-BF16`，数据为 `/mnt/share/l00804615/datasets/geo3k_imgurl/train.jsonl`。软件基线为发布版 Conda、CANN 9.2.0，Slime `00230407`、SGLang `ce1d3470`、Megatron-LM `8e3b7a06`，数值改动已并入交付工作区的完整源码。

| 配置项 | 双机实跑配方 | 新基线八机交付配方 |
| --- | --- | --- |
| 资源与训练并行 | 双机 16 卡，TP1 / PP1 / CP1 / DP16 / EP16 / ETP1。 | 八机 64 卡，TP1 / PP4 / CP1 / DP16 / EP16 / ETP1，分层 12/11/11/11。 |
| 推理引擎 | 1 个跨机 16 卡引擎，TP16 / Attention DP16 / EP16，模型副本 DP1。开启 DP LM Head 和视觉编码器 DP。 | 4 个跨机 16 卡引擎，每引擎并行同左。 |
| 在线批量与长度 | 每步 16 题 × 2 条，global batch 32。训练 micro batch 1，动态打包预算 4,096 token。提示词 / 回复 / 总上下文上限为 2,048 / 2,048 / 4,096。 | 每步 16 题 × 8 条，global batch 128，其余长度和打包配置同左。 |
| 缓存、计算图与精度 | BF16 KV、FP32 Mamba 状态。缓存页与快照间隔 512 token，prefill 每引擎 8,192 token。Prefill eager，decode NPU Graph。确定性级别 3。 | 同左。 |
| 在线训练 | Adam，学习率 `1e-6`，weight decay `0.1`，CPU optimizer offload。GRPO / REINFORCE，开启 `--use-rollout-logprobs`，关闭 R3 和 `--check-weight-update-equal`。仅训练 mHC 与 LM Head。 | 同样的优化器基础参数和一致性开关。新基线八机全参数更新待端到端验收。 |

## 六、Geo3K 精度测试

### 11 月 18 日 16 专家模型的配对评分

两组使用同一初始 BF16 checkpoint、同一批 173 道图文题、同一评分规则。只跑评估（`NUM_ROLLOUT=0`），每题每轮各采样 8 条，共 1,384 条回复。推理 TP8、Graph、Radix、长度上限及 PyTorch 采样参数一致，每轮开始清空前缀缓存，轮内照常复用。两组均用 NPU 确定性等级 3。原生版关闭 BI 注册，一致性版采用第 21 次的全部数值修复。 [原生配置][npos] · [一致性配置][apos]

| 组别 | 轮次 | 至少答对 1 次的题数（共 173 题） | 8 次全对题数 | 正确回复 / 总回复 | `eval/geo3k` 得分 |
| --- | --- | ---: | ---: | ---: | ---: |
| 原生版 | 第 0 轮 · 正式基准 | 159 | 0 | 532 / 1,384 | 38.4393% |
| 原生版 | 第 1 轮 | 151 | 3 | 565 / 1,384 | 40.8237% |
| 原生版 | 第 2 轮 | 154 | 2 | 559 / 1,384 | 40.3902% |
| 原生版 | 三轮合并 | — | — | 1,656 / 4,152 | 39.8844% |
| 一致性版 | 第 0 轮 | 158 | 3 | 581 / 1,384 | **41.9798%** |

正式得分按逐回复 reward 均值计算。验收以原生三轮最低的 **38.4393%** 为基准，允许最多下降 **1 个百分点**，即要求至少 **37.4393%**。一致性单轮正确回复比该基准多 **49 条**，得分高 **3.5405 个百分点**，`gate_pass=true`。题数统计和逐回复得分同时保留。 [原生评分回执][nrec] · [一致性评分回执][arec] · [验收文件][quality]

**数据来源。** 服务器原启动脚本指定 `/mnt/share/r30009656/dataset/glm53_rl/train.jsonl`。该文件由 `glm53_sft/glm53_geo3k_sft.json` 转换，保留用户题目和图片、从 SFT 回复末尾的 `\boxed{…}` 提取标签。转换未创建独立训练/测试划分，标签未经官方答案独立核验。上述得分适用于这份 173 题及其标签。一致性准确率测评使用第 21 次对齐代码，后续 KDA 合批版单独完成两步数值回归。 [原启动脚本][launcher] · [数据转换报告][data]

新分支提供相应的启动、评估和评分对比入口。[精度启动参数][gh-eval-launch] · [评估与回执代码][gh-eval] · [评分比较脚本][gh-compare]

### 11 月 23 日 Top32 的自然评分与诊断奖励

| 实验 | 评分口径 | 结果及可解释范围 |
|---|---|---|
| 同一 Top32 权重的推理对照 | 从历史失败样本中选 3 题，原生和一致性版各生成 1 条回答，使用相同输入、采样设置及 deepscaler 评分。 | 两版均为 0/3，六条回复均达到 2,048 token 上限，评分器均未提取到终答。贪心探针中 2/3 题的首个 token 已不同。这组失败样本无法估计全题集正确率的变化。[逐题对照][sim-quality] |
| Top32 三步 RL | 保留自然评分；另按每题 8 条回复的平均 rollout token logprob 排序，较高的 4 条赋训练奖励 1，其余 4 条赋 0，交给 GRPO 组内归一化。 | 三步共 384 条回复，原始评分均为 0。诊断优势约为 ±0.935413，产生了可测的非零梯度。此结果用于检验更新后的数值一致性。[原始分、测试分和优势][reward-three] · [评分钩子][hooks-three] |

八机全模型仍待固定同一题集、输入和采样做正式质量配对。11 月 18 日的正确率验收适用于上表之前的 16 专家 SFT 检查点。[八机验收进度][report-full]

### 11 月 25 日旧基线全模型独立评分

两组从同一初始权重开始，在同一套 601 道 Geo3K 题上各评分一次。原生为 **422/601（70.2163%）**，一致性版为 **425/601（70.7155%）**，净增 3 题、**+0.4992 个百分点**，通过约定的最多下降 1 个百分点验收线。11 月 26 日的新基线结果覆盖训练与推理评分一致性，新基线的完整 601 题配对待测。

## 七、性能优化

### 11 月 18 日的 KDA 递推与短卷积合批

KDA 递推合批沿用既有 kernel，通过序列边界和各请求独立槽位组织 packed 调用。Decode 短卷积批量取卷积历史、拼接当前 token、执行 depthwise Conv1d + SiLU，再批量写回。有缓存的 prefill 为中间前缀保留独立快照，Graph padding 槽的初始化语义保持一致。训练端继续通过原生 AscendC 路径求梯度。[合批代码][grouped]

| 单卡 NPU Graph 微测项 | Batch | 原逐请求调用（μs） | 合批（μs） | 延迟变化 |
| --- | ---: | ---: | ---: | ---: |
| KDA 递推 | 1 | 24.828 | 24.884 | +0.23% |
| KDA 递推 | 4 | 45.771 | 24.913 | −45.57% |
| KDA 递推 | 32 | 260.846 | 105.957 | −59.38% |
| KDA 递推 | 128 | 1,006.779 | 405.772 | −59.69% |
| KDA decode 短卷积 | 1 | 56.289 | 47.107 | −16.31% |
| KDA decode 短卷积 | 4 | 160.508 | 66.558 | −58.52% |
| KDA decode 短卷积 | 32 | 1,220.554 | 140.151 | −88.52% |
| KDA decode 短卷积 | 128 | 5,913.256 | 325.418 | −94.50% |

计时取 7 组配对中位数，每组调用 10 次，由 host 发起 NPU Graph replay 到设备同步，缓冲区在捕获时分配。操作数与状态来自真实 BF16 请求。Batch 128 用于边界验证，正式配置最大活跃请求为 32。209 项算子回归、44 项边界回归均为零位差，覆盖变长 packed 序列、空序列、非连续状态、Radix checkpoint 和 Graph padding。整模型更新前后两步依然三路逐位一致。[单算子原始结果][bench] · [合批版数值验收][gate03]

### 11 月 20 日的 TP8 固定负载 RL 整步调优

每版执行 **1 个独立作业、4 个 RL step**。稳态取 Step 1、2 两个样本的中位数，两个样本时与算术平均数相同。Step 0 包含初始化，Step 3 跳过下一轮 rollout 的准入恢复，两步单列在原始观测里。整步用 driver 单调时钟直接计量，从发起 rollout 到权重同步和 KV 恢复完成。固定回放走真实 rollout、路由、训练和权重同步，评分审计使用独立作业。 [统计与计时口径][tune20] · [全部原始观测][tune-matrix]

| 阶段 | 原生代码（秒） | 调优前 C2（秒） | 11 月 20 日调优版（秒） | 调优版较 C2 |
| --- | ---: | ---: | ---: | ---: |
| **完整 RL 步** | 93.319 | 117.690 | **111.142** | −5.56% |
| **Geo3K rollout** | 57.016 | 73.227 | **70.665** | −3.50% |
| 推理卸载 | 0.188 | 0.208 | 0.188 | −9.57% |
| 训练更新与完成回执 | 27.490 | 36.129 | 32.202 | −10.87% |
| 权重同步及 KV 恢复 | 8.625 | 8.125 | 8.087 | −0.48% |

| 实际训练步 | 原生代码整步 / rollout（秒） | 调优前 C2 整步 / rollout（秒） | 调优版整步 / rollout（秒） |
| --- | ---: | ---: | ---: |
| Step 0（冷步） | 622.393 / 62.034 | 554.249 / 77.756 | 612.708 / 71.842 |
| Step 1（纳入稳态） | 94.174 / 57.242 | 118.222 / 73.491 | 111.380 / 70.896 |
| Step 2（纳入稳态） | 92.464 / 56.790 | 117.157 / 72.963 | 110.903 / 70.434 |
| Step 3（末步） | 94.395 / 56.660 | 115.975 / 72.470 | 109.027 / 68.704 |

按原始精度计算，调优版较 C2 每个稳态整步节省 **6.548 秒**，其中 rollout 节省 **2.562 秒**。与本次原生组相比，调优版整步增加 **17.822 秒（+19.10%）**，rollout 增加 **13.649 秒（+23.94%）**。原生与一致性组的 NPU 确定性分别为 0 与 3，前缀命中率稳定步中位数分别为 **71.10%** 与 **40.30%**。两版差值反映各自配置的总开销。 [原生计时日志][tune-log-native] · [C2 计时日志][tune-log-c2] · [调优版计时日志][tune-log-tuned]

#### 三项算子的独立筛选

| 算子 | 代表形状 | C2 → 候选中位数 | 耗时变化 |
| --- | --- | ---: | ---: |
| TP8 有序归约 kernel | 8 行 × 4,096 元素 | 148.680 → 48.863 μs | −67.14% |
| 训练 KDA 零状态 + V tile 64 | 64 heads、1,024 token | 10,504.574 → 5,433.442 μs | −48.28% |
| MoE gate/up 合并 Grouped GEMM | 16 专家、8,216 行 | 1,600.313 → 855.857 μs | −46.52% |

单算子每项为 7 组交替配对，表列形状均通过逐位检查。整步采用三项同时开启的版本，现有样本可以估计组合收益。每项单开或逐项撤回的整步耗时仍待测。 [单算子原始配对][tune-micro]

**为什么融合只用于小形状。** 全形状融合的试跑达到 **126.405 秒/整步**、**88.870 秒/rollout**，动态 prefill 的形状特化和发起开销增加。推理侧加入 32 行门槛后，较大的动态 prefill 回到 C2 路径，rollout 降到 70.665 秒。训练侧继续使用融合归约。 [全形状试跑][tune-trial] · [形状门槛][tune-shape]

### 11 月 23 日 Top32 三步更新的运行耗时

单位为秒。直接取三步在线作业日志中的 `perf/*` 计时，保留首次执行和后续两步。此次包含真实变长生成、逐 token 审计和优化器参数抽样。

| Step | rollout | actor_train | train | update_weights | step_time |
|---:|---:|---:|---:|---:|---:|
| 0 | 571.64 | 758.88 | 759.62 | 7.88 | 1,348.87 |
| 1 | 481.21 | 251.28 | 251.56 | 7.76 | 794.58 |
| 2 | 495.13 | 240.16 | 240.79 | 7.62 | 755.32 |

`actor_train` 包含在 `train` 中，整步取框架的 `perf/step_time`。本组没有同负载的未修改版本配对，三个计时用于复核本次运行开销。11 月 20 日 16 专家 TP8 的固定轨迹性能提升按该节原有口径计算。[三步原始计时字段][time-three]

### 11 月 26 日新基线双机三步实测耗时

单位为秒，取 `20261126_vision_rope_e2e3_01` 原始作业日志。本次运行带权重指纹、样本和训练张量归档，计时记录了这一配方的实际运行开销。受控性能变化仍待同负载配对测量。

| Step | `perf/actor_train_time` | `perf/update_weights_time` | `perf/step_time` |
| ---: | ---: | ---: | ---: |
| 0 | 111.36 | 17.65 | 272.69 |
| 1 | 18.83 | 36.19 | 213.21 |
| 2 | 25.50 | 30.94 | 169.31 |

## 八、复跑和性能参考

TP1 短档复跑使用验收节点上可用的 8 张 NPU。使用新的 `phase`，保存每次独立的参数、软件环境和逐 token 日志。将 `limit=64`、`rounds=2` 即可复跑短档。

~~~bash
cd /mnt/share/w00876333/glm5.3/20261117_full_layer_16_export
limit=256
rounds=3
phase="geo3k-${limit}-repro-$(date +%Y%m%d_%H%M%S)"

GLM53_PHASE="$phase" GLM53_GEO3K_REPLAY=1 NUM_ROLLOUT="$rounds" \
  ROLLOUT_MAX_RESPONSE_LEN="$limit" bash run_aligned_geo3k.sh
/usr/bin/python3 audit_geo3k.py "$phase" > "$phase/parity-audit.json"
~~~

在固定 TP=1、同批 Geo3K 的 276 个输出 token、两边均关闭 graph 和 radix cache 的对照中，**推理整批耗时中位数由 24.255 s 增至 34.839 s**，配对增加 **43.7%**。在这组条件下，逐序列 KDA 是已测的主要开销。整步训练耗时使用单独的固定 token 对照评估。详见归档中的 `performance_20261117/PERFORMANCE_REPORT.md`。 [早期 TP1 性能报告][perf17]

**11 月 18 日 TP8 性能参考。** 原生三步的框架 `perf/step_time` 为 **467.451、140.802、133.061 秒**，C2 为 **583.777、115.618、118.267 秒**。两组自然 rollout 轨迹和生成长度会变化。固定逐请求输出长度的纯推理配对单独完成，原生与 C2 同用确定性等级 3，两组正反顺序配对的耗时增幅中位数为 **10.61%**。11 月 20 日固定轨迹的 RL 整步使用第七节的 driver 计时。 [原生三步][native3] · [C2 三步][c2-three] · [纯推理配对][infer-pair18]

**在线长跑参考。** C2 的 100 步在线作业累计核对 1,239,978 个有效回复 token，训练与实际 rollout 位差为 0。11 月 20 日新增调优代码覆盖第二节的两步真实在线复验。 [100 步验收][gate100] · [调优版在线验收][tune-online]

**定位原始计时。** 在 11 月 20 日固定负载的 `ray-driver.log` 搜索 `GLM53_FIXED_RL_STEP`。字段 `step_seconds` 为完整 RL 步，`rollout_seconds` 为 rollout 阶段。只取 `"step": 1` 和 `"step": 2` 可复算稳态中位数。 [C2 日志][tune-log-c2] · [调优版日志][tune-log-tuned]

TP8 运行入口见 [GitHub 启动脚本][gh-launch]，11 月 20 日三个优化的开关与启动示例参数见 [同日提交的启动说明][tune-launch-source]。

### 八机与 Top32 的复核入口

| 要复核的运行 | 入口与核验方法 |
|---|---|
| 八机 288 专家全模型 | 服务器工作区 `/mnt/share/w00876333/glm5.3/full_laryer_zer_mismatch`，脚本 `slime/scripts/run-glm5.3-flash-300B-8nodes-geo3k-npu.sh`。末次作业为 `all_logs/20261121_054516_full288_c2adapt_layertrace`。在启动器日志搜索 `train/train_rollout_logprob_abs_diff`。[实际命令][full-command] · [末轮日志][full-log3] |
| 单机 Top32 自然奖励 | 服务器工作区 `/mnt/share/w00876333/glm5.3/20261123_single_node_eight_sim_node24`。实跑脚本最先加载 `c2-ep2-alignment`，其中 `shared_training_moe.py` 实现 EP2 聚合。仓库源码入口为 `lh_scripts/run_glm53_single_node_ep2.sh`，`NUM_ROLLOUT=2` 对应两轮验证。[服务器快照][sim-script] · [仓库入口][gh-run23] |
| 单机 Top32 三步非零更新 | 在上述工作区的 `nonzero-loss-three-steps-20261123` 下，作业为 `all_logs/20261123_152158_rack09os4_TaG0NP`。复核时同时读取 `command.sh`、诊断奖励、`strict-actor-audit-rank-{6,7}.jsonl` 和 8 个 rank 的 `optimizer-weight-rank-*.jsonl`。仅设置 `NUM_ROLLOUT=3` 会运行自然奖励配方；本次另传 `diagnostic_hooks.grouped_signal` 和 `diagnostic_hooks.observe_step`。[三步实跑命令][cmd-three] · [实跑钩子][hooks-three] · [汇总校验][audit-three] |

### 11 月 26 日新基线交付入口

工作区为 `/mnt/share/w00876333/glm5.3/new_base_zero_mismatch_1125`。双机和八机入口共用 `script/launch_common.sh` 与 `script/env.sh`，从工作区完整源码导入 Slime、SGLang 和 Megatron。公共启动器处理 Ray 节点数量和本次运行的 SGLang 管理认证。复跑时在配方指定的各节点使用同一个新 run-id，默认日志位于 `logs/<run-id>`。

~~~bash
ROOT=/mnt/share/w00876333/glm5.3/new_base_zero_mismatch_1125
bash "$ROOT/script/run-glm5.3-flash-300B-2nodes-geo3k-npu.sh" --check
bash "$ROOT/script/run-glm5.3-flash-300B-2nodes-geo3k-npu.sh" --print-command
bash "$ROOT/script/run-glm5.3-flash-300B-2nodes-geo3k-npu.sh" --run-id YYYYMMDD_full288_dual

bash "$ROOT/script/run-glm5.3-flash-300B-8nodes-geo3k-npu.sh" --check
bash "$ROOT/script/run-glm5.3-flash-300B-8nodes-geo3k-npu.sh" --print-command
~~~

双机实测与最终交付的数值源码逐文件核验相同。整理后的启动入口通过两节点 Shell、参数与环境检查。第二节的三步零差来自已归档的实际 NPU 作业。

## 九、原始证据

11 月 17–20 日全层 16 专家实验的服务器归档根目录为 `/mnt/share/w00876333/glm5.3/20261117_full_layer_16_export/`。各阶段 `jobs/` 保存实际提交的 `command.sh`、`runtime-env.json`、Ray 终态和驱动端日志。验收代码校验和记录在阶段目录下的 `code-at-launch.sha256`。

| 证据 | 归档根目录下的相对路径 |
| --- | --- |
| 64 档真实训推逐轮审计 | `geo3k-64-kda-conv-01-node4223/parity-audit.json` |
| 256 档真实训推与辅助回放审计 | `geo3k-256-kda-conv-01-node4223/parity-audit.json` |
| ViT 对齐后、KDA 短卷积修复前的对照 | `geo3k-64-vit-aligned-01-node4223/parity-audit.json` |
| 更新前后的真实 ViT 特征 | `geo3k-64-postupdate-trace-01-node4223/vit-diff.json` |
| KDA 投影和卷积输入对照 | `geo3k-64-kda-conv-01-node4223/diagnostics/kda-input-diff.json` |
| 修复后更新权重的 90 个层边界 | `geo3k-64-kda-conv-01-node4223/layer-trace-rollout-1/layer-diff.json` |
| 数据与检查点清单 | `preflight/inputs.json` |
| 4 层实验与代码细节 | 同一文档目录的 [减层4层训推一致性实现.md][four] |
| TP8 第 21 次正式验收 | [formal-gate.json][gate21] |
| TP8 KDA 合批正式验收、诊断覆盖 | [formal-gate.json][gate03] · [coverage.json][coverage] |
| 原生三轮及一致性单轮的脚本与完整日志 | [1118 单机精度测试][evalfolder] |
| Geo3K 逐样本评分及验收 | [原生回执][nrec] · [一致性回执][arec] · [quality-comparison.json][quality] |
| KDA 单算子性能和 TP8 原生三步 | [KDA 配对计时][bench] · [原生三步][native3] · [C2 三步][c2-three] |
| 11 月 20 日四步固定负载计时 | [机器可读汇总][tune-matrix] · [原生驱动日志][tune-log-native] · [C2 驱动日志][tune-log-c2] · [调优版驱动日志][tune-log-tuned] |
| 11 月 20 日算子筛选和全形状试跑 | [算子微基准][tune-micro] · [全形状试跑][tune-trial] · [融合形状门槛][tune-shape] |
| 11 月 20 日数值及文件复核 | [在线验收][tune-online] · [固定轨迹调优前后审计][tune-accuracy] · [原权重与启动脚本校验][tune-integrity] |

### 11 月 21–23 日新增证据

| 验收项 | 原始记录及对应结论 |
|---|---|
| 八机全模型 | [首次完整 RL][full-log0] · [逐 token 评分][full-aud1] · [C2 逐 token 评分][full-aud2] · [最后一次带探针的启动器日志][full-log3] · [逐层对照][full-trace] |
| Top32 配对和自然奖励长跑 | [首个 MoE 诊断][moe-probe] · [EP2 两轮严格审计][sim-gate] · [旧节点 54 轮记录][sim-54] · [新节点 6 轮终态][sim-stop] |
| Top32 非零更新 | [实际命令与钩子差异][cfg-three] · [逐步 loss、梯度、位差及抽样变化][audit-three] · [跨步参数哈希及同步次数][st-three] · [分阶段耗时][time-three] |

### 11 月 24–26 日新增服务器证据

下表路径均位于服务器共享目录 `/mnt/share/w00876333/glm5.3/`。

| 证据 | 服务器相对路径 |
| --- | --- |
| 11 月 24 日旧基线双机冻结前向 | `20261124_dual_node_ep16/all_logs/20261124_dual_full288_train_ordered20/training-forward-audit.json` |
| 旧基线八机在线三步 | `full_laryer_zero_mismatch_1124/all_logs/20261124_2343_aligned_online3_noaudit/` |
| 旧基线完整 601 题评分 | `full_laryer_zero_mismatch_1124/all_logs/20261125_quality_native3/quality-results/eval_0_geo3k.json` 与 `full_laryer_zero_mismatch_1124/all_logs/20261125_quality_aligned_online100/quality-results/eval_0_geo3k.json` |
| 新基线冻结验收与六份补丁 | `new_base_zero_mismatch_1125/validation/20261126_dual_ep16/` 下的 `RESULT_final.json`、`post-router/comparison.json`、`fix-ep16/` |
| 新基线在线三步 | `new_base_zero_mismatch_1125/validation/20261126_dual_ep16/logs/20261126_vision_rope_e2e3_01/`。主日志为其下的 `node23/ray/job-driver-glm53-full-20261126_vision_rope_e2e3_01.log`，搜索 `train/train_rollout_logprob_abs_diff` 和 `perf/step_time`。原始 rollout 与训练张量位于 `parity/`。 |
| RoPE 修复前对照与诊断 | `new_base_zero_mismatch_1125/validation/20261126_dual_ep16/logs/20261126_update_parity_02/` 与 `new_base_zero_mismatch_1125/validation/20261126_dual_ep16/weight-update-vision-rope/` |
| 完整源码和启动交付 | `new_base_zero_mismatch_1125/src/`、`new_base_zero_mismatch_1125/source_changes.json`、`new_base_zero_mismatch_1125/validation/20261126_direct_source_delivery/RESULT.json` |

### GitHub 分支与 PR

三个仓库的目标分支均为 `20261118_zero_mismatch`。下表为截至 11 月 18 日合入的 PR，11 月 20 日的独立提交记录在下一节。

| GitHub | PR |
| --- | --- |
| [sglang][git-sglang] | [#2 npu-bi][pr-sglang-2] |
| [sglang][git-sglang] | [#3 kda-prefill][pr-sglang-3] |
| [sglang][git-sglang] | [#4 kda-decode][pr-sglang-4] |
| [sglang][git-sglang] | [#5 kda-graph-convolution][pr-sglang-5] |
| [sglang][git-sglang] | [#6 kda-radix-snapshots][pr-sglang-6] |
| [sglang][git-sglang] | [#7 kda-grouped][pr-sglang-7] |
| [sglang][git-sglang] | [#8 decode-indexer-weights][pr-sglang-8] |
| [sglang][git-sglang] | [#9 decode-online-softmax][pr-sglang-9] |
| [sglang][git-sglang] | [#10 compressed-radix-pages][pr-sglang-10] |
| [sglang][git-sglang] | [#11 bi-sampled-logprob][pr-sglang-11] |
| [sglang][git-sglang] | [#12 attention-tp8-projection][pr-sglang-12] |
| [sglang][git-sglang] | [#13 dense-tp8-projection][pr-sglang-13] |
| [sglang][git-sglang] | [#14 moe-tp8-reduction][pr-sglang-14] |
| [slime][git-slime] | [#2 deterministic-npu][pr-slime-2] |
| [slime][git-slime] | [#3 kda-recurrence][pr-slime-3] |
| [slime][git-slime] | [#4 kda-short-convolution][pr-slime-4] |
| [slime][git-slime] | [#5 kda-gated-rmsnorm][pr-slime-5] |
| [slime][git-slime] | [#6 mla-rmsnorm][pr-slime-6] |
| [slime][git-slime] | [#7 swiglu][pr-slime-7] |
| [slime][git-slime] | [#8 vit-residual][pr-slime-8] |
| [slime][git-slime] | [#9 token-logprob][pr-slime-9] |
| [slime][git-slime] | [#10 moe-forward][pr-slime-10] |
| [slime][git-slime] | [#11 attention-tp8-projection][pr-slime-11] |
| [slime][git-slime] | [#12 dense-tp8-projection][pr-slime-12] |
| [slime][git-slime] | [#13 moe-tp8-projection][pr-slime-13] |
| [slime][git-slime] | [#14 paged-indexer][pr-slime-14] |
| [slime][git-slime] | [#15 paged-sfa][pr-slime-15] |
| [slime][git-slime] | [#16 final-stream-mean][pr-slime-16] |
| [slime][git-slime] | [#17 kda-grouped][pr-slime-17] |
| [slime][git-slime] | [#18 geo3k-evaluation][pr-slime-18] |
| [slime-ascend][git-slime-ascend] | [#2 source-based-launch][pr-slime-ascend-2] |
| [slime-ascend][git-slime-ascend] | [#3 tp8-recipe][pr-slime-ascend-3] |
| [slime-ascend][git-slime-ascend] | [#4 geo3k-precision][pr-slime-ascend-4] |
| [slime-ascend][git-slime-ascend] | [#5 dependency-pin][pr-slime-ascend-5] |

### 11 月 20 日直接提交

以下独立 commit 已推送到三个仓库现有的 `20261118_zero_mismatch` 分支。

| 仓库 | 改动 | Commit |
| --- | --- | --- |
| SGLang | 融合 Ascend TP8 有序 FP32 归约，推理限制于最多 32 行 | [`1426f4d1c`][tune-commit-sum] |
| SGLang | 给现有 KDA 递推入口增加 value tile 参数 | [`0817393b9`][tune-commit-kda-sg] |
| Slime | 训练 KDA 零初始状态和长形状 value tile 64 | [`c11024e9`][tune-commit-kda-slime] |
| Slime | 合并专家 gate/up Grouped GEMM | [`bb69cbc7`][tune-commit-moe] |
| Slime-Ascend | 更新 Slime 依赖及 aligned TP8 启用参数 | [`d170480`][tune-commit-launch] |

### 11 月 23 日直接提交

| 仓库和提交 | 修改位置 | 与实跑证据的关系 |
|---|---|---|
| Slime [`9d9cfce3`][gh-ep2-commit] | [训练侧 EP2 聚合][gh-ep2] | 核心函数及三个算术辅助函数与通过验收的服务器快照一致。 |
| Slime [`2829aac9`][gh-audit-commit] | [带梯度策略前向审计][gh-audit23] | 记录有效回复位置的位差，CPU 回归覆盖掩码、带符号零与数值差异。 |
| Slime-Ascend [`a1835d9`][gh-launch-commit] | [四引擎启动入口][gh-run23] · [Ray 终态与数值校验器][gh-verify23] | 固定 Slime 子模块版本。归档回放覆盖通过、数值失败与受控停止三种结果。 |

本节 GitHub 链接固定到 `20261118_zero_mismatch` 的相应提交。八机与 Top32 的 NPU 结果来自各自的服务器运行快照；仓库直接集成版完成了源码、参数与归档回放检查，尚待独立的 NPU 端到端复跑。

[four]: <D:/需求/训推一致性/减层4层训推一致性实现.md>
[old]: <D:/需求/训推一致性/GLM5.3-flash以小验大训推一致性.md>
[ops]: <https://github.com/RuiningWANG/slime/blob/20261118_zero_mismatch/slime_plugins/models/glm5_next/npu_backend.py#L198>
[perf17]: <D:/需求/训推一致性/PERFORMANCE_REPORT.md>
[strict]: <D:/需求/训推一致性/Geo3K在线RL日志/20261117-严格复跑/严格复跑报告.md>
[strictcfg]: <D:/需求/训推一致性/Geo3K在线RL日志/20261117-严格复跑/严格复跑报告.md:24>
[idx]: <D:/需求/训推一致性/Geo3K在线RL日志/20261117-严格复跑/严格复跑报告.md:280>
[gate21]: <D:/需求/训推一致性/Geo3K在线RL日志/20261117-严格复跑/01-parity-exact-recipe-tp8-21-decode-indexer-bi/formal-gate.json>
[gate03]: <D:/需求/训推一致性/Geo3K在线RL日志/20261117-严格复跑/03-kda-grouped-parity/formal-gate.json>
[rows21a]: <D:/需求/训推一致性/Geo3K在线RL日志/20261117-严格复跑/01-parity-exact-recipe-tp8-21-decode-indexer-bi/all-sample-replay-rollout-0/three-way-comparison.json>
[rows21b]: <D:/需求/训推一致性/Geo3K在线RL日志/20261117-严格复跑/01-parity-exact-recipe-tp8-21-decode-indexer-bi/all-sample-replay-rollout-1/three-way-comparison.json>
[rows03a]: <D:/需求/训推一致性/Geo3K在线RL日志/20261117-严格复跑/03-kda-grouped-parity/all-sample-replay-rollout-0/three-way-comparison.json>
[rows03b]: <D:/需求/训推一致性/Geo3K在线RL日志/20261117-严格复跑/03-kda-grouped-parity/all-sample-replay-rollout-1/three-way-comparison.json>
[coverage]: <D:/需求/训推一致性/Geo3K在线RL日志/20261117-严格复跑/03-kda-grouped-parity/graph-decode/coverage.json>
[grouped]: <https://github.com/RuiningWANG/sglang/blob/20261118_zero_mismatch/python/sglang/srt/layers/attention/linear/kda_grouped.py#L8>
[proj]: <https://github.com/RuiningWANG/sglang/blob/20261118_zero_mismatch/python/sglang/srt/hardware_backend/npu/glm53_parity.py#L18>
[moeshard]: <https://github.com/RuiningWANG/slime/blob/20261118_zero_mismatch/slime_plugins/models/glm5_next/moe_parity.py#L44>
[tidx]: <https://github.com/RuiningWANG/slime/blob/20261118_zero_mismatch/slime_plugins/models/glm5_next/indexer_parity.py#L8>
[paged]: <https://github.com/RuiningWANG/slime/blob/20261118_zero_mismatch/slime_plugins/models/glm5_next/sparse_parity.py#L12>
[kdaradix]: <https://github.com/RuiningWANG/sglang/blob/20261118_zero_mismatch/python/sglang/srt/layers/attention/linear/kda_radix_snapshot.py#L25>
[pool]: <https://github.com/RuiningWANG/sglang/blob/20261118_zero_mismatch/python/sglang/srt/layers/attention/dsa/kpool_index_npu.py#L173>
[poolcache]: <https://github.com/RuiningWANG/sglang/blob/20261118_zero_mismatch/python/sglang/srt/mem_cache/unified_radix_cache.py#L155>
[mean]: <https://github.com/RuiningWANG/slime/blob/20261118_zero_mismatch/slime_plugins/models/glm5_next/glm5_next.py#L98>
[sampler]: <https://github.com/RuiningWANG/sglang/blob/20261118_zero_mismatch/python/sglang/srt/layers/sampler.py#L238>
[didx]: <https://github.com/RuiningWANG/sglang/blob/20261118_zero_mismatch/python/sglang/srt/layers/attention/dsa/dsa_indexer_kpool.py#L2109>
[launcher]: <D:/需求/训推一致性/1118单机精度测试/02-quality-native-three-rounds/code-snapshot/lh_scripts/run_glm53_single_node_geo3k.sh:26>
[data]: </mnt/share/r30009656/dataset/glm53_rl/conversion_report.json>
[evalfolder]: <D:/需求/训推一致性/1118单机精度测试>
[npos]: <D:/需求/训推一致性/1118单机精度测试/02-quality-native-three-rounds/evaluation-protocol.json>
[apos]: <D:/需求/训推一致性/1118单机精度测试/02-quality-aligned-single-round/evaluation-protocol.json>
[nrec]: <D:/需求/训推一致性/1118单机精度测试/02-quality-native-three-rounds/quality-receipts.jsonl>
[arec]: <D:/需求/训推一致性/1118单机精度测试/02-quality-aligned-single-round/quality-receipts.jsonl>
[quality]: <D:/需求/训推一致性/1118单机精度测试/02-quality-aligned-single-round/quality-comparison.json>
[bench]: <D:/需求/训推一致性/Geo3K在线RL日志/20261117-严格复跑/preflight/performance/kda-grouped-results.json>
[native3]: <D:/需求/训推一致性/Geo3K在线RL日志/20261117-严格复跑/04-native-three-steps/run-summary.json>
[bi-add]: <https://github.com/RuiningWANG/sglang/blob/20261118_zero_mismatch/python/sglang/srt/hardware_backend/npu/batch_invariant_ops/npu_batch_invariant_ops.py#L55>
[recur-kernel]: <https://github.com/RuiningWANG/sglang/blob/20261118_zero_mismatch/python/sglang/kernels/ops/attention/fla/fused_sigmoid_gating_recurrent.py#L349>
[sg-gated]: <https://github.com/RuiningWANG/sglang/blob/20261118_zero_mismatch/python/sglang/kernels/ops/attention/fla/fused_norm_gate.py#L334>
[bi-logp]: <https://github.com/RuiningWANG/sglang/blob/20261118_zero_mismatch/python/sglang/srt/hardware_backend/npu/batch_invariant_ops/npu_batch_invariant_ops.py#L42>
[kda-prefill]: <https://github.com/RuiningWANG/sglang/blob/20261118_zero_mismatch/python/sglang/srt/layers/attention/linear/kda_backend.py#L868>
[kda-decode]: <https://github.com/RuiningWANG/sglang/blob/20261118_zero_mismatch/python/sglang/srt/layers/attention/linear/kda_backend.py#L571>
[serve-row]: <https://github.com/RuiningWANG/sglang/blob/20261118_zero_mismatch/python/sglang/srt/layers/linear.py#L1621>
[serve-moe]: <https://github.com/RuiningWANG/sglang/blob/20261118_zero_mismatch/python/sglang/srt/models/deepseek_v2.py#L1208>
[kdagraph]: <https://github.com/RuiningWANG/sglang/blob/20261118_zero_mismatch/python/sglang/srt/layers/attention/linear/kda_graph_conv.py#L7>
[prefill-logp]: <https://github.com/RuiningWANG/sglang/blob/20261118_zero_mismatch/python/sglang/srt/layers/logprob_processor.py#L459>
[grouped-prefill]: <https://github.com/RuiningWANG/sglang/blob/20261118_zero_mismatch/python/sglang/srt/layers/attention/linear/kda_grouped.py#L20>
[bi-register]: <https://github.com/RuiningWANG/sglang/blob/20261118_zero_mismatch/python/sglang/srt/batch_invariant_ops/batch_invariant_ops.py#L1016>
[bi-mean]: <https://github.com/RuiningWANG/sglang/blob/20261118_zero_mismatch/python/sglang/srt/hardware_backend/npu/batch_invariant_ops/npu_batch_invariant_ops.py#L16>
[npu-serving]: <https://github.com/RuiningWANG/sglang/blob/20261118_zero_mismatch/python/sglang/srt/model_executor/model_runner.py#L363>
[sg-final-mean]: <https://github.com/RuiningWANG/sglang/blob/20261118_zero_mismatch/python/sglang/kernels/ops/layernorm/mhc.py#L1766>
[vit-impl]: <https://github.com/RuiningWANG/slime/blob/20261118_zero_mismatch/slime_plugins/models/glm5_next/vision.py#L59>
[train-conv]: <https://github.com/RuiningWANG/slime/blob/20261118_zero_mismatch/slime_plugins/models/glm5_next/npu_backend.py#L208>
[train-conv-bwd]: <https://github.com/RuiningWANG/slime/blob/20261118_zero_mismatch/slime_plugins/models/glm5_next/ascendc_conv1d.py#L79>
[train-recur]: <https://github.com/RuiningWANG/slime/blob/20261118_zero_mismatch/slime_plugins/models/glm5_next/npu_backend.py#L250>
[train-gated]: <https://github.com/RuiningWANG/slime/blob/20261118_zero_mismatch/slime_plugins/models/glm5_next/npu_backend.py#L119>
[mla-norm]: <https://github.com/RuiningWANG/slime/blob/20261118_zero_mismatch/slime_plugins/models/glm5_next/attention.py#L42>
[swiglu]: <https://github.com/RuiningWANG/slime/blob/20261118_zero_mismatch/slime_plugins/models/glm5_next/ops.py#L35>
[moe-forward]: <https://github.com/RuiningWANG/slime/blob/bb69cbc779a558bc28cd8f24aac633082513e9bc/slime_plugins/models/glm5_next/moe_parity.py#L100>
[train-logp]: <https://github.com/RuiningWANG/slime/blob/20261118_zero_mismatch/slime/utils/ppo_utils.py#L512>
[train-proj]: <https://github.com/RuiningWANG/slime/blob/20261118_zero_mismatch/slime_plugins/models/glm5_next/projection_parity.py#L20>
[train-dense]: <https://github.com/RuiningWANG/slime/blob/20261118_zero_mismatch/slime_plugins/models/glm5_next/dense_projection.py#L10>
[paged-vjp]: <https://github.com/RuiningWANG/slime/blob/20261118_zero_mismatch/slime_plugins/models/glm5_next/ascendc_sparse_attention.py#L86>
[train-grouped]: <https://github.com/RuiningWANG/slime/blob/20261118_zero_mismatch/slime_plugins/models/glm5_next/npu_backend.py#L277>
[kda-bwd]: <https://github.com/RuiningWANG/slime/blob/20261118_zero_mismatch/slime_plugins/models/glm5_next/ascendc_kda.py#L247>
[npu-train]: <https://github.com/RuiningWANG/slime/blob/20261118_zero_mismatch/slime/utils/accelerator/npu.py#L56>
[gh-eval]: <https://github.com/RuiningWANG/slime/blob/20261118_zero_mismatch/slime/rollout/glm53_geo3k_eval.py#L10>
[gh-launch]: <https://github.com/RuiningWANG/slime-ascend/blob/20261118_zero_mismatch/lh_scripts/run_glm53_train_rollout_parity.sh#L34>
[gh-eval-launch]: <https://github.com/RuiningWANG/slime-ascend/blob/20261118_zero_mismatch/lh_scripts/run_glm53_train_rollout_parity.sh#L205>
[gh-compare]: <https://github.com/RuiningWANG/slime-ascend/blob/20261118_zero_mismatch/scripts/lib/glm53/compare_geo3k_quality.py#L34>
[git-sglang]: <https://github.com/RuiningWANG/sglang/tree/20261118_zero_mismatch>
[pr-sglang-2]: <https://github.com/RuiningWANG/sglang/pull/2>
[pr-sglang-3]: <https://github.com/RuiningWANG/sglang/pull/3>
[pr-sglang-4]: <https://github.com/RuiningWANG/sglang/pull/4>
[pr-sglang-5]: <https://github.com/RuiningWANG/sglang/pull/5>
[pr-sglang-6]: <https://github.com/RuiningWANG/sglang/pull/6>
[pr-sglang-7]: <https://github.com/RuiningWANG/sglang/pull/7>
[pr-sglang-8]: <https://github.com/RuiningWANG/sglang/pull/8>
[pr-sglang-9]: <https://github.com/RuiningWANG/sglang/pull/9>
[pr-sglang-10]: <https://github.com/RuiningWANG/sglang/pull/10>
[pr-sglang-11]: <https://github.com/RuiningWANG/sglang/pull/11>
[pr-sglang-12]: <https://github.com/RuiningWANG/sglang/pull/12>
[pr-sglang-13]: <https://github.com/RuiningWANG/sglang/pull/13>
[pr-sglang-14]: <https://github.com/RuiningWANG/sglang/pull/14>
[git-slime]: <https://github.com/RuiningWANG/slime/tree/20261118_zero_mismatch>
[pr-slime-2]: <https://github.com/RuiningWANG/slime/pull/2>
[pr-slime-3]: <https://github.com/RuiningWANG/slime/pull/3>
[pr-slime-4]: <https://github.com/RuiningWANG/slime/pull/4>
[pr-slime-5]: <https://github.com/RuiningWANG/slime/pull/5>
[pr-slime-6]: <https://github.com/RuiningWANG/slime/pull/6>
[pr-slime-7]: <https://github.com/RuiningWANG/slime/pull/7>
[pr-slime-8]: <https://github.com/RuiningWANG/slime/pull/8>
[pr-slime-9]: <https://github.com/RuiningWANG/slime/pull/9>
[pr-slime-10]: <https://github.com/RuiningWANG/slime/pull/10>
[pr-slime-11]: <https://github.com/RuiningWANG/slime/pull/11>
[pr-slime-12]: <https://github.com/RuiningWANG/slime/pull/12>
[pr-slime-13]: <https://github.com/RuiningWANG/slime/pull/13>
[pr-slime-14]: <https://github.com/RuiningWANG/slime/pull/14>
[pr-slime-15]: <https://github.com/RuiningWANG/slime/pull/15>
[pr-slime-16]: <https://github.com/RuiningWANG/slime/pull/16>
[pr-slime-17]: <https://github.com/RuiningWANG/slime/pull/17>
[pr-slime-18]: <https://github.com/RuiningWANG/slime/pull/18>
[git-slime-ascend]: <https://github.com/RuiningWANG/slime-ascend/tree/20261118_zero_mismatch>
[pr-slime-ascend-2]: <https://github.com/RuiningWANG/slime-ascend/pull/2>
[pr-slime-ascend-3]: <https://github.com/RuiningWANG/slime-ascend/pull/3>
[pr-slime-ascend-4]: <https://github.com/RuiningWANG/slime-ascend/pull/4>
[pr-slime-ascend-5]: <https://github.com/RuiningWANG/slime-ascend/pull/5>
[tune20]: <D:/需求/训推一致性/Geo3K在线RL日志/20261120-固定负载调优/全层16专家固定负载RL单步调优报告.md>
[tune-online]: <D:/需求/训推一致性/Geo3K在线RL日志/20261120-固定负载调优/candidate-scoped/scoped-online-gate/verified-run.json>
[tune-accuracy]: <D:/需求/训推一致性/Geo3K在线RL日志/20261120-固定负载调优/accuracy-verified.json>
[tune-diff]: <D:/需求/训推一致性/Geo3K在线RL日志/20261120-固定负载调优/production-changes.diff>
[tune-matrix]: <D:/需求/训推一致性/Geo3K在线RL日志/20261120-固定负载调优/matrix-verified.json>
[tune-trial]: <D:/需求/训推一致性/Geo3K在线RL日志/20261120-固定负载调优/scoped-performance.json>
[tune-shape]: <D:/需求/训推一致性/Geo3K在线RL日志/20261120-固定负载调优/serving-shape-guard.json>
[tune-integrity]: <D:/需求/训推一致性/Geo3K在线RL日志/20261120-固定负载调优/post-tuning-integrity.json>
[tune-micro]: <D:/需求/训推一致性/Geo3K在线RL日志/20261120-固定负载调优/operator-checks.json>
[tune-log-native]: <D:/需求/训推一致性/Geo3K在线RL日志/20261120-固定负载调优/c2-fixed/native-fixed-a/jobs/20261120_112601_rack09os4_sCxORm/ray-driver.log:9175>
[tune-log-c2]: <D:/需求/训推一致性/Geo3K在线RL日志/20261120-固定负载调优/c2-fixed/c2-fixed-a-retry1/jobs/20261120_104707_rack09os4_poQGFq/ray-driver.log:9284>
[tune-log-tuned]: <D:/需求/训推一致性/Geo3K在线RL日志/20261120-固定负载调优/candidate-scoped/scoped-fixed/jobs/20261120_123241_rack09os4_0ITbpS/ray-driver.log:9324>
[tune-log-flags]: <D:/需求/训推一致性/Geo3K在线RL日志/20261120-固定负载调优/candidate-scoped/scoped-fixed/jobs/20261120_123241_rack09os4_0ITbpS/ray-driver.log:1640>
[c2-three]: <D:/需求/训推一致性/1118修改前后性能/04-aligned-three-steps/run-summary.json>
[infer-pair18]: <D:/需求/训推一致性/Geo3K在线RL日志/20261117-严格复跑/preflight/performance/inference-matrix-results.json:30>
[gate100]: <D:/需求/训推一致性/100步日志/long-run-gate.json>
[tune-sum-kernel]: <https://github.com/RuiningWANG/sglang/blob/1426f4d1cfb2359512686038fbcd67796eb03fe6/python/sglang/srt/hardware_backend/npu/glm53_ordered_reduce.py#L9>
[tune-sum-guard]: <https://github.com/RuiningWANG/sglang/blob/1426f4d1cfb2359512686038fbcd67796eb03fe6/python/sglang/srt/hardware_backend/npu/glm53_parity.py#L32>
[tune-kda-tile]: <https://github.com/RuiningWANG/sglang/blob/0817393b9423ec38d0a7be4f34ca100c24a73e61/python/sglang/kernels/ops/attention/fla/fused_sigmoid_gating_recurrent.py#L381>
[tune-kda-train]: <https://github.com/RuiningWANG/slime/blob/c11024e9b0d27a27d05b28f9326baae664ba1c3b/slime_plugins/models/glm5_next/npu_backend.py#L263>
[tune-moe-source]: <https://github.com/RuiningWANG/slime/blob/bb69cbc779a558bc28cd8f24aac633082513e9bc/slime_plugins/models/glm5_next/moe_parity.py#L70>
[tune-launch-source]: <https://github.com/RuiningWANG/slime-ascend/blob/d170480dc66db529939a19f63d20a26732744eb0/lh_scripts/run_glm53_train_rollout_parity.sh#L19>
[tune-commit-sum]: <https://github.com/RuiningWANG/sglang/commit/1426f4d1cfb2359512686038fbcd67796eb03fe6>
[tune-commit-kda-sg]: <https://github.com/RuiningWANG/sglang/commit/0817393b9423ec38d0a7be4f34ca100c24a73e61>
[tune-commit-kda-slime]: <https://github.com/RuiningWANG/slime/commit/c11024e9b0d27a27d05b28f9326baae664ba1c3b>
[tune-commit-moe]: <https://github.com/RuiningWANG/slime/commit/bb69cbc779a558bc28cd8f24aac633082513e9bc>
[tune-commit-launch]: <https://github.com/RuiningWANG/slime-ascend/commit/d170480dc66db529939a19f63d20a26732744eb0>
[full-log0]: <多机真实模型/20261120/20261120_230000_full288_user_export_healthgrace/node21/launcher.log>
[full-log1]: <多机真实模型/20261120/20261121_010110_full288_user_export_trainaudit/node21/launcher.log>
[full-log2]: <多机真实模型/20261120/20261121_042017_full288_c2adapt_trainaudit/node21/launcher.log>
[full-log3]: <多机真实模型/20261120/20261121_054516_full288_c2adapt_layertrace/node21/launcher.log>
[report-full]: <多机真实模型/20261120/八机预检与验证计划.md>
[full-command]: <多机真实模型/20261120/20261121_054516_full288_c2adapt_layertrace/command.sh>
[full-trace]: <多机真实模型/20261120/20261121_054516_full288_c2adapt_layertrace/parity-data/layer-comparison.json>
[full-aud1]: <多机真实模型/20261120/20261121_010110_full288_user_export_trainaudit/parity-data/logprob-audit.json>
[full-aud2]: <多机真实模型/20261120/20261121_042017_full288_c2adapt_trainaudit/parity-data/logprob-audit.json>
[sim-comp]: <单机八机并发模拟/20261121/当前验证记录.md>
[sim-gate]: <单机八机并发模拟/20261121/gate-2-tuned-ep2-verification.json>
[moe-probe]: <单机八机并发模拟/20261121/first-moe-ep2-diagnosis.json>
[sim-state]: <单机八机并发模拟/20261123/node24/节点24长跑进展.md>
[sim-stop]: <单机八机并发模拟/20261123/node24/stop-and-reward-summary.json>
[sim-54]: <单机八机并发模拟/20261123/node24/previous-node22-54-round-verification.json>
[sim-script]: <单机八机并发模拟/20261123/node24/source-snapshot/run-glm53-single-node-eight-sim.sh>
[sim-source]: <单机八机并发模拟/20261123/node24/source-snapshot/c2-ep2-alignment/shared_training_moe.py>
[st-three]: <单机八机并发模拟/20261123/node24/三步非零梯度验证/final-state.json>
[audit-three]: <单机八机并发模拟/20261123/node24/三步非零梯度验证/verification.json>
[cmd-three]: <单机八机并发模拟/20261123/node24/三步非零梯度验证/command.sh>
[cfg-three]: <单机八机并发模拟/20261123/node24/三步非零梯度验证/config-receipt.json>
[hooks-three]: <单机八机并发模拟/20261123/node24/三步非零梯度验证/diagnostic_hooks.py>
[reward-three]: <单机八机并发模拟/20261123/node24/三步非零梯度验证/audit/diagnostic-rewards.jsonl>
[time-three]: <单机八机并发模拟/20261123/node24/三步非零梯度验证/阶段性能计时.json>
[sim-quality]: <单机八机并发模拟/20261123/node24/原生与一致性版小样本对照/Geo3K小样本精度与零奖励归因.md>
[sim-weights]: <单机八机并发模拟/20261123/node24/原生与一致性版小样本对照/prune-mapping-check.json>
[gh-ep2]: <https://github.com/RuiningWANG/slime/blob/2829aac970fbfd54566d45679b4b3798c49f42eb/slime_plugins/models/glm5_next/moe_parity.py#L99>
[gh-direct]: <https://github.com/RuiningWANG/slime/blob/2829aac970fbfd54566d45679b4b3798c49f42eb/slime/rollout/sglang_rollout.py#L178>
[gh-audit23]: <https://github.com/RuiningWANG/slime/blob/2829aac970fbfd54566d45679b4b3798c49f42eb/slime/observability/actor_logprob_audit.py#L31>
[gh-run23]: <https://github.com/RuiningWANG/slime-ascend/blob/a1835d922c8665084cc704493236f48175eab653/lh_scripts/run_glm53_single_node_ep2.sh#L116>
[gh-verify23]: <https://github.com/RuiningWANG/slime-ascend/blob/a1835d922c8665084cc704493236f48175eab653/scripts/lib/glm53/verify_sim_run.py#L47>
[gh-ep2-commit]: <https://github.com/RuiningWANG/slime/commit/9d9cfce3b005c91ea9241bee8fb9ac28a964b0a1>
[gh-audit-commit]: <https://github.com/RuiningWANG/slime/commit/2829aac970fbfd54566d45679b4b3798c49f42eb>
[gh-launch-commit]: <https://github.com/RuiningWANG/slime-ascend/commit/a1835d922c8665084cc704493236f48175eab653>
