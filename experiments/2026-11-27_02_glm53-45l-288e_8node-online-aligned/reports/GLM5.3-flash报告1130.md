# GLM‑5.3 Flash 训推一致性进展报告

2026 年 11 月 30 日版。面向在 Ascend 上使用 Megatron、Slime 和 SGLang 复现训推一致性的同事。本文沿用每日 GLM5.3‑flash 报告的路线、验收、改动、实施顺序和配置结构，汇总截至 11 月 27 日的正式验收及三仓发布状态。

**当前结论。** 新发布基线上的 45 层、288 路由专家 BF16 全量模型，在八机 64 卡上完成三步真实 Geo3K 在线 RL。三步框架 `logpdiff` 均为 **0**，384 条回复的 **464,535 个生成 token 的 FP32 logprob 逐位一致**，三步 loss 和梯度范数均非零。独立 Geo3K 评分原生版 **455/601**、一致性版 **454/601**，下降 **0.1664 个百分点**，通过下降不超过 1 个百分点的门槛。长跑累计 **3/150 步**，已保存 checkpoint 2，续跑尚未进入 Step 3。

## 一、验证路线与进展

| 时间与阶段 | 模型与资源 | 模型并行配置（训练 / 推理） | 主要定位或验证目标 | 实际进展 |
|---|---|---|---|---|
| 11 月 16 日 · 减层 | 前 4 层，保留 288 专家，BF16，2 张 NPU | **训练** TP1 / PP1 / CP1 / DP2 / EP2 / ETP1。<br>**推理** 1 个引擎 × 1 卡，TP1 / DP1 / EP1。 | 用短到长的合成文本隔离批次不变性、P/D 状态和评分路径 | 两档共 704 个有效回复 token 逐位一致。形成逐层和逐算子对账方法。 |
| 11 月 17–18 日 · 全层减专家 | 45 层、16 专家，BF16，单机 8 卡，推理 TP8 | **训练** TP1 / PP4 / CP1 / DP2 / EP2 / ETP1。<br>**推理短档** 1 个引擎 × 1 卡，TP1 / DP1 / EP1。<br>**推理长档** 1 个引擎 × 8 卡，TP8 / DP1 / EP1。 | 恢复完整层深、真实 Geo3K 图文、Graph 和 Radix，覆盖一次权重更新 | 两步 28,453 个有效回复 token 逐位一致。补齐 ViT、KDA 短卷积、稀疏注意力和 TP8 合并边界。 |
| 11 月 18–20 日 · 减专家版复验 | 延续 45 层、16 专家 TP8 配方 | **训练** TP1 / PP4 / CP1 / DP2 / EP2 / ETP1。<br>**推理** 1 个引擎 × 8 卡，TP8 / DP1 / EP1。 | 确认 KDA 跨请求合批和后续候选保持数值一致 | KDA 合批版两步覆盖 22,996 个有效回复 token，三路评分逐位一致。11 月 20 日调优版另通过两步在线数值回归。 |
| 11 月 21–23 日 · 八机定位与 Top32 缩比 | 八机全量实跑，另用单机 8 卡的 45 层、32 专家模型保留四引擎并发 | **八机训练** TP1 / PP4 / CP1 / DP16 / EP16 / ETP1。<br>**八机推理** 4 个引擎 × 16 卡，每引擎 TP16 / Attention DP16 / EP16。<br>**Top32 训练** TP1 / PP4 / CP1 / DP2 / EP2 / ETP1。<br>**Top32 推理** 4 个引擎 × 2 卡，每引擎 TP2 / Attention DP2 / EP2。 | 八机首个 MoE 层定位。在较少资源上复现专家分片和归约误差 | 八机定位运行 `logpdiff=0.02552878`。Top32 的 EP2 合并顺序修正后，三步非零梯度诊断覆盖 727,902 个回复 token，位差为 0。 |
| 11 月 24–25 日 · 双机真实 EP16 与旧基线八机 | 双机 16 卡保留完整 288 专家、单推理引擎和训练 EP16，训练 PP1 | **双机训练** TP1 / PP1 / CP1 / DP16 / EP16 / ETP1。<br>**双机推理** 1 个引擎 × 16 卡，TP16 / Attention DP16 / EP16。<br>**旧基线八机训练** TP1 / PP4 / CP1 / DP16 / EP16 / ETP1。<br>**旧基线八机推理** 4 个引擎 × 16 卡，每引擎 TP16 / Attention DP16 / EP16。 | 把缩比 EP2 的局部对账思路推进到目标 EP16，核对部分和与通信归约 | 双机冻结评分的 155,095 个生成 token 逐位一致。随后旧基线八机 PP4 在线三步 `logpdiff=0`。 |
| 11 月 26 日 · 新基线双机 | 发布版软件环境，全量 45 层、288 专家 BF16，双机 16 卡 | **训练** TP1 / PP1 / CP1 / DP16 / EP16 / ETP1。<br>**推理** 1 个引擎 × 16 卡，TP16 / Attention DP16 / EP16 / model DP1。 | 复核实际 Ascend 后端、视觉前向、router 精度，以及更新后的策略 | 冻结评分 1,024 个 token 归零。在线三步 113,952 个回复 token 逐位一致。优化器范围为 mHC 与 LM Head，前两步有非零梯度，第三步组内优势为 0。 |
| 11 月 27 日 · 新基线八机正式验证 | 全量 BF16，八机 64 卡，4 个 16 卡推理引擎，训练 PP4 / EP16 | **训练** TP1 / PP4 / CP1 / DP16 / EP16 / ETP1。<br>**推理** 4 个引擎 × 16 卡，每引擎 TP16 / Attention DP16 / EP16 / model DP1。 | 同时验收真实在线更新、严格零差、独立评分和完整检查点 | 三步严格零差，464,535 个生成 token 逐位一致，Geo3K 评分达标，checkpoint 2 结构核验通过。 |

推理并行度按单引擎填写，Attention DP 为引擎内的注意力数据并行，model DP 为模型副本数。训练表中的 DP 是 Megatron 数据并行度。

双机复现保留一个真实推理引擎和一个训练流水段内的 EP16 执行，包括跨机通信、专家归属及舍入顺序。双机的 PP1 冻结或在线结果用于隔离算术问题。实际四引擎调度、PP4 流水传输和全参数更新由最后的八机在线实验覆盖。

## 二、全层模型的数值验收

`logpdiff` 比较同一策略版本、同一生成 token 的训练重算 logprob 与 rollout logprob。框架指标对回复的有效位置取绝对差并按样本聚合。独立审计另外检查有效掩码、有限值、最大绝对差与 FP32 位模式。输入提示词提供上下文，下面的计数仅统计有效**回复** token。

| 步骤 | 参与生成的权重 | 回复数 | 有效回复 token | 框架 `logpdiff` | FP32 位差 token | `train/loss` | `train/grad_norm` |
|---|---|---:|---:|---:|---:|---:|---:|
| Step 0 | 初始权重 θ0 | 128 | 154,642 | 0 | 0 | 0.00038292 | 1,289.7285 |
| Step 1 | 第一次更新并同步后的 θ1 | 128 | 153,169 | 0 | 0 | −0.01937006 | 1,535.4114 |
| Step 2 | 第二次更新并同步后的 θ2 | 128 | 156,724 | 0 | 0 | −0.01304167 | 723.0771 |
| **合计** | **三个已评分的策略版本** | **384** | **464,535** | **三步均为 0** | **0** | — | — |

三步末尾都执行了实际优化器更新。第三次更新后的策略在 checkpoint 2 中保存，下一轮 rollout 才能验证该版本的训练与推理分数。

| 目标 | 状态 | 已有证据 |
|---|---|---|
| 全量模型八机三步严格一致 | 通过 | Step 0～2 原生指标为 0，逐 token 位差为 0。 |
| 初始权重独立推理质量 | 通过 | 601 条配对图文输入，原生 455 条正确，一致性版 454 条正确。 |
| 完整训练检查点 | 结构校验通过 | 模型、Adam、调度器、随机数状态和数据游标已保存。64 份数据分片通过检查。 |
| 原生恢复后持续训练 | 待验 | 续跑触及机时截止，停在初始化，累计 3/150。下一个应验收 Step 3。 |
| 参数化发布入口 | 代码已提交 | PR 固定了数学路径和运行参数入口，发布后参数化脚本的 NPU 复验待完成。 |

## 三、算子与计算结构修改

主表保留三个 PR 的 16 项改动，按实际修改目的标注。**BI**（Batch Invariance，批次不变性）关注同一请求在不同合批方式或批次形状下的数值一致。**PD**（Prefill/Decode 一致性）关注推理预填充重算与逐 token 解码在同一序列位置的输出或状态一致。**训推对齐**关注训练侧重算与推理侧前向或评分的一致。同一改动可以有多个目的。**组合验收**指该项随最终版本通过八机三步验证，单项定位结果仅在有受控探针的行注明。

| 修改项 | 原有实现 | 当前方案 | 修改侧 | 一致性类别 | 是否替换算子 |
|---|---|---|---|---|---|
| 01 **ViT 残差相加与 RMSNorm** | 训练用融合算子 `npu_add_rms_norm` 完成残差相加和归一化。 | 训练改用 `npu_add_rms_norm_batch_invariant` 封装，先显式相加，再调用 `npu_rms_norm`。 | 训练 · Slime | BI、训推对齐 | 是，复用推理已有 BI 封装 |
| 02 **ViT 注意力 FIA** | 训练的 BF16 注意力前向调用普通 `npu_fused_infer_attention_score`。 | 前向改用推理侧的 `npu_fused_infer_attention_score_batch_invariant`，反向沿用原有训练实现。 | 训练 · Slime | BI、训推对齐 | 是，普通 FIA 切到 BI FIA |
| 03 **ViT 旋转位置编码 RoPE** | 训练用自己的视觉 RoPE 实现生成旋转频率。 | 训练改用 SGLang 的 `RotaryEmbedding`，在 NPU 上生成 FP32 正余弦表，转为 BF16 后按图像二维坐标查表。 | 训练 · Slime | 训推对齐 | 复用推理实现，改查表路径 |
| 04 **KDA 短卷积、递推与门控归一化** | 训练对 Q/K/V 分别调用 `causal_conv1d_ascendc`，使用 `chunk_kda` 和 `FusedRMSNormGated`，推理 prefill 使用 `chunk_kda_fwd`。 | 训练前向改用 `causal_conv1d_fn_native` 和 `rms_norm_gated`，训练与推理 prefill/decode 共用 `TritonKDAKernel.decode()` 的 FP32 状态递推，训练反向沿用原生路径。 | 训练 + 推理 | PD、训推对齐 | 训练复用推理前向。推理统一 P/D 递推 |
| 05 **Indexer 投影与门控权重** | 训练和推理各自用 `nn.Linear`、`ReplicatedLinear` 或 `F.linear` 计算 Q/K、压缩门和 head 打分权重。 | 两端改用共享的 `project_rows()` 和 `npu_mm_batch_invariant`，head 打分权重统一按 FP32 投影、缩放后转 BF16。 | 训练 + 推理 | BI、训推对齐 | 是，两端共用 BI 矩阵乘 |
| 06 **分页稀疏注意力** | 训练以 `TND` 布局和 `sparse_mode=0` 调用 `npu_sparse_flash_attention`。 | 训练前向继续调用 `npu_sparse_flash_attention`，按样本将 KV 改排为推理使用的 `PA_BSND` 分页布局并传入页表，设置 `sparse_mode=3`、`attention_mode=2`。 | 训练 · Slime | 训推对齐 | 保留 SFA 算子名，切换到推理分页布局和参数 |
| 07 **K-pool 解码和 Radix 前缀缓存** | 推理 decode 用 `kpool_decode_update_and_maybe_write_cache()` 增量写入压缩键，Radix 按原流程处理状态快照和前缀插入。 | 推理改用 `kpool_write_tail_and_maybe_compress()`，用 `K+1` 槽先写本步 token 再压缩并按页表写入压缩键，Radix 用对齐后的递推生成快照，插入前核验实际快照长度是否对应完整压缩页。 | 推理 · SGLang | PD、训推对齐 | 部分改算子入口，同时修正缓存逻辑 |
| 08 **限幅 SwiGLU** | 训练和推理路由专家把 BF16 输入升到 FP32 做限幅和 `SiLU(gate) × up`，再转回 BF16，推理共享专家还可走 `npu_clipped_swiglu`。 | 两端统一在 BF16 张量上分别对 gate 和 up 限幅，拼接后调用融合 `npu_swiglu`。 | 训练 + 推理 | 训推对齐 | 是，统一 BF16 限幅与 `npu_swiglu` |
| 09 **EP16 路由与本地专家计算** | 训练用 Megatron 原生 `MoELayer` 做分发和合并，推理 runner 按全局专家数初始化路由。 | 训练的 `AlignedMoELayer` 前向复现推理路径，两端按每 rank 18 个本地专家执行 `npu_moe_init_routing`、`GroupedMatmul` 和 `npu_moe_finalize_routing`，反向走 Megatron 原生图。 | 训练 + 推理 | 训推对齐 | 训练复用推理算子，推理沿用路由算子并改参数 |
| 10 **MoE router 精度** | 推理先将激活和权重升为 FP32，再用 `F.linear` 计算路由 logits。 | 推理继续使用 `F.linear`，先取得 BF16 投影结果，再转 FP32 执行 sigmoid 和 TopK，与训练对齐前向的舍入位置一致。 | 推理 · SGLang | 训推对齐 | 保留 `F.linear`，对齐训练舍入 |
| 11 **共享专家 TP1 布局** | 一致性候选将共享专家的 gate、up 和 down 投影按中间维切成 TP16 分片，各卡计算部分输出后归并。 | 推理启用已有的共享专家 TP1 路径，各副本用完整的 gate、up 和 down 权重计算共享 MLP。 | 推理 · SGLang 配方 | 训推对齐配套（推理质量） | 沿用已有算子，切换投影布局 |
| 12 **共享专家合并与 EP16 跨 rank 归约** | 推理 FFN 边界用 `dp_reduce_scatter()` 或 `dp_reduce_scatterv()` 归约，中间版训练在汇总路由贡献后才加共享输出。 | 两端统一由组内 rank 0 先在 BF16 部分和中加入共享输出，再用 AllToAllV 交换，按源 rank 0 到 15 以 FP32 累加后转回 BF16。 | 训练 + 推理 | 训推对齐 | 改 BF16 相加位置并共用交换归约 |
| 13 **末层 mHC 多流均值** | 训练用原生 FP32 `mean` 收缩末层的多路隐藏状态。 | 两端用共享封装把流维移到末维并整理成连续内存，再调用 `npu_mean_batch_invariant` 对每个 token 的多路状态取均值。 | 训练接入，推理共享 BI 封装调整 | BI、训推对齐 | 是，共用 BI mean |
| 14 **选中 token 的 logprob** | 训练用原生词表 logprob 路径，推理采样和 prefill 重评分各自计算，其中 prefill 可走快速 `logsumexp`。 | 两端分别用自己的 logits 调用 `npu_log_softmax_batch_invariant` 并提取目标 token 分数，推理 prefill 重评分也使用这个入口。 | 训练 + 推理 | BI、PD、训推对齐 | 是，两端统一 BI log-softmax |
| 15 **确定性、服务就绪与运行配方** | 原生配方沿用默认确定性设置，服务同步主要判断模型 DP，训练重计算采用 `full / uniform / 1`。 | 一致版启用 NPU 确定性等级 3 和推理 BI 注册，将 Attention DP 纳入服务同步判断，并切换到 `full / block / 8` 重计算。 | 训练 + 推理 + 部署 | BI 配置、运行配套 | 配置和运行逻辑 |
| 16 **检查点、性能采集与发布入口** | 原生三步验证从初始权重启动，脚本关闭了周期和最终检查点保存。 | 长跑入口用 `torch_dist` 按 DP 分片保存完整训练状态，通过 `--start-rollout-id` 指定续跑位置，并配置分流水段采集和可参数化的部署入口。 | 训练 + 推理 + 部署 | 工程配套 | 保存、观测和部署逻辑 |

### 3.1 按模型结构归类

沿用四卡消融的六个模型模块和一项全局差额口径。编号对应上方主表。第七项用于归集跨模块改动与运行配套，性能统计中的差额还包含模块交互和运行波动。

| 模型结构或计时范围 | 对应改动 | 归类依据 | 修改类型 |
|---|---|---|---|
| 视觉编码器 ViT | 01 残差相加与 RMSNorm、02 FIA、03 二维 RoPE | 归入图像到视觉 embedding 的计算。ViT 内的注意力和残差随视觉模块计量。 | 01–02 算子替换、03 RoPE 实现复用与查表 |
| Attention | 04 KDA 短卷积、递推与门控归一化、05 Indexer 投影与门控权重、06 分页稀疏注意力、07 K-pool 与 Radix 前缀缓存 | 归入解码器主体的 KDA 和带 Indexer 的稀疏注意力，包含两种路径所用的缓存和状态。 | 04 前向路径统一、05 BI 矩阵乘、06 分页布局与参数、07 算子入口与缓存边界 |
| FFN / MoE | 08 限幅 SwiGLU、09 EP16 路由与本地专家计算、10 router 精度、11 共享专家 TP1、12 共享专家合并与 EP16 归约 | 覆盖前馈网络（FFN）的激活，以及混合专家（MoE）的路由、计算和合并。12 按 MoE 输出归约归入本组。 | 08 激活算子替换、09 本地专家分发、10 投影舍入、11 权重分片布局、12 通信归约与加法顺序 |
| mHC 与残差 | 13 末层 mHC 多流均值 | 多流超连接（mHC）的末层收缩生成 LM Head 的输入。 | 13 归约算子替换与内存布局 |
| LM Head | 四卡消融单项为推理 BF16 词表投影的 BI MatMul。主表记录八机最终保留 BF16 LM Head，未将投影列为独立改动。 | 从最后的 hidden state 到词表 logits。主表 13 是投影前的 mHC 收缩，14 是投影后的评分。 | 四卡消融中的词表投影 BI MatMul 替换 |
| 采样与 logprob | 14 选中 token 的 logprob | 覆盖 prefill 重评分、真实 rollout 返回分数和训练侧对选中 token 的重算。 | 14 评分算子替换与 prefill 路径统一 |
| 交互及未独立分配的全局改动 | 15 确定性、服务就绪与运行配方、16 检查点、性能采集与发布入口 | 两项均为跨模块或工程配套。消融报告中的全局差额是整组实测和模块单项增量之和的差值，未单独测量这两项各自的整步增量。 | 15 确定性与运行配置、16 检查点、采集和发布 |

### 3.2 按一致性目标归类

| 目标 | 对应改动 | 对齐的边界 | 修改类型 |
|---|---|---|---|
| BI | 01 残差相加与 RMSNorm、02 FIA、05 Indexer 投影、13 mHC 均值、14 log-softmax；15 提供推理 BI 注册和确定性配方 | 统一受批次形状影响的矩阵乘、归一化、注意力或归约路径。15 属于运行条件，消融中的 LM Head BI MatMul 见 3.1。 | BI 算子替换与复用、归约内存布局、BI 注册与确定性配置 |
| PD | 04 推理 KDA 递推与状态、07 K-pool 与 Radix 前缀缓存、14 推理 prefill 与 rollout 的评分 | 对同一请求历史，统一 prefill 与 decode 的递推、缓存边界和 token 评分。 | 递推与评分路径统一、缓存写入与快照边界 |
| 训推对齐 | 01–10、12–14；11 为推理质量配套 | 对齐两端的前向算子、精度与舍入、状态语义、专家布局和合并顺序。11 在推理侧启用完整共享专家，12 再让两端按同一位置合并共享输出。 | 前向算子替换与复用、精度与舍入、专家分片、通信归约与加法顺序 |
| 工程配套 | 15 的服务就绪、分页预算和训练重计算配置；16 检查点、采集和发布入口 | 支撑作业运行、续跑和观测。15 中的 BI 配置同时列在 BI 行。 | 启动与运行配置、检查点、采集和发布 |

### 3.3 按修改侧归类

| 修改侧 | 对应改动 | 实际修改范围 | 修改类型 |
|---|---|---|---|
| 仅训练侧 | 01 ViT 残差相加与 RMSNorm、02 ViT FIA、03 ViT RoPE、06 分页稀疏注意力 | Slime 的训练前向接入现有推理实现或布局。FIA 和分页稀疏注意力保留既有训练反向。 | BI 前向复用、RoPE 查表、SFA 分页布局与参数 |
| 仅推理侧 | 07 K-pool 与 Radix 前缀缓存、10 router 精度、11 共享专家 TP1 | SGLang 修改推理状态管理、路由投影舍入或共享专家布局。 | K-pool 算子入口与缓存边界、router 投影舍入、共享专家权重布局 |
| 训练与推理两侧 | 04 KDA、05 Indexer、08 限幅 SwiGLU、09 EP16 本地专家、12 共享专家合并与有序归约、13 末层 mHC 均值、14 token logprob | 两侧可以修改不同调用点。例如 04 的训练侧接入对齐前向，推理侧改 P/D 递推。13 的训练侧接入 BI mean，推理侧调整共享封装。 | 共同前向与评分路径、专家分发、跨 rank 有序归约 |
| 跨训练、推理与部署 | 15 确定性、服务就绪与运行配方、16 检查点、性能采集与发布入口 | 15 涉及两端运行开关与服务启动。16 的检查点由训练侧保存与恢复，采集与发布入口覆盖运行系统。 | 确定性与服务配置、检查点、采集和发布 |

## 四、实施顺序与关键取舍

1. **先固定等价输入与权重。** 固定 token、图像张量、序列边界、参与评分的有效位置和权重版本，分别比较训练重算、推理 prefill 重评分和真实 decode。先从短样本定位，再拉长到真实输入和回复上限。
2. **分别建立 BI、P/D 和训推验证。** BI 验证同一请求放入不同批次后是否逐位一致。P/D 验证相同历史经过分块 prefill 或逐步 decode 后，输出和缓存状态能否对齐。交叉验证再比较训练与推理。三类验证都用同一有效位置对账。
3. **找到第一处偏差再改算子。** 先比较层输入和层输出，再比较视觉 embedding、短卷积、KDA 状态、Indexer 选中项、路由权重及 FFN 归约。在 DP gather 和 scatter 边界按请求与 token 身份映射探针，避免将本地行号与全局缓冲行号直接比较。R3（路由回放）可用来隔离离散路由变化，最终在线验收关闭 R3。
4. **在较少机器上保留目标并行边界。** Top32 EP2 用于发现专家部分和的舍入问题。双机使用真实全量权重与 EP16，分别观察训练流水段和一个推理引擎。原生 BF16 归约、升 FP32 的 HCCL ReduceScatter、AllToAllV 后固定顺序累加的双机冻结样本平均差分别为 `0.0316585662`、`0.0069070889`、`0`。单独升精缩小了差异，有序合并补齐了跨路径的累加顺序。
5. **新基线逐项移植并核对实际调用。** 先确认 Ascend 子类、服务端页布局和依赖是否真的命中。双机在线发现后两步非零时，受检权重指纹一致，关闭 chunked prefill 后仍复现。最终固定图像与权重、单独更换视觉 RoPE 表，使三个异常图像视觉输出逐位一致，再回到在线三步。
6. **分别验收质量和在线一致性。** 一致性候选共享专家从 TP16 分片改为 TP1 后，独立质量先达标。接入训练时还要把共享专家加法移动到推理实际执行的位置。最终八机使用原始拓扑、真实生成和非零梯度更新，同时验收数值与质量。

## 五、使用 PP 分层冻结前向

### 5.1 为什么选双机

八机机时有限。减专家实验能先验证数值对齐的方法，也能用 Top32 的 EP2 复现专家部分和的舍入问题。全量模型的目标配置是 EP16，288 个路由专家分到 16 个 rank，每 rank 持有 18 个完整专家，归约同时涉及 16 份局部贡献。要保留这个分片和跨主机通信，在每机 8 卡的条件下至少需要 **双机 16 卡**。双机同时满足一个完整 SGLang 引擎和一个训练流水段的并行宽度，可以用同一批卡分阶段验证两侧的前向。

| 并行维度 | 八机目标配置 | 双机实跑配置 |
|---|---|---|
| 模型与权重 | 45 层、288 路由专家，原始 BF16 权重 | 保留相同模型和全部权重 |
| SGLang 推理 | 4 个跨双机引擎，每个引擎 16 卡 | 保留一个完整的跨双机 16 卡引擎。每引擎 TP16 / Attention DP16 / EP16，Attention TP1 |
| Megatron 训练 | TP1 / PP4 / CP1 / DP16 / EP16 / ETP1，4 个流水段各占 16 卡 | TP1 / PP1 / CP1 / DP16 / EP16 / ETP1。同一组 16 卡按原顺序执行 45 层，每层保留真实 EP16 的专家分片与通信 |
| 八机需要补验的部分 | PP4 段间激活传输、微批次流水调度、四个引擎同时运行、全参数更新 | 双机覆盖全层前向、单引擎实际执行和跨机 EP16 归约。段间调度与全参数更新由后续八机在线验收覆盖 |

### 5.2 如何按目标 PP 边界做冻结对账

八机 PP4 将 45 个解码层划成 `12 / 11 / 11 / 11`。按层号从 1 起算，对账边界为 **第 12、23、34、45 层的输出**。双机实际采用 **PP1 全层执行**。这里的 PP 分层用于沿着目标拓扑规划比较点，出现偏差时逐段缩小范围，物理流水段仍按双机的 PP1 配置运行。

1. **冻结一份真实推理轨迹。** 单个 16 卡 SGLang 引擎使用固定权重生成 Geo3K 回复，记录提示词、图像、实际生成 token、位置及有效回复掩码。训练评分使用同版本权重和同一串 token，独立重算 logprob。冻结阶段只做前向对账，优化器更新放在后续在线验证。
2. **把 PP4 段边界映射到双机的同名层。** 如果最终 logprob 不一致，先核对视觉 embedding，再按第 12、23、34、45 层划定比较区间。发现某段入口一致、出口出现位差，就在该段内依次比较 KDA 状态、Indexer、MoE 路由和专家局部贡献。比较激活时按请求、逻辑 token 位置和全局层号对齐。MoE 跨 DP gather/scatter 时还要核对行的所属请求。
3. **用真实 EP16 验证归约规则。** 两端保持每 rank 的 18 专家布局，对账 BF16 局部贡献、共享专家的相加位置、跨 rank 交换和 FP32 累加顺序，再回到整段和全层评分。旧基线双机冻结实验使用 R3 隔离路由选择，最终 128 条回复、155,095 个生成 token 逐位一致。新基线双机冻结验证关闭 R3，32 条回复、1,024 个生成 token 逐位一致。
4. **过冻结门槛后回到实际拓扑验收。** 新基线双机再做三步在线检查，覆盖实际生成、限定参数更新与同步。最后恢复八机 PP4、四个推理引擎和全参数更新，复核每步 `logpdiff` 与独立逐 token 位差。八机结果见第二节。

## 六、八机最终配置

| 项目 | 实际运行配置 |
|---|---|
| 模型 | GLM‑5.3 Flash，45 层，288 个路由专家，BF16 全量权重。原始 mHC 的 FP32 标量保持原 dtype。 |
| 训练拓扑 | 8 机 × 8 卡，TP1 / PP4 / CP1 / DP16 / EP16 / ETP1，层划分 `12/11/11/11`。TP、PP、CP、DP、EP、ETP 分别表示张量、流水线、上下文、数据、专家和专家内部张量并行。 |
| 推理拓扑 | 4 个 SGLang 引擎，每个跨两机用 16 卡。引擎 TP16、Attention DP16、EP16、model DP1。每条 Attention DP lane 的 Attention TP 为 1，启用 DP LM Head 与视觉编码 DP。 |
| MoE 推理路径 | `moe_a2a_backend=none`，GLM FFN 边界 `rs+rsv`，完整共享专家 TP1，BF16 LM Head。修正路径在 FFN 边界以 AllToAllV 和固定顺序 FP32 累加实现最终归约。 |
| 数据与长度 | Geo3K 图文。每步 16 道题各采样 8 次，共 128 条回复。GBS128、micro batch 1。提示词上限 2,048，回复上限 2,048，上下文上限 4,096。 |
| 采样与一致性开关 | temperature 1、top-p 1。NPU 确定性等级 3、SGLang 确定性推理开启、R3 关闭、`--use-rollout-logprobs` 开启、`check_weight_update_equal=False`。 |
| Prefill、Graph 与缓存 | Prefill eager，chunked prefill 总预算 `8192 / 16 = 512` 每 lane。page=512、Mamba track interval=512。Radix 使用 `extra_buffer`，FP32 SSM、BF16 KV。decode 保留 NPU Graph，实跑捕获档位为 1、2、4。 |
| 训练优化器与重计算 | Adam `lr=1e-6`、weight decay 0.1、β 0.9/0.98，CPU offload。原生反向，`full/block8` 重计算。token 预算 4096，pad 128，logprob chunk 256。 |
| 软件环境 | 发布版 Conda/CANN，Python 3.12.15、Torch 2.10、torch_npu 2.10.post7、Triton 3.5、Transformers 5.19、Ray 2.49.2、CANN 9.2。 |

## 七、Geo3K 独立质量验收

| 版本 | 正确数 / 总数 | 评分 | 验收结论 |
|---|---:|---:|---|
| 原生全量 BF16 | 455/601 | 75.7072% | 质量基线 |
| 一致性候选，启用共享专家 TP1 前 | 447/601 | 74.3760% | 下降 1.3311 个百分点，未通过 |
| 最终一致性版，完整共享专家 TP1 | 454/601 | 75.5408% | **下降 0.1664 个百分点，通过** |

评分对照使用相同 601 条输入，核对了题目、图像指纹和标签，沿用同一评分器。质量验收针对初始策略 θ0。训练更新后的策略一致性由第二节的逐 token 结果覆盖。

## 八、KDA Decode 性能优化方案与实测

12 月 1 日完成两轮代码迭代。先把独立请求槽的短卷积和递推合批派发，再把四点卷积输入改成按通道连续写入。第一轮相对优化前一致版节省 **14.143 秒/步（36.91%）**，第二轮相对跨槽版再节省 **1.875 秒/步（7.89%）**。最终候选为 SGLang 提交 `f3c0ec271`，采用四层、288 路由专家 BF16 模型和四张 Ascend 950DT 验证。 [SGLang PR #16](https://github.com/RuiningWANG/sglang/pull/16)

### 8.1 优化参考与选型依据

- **Kimi K3.1 的 KDA CF‑BI v7（固定分块的批次不变性设计）。** 借鉴其维持单序列状态和计算顺序、并行处理彼此独立工作单元的思路。本轮应用在 decode，每条请求每次推进一个 token，由各自状态槽续接。Prefill 的 64-token 分块算法和训练合批属于独立方案。 [Kimi KDA CF‑BI 设计][kimi-cfbi]
- **CANNBot 性能优化 Skill。** 固定知识库提交 `1b0928fd739485e9544002d89ae83aa239146a8c`，以 `--platform 950` 检索。融合与中间值存放知识卡用于识别 BF16 舍入边界，分块策略知识卡用于筛选通道块、连续写入和递推值维切分。候选依次通过设备位模式、算子耗时和整步对照验证。 [CANNBot 固定版性能流程](https://gitcode.com/cann/cannbot-knowledge/blob/1b0928fd739485e9544002d89ae83aa239146a8c/.agents/skills/knowledge-query/modes/performance-optimization/MODE.md)

### 8.2 两轮迭代过程

| 阶段 | 操作与关键取舍 | 实测或决策 |
|---|---|---|
| 第 1 轮：合并独立请求槽 | 原一致版逐请求发起短卷积和递推。按槽合并设备调用，每个槽独立读取、移位并写回自己的卷积历史和 FP32 递推状态。 | 一组固定负载对照，每版独立启动一次、跑 4 步、取 3 个热步。跨槽版 4 步 `logpdiff=0`，另做一次 3 步非零梯度更新诊断，三步均为 0。 |
| 第 2 轮：定位剩余热点 | 核对共享专家与 profiler 配置后，采集一套双卡引擎的真实热步。每个 rank 覆盖 4 次四槽 decode、每次经过 3 层 KDA。 | 两个 rank 的历史读写及打包分别约 **140.8、154.5 µs/次**，约占该窗口内打包、卷积、SiLU 和递推四核累计时长的 **44%**。优先处理短卷积输入打包。 |
| 第 2 轮：筛掉改变数值或覆盖面不足的候选 | 分别试验只改通道分块、融合历史读写和卷积、进一步融合 SiLU，以及改变 FP32 递推的值维切分。 | 仅改分块的候选四槽变快、双槽变慢。融合初筛四槽节省约 151–153 µs，但扩大到真实模型权重后出现位差，修正正负零后最好的融合候选仍有 2 个非正负零位差。递推值维切分 64 的四槽略快，单槽、双槽和全补齐变慢，最终保留切分 32。 |
| 第 2 轮：验证连续写入并提交 | 保持既有分组卷积和 SiLU，改动卷积输入的存储布局。逐位校验通过后，按正反次序各做一组跨槽版与连续写入版的整步对照，再将同批最终版数据用于与原生版的交错对照。 | 相对跨槽版的两组对照分别节省 **3.568 秒**和 **0.183 秒**，最终采用连续写入。定向回归覆盖槽位换序、真实槽 0、重复负槽、全补齐、连续 decode、前缀续接及 NPU Graph 重放。 |

### 8.3 最终改动与逐项优化效果

| 改动点 | 实现方式 | 优化效果 |
|---|---|---|
| SGLang 短卷积跨请求槽合批 | 将每个请求逐次执行的历史读取、三步历史移位和四点输入打包合为一次 Triton 派发。每行读取自己的状态槽，负值填充槽跳过写回，随后在 BF16 路径执行分组卷积和 SiLU。 | 初轮同一单卡四槽探针中，短卷积整段调用 **1.3870 → 0.2367 ms（−82.93%）**。该计时包含主机发起开销。 [短卷积实现](https://github.com/RuiningWANG/sglang/blob/f3c0ec271749418b9307a2295a4769508856a358/python/sglang/srt/layers/attention/linear/kda_slot_conv.py#L39) |
| SGLang FP32 递推跨请求槽合批 | 多个独立槽一次进入 `TritonKDAKernel.decode()`，通过序列偏移和缓存槽索引定位各自的更新。保持每槽的门控、归约次序和 FP32 状态语义。 | 同一单卡四槽探针中，递推整段调用 **0.4982 → 0.1182 ms（−76.27%）**。短卷积和递推合批共同带来的整步收益见 8.4。 [递推批量调用](https://github.com/RuiningWANG/sglang/blob/f3c0ec271749418b9307a2295a4769508856a358/python/sglang/srt/layers/attention/linear/kda_backend.py#L1067) |
| SGLang 四点输入连续写入 | Ascend 950 上，输入为 24,576 通道且有 2 或 4 个槽时，每 512 个通道一块，把每通道的三个 BF16 历史值和当前值按顺序交织后连续写入。单槽走原打包路径。卷积与 SiLU 的调用方式和舍入边界保持一致。 | 四槽设备计时中，打包核 **138.459 → 5.212 µs（−96.2%）**，卷积范围合计 **221.894 → 88.920 µs（−59.9%）**。最终版分组卷积约 **78.219 µs**，占该范围 **88.0%**。 [连续写入实现](https://github.com/RuiningWANG/sglang/blob/f3c0ec271749418b9307a2295a4769508856a358/python/sglang/srt/layers/attention/linear/kda_slot_conv.py#L10) |
| 适配 eager / Graph 与四卡 EP2 | Graph 偏移覆盖当前槽数时复用捕获缓冲，更大的 eager batch 生成覆盖全部行的设备偏移。标准专家布局支持 TP、Attention DP、EP 同为 2 或 16，四卡 EP2 复用有序归约语义。 | 覆盖图重放、超捕获规格的 eager batch 和 EP2/EP16 专家布局。适配项单独通过回归，暂无独立耗时收益数据。 [偏移选择](https://github.com/RuiningWANG/sglang/blob/f3c0ec271749418b9307a2295a4769508856a358/python/sglang/srt/layers/attention/linear/kda_backend.py#L989) · [专家布局](https://github.com/RuiningWANG/sglang/blob/f3c0ec271749418b9307a2295a4769508856a358/python/sglang/srt/zero_mismatch/moe_layout.py#L7) |

微基准报告整段调用时间，第二轮逐核数据报告设备 kernel 时间。两种口径分别列示。原生融合短卷积范围为 **14.547 µs**，最终一致版为 **88.920 µs**，这个差距仍集中在分组卷积。

### 8.4 固定负载整步效果与验收范围

四卡实验使用同一四层 BF16 全专家权重、Geo3K 输入与种子，每步固定 32 条回复、每条 512 token。训练为 PP2 / DP2 / EP2，推理为两套 TP2 / Attention DP2 / EP2 引擎。两版均开启 rollout logprob。原生关闭确定性等级 3，一致版开启。整步时间取无 profiler 的 `perf/step_time`，按各次实验的热步口径计算。

| 性能对照 | 比较双方 | RL 热步均值 | 变化 |
|---|---|---:|---:|
| 第 1 轮，跨槽收益 | 优化前一致版 → 跨槽版，各 1 次启动，每次取第 1–3 步 | 38.313 → 24.170 秒 | **−14.143 秒（−36.91%）**。Rollout 从 24.710 降到 8.132 秒（−67.09%）。 |
| 第 2 轮，连续写入增量 | 跨槽版 → 最终一致版，正反顺序 2 组，每版共 6 个热步 | 23.759 → 21.884 秒 | **−1.875 秒（−7.89%）**。两组均节省整步时间。 |
| 原生交错对照 | 原生 → 最终一致版，正反顺序 2 组，每版共 6 个热步 | 22.507 → 21.884 秒 | **−0.623 秒（−2.77%）**。两组配对差值分别为 −3.923 秒和 +2.677 秒。 |
| 原生预热复测 | 原生 → 最终一致版，各启动 1 次，预热 2 步、取第 2–4 步 | 21.288 → 23.730 秒 | **+2.442 秒（+11.47%）**。三个计时步均增加。 |

两轮增量优化使用各自的同批对照，百分比按当轮基线计算。原生对照对测试顺序和热步范围敏感，目前的实测支持两轮相对优化前一致版的增量收益。

最终版两次交错启动的 **8 个 Geo3K RL 步**、独立的 **3 个非零梯度诊断步**、预热复测的 **5 个 RL 步**均保持 `logpdiff=0`。性能实验的四层 Geo3K 样本奖励均为 0。任务准确率使用第七章的八机全量独立评分口径。PR #16 的性能改动在 SGLang decode，Slime 训练与 prefill 沿用 11 月 27 日一致性路径。本章收益对应四卡四层，八机全量配置下的整步收益待复验。 [源码与测试差异](https://github.com/RuiningWANG/sglang/pull/16/files)

## 九、复现入口与原始证据

| 用途 | 入口或归档 |
|---|---|
| 八机最终三步 | `20261127_align8_sharedtp1_fastio_first3_02`，服务器工作区 `/mnt/share/w00876333/glm5.3/full_laryer_zero_mismatch_1126`。 |
| 逐 token 独立审计 | `verification/strict-token-comparison.json`。 |
| Geo3K 自然生成质量 | `20261127_eval_aligned_sharedtp1_01`。 |
| 完整检查点与续跑 | `checkpoint2-structural-verification.json`。下一次核验目标为原生加载 checkpoint 2，并观察 Step 3 的实际输出。 |

## 十、改动详解与真实源码调用

### 10.1 仓库基线及代码入口

| 代码仓 | 基线 `20261127_zero_mismatch` | 对齐提交 | 代码差异 |
|---|---|---|---|
| Slime | `a772cc9` | `a372254` | [训练前向与评分 PR #19][pr-slime] |
| SGLang | `7a36e40` | `9d5900d` | [推理路径 PR #15][pr-sg] |
| slime-ascend | `cd5f8b2` | `279c29b` | [八机集成 PR #6][pr-asc] |

训练从 `--spec slime_plugins.models.glm5_next.model get_glm5_next_model_provider` 加载同仓库的 GLM 模型插件。`get_glm5_next_spec()` 根据层编号接入 KDA、稀疏注意力或 MoE。`glm5_next/zero_mismatch/` 是本次新增的模型子包，原有 `attention.py`、`moe_chunking.py`、`glm5_next.py` 直接导入其中的实现。`slime-ascend` 的 `glm53_zero_mismatch` 包读取 `GLM53_ZERO_MISMATCH=1` 并在启用时设置、校验确定性等级 3。三仓链接固定到提交，实验结果对应发布前的八机实跑。 [Slime 通用加载][sl-provider] · [GLM 模型入口][sl-model] · [层规格与 MoE 接入][sl-layer-spec] · [跨仓运行开关][asc-switch]

### 10.2 ViT 残差、注意力与二维 RoPE

- **残差 RMSNorm。** `Glm5NextVisionBlock` 原先调用融合的 `npu_add_rms_norm`。启用开关后走 SGLang 已有的 BI 封装，先显式计算 `r = hidden_states + attention`，再用 `r` 做 `npu_rms_norm`。残差和归一化结果分别供下一条分支使用。 [训练调用][sl-vision-norm] · [BI 封装][sg-bi-rms]
- **FIA。** `_VisionFIA.forward()` 在开启开关且 Q 为 BF16 时，把注意力评分入口换成 SGLang 的 `npu_fused_infer_attention_score_batch_invariant`。使用训练自己的 Q/K/V，保留类中已有的显式 backward。 [训练 FIA 与反向][sl-vision-fia]
- **RoPE。** `Glm5NextVisionRotaryEmbedding.forward()` 在 BF16 NPU 复用 SGLang `RotaryEmbedding`。先在目标 NPU 构造 FP32 正余弦表，再存为 BF16。以图像二维 `position_ids` 查表并按视觉布局重组频率。缓存是非持久 buffer，设备或 dtype 变化时清空重建。双机探针保持图像与权重固定，仅改表就消除了异常图像的视觉输出差。 [训练 RoPE][sl-vision-rope] · [原推理视觉路径][sg-vision] · [SGLang RotaryEmbedding][sg-rope]

### 10.3 KDA 短卷积、递推、门控 RMSNorm

**短卷积。** 原训练 `KimiDeltaAttention.forward()` 分别投影 Q/K/V，各走一次 `ShortConvolution`。NPU BF16 进入 `causal_conv1d_ascendc`。新分支 `project_and_convolve()` 保留三个投影及权重。用 `B` 表示 batch、`T` 表示总 token、`C=H×D` 表示单路通道、`W` 表示卷积窗口。三个 `[B,T,C]` 沿通道拼为 `[B,T,3C]`，三份 `[C,1,W]` 权重压维后拼为 `[3C,W]`。按 packed 边界切出每条样本 `[B,L,3C]`，转成 `[B,3C,L]` 调用 SGLang NPU 短卷积，再转回、沿时间拼接并拆成 Q/K/V 各 `[B,T,H,D]`。卷积逐通道独立，切开样本确保各自的因果历史。 [原始训练调用][sl-old-attn] · [原始 AscendC 短卷积][sl-old-conv] · [最终训练入口][sl-new-attn] · [张量拼接与卷积][sl-kda-input]

**递推和 P/D。** SGLang 原生 Ascend prefill 先调用 `torch.ops.npu.causal_conv1d`，在核外处理门控与 Q/K 归一化，再通过 `extend()` 调 `chunk_kda_fwd(chunk_size=64)`。最终版在零差开关开启、BF16、配置了 `lower_bound` 且为普通非投机 prefill 时进入父类对齐分支。短卷积使用 `causal_conv1d_fn_npu` 的打包输入，`_zero_mismatch_prefill()` 逐请求把 Q/K/V、原始 `a`、原始 `b`、FP32 请求槽交给 `TritonKDAKernel.decode()`。 [原生 Ascend prefill][sg-old-prefill] · [原生分块 KDA][sg-old-chunk] · [最终 Ascend 入口][sg-p-guard] · [最终短卷积][sg-p-conv] · [逐请求 prefill][sg-p-recur]

`decode()` 的 `query_start_loc` 决定本次递推长度。传 `[0,L]` 时设备核循环处理 L 个 token，普通 decode 传 `[0,1]`。内核对 Q/K 做 L2 归一化，用遗忘门 `exp(g_t)` 衰减上一状态，用当前 K 读出 V 的预测值，再按 `beta_t` 加权预测残差做外积更新，最后用 Q 读取更新后的状态。实际状态池按 `[slot,H_V,D_V,D_K]` 存储。训练通过 `shared_kda()` 为独立样本清零临时 FP32 槽。推理用对应请求的在线槽续接，同一条请求的第二个 512-token prefill 块读取第一块写回的状态。训练有梯度时另走原生 `chunk_kda`，由 `ServingValue` 将梯度送到原生计算图。 [训练递推与反向接入][sl-kda-recur] · [SGLang decode 包装器][sg-decode] · [门控与递推算术][sg-recur] · [状态写回][sg-state] · [训练反向桥接][sl-autograd]

内核通过以下参数关联序列与状态。摘自 `TritonKDAKernel.decode()` 转发给融合递推内核的调用。 [递推参数原码][sg-decode]

```python
initial_state_source=ssm_states,
initial_state_indices=cache_indices,
cu_seqlens=query_start_loc,
```

这里有三个独立的分块概念。512 属于 serving prefill 调度，64 属于原生 serving `chunk_kda_fwd` 的内部 token 分块，训练原生 AscendC 的 `64→4` 属于 head 维分块。历史 CF‑BI v7 实验则是跨独立请求合批，改变调用组织。 [训练原生 head 分块前向][sl-kda-head-fwd] · [训练原生 head 分块反向][sl-kda-head-bwd] · [CF‑BI v7 设计][kimi-cfbi] · [历史推理合批 PR][pr-sg-kda] · [历史训练合批 PR][pr-sl-kda]

**门控 RMSNorm 改了哪一侧。** 主要改动在 Slime 训练侧的调用和梯度桥接。SGLang 推理侧沿用原有的模型调用入口，共用的 Triton 实现增加了 Ascend 启动保护。

| 位置 | 修改前 | 修改后 |
|---|---|---|
| 训练侧 Slime | `KimiDeltaAttention` 使用本仓的 `FusedRMSNormGated`。其自定义 autograd 前向已经调用 SGLang 的低层 `layer_norm_gated_fwd()`，传入 `out_dtype=x.dtype` 分配独立输出，并保存原始输入供反向使用。 | 在 NPU 且 `zero_mismatch_enabled()` 为真时，`self.o_norm` 改用本仓新增的 `SharedGatedNorm`。该类继承原训练类，保留权重和 `eps`，在 `torch.no_grad()` 中调用 SGLang 的高层 `rms_norm_gated(..., activation="sigmoid")`，使训练前向经过与推理相同的入口。需要梯度时，另用父类建立原生计算图。 [训练分支选择][sl-kda-norm-select] · [新增适配类][sl-kda-norm] · [原生训练前后向][sl-old-norm] |
| 推理侧 SGLang 模型 | `self.o_norm` 使用 SGLang 自身的 `FusedRMSNormGated`，通过 `rms_norm_gated()` 调用 Triton 实现。 | 模型侧仍由 KDA 递推输出和 `norm_gate` 调用原有 `self.o_norm`，随后执行输出投影。 [推理模型调用][sg-norm-model] · [SGLang 门控 RMSNorm 入口][sg-norm-wrapper] |
| SGLang 共享 Triton 实现 | 归一化前向的 PDL 检查只判断架构支持。 | PDL（Programmatic Dependent Launch，CUDA 的程序化依赖启动）检查加入 `x.device.type != "npu"`，因此 Ascend 走常规 Triton 启动分支。训练复用该实现时也经过同一保护。 [输出缓冲与 PDL 条件][sg-norm-buffer] |

**归一化公式与三个门控量。** 设 `h_t` 为第 `t` 个 token 的某个注意力头在 KDA 递推后的输出，`D` 为头维，`w` 为 RMSNorm 权重，`z_t` 为该头的输出门。内核沿头维用 FP32 计算均方与缩放，乘权重和 `sigmoid(z_t)`，将结果写回输出 dtype（本次为 BF16）。各头结果再拼接送入 `o_proj`。 [训练门控与输出投影][sl-new-attn] · [SGLang 门控归一化实现][sg-norm-wrapper]

$$
y_{t,i}
= w_i\,\frac{h_{t,i}}{\sqrt{\frac{1}{D}\sum_{j=1}^{D}h_{t,j}^{2}+\varepsilon}}\,\sigma(z_{t,i})
$$

| 门控量 | 代码来源 | 作用位置 |
|---|---|---|
| 输出门 `z_t`（`norm_gate`） | `g_b_proj(g_a_proj(x))`，按头整理 | 用 `sigmoid(z_t)` 逐元素调节归一化后的 KDA 输出。此时 SSM 状态更新已完成。 |
| 遗忘门 `g_t` | `f_b_proj(f_a_proj(x))` 的投影经递推内核的门控变换 | 以 `exp(g_t)` 衰减上一 token 的 SSM 状态。 |
| 写入强度 `beta_t` | `b_proj(x)` 生成原始 logits，随后取 sigmoid | 在递推内部缩放当前 token 的预测残差，控制本次写入 SSM 状态的强度。 |

[训练侧三路投影][sl-kda-input] · [递推内核门控与状态更新][sg-recur]

**对齐前向与训练反向。** 这里的「对齐前向」指训练用自己的激活和参数，按与推理一致的实现和数值路径计算前向结果。KDA 的短卷积调用 SGLang NPU 短卷积，递推调用同一个 `TritonKDAKernel.decode()`，输出门控归一化调用同一个 `rms_norm_gated()`。短卷积的训练投影和权重、递推的训练样本边界，以及门控归一化的训练参数均由 Slime 提供。 [短卷积][sl-kda-input] · [递推][sl-kda-recur] · [门控归一化][sl-kda-norm]

需要梯度时，这三处都保留各自的原生训练路径。用 `ServingValue.apply(native, serving)` 返回对齐前向值，反向把上游梯度交给原生计算图。短卷积保留原训练卷积反向，递推保留原生 `chunk_kda` 反向，门控归一化由 Slime 的 `_GatedRMSNorm.backward()` 计算输入、门控和权重梯度。静态复核发现，SGLang 高层 `rms_norm_gated()` 默认让输出复用它收到的二维输入缓冲。训练适配先调用 serving，再执行父类前向。若该二维视图与原始输入共享存储，父类可能读到已归一化的数据。这里仍需使用相同原始输入独立比较三项梯度。八机在线 `logpdiff=0` 验证了前向评分。 [前向值与梯度桥接][sl-autograd] · [原生门控 RMSNorm 反向][sl-old-norm] · [共享实现的缓冲分配][sg-norm-buffer]

### 10.4 Indexer 投影、打分与分页稀疏注意力

#### 10.4.1 Indexer 的 Q/K、压缩门和打分权重

Indexer 先为历史 token 生成压缩键，再为当前查询选择需要交给稀疏注意力的候选位置。设 `T` 为当前投影的 token 行数，`H` 为 Indexer 查询头数，`D` 为每头维度，`M` 为模型 hidden size，`R` 为 Q 的低秩表示宽度。各路张量的职责如下。 [原生训练投影定义][sl-old-index] · [原生推理投影定义][sg-old-index-init]

| 投影 | 输入、权重与输出 | 输出用于什么 |
|---|---|---|
| Q `wq_b` | `[T,R]` 与 `[H×D,R]`，投影为 `[T,H×D]` 后整理成 `[T,H,D]` | 每个查询头对候选压缩键打分。 |
| K `wk` | `[T,M]` 与 `[D,M]`，得到 `[T,D]`，再做 LayerNorm | 每 token 生成一条 Indexer key，作为后续压缩的输入。 |
| 压缩门 `index_kpool_compress_gate` | `[T,M]` 与 `[D,M]`，得到 `[T,D]` | 与 K 逐 token、逐通道对应。在同一压缩组内，结合位置参数 APE 对分数做 softmax，再汇总该组的 K，生成代表键。 |
| Head 打分权重 `weights_proj` | `[T,M]` 与 `[H,M]`，得到 `[T,H]` | 为当前查询的各个 head 赋权，影响候选池的排序和 Top-K 选择。 |

**修改前，两边的 head 权重数学公式、FP32 投影和 BF16 舍入顺序已经相同。** Slime 的 `PooledIndexer.forward()` 直接用 `F.linear`，在调用前显式把激活和权重转为 FP32。下面摘出原 NPU 分支的两行。 [Slime 原始计算][sl-old-index]

```python
weights = F.linear(x.float(), self.weights_proj.weight.float())
# NPU 分支
weights = (weights * self.heads ** -0.5).to(torch.bfloat16)
```

SGLang 的 `IndexerKPool.forward_npu()` 通过 `ReplicatedLinear` 包装器调用。该层以 `params_dtype=torch.float32` 创建权重，`bias=False`，所以调用处只显式转换激活。沿着 `ReplicatedLinear.forward()` 进入 `UnquantizedLinearMethod.apply()`，常规 NPU FP32 路径最终也是 `F.linear`。两边都在 FP32 结果上乘 `1/√H`，然后转 BF16。这里的差异是**源码入口、权重 dtype 的准备方式，以及矩阵乘由各自的执行环境分派**。仅凭包装器不同，无法判定旧版总会产生位差。 [SGLang FP32 无 bias 的声明][sg-old-index-init] · [推理原始打分权重][sg-old-index-forward] · [线性层 forward 分派][sg-old-index-linear] · [普通线性实现][sg-old-index-unquant]

```python
weights, _ = self.weights_proj(x.float())
weights = (weights * self.n_heads**-0.5).to(torch.bfloat16).contiguous()
```

原先的 Q/K 也各走本侧线性层。Slime 用 `nn.Linear`，SGLang 用 `ReplicatedLinear`。压缩门两边直接用 `F.linear`。K 的 LayerNorm 已经都是 FP32 计算后转回投影 dtype，只是 Slime 显式转换并调用 `F.layer_norm`，SGLang 通过 FP32 `LayerNorm` 包装器调用。 [训练原始 Q/K、门与归一化][sl-old-index] · [推理原始 Q/K 和门][sg-old-index-forward] · [推理 NPU LayerNorm][sg-old-index-norm]

**修改后，两端显式调用同一个 BI 矩阵乘。** Slime 的 NPU BF16 分支与 SGLang 的 NPU BF16、`skip_rope` 分支都在一致性开关下调用 `project_rows()`，覆盖 Q、K、压缩门，以及由 `project_head_weights()` 间接调用的 head 权重投影。`project_rows()` 把输入整理成连续二维行，把 `[输出宽度,输入宽度]` 的权重转置后交给 `npu_mm_batch_invariant`，再还原前导维。Q/K 和压缩门沿用原输入 dtype，head 权重先将激活和权重转 FP32，再做共享矩阵乘。K 的 FP32 LayerNorm 保留，推理改成与训练相同的显式调用。 [训练对齐入口][sl-index] · [推理对齐入口][sg-index] · [共享投影和 cast 位置][sg-index-common] · [NPU BI 算子入口][sg-index-bi-mm]

```text
head 权重  FP32 X、FP32 W → BI 矩阵乘 → 乘 1/√H → BF16
候选池选择  BF16 head 权重 + Q + 压缩键 → PoolKeyIndexer → 稀疏位置
```

`1/√D` 仍由 `PoolKeyIndexer` 应用。把它提前与 `1/√H` 合并，会移动 BF16 舍入相对缩放的位置。对齐版保留现有两段缩放，统一的是投影算子和矩阵布局，从源头减少批次形状改变时的数值变化。如果两个候选池的分数接近，小的数值变化也可能改变 Top-K 选中项。训练的 `pooled_indexer_topk()` 使用临时分页压缩缓存，推理的 `_compress_write_npu()` 与 `_get_topk_npu()` 使用在线请求缓存，两边均调用 `pool_key_indexer` 评分并打包稀疏位置。 [训练压缩与打分调用][sl-index-topk] · [推理在线缓存写入][sg-index] · [推理 Top-K 调用][sg-index-topk]

#### 10.4.2 分页稀疏注意力

**Indexer 先决定看哪些位置，稀疏注意力再从这些位置取 K/V。** 对于一个查询，算子只对候选位置计算缩放点积和 softmax，再按权重汇总对应的 V。分页改变的是从序列内逻辑位置寻找物理 KV 的方式，以及 NPU 算子实际走的分支。候选位置和输入 K/V 相同时，两种布局表达的是同一注意力计算。 [训练侧 Indexer 与 SFA 的调用][sl-sfa-call] · [推理分页 SFA][sg-paged-sfa]

**示例。** 样本 A 有 100 个 token，样本 B 有 130 个 token，拼接后 B 的全局位置是 `[100,230)`。假设 B 的最后一个查询选中 `[229,-1,103,164]`，其中 `-1` 是无效项。以下页号和槽号从 0 开始，索引宽度 4 只用于演示。 [索引整理实现][sl-sfa-compact] · [训练分页实现][sl-sfa]

| 步骤 | 示例中发生什么 |
|---|---|
| 转为 B 的局部索引 | 有效项减去 B 的起点 100，得到 `[129,-1,3,64]`。 |
| 整理索引 | `compact_sparse_indices()` 将有效项移到前缀，得到 `[129,3,64,-1]`，保留有效项的原顺序及重复次数。 |
| 按页取 KV | 每页 64 槽，临时页表为 `[0,1,2]`。位置 129 对应第 2 页第 1 槽，位置 3 对应第 0 页第 3 槽，位置 64 对应第 1 页第 0 槽。 |
| 对选中项执行注意力 | 假设这三个位置的缩放分数取指数后为 `2、1、3`，softmax 权重即 `2/6、1/6、3/6`。若某个 V 通道的值分别为 `10、4、2`，该通道输出就是 `(2×10 + 1×4 + 3×2)/6 = 5`。 |

**代码如何走。** `NopeDSAttention.forward()` 用训练自己的融合 Q/KV 投影和 Indexer 结果进入 SFA。原训练已经调用 `npu_sparse_flash_attention`，KV 布局为 `TND`，`sparse_mode=0`，原生路径会为无效索引准备占位 KV 行。最终版在 NPU BF16、CP1 条件下转入 `training_sparse_attention()`，按样本调用 `serving_sparse_forward()`，将 KV 排为 `[页数,64,1,KV宽度]` 并传入真实长度和页表。实际容量按 `max(序列长度, 索引宽度 + 1)` 分配后对页取整。SFA 改走 `PA_BSND`、`sparse_mode=3`、`attention_mode=2`，与 SGLang 的分页前向一致。训练的页表来自本次临时排布，推理的页表来自在线请求缓存。训练临时分页的 64 槽和八机推理的 512-token 缓存页是两个独立参数。 [原生 SFA 前后向][sl-old-sfa] · [训练调用点][sl-sfa-call] · [对齐前向][sl-sfa] · [推理分页调用][sg-paged-sfa]

**反向和定位证据。** 有梯度时，训练另执行原生 TND 前向，保存其 softmax 中间量，再由 `ServingValue` 将上游梯度交给原有 `npu_sparse_flash_attention_grad` 路径。早期 2,446-token 的受控探针把真实推理索引传给训练原生 TND 算子，仍观察到 297 行差异。换成分页前向后，受检样本逐位一致。这项证据把索引选择与 SFA 执行路径的差异分开。 [反向桥接][sl-autograd] · [训练前向与反向衔接][sl-sfa]

### 10.5 K-pool 与 Radix 状态快照

#### 10.5.1 K-pool 尾环、物理页和压缩写入

**K-pool 位于稀疏注意力之前。** 训练按样本重建供 Indexer 打分的压缩键，SGLang 则在 decode 时增量写入。对同一段历史，两条路径需要读到同一组 K 和压缩分数，产出等价的压缩键，并让 Top-K 读到它。否则 Top-K 可能换一组候选，即使后面的 SFA 完全共用同一条算子路径，取到的 token 也会随之变化。 [训练压缩与打分调用][sl-index-topk] · [推理写入][sg-index] · [推理 Top-K 读取][sg-index-topk]

**各块内存保存的内容。** 下表以一层为单位，`R` 是请求槽数，`K` 是每个池的 token 数，即 `index_kpool`，`D` 是 Indexer key 维度，`P` 是每个压缩页容纳的池数，即 `index_page_size`。`b` 是当前 batch 的行号，`r=req_pool_indices[b]` 是该请求在尾环中的槽号。示例的物理页号和槽号均是张量内索引。 [尾环和压缩缓存分配][sg-kpool-storage] · [算子接口][kpool-abi]

| 存储或元数据 | 保存的信息 | 示例中用到的位置 |
|---|---|---|
| `tail_k` | 每请求一条 BF16 环，形状 `[R,K+1,D]`，暂存逐 token 的 Indexer K 向量。 | 请求槽 `r` 的 `tail_k[r,slot,:]`。 |
| `tail_score` | 与 `tail_k` 同形同槽的 BF16 环，每个位置暂存该 token 的逐通道压缩门分数。 | `tail_score[r,slot,:]` 和同槽的 K 一起读写。 |
| `ape` | 只读的 FP32 组内位置分数，形状 `[K,D]`。组内第几个 token 就取哪一行。 | 位置 4、5、6、7 对应 `ape[0:4]`，与尾环槽号无关。 |
| `pool_page_table` | 按 batch 行组织的页表，每行记录对应请求的逻辑压缩页到物理压缩页的映射。 | 若 `pool_page_table[b]` 是 `[7,2]`，该请求的逻辑页 0 映射到物理页 7。 |
| `index_k_buffer` | 按物理页组织的 BF16 压缩键，每个已闭合池占一个槽，单层逻辑形状为 `[物理页数,P,1,D]`。Indexer 在这里读取候选池的代表键。 | 第 1 号池写入物理页 7 的第 1 槽。 |
| SFA 的注意力 KV 缓存 | 按 token 保存真正参与稀疏注意力计算的 KV 表示。SFA 按已选 token 位置和自己的 KV 页表读取。 | 池被选中后，Indexer 结果转成 token 索引，再去注意力 KV 取对应行。 |

**例子。** 延续上一节的样本 B，这里用推理过程中的较早位置示意。设 `K=4`、`P=2`，该请求在当前 batch 第 `b=0` 行，尾环请求槽是 `r=3`。位置从 0 计数，第 1 号池覆盖位置 `4～7`。尾环宽度 5，物理槽按 `位置 % 5` 计算。位置 7 到来并写入后，尾环的内容如下。 [环形读写与压缩实现][kpool-kernel]

| 尾环物理槽 | 所属逻辑 token | `tail_k[r,slot,d]` 示例 | `tail_score[r,slot,d]` 示例 |
|---:|---:|---:|---:|
| 0 | 5 | 2 | `ln 2` |
| 1 | 6 | 4 | 0 |
| 2 | 7，本步写入 | 12 | 0 |
| 3 | 3，上一组遗留 | 本组不读取 | 本组不读取 |
| 4 | 4 | 1 | 0 |

内核按**逻辑顺序**读取位置 `4、5、6、7`，即按物理槽 `4、0、1、2` 取值。假设通道 `d` 上的 `APE` 为 `[0,0,0,ln 2]`，组内 `tail_score + APE` 的指数比为 `1:2:1:2`。按理想数值演示，压缩键的这个通道为 `(1×1 + 2×2 + 1×4 + 2×12)/6 = 5.5`。真实算子逐通道读取尾环存储值，计算 softmax 加权和，并将代表键写为 BF16。 [先写后压缩及逐通道汇聚][kpool-abi] · [内核读写][kpool-kernel]

**写入地址。** 位置 7 对应 `pool_id=7//4=1`。因为每压缩页有两个池，逻辑页号为 `1//2=0`，页内槽为 `1%2=1`。查询 `pool_page_table[b,0]` 得到物理页 7，展开后的 `write_loc` 就是 `7×2+1=15`。内核把代表键写到这一层的 `index_k_buffer[7,1,0,:]`。当后续位置 11 闭合第 2 号池时，使用逻辑页 1，按示例页表写入物理页 2 的第 0 槽。`out_cache_loc` 则是 token 缓存的地址元数据，在这个调用里用零值标记跳过该请求行。压缩键的目的地址由单独的 `write_loc` 决定。 [写址计算、有效性检查和算子调用][sg-kpool] · [算子参数契约][kpool-abi]

**改动为什么有用。** 新路径将 `kpool_decode_update_and_maybe_write_cache()` 切换到 `kpool_write_tail_and_maybe_compress()`。`K+1` 尾槽满足单 token 先写后压缩的布局契约，`int64` 请求索引满足内核对请求行寻址的类型要求，显式页表映射让写入和 Top-K 读取按同一套元数据解释逻辑池号。无效请求、越界位置及 Graph 填充行也会被屏蔽。这些共同保证闭合池读对历史、写对地址，让训练重建与推理增量更新后，Indexer 可以看到同一段历史的压缩键。八机零差来自组合验收，单项的尾槽、类型转换和写址贡献仍无独立 `logpdiff` 数据。 [原生及对齐 decode 分支][sg-kpool] · [尾环宽度条件][sg-tail]

#### 10.5.2 Radix 状态快照与前缀复用

Radix 的 SSM 跟踪槽保存可复用前缀，在线槽继续推进请求。快照在块内时，先复制起始状态到跟踪槽，再在该槽重放到指定位置。快照在块末时直接复制在线最终状态。在缓存插入阶段先选实际快照，再校验快照长度能否对应完整压缩页。这样压缩 Indexer、短卷积历史和 FP32 递推状态恢复到同一位置。 [快照长度选择][sg-snapshot] · [快照重放和复制][sg-p-recur] · [Radix 插入校验][sg-radix]

### 10.6 限幅 SwiGLU、EP16 本地专家与 Router

这几项分别固定 MoE（混合专家层）的激活舍入、路由分数、专家编号和本地执行路径。以下以 11 月 27 日发布基线和八机验收版为对照。八机每个 EP（专家并行）组有 16 个 rank，共分担 288 个路由专家，每 rank 持 18 个完整专家。训练专家内部张量并行 ETP 为 1，推理专家内部 TP 也为 1。 [训练 PR #19][pr-slime] · [推理 PR #15][pr-sg] · [八机集成 PR #6][pr-asc]

#### 10.6.1 限幅 SwiGLU 对齐激活算子与舍入

**修改前。** 训练 `swiglu_with_limit()` 和推理路由专家 `NPUSwigluWithLimit` 先把拼接的 gate/up 转 FP32，分别限幅，再执行 `SiLU(gate) × up`，最后转回输入 dtype。推理的独立共享专家 MLP 在常规 NPU 分支还可调用融合的 `npu_clipped_swiglu`。同一激活公式经过了不同的 dtype 和算子入口。 [原训练激活][sl-old-swiglu] · [原推理激活][sg-old-swiglu] · [共享 MLP 激活分支][sg-shared-activation]

**修改后。** 一致性模式下，训练从 `swiglu_with_limit()` 进入 `torch_npu.npu_swiglu`。推理路由专家和独立共享专家 MLP 进入 `NPUSwigluWithLimit._apply_activation()`，从 `torch.ops.npu.npu_swiglu` 调同一个 NPU 算子。两端都在 BF16 张量上先做 `gate.clamp(max=L)` 和 `up.clamp(-L,L)`，按 gate、up 顺序拼接，再调用融合激活。这样统一了输入 dtype、限幅边界和激活内核。内核内部精度由算子实现决定。 [训练激活分支][sl-swiglu] · [推理激活分支][sg-swiglu] · [共享 MLP 入口][sg-shared-activation]

#### 10.6.2 Router 对齐投影结果的 BF16 舍入

**修改前。** SGLang `MoEGate.forward()` 的 Ascend 确定性分支可用 `F.linear(hidden.float(), weight.float())` 直接得到 FP32 路由 logits。训练的对齐 EP16 前向先用 BF16 激活和权重做投影，得到 BF16 logits，再升 FP32 评分。相同输入经过这两条路径，送入 Top‑K 的 logits 可能存在位差。 [原推理 Router][sg-old-router] · [训练 EP16 Router][sl-ep16]

**修改后。** SGLang 为开启对齐的 NPU BF16 288 专家路径增加前置分支，执行 `F.linear(hidden, weight).float()`。这使训练和推理都在投影输出处经过 BF16 舍入，再在 FP32 上进入 sigmoid Top‑K 评分。训练的 `serving_forward_ep16()` 显式调用 `npu_moe_gating_top_k`，使用 sigmoid、Top‑8、专家校正偏置和归一化。专家 ID 相同只说明命中了相同专家，权重微差仍会改变这些专家输出的加权和。受控探针原先有 1 个权重不同，改后 8 个权重全部对齐。 [推理 Router 新分支][sg-router] · [训练 Router 与 Top‑K][sl-ep16]

#### 10.6.3 EP16 对齐路由编号、本地算子与训练反向

| 边界 | 修改前 | 修改后 |
|---|---|---|
| 训练入口 | 训练模型规格构建 Megatron 原生 `MoELayer`，通过训练自己的路由、token 分发和合并路径执行专家计算。 | 一致性模式对 MoE 层安装 `AlignedMoELayer`。它用 `serving_forward_ep16()` 计算对齐前向，再取原生 Megatron `super().forward()` 建立训练图。`ServingValue` 返回前者的值，并把上游梯度交给后者。 [原训练层构建][sl-old-moe-builder] · [新训练层构建][sl-moe-builder] · [训练前向与反向桥接][sl-moe-entry] |
| 推理本地专家编号 | `StandardDispatcher` 已能将全局专家 ID 映射成本地 ID，但 Ascend `none` 后端的布局检查通常拒绝只有本地专家权重的配置，runner 原路由初始化也使用全局专家数。 | 对未量化 BF16、TP / Attention DP / EP 均为 16、每 rank 持 18 个路由专家的对齐配置放行，并把 runner 的路由初始化专家数改成 18。这样路由计数、分组 GEMM 的权重栈和本地编号共享同一范围。 [布局校验][sg-local-ep-check] · [Dispatcher 映射][sg-dispatch] · [Ascend runner 初始化][sg-runner] |
| 本地专家前向 | 训练原生专家和 Ascend 推理 runner 分别使用自己的 dispatch、分组矩阵乘及 combine 路径。 | 训练先按 EP 源 rank 收集有效 token 行，只从本 rank 取 18 个专家的权重。两端按同样的本地编号执行 `npu_moe_init_routing → GroupedMatmul(w13) → 限幅 SwiGLU → GroupedMatmul(w2) → npu_moe_finalize_routing`，得到本 rank 的 BF16 路由部分和。 [训练 token 汇集与专家分片][sl-ep16] · [训练复用 Ascend 算子][sl-ep-local] · [推理 runner][sg-runner] |

**编号示例。** EP group 内 rank 3 持有全局专家 `54…71`。若某 token 的路由命中专家 56 和 85，则在 rank 3 的本地视图中分别映射为 `2` 和 `-1`。前者读取本地权重栈第 2 项，后者由其他 rank 处理。每个 rank 都对同一批全局 token 行生成本地贡献，下一步再按 token 归属交换并汇总。 [训练本地映射][sl-ep-local] · [推理本地映射][sg-dispatch]

### 10.7 共享专家与 FFN 边界的有序归约

#### 10.7.1 共享专家从 TP16 分片切到完整 TP1

**修改前。** 此处的前版指独立 Geo3K 评分未达标的一致性候选。在 `moe_a2a_backend=none` 且共享专家 TP1 开关关闭时，SGLang 将共享专家 gate/up 的输出维、down 的输入维按 TP16 切分。各 rank 计算自己的共享专家部分输出，再由后续归约合并，分片 GEMM 输出和跨 rank 求和引入各自的舍入边界。 [共享专家布局条件][sg-shared]

**修改后。** 八机配方启用已有的 `SGLANG_SHARED_EXPERT_TP1=1`，让共享专家使用 `parallel_group="replicated"`，每个副本持有完整 gate/up/down 权重。路由专家继续按 EP16 分片。共享专家在 FFN 全局 token 行布局上执行完整 MLP。层边界仍需归约时，由 TP group 内 rank 0 把其输出加进部分和，确保共享贡献计入一次。独立 Geo3K 评分由 **447/601 提升到 454/601**，原生基准为 **455/601**。这一步验证了推理质量，在线训推零差还需要下面的加法位置修复。 [启动配方][asc-shared-tp1] · [共享专家初始化][sg-shared] · [共享输出计入条件][sg-replicated-partial]

#### 10.7.2 固定共享专家相加的位置

GLM 实际推理入口是 `Glm5NextDecoderLayer.forward()`。它通过 `ffn_boundary.prepare()` 把 Attention DP 的本地 token 行整理到 FFN 的全局行布局，调用 MoE，再通过 `ffn_boundary.finish()` 返回本地行。通用 `MoeRowTransport` 中探索的本地共享专家路径未命中这次 GLM 作业。定位训练差异时，需要沿实际 FFN 边界对比同一个 token 的部分和。 [GLM 模型实际 FFN 入口][sg-ffn]

**修改前。** 一版训练候选先按 rank 汇总路由贡献、写回 BF16，再在归约后加完整共享输出。该训练加法顺序与当时已通过独立评分的推理路径不同，首步 `logpdiff` 为 **0.02473731**。

**修改后。** 训练侧改为先生成每个 rank 的 BF16 缩放路由部分和，由组内 rank 0 单独加完整共享输出，再调用公共 `reduce_rank_order()`。推理侧继续遵循已有的 rank 0 计入规则。对齐分支也显式分开路由缩放与共享加法，让缩放后的 BF16 结果先形成，再进入相加。记 `Rᵣ` 为已缩放的第 `r` 个 BF16 路由部分和，`S` 为共享输出，则送去交换的是 `P₀ = BF16(R₀ + S)` 和其余 `Pᵣ = Rᵣ`。 [训练侧相加位置][sl-ep16-add] · [推理缩放与加法][sg-routed-scale] · [推理共享输出完成条件][sg-shared-add]

**舍入示例。** 用两 rank 简化，取 `R₀=256`、`R₁=-256`、`S=1`。若先汇总路由再加共享，结果为 `BF16(0+1)=1`。若 rank 0 先加共享，`257` 位于两个相邻 BF16 数之间，舍入为 `256`，再和 rank 1 的 `-256` 合并得到 `0`。即使最后归约使用 FP32，相加移动到 BF16 舍入边界的另一侧，也会改变最终结果。

#### 10.7.3 用 AllToAllV 固定跨 rank 累加顺序

**修改前。** FFN 边界的 `dp_reduce_scatter()` 或 `dp_reduce_scatterv()` 负责求和，并把各段结果分发给所属的 Attention DP rank。双机冻结评分中，在本地贡献已对齐的情况下，BF16 ReduceScatter 的样本平均 `logpdiff` 为 **0.0316585662**。把输入升到 FP32 做 HCCL ReduceScatter 再转回 BF16 后，降到 **0.0069070889**。受控探针已观察到相同的 16 份 BF16 部分和，在 FP32 HCCL 归约后仍可能与固定顺序参考差 1 个元素。 [原归约入口][sg-old-dp-reduce]

**修改后。** 训练由 `serving_forward_ep16()` 调用公共实现。推理在实际 FFN 的 `ExitPolicy` 内，对命中的等长或不等长 ReduceScatter 步骤改用 `reduce_rank_order()`。等长时用本地行数构造所有 split，不等长时读取各 Attention DP lane 的 token 数。公共函数按以下顺序执行。 [训练归约调用][sl-ep16-add] · [推理边界接入][sg-exit] · [公共归约源码][sg-ordered]

1. 用 `all_to_all_single(input_split_sizes=sizes, output_split_sizes=[local_rows] × EP)` 做 AllToAllV 可变长度交换。源 rank 依照目标 rank 的 token 行数切片，目的 rank 只接收属于自己 token 的 BF16 部分和。
2. 把接收缓冲整理为 `[源 rank, 本地 token 行, hidden]`。例如三 rank 的 `sizes=[2,1,3]`，目的 rank 1 从每个源收到 1 行，总共收到 3 个对应同一 token 的部分和，再按源 rank 的次序累加。
3. 在接收端将每份部分和转 FP32，按组内源 rank `0 → 15` 逐次相加，末尾统一转回 BF16。专家 GEMM、激活和交换的数据仍按原 BF16 路径执行。等长与不等长场景遵循同一加法顺序。

固定顺序使双机冻结评分归零。新基线八机同时满足本地专家执行、共享专家计入和最终归约等条件，三步真实在线 RL 的 **464,535 个有效回复 token** 的 FP32 logprob 逐位一致。后续四卡 EP2 兼容性改动见第八章。

### 10.8 最终 mHC 均值与 logprob

- **mHC（多流超连接）末层均值。** `Glm5NextLayer` 在最后收缩多个 hidden-state 流时，从原生 FP32 `mean` 切到共享 `npu_mean_batch_invariant`。该实现把目标轴移到连续末维后归约，再还原所需形状。训练使用原生均值的反向，梯度按流数均分。 [训练末层接入][sl-mean-call] · [训练 BI mean][sl-mean] · [共享 BI mean 布局][sg-bi-mean]
- **选中 token 评分。** Slime `_calculate_log_probs_and_entropy_chunk()` 在 NPU、词表 TP1 条件下将训练 logits 转 FP32，调用 BI log-softmax，再 `gather` 目标 token，梯度和 entropy 沿用原生路径。SGLang sampler 同样从自己的 logits 计算分数，prefill 重评分在一致性模式关闭快速 logsumexp 路径。`--use-rollout-logprobs` 让 RL 使用 rollout 提供的旧策略分数。独立数值审计仍比较训练侧重算与推理分数。 [训练评分][sl-logp] · [推理采样评分][sg-logp] · [prefill 重评分开关][sg-prefill-logp] · [NPU BI 算子注册][sg-bi-register]

### 10.9 启动、服务就绪、检查点和采集

`script/env.sh` 将 Slime、SGLang 和 BI 算子依赖放进显式导入路径，并设置一致性开关。SGLang 启用确定性推理，Slime 通过上述调用点按模块选择 BI 或对齐前向，实跑的 Megatron 全局 `batch_invariant_mode` 为 `False`。Slime 的 `_needs_npu_metadata_sync()` 将 `attention_dp_size` 纳入服务元数据同步判断，覆盖 model DP1、Attention DP16 的运行方式。 [部署环境][asc-env] · [八机启动脚本][asc-run] · [就绪与元数据判断][sl-ready]

带保存入口的脚本用 `torch_dist` 格式保存、加载完整训练状态，通过 `--start-rollout-id` 指定续跑位置。独立采集配置按流水段代表 rank 0、16、32、48 定位。实际验收状态和证据见第二节和第九节。 [检查点与续跑参数][asc-ckpt] · [训练采集入口][asc-profile]


[pr-slime]: https://github.com/RuiningWANG/slime/pull/19/files
[pr-sg]: https://github.com/RuiningWANG/sglang/pull/15/files
[pr-asc]: https://github.com/RuiningWANG/slime-ascend/pull/6/files
[pr-sg-kda]: https://github.com/RuiningWANG/sglang/pull/7/files
[pr-sl-kda]: https://github.com/RuiningWANG/slime/pull/17/files
[kimi-cfbi]: https://github.com/Inferact/zero-mismatch-rl/blob/136aca87d8158adae94b5a272fa4a8a6d5cd6939/cases/kimi-k3.1/reports/kda-cfbi-design.md
[sl-provider]: https://github.com/RuiningWANG/slime/blob/a372254cfd0fc0c190855e3918cd452f64bf09eb/slime/backends/megatron_utils/model_provider.py#L161-L173
[sl-model]: https://github.com/RuiningWANG/slime/blob/a372254cfd0fc0c190855e3918cd452f64bf09eb/slime_plugins/models/glm5_next/model.py#L117-L132
[sl-layer-spec]: https://github.com/RuiningWANG/slime/blob/a372254cfd0fc0c190855e3918cd452f64bf09eb/slime_plugins/models/glm5_next/glm5_next.py#L110-L165
[sl-vision-norm]: https://github.com/RuiningWANG/slime/blob/a372254cfd0fc0c190855e3918cd452f64bf09eb/slime_plugins/models/glm5_next/vision.py#L59-L78
[sl-vision-fia]: https://github.com/RuiningWANG/slime/blob/a372254cfd0fc0c190855e3918cd452f64bf09eb/slime_plugins/models/glm5_next/vision_attention.py#L16
[sl-vision-rope]: https://github.com/RuiningWANG/slime/blob/a372254cfd0fc0c190855e3918cd452f64bf09eb/slime_plugins/models/glm5_next/vision.py#L156-L194
[sl-old-attn]: https://github.com/RuiningWANG/slime/blob/a772cc9dd642d431f66bb45bd7b880d2df205514/slime_plugins/models/glm5_next/attention.py#L77-L94
[sl-old-conv]: https://github.com/RuiningWANG/slime/blob/a772cc9dd642d431f66bb45bd7b880d2df205514/slime_plugins/models/glm5_next/ascendc_conv1d.py#L47-L129
[sl-new-attn]: https://github.com/RuiningWANG/slime/blob/a372254cfd0fc0c190855e3918cd452f64bf09eb/slime_plugins/models/glm5_next/attention.py#L85-L143
[sl-kda-input]: https://github.com/RuiningWANG/slime/blob/a372254cfd0fc0c190855e3918cd452f64bf09eb/slime_plugins/models/glm5_next/zero_mismatch/kda_inputs.py#L5-L31
[sl-kda-recur]: https://github.com/RuiningWANG/slime/blob/a372254cfd0fc0c190855e3918cd452f64bf09eb/slime_plugins/models/glm5_next/zero_mismatch/kda.py#L8-L33
[sl-kda-head-fwd]: https://github.com/RuiningWANG/slime/blob/a372254cfd0fc0c190855e3918cd452f64bf09eb/slime_plugins/models/glm5_next/ascendc_kda.py#L173-L181
[sl-kda-head-bwd]: https://github.com/RuiningWANG/slime/blob/a372254cfd0fc0c190855e3918cd452f64bf09eb/slime_plugins/models/glm5_next/ascendc_kda.py#L275-L283
[sl-kda-norm-select]: https://github.com/RuiningWANG/slime/blob/a372254cfd0fc0c190855e3918cd452f64bf09eb/slime_plugins/models/glm5_next/attention.py#L70-L76
[sl-kda-norm]: https://github.com/RuiningWANG/slime/blob/a372254cfd0fc0c190855e3918cd452f64bf09eb/slime_plugins/models/glm5_next/zero_mismatch/kda.py#L35-L44
[sl-old-norm]: https://github.com/RuiningWANG/slime/blob/a772cc9dd642d431f66bb45bd7b880d2df205514/slime_plugins/models/glm5_next/gated_rmsnorm.py#L7-L48
[sl-autograd]: https://github.com/RuiningWANG/slime/blob/a372254cfd0fc0c190855e3918cd452f64bf09eb/slime_plugins/models/glm5_next/zero_mismatch/autograd.py#L4-L11
[sl-old-index]: https://github.com/RuiningWANG/slime/blob/a772cc9dd642d431f66bb45bd7b880d2df205514/slime_plugins/models/glm5_next/attention.py#L125-L175
[sl-index]: https://github.com/RuiningWANG/slime/blob/a372254cfd0fc0c190855e3918cd452f64bf09eb/slime_plugins/models/glm5_next/attention.py#L160-L190
[sl-index-topk]: https://github.com/RuiningWANG/slime/blob/a372254cfd0fc0c190855e3918cd452f64bf09eb/slime_plugins/models/glm5_next/sglang_kpool.py#L55-L106
[sl-old-sfa]: https://github.com/RuiningWANG/slime/blob/a772cc9dd642d431f66bb45bd7b880d2df205514/slime_plugins/models/glm5_next/ascendc_sparse_attention.py#L95-L155
[sl-sfa-compact]: https://github.com/RuiningWANG/slime/blob/a772cc9dd642d431f66bb45bd7b880d2df205514/slime_plugins/models/glm5_next/ascendc_sparse_attention.py#L32-L43
[sl-sfa-call]: https://github.com/RuiningWANG/slime/blob/a372254cfd0fc0c190855e3918cd452f64bf09eb/slime_plugins/models/glm5_next/attention.py#L229-L270
[sl-sfa]: https://github.com/RuiningWANG/slime/blob/a372254cfd0fc0c190855e3918cd452f64bf09eb/slime_plugins/models/glm5_next/zero_mismatch/sparse_attention.py#L13-L58
[sl-swiglu]: https://github.com/RuiningWANG/slime/blob/a372254cfd0fc0c190855e3918cd452f64bf09eb/slime_plugins/models/glm5_next/ops.py#L12-L22
[sl-moe-entry]: https://github.com/RuiningWANG/slime/blob/a372254cfd0fc0c190855e3918cd452f64bf09eb/slime_plugins/models/glm5_next/moe_chunking.py#L275-L287
[sl-ep16]: https://github.com/RuiningWANG/slime/blob/a372254cfd0fc0c190855e3918cd452f64bf09eb/slime_plugins/models/glm5_next/zero_mismatch/ep16.py#L44-L73
[sl-ep16-add]: https://github.com/RuiningWANG/slime/blob/a372254cfd0fc0c190855e3918cd452f64bf09eb/slime_plugins/models/glm5_next/zero_mismatch/ep16.py#L73-L87
[sl-ep-local]: https://github.com/RuiningWANG/slime/blob/a372254cfd0fc0c190855e3918cd452f64bf09eb/slime_plugins/models/glm5_next/zero_mismatch/ep16_local.py#L18-L40
[sl-mean-call]: https://github.com/RuiningWANG/slime/blob/a372254cfd0fc0c190855e3918cd452f64bf09eb/slime_plugins/models/glm5_next/glm5_next.py#L99-L107
[sl-mean]: https://github.com/RuiningWANG/slime/blob/a372254cfd0fc0c190855e3918cd452f64bf09eb/slime_plugins/models/glm5_next/zero_mismatch/final_mean.py#L7-L17
[sl-logp]: https://github.com/RuiningWANG/slime/blob/a372254cfd0fc0c190855e3918cd452f64bf09eb/slime/utils/ppo_utils.py#L534-L556
[sl-ready]: https://github.com/RuiningWANG/slime/blob/a372254cfd0fc0c190855e3918cd452f64bf09eb/slime/backends/sglang_utils/sglang_engine.py#L49

[sg-bi-rms]: https://github.com/RuiningWANG/sglang/blob/9d5900ddba5ae9681ad19647e4cea8b35f372868/python/sglang/srt/hardware_backend/npu/batch_invariant_ops/npu_batch_invariant_ops.py#L55-L69
[sg-bi-mean]: https://github.com/RuiningWANG/sglang/blob/9d5900ddba5ae9681ad19647e4cea8b35f372868/python/sglang/srt/hardware_backend/npu/batch_invariant_ops/npu_batch_invariant_ops.py#L17-L36
[sg-vision]: https://github.com/RuiningWANG/sglang/blob/9d5900ddba5ae9681ad19647e4cea8b35f372868/python/sglang/srt/models/glm5_next.py#L267-L365
[sg-rope]: https://github.com/RuiningWANG/sglang/blob/9d5900ddba5ae9681ad19647e4cea8b35f372868/python/sglang/srt/layers/rotary_embedding/base.py#L91
[sg-old-prefill]: https://github.com/RuiningWANG/sglang/blob/7a36e4014e01ed4e59549d094fcc0442ff0e905e/python/sglang/srt/hardware_backend/npu/attention/ascend_kda_backend.py#L233-L337
[sg-old-chunk]: https://github.com/RuiningWANG/sglang/blob/7a36e4014e01ed4e59549d094fcc0442ff0e905e/python/sglang/srt/hardware_backend/npu/attention/ascend_kda_backend.py#L41-L89
[sg-p-guard]: https://github.com/RuiningWANG/sglang/blob/9d5900ddba5ae9681ad19647e4cea8b35f372868/python/sglang/srt/hardware_backend/npu/attention/ascend_kda_backend.py#L246-L264
[sg-p-conv]: https://github.com/RuiningWANG/sglang/blob/9d5900ddba5ae9681ad19647e4cea8b35f372868/python/sglang/srt/layers/attention/linear/kda_backend.py#L1087-L1127
[sg-p-recur]: https://github.com/RuiningWANG/sglang/blob/9d5900ddba5ae9681ad19647e4cea8b35f372868/python/sglang/srt/layers/attention/linear/kda_backend.py#L1336-L1380
[sg-decode]: https://github.com/RuiningWANG/sglang/blob/9d5900ddba5ae9681ad19647e4cea8b35f372868/python/sglang/srt/layers/attention/linear/kernels/kda_triton.py#L129-L162
[sg-recur]: https://github.com/RuiningWANG/sglang/blob/9d5900ddba5ae9681ad19647e4cea8b35f372868/python/sglang/kernels/ops/attention/linear/fused_sigmoid_gating_recurrent.py#L475-L535
[sg-state]: https://github.com/RuiningWANG/sglang/blob/9d5900ddba5ae9681ad19647e4cea8b35f372868/python/sglang/kernels/ops/attention/linear/fused_sigmoid_gating_recurrent.py#L568-L580
[sg-norm-model]: https://github.com/RuiningWANG/sglang/blob/9d5900ddba5ae9681ad19647e4cea8b35f372868/python/sglang/srt/models/glm5_next.py#L737-L753
[sg-norm-wrapper]: https://github.com/RuiningWANG/sglang/blob/9d5900ddba5ae9681ad19647e4cea8b35f372868/python/sglang/kernels/ops/attention/fla/fused_norm_gate.py#L434-L460
[sg-norm-buffer]: https://github.com/RuiningWANG/sglang/blob/9d5900ddba5ae9681ad19647e4cea8b35f372868/python/sglang/kernels/ops/attention/fla/fused_norm_gate.py#L213-L252
[sg-old-index-init]: https://github.com/RuiningWANG/sglang/blob/7a36e4014e01ed4e59549d094fcc0442ff0e905e/python/sglang/srt/layers/attention/dsa/dsa_indexer_kpool.py#L208-L232
[sg-old-index-forward]: https://github.com/RuiningWANG/sglang/blob/7a36e4014e01ed4e59549d094fcc0442ff0e905e/python/sglang/srt/layers/attention/dsa/dsa_indexer_kpool.py#L1873-L1917
[sg-old-index-linear]: https://github.com/RuiningWANG/sglang/blob/7a36e4014e01ed4e59549d094fcc0442ff0e905e/python/sglang/srt/layers/linear.py#L387-L392
[sg-old-index-unquant]: https://github.com/RuiningWANG/sglang/blob/7a36e4014e01ed4e59549d094fcc0442ff0e905e/python/sglang/srt/layers/quantization/unquant.py#L971-L992
[sg-old-index-norm]: https://github.com/RuiningWANG/sglang/blob/7a36e4014e01ed4e59549d094fcc0442ff0e905e/python/sglang/srt/layers/layernorm.py#L1220-L1257
[sg-index]: https://github.com/RuiningWANG/sglang/blob/9d5900ddba5ae9681ad19647e4cea8b35f372868/python/sglang/srt/layers/attention/dsa/dsa_indexer_kpool.py#L1875-L1934
[sg-index-common]: https://github.com/RuiningWANG/sglang/blob/9d5900ddba5ae9681ad19647e4cea8b35f372868/python/sglang/srt/zero_mismatch/indexer.py#L5-L15
[sg-index-bi-mm]: https://github.com/RuiningWANG/sglang/blob/9d5900ddba5ae9681ad19647e4cea8b35f372868/python/sglang/srt/hardware_backend/npu/batch_invariant_ops/npu_batch_invariant_ops.py#L9-L10
[sg-index-topk]: https://github.com/RuiningWANG/sglang/blob/9d5900ddba5ae9681ad19647e4cea8b35f372868/python/sglang/srt/hardware_backend/npu/attention/ascend_dsa_backend.py#L348-L405
[sg-paged-sfa]: https://github.com/RuiningWANG/sglang/blob/9d5900ddba5ae9681ad19647e4cea8b35f372868/python/sglang/srt/hardware_backend/npu/attention/ascend_backend.py#L1904-L1925
[sg-kpool]: https://github.com/RuiningWANG/sglang/blob/9d5900ddba5ae9681ad19647e4cea8b35f372868/python/sglang/srt/hardware_backend/npu/attention/ascend_dsa_backend.py#L487-L551
[sg-kpool-storage]: https://github.com/RuiningWANG/sglang/blob/9d5900ddba5ae9681ad19647e4cea8b35f372868/python/sglang/srt/hardware_backend/npu/memory_pool_npu.py#L924-L1002
[sg-tail]: https://github.com/RuiningWANG/sglang/blob/9d5900ddba5ae9681ad19647e4cea8b35f372868/python/sglang/srt/hardware_backend/npu/memory_pool_npu.py#L857-L870
[kpool-abi]: https://github.com/sgl-project/sgl-kernel-npu/blob/dda6d36b0cdb4081e102d14c0a2fb276fc416e69/docs/api/zh/operators/mem_cache/kpool_write_tail_and_maybe_compress.md
[kpool-kernel]: https://github.com/sgl-project/sgl-kernel-npu/blob/dda6d36b0cdb4081e102d14c0a2fb276fc416e69/python/sgl_kernel_npu/sgl_kernel_npu/implementation/triton/mem_cache/kpool_write_tail_and_maybe_compress.py
[sg-snapshot]: https://github.com/RuiningWANG/sglang/blob/9d5900ddba5ae9681ad19647e4cea8b35f372868/python/sglang/srt/zero_mismatch/kda_radix.py#L4-L22
[sg-radix]: https://github.com/RuiningWANG/sglang/blob/9d5900ddba5ae9681ad19647e4cea8b35f372868/python/sglang/srt/mem_cache/unified_cache/components/mamba.py#L981-L1020
[sg-swiglu]: https://github.com/RuiningWANG/sglang/blob/9d5900ddba5ae9681ad19647e4cea8b35f372868/python/sglang/srt/hardware_backend/npu/moe/activation.py#L30-L46
[sg-dispatch]: https://github.com/RuiningWANG/sglang/blob/9d5900ddba5ae9681ad19647e4cea8b35f372868/python/sglang/srt/layers/moe/token_dispatcher/standard.py#L224-L267
[sg-runner]: https://github.com/RuiningWANG/sglang/blob/9d5900ddba5ae9681ad19647e4cea8b35f372868/python/sglang/srt/layers/moe/moe_runner/ascend.py#L387-L410
[sg-router]: https://github.com/RuiningWANG/sglang/blob/9d5900ddba5ae9681ad19647e4cea8b35f372868/python/sglang/srt/models/deepseek_v2.py#L575-L602
[sg-shared]: https://github.com/RuiningWANG/sglang/blob/9d5900ddba5ae9681ad19647e4cea8b35f372868/python/sglang/srt/models/deepseek_v2.py#L895-L923
[sg-shared-add]: https://github.com/RuiningWANG/sglang/blob/9d5900ddba5ae9681ad19647e4cea8b35f372868/python/sglang/srt/models/deepseek_v2.py#L1367-L1380
[sg-ffn]: https://github.com/RuiningWANG/sglang/blob/9d5900ddba5ae9681ad19647e4cea8b35f372868/python/sglang/srt/models/glm5_next.py#L1057-L1080
[sg-exit]: https://github.com/RuiningWANG/sglang/blob/9d5900ddba5ae9681ad19647e4cea8b35f372868/python/sglang/srt/layers/layer_boundary/exit.py#L403-L425
[sg-ordered]: https://github.com/RuiningWANG/sglang/blob/9d5900ddba5ae9681ad19647e4cea8b35f372868/python/sglang/srt/zero_mismatch/ordered_moe.py#L6-L22
[sl-old-swiglu]: https://github.com/RuiningWANG/slime/blob/a772cc9dd642d431f66bb45bd7b880d2df205514/slime_plugins/models/glm5_next/ops.py#L9-L14
[sg-old-swiglu]: https://github.com/RuiningWANG/sglang/blob/7a36e4014e01ed4e59549d094fcc0442ff0e905e/python/sglang/srt/hardware_backend/npu/moe/activation.py#L32-L43
[sg-shared-activation]: https://github.com/RuiningWANG/sglang/blob/9d5900ddba5ae9681ad19647e4cea8b35f372868/python/sglang/srt/models/deepseek_v2.py#L485-L506
[sg-old-router]: https://github.com/RuiningWANG/sglang/blob/7a36e4014e01ed4e59549d094fcc0442ff0e905e/python/sglang/srt/models/deepseek_v2.py#L565-L590
[sl-old-moe-builder]: https://github.com/RuiningWANG/slime/blob/a772cc9dd642d431f66bb45bd7b880d2df205514/slime_plugins/models/glm5_next/glm5_next.py#L143-L150
[sl-moe-builder]: https://github.com/RuiningWANG/slime/blob/a372254cfd0fc0c190855e3918cd452f64bf09eb/slime_plugins/models/glm5_next/glm5_next.py#L155-L166
[sg-local-ep-check]: https://github.com/RuiningWANG/sglang/blob/9d5900ddba5ae9681ad19647e4cea8b35f372868/python/sglang/srt/layers/moe/fused_moe_triton/layer.py#L185-L208
[asc-shared-tp1]: https://github.com/RuiningWANG/slime-ascend/blob/279c29b9846715b3c0e80be4f8fd7c4ec00c0359/script/run-glm5.3-flash-300B-8nodes-geo3k-long150-sharedtp1-fixedckpt.sh#L1-L14
[sg-replicated-partial]: https://github.com/RuiningWANG/sglang/blob/9d5900ddba5ae9681ad19647e4cea8b35f372868/python/sglang/srt/layers/moe/utils.py#L915-L923
[sg-routed-scale]: https://github.com/RuiningWANG/sglang/blob/9d5900ddba5ae9681ad19647e4cea8b35f372868/python/sglang/srt/models/deepseek_v2.py#L657-L673
[sg-old-dp-reduce]: https://github.com/RuiningWANG/sglang/blob/7a36e4014e01ed4e59549d094fcc0442ff0e905e/python/sglang/srt/layers/layer_boundary/ops.py#L306-L323
[sg-logp]: https://github.com/RuiningWANG/sglang/blob/9d5900ddba5ae9681ad19647e4cea8b35f372868/python/sglang/srt/layers/sampler.py#L731-L742
[sg-prefill-logp]: https://github.com/RuiningWANG/sglang/blob/9d5900ddba5ae9681ad19647e4cea8b35f372868/python/sglang/srt/layers/logprob_processor.py#L497-L507
[sg-bi-register]: https://github.com/RuiningWANG/sglang/blob/9d5900ddba5ae9681ad19647e4cea8b35f372868/python/sglang/srt/batch_invariant_ops/batch_invariant_ops.py#L1414-L1430
[asc-switch]: https://github.com/RuiningWANG/slime-ascend/blob/279c29b9846715b3c0e80be4f8fd7c4ec00c0359/glm53_zero_mismatch/__init__.py
[asc-env]: https://github.com/RuiningWANG/slime-ascend/blob/279c29b9846715b3c0e80be4f8fd7c4ec00c0359/script/env.sh#L96-L102
[asc-run]: https://github.com/RuiningWANG/slime-ascend/blob/279c29b9846715b3c0e80be4f8fd7c4ec00c0359/script/run-glm5.3-flash-300B-8nodes-geo3k-npu.sh#L37-L110
[asc-ckpt]: https://github.com/RuiningWANG/slime-ascend/blob/279c29b9846715b3c0e80be4f8fd7c4ec00c0359/script/run-glm5.3-flash-300B-8nodes-geo3k-long150-sharedtp1-fastio-profile-first.sh#L60-L73
[asc-profile]: https://github.com/RuiningWANG/slime-ascend/blob/279c29b9846715b3c0e80be4f8fd7c4ec00c0359/script/run-glm5.3-flash-300B-8nodes-geo3k-long150-sharedtp1-fastio-profile-first.sh#L122-L133
