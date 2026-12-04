# GLM-5.3-Flash KDA 性能优化原理与实现

最终一致版在昇腾 950DT 上做了两轮 **SGLang KDA decode** 优化。第一轮把逐请求槽的短卷积和递推合并派发，四卡热步从 **38.313 降至 24.170 秒**。第二轮让四点卷积输入按通道连续写入，在独立的正反顺序对照中，热步从 **23.759 降至 21.884 秒**。最终提交 `f3c0ec271749418b9307a2295a4769508856a358` 在四卡固定负载及独立非零梯度诊断中保持 `logpdiff=0`。[1130 报告第八章](GLM5.3-flash报告1130.md) · [SGLang PR #16](https://github.com/RuiningWANG/sglang/pull/16)

## 1. CF-BI 固定分块的原理

KDA（Kimi Delta Attention）为每条请求维护自己的递推状态。当前 token 的输出取决于当前输入和上一时刻的状态。BI 要求同一条序列在单独运行、和其他序列合批、或改变在批次中的位置时，结果逐位一致。Prefill 与逐 token decode 的一致性还要求两种执行方式在同一个历史位置得到相同的输出和可续算状态。

**Kimi K3.1 的 CF-BI 从每条序列的起点按 64 token 固定分块。** 一个 token 落在哪个块、哪一行，只由它在本序列的位置决定。每块有一个 FP32 入口状态 `E`，块内第 `t` 行只依赖 `E` 和本块截至 `t` 的数据。Prefill 可以并行计算允许并行的行，decode 只计算当前行，两者约定相同的运算顺序与块末状态转移。后续实现把 64 行再划为四个 16 行子块，以缩短块内串行累加链，同时用同一个参考行实现检查输出、入口状态、块内位置和缓存。[Kimi K3.1 CF-BI 设计与 v7 实测](https://github.com/Inferact/zero-mismatch-rl/blob/136aca87d8158adae94b5a272fa4a8a6d5cd6939/cases/kimi-k3.1/reports/kda-cfbi-design.md)

例如，按 0 开始的位置编号，一条序列的第 `70` 号 token 在第二个块的第 `6` 行。把这条序列从 batch 第 0 行移到第 3 行，块入口仍是处理完前 64 个 token 的状态，块内依赖仍是位置 `64–70`。固定逻辑坐标和累加顺序，可以让物理批次变化与该行的算术解耦。原设计的 CUDA MMA 乘积实现和位模式验证对应 NVIDIA 硬件。完整分块算法在昇腾上的精度和耗时需要独立验证。[CF-BI 的块与行定义](https://github.com/Inferact/zero-mismatch-rl/blob/136aca87d8158adae94b5a272fa4a8a6d5cd6939/cases/kimi-k3.1/reports/kda-cfbi-design.md#L19)

**GLM 最终版借鉴的是独立状态和固定算术顺序。** 实际修改发生在 decode，同批每个请求仍只推进一个 token，继续使用原有的 FP32 状态递推。64-token 参考算法、块内行缓存和训练前向共用分块算法属于 CF-BI 的完整设计。本次提交保留既有的训练和 prefill 路径。这里的 **512 通道**是 NPU 打包内核的通道切分，和 CF-BI 的 **64 token** 是两个维度。[最终 decode 源码](https://github.com/RuiningWANG/sglang/blob/f3c0ec271749418b9307a2295a4769508856a358/python/sglang/srt/layers/attention/linear/kda_backend.py#L981) · [通道打包源码](https://github.com/RuiningWANG/sglang/blob/f3c0ec271749418b9307a2295a4769508856a358/python/sglang/srt/layers/attention/linear/kda_slot_conv.py#L39)

## 2. CANNBot 性能优化 Skill 怎么用

本次使用的是 CANNBot 知识库 `knowledge-query` 的性能优化模式。固定知识库提交 `1b0928fd739485e9544002d89ae83aa239146a8c`，先执行 `discover` 确认检索覆盖，再按 `--platform 950` 查 Triton-Ascend 相关知识卡。性能模式先要求明确真实输入形状、基线和 profiler 信号，再为每个候选记录可优化的边界、预期收益、数值风险和验收条件。采用与否由目标设备实验决定。[固定版性能优化模式](https://gitcode.com/cann/cannbot-knowledge/blob/1b0928fd739485e9544002d89ae83aa239146a8c/.agents/skills/knowledge-query/modes/performance-optimization/MODE.md) · [本地知识检索记录](4layer_1130/kda_tuning_1201/retrieval-state.json)

| 方法 | 在 KDA 中怎么应用 | 实验结果 |
| --- | --- | --- |
| 合并 Host 侧重复派发 | 逐槽使用同一套卷积和递推，每个真实槽独占自己的缓存行，可以把循环内重复发起的工作放进同一个批量调用。 | 采用跨槽短卷积与 FP32 递推合批。 |
| 分析算子融合和中间值 | 分别试验融合历史读写与卷积、进一步融合 SiLU，比较各阶段 BF16 舍入点及状态写回。 | 初筛四槽约省 151–153 µs。扩大到真实层权重及更多数值后，修正正负零仍有 **2 个非正负零位差**，所以保留卷积和 SiLU 的调用边界。 |
| 通道分块与连续写入 | 在 24,576 通道的真实形状下比较不同通道块和写入模式，同时覆盖单槽、双槽、四槽、负槽。 | 仅调通道块的候选四槽变快、双槽变慢。最终采用 **512 通道块 + 四点交织连续写入**，命中 Ascend 950 的 2 槽和 4 槽形状。 |
| 递推值维切分 | 在相同输入、状态和位模式的约束下测试不同值维 tile。 | tile 64 的四槽初筛小幅提速，单槽、双槽和全补齐变慢，最终采用原来的 32。 |

[Host 派发合并](https://gitcode.com/cann/cannbot-knowledge/blob/1b0928fd739485e9544002d89ae83aa239146a8c/knowledge/ops/triton/optimizations/patterns/host_launch_coalescing.md) · [算子融合与中间值](https://gitcode.com/cann/cannbot-knowledge/blob/1b0928fd739485e9544002d89ae83aa239146a8c/knowledge/ops/triton/optimizations/patterns/kernel_fusion_and_value_placement.md) · [NPU 分块策略](https://gitcode.com/cann/cannbot-knowledge/blob/1b0928fd739485e9544002d89ae83aa239146a8c/knowledge/ops/triton/optimizations/techniques/tiling_strategy.md) · [候选筛选与复测记录](4layer_1130/kda_tuning_1201/KDA四卡优化与原生基线复测.md)

## 3. 最终代码修改

### 第一轮　合并请求槽的设备派发

原一致版用 Python 逐槽调用短卷积和 `TritonKDAKernel.decode()`，再拼接结果。最终版用 `slot_conv_step()` 一次打包同批各槽的短卷积输入并移位历史，再批量调用分组卷积和 SiLU。随后将整批 Q/K/V、gate、beta、序列偏移和缓存槽编号交给同一次 Triton 递推调用。对 `B` 行、每行一个 token，偏移是 `[0, 1, …, B]`，递推通过每行的缓存槽编号定位 FP32 状态。每条请求的状态独立更新，批大小只影响并行派发的工作量。[短卷积入口](https://github.com/RuiningWANG/sglang/blob/f3c0ec271749418b9307a2295a4769508856a358/python/sglang/srt/layers/attention/linear/kda_slot_conv.py#L39) · [递推合批入口](https://github.com/RuiningWANG/sglang/blob/f3c0ec271749418b9307a2295a4769508856a358/python/sglang/srt/layers/attention/linear/kda_backend.py#L1063)

这个分支覆盖四点卷积、三点历史、BF16 输入与历史、FP32 递推状态及 Triton decode 的组合。缓存槽 `0` 是有效槽。Graph 中可能有多个 `-1` 填充槽，卷积内核屏蔽这些行的历史读写，递推通过槽编号对状态访问做保护。Graph 已有偏移缓冲能覆盖当前形状时复用该缓冲，较大的 eager batch 在设备上构造足够长的偏移。[条件、填充槽与偏移处理](https://github.com/RuiningWANG/sglang/blob/f3c0ec271749418b9307a2295a4769508856a358/python/sglang/srt/layers/attention/linear/kda_backend.py#L981) · [定向回归记录](4layer_1130/kda_tuning_1201/logs/optimized2_graph.log)

### 第二轮　连续写入四点卷积输入

跨槽版的设备时间线表明，历史读取、移位和打包约占所采样四个 decode 内核累计时间的 **44%**。旧打包用四次跨步写入分别填 `h0、h1、h2、x`。最终版按每块 512 个通道，将三个历史值和当前输入值排成 `[h0, h1, h2, x]`，把每块的四点数据展平后连续写入卷积的输入张量。由于后续仍由 BF16 分组 `F.conv1d` 产生卷积输出，再调用 `F.silu`，这次布局改动保留了两个算子之间的舍入边界。单槽或不匹配的形状继续走原跨槽打包分支。[打包内核](https://github.com/RuiningWANG/sglang/blob/f3c0ec271749418b9307a2295a4769508856a358/python/sglang/srt/layers/attention/linear/kda_slot_conv.py#L10) · [跨槽版热步时间线](4layer_1130/kda_tuning_1201/阶段记录.md)

## 4. 性能与精度验收

| 比较层级 | 指标与对照 | 实测 |
| --- | --- | --- |
| 四槽单卡调用 | 优化前一致版 → 跨槽版，含调用发起开销 | 短卷积 **1.3870 → 0.2367 ms**，递推 **0.4982 → 0.1182 ms**。 |
| 四槽设备单核 | 跨槽版 → 连续写入版，设备 kernel 耗时 | 历史打包 **138.459 → 5.212 µs**，下降 **96.2%**。 |
| 四槽设备卷积范围 | 同上，打包、卷积、激活等相关设备时长 | **221.894 → 88.920 µs**，下降 **59.9%**。最终 `Conv2DV2` 为 **78.219 µs**，约占该范围 **88%**。 |
| 四卡 RL 整步第一轮 | 优化前一致版 → 跨槽版，双方各 3 个热步 | **38.313 → 24.170 秒**，下降 **36.91%**。 |
| 四卡 RL 整步第二轮 | 跨槽版 → 连续写入版，正反顺序配对，双方各 6 个热步 | **23.759 → 21.884 秒**，下降 **7.89%**。两组分别节省 **3.568** 和 **0.183 秒**。 |

整步统一取未开 profiler 的 **`perf/step_time`**。每轮使用自己的配对基线，因此两轮百分比不能直接相加。四卡负载固定每步 4 道 Geo3K 题、每题 8 条回复、每条生成 512 token，使用 BF16 四层全专家权重和相同种子。训练为 PP2 / DP2 / EP2，推理为两个 TP2 / Attention DP2 / EP2 引擎。一致版开启 NPU 确定性等级 3，原生对照关闭该等级。[跨槽首轮记录](4layer_1130/kda_slots_1201/KDA跨槽优化实测.md) · [逐核原始数据](4layer_1130/kda_tuning_1201/records/decode_ops.json) · [第二轮配对数据](4layer_1130/kda_tuning_1201/records/kda_selection.json)

**原生对照有两组结论。** 交错启动的合并均值是原生 **22.507**、最终一致版 **21.884 秒/步**，但两次配对差值方向相反。另一次预热两步后连续取三步，原生 **21.288**、最终一致版 **23.730 秒/步**，最终版增加 **11.47%**。现有记录支持相对上一版一致性实现的两轮增量收益，相对原生的稳定提速和八机全层的性能收益仍待实测。[交错复测](4layer_1130/kda_tuning_1201/KDA四卡优化与原生基线复测.md) · [预热三步原生复测](4layer_1130/kda_tuning_1201/recheck/warm_recheck_163519/预热三步性能复测.md)

**精度门槛覆盖算子输出、缓存和权重更新。** 定向测试逐位比较 BF16 卷积输出与历史，以及递推输出和 FP32 状态，覆盖槽换序、真实槽 0、多个负槽、全补齐、连续 decode、前缀续接及 NPU Graph 重放。最终版两次交错启动的 8 个 Geo3K RL 步和预热复测的 5 个 RL 步均为 `logpdiff=0`。另有 3 个非零梯度诊断步保持零差，其中后两步验证前一步更新、同步后的权重。固定性能负载的四层 Geo3K 奖励均为 0，任务准确率需要单独的全层评估。[定向回归日志](4layer_1130/kda_tuning_1201/logs/optimized2_graph.log) · [非零梯度诊断](4layer_1130/kda_tuning_1201/records/selected_update.json)

下一步缩小设备端差距的直接目标是四点分组卷积。原生融合卷积范围为 **14.547 µs**，最终一致版为 **88.920 µs**，此时主要开销已从历史打包转移到 `Conv2DV2`。任何进一步融合都需先用真实层权重、宽动态范围、正负零和缓存连续写回来重现原有位模式，再进入无 profiler 的整步配对。[逐算子归因与融合筛选](4layer_1130/kda_tuning_1201/KDA四卡优化与原生基线复测.md)
