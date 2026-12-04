# GLM-5.3-Flash 双机模拟八机训推一致性实验报告

**实验日期**　2026 年 11 月 24 日  
**验收结论**　双机 16 卡使用原始 45 层、288 路由专家 BF16 权重。单个跨机 SGLang 引擎真实生成 128 条 Geo3K 回复，Megatron 对冻结轨迹独立做全模型前向评分。**155,095 个有效回复 token 的 FP32 logprob 全部逐位一致，`logpdiff=0`。** 双机验收覆盖单引擎与单个流水段内的 EP16 数值路径。八机 PP4 和四引擎在线 RL 联机验收待完成。

## 一、八机全层全量并行配置

| 项目 | 八机实跑配置 |
| --- | --- |
| 硬件与调度 | 8 台 × 8 张 NPU，共 64 卡。Slime 采用训练与 rollout 共置，两个阶段分时使用同一批卡。 |
| 模型 | `/mnt/weight/GLM-5.3-Flash-BF16`。45 个语言解码层，前 3 层为 Dense MLP，后 42 层为 MoE。每个 MoE 层有 288 个路由专家和 1 个共享专家，每 token 选 8 个路由专家。权重 BF16。 |
| Megatron 训练 | `TP1 / PP4 / CP1 / DP16 / EP16 / ETP1`。4 个流水段分别放 12、11、11、11 层，每段有 16 个 rank。每个 EP rank 持有 18 个完整路由专家。全局 batch 128，命令行 micro batch size 为 1，开启动态打包。 |
| SGLang 推理 | 4 个引擎，每引擎跨 2 台机器，共 16 卡。单引擎 `TP16 / DP16 / EP16`，开启 DP Attention 和 DP LM Head。每条 DP lane 的注意力 TP 和 LM Head TP 均为 1，普通 Dense MLP TP1。每个 EP rank 有 18 个完整路由专家，共享专家关闭融合，其投影按 TP16 分片。 |
| 推理负载 | 每引擎最多 64 个运行中请求，分块 prefill 配置为 4,096 token，折合每条 DP lane 256 token。使用实际 decode NPU Graph。 |
| Geo3K 与评分 | 每轮 16 道图文题 × 每题 8 条回答。提示词、回复、总上下文上限为 2,048、2,048、4,096 token。开启 R3 路由重放并独立计算训练侧 logprob。 |

TP、PP、CP、DP、EP 分别是张量、流水线、上下文、数据和专家并行。ETP 是专家内部张量并行。rank 是通信组内的进程编号，DP lane 是引擎内承载请求及其注意力状态的数据并行分组。训练侧每个流水段的 EP16 使用该段同一批 16 张卡。推理侧的 TP16、DP16 和 EP16 也在同一引擎的 16 个 rank 上组织，所以卡数分别按 `4 个流水段 × 16` 或 `4 个引擎 × 16` 计算。

[八机实际启动命令](<多机真实模型/20261120/20261121_054516_full288_c2adapt_layertrace/command.sh>) · [八机 Step 0 原始日志](<多机真实模型/20261120/20261121_054516_full288_c2adapt_layertrace/node21/launcher.log>)

## 二、为什么用双机，以及双机如何复现八机路径

### 由缩比原型推进到真实 EP16

| 阶段 | 已覆盖的数值路径 | 促成下一阶段的差异 |
| --- | --- | --- |
| 全层 16 专家以小验大 | 45 层、16 路由专家，训练 `PP4 / EP2`，单个推理引擎 `TP8 / DP1 / EP1`。已通过自身配置的长序列和更新后验收。 | 实际八机每层有 288 个路由专家，推理为 DP16 和 EP16。原型没有覆盖跨节点的 16 路专家归并。 |
| 单机 32 专家并发模拟 | 保留四推理引擎，每引擎 2 卡、`TP2 / DP2 / EP2`，训练 `PP4 / EP2`。每条 DP lane 保留相同名义请求预算，并验证了 EP2 聚合和实际权重更新。 | 每个 rank 有 16 个路由专家，接近真实配置的 18 个；归约参与者仍只有 2 个。EP2 结果不足以判断 16 路部分和在跨节点、等长和不等长 token 分片下的舍入行为。 |
| 八机真实全模型 | 全量 288 专家和真实 RL 拓扑。归档 Step 0 的 `train/train_rollout_logprob_abs_diff` 为 **0.0255287848**，层探针在首个 MoE 层的注意力端与层输出端之间观察到偏差。 | 八机连续可用机时有限，需要用更少的卡多次重放同一计算边界，以分离专家局部计算、通信行为和持有 token 的 DP lane。 |

[前期缩比与八机归档](<GLM5.3-flash报告1123.md>) · [双机复现与路径核对](<多机真实模型/20261124/双机EP16/双机EP16复现与路径核对.md>)

### 双机保留的拓扑和取舍

```mermaid
flowchart TB
  subgraph A[八机 64 卡]
    direction LR
    A1[推理阶段：4 个跨机引擎，各 16 卡]
    A2[训练阶段：PP4，各流水段 16 卡 EP16]
    A1 -->|在线 rollout 数据| A2
  end
  subgraph B[双机 16 卡分阶段运行]
    direction LR
    B1[一个真实 SGLang 引擎：TP16 / DP16 / EP16]
    B2[冻结 128 条回复的 token、R3 路由与推理评分]
    B3[真实 Megatron 前向：PP1 / DP16 / EP16]
    B1 --> B2 --> B3
  end
  A1 -.->|保留一个完整引擎，四组请求依次运行| B1
  A2 -.->|保留每段的 EP16 宽度，45 层移入一个段| B3
```

1. **保留一个完整的 16 卡推理引擎。** 两机各 8 卡具备与八机单个引擎相同的 rank 数、跨主机形态和每 rank 专家分片。最终轮在两节点各核对了 491 项 SGLang `ServerArgs`，相对八机归档仅网络端点不同。把原来分配给四个引擎的 `37 / 24 / 30 / 37` 条请求依次送给这一个引擎，沿用归档的图文输入和逐请求输出长度，记录本轮实际生成的 token、R3 路由和 FP32 logprob。
2. **保留训练流水段内的专家分布，合并流水段。** 双机 Megatron 使用 `TP1 / PP1 / CP1 / DP16 / EP16 / ETP1`。45 层顺序不变，同一组 16 个 rank 依次运行全部层。每个 MoE 层的 288 个路由专家仍按每 rank 18 个分布，真实执行 EP16 通信。八机中也是每个流水段的 EP 组在该层内部完成专家聚合，因此可以用 PP1 隔离验证这段计算。PP4 的流水段间激活传输和调度留到联机验收。
3. **先生成，再用同一批卡做冻结训练前向。** SGLang 完成生成后，Slime 重载冻结轨迹，Megatron 独立计算评分。作业执行三个 microbatch，前向诊断模式移除了分布式数据并行（DDP）梯度缓冲与优化器。这样在 16 张卡上保留完整权重和 16 路 MoE 通信，并节省继续定位数值差异所需的八机机时。

[推理参数差异审计](<多机真实模型/20261124/双机EP16/all_logs/20261124_dual_full288_serve_ordered19/runtime-path-check.json>) · [实际生成轨迹清单](<多机真实模型/20261124/双机EP16/all_logs/20261124_dual_full288_serve_ordered19/r3-fixed-length/manifest.json>) · [训练前向启动命令](<多机真实模型/20261124/双机EP16/all_logs/20261124_dual_full288_train_ordered20/command.sh>)

## 三、修改、定位与实际验收

### 3.1 代码改动与迭代过程

| 修改位置 | 做了什么 | 为什么改、观察到什么 |
| --- | --- | --- |
| Megatron MoE 前向的 EP16 局部计算 | 汇集各 rank 的 token 输入，检查专家分片编号，每 rank 使用本地 18 个路由专家。将共享专家 gate/up 的输出维和 down 的输入维按 16 份切分，使用相应 rank 的切片。归约前先在 BF16 形成 `路由专家局部结果 × 2.5 + 共享专家局部结果`。 | 先对齐各 rank 交给通信的部分和，包括专家归属、投影分片、缩放及舍入位置。首个 MoE 的跨 rank 探针验证了局部边界，但全模型在 BF16 HCCL 归约下仍有 `logpdiff=0.0316585662`。[训练侧实现](<多机真实模型/20261124/双机EP16/diagnostics/ep16_training_candidate.py>) |
| SGLang 实际 MoE 归约入口与 FP32 中间版 | 最初挂到通用 communicator 的修改没有命中实际路径。随后将生效范围限定在 `MHCCommunicateSummableTensorPairFn._scatter_hidden_states` 内的目标 TP 通信组，覆盖等长和不等长分支。中间版训练与推理均将 BF16 局部贡献转为 FP32，再做 HCCL ReduceScatter，最后转回 BF16。 | 修复调用位置后，在真实 prefill 和 decode 路径命中，冻结评分降至 `0.0069070889`。对于同一 156 token 输入，DP12 和 DP13 在探针标记为 `32` 的层拥有相同的 16 份 BF16 局部贡献，DP13 的 FP32 HCCL 结果转回 BF16 后仍与固定顺序参考差 1 个元素。这表明升精后，加法顺序仍会影响最终舍入。[推理接入](<多机真实模型/20261124/双机EP16/diagnostics/sglang_wide_moe_reduce.py>) · [归约边界审计](<多机真实模型/20261124/双机EP16/all_logs/20261124_dual_full288_boundary_diag18/actual-mhc-order-audit.json>) |
| 训练与推理共用固定源 rank 顺序归约 | 保留 rank 内 BF16 计算。用 `torch.distributed.all_to_all_single` 的可变长度切分（AllToAllV）发送 BF16 部分和。每个目的 rank 按源 rank `0 → 15` 取出贡献，顺序做 FP32 加法，最后转回一次 BF16。 | HCCL 负责把贡献送到 token 的所属 rank，两端自行执行相同加法序列。真实双机通信中，等长和不等长各有 16/16 个接收端与独立参考逐位相同，并覆盖零 token 的接收端。正式评分恢复每条 lane 256 token 的原始 prefill 分块。[共用归约实现](<多机真实模型/20261124/双机EP16/diagnostics/ordered_moe_reduce.py>) · [双机通信审计](<多机真实模型/20261124/双机EP16/all_logs/20261124_dual_full288_probe07/ordered-alltoall-audit.json>) |

ReduceScatter 将求和与按目的 rank 分发合成一步。最终版拆开这两个动作。若 `pᵣ(t)` 是源 rank `r` 对 token `t` 的 BF16 局部贡献，AllToAllV 把 `p₀(t)…p₁₅(t)` 发到 `t` 的所属 rank，然后按固定顺序计算 `BF16(((FP32(p₀) + FP32(p₁)) + …) + FP32(p₁₅))`。这既固定了 FP32 加法的结合顺序，也固定了最后一次 BF16 舍入的位置。当前实现依赖两端的逻辑专家归属和 rank 内局部贡献相同。

### 3.2 三轮验收结果

三轮各用 128 条实际生成的 Geo3K 回复，均覆盖 155,095 个有效回复 token。每轮结束后冻结该轮生成轨迹。R3（Rollout Routing Replay，rollout 路由重放）为训练复验提供生成时的专家选择记录，SGLang rollout 和 Megatron 前向各自计算 FP32 logprob。`logpdiff` 取每条回复的有效 token 绝对误差均值，再对 128 条回复取均值。逐位比较另行计数。

| 验收项 | EP16 局部对齐 + BF16 HCCL | FP32 HCCL ReduceScatter | AllToAllV + 固定顺序 FP32 累加 |
| --- | ---: | ---: | ---: |
| 样本平均 `logpdiff` | 0.0316585662 | 0.0069070889 | **0** |
| FP32 logprob 位差 token 数 | 143,547 | 68,405 | **0** |
| 首个回复 token 逐位一致 | 0 / 128 | 114 / 128 | **128 / 128** |
| 整条回复逐位一致 | 0 / 128 | 48 / 128 | **128 / 128** |

最终版的 token 平均绝对差和最大绝对差均为 **0**。回复第 513 个 token 及以后有 **91,312 / 91,312** 个有效位置逐位相同。上下文达到 2,048 token 后，有 **6,055 / 6,055** 个有效位置逐位相同。

各轮的采样序列可能变化。另从最后两轮取出完整生成 token 序列相同的 **55 条回复、49,278 个有效 token** 做配对，位差数由 **13,634 降为 0**，样本平均 `logpdiff` 由 **0.0040136654 降为 0**。这组结果在相同生成轨迹上验证了归约实现的改动效果。

[BF16 版审计](<多机真实模型/20261124/双机EP16/all_logs/20261124_dual_full288_forward08/training-forward-audit.json>) · [FP32 HCCL 版审计](<多机真实模型/20261124/双机EP16/all_logs/20261124_dual_full288_train_mhc16/training-forward-audit.json>) · [最终版审计](<多机真实模型/20261124/双机EP16/all_logs/20261124_dual_full288_train_ordered20/training-forward-audit.json>) · [相同轨迹配对审计](<多机真实模型/20261124/双机EP16/all_logs/20261124_dual_full288_train_ordered20/matched-training-cohorts-audit.json>)

### 3.3 运行路径与待验范围

| 项目 | 记录 |
| --- | --- |
| 服务器工作区 | `/mnt/share/w00876333/glm5.3/20261124_dual_node_ep16`，本次双机适配在 `diagnostics/`。 |
| 最终作业 | 推理 `20261124_dual_full288_serve_ordered19`，训练前向 `20261124_dual_full288_train_ordered20`，日志位于工作区 `all_logs/`。 |
| 最终数值路径 | 两端 `GLM53_DUAL_ORDERED_MOE_REDUCE=1`，推理从 MHC MoE scatter 入口接入，训练以 `GLM53_DUAL_EP16_CANDIDATE=1` 接入 EP16 前向候选。Megatron 前向使用 NPU 确定性等级 3。 |
| 已通过 | 双机全层全专家独立评分，单引擎真实 prefill 和 decode Graph，跨主机 EP16 等长、不等长和空接收端通信。 |
| 待八机验证 | PP4 段间传输与 microbatch 调度，四引擎同时运行下的请求、缓存和路由分布，完整 RL 反向、非零参数更新与训推权重同步。最终实现的八机端到端性能与模型质量也需单独测量。 |
