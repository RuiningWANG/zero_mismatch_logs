# GLM-5.3-Flash 以小验大训推一致性

更新于 2026-11-17。面向需要在 Ascend 上对齐 Megatron 训练与 SGLang rollout 的同事。

**当前达成范围**是 GLM-5.3-Flash 全 45 层、16 个路由专家、BF16 的原型模型，在真实 Geo3K 图文数据上完成两组共五轮 rollout。首次更新前和权重同步后，**942 个有效回复 token 的训练 logprob 与生成 logprob 全部逐位一致，Slime 原生 `logpdiff` 每轮均为 0**。

## 一、以小验大的路线

| 阶段 | 模型和输入 | 验证目标 | 已完成结果 |
| --- | --- | --- | --- |
| 4 层定位 | 前 4 层，保留 288 个路由专家，BF16。合成文本，2 张 NPU。 | 保留 KDA、稀疏注意力、稠密 MLP 和 MoE 的代表性路径。用可控的短输入逐个定位算子差异，再增加生成长度。 | 短、较长两组共 704 个有效回复 token 逐位一致。已对齐训练算子、评分和 SGLang 的 prefill/decode。 |
| 全层图文验收 | 原型 45 层、16 个路由专家，BF16。真实 Geo3K 图文，8 张 NPU。 | 恢复完整层深、流水线并行和图像输入。检验权重同步之后是否仍然一致。 | 迁移 4 层所得对齐路径后，额外修复 **ViT 残差与 RMSNorm**、**训练侧 KDA 的 Q/K/V 短卷积**。64 和 256 token 两档均通过。 |
| 更大目标配置 | 目标层深、专家数和部署并行度，以计划中的生产配置为准。 | 用同样的逐位验收流程检查实际负载及性能。 | 待验证。已有两档模型分别覆盖了代表性算子和全层图文流程，扩大专家规模或更换并行度时需重新验收。 |

两阶段使用各自的 BF16 检查点。4 层模型用于排查算子，45 层减专家模型用于验证这些计算在完整图文流程和更新后权重下的组合效果。

## 二、全层减专家模型的实测结果

| 回复上限 | 验收阶段 | 实际提示长度（token） | 有效回复 token | FP32 逐位不一致 | 原生 `logpdiff` | 最大绝对差 |
| ---: | --- | --- | ---: | ---: | ---: | ---: |
| 64 | 更新前 | 265 / 398 | 13 | 0 | 0 | 0 |
| 64 | 第一次权重同步后 | 168 / 445 | 84 | 0 | 0 | 0 |
| 256 | 更新前 | 265 / 398 | 13 | 0 | 0 | 0 |
| 256 | 第一次权重同步后 | 168 / 445 | 276 | 0 | 0 | 0 |
| 256 | 第二次权重同步后 | 189 / 359 | 556 | 0 | 0 | 0 |

- 64 档共 97 个有效回复 token。256 档共 845 个有效回复 token、12 条回答，其中 3 条达到 256 token 上限。两组均完成有效训练更新和权重同步，Ray 状态为 `SUCCEEDED`，退出码为 0。
- **辅助 prefill 回放**中，256 档有 11 条回答共 811 个有效 token 与真实 decode 逐位一致。另 1 条 34-token 回答因多模态位置编码长度 392/393 不匹配，回放返回 HTTP 500。该条回答已纳入真实 rollout 对训练前向的主验收，34 个有效 token 全部相等。
- **测量口径**以真实 rollout 返回的 FP32 logprob 为推理侧证据，以 Megatron 带梯度的 actor 前向为训练侧证据。分别保存两端分数、token ID 和有效回复 mask，检查位模式和绝对差，同时核对原生指标及梯度范数。本次 45 层配置开启 `--use-rollout-logprobs`，它用于设置 loss 的旧策略分数，当前训练分数仍由 Megatron 自己的 logits 独立计算。4 层阶段另行验收了旧 logprob 的无梯度重算。

## 三、算子与计算结构修改

表中「沿用」表示在 4 层阶段完成对齐后，迁移到 45 层验收；「新增」表示在 45 层真实 Geo3K 流程中定位并完成的修复。位置列相对于服务器的 45 层实验归档根目录。

| 修改类 | 阶段 | 具体修改 | 目的与修改后效果 | 实现位置 |
| --- | --- | --- | --- | --- |
| **ViT 残差相加与 RMSNorm** | **全层新增** | 将训练 ViT 的融合 `npu_add_rms_norm` 替换为与 SGLang 一致的两步计算。先以 BF16 执行 `x + residual`，再对相加结果单独执行 `npu_rms_norm`，并保留同一个加法结果作为下一次残差输入。 | 固定加法边界和舍入位置，避免视觉特征在进入文本解码器前分叉。真实运行中，更新前后的图像特征逐位一致。更新前的首轮 13 个回复位置随之归零。 | `overlay/ascend_bi_ops.py` 的 `npu_add_rms_norm_batch_invariant` |
| **训练 KDA 的 Q/K/V 短卷积** | **全层新增** | 保持 Q/K/V 线性投影，拼接投影结果与三路 depthwise Conv1d 权重。按 packed 序列边界逐条运行 SGLang 的 `causal_conv1d_fn_native(..., activation="silu")`，随后拆回 Q、K、V。反向继续通过训练端原生 AscendC 卷积。 | 第一次权重同步后，前 36 层边界仍一致。第 37 层（索引 36）卷积后的递推 Q 首次出现差异，涉及 509 个位置中的一个图像 token。修复后追踪样本的 45 层共 90 个输入、输出边界均逐位一致，64 和 256 档的真实训推全部归零。 | `overlay/shared_training_kda_inputs.py` |
| **训练 KDA 递推** | 4 层沿用 | 训练侧按 packed 序列边界将 Q/K/V、gate 与原始 `beta_logits` 交给 SGLang 的递推核。独立序列从零开始，递推状态用 FP32。前向值对齐，反向沿用训练侧 KDA。 | 统一 beta 处理、递推顺序和状态精度。4 层固定 50 token 回放中，KDA 核心逐位一致。 | `overlay/shared_training_kda.py` |
| **KDA 输出门控 RMSNorm** | 4 层沿用 | 前向复用 SGLang 的 `rms_norm_gated`，统一 RMSNorm 与 sigmoid 门控的计算路径。原生训练实现提供反向。 | 补齐 KDA 递推之后的数值路径。4 层回放中，核心一致后残留的 KDA 注意力输出差异归零。 | `overlay/shared_training_kda.py` 的 `install_gated_norm` |
| **稀疏注意力 Q/KV RMSNorm** | 4 层沿用 | 对 NPU BF16 输入，训练侧的 Q、KV 投影归一化采用与推理相同的 `torch_npu.npu_rms_norm`。 | 固定相同注意力输入时，4 层模型的稀疏注意力有 1 个输出位置存在差异，改后为 0。 | `overlay/shared_training_kda.py` 的 `install_mla_norm` |
| **SwiGLU** | 4 层沿用 | 在 BF16 输入上对 gate 与 up 分别做与 SGLang 一致的 clamp，再调用 `torch_npu.npu_swiglu`。 | 对齐中间精度与激活顺序。4 层固定回放中，第 0 层稠密 MLP 的 2 个差异位置归零。 | `overlay/sitecustomize.py` 中的 `swiglu` 实现 |
| **MoE 路由、专家矩阵乘和合并** | 4 层沿用 | 对齐 BF16 路由投影及 NPU sigmoid/top-k。前向使用当前 EP 分片权重，按 SGLang 路径做分组矩阵乘和 SwiGLU。在第二次投影后用路由权重归并，再缩放并加共享专家输出。保留原生 Megatron MoE 反向。 | 路由投影舍入可能改变 top-k，合并和缩放的次序也会改变 BF16 结果。4 层回放中 FP32、BF16 投影有 3/50 个位置选中不同专家，对齐后 50 个 MoE 输出全部相等。 | `overlay/shared_training_moe.py` |
| **token logprob** | 4 层沿用 | 在 NPU、TP=1 时，用训练自身的 logits 执行与 SGLang 相同的 NPU 批次不变 log-softmax，再 gather 同一个已生成 token 的分数。梯度和熵走原评分路径。 | 消除词表归约算法引入的最后一点误差。4 层的同 logits 对照中原评分有 1/49 个位置不同，对齐后全部相等。 | `overlay/shared_training_scoring.py`、`overlay/ascend_bi_ops.py` |
| **SGLang KDA prefill 与 decode** | 4 层沿用 | prefill 按请求用同一递推核，状态以 FP32 存入请求槽。增量解码逐请求复用 prefill 卷积并单独递推，每步读写对应的卷积和 SSM 缓存槽。 | 统一同一段 token 分块处理与逐 token 处理的数值路径。4 层长回复的 decode 差异据此归零。45 层 Geo3K 的辅助回放中，256 档成功回放的 811 个有效回复位置与真实 decode 全部相等。 | `overlay/sglang_kda_per_sequence.py` |

采用原生反向的项目对齐的是**前向数值**。验收记录了优化器确实执行和权重确实同步，统计指标是前向 logprob 的一致性。

## 四、验证计划与实际实施顺序

1. **建立可追踪的 4 层基线。** 选含 KDA、稀疏注意力、稠密 MLP 和 MoE 的最小层段。使用固定 BF16 权重，从短合成文本开始。先验证同一个请求单跑与混批、prefill 与 decode，再比较 Megatron 和 SGLang。每次改变一个算子，用固定输入核对该算子及下游层输出。
2. **迁移到完整层深和真实图文。** 保留原型 45 层、16 专家的检查点，运行真实 Geo3K。固定样本、token、图片张量和 grid，再分别比较 ViT 输出和解码器层边界。实际在两端发现融合残差归一化的数值路径不同，先对齐 ViT。
3. **必须跨过权重同步点。** 只对齐 ViT 时，更新前是 0/13，但第一次权重同步后仍有 **72/93** 个位置不一致。该对照的原生 `logpdiff=0.00904659`，按有效 token 汇总为 `0.00609456`，两种统计口径分别保存。用相同生成序列做 prefill 回放，两轮共 106 个已记录位置逐位一致，先把问题范围缩到训练前向。
4. **找首个差异，修复并重跑。** 比较带图样本的 ViT 特征，再逐层找第一次差异。实际定位到第 37 层，进一步拆 Q/K/V 投影和短卷积，最终只对齐短卷积的前向。重跑 64 档，通过首轮和更新后两轮，保存全部层边界和逐 token 日志。
5. **扩大生成覆盖后再验收。** 用相同模型和对齐路径把回复上限提至 256，检查第一、第二次权重同步后的新 rollout。每轮同时验证原生 `logpdiff=0`、FP32 位差为 0、最大绝对差为 0，以及训练更新、同步和作业正常完成。辅助回放异常保留样本和错误日志，主验收使用其真实生成分数。
6. **迁移到更大目标配置。** 未来更改专家规模、TP/CP、批大小、图执行或缓存策略时，先固定输入做两端前向对照，再重做真实采样和更新后验收。性能比较固定请求、输出长度和并行配置，逐项测量确定性等级、BI 和递推路径。

## 五、实际运行配置

| 项目 | 45 层 Geo3K 验收配置 |
| --- | --- |
| 节点与软件 | `**.42.23.**`，8 张 Ascend 950DT（物理 0–7），CANN 9.2.0，Ascend 驱动 26.2.0.b020。使用既有 GLM-5.3-Flash Native CANN/Conda 环境。 |
| 权重 | BF16、45 层、16 个路由专家、top-k=8。检查点为 `/mnt/weight/GLM-5.3-moe16_geo3k/glm53_geo3k_sft/iter_0000400_bf16`。 |
| 数据 | `/mnt/share/r30009656/dataset/glm53_rl/train.jsonl`，173 条 Geo3K 图文样本。每组实际使用的回复数与 token 数见验收表。 |
| Megatron 并行 | TP=1、PP=4（12+11+11+11 层）、CP=1、EP=2、DP=2。每轮 2 个题目、每题采样 2 次，全局 batch 4、微 batch 1。 |
| 训练 | GRPO、REINFORCE，Adam，学习率 `1e-6`，冻结视觉权重，优化器 CPU offload，启动时核对训练与推理权重。启用 `--use-rollout-logprobs` 与 `--use-rollout-routing-replay`。 |
| SGLang | 单引擎单卡，TP=1、DP=1、EP=1，与训练同机部署。Ascend attention backend，BF16 KV cache，FP32 SSM 状态，关闭 radix cache、overlap 和 graph。 |
| 长度与采样 | prompt 上限 1,024，context 上限 2,048。回复上限 64 / 256 分两组，分别跑 2 / 3 轮。temperature=1、top-p=1，训练种子 522。 |
| 确定性 | NPU worker 调用并读回 `torch_npu.npu.set_deterministic_level(3)`，SGLang 启用 deterministic inference。 |

## 六、复跑和性能参考

在验收节点、可用的 8 张 NPU 上运行。使用新的 `phase`，保存每次独立的参数、软件环境和逐 token 日志。将 `limit=64`、`rounds=2` 即可复跑短档。

~~~bash
cd /mnt/share/w00876333/glm5.3/20261117_full_layer_16_export
limit=256
rounds=3
phase="geo3k-${limit}-repro-$(date +%Y%m%d_%H%M%S)"

GLM53_PHASE="$phase" GLM53_GEO3K_REPLAY=1 NUM_ROLLOUT="$rounds" \
  ROLLOUT_MAX_RESPONSE_LEN="$limit" bash run_aligned_geo3k.sh
/usr/bin/python3 audit_geo3k.py "$phase" > "$phase/parity-audit.json"
~~~

在固定 TP=1、同批 Geo3K 的 276 个输出 token、两边均关闭 graph 和 radix cache 的对照中，**推理整批耗时中位数由 24.255 s 增至 34.839 s**，配对增加 **43.7%**。在这组条件下，逐序列 KDA 是已测的主要开销。整步训练耗时使用单独的固定 token 对照评估。详见归档中的 `performance_20261117/PERFORMANCE_REPORT.md`。

## 七、原始证据

45 层服务器归档根目录为 `/mnt/share/w00876333/glm5.3/20261117_full_layer_16_export/`。各阶段 `jobs/` 保存实际提交的 `command.sh`、`runtime-env.json`、Ray 终态和驱动端日志。验收代码校验和记录在阶段目录下的 `code-at-launch.sha256`。

| 证据 | 归档根目录下的相对路径 |
| --- | --- |
| 64 档真实训推逐轮审计 | `geo3k-64-kda-conv-01-node4223/parity-audit.json` |
| 256 档真实训推与辅助回放审计 | `geo3k-256-kda-conv-01-node4223/parity-audit.json` |
| ViT 对齐后、KDA 短卷积修复前的对照 | `geo3k-64-vit-aligned-01-node4223/parity-audit.json` |
| 更新前后的真实 ViT 特征 | `geo3k-64-postupdate-trace-01-node4223/vit-diff.json` |
| KDA 投影和卷积输入对照 | `geo3k-64-kda-conv-01-node4223/diagnostics/kda-input-diff.json` |
| 修复后更新权重的 90 个层边界 | `geo3k-64-kda-conv-01-node4223/layer-trace-rollout-1/layer-diff.json` |
| 数据与检查点清单 | `preflight/inputs.json` |
| 4 层实验与代码细节 | 同一文档目录的 [减层4层训推一致性实现.md](减层4层训推一致性实现.md) |
