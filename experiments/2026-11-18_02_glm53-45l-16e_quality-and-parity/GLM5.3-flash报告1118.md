# GLM-5.3-Flash 以小验大训推一致性

更新于 2026-11-18。面向需要在 Ascend 上对齐 Megatron 训练与 SGLang rollout 的同事。

**当前达成范围**是 GLM-5.3-Flash 全 45 层、16 个路由专家、BF16 的原型模型。在真实 Geo3K 图文数据上，原配置 TP8、NPU Graph 和 Radix 开启时，更新前后两步均达成 `logpdiff=0`，覆盖 28,453 个有效回复 token。KDA 合批优化后，同一验收流程再通过，覆盖 22,996 个有效回复 token。[第 21 次严格验收][gate21] · [KDA 合批验收][gate03]

## 一、以小验大的路线

| 阶段 | 模型和输入 | 验证目标 | 已完成结果 |
| --- | --- | --- | --- |
| 4 层定位 | 前 4 层，保留 288 个路由专家，BF16。合成文本，2 张 NPU。 | 保留 KDA、稀疏注意力、稠密 MLP 和 MoE 的代表性路径。用可控的短输入逐个定位算子差异，再增加生成长度。 | 短、较长两组共 704 个有效回复 token 逐位一致。已对齐训练算子、评分和 SGLang 的 prefill/decode。 |
| 全层图文验收 | 原型 45 层、16 个路由专家，BF16。真实 Geo3K 图文，8 张 NPU。 | 恢复完整层深、流水线并行和图像输入。检验权重同步之后是否仍然一致。 | 迁移 4 层所得对齐路径后，额外修复 **ViT 残差与 RMSNorm**、**训练侧 KDA 的 Q/K/V 短卷积**。64 和 256 token 两档均通过。 |
| 全层长序列 TP8 | 延用全 45 层、16 个路由专家的 BF16 检查点和真实 Geo3K，恢复原脚本的 TP8、NPU Graph、Radix。 | 在回复上限 2,048 token 下比较训练、prefill 重算和真实 rollout 三路，覆盖第一次权重更新并同步。 | 第 21 次复跑通过两步验收，KDA 合批优化随后完成独立复验。 |
| 更大目标配置 | 目标层深、专家数和部署并行度，以计划中的生产配置为准。 | 用同样的逐位验收流程检查实际负载及性能。 | 待验证。已有两档模型分别覆盖了代表性算子和全层图文流程，扩大专家规模或更换并行度时需重新验收。 |

减层和全层使用各自的 BF16 检查点。4 层模型用于排查算子，45 层减专家模型用于验证这些计算在完整图文流程和更新后权重下的组合效果。 [4 层实现][four] · [11 月 17 日全层报告][old]

## 二、全层减专家模型的实测结果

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
- **测量口径**以真实 rollout 返回的 FP32 logprob 为推理侧证据，以 Megatron 带梯度的 actor 前向为训练侧证据。分别保存两端分数、token ID 和有效回复 mask，检查位模式和绝对差，同时核对原生指标及梯度范数。本次 45 层配置开启 `--use-rollout-logprobs`，它用于设置 loss 的旧策略分数，当前训练分数仍由 Megatron 自己的 logits 独立计算。4 层阶段另行验收了旧 logprob 的无梯度重算。

### TP8 逐步验收

| 版本 | 训练步 | 回复条数 | Prompt tokens | 有效 Response tokens | 合计 tokens | 原生 `logpdiff` | 三路位差 token / 最大绝对差 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| 第 21 次对齐 | 0 · 初始权重 | 64 | 16,832 | 13,850 | 30,682 | 0.0 | 0 / 0.0 |
| 第 21 次对齐 | 1 · 首次权重同步后 | 64 | 10,016 | 14,603 | 24,619 | 0.0 | 0 / 0.0 |
| KDA 合批优化 | 0 · 初始权重 | 64 | 16,832 | 11,885 | 28,717 | 0.0 | 0 / 0.0 |
| KDA 合批优化 | 1 · 首次权重同步后 | 64 | 10,016 | 11,111 | 21,127 | 0.0 | 0 / 0.0 |

每步 8 题，每题采样 8 条回复。Prompt tokens 按 64 条实际请求累计，logprob 逐位审计统计有效回复 token。第 21 次的真实长样本含 359 个 prompt token 和 2,048 个回复 token，45 层共 90 个输入输出边界逐位一致。合批版也通过 90 个层边界检查。两版均完成实际反向和首次优化器更新。合批版另有一个 Indexer 内部诊断字段缺失，覆盖详见归档。 [第 21 次逐样本记录][rows21a] · [第 21 次更新后记录][rows21b] · [合批版逐样本记录][rows03a] · [合批版更新后记录][rows03b] · [诊断覆盖][coverage]

## 三、算子与计算结构修改

下表按引入阶段记录算子与数值结构修改。早期代码位置按实验快照的相对路径标注。

本表的实现位置均链接到 GitHub 的 `20261118_zero_mismatch` 分支。本文中的 Ascend 数值、精度和性能来自服务器归档实验。源码迁移版已通过静态检查、KDA 短卷积 CPU 回归和归档评分复算，Ascend 实机复验待完成。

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

**反向计算。** KDA 递推、短卷积、门控 RMSNorm、MoE、分页 SFA 和共享评分等用 `ServingValue` 返回对齐前向值，把上游梯度传给原训练计算图。KDA 递推由 AscendC `chunk_kda_bwd` 算梯度，短卷积由 `npu_causal_conv1d_bwd` 算输入和权重梯度。ViT 拆分 AddRmsNorm、MLA RMSNorm 等直接使用 PyTorch/torch_npu autograd。Megatron 激活重算负责重建训练前向和中间量，梯度仍由相应原生反向计算。 [前向值与梯度桥接][ops] · [KDA AscendC 反向][kda-bwd] · [合批实现][grouped] · [Indexer 回放证据][idx]


## 四、验证计划与实际实施顺序

1. **建立可追踪的 4 层基线。** 选含 KDA、稀疏注意力、稠密 MLP 和 MoE 的最小层段。使用固定 BF16 权重，从短合成文本开始。先验证同一个请求单跑与混批、prefill 与 decode，再比较 Megatron 和 SGLang。每次改变一个算子，用固定输入核对该算子及下游层输出。
2. **迁移到完整层深和真实图文。** 保留原型 45 层、16 专家的检查点，运行真实 Geo3K。固定样本、token、图片张量和 grid，再分别比较 ViT 输出和解码器层边界。实际在两端发现融合残差归一化的数值路径不同，先对齐 ViT。
3. **必须跨过权重同步点。** 只对齐 ViT 时，更新前是 0/13，但第一次权重同步后仍有 **72/93** 个位置不一致。该对照的原生 `logpdiff=0.00904659`，按有效 token 汇总为 `0.00609456`，两种统计口径分别保存。用相同生成序列做 prefill 回放，两轮共 106 个已记录位置逐位一致，先把问题范围缩到训练前向。
4. **找首个差异，修复并重跑。** 比较带图样本的 ViT 特征，再逐层找第一次差异。实际定位到第 37 层，进一步拆 Q/K/V 投影和短卷积，最终只对齐短卷积的前向。重跑 64 档，通过首轮和更新后两轮，保存全部层边界和逐 token 日志。
5. **扩大生成覆盖后再验收。** 用相同模型和对齐路径把回复上限提至 256，检查第一、第二次权重同步后的新 rollout。每轮同时验证原生 `logpdiff=0`、FP32 位差为 0、最大绝对差为 0，以及训练更新、同步和作业正常完成。辅助回放异常保留样本和错误日志，主验收使用其真实生成分数。
6. **恢复原脚本 TP8、Graph 和缓存。** 先对齐八分片投影、训练 Indexer、分页 SFA 和最终评分。用真实长样本比较训练、prefill 重算、实际 decode 的共同边界。定位到 Decode Indexer 权重投影后，复用 prefill 投影，重新执行优化器更新前后的两步全批验收。
7. **在同一题集上验证精度。** 固定初始 checkpoint、采样和评分口径。原生测三轮，一致性测一轮，按约定以原生最低一轮为基准。原始命令、环境及评分回执已归档。
8. **降低 KDA 调用开销并重跑。** 合并彼此独立的递推和 decode 短卷积请求，在真实变长输入、Graph padding、Radix 状态快照上回归，再跑两步完整数值验收。固定负载的整模型 A/B、逐项性能归因和 100 步长跑列为后续验收。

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

## 六、Geo3K 精度测试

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

## 七、KDA 性能优化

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

TP8 原生三步端到端框架 step time 分别为 **467.451、140.802、133.061 秒**。首步包含首次扩展加载与构建。优化版三步和固定输出长度的整模型 A/B 在本报告所用归档中仍待完整验收。性能对照按同一批请求、相同输出长度、并行和缓存配置执行；后续完成算子归因及 100 步长跑。[原生三步结果][native3] · [严格复跑报告][strict]

TP8 运行入口见 [GitHub 启动脚本][gh-launch]。

## 九、原始证据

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
| 4 层实验与代码细节 | 同一文档目录的 [减层4层训推一致性实现.md][four] |
| TP8 第 21 次正式验收 | [formal-gate.json][gate21] |
| TP8 KDA 合批正式验收、诊断覆盖 | [formal-gate.json][gate03] · [coverage.json][coverage] |
| 原生三轮及一致性单轮的脚本与完整日志 | [1118 单机精度测试][evalfolder] |
| Geo3K 逐样本评分及验收 | [原生回执][nrec] · [一致性回执][arec] · [quality-comparison.json][quality] |
| KDA 单算子性能和 TP8 原生三步 | [KDA 配对计时][bench] · [原生三步][native3] |

### GitHub 分支与 PR

三个仓库的目标分支均为 `20261118_zero_mismatch`。跨仓改动按训练、推理或启动入口分别提交，以下 PR 均已合入对应仓库的目标分支。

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
[proj]: <https://github.com/RuiningWANG/sglang/blob/20261118_zero_mismatch/python/sglang/srt/hardware_backend/npu/glm53_parity.py#L10>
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
[moe-forward]: <https://github.com/RuiningWANG/slime/blob/20261118_zero_mismatch/slime_plugins/models/glm5_next/moe_parity.py#L86>
[train-logp]: <https://github.com/RuiningWANG/slime/blob/20261118_zero_mismatch/slime/utils/ppo_utils.py#L512>
[train-proj]: <https://github.com/RuiningWANG/slime/blob/20261118_zero_mismatch/slime_plugins/models/glm5_next/projection_parity.py#L20>
[train-dense]: <https://github.com/RuiningWANG/slime/blob/20261118_zero_mismatch/slime_plugins/models/glm5_next/dense_projection.py#L10>
[paged-vjp]: <https://github.com/RuiningWANG/slime/blob/20261118_zero_mismatch/slime_plugins/models/glm5_next/ascendc_sparse_attention.py#L86>
[train-grouped]: <https://github.com/RuiningWANG/slime/blob/20261118_zero_mismatch/slime_plugins/models/glm5_next/npu_backend.py#L263>
[kda-bwd]: <https://github.com/RuiningWANG/slime/blob/20261118_zero_mismatch/slime_plugins/models/glm5_next/ascendc_kda.py#L247>
[npu-train]: <https://github.com/RuiningWANG/slime/blob/20261118_zero_mismatch/slime/utils/accelerator/npu.py#L56>
[gh-eval]: <https://github.com/RuiningWANG/slime/blob/20261118_zero_mismatch/slime/rollout/glm53_geo3k_eval.py#L10>
[gh-launch]: <https://github.com/RuiningWANG/slime-ascend/blob/20261118_zero_mismatch/lh_scripts/run_glm53_train_rollout_parity.sh#L32>
[gh-eval-launch]: <https://github.com/RuiningWANG/slime-ascend/blob/20261118_zero_mismatch/lh_scripts/run_glm53_train_rollout_parity.sh#L202>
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
