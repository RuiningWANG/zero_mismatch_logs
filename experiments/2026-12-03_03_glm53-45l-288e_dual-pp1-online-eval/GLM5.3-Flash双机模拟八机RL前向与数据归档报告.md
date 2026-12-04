# GLM-5.3-Flash 双机模拟八机全层 RL 前向与数据归档

双机方案用 **2 台服务器、16 张 Ascend 950DT**，保留 **45 层、288 路由专家、原始 BF16 权重**。推理运行一个与八机同宽的 SGLang 引擎，训练侧用 Megatron `PP1 / EP16` 顺序执行全层。**冻结前向**固定权重和真实生成轨迹，验证逐 token 数值。**双机在线 RL**在同样的硬件拓扑上增加真实反向、限定参数更新和推理权重同步。[双机与八机拓扑对照](GLM5.3-Flash并行策略与双机冻结前向验证报告.md)

## 1. 两机保留了什么

| 侧别 | 八机正式配置 | 两机模拟配置 |
| --- | --- | --- |
| SGLang 推理 | 4 个引擎，每个跨 2 台机器、16 卡 | 保留 1 个真实引擎。`TP16 / Attention DP16 / EP16 / model DP1`，Attention TP1，开启 DP LM Head 和视觉编码 DP。 |
| Megatron 训练 | `TP1 / PP4 / CP1 / DP16 / EP16 / ETP1`，45 层分成 `12 / 11 / 11 / 11` | `TP1 / PP1 / CP1 / DP16 / EP16 / ETP1`，同一个 16 卡组依次执行全部 45 层。 |
| MoE 层 | 每个流水段用实际 EP16，各 rank 持 18 个完整路由专家 | 保留 16 rank 专家归属、本地专家计算、跨机交换和归约顺序。 |

双机用第 **12、23、34、45 层**的输出对应八机 PP4 的段末，便于找到首次数值差异。双机各层在同一流水段执行，先算出上一层的激活，再直接送进下一层。八机的段间 P2P、微批交错和四引擎并发在正式八机作业中验收。[冻结回放实跑记录](多机真实模型/20261124/双机EP16/双机EP16复现与路径核对.md) · [Megatron PP 和 EP 定义](https://docs.nvidia.com/megatron/parallelism-guide)

## 2. 权重怎么存储、加载和使用

**持久化来源**是共享盘的 BF16 检查点 `/mnt/weight/GLM-5.3-Flash-BF16`。SGLang 从该检查点加载推理布局。Megatron 由 HF 检查点装载原始权重，各 rank 构建训练布局。两侧都覆盖 45 层，各 MoE rank 只加载本地的 18 个路由专家。共有层、视觉模块、词表投影及共享专家各按对应配方放置。冻结评分和在线验收应绑定检查点版本、两侧源码版本与启动参数，以便精确对应每批分数。[双机冻结权重加载日志](多机真实模型/20261124/双机EP16/all_logs/20261124_dual_full288_train_ordered20/forward-milestones.json) · [双机启动脚本](多机记录_1126_训推一致/20261127_align8_sharedtp1_fastio_long150_01/launch_snapshot/script/run-glm5.3-flash-300B-2nodes-geo3k-npu.sh)

| 对应八机段 | 每卡 BF16 等效权重 | 双机执行方式 |
| --- | ---: | --- |
| 第 1–12 层，含输入端 | 14.14 GiB | 第一段的权重从启动时就加载到本 rank。 |
| 第 13–23 层 | 12.61 GiB | 第 12 层输出激活直接交给第 13 层。 |
| 第 24–34 层 | 12.59 GiB | 第 23 层输出激活直接交给第 24 层。 |
| 第 35–45 层，含输出端 | 13.77 GiB | 第 34 层输出激活继续计算，最后由 LM Head 评分。 |
| **双机 Megatron PP1 合计** | **53.10 GiB** | 四段权重在训练评分期间一起驻留各自 NPU 的 HBM。 |

上表按各段归档参数量乘 `2 字节/参数`计算，合计与双机日志记录的 **28,509,982,718 参数/卡**一致。该数字是 BF16 等效权重，个别 FP32 参数、图、缓存和临时缓冲另计。mHC 的前三道段末边界各有四路隐藏状态，BF16 约 **32 KiB/token**。若一个 rank 打包 4,096 token，一份边界张量约 **128 MiB**。该值是单个输出张量大小，逐段激活峰值未独立采集。[八机分段参数量日志](多机记录_1126_训推一致/20261127_align8_sharedtp1_fastio_first3_02/job-driver-glm53-full-20261127_align8_sharedtp1_fastio_first3_02.log) · [双机权重与显存日志](多机真实模型/20261126/多步训推一致性/20261126_vision_rope_e2e3_01/node23/ray/job-driver-glm53-full-20261126_vision_rope_e2e3_01.log)

**冻结评分分两次运行。** SGLang 完成真实生成并保存轨迹后，让出设备。Megatron 再从同一个初始检查点加载全层分片，只运行 forward-only。省去 DDP 梯度缓冲和优化器状态，为 PP1 的全层权重和运行缓冲留出空间。第 12、23、34 层只传递激活给下一层，权重的设备归属由加载时的 PP1/EP16 布局决定。[冻结前向启动与退出证据](多机真实模型/20261124/双机EP16/双机EP16复现与路径核对.md)

**在线 RL 使用共置和 offload。** 生成和训练在同一批卡上分时执行。生成完成后，Slime 保留 rollout 数据并释放推理显存，Megatron 恢复训练权重。训练启用 CPU optimizer offload 与 `full / uniform / 1` 激活重计算，优化器范围为 mHC 和 LM Head。更新后，训练侧让出设备空间，SGLang 恢复权重区并接收新权重，然后恢复生成所需的 KV 区。可核对的在线日志记录 SGLang 权重加载约 **51.80 GB/卡**，KV 缓存 **5.61 GB/卡**，KDA 卷积与递推状态合计 **约 1.38 GB/卡**。Megatron 唤醒后整卡约 **59 GB**，训练结束卸载前有快照为 **64.12 GB**。整卡快照包含运行缓冲，纯激活峰值仍需单独采样。[在线切换入口](slime/train.py) · [在线实跑日志](多机真实模型/20261126/多步训推一致性/20261126_vision_rope_e2e3_01/node23/ray/job-driver-glm53-full-20261126_vision_rope_e2e3_01.log)

## 3. 一轮 RL 的前向怎么执行

```text
权重 W_k + Geo3K 图文输入
      ↓
SGLang 视觉编码 → prefill → 逐 token decode → 实际回复和 rollout logprob
      ↓
按题计算 reward 与组内优势 → 整理成训练样本
      ↓
Megatron 对同一串 token 做全层前向 → 独立训练 logprob → 逐 token 对账
      ↓
在线分支计算 loss 并反向 → optimizer 更新至 W_{k+1} → 权重同步给 SGLang
```

1. **生成前向。** 每条请求先由一条 Attention DP 通道进行图像编码和 prefill。缓存中保存 BF16 KV、KDA 卷积历史和 FP32 递推状态。每次 decode 读取已有状态并生成下一 token。到 MoE 层时，token 使用 EP16 组内分片的专家，结果归并后返回本地通道。LM Head 计算词表 logits，保存实际采样 token 和它的 FP32 logprob。
2. **准备批次。** 在线双机每步取 **16 道 Geo3K 题 × 每题 2 条回复 = 32 条**。提示词上限 2,048、回复上限 2,048、总上下文上限 4,096，按真实生成长度处理。将同题回复分组，用答案与标签计算 reward，供 GRPO 计算组内优势。训练动态打包，按 `DP16` 分配样本，保留真实序列边界与有效回复 mask。
3. **Megatron 前向重算。** 输入同一条请求的 `prompt_ids + response_ids` 和图像数据，按 45 层原顺序计算。第一个回复 token 由最后一个 prompt 位置的 logits 评分，后续回复 token 由各自前一位置的 logits 评分。训练从自己的 logits 取目标 token 的 logprob。`--use-rollout-logprobs` 提供在线损失需要的旧策略分数，审计用的训练分数仍由 Megatron 独立计算。
4. **冻结模式结束于评分。** 固定权重下逐位比较训练与推理分数。11 月 24 日的旧基线实验启用 R3，用本次 rollout 记录的路由来隔离选专家的差异。11 月 26 日新基线冻结与在线实验关闭 R3，训练和推理各自路由。
5. **在线模式继续计算 loss、更新与同步。** 训练走原生反向，使用 mHC 与 LM Head 的限定参数范围。更新后的权重经同步进入推理引擎，下一轮重新生成并检查 `logpdiff`。本次前两步有非零梯度和 LM Head 参数变化，第三步用前两次更新后的权重生成，分数仍对齐。

[双机三步配置与结果](多机真实模型/20261126/多步训推一致性/20261126_vision_rope_e2e3_01/三步在线训推一致性结论.md) · [冻结评分采集代码](多机真实模型/20261124/双机EP16/diagnostics/full_old_score_audit.py)

## 4. 哪些中间数据要保存

### 4.1 每轮必存的数据

| 数据 | 建议保留字段 | 归档格式和用途 |
| --- | --- | --- |
| 运行与版本 | Run ID、两侧源码提交或哈希、权重路径和版本、实际启动配置、CANN/Conda 环境、并行组、采样种子、数据集与处理器版本 | `command.sh`、`runtime-env.json`、`source-verification.json` 及实验清单。为每一轮数据确定权重版本与执行配置。 |
| SGLang 输入与真实输出 | 请求和题组 ID、样本序号、prompt token IDs、回复 token IDs、回复长度、FP32 rollout logprob、图文输入、权重版本、有效样本状态 | 原始服务返回可按请求保存为 `sample-XXX.json`。训练可加载的样本以 `.pt` 保存。带图样本保留可还原原输入的图像和处理配置，冻结包可以直接保存 `pixel_values`、`image_grid_thw` 等处理结果。 |
| 用于训练的样本字段 | 拼接后的完整 token 序列、回复长度、有效回复 `loss_mask`、原始 reward、标签、题组与样本标识。R3 模式附当前真实轨迹的专家 ID 及路由行布局。 | 冻结作业生成 `frozen-dual-training.pt`。历史 R3 归档包含全序列的路由记录，验收脚本按模型层数和 TopK 检查形状与专家 ID。 |
| Megatron 独立评分 | 训练独立 FP32 logprob、对应 rollout logprob、完整 token IDs、回复 mask、rollout 序号、所用的 DP rank 和样本位置 | 冻结作业以 `old-policy-samples-rank-*.jsonl` 逐 rank 采集。在线采集保存 `train-N.pt`，同时保留 16 个 DP 分片与原 rollout 顺序的对应关系。 |
| 数值与运行结果 | `logpdiff`、最大绝对差、FP32 位差与首个差异位置，在线另记 reward、loss、grad norm、更新版本与 `perf/step_time` | `training-forward-audit.json`、`online-parity-comparison.json`、`step-summary.json` 和 Ray driver 日志。 |

**冻结包的实际保存顺序**是先写原始返回和逐样本摘要，再组装 `torch.save({'rollout_id': 0, 'samples': ...})` 数据文件。写到临时文件后，用 Slime 的 loader 重新加载验收，检查样本数和回复 token 总数，通过后改为正式文件名并计算 SHA-256。训练启动用 `--load-debug-rollout-data` 读取该 `.pt`。摘要用来确认两个进程看到的是同一份输入和参考 logprob，实际重放使用归档数据本身。[真实轨迹采集](多机真实模型/20261124/双机EP16/diagnostics/capture_r3_fixed_length.py) · [打包与回读校验](多机真实模型/20261124/双机EP16/diagnostics/build_frozen_dual_training.py) · [冻结包清单](多机真实模型/20261124/双机EP16/all_logs/20261124_dual_full288_serve_ordered19/frozen-dual-training.json)

**在线每轮保存 `rollout-N.pt` 和 `train-N.pt`。** 流程运行时，轨迹还通过 Slime 的 object store 从生成端交给训练端，磁盘归档供事后复算。原始 `.pt` 位于服务器运行目录的 `parity/` 下，本地归档保留脚本、日志、运行配置、指纹和审计结果。在线每次同步可按版本和 rank 保存 `weights-train-v*-r*.json` 与 `weights-serve-v*-r*.json`。这次实跑每 rank 对 **271 个受检 mHC/LM Head 张量**保存了形状、dtype 和 SHA-256，覆盖初始和三个后续同步版本。文件是权重指纹。要接着训练，还需独立保存可恢复的模型、优化器、调度器、RNG 和数据进度。本次三步作业从初始 HF 权重启动，原始 `.pt` 用于审计。[在线采集与权重指纹实现](多机真实模型/20261126/多步训推一致性/20261126_vision_rope_e2e3_01/launch/update_parity_probe.py) · [原始张量归档位置](多机真实模型/20261126/多步训推一致性/20261126_vision_rope_e2e3_01/三步在线训推一致性结论.md)

### 4.2 出现数值差异时按需保存

- **先存问题样本的段末张量。** 选同一个请求、同一个目标 token，留存视觉 embedding 和第 12、23、34、45 层的对账值。找到首次差异所在的区间后，只扩大该区间的采集范围。
- **再拆算子。** 对选中层留存 KDA 短卷积输入、指定位置的 FP32 状态、Indexer 索引、MoE TopK ID 与路由权重、各源 rank 的 BF16 部分和及归约输出。用二进制张量文件保留原 dtype，配套 JSON 记录请求、逻辑 token 位置、全局层号、rank、张量形状和有效行掩码。
- **缓存数据按用途保留。** SGLang 的全部 KV、KDA 状态和 Megatron 的全层激活通常属于运行时数据。已有相同 token、图像、权重与执行配置时，可以重新生成这些张量。定位 prefill/decode 或缓存命中差异时，再保存目标请求的页表、缓存命中长度和具体快照位置。

[逐层对账实现](多机真实模型/20261124/双机EP16/diagnostics/audit_paired_layers.py) · [MoE 中间张量采集与归约检查](多机真实模型/20261124/双机EP16/双机EP16复现与路径核对.md)

## 5. 怎么对账和判定通过

1. **核对样本身份和数据覆盖。** 用 rollout 样本位置把训练分片映射回原请求，检查完整 token IDs、回复长度、有效 mask 和参考 logprob。旧基线冻结审计还检查 16 个训练 rank 的记录是否覆盖服务端摘要清单。
2. **逐 token 比较。** 把两侧 FP32 分数按有效位置对齐，统计位模式差异和最大绝对差。`logpdiff` 按每条回复的有效 token 平均绝对差计算，再对回复取平均。首个返回 token 来自 prefill，其后按 decode 位置分桶，有助于区分首 token 和缓存续算问题。
3. **对中间层按语义编号比较。** 使用 `(请求标识, 逻辑 token 位置, 全局层号)` 匹配张量。进入 MoE 后再按源 rank 和全局行偏移匹配相同 token 的局部贡献。先对两侧本地专家输出，再核对跨 rank 的归约与共享专家相加位置。
4. **依次验收冻结和更新后策略。** 冻结时两侧权重版本固定。在线每轮用旧策略生成、训练更新，再在下一轮重新生成验证同步后的策略。恢复八机后，按实际 `PP4`、四引擎和正式负载再检查三步 `logpdiff`。

[冻结覆盖与位模式审计源码](多机真实模型/20261124/双机EP16/diagnostics/audit_full_forward.py) · [在线逐 token 审计源码](多机真实模型/20261126/多步训推一致性/20261126_vision_rope_e2e3_01/launch/compare_online.py)

| 阶段 | 实际覆盖与结果 |
| --- | --- |
| 旧基线双机冻结 | 128 条、155,095 个回复 token 逐位一致，R3 开启。 |
| 新基线双机冻结 | 32 条短回复、1,024 个 token 逐位一致，R3 关闭。 |
| 新基线双机在线 | 3 步、96 条回复、113,952 个回复 token 逐位一致。每步 32 条，`perf/step_time` 为 272.69、213.21、169.31 秒，包含诊断与归档开销。 |
| 新基线正式八机 | 恢复 PP4 和 4 个引擎，3 步、384 条回复、464,535 个回复 token 逐位一致。 |

[双机冻结和在线验收](GLM5.3-Flash双机模拟八机训推一致性报告1126.md) · [八机逐 token 审计](多机记录_1126_训推一致/20261127_align8_sharedtp1_fastio_first3_02/verification/strict-token-comparison.json)
