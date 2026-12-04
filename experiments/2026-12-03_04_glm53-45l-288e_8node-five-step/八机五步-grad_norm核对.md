# 八机全层五步的梯度范数核对

核对对象为 `rl5_1203_topo_222826`。一致版使用 `new_base_zero_mismatch_1201/src`，原生版使用 `glm5.3_flash_pr142/src`。本次只读日志、启动配置、源码及算子包，没有启动模型或占用 NPU。

**定位结论。** 差异在优化器取得裁剪前梯度时已经存在。两版的范数定义、梯度归约、裁剪阈值和日志取值一致。一致版五步全部触发裁剪，原生版五步全部保留原梯度。现有日志可以判断裁剪确实介入训练，但无法从一个全局标量还原首个异常参数或权重更新方向。

## 五步原始结果

| 日志 step | 一致版裁剪前 L2 | 原生版裁剪前 L2 | 一致版 / 原生版 | 一致版裁剪乘数 | 原生版裁剪乘数 |
|---:|---:|---:|---:|---:|---:|
| 0 | 1290.0548 | 0.299656 | 4305.1 | 0.0007752 | 1 |
| 1 | 1057.5552 | 0.175789 | 6016.0 | 0.0009456 | 1 |
| 2 | 910.3256 | 0.249012 | 3655.8 | 0.0010985 | 1 |
| 3 | 1751.7992 | 0.263832 | 6639.8 | 0.0005708 | 1 |
| 4 | 423.4540 | 0.194641 | 2175.6 | 0.0023615 | 1 |

L2 为日志中的 `train/grad_norm`。裁剪乘数按源码 `min(1, 1 / (L2 + 1e-6))` 反算。由此推算，一致版主梯度组裁剪后的 L2 约为 1，原生版为 0.176–0.300。这两列乘数及裁剪后范数均为推算值。[一致版指标及原始行号](aligned-metrics.json) · [原生版指标及原始行号](native-metrics.json)

## 计算、归约、打印和优化器

| 环节 | 两版核对结果 |
|---|---|
| 目标函数与批次 | 同为 GRPO 优势、REINFORCE 策略损失、熵系数 0、全局 batch 128。两版 actor loss 源文件、流水线调度源文件分别逐字节相同。微批与 DP 的 loss 缩放口径一致。 |
| 反向梯度同步 | 训练 TP1 / PP4 / DP16 / CP1 / EP16 / ETP1。两版均关闭按 token 计算 loss、关闭 collective 内平均。Dense 与专家梯度在归约前都使用 1/16 缩放。原生版梯度缓冲文件多出的代码是参数分片 all-gather，差异未落在梯度归约上。 |
| 范数 | BF16 模型、FP32 主梯度、分布式优化器。按参数分片取梯度，过滤共享参数和张量并行重复项。计算各分片 L2 的平方，在范数统计通信组求和后开方。本轮没有 MTP 层。两版优化器和范数实现相同。 |
| 裁剪与打印 | 分别在一致版 model.py 第 710、924 行和原生版第 706、921 行核实。Slime 打印优化器返回的裁剪前 L2。clip_grad 均为 1.0，BF16 这条路径未启用 FP16 动态 loss scaling。 |
| 权重更新 | 两版均开启 precision-aware optimizer 与 CPU optimizer offload。裁剪函数直接缩放 decoupled_grad，CPU 优化器从该梯度复制数据再执行 step。两版五步均记录有限范数和权重同步耗时，成功更新路径有断言。学习率均为 1e-6，Adam 的 β₁、β₂、ε 分别为 0.9、0.98、1e-8。 |

源码依据见[一致版训练入口](grad_norm_review/aligned/slime-ascend/slime/slime/backends/megatron_utils/model.py)、[原生版训练入口](grad_norm_review/native/slime-ascend/slime/slime/backends/megatron_utils/model.py)、[DDP 梯度缩放](grad_norm_review/aligned/Megatron-LM/megatron/core/distributed/distributed_data_parallel.py)、[优化器执行顺序](grad_norm_review/aligned/Megatron-LM/megatron/core/optimizer/optimizer.py)、[范数与原位裁剪](grad_norm_review/aligned/Megatron-LM/megatron/core/optimizer/clip_grads.py)、[CPU 优化器读入梯度](grad_norm_review/aligned/Megatron-LM/megatron/core/optimizer/cpu_offloading/hybrid_optimizer.py)。实参见[一致版配置](aligned-runtime-args.txt)和[原生版配置](native-runtime-args.txt)。

## 为什么差异能定位到裁剪前，却还不能归因到某个算子

| 线索 | 本轮证据 | 对归因的意义 |
|---|---|---|
| 在线训练样本 | 首次权重更新前，一致版和原生版的平均回答长度分别为 1208.14、1195.74 token，平均原始奖励分别为 0.74219、0.71094。首步梯度范数已相差 4305 倍。 | 可以排除前几步优化器状态积累作为首步差异的解释。两版没有共享同一批生成 token、掩码及优势，采样贡献无法单独估计。 |
| MoE 路由和反向 | 原生版 R3 开，训练回放 rollout 路由，并安装 combine 阶段的专家加权实现。一致版 R3 关，42 层 MoE 的一致性实现取 serving 前向值，反向沿本版本 Megatron MoE 图回传，跳过原生版的加权安装分支。ServingValue.backward 对传入梯度原样返回一次。 | 应优先比较相同 token、相同专家索引上的 router 和 expert 梯度。仅看 ServingValue 没有固定放大倍数，两个未经控制的运行也不能证明由 R3 单独导致。 |
| mHC 残差反向 | 两版均配置 AscendC mHC。所核对的一致版安装包调用 aclnnMhcPreSinkhornBackward，适配层将残差梯度恢复为 4×4 布局。原生版包的 autograd 入口调用 aclnnMhcPreSinkhornBackwardV2。 | 这是跨版本的反向实现差异。可在同一层固定输入和上游梯度，比较 grad_x、grad_phi、grad_alpha、grad_bias。接口版本或 reshape 本身不能证明有错误。 |
| KDA 和稀疏注意力 | 一致版部分模块同样取 serving 前向值、使用训练计算图回传。原生版启动参数另显式设了 KDA 前向和反向的 head 分块 1、64。 | 即便 loss 入口相同，参与求导的中间激活和反向实现也可能不同。目前无逐层范数支持把这几千倍差异分配给特定模块。 |

对应实现见[一致版 MoE 分支](grad_norm_review/aligned/slime-ascend/slime/slime_plugins/models/glm5_next/moe_chunking.py)、[原生版 MoE 加权](grad_norm_review/native/slime-ascend/slime/slime_plugins/models/glm5_next/moe_weighting.py)、[梯度转接](grad_norm_review/aligned/slime-ascend/slime/slime_plugins/models/glm5_next/zero_mismatch/autograd.py)、[一致版 mHC 适配](grad_norm_review/aligned/slime-ascend/slime/slime_plugins/models/glm5_next/ascendc_mhc.py)、[原生版 mHC 反向入口](grad_norm_review/native/site/cann_ops_transformer_custom/ops/mhc/mhc_pre_sinkhorn/mhc_pre_sinkhorn.py)。

## 对权重和精度的判断

- **优化器收到的梯度确实受影响。** 一致版五步都先缩小梯度再更新 Adam 的一阶、二阶矩。统一乘数保留单步梯度方向，但两版原始梯度的方向是否一致未知。Adam 更新取决于两个矩、ε 及权重衰减，无法用裁剪乘数反推实际参数变化倍数。
- **训练精度尚无定论。** 一致版五步 train_rollout_logprob_abs_diff 都是 0，只验证了这些采样 token 上训练和推理的前向 logprob。五步训练 rollout 的平均原始奖励为一致版 0.6750、原生版 0.665625。两次运行的独立验证集轮数均为 0，未配置按步保存 checkpoint 或训练梯度明细，无法用这些观测判定权重更新等价或任务精度劣化。
- **能区分根因的最小验证。** 之后获准使用设备时，同一初始权重只生成一次 rollout，冻结图像、token、packing、掩码及优势。两版先共用同一组路由，记录各 PP 段、各模块裁剪前的梯度平方和及其占全局比例，核验这些量与全局范数平方相符。对贡献差异最大的层，用相同输入和上游梯度比较参数梯度及输入梯度，再单独切换 R3。最后比较同一 Adam 初态下一步的 FP32 主权重差分范数、更新方向余弦和 BF16 实际变化参数比例，再用相同验证集评分。
