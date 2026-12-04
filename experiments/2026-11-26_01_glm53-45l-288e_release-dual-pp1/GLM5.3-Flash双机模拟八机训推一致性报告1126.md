# GLM-5.3-Flash 双机模拟八机训推一致性实验报告

**实验日期**　2026 年 11 月 26 日  
**验收结论**　新基线下，双机 16 张 NPU 使用原始 45 层、288 路由专家 BF16 权重，完成三步 Geo3K 在线强化学习（RL）。三步的 **`logpdiff` 均为 0，96 条回复、113,952 个生成 token 的 FP32 logprob 全部逐位一致**。前两步有非零梯度和 LM Head 参数变化，第三步使用第二次更新后的策略继续保持零差。训练配置为 PP1，优化器范围限定为 mHC 与 LM Head。作业正常退出，两台服务器各 8 张 NPU 均已释放。新基线的八机 PP4 与全参数更新验收待完成。

## 一、八机全层全量并行配置

下表为 11 月 26 日交付的**新基线八机启动配置**。本报告的实测数据来自第二节的双机运行。

| 项目 | 新基线八机配置 |
| --- | --- |
| 硬件与调度 | 8 台 × 8 张 NPU，共 64 卡。Slime 采用训练与 rollout 共置，训练和生成分时使用同一批卡。 |
| 模型 | `/mnt/weight/GLM-5.3-Flash-BF16`。45 个语言解码层，前 3 层为 Dense MLP，后 42 层为 MoE。每个 MoE 层有 288 个路由专家和 1 个共享专家，每 token 选 8 个路由专家。 |
| Megatron 训练 | `TP1 / PP4 / CP1 / DP16 / EP16 / ETP1`。四段分配 12、11、11、11 层，每段 16 个 rank，每 rank 持有 18 个完整路由专家。全局 batch 128，micro batch size 为 1，开启动态打包，每卡打包预算 4,096 token。 |
| SGLang 推理 | 4 个引擎，每个跨两台机器、16 卡，`TP16 / Attention DP16 / EP16`，模型副本 DP1。开启 DP Attention、DP LM Head 和视觉编码器数据并行。每条注意力 lane 的实际 TP 为 1，常规 Dense MLP TP1。共享专家关闭融合，投影按 TP16 分片。 |
| 推理缓存与计算图 | BF16 KV，FP32 Mamba 递推状态。缓存页大小和状态快照间隔均为 512 token，prefill 分块预算每引擎 8,192 token，折合每条 Attention DP lane 512 token。每引擎最多 64 个运行中请求。Prefill 走 eager，decode 启用 NPU Graph，配置 batch size 为 1、2、4、8、16、24、32、64。 |
| Geo3K 与评分 | 每轮 16 道图文题 × 每题 8 条回答。提示词、回复、总上下文上限为 2,048、2,048、4,096 token。温度 1、top-p 1、rollout seed 42，默认三轮。NPU 确定性级别 3，开启 `--use-rollout-logprobs`，关闭 R3 和 `--check-weight-update-equal`。 |
| 软件与入口 | 发布版 Conda 和 CANN 9.2.0。交付入口为 `/mnt/share/w00876333/glm5.3/new_base_zero_mismatch_1125/script/run-glm5.3-flash-300B-8nodes-geo3k-npu.sh`。 |

TP、PP、CP、DP、EP 分别是张量、流水线、上下文、数据和专家并行。ETP 是单个专家内部的张量并行。rank 是通信组内的进程编号，Attention DP lane 是承载请求及其注意力状态的分组。训练按 `4 个流水段 × 16 个 rank` 使用 64 卡。推理按 `4 个引擎 × 16 个 rank` 使用同一批卡，TP16、Attention DP16 和 EP16 在各引擎的同一组 rank 上组织。R3（Rollout Routing Replay）指训练复用 rollout 记录的专家路由。

## 二、为什么用双机，以及双机如何复现八机路径

### 由缩比原型推进到真实 EP16

| 阶段 | 已覆盖的数值路径 | 促成下一阶段的差异 |
| --- | --- | --- |
| 全层 16 专家原型 | 验证全层模型在较小专家数量下的逐 token 评分及更新后对齐。 | 八机单引擎采用跨机 Attention DP16 / EP16，每 rank 持有 18 个专家，需要保留这一实际分片与通信宽度。 |
| 单机 32 专家并发模拟 | 用四个小引擎保留多引擎调度形态，定位训练侧 EP2 聚合和舍入差异。 | EP2 只有两个规约参与者，八机真实路径每个 MoE 层包含 16 路贡献。 |
| 11 月 24 日旧基线双机 EP16 | 直接使用 45 层、288 专家，单个跨机推理引擎和训练 PP1。固定 rank 规约在 128 条回复、155,095 个生成 token 上达到逐位一致。该轮启用 R3，采用冻结轨迹评分。 | 新基线重构了 KDA、缓存和 FFN 归约入口，需要把算子与数值规则接到新的实际调用位置。 |
| 11 月 26 日新基线双机 EP16 | 先用短序列验证全层冻结前向，再以三步在线 RL 检查真实生成、训练反向、限定参数更新与权重同步。两种验证均关闭 R3。 | 八机 PP4 的段间传输、四引擎并行调度以及全参数优化器更新仍待验收。 |

### 双机保留的拓扑和取舍

```mermaid
flowchart TB
  subgraph A[八机 64 卡交付配置]
    direction LR
    A1[推理：4 个跨机引擎，各 16 卡]
    A2[训练：PP4，各段 16 卡 EP16]
    A1 --> A2
  end
  subgraph B[双机 16 卡验证]
    direction LR
    B1[一个真实 SGLang 引擎：TP16 / Attention DP16 / EP16]
    B2[Megatron：PP1 / DP16 / EP16，依次计算 45 层]
    B3[限定参数反向、更新与权重同步]
    B1 -->|真实生成与独立评分| B2
    B2 --> B3
    B3 -->|更新后的策略用于下一轮| B1
  end
  A1 -.->|保留一个完整跨机引擎| B1
  A2 -.->|保留单段 EP16 宽度| B2
```

1. **保留一个完整的跨机推理引擎。** 两台机器各 8 卡，单引擎保留 16 个 rank、18 专家每 rank 的分片、跨主机通信、实际 prefill 和 decode Graph。
2. **把训练流水段合并为 PP1。** 训练采用 `TP1 / PP1 / CP1 / DP16 / EP16 / ETP1`，45 层按原顺序在同一组 16 张卡执行。每一个 MoE 层仍保留真实 EP16 的专家分片和通信，PP4 的激活转发与微批次调度留待八机验证。
3. **按冻结前向、在线 RL 两级验收。** 冻结验收用 32 条短回复定位纯前向差异。在线验收每轮 16 道题、每题采样 2 条，全局 batch 32，使用与八机入口相同的长序列上限及缓存配置，执行三步。在线训练采用 GRPO（组相对策略优化）和 REINFORCE 策略梯度损失，Adam 学习率为 `1e-6`，weight decay 为 `0.1`，启用 CPU optimizer offload。优化器匹配 mHC（Manifold-Constrained Hyper-Connections）及 LM Head（词表投影层）参数，验收中观测到实际数值变化的是 LM Head。

## 三、修改、定位与实际验收

### 3.1 代码改动与迭代过程

交付以 Slime `00230407f1d1609c1bdfcace93358a0869232ec1`、SGLang `ce1d3470350a42edc3a2b4c95dc7bd2d8ae13017` 和 Megatron-LM `8e3b7a068d6c7db08027597258a19736d8aa2439` 为新基线。这些是迁移前的基线提交，最终训练和推理运行工作区合入一致性修改后的完整源码。下文的 Slime 相对路径以 `src/slime-ascend/slime/` 为根，SGLang 相对路径以 `src/sglang/python/sglang/srt/` 为根。

#### 从旧基线迁入的改动

| 模块 | 修改侧与方式 | 具体改动及目的 | 实现位置 |
| --- | --- | --- | --- |
| 基础 BI 算子与末层均值 | 训练侧接入推理侧已有 BI 实现 | 视觉残差相加与 RMSNorm 接入融合 BI 算子，末层 mHC 多流收缩使用 BI mean。BI（Batch Invariance，批次不变性）用于减少同一输入随批次组成改变而产生的数值差异。确定性级别 3 随配方启用。 | Slime `slime_plugins/models/glm5_next/vision.py`、`slime_plugins/models/glm5_next/zero_mismatch/final_mean.py` |
| KDA（Kimi Delta Attention） | 训练前向复用推理递推，推理两阶段统一计算路径 | 共享短卷积、门控与递推计算规则。训练按打包序列边界独立计算，推理普通 prefill 复用 decode 的递推路径，前缀状态以 FP32 保存。 | Slime `slime_plugins/models/glm5_next/zero_mismatch/kda.py`、`kda_inputs.py`；SGLang `layers/attention/linear/kda_backend.py`、`zero_mismatch/kda_radix.py` |
| Indexer 与分页稀疏注意力 | 两端共用 BI Indexer 投影，训练前向复用推理的分页稀疏注意力 | Indexer 使用相同投影和 head gate 舍入。训练以自己的 Q、KV 和稀疏索引构造分页输入，调用 `npu_sparse_flash_attention`，保留新基线融合 Q/KV 投影与原生稀疏注意力反向。 | SGLang `zero_mismatch/indexer.py`、`layers/attention/dsa/dsa_indexer_kpool.py`；Slime `slime_plugins/models/glm5_next/zero_mismatch/sparse_attention.py` |
| EP16 本地专家计算 | 训练按推理布局重组，两侧对齐激活和局部舍入 | 每 rank 计算 18 个路由专家。训练按推理布局切分共享专家，复用 NPU 路由、分组矩阵乘和限幅 SwiGLU，形成 BF16 局部贡献。 | Slime `slime_plugins/models/glm5_next/zero_mismatch/ep16.py`、`ep16_local.py`；SGLang `hardware_backend/npu/moe/activation.py` |
| EP16 跨 rank 归约 | 两端共用同一套通信与累加实现 | 将推理接入点随新基线迁到 FFN（前馈网络）出口。两端以 AllToAllV 交换 BF16 局部贡献，接收侧按源 rank 0 到 15 以 FP32 顺序求和，最后转回 BF16。 | SGLang `zero_mismatch/ordered_moe.py`、`layers/layer_boundary/exit.py`；Slime `slime_plugins/models/glm5_next/zero_mismatch/ep16.py` |
| Logprob | 两端共用 BI log-softmax | 训练和推理各自生成 logits，使用同一个 BI log-softmax，按实际回复 token 取值。推理保留发布版采样路径和 seed。 | Slime `slime/utils/ppo_utils.py`；SGLang `layers/logprob_processor.py`、`layers/sampler.py` |

固定顺序归约同时约束通信后的加法顺序和 BF16 舍入位置。若 `p_r(t)` 是源 rank `r` 对 token `t` 的 BF16 局部贡献，接收侧按 `0 → 15` 依次把贡献转成 FP32 累加，最后做一次 BF16 转换。这个实现要求两端的逻辑专家归属和各 rank 产生的局部贡献一致。

训练侧 KDA、分页稀疏注意力、EP16 MoE 及 logprob 借助 `ServingValue` 输出对齐的前向值。有梯度时，上游梯度经该桥接回到训练原生计算图，由原生算子执行反向。实现位置为 Slime 的 `slime_plugins/models/glm5_next/zero_mismatch/autograd.py`。

#### 新基线双机冻结前向新增的六处修复

| 修改位置 | 修改侧与方式 | 修复原因及效果 |
| --- | --- | --- |
| SGLang `layers/moe/fused_moe_triton/layer.py`、`layers/moe/moe_runner/ascend.py`、`zero_mismatch/moe_layout.py` | **推理路由接入。** 保留 `npu_moe_init_routing`，对已校验的 BF16 EP16 布局传入 18 个本地专家。 | `StandardDispatcher` 已将全局专家 ID 转为本地 0 至 17，并将远端路由掩码为 -1。路由计数与本地分组矩阵乘的权重范围由此一致。 |
| SGLang `hardware_backend/npu/memory_pool_npu.py`、`hardware_backend/npu/attention/ascend_dsa_backend.py` | **推理缓存与调用条件。** 为单 token 写入并压缩的 K-pool 算子预留一个环形尾缓存槽，请求索引转为 `int64`。 | 算子先写再压缩，要求环形缓冲宽度为 `index_kpool + 1`。修复后仅在满足对应 BF16 缓存契约时调用。 |
| SGLang `mem_cache/unified_cache/components/mamba.py` | **推理前缀缓存。** 先选请求结束时的实际 KDA 状态快照，再校验其长度是否对齐压缩页。 | Radix 前缀长度、递推状态与压缩页因此使用同一个 token 位置。 |
| Slime `slime_plugins/models/glm5_next/vision_attention.py` | **训练前向复用推理已有 BI 算子。** 把普通 FIA（Fused Infer Attention Score）切换为 `npu_fused_infer_attention_score_batch_invariant`。 | 修复首个视觉 embedding 偏差。训练视觉注意力保留已有显式反向。 |
| SGLang `hardware_backend/npu/attention/ascend_kda_backend.py` | **推理调度修改。** 满足条件的 BF16 decode 和普通 prefill 从 Ascend 子类转到父类已有的对齐逻辑。 | 新基线实跑命中 Ascend 子类 override，迁入的通用 KDA 对齐路径需要从这一入口调用。 |
| SGLang `models/deepseek_v2.py` | **推理跟随训练的舍入顺序。** BF16 router 分支使用 `F.linear(hidden_states, self.weight, None).float()`，先得到 BF16 矩阵乘输出，再转 FP32 做 TopK 门控。 | 同一输入探针中 Top8 专家 ID 已相同，但旧推理路径有 1 个路由权重与训练不同。统一舍入后 8 个权重全部一致，冻结评分归零。 |

冻结前向定位依次经过视觉 embedding、首个文本层 KDA、MoE 门控。归档中的样本平均差依次为约 0.08828、0.06430、0.03934，最终为 0。中间包含重新生成的轨迹，这组序列记录定位进展，各差值不用于计算单项改动的量化贡献。

#### 在线三步暴露的新问题与最终修复

| 步骤 | 尝试与观察 | 结论 |
| --- | --- | --- |
| 联机启动 | `20261126_release_e2e3_01` 在推理管理接口 `release_memory_occupation` 遇到 HTTP 403。后续运行打通了训练和 rollout 的共置内存切换。 | 管理接口认证是联机启动依赖，后续整理到公共启动器。 |
| 复现在线差异 | `20261126_release_e2e3_02` 跑完三步，step 0 为 0，step 1 和 step 2 约为 0.00248、0.00244。使用 `20261126_update_parity_02` 采集四次同步的训练和推理权重指纹，以及逐样本评分。 | 初始同步与后续三次同步中，两端各 16 个 rank 的 271 个受检张量指纹相同。差异在后续批次出现，需要继续检查输入和前向。 |
| 隔离 prefill 分块 | `20261126_update_parity_nochunk_01` 只关闭 prefill 分块，精确复现了原有非零结果。三步的 113,952 个推理生成 token 及其 logprob 相同。 | 这批样本的偏差在关闭分块时仍然存在，继续从首 token 前向向前追踪。 |
| 对齐实际视觉输入 | 核对图像传输后的 RGB、`pixel_values` 和 `image_grid_thw`，两侧一致。对照异常图像网格 `[1,32,62]`、`[1,32,68]`、`[1,18,58]`，首个数值差异出现在视觉 RoPE 的 BF16 `sin` 表，最大绝对差为 `9.5367431640625e-7`。 | 同一位置的差异通过旋转后的 Q/K 传到视觉注意力和最终评分。含异常网格的图像随之后的批次进入，以致现象出现在更新之后。 |
| 单变量验证根因 | 单卡上保持实际图像、视觉权重和其他计算不变，仅替换 RoPE 表。三个异常图像的最终视觉输出全部逐位一致，四个控制图像也逐位一致。 | 可以将修复集中在视觉位置编码表的构造和索引。 |
| 合入 Slime 视觉 RoPE | Slime `slime_plugins/models/glm5_next/vision.py` 的 `Glm5NextVisionRotaryEmbedding` 直接复用 SGLang `RotaryEmbedding`。在目标 NPU 构造完整 FP32 表，按激活 dtype 缓存为 BF16，再按相同二维位置索引和频率排列。 | **只修改训练侧前向的位置编码构造**，复用推理已有类。它是固定位置编码逻辑，未新增可训练参数。缓存为模块独享的非持久化 buffer，模型迁移设备或转换 dtype 时清空并在下次前向重建。 |
| 完整在线配对复验 | `20261126_vision_rope_e2e3_01` 使用修复后的源码完成三步。与 `20261126_update_parity_02` 对比，96 条样本的 prompt、图像、生成序列和推理 logprob 全部匹配，四个同步版本的受检权重也匹配。 | 同一 rollout 轨迹和受检权重条件下，训练复算与推理评分全部逐位一致。 |

视觉 RoPE（Rotary Position Embedding，旋转位置编码）的核心代码如下，摘出 BF16 NPU 一致性分支的表构造与索引过程。参数由视觉模型维度和推理实现决定。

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

### 3.2 验收结果

**冻结前向验收。** `20261126_release_rollout13` 真实生成 32 条 Geo3K 回复，`20261126_release_score14` 用相同的冻结权重独立评分。提示词长度为 133–373 token，每条回复 32 token。1,024 个回复 token 全部逐位一致，样本平均 `logpdiff` 和最大绝对差均为 0。

**三步在线验收。** `logpdiff` 对每条回复的有效 token 取训练端与推理端 logprob 的平均绝对差，再对该步的 32 条回复平均。修复前列采用归档的逐样本独立复算，修复后原始训练日志及逐 token 审计均为精确零。

| 在线步骤 | 参与生成的策略 | 修复前 `logpdiff` | 修复后 `logpdiff` | 逐位一致 / 生成 token | `train/loss` | `train/grad_norm` | `rollout/raw_reward` | 实测 `perf/step_time` |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 第 1 步 · step 0 | 初始同步后 | 0 | **0** | 37,531 / 37,531 | 0.00213497 | 0.08108752 | 0.75000 | 272.69 秒 |
| 第 2 步 · step 1 | 第 1 次实际更新后 | 0.0024799500 | **0** | 37,770 / 37,770 | −0.00140234 | 0.01966007 | 0.71875 | 213.21 秒 |
| 第 3 步 · step 2 | 第 2 次实际更新后 | 0.0024404027 | **0** | 38,651 / 38,651 | 0 | 0 | 0.68750 | 169.31 秒 |
| 合计 | 96 条生成回复 | — | **三步均为 0** | **113,952 / 113,952** | — | — | — | — |

| 评分阶段 | 核对 token 数 | FP32 位模式不一致数 |
| --- | ---: | ---: |
| Prefill 后的首个回复 token | 96 | 0 |
| Decode 第 1–511 个位置 | 47,745 | 0 |
| Decode 第 512 个位置及以后 | 66,111 | 0 |
| 合计 | **113,952** | **0** |

前两步均有非零 loss、非零梯度及可验证的 LM Head 权重变化。第三步的 16 道题中，11 道的两个奖励均为 `[1,1]`，5 道均为 `[0,0]`。GRPO 组内没有奖励差异，优势、loss 和梯度范数均为零。该步仍完成在线生成与评分，并验证了第二次更新后策略的一致性。三步耗时含权重指纹、样本和训练张量归档开销，受控性能对比待测。

### 3.3 运行路径与待验范围

交付根目录为 `/mnt/share/w00876333/glm5.3/new_base_zero_mismatch_1125`。下表所有相对路径均以该服务器目录为根。

| 项目 | 服务器位置与用途 |
| --- | --- |
| 完整源码 | `src/slime-ascend/slime`、`src/sglang`、`src/Megatron-LM`、`src/MegatronAdaptor`、`src/TransformerEngineNPU`。训练视觉 RoPE 的最终实现位于 `src/slime-ascend/slime/slime_plugins/models/glm5_next/vision.py`。 |
| 双机与八机启动入口 | `script/run-glm5.3-flash-300B-2nodes-geo3k-npu.sh`、`script/run-glm5.3-flash-300B-8nodes-geo3k-npu.sh`。共用的 `script/launch_common.sh` 和 `script/env.sh` 负责节点启动、管理认证与源码导入。新启动日志写到 `logs/<run-id>`。 |
| 新基线冻结验收 | `validation/20261126_dual_ep16/RESULT_final.json`、`post-router/comparison.json`（相对同一验收目录）。六份实测补丁保存在该目录的 `fix-ep16/`。 |
| 三步在线原始日志 | `validation/20261126_dual_ep16/logs/20261126_vision_rope_e2e3_01`。主日志为其下的 `node23/ray/job-driver-glm53-full-20261126_vision_rope_e2e3_01.log`。可以搜索 `train/train_rollout_logprob_abs_diff`、`perf/step_time` 和 `rollout/raw_reward`。 |
| 逐 token 数据及定位证据 | 在线作业的 `parity/` 保存原始 rollout 与训练张量及比对数据。修复前配对作业为 `validation/20261126_dual_ep16/logs/20261126_update_parity_02`，视觉 RoPE 定位和采证位于 `validation/20261126_dual_ep16/weight-update-vision-rope`。 |
| 源码与启动器交付检查 | 根目录 `source_changes.json` 登记最终 54 个文件。检查结果位于 `validation/20261126_direct_source_delivery/RESULT.json`。双机实跑使用的数值源码与交付版本逐文件核验一致。整理后的启动入口通过两节点 Shell、参数和环境检查，三步在线结果来自上述已归档作业。 |
| 已通过 | 双机全层全专家冻结评分、实际 eager prefill 和 decode Graph、跨主机 EP16、限定参数范围的真实优化器更新与推理权重同步。两台服务器的作业退出与 16 张 NPU 空闲状态已归档。 |
| 待验证 | 新基线八机 PP4 的跨段传输和 microbatch 调度、四引擎同时运行、全参数优化器更新，以及相同负载下的端到端性能和模型质量。 |
