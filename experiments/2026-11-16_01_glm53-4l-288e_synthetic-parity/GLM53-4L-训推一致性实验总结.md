# GLM-5.3-Flash 4 层 BF16 训推一致性实验总结

实验日期 2026-11-16，整理日期 2026-11-17。验收在 `**.8.21.**` 的物理 NPU 0、1 上完成。下表覆盖本次 4 层 BF16、合成文本和 24 / 64 token 回复的验收范围。

## 当前验收结论

| 验收目标 | 实际覆盖 | 逐位差异数 / 比较数 | `logpdiff` | 最大绝对差 | 状态 |
| --- | --- | ---: | ---: | ---: | --- |
| 短序列训推一致，首次更新前 | 输入 18 / 26 token，回复 24 token | 0 / 96 | 0 | 0 | 达成 |
| 短序列训推一致，首次权重同步后 | 输入 18 / 19 token，回复 24 token | 0 / 96 | 0 | 0 | 达成 |
| 较长序列训推一致，首次更新前 | 输入 136 / 270 token，回复 64 token | 0 / 256 | 0 | 0 | 达成 |
| 较长序列训推一致，首次权重同步后 | 输入 384 / 516 token，回复 64 token | 0 / 256 | 0 | 0 | 达成 |
| SGLang 推理批次不变性 | 136 / 270 / 384 / 516 token 输入，64 token 输出。比较重复单跑、2 请求混批、4 请求混批的输入与输出评分。 | 0 / 6,232 | 0 | 0 | 达成 |
| SGLang prefill / decode 一致 | 使用同四档输入，将真实 decode 的输出 token 固定后做 prefill 回放。 | 0 / 256 | 0 | 0 | 达成 |

训推各行分别核对 Megatron 的旧 logp 重算、带梯度的 actor 前向与 SGLang 真实 rollout 的有效回复 token。两个训练路径的 FP32 logp 均逐位一致。四轮真实 rollout 共覆盖 704 个有效回复 token，Megatron 原生 `train/train_rollout_logprob_abs_diff` 四轮均为 0。短序列与较长序列作业各完成两次优化器更新和同步，Ray 终态均为 `SUCCEEDED`，退出码均为 0。

## 代码修改点

代码位于归档根目录。训练和推理侧的修改均通过 `overlay/` 注入 Slime、Megatron 和 SGLang 运行路径。

| 修改类 | 文件或入口 | 具体修改 | 修改后效果 |
| --- | --- | --- | --- |
| 训练 · KDA 递推与门控 RMSNorm | `sitecustomize.py`、`shared_training_kda.py` | 将原始 beta 传入 KDA，按 packed 序列边界调用与 SGLang 一致的递推和门控 RMSNorm 前向。Ascend 路径关闭 CUDA 专用 `launch_pdl` 参数，反向沿用训练实现。 | 固定 50 token 的 KDA 核心和第 0 层注意力输出均逐位一致。 |
| 训练 · MLP SwiGLU | `sitecustomize.py` | 对输入按 SGLang 的 BF16 路径做 clamp，再调用 `torch_npu.npu_swiglu`。 | 固定回放中，第 0 层 MLP 的 2 个差异位置归零。 |
| 训练 · 稀疏注意力 RMSNorm | `shared_training_kda.py` | 第 3 层稀疏注意力的 Q、KV 两条投影路径使用与 SGLang 一致的 NPU RMSNorm。 | 固定回放中，第 3 层注意力的 1 个差异位置归零。 |
| 训练 · MoE 路由与专家计算 | `shared_training_moe.py` | 读取当前 EP 分片的专家权重，对齐 BF16 路由投影、sigmoid/top-k、分组矩阵乘、SwiGLU 与下投影后的加权归并。反向沿用训练实现。 | 固定回放中，第 3 层 MoE 的 50 个输出位置逐位一致。 |
| 训练 · token 评分 | `shared_training_scoring.py`、`ascend_bi_ops.py` | 用训练端自身的 logits 做 TP=1 的批次不变 log-softmax，根据有效 token mask 评分，并沿用训练评分的反向。 | 相同 logits 的 49 个固定评分位置逐位一致，消除了原来 1 个位置的误差。 |
| 推理 · KDA 增量解码 | `sglang_kda_per_sequence.py` | 启用 `GLM53_BI_KDA_DECODE_PER_SEQUENCE=1`。对每条请求使用 prefill 的卷积实现与逐序列递推，独立读写请求对应的卷积及 FP32 SSM 缓存。 | 四档输入的混批与 prefill/decode 比较通过，较长序列真实训推两轮均达到 `logpdiff=0`。 |
| 运行与验收 | `sitecustomize.py`、`run_aligned_821.sh`、`lh-single-node-launch.sh`、`parity_measure.py` | 在 NPU worker 设置并读回确定性等级 3。指定物理卡，采集带梯度和无梯度的逐 token 评分，按 Ray Jobs 终态确定退出状态。 | 确定性设置、FP32 逐位比较、权重同步和作业终态均有日志可核对。 |

## 实际运行配置

| 配置项 | 取值 |
| --- | --- |
| 模型和权重 | 从 `/mnt/weight/GLM-5.3-Flash-BF16` 派生独立的 BF16 权重副本 `GLM-5.3-Flash-BF16-4L`。保留前 4 层，含 3 层 KDA 和 1 层 DeepSeek 稀疏注意力 MoE，288 个路由专家，top-k 8。 |
| 硬件与通信 | 单机 Ascend 950DT，物理 NPU 0、1。Ray 通信 IP 为 `197.13.37.1`，HCCL 主机端口 9200–9299、设备端口 9300–9399。 |
| 软件环境 | CANN 9.2.0，Ascend 驱动 25.1.rc3，PyTorch 2.10.0，torch_npu 2.10.0.post7，Megatron Core 0.19.2，SGLang 0.5.15.post1，Ray 2.49.2。由工作区的 `runtime/activate.sh` 加载环境。 |
| 训练并行 | 两卡 Megatron，TP=1、PP=1、CP=1、EP=2，稠密 DP=2、专家 TP=1、专家 DP=1。每 rank 144 个路由专家，用 all-to-all 分发。 |
| 推理并行 | 单 SGLang 引擎使用一张卡，TP=1、DP=1、EP=1。与训练同机共卡部署，Slime 管理阶段切换，训练回放 rollout 的专家路由。 |
| 数值与推理开关 | BF16 权重、激活和 KV cache，FP32 SSM 状态及梯度累加。调用 `torch_npu.npu.set_deterministic_level(3)`。SGLang 使用 Ascend attention backend 与确定性推理，关闭 radix cache、重叠调度和图执行。较长序列额外启用逐序列 KDA decode。 |
| 输入与采样 | 使用 `prompts-short.jsonl` 和 `prompts-context-128-512.jsonl` 合成文本。上下文上限 1,024，短序列提示/回复上限 256/24，较长序列 640/64。每轮 2 条提示、每条采样 2 次，全局 batch 4，微 batch 1，temperature=1、top-p=1，训练种子 522。 |
| 训练与权重同步 | 使用 GRPO + REINFORCE。Adam 学习率 `1e-6`、权重衰减 0.1、β=(0.9, 0.98)。优化器 CPU offload、全层重算、冻结视觉参数、动态 packing 按 64 token 对齐。权重同步分块 256 MiB，启动时检查权重一致。 |
| SGLang 内存与调度 | 静态内存比例 0.55，最大并发请求 32，chunked prefill 上限 1,024。 |

## 复跑与归档

服务器归档根目录为 `/mnt/share/w00876333/glm5.3/4L/2026-11-16/16-25-55-177-42-23-1-bf16-4l-NalWET/`。目录名沿用首次建档节点，表中的验收数据来自 `**.8.21.**`。入口 `run_aligned_821.sh` 默认选择短序列档位。使用新的阶段名保存复跑日志。

```bash
cd /mnt/share/w00876333/glm5.3/4L/2026-11-16/16-25-55-177-42-23-1-bf16-4l-NalWET

# 短序列
GLM53_PHASE=short-repro GLM53_VISIBLE_NPUS=0,1 bash run_aligned_821.sh

# 较长序列
GLM53_PHASE=context-repro GLM53_VISIBLE_NPUS=0,1 \
GLM53_BI_KDA_DECODE_PER_SEQUENCE=1 GLM53_LAYER_TRACE=1 \
GLM53_BI_LENGTHS=136,270,384,516 GLM53_BI_OUTPUT_TOKENS=64 \
PROMPT_DATA="$PWD/prompts-context-128-512.jsonl" \
ROLLOUT_MAX_PROMPT_LEN=640 ROLLOUT_MAX_RESPONSE_LEN=64 \
MAX_CONTEXT_LEN=1024 NUM_ROLLOUT=2 bash run_aligned_821.sh
```

| 证据 | 归档根目录下的位置 |
| --- | --- |
| 短序列两轮原始 logp、作业状态与运行配置 | `shared-all-01-node821/` |
| 较长序列两轮原始 logp、作业状态与运行配置 | `shared-all-context-decode-01-node821/` |
| 四档推理批次不变性与 prefill / decode 对比 | 较长序列目录中的 `batch-invariance.json`、`prefill-decode.json` |
| 权重层号、来源与张量校验 | `checkpoint-verification.json`、`GLM-5.3-Flash-BF16-4L/checkpoint_manifest.json` |
| 完整过程与逐层定位 | `GLM53-4L-progress.html` |
