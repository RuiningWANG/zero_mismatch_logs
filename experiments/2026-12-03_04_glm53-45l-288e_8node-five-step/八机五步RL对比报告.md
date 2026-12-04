# GLM-5.3 Flash 八机 5 步 RL 端到端对比

两版均有 5 个完整端到端步。

优化版五步均达成 logpdiff=0.0。按真实 perf/step_time，计入首步时优化版平均每步多 10.630 秒（+3.33%），第 2–5 步平均每步少 27.373 秒（−8.96%）。其中第 2–5 步的 rollout 平均少 61.282 秒，actor 训练少 3.012 秒，权重同步多 5.210 秒。

日志中的梯度范数存在明显量级差异。优化版为 423.45–1751.80，原生为 0.1758–0.2997。本次验证范围是两套脚本的端到端运行、实际耗时与各自的训练／rollout logprob 差值；梯度范数差异的原因仍未核实。

| 配置 | 训推一致性优化版 | 原生基线 |
|---|---|---|
| 源码 | new_base_zero_mismatch_1201 | glm5.3_flash_pr142 |
| 集群 | **.48.21.** 至 **.48.28.**，共 8 × 8 张卡 | 相同 |
| 通信 | enp39s0f0，197.53.37.1 至 197.53.44.1 | 相同 |
| 模型 | 原始 BF16，45 层、288 路由专家、每 token 选 8 专家 | 相同 |
| 训练 | TP1 / PP4 / CP1 / DP16 / EP16 / ETP1，分段 12/11/11/11，冻结视觉 | 相同 |
| 推理 | 4 套双机 16 卡引擎，每套 TP16 / Attention DP16 / EP16，模型 DP1 | 相同 |
| Geo3K | 训练集 2,101 题，每步 16 题 × 8 次采样，GRPO，global batch 128，micro batch 1 | 相同 |
| 采样 | seed 522、rollout seed 42、温度 1、top-p 1，提示和回答分别最多 2048，上下文 4096，自然结束 | 相同 |
| 主要共同参数 | Mamba 内存比例 1.0、KV BF16、静态内存比例 0.65、页大小 512，round_robin | 相同 |
| 优化器 | Adam，恒定学习率 1e-6，权重衰减 0.1，β₁/β₂ 为 0.9/0.98，CPU offload | 相同 |
| 推理路径 | 确定性推理，Triton linear decode、Ascend 采样、MoE A2A none、边界规约 rs+rsv | 原生推理，DeepEP，运行时采样后端 pytorch |
| SGLang 运行时解析 | 边界规约 rs+rsv、Mamba extra_buffer、显式 SSM dtype float32 | 边界规约 rs+rsv、Mamba extra_buffer、SSM dtype 入口为 None |
| KDA decode 调度 | 显式指定 Triton | 入口采用默认，调度日志实际选择 Triton |
| 权重同步与服务并发 | full，权重缓冲区 256 MiB，SGLang server concurrency 512 | 相同 |
| R3 路由重放 | 关闭 | 开启 |
| use_rollout_logprobs / check_weight_update_equal | False / False | False / False |
| 运行设置 | 启动副本仅适配通信地址及固定源代码根目录，脚本已有 NUM_ROLLOUT=5 | 指定的原生脚本，NUM_ROLLOUT=5 |

## 逐步实测

单位为秒。两版源码均将训练等待时间 `perf/train_wait_time` 与训练时间 `perf/train_time` 相加写入整步指标。rollout 与 actor 分别由各自计时器记录。整步取原始驱动日志中的 `perf/step_time`，权重同步取 `perf/update_weights_time`。每个版本分别从原始权重开始。

| 版本 | 步 | 整步 | rollout | actor 训练 | 权重同步 | logpdiff | 原始 reward | 回答平均 token 数 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 一致性优化版 | 1 | 535.024 | 86.759 | 411.100 | 30.210 | 0.0 | 0.742188 | 1208.1 |
| 一致性优化版 | 2 | 518.698 | 83.913 | 88.634 | 27.075 | 0.0 | 0.664062 | 1215.9 |
| 一致性优化版 | 3 | 190.347 | 79.815 | 73.372 | 22.777 | 0.0 | 0.671875 | 1219.9 |
| 一致性优化版 | 4 | 207.562 | 81.036 | 85.537 | 26.980 | 0.0 | 0.585938 | 1449.7 |
| 一致性优化版 | 5 | 196.532 | 80.260 | 82.402 | 19.931 | 0.0 | 0.710938 | 1163.9 |
| 原生基线 | 1 | 372.381 | 164.225 | 183.842 | 17.297 | 0.005690213292837143 | 0.710938 | 1195.7 |
| 原生基线 | 2 | 450.166 | 151.893 | 71.502 | 20.199 | 0.005360822193324566 | 0.625000 | 1169.5 |
| 原生基线 | 3 | 280.686 | 122.208 | 128.578 | 20.985 | 0.005295541137456894 | 0.687500 | 1259.5 |
| 原生基线 | 4 | 262.348 | 157.024 | 76.584 | 19.059 | 0.006212185136973858 | 0.578125 | 1461.5 |
| 原生基线 | 5 | 229.430 | 139.027 | 65.327 | 15.680 | 0.004938847851008177 | 0.726562 | 1289.7 |

## 时间对比

| 统计范围 | 指标 | 原生（秒） | 优化版（秒） | 差值（秒） | 相对原生 |
|---|---|---:|---:|---:|---:|
| 全部 5 步 | `perf/step_time` | 319.002 | 329.633 | +10.630 | +3.33% |
| 全部 5 步 | `perf/rollout_time` | 146.875 | 82.356 | -64.519 | -43.93% |
| 全部 5 步 | `perf/actor_train_time` | 105.167 | 148.209 | +43.042 | +40.93% |
| 全部 5 步 | `perf/update_weights_time` | 18.644 | 25.395 | +6.750 | +36.21% |
| 热步，第 2–5 步 | `perf/step_time` | 305.657 | 278.285 | -27.373 | -8.96% |
| 热步，第 2–5 步 | `perf/rollout_time` | 142.538 | 81.256 | -61.282 | -42.99% |
| 热步，第 2–5 步 | `perf/actor_train_time` | 85.498 | 82.486 | -3.012 | -3.52% |
| 热步，第 2–5 步 | `perf/update_weights_time` | 18.981 | 24.191 | +5.210 | +27.45% |

一致性优化版的 5 步 logpdiff 依次为 0.0、0.0、0.0、0.0、0.0。梯度范数依次为 1290.054810、1057.555176、910.325562、1751.799194、423.453979。

原生基线的 5 步 logpdiff 依次为 0.005690213292837143、0.005360822193324566、0.005295541137456894、0.006212185136973858、0.004938847851008177。梯度范数依次为 0.299656、0.175789、0.249012、0.263832、0.194641。

耗时变化按（优化版平均值 / 原生平均值 − 1）× 100% 计算。自然结束使两版实际生成 token 数可能不同。两份脚本的 R3、MoE 通信和采样后端等设置同时变化，整步差异反映两套实际运行配置。

## 启动开销

下表从两版驱动日志中提取带有明确 rank 耗时的权重加载记录。Ray 会折叠重复日志，范围仅覆盖明文出现的记录。该耗时独立于每步 RL 计时。

| 版本 | 日志可见最短（秒） | 日志可见最长（秒） |
|---|---:|---:|
| 一致性优化版 | 36.16 | 49.08 |
| 原生基线 | 41.43 | 68.23 |

## 首次启动与通信验证

首次启动记录在 `rl5_1203_214429`。引擎加载原始权重后，在 decode 图预热的 32 KiB AllGather 上出现 HCCL 错误码 5。21/22、23/24 两对节点的 HCCL 设备日志均报告 3 个物理层、跨机层缺少拓扑实例、算法成本表为空。同一机架此前成功的作业日志记录 2 个物理层。21、23 节点各有 8 卡静态拓扑表，其余六台采用驱动拓扑。隔离启动使用相同的驱动发现方式，模型代码、并行和确定性配置沿用输入脚本。复测中八台均识别 2 个物理层，跨机层均有拓扑实例。四组 TP16 全部通过 BF16、FP32 的 eager AllGather 和图重放，八个节点探针退出码均为 0。

## 整步计时核对

| 版本 | 步 | 训练等待（秒） | 训练（秒） | 日志整步（秒） |
|---|---:|---:|---:|---:|
| 一致性优化版 | 1 | 123.338 | 411.686 | 535.024 |
| 一致性优化版 | 2 | 429.233 | 89.466 | 518.698 |
| 一致性优化版 | 3 | 116.333 | 74.014 | 190.347 |
| 一致性优化版 | 4 | 121.354 | 86.208 | 207.562 |
| 一致性优化版 | 5 | 113.475 | 83.056 | 196.532 |
| 原生基线 | 1 | 187.262 | 185.119 | 372.381 |
| 原生基线 | 2 | 377.334 | 72.832 | 450.166 |
| 原生基线 | 3 | 150.948 | 129.738 | 280.686 |
| 原生基线 | 4 | 184.569 | 77.779 | 262.348 |
| 原生基线 | 5 | 162.866 | 66.564 | 229.430 |

## 机时释放

已取得 8/8 份节点 wall 成功回执。两个任务均验证 5 步且八节点各自确认释放后发送“任务完成，机时已释放”。

| 管理地址 | 空闲 NPU | wall 退出码 | 发送时间（北京时间） |
|---|---:|---:|---|
| **.48.21.** | 8/8 | 0 | 2026-12-03 16:16:16 |
| **.48.22.** | 8/8 | 0 | 2026-12-03 16:16:40 |
| **.48.23.** | 8/8 | 0 | 2026-12-03 16:15:45 |
| **.48.24.** | 8/8 | 0 | 2026-12-04 00:15:54 |
| **.48.25.** | 8/8 | 0 | 2026-12-03 16:16:11 |
| **.48.26.** | 8/8 | 0 | 2026-12-04 00:16:06 |
| **.48.27.** | 8/8 | 0 | 2026-12-04 00:16:02 |
| **.48.28.** | 8/8 | 0 | 2026-12-04 00:15:27 |

## 运行脚本及配置原文

两版均通过 driver-topology.sh 启动。21、23 节点的进程使用私有挂载命名空间并通过驱动发现拓扑，宿主机的配置文件保持原始哈希。优化版在各节点执行 `LOG_ROOT=<独立归档目录>/logs bash <启动副本> --run-id rl5_1203_topo_222826`。原生在八机执行 `RUN_ID=20261203_222827 NUM_ROLLOUT=5 bash <原生脚本> node`，八机就绪后在头节点使用相同环境执行 `bash <原生脚本> submit`。

<details><summary>network.diff</summary>

```text
--- 
+++ 
@@ -5,7 +5,7 @@
 set -euo pipefail
 export GLM53_FP32_LM_HEAD=0 SGLANG_SHARED_EXPERT_TP1=1 SGLANG_DP_SHARED_EXPERT_LOCAL=0
 SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
-CODE_ROOT="$(cd -- "$SCRIPT_DIR/.." && pwd -P)"
+CODE_ROOT=/mnt/share/w00876333/glm5.3/new_base_zero_mismatch_1201
 DEPS_ROOT="${GLM53_RELEASE_ENV:-/mnt/share/l00804615/glm5.3flash_release}"
 REPO_ROOT="$CODE_ROOT"
 SLIME_ROOT="$CODE_ROOT/src/slime-ascend/slime"
@@ -14,8 +14,7 @@
 
 # Cluster configuration. Training and rollout use the same 200G interface.
 FULL_COMM_IFNAME="${FULL_COMM_IFNAME:-enp39s0f0}"
-NODE_IPS=(197.13.29.1 197.13.30.1 197.13.31.1 197.13.32.1
-          197.13.33.1 197.13.34.1 197.13.35.1 197.13.36.1)
+NODE_IPS=(197.53.37.1 197.53.38.1 197.53.39.1 197.53.40.1 197.53.41.1 197.53.42.1 197.53.43.1 197.53.44.1)
 NODE_LOG_START=21
 LOG_ROOT="${LOG_ROOT:-$CODE_ROOT/all_logs}"
 HF_CHECKPOINT="${HF_CHECKPOINT:-/mnt/weight/GLM-5.3-Flash-BF16}"
```

</details>

<details><summary>hccl-recovery.json</summary>

```json
{
  "hccl-check1": {
    "21": {
      "exit": 1,
      "result_lines": [],
      "plog": "/mnt/share/w00876333/glm5.3/rl_8x8_1203/rl5_1203_214429/hccl-check1/21-plog/run/plog/plog-150120_20261203142321029.log",
      "topology": [
        "[PhysicalLevel][Build] rank[1] built [3] physical levels",
        "[PhysicalLevel][Build] rank[1] level[0/3] rankNum[8] ranks[0..7] view[0] instSizeListByLayer[] ref[layer 1 inst 0] hasTopoInst[1] topoType[0] locType[0] protocolNum[2] portNums[6,2]",
        "[PhysicalLevel][Build] rank[1] level[1/3] rankNum[8] ranks[0..7] view[1] instSizeListByLayer[8,8] ref[layer 0 inst 0] hasTopoInst[1] topoType[1] locType[0] protocolNum[2] portNums[1,1,1,1,1,1,1]",
        "[PhysicalLevel][Build] rank[1] level[2/3] rankNum[16] ranks[0..15] view[1] instSizeListByLayer[16] ref[layer 1 inst 4294967295] hasTopoInst[0] topoType[-1] locType[-1] protocolNum[0] portNums[]"
      ],
      "hccl": [
        "env OpExpansionMode is [HcclAccelerator::AICPU_TS]"
      ],
      "error": []
    },
    "22": {
      "exit": 1,
      "result_lines": [],
      "plog": "/mnt/share/w00876333/glm5.3/rl_8x8_1203/rl5_1203_214429/hccl-check1/22-plog/run/plog/plog-159097_20261203142331767.log",
      "topology": [
        "[PhysicalLevel][Build] rank[14] built [3] physical levels",
        "[PhysicalLevel][Build] rank[14] level[0/3] rankNum[8] ranks[8..15] view[0] instSizeListByLayer[] ref[layer 1 inst 0] hasTopoInst[1] topoType[0] locType[0] protocolNum[2] portNums[6,2]",
        "[PhysicalLevel][Build] rank[14] level[1/3] rankNum[8] ranks[8..15] view[1] instSizeListByLayer[8,8] ref[layer 0 inst 1] hasTopoInst[1] topoType[1] locType[0] protocolNum[2] portNums[1,1,1,1,1,1,1]",
        "[PhysicalLevel][Build] rank[14] level[2/3] rankNum[16] ranks[0..15] view[1] instSizeListByLayer[16] ref[layer 1 inst 4294967295] hasTopoInst[0] topoType[-1] locType[-1] protocolNum[0] portNums[]"
      ],
      "hccl": [
        "env OpExpansionMode is [HcclAccelerator::AICPU_TS]"
      ],
      "error": []
    },
    "23": {
      "exit": 1,
      "result_lines": [],
      "plog": "/mnt/share/w00876333/glm5.3/rl_8x8_1203/rl5_1203_214429/hccl-check1/23-plog/run/plog/plog-146530_20261203142324410.log",
      "topology": [
        "[PhysicalLevel][Build] rank[2] built [3] physical levels",
        "[PhysicalLevel][Build] rank[2] level[0/3] rankNum[8] ranks[0..7] view[0] instSizeListByLayer[] ref[layer 1 inst 0] hasTopoInst[1] topoType[0] locType[0] protocolNum[2] portNums[6,2]",
        "[PhysicalLevel][Build] rank[2] level[1/3] rankNum[8] ranks[0..7] view[1] instSizeListByLayer[8,8] ref[layer 0 inst 0] hasTopoInst[1] topoType[1] locType[0] protocolNum[2] portNums[1,1,1,1,1,1,1]",
        "[PhysicalLevel][Build] rank[2] level[2/3] rankNum[16] ranks[0..15] view[1] instSizeListByLayer[16] ref[layer 1 inst 4294967295] hasTopoInst[0] topoType[-1] locType[-1] protocolNum[0] portNums[]"
      ],
      "hccl": [
        "env OpExpansionMode is [HcclAccelerator::AICPU_TS]"
      ],
      "error": []
    },
    "24": {
      "exit": 1,
      "result_lines": [],
      "plog": "/mnt/share/w00876333/glm5.3/rl_8x8_1203/rl5_1203_214429/hccl-check1/24-plog/run/plog/plog-142211_20261203222259054.log",
      "topology": [
        "[PhysicalLevel][Build] rank[9] built [3] physical levels",
        "[PhysicalLevel][Build] rank[9] level[0/3] rankNum[8] ranks[8..15] view[0] instSizeListByLayer[] ref[layer 1 inst 0] hasTopoInst[1] topoType[0] locType[0] protocolNum[2] portNums[6,2]",
        "[PhysicalLevel][Build] rank[9] level[1/3] rankNum[8] ranks[8..15] view[1] instSizeListByLayer[8,8] ref[layer 0 inst 3] hasTopoInst[1] topoType[1] locType[0] protocolNum[2] portNums[1,1,1,1,1,1,1]",
        "[PhysicalLevel][Build] rank[9] level[2/3] rankNum[16] ranks[0..15] view[1] instSizeListByLayer[16] ref[layer 1 inst 4294967295] hasTopoInst[0] topoType[-1] locType[-1] protocolNum[0] portNums[]"
      ],
      "hccl": [
        "env OpExpansionMode is [HcclAccelerator::AICPU_TS]"
      ],
      "error": []
    },
    "25": {
      "exit": 0,
      "result_lines": [
        "eager correct torch.bfloat16",
        "graph correct torch.bfloat16",
        "eager correct torch.float32",
        "graph correct torch.float32"
      ],
      "plog": "/mnt/share/w00876333/glm5.3/rl_8x8_1203/rl5_1203_214429/hccl-check1/25-plog/run/plog/plog-148961_20261203142339074.log",
      "topology": [
        "[PhysicalLevel][Build] rank[1] built [2] physical levels",
        "[PhysicalLevel][Build] rank[1] level[0/2] rankNum[8] ranks[0..7] view[1] instSizeListByLayer[8,8] ref[layer 0 inst 4] hasTopoInst[1] topoType[1] locType[0] protocolNum[2] portNums[1,1,1,1,1,1,1]",
        "[PhysicalLevel][Build] rank[1] level[1/2] rankNum[16] ranks[0..15] view[1] instSizeListByLayer[16] ref[layer 1 inst 0] hasTopoInst[1] topoType[0] locType[0] protocolNum[2] portNums[6,2]",
        "[PhysicalLevel][Build] rank[1] built [2] physical levels"
      ],
      "hccl": [
        "env OpExpansionMode is [HcclAccelerator::CCU_MS]"
      ],
      "error": []
    },
    "26": {
      "exit": 0,
      "result_lines": [],
      "plog": "/mnt/share/w00876333/glm5.3/rl_8x8_1203/rl5_1203_214429/hccl-check1/26-plog/run/plog/plog-139878_20261203222300709.log",
      "topology": [
        "[PhysicalLevel][Build] rank[10] built [2] physical levels",
        "[PhysicalLevel][Build] rank[10] level[0/2] rankNum[8] ranks[8..15] view[1] instSizeListByLayer[8,8] ref[layer 0 inst 5] hasTopoInst[1] topoType[1] locType[0] protocolNum[2] portNums[1,1,1,1,1,1,1]",
        "[PhysicalLevel][Build] rank[10] level[1/2] rankNum[16] ranks[0..15] view[1] instSizeListByLayer[16] ref[layer 1 inst 0] hasTopoInst[1] topoType[0] locType[0] protocolNum[2] portNums[6,2]",
        "[PhysicalLevel][Build] rank[10] built [2] physical levels"
      ],
      "hccl": [
        "env OpExpansionMode is [HcclAccelerator::CCU_MS]"
      ],
      "error": []
    },
    "27": {
      "exit": 0,
      "result_lines": [
        "eager correct torch.bfloat16",
        "graph correct torch.bfloat16",
        "eager correct torch.float32",
        "graph correct torch.float32"
      ],
      "plog": "/mnt/share/w00876333/glm5.3/rl_8x8_1203/rl5_1203_214429/hccl-check1/27-plog/run/plog/plog-144641_20261203222304124.log",
      "topology": [
        "[PhysicalLevel][Build] rank[2] built [2] physical levels",
        "[PhysicalLevel][Build] rank[2] level[0/2] rankNum[8] ranks[0..7] view[1] instSizeListByLayer[8,8] ref[layer 0 inst 6] hasTopoInst[1] topoType[1] locType[0] protocolNum[2] portNums[1,1,1,1,1,1,1]",
        "[PhysicalLevel][Build] rank[2] level[1/2] rankNum[16] ranks[0..15] view[1] instSizeListByLayer[16] ref[layer 1 inst 0] hasTopoInst[1] topoType[0] locType[0] protocolNum[2] portNums[6,2]"
      ],
      "hccl": [
        "env OpExpansionMode is [HcclAccelerator::AICPU_TS]"
      ],
      "error": []
    },
    "28": {
      "exit": 0,
      "result_lines": [],
      "plog": "/mnt/share/w00876333/glm5.3/rl_8x8_1203/rl5_1203_214429/hccl-check1/28-plog/run/plog/plog-143837_20261203222303013.log",
      "topology": [
        "[PhysicalLevel][Build] rank[13] built [2] physical levels",
        "[PhysicalLevel][Build] rank[13] level[0/2] rankNum[8] ranks[8..15] view[1] instSizeListByLayer[8,8] ref[layer 0 inst 7] hasTopoInst[1] topoType[1] locType[0] protocolNum[2] portNums[1,1,1,1,1,1,1]",
        "[PhysicalLevel][Build] rank[13] level[1/2] rankNum[16] ranks[0..15] view[1] instSizeListByLayer[16] ref[layer 1 inst 0] hasTopoInst[1] topoType[0] locType[0] protocolNum[2] portNums[6,2]"
      ],
      "hccl": [
        "env OpExpansionMode is [HcclAccelerator::AICPU_TS]"
      ],
      "error": []
    }
  },
  "hccl-check2": {
    "21": {
      "exit": 0,
      "result_lines": [
        "eager correct torch.bfloat16",
        "graph correct torch.bfloat16",
        "eager correct torch.float32",
        "graph correct torch.float32"
      ],
      "plog": "/mnt/share/w00876333/glm5.3/rl_8x8_1203/rl5_1203_214429/hccl-check2/21-plog/run/plog/plog-156097_20261203142848511.log",
      "topology": [
        "[PhysicalLevel][Build] rank[3] built [2] physical levels",
        "[PhysicalLevel][Build] rank[3] level[0/2] rankNum[8] ranks[0..7] view[1] instSizeListByLayer[8,8] ref[layer 0 inst 0] hasTopoInst[1] topoType[1] locType[0] protocolNum[2] portNums[1,1,1,1,1,1,1]",
        "[PhysicalLevel][Build] rank[3] level[1/2] rankNum[16] ranks[0..15] view[1] instSizeListByLayer[16] ref[layer 1 inst 0] hasTopoInst[1] topoType[0] locType[0] protocolNum[2] portNums[6,2]"
      ],
      "hccl": [
        "env OpExpansionMode is [HcclAccelerator::AICPU_TS]"
      ],
      "error": []
    },
    "22": {
      "exit": 0,
      "result_lines": [],
      "plog": "/mnt/share/w00876333/glm5.3/rl_8x8_1203/rl5_1203_214429/hccl-check2/22-plog/run/plog/plog-165509_20261203142859239.log",
      "topology": [
        "[PhysicalLevel][Build] rank[10] built [2] physical levels",
        "[PhysicalLevel][Build] rank[10] level[0/2] rankNum[8] ranks[8..15] view[1] instSizeListByLayer[8,8] ref[layer 0 inst 1] hasTopoInst[1] topoType[1] locType[0] protocolNum[2] portNums[1,1,1,1,1,1,1]",
        "[PhysicalLevel][Build] rank[10] level[1/2] rankNum[16] ranks[0..15] view[1] instSizeListByLayer[16] ref[layer 1 inst 0] hasTopoInst[1] topoType[0] locType[0] protocolNum[2] portNums[6,2]"
      ],
      "hccl": [
        "env OpExpansionMode is [HcclAccelerator::AICPU_TS]"
      ],
      "error": []
    },
    "23": {
      "exit": 0,
      "result_lines": [
        "eager correct torch.bfloat16",
        "graph correct torch.bfloat16",
        "eager correct torch.float32",
        "graph correct torch.float32"
      ],
      "plog": "/mnt/share/w00876333/glm5.3/rl_8x8_1203/rl5_1203_214429/hccl-check2/23-plog/run/plog/plog-150714_20261203142902236.log",
      "topology": [
        "[PhysicalLevel][Build] rank[0] built [2] physical levels",
        "[PhysicalLevel][Build] rank[0] level[0/2] rankNum[8] ranks[0..7] view[1] instSizeListByLayer[8,8] ref[layer 0 inst 2] hasTopoInst[1] topoType[1] locType[0] protocolNum[2] portNums[1,1,1,1,1,1,1]",
        "[PhysicalLevel][Build] rank[0] level[1/2] rankNum[16] ranks[0..15] view[1] instSizeListByLayer[16] ref[layer 1 inst 0] hasTopoInst[1] topoType[0] locType[0] protocolNum[2] portNums[6,2]"
      ],
      "hccl": [
        "env OpExpansionMode is [HcclAccelerator::AICPU_TS]"
      ],
      "error": []
    },
    "24": {
      "exit": 0,
      "result_lines": [],
      "plog": "/mnt/share/w00876333/glm5.3/rl_8x8_1203/rl5_1203_214429/hccl-check2/24-plog/run/plog/plog-146429_20261203222836909.log",
      "topology": [
        "[PhysicalLevel][Build] rank[8] built [2] physical levels",
        "[PhysicalLevel][Build] rank[8] level[0/2] rankNum[8] ranks[8..15] view[1] instSizeListByLayer[8,8] ref[layer 0 inst 3] hasTopoInst[1] topoType[1] locType[0] protocolNum[2] portNums[1,1,1,1,1,1,1]",
        "[PhysicalLevel][Build] rank[8] level[1/2] rankNum[16] ranks[0..15] view[1] instSizeListByLayer[16] ref[layer 1 inst 0] hasTopoInst[1] topoType[0] locType[0] protocolNum[2] portNums[6,2]"
      ],
      "hccl": [
        "env OpExpansionMode is [HcclAccelerator::AICPU_TS]"
      ],
      "error": []
    },
    "25": {
      "exit": 0,
      "result_lines": [
        "eager correct torch.bfloat16",
        "graph correct torch.bfloat16",
        "eager correct torch.float32",
        "graph correct torch.float32"
      ],
      "plog": "/mnt/share/w00876333/glm5.3/rl_8x8_1203/rl5_1203_214429/hccl-check2/25-plog/run/plog/plog-153101_20261203142906011.log",
      "topology": [
        "[PhysicalLevel][Build] rank[1] built [2] physical levels",
        "[PhysicalLevel][Build] rank[1] level[0/2] rankNum[8] ranks[0..7] view[1] instSizeListByLayer[8,8] ref[layer 0 inst 4] hasTopoInst[1] topoType[1] locType[0] protocolNum[2] portNums[1,1,1,1,1,1,1]",
        "[PhysicalLevel][Build] rank[1] level[1/2] rankNum[16] ranks[0..15] view[1] instSizeListByLayer[16] ref[layer 1 inst 0] hasTopoInst[1] topoType[0] locType[0] protocolNum[2] portNums[6,2]"
      ],
      "hccl": [
        "env OpExpansionMode is [HcclAccelerator::AICPU_TS]"
      ],
      "error": []
    },
    "26": {
      "exit": 0,
      "result_lines": [],
      "plog": "/mnt/share/w00876333/glm5.3/rl_8x8_1203/rl5_1203_214429/hccl-check2/26-plog/run/plog/plog-144026_20261203222827597.log",
      "topology": [
        "[PhysicalLevel][Build] rank[12] built [2] physical levels",
        "[PhysicalLevel][Build] rank[12] level[0/2] rankNum[8] ranks[8..15] view[1] instSizeListByLayer[8,8] ref[layer 0 inst 5] hasTopoInst[1] topoType[1] locType[0] protocolNum[2] portNums[1,1,1,1,1,1,1]",
        "[PhysicalLevel][Build] rank[12] level[1/2] rankNum[16] ranks[0..15] view[1] instSizeListByLayer[16] ref[layer 1 inst 0] hasTopoInst[1] topoType[0] locType[0] protocolNum[2] portNums[6,2]"
      ],
      "hccl": [
        "env OpExpansionMode is [HcclAccelerator::AICPU_TS]"
      ],
      "error": []
    },
    "27": {
      "exit": 0,
      "result_lines": [
        "eager correct torch.bfloat16",
        "graph correct torch.bfloat16",
        "eager correct torch.float32",
        "graph correct torch.float32"
      ],
      "plog": "/mnt/share/w00876333/glm5.3/rl_8x8_1203/rl5_1203_214429/hccl-check2/27-plog/run/plog/plog-148969_20261203222836028.log",
      "topology": [
        "[PhysicalLevel][Build] rank[6] built [2] physical levels",
        "[PhysicalLevel][Build] rank[6] level[0/2] rankNum[8] ranks[0..7] view[1] instSizeListByLayer[8,8] ref[layer 0 inst 6] hasTopoInst[1] topoType[1] locType[0] protocolNum[2] portNums[1,1,1,1,1,1,1]",
        "[PhysicalLevel][Build] rank[6] level[1/2] rankNum[16] ranks[0..15] view[1] instSizeListByLayer[16] ref[layer 1 inst 0] hasTopoInst[1] topoType[0] locType[0] protocolNum[2] portNums[6,2]"
      ],
      "hccl": [
        "env OpExpansionMode is [HcclAccelerator::AICPU_TS]"
      ],
      "error": []
    },
    "28": {
      "exit": 0,
      "result_lines": [],
      "plog": "/mnt/share/w00876333/glm5.3/rl_8x8_1203/rl5_1203_214429/hccl-check2/28-plog/run/plog/plog-147917_20261203222834980.log",
      "topology": [
        "[PhysicalLevel][Build] rank[9] built [2] physical levels",
        "[PhysicalLevel][Build] rank[9] level[0/2] rankNum[8] ranks[8..15] view[1] instSizeListByLayer[8,8] ref[layer 0 inst 7] hasTopoInst[1] topoType[1] locType[0] protocolNum[2] portNums[1,1,1,1,1,1,1]",
        "[PhysicalLevel][Build] rank[9] level[1/2] rankNum[16] ranks[0..15] view[1] instSizeListByLayer[16] ref[layer 1 inst 0] hasTopoInst[1] topoType[0] locType[0] protocolNum[2] portNums[6,2]"
      ],
      "hccl": [
        "env OpExpansionMode is [HcclAccelerator::AICPU_TS]"
      ],
      "error": []
    }
  }
}
```

</details>

<details><summary>start-aligned.sh</summary>

```bash
#!/usr/bin/env bash
set -eu
node=$1
dir=$(dirname "$0")
test_dir=$2
log=$dir/node$node-bootstrap.log
echo "Preflight: waiting for node $node communication probe" >"$log"
bash "$dir/script/run-glm53-8node-validate-first3.sh" --check >>"$log" 2>&1
while [[ ! -s "$test_dir/$node-exit" ]]; do sleep 2; done
[[ $(cat "$test_dir/$node-exit") == 0 ]] || { echo "Node probe failed" >>"$log"; exit 1; }
export LOG_ROOT="$dir/logs"
exec bash "$dir/driver-topology.sh" bash "$dir/script/run-glm53-8node-validate-first3.sh" --run-id "$(basename "$dir")" >>"$log" 2>&1
```

</details>

<details><summary>driver-topology.sh</summary>

```bash
#!/usr/bin/env bash
# Use the driver's topology discovery for this process tree.
set -euo pipefail
if [[ ! -f /etc/hccl_rootinfo.json ]]; then exec "$@"; fi
exec unshare --mount --propagation private bash -euc '
    view=$(mktemp -d /tmp/glm53-topology-XXXXXXXX)
    mount -t tmpfs -o size=4m,nodev,nosuid tmpfs "$view"
    mkdir "$view/upper" "$view/work" "$view/merged"
    mknod "$view/upper/hccl_rootinfo.json" c 0 0
    mount -t overlay overlay -o "lowerdir=/etc,upperdir=$view/upper,workdir=$view/work" "$view/merged"
    mount --bind "$view/merged" /etc
    mount -o remount,bind,ro /etc
    [[ ! -e /etc/hccl_rootinfo.json && -r /etc/passwd ]]
    exec "$@"
' -- "$@"
```

</details>

<details><summary>run-glm53-8node-validate-first3.sh</summary>

```bash
#!/usr/bin/env bash
# Ascend950: Geo3K full288, 8 nodes x 8 NPUs, CP1; node21 submits.
# Same NEW run ID on all nodes. Response <=2048 tokens; prompt+response <=4096.
# Recipe layout follows Slime's scripts/run-glm5.3-flash-300B.sh.
set -euo pipefail
export GLM53_FP32_LM_HEAD=0 SGLANG_SHARED_EXPERT_TP1=1 SGLANG_DP_SHARED_EXPERT_LOCAL=0
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
CODE_ROOT=/mnt/share/w00876333/glm5.3/new_base_zero_mismatch_1201
DEPS_ROOT="${GLM53_RELEASE_ENV:-/mnt/share/l00804615/glm5.3flash_release}"
REPO_ROOT="$CODE_ROOT"
SLIME_ROOT="$CODE_ROOT/src/slime-ascend/slime"
CONDA_ENV="$DEPS_ROOT/conda"
CANN_ROOT="$DEPS_ROOT/cann/9.2.0/cann-9.2.0"

# Cluster configuration. Training and rollout use the same 200G interface.
FULL_COMM_IFNAME="${FULL_COMM_IFNAME:-enp39s0f0}"
NODE_IPS=(197.53.37.1 197.53.38.1 197.53.39.1 197.53.40.1 197.53.41.1 197.53.42.1 197.53.43.1 197.53.44.1)
NODE_LOG_START=21
LOG_ROOT="${LOG_ROOT:-$CODE_ROOT/all_logs}"
HF_CHECKPOINT="${HF_CHECKPOINT:-/mnt/weight/GLM-5.3-Flash-BF16}"
PROMPT_DATA="${PROMPT_DATA:-${DEPS_ROOT%/*}/datasets/geo3k_imgurl/train.jsonl}"
NUM_ROLLOUT=5

# Reuse the model specification rather than maintaining a second architecture.
source "${SLIME_ROOT}/scripts/models/glm5.3-flash-300B.sh"
[[ ${NUM_EXPERTS:-288} == 288 ]] || { echo "This recipe requires 288 experts." >&2; exit 2; }
[[ $NUM_ROLLOUT =~ ^[1-9][0-9]*$ ]] || { echo "NUM_ROLLOUT must be positive." >&2; exit 2; }

# Training actors only: isolate HCCL ports from rollout; keep the exact post7
# TMS compatibility and MoE workspace limits used by the previous eight-node run.
TRAIN_ENV_JSON='{
  "HCCL_HOST_SOCKET_PORT_RANGE":"9200-9299",
  "HCCL_NPU_SOCKET_PORT_RANGE":"9300-9399",
  "GLM53_MOE_DISPATCH_CHUNK_SIZE":"512",
  "GLM53_EXPERT_TOKEN_CHUNK_SIZE":"1024",
  "TASK_QUEUE_ENABLE":"0",
  "GLM53_CONV_BACKEND":"ascendc",
  "GLM53_MHC_BACKEND":"ascendc",
  "GLM53_KPOOL_BACKEND":"ascendc",
  "GLM53_SWIGLU_BACKEND":"ascendc",
  "GLM53_KDA_SEQUENCE_MODE":"packed"
}'
# Preserve complete model, optimizer, RNG and native RolloutDataSource cursors.
# Fixed TP1/PP4/CP1/EP16/ETP1 continuation uses native dp_reshardable optimizer
# checkpoint shards. No debug-rollout replay store: that optional retained-serving
# feature forces fully_reshardable optimizer materialization and exceeded host RAM.
# Model/optimizer/RNG saving remains enabled; no arithmetic or precision changes.
# Validation uses the original HF weights, with no checkpoint write.
CKPT_ARGS=(
    --hf-checkpoint "$HF_CHECKPOINT" --load "$HF_CHECKPOINT" --megatron-to-hf-mode raw
    --start-rollout-id 0 --ckpt-format torch_dist
    --rollout-session-id glm53-full-1201-validation
    --freeze-params-name-list 'model.visual.*'
)
ROLLOUT_ARGS=(
    --prompt-data "$PROMPT_DATA" --input-key problem --label-key answer --apply-chat-template
    --multimodal-keys '{"image":"images"}'
    --rm-type "${RM_TYPE:-deepscaler}" --seed 522 --rollout-seed 42
    --num-rollout "$NUM_ROLLOUT" --rollout-batch-size 16 --n-samples-per-prompt 8
    --global-batch-size 128 --micro-batch-size 1
    --rollout-max-response-len 2048 --rollout-temperature 1 --rollout-top-p 1
    --rollout-max-prompt-len 2048 --rollout-max-context-len 4096
    --advantage-estimator grpo --pg-loss-type reinforce
    --rollout-data-transport object-store
)
PERF_ARGS=(
    --tensor-model-parallel-size 1 --pipeline-model-parallel-size 4
    --decoder-first-pipeline-num-layers 12 --decoder-last-pipeline-num-layers 11
    --context-parallel-size 1 --expert-model-parallel-size 16 --expert-tensor-parallel-size 1
    --moe-token-dispatcher-type alltoall
    --recompute-granularity full --recompute-method uniform --recompute-num-layers "${GLM53_RECOMPUTE_LAYERS:-1}"
    --seq-length 4096 --max-position-embeddings 65536
    # One full 4096-token sample fits the per-rank packing budget at CP1.
    --use-dynamic-batch-size --max-tokens-per-gpu 4096 --data-pad-size-multiplier 128
    --log-probs-chunk-size 256
)
OPTIMIZER_ARGS=(
    --optimizer adam --lr 1e-6 --lr-decay-style constant --weight-decay 0.1
    --adam-beta1 0.9 --adam-beta2 0.98
    --optimizer-cpu-offload --use-precision-aware-optimizer
    --no-pin-cpu-grads --no-pin-cpu-params --overlap-cpu-optimizer-d2h-h2d
)
SGLANG_ARGS=(
    --rollout-num-gpus-per-engine 16
    --sglang-enable-deterministic-inference --sglang-linear-attn-decode-backend triton
    --sglang-device npu --sglang-attention-backend ascend --sglang-tp-size 16
    --sglang-dp-size 1 --sglang-attn-dp-size 16 --sglang-ep-size 16
    --sglang-enable-dp-lm-head --sglang-moe-dense-tp-size 1
    # Keep each image encoder unsharded, matching the training vision encoder.
    --sglang-mm-enable-dp-encoder --sglang-disable-shared-experts-fusion
    --sglang-weight-loader-prefetch-checkpoints --sglang-weight-loader-prefetch-num-threads 1
    --sglang-mem-fraction-static "${SGLANG_MEM_FRACTION_STATIC:-0.65}" --sglang-context-length 4096
    # Attention DP16 divides 8192 into one 512-token cache page per rank.
    --sglang-max-running-requests 64 --sglang-chunked-prefill-size 8192
    --sglang-disable-overlap-schedule --sglang-disable-prefill-cuda-graph --sglang-cuda-graph-bs-decode 1 2 4 8 16 24 32 64
    --sglang-page-size 512 --sglang-mamba-track-interval 512
    --sglang-mamba-full-memory-ratio 1.0
    --sglang-mamba-ssm-dtype float32 --sglang-mamba-radix-cache-strategy extra_buffer
    --sglang-hybrid-cache-checkpoints-level 3
    --sglang-sampling-backend ascend --sglang-boundary-reduction rs+rsv --sglang-moe-a2a-backend none --sglang-kv-cache-dtype bfloat16 --sglang-watchdog-timeout 1200
)
MISC_ARGS=(
    --router-policy round_robin
    --attention-dropout 0 --hidden-dropout 0 --bf16
    --accumulate-allreduce-grads-in-fp32 --attention-softmax-in-fp32
    --distributed-timeout-minutes 60 --update-weight-buffer-size "${UPDATE_WEIGHT_BUFFER_SIZE:-268435456}"
)
# One warmed step on one DP replica per PP stage; disabled with GLM53_PROFILE_ONE_STEP=0.
# Profiled/warmup steps are excluded from formal RL performance comparisons.
if [[ ${GLM53_PROFILE_ONE_STEP:-0} == 1 ]]; then
    MISC_ARGS+=(
        --use-pytorch-profiler --profile-ranks 0 16 32 48
        --profile-step-start 0 --profile-step-end 1
        --tensorboard-dir "${GLM53_PROFILE_LOG_DIR:-$CODE_ROOT/all_logs/long150-operator-profile-first-resume}"
    )
fi
ARGS=(
    --actor-num-nodes 8 --actor-num-gpus-per-node 8 --colocate
    --rollout-health-check-first-wait 2400
    --train-env-vars "$TRAIN_ENV_JSON"
    "${MODEL_ARGS[@]}" "${CKPT_ARGS[@]}" "${ROLLOUT_ARGS[@]}"
    "${PERF_ARGS[@]}" "${OPTIMIZER_ARGS[@]}" "${SGLANG_ARGS[@]}" "${MISC_ARGS[@]}"
)

# All numerical adaptations are in ordinary source files in CODE_ROOT.
export GLM53_ZERO_MISMATCH=1
source "$SCRIPT_DIR/launch_common.sh"
glm53_eight_submit "$@"
```

</details>

<details><summary>env.sh</summary>

```bash
#!/usr/bin/env bash
# Function definitions only; inspection modes do not activate CANN or import Torch.
GLM53_EIGHT_COMMON_ENV=(
    SLIME_ACCELERATOR=npu                         # Slime accelerator selection.
    ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7     # The eight physical NPUs per node.
    RAY_EXPERIMENTAL_NOSET_ASCEND_RT_VISIBLE_DEVICES=1  # Slime assigns NPU IDs.
    RAY_ACCEL_ENV_VAR_OVERRIDE_ON_ZERO=0          # Keep IDs for zero-GPU Ray actors.
    USE_LIBUV=1                                  # Multiplexed TCPStore; CPU compatibility probe passed.
    HCCL_BUFFSIZE=256                            # HCCL communicator buffer, MiB.
    HCCL_HOST_SOCKET_PORT_RANGE=9000-9099          # Rollout host ports; train uses 9200.
    HCCL_NPU_SOCKET_PORT_RANGE=9100-9199           # Rollout NPU ports; train uses 9300.
    HCCL_CONNECT_TIMEOUT=3600                     # Seconds, including first-step JIT.
    HCCL_EXEC_TIMEOUT=3600
    ACL_DEVICE_SYNC_TIMEOUT=3600
    TASK_QUEUE_ENABLE=0                          # Ascend host task queue, same as baseline.
    PYTORCH_NPU_ALLOC_CONF=expandable_segments:False # Existing TMS/offload allocation mode.
    TMS_HOOK_MODE=preload                         # Native allocator interception mode.
    TMS_PRESERVE_PRELOAD_MODE=1                   # Do not silently switch to torch hooks.
    SGLANG_MEMORY_SAVER_CUDA_GRAPH=true           # Manage graph pools through TMS on NPU.
    SGLANG_NPU_DISABLE_ACL_FORMAT_WEIGHT=1        # Keep transferable weights in ND format.
    ASCEND_USE_FIA=1                             # Ascend fused attention path.
    SGLANG_ENABLE_JIT_DEEPGEMM=False              # Do not build CUDA DeepGEMM on NPU.
    SGLANG_OPT_DEEPGEMM_HC_PRENORM=0              # Keep the previous native mHC selection.
    SGLANG_OPT_USE_TILELANG_MHC_PRE=0
    SGLANG_OPT_USE_TILELANG_MHC_POST=0
    SGLANG_RUST_BUILD_MODE=never                  # Use installed Rust extension, no build.
    GLM53_R3_DIRECT_WORKERS=0                     # Routing replay is disabled for this run.
    GLM53_RAY_SIGINT_NONE_COMPAT=1                # Private Ray source compatibility.
    TORCH_DEVICE_BACKEND_AUTOLOAD=0               # SDK setup precedes torch_npu import.
    FLA_NPU_DISABLE_PTH=1                        # Explicit FLA vendor activation below.
    PYTHONNOUSERSITE=1                            # Avoid mixing user-site packages.
    PYTHONDONTWRITEBYTECODE=1                    # Avoid concurrent writes to NFS source.
    OMP_NUM_THREADS=4                            # Bound CPU threads per worker.
    TOKENIZERS_PARALLELISM=false                  # Avoid nested tokenizer thread pools.
    CUDA_DEVICE_MAX_CONNECTIONS=1                # Existing Megatron ordering setting.
)

glm53_eight_activate() {
    local item
    for item in "${GLM53_EIGHT_COMMON_ENV[@]}"; do export "$item"; done
    export GLOO_SOCKET_IFNAME="$FULL_COMM_IFNAME" HCCL_SOCKET_IFNAME="$FULL_COMM_IFNAME"
    export SLIME_HOST_IP="$node_ip"
    export no_proxy="localhost,127.0.0.1,$(IFS=,; echo "${NODE_IPS[*]}")"
    export NO_PROXY="$no_proxy"
    unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY all_proxy RAY_ADDRESS
    unset SSH_CLIENT SSH_CONNECTION SSH_TTY
    unset GLM53_TMS_TEST_PAGEABLE GLM53_TMS_POST7_RELEASE_COMPAT
    unset GLM53_UPDATE_PARITY_PROBE GLM53_PARITY_ARM GLM53_TRACE_DIR
    unset PYTHONSTARTUP
    unset PYTHONPATH LD_LIBRARY_PATH LD_PRELOAD ASCEND_CUSTOM_OPP_PATH ASCEND_OPP_PATH
    unset ASCEND_AICPU_PATH ASCEND_HOME_PATH ASCEND_TOOLKIT_HOME ASCEND_CANN_PACKAGE_PATH
    unset ASCEND_HOME ASCEND_ATB_HOME ATB_HOME_PATH ASDSIP_HOME_PATH
    set +u
    # Activate the pinned release binaries, then point every source path to this delivery.
    source "$DEPS_ROOT/activate.sh"
    source "$CODE_ROOT/dependencies/batch-invariant/opp/vendors/batch_invariant/bin/set_env.bash"
    set -u
    export WORK_ROOT="$CODE_ROOT" SRC="$CODE_ROOT/src"
    export SLIME_ROOT="$SRC/slime-ascend/slime" MEGATRON_PATH="$SRC/Megatron-LM"
    export SLIME_ASCEND_DEPS_ROOT="$SRC" GLM53_NATIVE_ROOT="$SRC"
    export TORCH_DEVICE_BACKEND_AUTOLOAD=0 PYTHONDONTWRITEBYTECODE=1
    export TORCH_EXTENSIONS_DIR="$node_log/torch-extensions" PIP_CACHE_DIR="$node_log/pip"
    export PIP_CONSTRAINT="$CODE_ROOT/constraints.txt"
    export SGLANG_NPU_HC_PRE_TAIL_GUARD=1 SLIME_DESTROY_WORLD_PROCESS_GROUP=0
    /usr/bin/python3 -I -S - "$CANN_ROOT" "$TMPDIR/cann" <<'PY_CANN'
import pathlib, shutil, sys
source, view = pathlib.Path(sys.argv[1]).resolve(), pathlib.Path(sys.argv[2])
view.mkdir()
for entry in source.iterdir():
    (view / entry.name).symlink_to(entry, target_is_directory=entry.is_dir())
shutil.copyfile(source / 'aarch64-linux/ascend_toolkit_install.info', view / 'ascend_toolkit_install.info')
PY_CANN
    export ASCEND_HOME_PATH="$TMPDIR/cann"

    # Optional reuse of a previous run's completed C++ artifacts and SDK view.
    # The source/ABI/dependency checks remain PyTorch/Ninja's responsibility.
    if [[ -n ${GLM53_TORCH_EXTENSIONS_REUSE_RUN:-} ]]; then
        local reuse="$GLM53_TORCH_EXTENSIONS_REUSE_RUN" reuse_node reuse_tmp
        [[ $reuse =~ ^[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}$ ]] || { echo 'Invalid C++ cache source run ID' >&2; return 2; }
        reuse_node="$CODE_ROOT/all_logs/$reuse/$(basename -- "$node_log")"
        reuse_tmp=$(/usr/bin/python3 -I -S - "$reuse" <<'PY_REUSE'
import hashlib,os,sys
print("/tmp/g53e-"+str(os.getuid())+"/"+hashlib.sha256(sys.argv[1].encode()).hexdigest()[:12]+"/cann")
PY_REUSE
)
        if [[ -s "$CODE_ROOT/all_logs/$reuse/head-exit-code" ]] &&
           [[ $(cat "$CODE_ROOT/all_logs/$reuse/head-exit-code") == 0 ]] &&
           [[ -d "$reuse_node/torch-extensions" && -f "$reuse_tmp/ascend_toolkit_install.info" ]] &&
           [[ "$reuse_tmp/aarch64-linux" -ef "$CANN_ROOT/aarch64-linux" ]] &&
           [[ -z $(find "$reuse_node/torch-extensions" -name lock -print -quit) ]]; then
            export TORCH_EXTENSIONS_DIR="$reuse_node/torch-extensions"
            export ASCEND_HOME_PATH="$reuse_tmp"
            echo "[glm53-8node] Reusing validated C++ build cache: $TORCH_EXTENSIONS_DIR"
        else
            echo "[glm53-8node] C++ source cache unavailable; retaining this run's isolated cache"
        fi
    fi
    export LD_LIBRARY_PATH="$CONDA_ENV/lib:${LD_LIBRARY_PATH:-}"
    local dep="$CODE_ROOT/dependencies"
    # Complete source trees, not import overlays. SDK Python packages are retained.
    export PYTHONPATH="$CODE_ROOT:$SLIME_ROOT:$SRC/Megatron-LM:$SRC/MegatronAdaptor:$SRC/TransformerEngineNPU:$SRC/sglang/python:$dep/ray-runtime:$dep/torch-memory-saver:$dep/batch-invariant/python:$CONDA_ENV/lib/python3.12/site-packages:$CANN_ROOT/python/site-packages:$CANN_ROOT/opp/built-in/op_impl/ai_core/tbe"
    export GLM53_ZERO_MISMATCH=1 GLM53_RAY_SIGINT_NONE_COMPAT=1
    export HCCL_OP_EXPANSION_MODE=AICPU_TS
    unset GLM53_TMS_TEST_PAGEABLE SGLANG_RETURN_ORIGINAL_LOGPROB
}
```

</details>

<details><summary>launch_common.sh</summary>

```bash
#!/usr/bin/env bash
# Ray lifecycle only. The recipe owns model/training args; env.sh owns platform setup.
source "$SCRIPT_DIR/env.sh"

glm53_eight_exit_cleanup() {
    local rc=$1 rank=$2 ray_pid=$3 cluster_dir=$4
    trap - EXIT
    # Ray has a separate session. Stop that owned group before touching NFS.
    kill -TERM -- "-$ray_pid" 2>/dev/null || true
    LD_PRELOAD= LD_LIBRARY_PATH= /usr/bin/sleep 3 || true
    kill -KILL -- "-$ray_pid" 2>/dev/null || true
    if (( rank == 0 )); then
        # The local interpreter bounds marker I/O even if the NFS child is stuck.
        LD_PRELOAD= LD_LIBRARY_PATH= /usr/bin/python3 -I -S - "$cluster_dir/head-exit-code" "$rc" <<'PY_EXIT_MARKER'
import os, signal, sys, time
target, rc = sys.argv[1:]
pid = os.fork()
if pid == 0:
    try:
        with open(target, "w") as stream:
            stream.write(rc + "\n")
        os._exit(0)
    except BaseException:
        os._exit(1)
deadline = time.monotonic() + 5
while time.monotonic() < deadline:
    finished, status = os.waitpid(pid, os.WNOHANG)
    if finished:
        if status:
            print("Exit marker write failed; owned Ray group already signaled.", file=sys.stderr)
        break
    time.sleep(0.05)
else:
    try:
        os.kill(pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    print("Exit marker write timed out; owned Ray group already signaled.", file=sys.stderr)
PY_EXIT_MARKER
    fi
    exit "$rc"
}

glm53_eight_usage() {
    local entrypoint
    entrypoint=$(realpath -- "${BASH_SOURCE[-1]}")
    cat <<USAGE
Usage: same script on each node, with the SAME NEW --run-id (timestamp recommended).
  bash "$entrypoint" --check
  bash "$entrypoint" --print-command
  bash "$entrypoint" --print-env
  bash "$entrypoint" --run-id 20261125_release_full288
Optional: --cann-package-manifest /absolute/path/to/ascend_package_load.ini
The manifest is read-only mounted in a private namespace; no shared SDK file changes.
--help/--print-* do not activate Python/CANN, scan data, start Ray or touch NPUs.
--check validates checkpoint/data with system Python; it does not import torch.
Logs: $LOG_ROOT/<run-id>/node<N> for each configured node.
Training settings are in the recipe; platform settings and reasons are in env.sh.
USAGE
}

glm53_eight_submit() {
    local mode=run run_id='' manifest='' arg
    local -a original_args=("$@")
    if (( $# == 0 )); then glm53_eight_usage; return 0; fi
    while (( $# )); do
        arg=$1; shift
        case "$arg" in
            --help|-h) glm53_eight_usage; return 0 ;;
            --check|--print-command|--print-env)
                [[ $mode == run ]] || { echo 'Choose one inspection mode' >&2; return 2; }
                mode=${arg#--} ;;
            --run-id) [[ $# -gt 0 ]] || return 2; run_id=$1; shift ;;
            --cann-package-manifest) [[ $# -gt 0 && $1 == /* ]] || return 2; manifest=$1; shift ;;
            *) echo "Unknown argument: $arg" >&2; return 2 ;;
        esac
    done
    if [[ $mode == print-command ]]; then
        printf '%q ' "$CONDA_ENV/bin/python" -u "$SLIME_ROOT/train.py" "${ARGS[@]}"
        printf '\n'; return 0
    fi
    if [[ $mode == print-env ]]; then
        printf '%s\n' '[all nodes: explicit platform environment]' "${GLM53_EIGHT_COMMON_ENV[@]}"
        printf '%s\n' "GLOO_SOCKET_IFNAME=$FULL_COMM_IFNAME" "HCCL_SOCKET_IFNAME=$FULL_COMM_IFNAME"
        printf '%s\n' 'SLIME_HOST_IP=<this node communication IP>'
        printf '%s\n' 'HCCL_OP_EXPANSION_MODE=AICPU_TS'
        printf '%s\n' '[training actors only]' "$TRAIN_ENV_JSON"
        printf '%s\n' "CANN package manifest: ${manifest:-shared default (no private override)}"
        return 0
    fi
    if [[ $mode == run ]]; then
        [[ $run_id =~ ^[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}$ ]] || {
            echo 'Supply --run-id NAME (a new, identical name on every configured node).' >&2; return 2;
        }
    fi

    # Optional workaround must be explicit. Mount only inside this launch process.
    if [[ $mode == run && -n $manifest ]]; then
        local shared_manifest="$CANN_ROOT/aarch64-linux/conf/ascend_package_load.ini"
        [[ -f $manifest && -f $shared_manifest ]] || { echo 'CANN manifest file missing' >&2; return 2; }
        if [[ ! $manifest -ef $shared_manifest ]]; then
            local entrypoint
            entrypoint=$(realpath -- "${BASH_SOURCE[-1]}")
            exec unshare --mount --propagation private bash -euc '
                mount --bind "$1" "$2"
                mount -o remount,bind,ro "$2"
                shift 2
                exec bash "$@"
            ' -- "$manifest" "$shared_manifest" "$entrypoint" "${original_args[@]}"
        fi
    fi

    /usr/bin/python3 -I -S - "$HF_CHECKPOINT" "$PROMPT_DATA" "${#NODE_IPS[@]}" "${ARGS[@]}" <<'PY_CHECK'
import json, pathlib, sys
root = pathlib.Path(sys.argv[1])
expected_nodes = int(sys.argv[3])
args = sys.argv[4:]
def option(name, default=None):
    if name not in args:
        assert default is not None, f'Missing {name}'
        return default
    assert args.count(name) == 1, f'Duplicate {name}'
    return args[args.index(name) + 1]
world = int(option('--actor-num-nodes')) * int(option('--actor-num-gpus-per-node'))
tp = int(option('--tensor-model-parallel-size'))
pp = int(option('--pipeline-model-parallel-size'))
cp = int(option('--context-parallel-size'))
ep = int(option('--expert-model-parallel-size'))
experts = int(option('--num-experts'))
batch = int(option('--global-batch-size'))
micro = int(option('--micro-batch-size'))
assert world == expected_nodes * 8 and min(tp, pp, cp, ep, experts, batch, micro) > 0
assert world % (tp * pp * cp) == 0 and world % (tp * pp * ep) == 0
assert experts % ep == 0
assert batch % ((world // (tp * pp * cp)) * micro) == 0
cfg = json.loads((root / 'config.json').read_text())['text_config']
expected = {'num_hidden_layers': 45, 'hidden_size': 4096, 'n_routed_experts': experts,
            'num_experts_per_tok': 8, 'vocab_size': 154880}
for key, value in expected.items():
    assert cfg[key] == value, (key, cfg[key], value)
index = json.loads((root / 'model.safetensors.index.json').read_text())
shards = set(index['weight_map'].values())
missing = [name for name in shards if not (root / name).is_file()]
assert not missing, missing
input_key = option('--input-key', 'prompt')
label_key = option('--label-key', 'label')
multimodal = json.loads(option('--multimodal-keys', '{}'))
count = 0
with open(sys.argv[2]) as f:
    for line in f:
        if line.strip():
            sample = json.loads(line)
            assert input_key in sample and label_key in sample
            if 'image' in multimodal:
                images = sample.get(multimodal['image'])
                assert isinstance(images, list) and images, f'No images in sample {count}'
                for image in images:
                    path = image.get('image') if isinstance(image, dict) else image
                    assert isinstance(path, str) and pathlib.Path(path).is_absolute(), path
                    assert pathlib.Path(path).is_file(), path
            count += 1
assert count > 0
print(f'CHECK PASSED: {world} NPUs, TP/PP/CP/EP={tp}/{pp}/{cp}/{ep}, '
      f'DP={world // (tp * pp * cp)}, {experts} experts, {len(shards)} shards, {count} samples')
PY_CHECK
    [[ $mode != check ]] || return 0

    local rank=-1 i address
    local addresses
    addresses=$(ip -o -4 addr show dev "$FULL_COMM_IFNAME")
    for i in "${!NODE_IPS[@]}"; do
        address=${NODE_IPS[$i]}
        if awk '{print $4}' <<< "$addresses" | cut -d/ -f1 | grep -Fxq "$address"; then
            [[ $rank == -1 ]] || { echo 'Multiple configured node IPs found' >&2; return 2; }
            rank=$i
        fi
    done
    (( rank >= 0 )) || { echo "No configured cluster IP on $FULL_COMM_IFNAME" >&2; return 2; }
    local node_ip=${NODE_IPS[$rank]} master_ip=${NODE_IPS[0]}
    local gcs_port=25040 dashboard_port=25041
    echo "[glm53-${#NODE_IPS[@]}node] rank=$rank node=$node_ip master=$master_ip interface=$FULL_COMM_IFNAME"


    ulimit -c 0
    ulimit -n 65535
    mkdir -p "/tmp/glm53-lh-$UID"
    exec 9>"/tmp/glm53-lh-$UID/single-node.lock"
    flock -n 9 || { echo 'This node already has an lh training job' >&2; return 75; }
    local node_log cluster_dir
    cluster_dir="$LOG_ROOT/$run_id"

    node_log="$cluster_dir/node$((${NODE_LOG_START:-21}+rank))"
    mkdir -p "$cluster_dir"
    # A run ID must never reuse an earlier node session or completion marker.
    mkdir "$node_log" || { echo "Run ID already used on this node: $run_id" >&2; return 2; }
    exec > >(tee -a "$node_log/launcher.log") 2>&1
    npu-smi info > "$node_log/npu-before.txt"
    if [[ $(grep -c 'No running processes found' "$node_log/npu-before.txt") != 8 ]]; then
        echo 'NPU processes are present; stop the existing workload first' >&2; return 75
    fi
    [[ ! -e "$cluster_dir/head-exit-code" ]] || { echo 'Run ID has already completed' >&2; return 2; }
    local short_id
    short_id=$(printf '%s' "$run_id" | sha256sum | cut -c1-12)
    export TMPDIR="/tmp/g53e-$UID/$short_id"
    mkdir -p "$(dirname "$TMPDIR")"
    mkdir "$TMPDIR" || { echo "Local session already exists: $TMPDIR" >&2; return 2; }
    export RAY_TMPDIR="$TMPDIR/ray"
    # Same binary/toolchain, per-node content-keyed compiler cache retained across runs.
    export TRITON_CACHE_DIR="${GLM53_TRITON_CACHE_ROOT:-$CODE_ROOT/cache/triton}/node$((${NODE_LOG_START:-21}+rank))"
    export TORCH_EXTENSIONS_DIR="$node_log/torch-extensions"
    printf '%s\n' "$TRITON_CACHE_DIR" > "$node_log/triton-cache-path.txt"
    export HF_MODULES_CACHE="$node_log/hf_modules" HF_HOME="$node_log/huggingface"
    export XDG_CACHE_HOME="$node_log/xdg" ASCEND_WORK_PATH="$node_log/ascend"
    export ASCEND_PROCESS_LOG_PATH="$node_log/ascend/plog"
    mkdir -p "$ASCEND_PROCESS_LOG_PATH"
    mkdir -p "$TRITON_CACHE_DIR" "$TORCH_EXTENSIONS_DIR" "$HF_MODULES_CACHE"
    # Store one run-scoped admin key before any Ray process starts.
    if (( rank == 0 )); then
        /usr/bin/python3 -I -S - "$cluster_dir/.admin-api-key" <<'PY_ADMIN'
import os, secrets, sys
fd = os.open(sys.argv[1], os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
with os.fdopen(fd, "w") as stream:
    stream.write(secrets.token_urlsafe(36) + "\n")
PY_ADMIN
    else
        for ((i=0; i<60; i++)); do
            [[ -s "$cluster_dir/.admin-api-key" ]] && break
            sleep 1
        done
    fi
    [[ -s "$cluster_dir/.admin-api-key" ]] || { echo 'Run admin key initialization timed out' >&2; return 2; }
    IFS= read -r SGLANG_ADMIN_API_KEY < "$cluster_dir/.admin-api-key"
    export SGLANG_ADMIN_API_KEY
    glm53_eight_activate
    cat > "$node_log/actor.yaml" <<'YAML'
megatron:
  - role: actor
    overrides:
      disable_param_buffers_cpu_backup: false
      disable_grad_buffers_cpu_backup: false
YAML
    ARGS+=(--megatron-config-path "$node_log/actor.yaml")
    if [[ ${GLM53_EXPORT_EVAL:-0} == 1 ]]; then
        ARGS+=(--save-debug-rollout-data "$cluster_dir/evaluation-{rollout_id}.pt")
    fi
    if [[ ${GLM53_SAVE_TRAIN_DATA:-0} == 1 ]]; then
        mkdir -p "$cluster_dir/verification"
        ARGS+=(--save-debug-train-data "$cluster_dir/verification/train-{rollout_id}.pt")
    fi
    cd "$SLIME_ROOT"
    local -a ray_args=(start --block --node-ip-address="$node_ip" --num-cpus=48
        --resources='{"NPU":8}' --disable-usage-stats
        --object-manager-port=25042 --node-manager-port=25043
        --dashboard-agent-grpc-port=25045 --dashboard-agent-listen-port=25046
        --runtime-env-agent-port=25047 --metrics-export-port=25048
        --min-worker-port=28600 --max-worker-port=28999)
    if (( rank == 0 )); then
        ray_args+=(--head --port="$gcs_port" --dashboard-host="$master_ip"
            --dashboard-port="$dashboard_port" --ray-client-server-port=25044 --temp-dir="$RAY_TMPDIR")
    else
        local ready=0
        for ((i=0; i<450; i++)); do
            [[ ! -e "$cluster_dir/head-exit-code" ]] || { echo 'Head has exited'; return 1; }
            if env -u LD_LIBRARY_PATH -u LD_PRELOAD /usr/bin/curl --noproxy '*' --max-time 2 -fsS \
                "http://$master_ip:$dashboard_port/api/jobs/" >/dev/null 2>&1; then ready=1; break; fi
            sleep 2
        done
        (( ready )) || { echo 'Timed out waiting for head'; return 1; }
        ray_args+=(--address="$master_ip:$gcs_port")
    fi
    setsid "$CONDA_ENV/bin/ray" "${ray_args[@]}" > "$node_log/ray-start.log" 2>&1 &
    local ray_pid=$!
    # Values captured in the trap survive this function returning. Only our process group is stopped.
    trap "$(printf 'glm53_eight_exit_cleanup "$?" %q %q %q' "$rank" "$ray_pid" "$cluster_dir")" EXIT
    trap 'exit 130' INT
    trap 'exit 143' TERM
    printf '%s\n' "$ray_pid" > "$node_log/ray.pid"
    if (( rank != 0 )); then
        while [[ ! -e "$cluster_dir/head-exit-code" ]]; do
            kill -0 "$ray_pid" 2>/dev/null || { tail -60 "$node_log/ray-start.log"; return 1; }
            sleep 5
        done
        return "$(cat "$cluster_dir/head-exit-code")"
    fi
    local ready=0
    for ((i=0; i<300; i++)); do
        if env -u LD_LIBRARY_PATH -u LD_PRELOAD /usr/bin/curl --noproxy '*' --max-time 2 -fsS \
            "http://$master_ip:$dashboard_port/api/jobs/" >/dev/null 2>&1; then ready=1; break; fi
        kill -0 "$ray_pid" 2>/dev/null || { tail -60 "$node_log/ray-start.log"; return 1; }
        sleep 2
    done
    (( ready )) || { echo 'Head dashboard startup timed out'; return 1; }
    "$CONDA_ENV/bin/python" - "$master_ip:$gcs_port" "${NODE_IPS[@]}" <<'PY_NODES'
import ray, sys, time
ray.init(address=sys.argv[1])
expected = set(sys.argv[2:])
deadline = time.monotonic() + 900
while time.monotonic() < deadline:
    nodes = [n for n in ray.nodes() if n['Alive']]
    found = {n['NodeManagerAddress']: n['Resources'].get('NPU', 0) for n in nodes}
    if set(found) - expected:
        raise RuntimeError(f'Unexpected nodes in cluster: {found}')
    if set(found) == expected and all(v == 8 for v in found.values()):
        print(f'All {len(expected)} nodes / {len(expected) * 8} NPUs ready:', found, flush=True)
        break
    print('Waiting for nodes:', found, flush=True)
    time.sleep(10)
else:
    raise RuntimeError(f'Timed out waiting for {len(expected)} nodes / {len(expected) * 8} NPUs')
ray.shutdown()
PY_NODES
    printf '%q ' "$CONDA_ENV/bin/python" -u "$SLIME_ROOT/train.py" "${ARGS[@]}" > "$cluster_dir/command.sh"
    printf '\n' >> "$cluster_dir/command.sh"
    # Every raylet already has its own initialized environment and local fast SLIME_HOST_IP.
    # Do not distribute the head node's IP, cache paths or temporary SDK view to other nodes.
    printf '%s\n' '{}' > "$cluster_dir/runtime-env.json"
    "$CONDA_ENV/bin/ray" job submit --submission-id="glm53-full-$run_id" \
        --address="http://$master_ip:$dashboard_port" \
        --runtime-env-json="$(cat "$cluster_dir/runtime-env.json")" \
        -- bash "$cluster_dir/command.sh"
}
```

</details>

<details><summary>aligned-model-args.sh</summary>

```bash
#!/usr/bin/env bash

# GLM-5.3 Flash (checkpoint model_type: glm5_next).
# KDA / no-RoPE MLA, 4-token pooled DSA, 4-stream mHC, and CogViT.
MODEL_ARGS=(
    --spec slime_plugins.models.glm5_next.model get_glm5_next_model_provider
    --model-name glm5_next
    --num-layers 45
    --hidden-size 4096
    --ffn-hidden-size 12288
    --num-attention-heads 64
    --num-query-groups 64
    --kv-channels 256
    --q-lora-rank 1536
    --kv-lora-rank 512
    --vocab-size 154880
    --make-vocab-size-divisible-by 64
    --disable-bias-linear
    --swiglu
    --untie-embeddings-and-output-weights
    --position-embedding-type none
    --normalization RMSNorm
    --norm-epsilon 1e-5
    --rotary-base 800000
    --num-experts "${NUM_EXPERTS:-288}"
    --moe-layer-freq '[0]*3+[1]*42'
    --moe-ffn-hidden-size 2048
    --moe-shared-expert-intermediate-size 2048
    --moe-router-topk 8
    --moe-router-score-function sigmoid
    --moe-router-pre-softmax
    --moe-router-enable-expert-bias
    --moe-router-bias-update-rate 0
    --moe-router-load-balancing-type seq_aux_loss
    --moe-router-topk-scaling-factor 2.5
    --moe-aux-loss-coeff 0
    --moe-router-dtype fp32
    --moe-grouped-gemm
    --moe-permute-fusion
    --freeze-indexer
    --enable-experimental
)
```

</details>

<details><summary>aligned-command.sh</summary>

```bash
/mnt/share/l00804615/glm5.3flash_release/conda/bin/python -u /mnt/share/w00876333/glm5.3/new_base_zero_mismatch_1201/src/slime-ascend/slime/train.py --actor-num-nodes 8 --actor-num-gpus-per-node 8 --colocate --rollout-health-check-first-wait 2400 --train-env-vars $'{\n  "HCCL_HOST_SOCKET_PORT_RANGE":"9200-9299",\n  "HCCL_NPU_SOCKET_PORT_RANGE":"9300-9399",\n  "GLM53_MOE_DISPATCH_CHUNK_SIZE":"512",\n  "GLM53_EXPERT_TOKEN_CHUNK_SIZE":"1024",\n  "TASK_QUEUE_ENABLE":"0",\n  "GLM53_CONV_BACKEND":"ascendc",\n  "GLM53_MHC_BACKEND":"ascendc",\n  "GLM53_KPOOL_BACKEND":"ascendc",\n  "GLM53_SWIGLU_BACKEND":"ascendc",\n  "GLM53_KDA_SEQUENCE_MODE":"packed"\n}' --spec slime_plugins.models.glm5_next.model get_glm5_next_model_provider --model-name glm5_next --num-layers 45 --hidden-size 4096 --ffn-hidden-size 12288 --num-attention-heads 64 --num-query-groups 64 --kv-channels 256 --q-lora-rank 1536 --kv-lora-rank 512 --vocab-size 154880 --make-vocab-size-divisible-by 64 --disable-bias-linear --swiglu --untie-embeddings-and-output-weights --position-embedding-type none --normalization RMSNorm --norm-epsilon 1e-5 --rotary-base 800000 --num-experts 288 --moe-layer-freq \[0\]\*3+\[1\]\*42 --moe-ffn-hidden-size 2048 --moe-shared-expert-intermediate-size 2048 --moe-router-topk 8 --moe-router-score-function sigmoid --moe-router-pre-softmax --moe-router-enable-expert-bias --moe-router-bias-update-rate 0 --moe-router-load-balancing-type seq_aux_loss --moe-router-topk-scaling-factor 2.5 --moe-aux-loss-coeff 0 --moe-router-dtype fp32 --moe-grouped-gemm --moe-permute-fusion --freeze-indexer --enable-experimental --hf-checkpoint /mnt/weight/GLM-5.3-Flash-BF16 --load /mnt/weight/GLM-5.3-Flash-BF16 --megatron-to-hf-mode raw --start-rollout-id 0 --ckpt-format torch_dist --rollout-session-id glm53-full-1201-validation --freeze-params-name-list model.visual.\* --prompt-data /mnt/share/l00804615/datasets/geo3k_imgurl/train.jsonl --input-key problem --label-key answer --apply-chat-template --multimodal-keys \{\"image\":\"images\"\} --rm-type deepscaler --seed 522 --rollout-seed 42 --num-rollout 5 --rollout-batch-size 16 --n-samples-per-prompt 8 --global-batch-size 128 --micro-batch-size 1 --rollout-max-response-len 2048 --rollout-temperature 1 --rollout-top-p 1 --rollout-max-prompt-len 2048 --rollout-max-context-len 4096 --advantage-estimator grpo --pg-loss-type reinforce --rollout-data-transport object-store --tensor-model-parallel-size 1 --pipeline-model-parallel-size 4 --decoder-first-pipeline-num-layers 12 --decoder-last-pipeline-num-layers 11 --context-parallel-size 1 --expert-model-parallel-size 16 --expert-tensor-parallel-size 1 --moe-token-dispatcher-type alltoall --recompute-granularity full --recompute-method uniform --recompute-num-layers 1 --seq-length 4096 --max-position-embeddings 65536 --use-dynamic-batch-size --max-tokens-per-gpu 4096 --data-pad-size-multiplier 128 --log-probs-chunk-size 256 --optimizer adam --lr 1e-6 --lr-decay-style constant --weight-decay 0.1 --adam-beta1 0.9 --adam-beta2 0.98 --optimizer-cpu-offload --use-precision-aware-optimizer --no-pin-cpu-grads --no-pin-cpu-params --overlap-cpu-optimizer-d2h-h2d --rollout-num-gpus-per-engine 16 --sglang-enable-deterministic-inference --sglang-linear-attn-decode-backend triton --sglang-device npu --sglang-attention-backend ascend --sglang-tp-size 16 --sglang-dp-size 1 --sglang-attn-dp-size 16 --sglang-ep-size 16 --sglang-enable-dp-lm-head --sglang-moe-dense-tp-size 1 --sglang-mm-enable-dp-encoder --sglang-disable-shared-experts-fusion --sglang-weight-loader-prefetch-checkpoints --sglang-weight-loader-prefetch-num-threads 1 --sglang-mem-fraction-static 0.65 --sglang-context-length 4096 --sglang-max-running-requests 64 --sglang-chunked-prefill-size 8192 --sglang-disable-overlap-schedule --sglang-disable-prefill-cuda-graph --sglang-cuda-graph-bs-decode 1 2 4 8 16 24 32 64 --sglang-page-size 512 --sglang-mamba-track-interval 512 --sglang-mamba-full-memory-ratio 1.0 --sglang-mamba-ssm-dtype float32 --sglang-mamba-radix-cache-strategy extra_buffer --sglang-hybrid-cache-checkpoints-level 3 --sglang-sampling-backend ascend --sglang-boundary-reduction rs+rsv --sglang-moe-a2a-backend none --sglang-kv-cache-dtype bfloat16 --sglang-watchdog-timeout 1200 --router-policy round_robin --attention-dropout 0 --hidden-dropout 0 --bf16 --accumulate-allreduce-grads-in-fp32 --attention-softmax-in-fp32 --distributed-timeout-minutes 60 --update-weight-buffer-size 268435456 --megatron-config-path /mnt/share/w00876333/glm5.3/rl_8x8_1203/rl5_1203_topo_222826/logs/rl5_1203_topo_222826/node21/actor.yaml
```

</details>

<details><summary>aligned-actor.yaml</summary>

```text
megatron:
  - role: actor
    overrides:
      disable_param_buffers_cpu_backup: false
      disable_grad_buffers_cpu_backup: false
```

</details>

<details><summary>aligned-runtime-env.json</summary>

```json
{}
```

</details>

<details><summary>run-glm53-pr142-geo3k-8x8-round-robin.sh</summary>

```bash
#!/usr/bin/env bash
# Full288 Geo3K on rack11os1-8, eight A5 NPUs per node.
set -euo pipefail
ROOT=/mnt/share/l00804615/glm5.3_flash_pr142
mode=${1:-check}
case "$mode" in check|node|submit) ;; *) echo "Usage: $0 {check|node|submit}" >&2; exit 2;; esac
shift || true
umask 077
set +u
source "$ROOT/miniconda3/etc/profile.d/conda.sh"
source "$ROOT/cann/ascend-toolkit/set_env.sh"
source "$ROOT/cann/nnal/atb/set_env.sh" --cxx_abi=1
conda activate "$ROOT/envs/glm53"
set -u
[[ $SLIME_ROOT == "$ROOT/src/slime-ascend/slime" ]]
export HF_CHECKPOINT=${HF_CHECKPOINT:-/mnt/weight/GLM-5.3-Flash-BF16}
export PROMPT_DATA=${PROMPT_DATA:-/mnt/share/l00804615/datasets/geo3k_imgurl/train.jsonl}
export HCCL_SOCKET_IFNAME=enp39s0f0 GLOO_SOCKET_IFNAME=enp39s0f0
export SLIME_HOST_IP=$(ip -o -4 addr show dev enp39s0f0 | awk '{print $4}' | cut -d/ -f1)
[[ "$SLIME_HOST_IP" =~ ^197\.53\.(3[7-9]|4[0-4])\.1$ ]]
head_ip=197.53.37.1
export RAY_USAGE_STATS_ENABLED=0
export no_proxy="${no_proxy:+$no_proxy,}127.0.0.1,localhost,$(printf '197.53.%s.1,' {37..44})"
export NO_PROXY="$no_proxy"
if [[ "$mode" != check ]]; then
    : "${RUN_ID:?Set the same timestamped RUN_ID on all eight nodes}"
    [[ "$RUN_ID" =~ ^[0-9]{8}_[0-9]{6}$ ]]
    log_dir="$ROOT/cache/work/${RUN_ID}_geo3k_full288_8x8/$(hostname -s)"
    mkdir -p "$log_dir"
    cd "$log_dir"
    export ASCEND_WORK_PATH="$log_dir/ascend" ASCEND_PROCESS_LOG_PATH="$log_dir/ascend/plog"
    mkdir -p "$ASCEND_PROCESS_LOG_PATH"
fi
if [[ "$mode" == node ]]; then
    npu-smi info >"$log_dir/npu-before.log"
    [[ $(grep -c 'No running processes found in NPU' "$log_dir/npu-before.log") == 8 ]] || { echo "Expected 8 idle NPUs" >&2; exit 1; }
    if pgrep -x raylet >/dev/null; then echo "Existing Ray node on $(hostname)" >&2; exit 1; fi
    common=(--block --disable-usage-stats --node-ip-address="$SLIME_HOST_IP" --num-cpus=96 --object-store-memory=34359738368)
    unset RAY_ADDRESS RAY_API_SERVER_ADDRESS
    if [[ "$SLIME_HOST_IP" == "$head_ip" ]]; then
        exec ray start --head --port=28654 --include-dashboard=true --dashboard-host=127.0.0.1 --dashboard-port=28653 --temp-dir="/tmp/g53-$RUN_ID" "${common[@]}" >"$log_dir/ray.log" 2>&1
    fi
    exec ray start --address="$head_ip:28654" "${common[@]}" >"$log_dir/ray.log" 2>&1
fi
export RAY_ADDRESS="$head_ip:28654"
: "${HF_CHECKPOINT:?Set HF_CHECKPOINT to the model directory}"
: "${PROMPT_DATA:?Set PROMPT_DATA to the training JSONL}"
: "${SLIME_ROOT:?Source activate.sh from the GLM-5.3 installation before starting Ray}"
NUM_ROLLOUT=${NUM_ROLLOUT:-1000}
ROLLOUT_SESSION_ID=${ROLLOUT_SESSION_ID:-$(python -c 'import uuid; print(uuid.uuid4().hex)')}
export PYTORCH_NPU_ALLOC_CONF=${PYTORCH_NPU_ALLOC_CONF:-expandable_segments:False}

# Ray actors inherit these settings through the job's runtime environment.
export SGLANG_ADMIN_API_KEY="${SGLANG_ADMIN_API_KEY:-$(python -c 'import secrets; print(secrets.token_urlsafe(32))')}"
export HCCL_OP_EXPANSION_MODE=AI_CPU SLIME_DESTROY_WORLD_PROCESS_GROUP=0
export ASCEND_USE_FIA=1 GLM53_R3_DIRECT_WORKERS=1
export RAY_EXPERIMENTAL_NOSET_ASCEND_RT_VISIBLE_DEVICES=1 RAY_ACCEL_ENV_VAR_OVERRIDE_ON_ZERO=0
export HCCL_BUFFSIZE=${HCCL_BUFFSIZE:-256} DEEPEP_HCCL_BUFFSIZE=${DEEPEP_HCCL_BUFFSIZE:-768}
export HCCL_CONNECT_TIMEOUT=${HCCL_CONNECT_TIMEOUT:-3600} HCCL_EXEC_TIMEOUT=${HCCL_EXEC_TIMEOUT:-3600}
export ACL_DEVICE_SYNC_TIMEOUT=${ACL_DEVICE_SYNC_TIMEOUT:-3600}
# The colocated rollout and training communicators need separate port ranges.
export HCCL_HOST_SOCKET_PORT_RANGE=${HCCL_HOST_SOCKET_PORT_RANGE:-60000-60099}
export HCCL_NPU_SOCKET_PORT_RANGE=${HCCL_NPU_SOCKET_PORT_RANGE:-61000-61099}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4} TOKENIZERS_PARALLELISM=${TOKENIZERS_PARALLELISM:-false}
export USE_LIBUV=${USE_LIBUV:-0} CUDA_DEVICE_MAX_CONNECTIONS=${CUDA_DEVICE_MAX_CONNECTIONS:-1}
export SLIME_ACCELERATOR=npu TMS_HOOK_MODE=preload TMS_PRESERVE_PRELOAD_MODE=1
export HCCL_SOCKET_IFNAME=${HCCL_SOCKET_IFNAME:-eth0}
export GLOO_SOCKET_IFNAME=${GLOO_SOCKET_IFNAME:-$HCCL_SOCKET_IFNAME}
export TORCH_GLOO_LAZY_INIT=1 TASK_QUEUE_ENABLE=0
export GLM53_KDA_SEQUENCE_MODE=packed GLM53_KDA_FWD_HEAD_CHUNK_SIZE=1 GLM53_KDA_BWD_HEAD_CHUNK_SIZE=64
export GLM53_MOE_DISPATCH_CHUNK_SIZE=512 GLM53_EXPERT_TOKEN_CHUNK_SIZE=1024
export SGLANG_MEMORY_SAVER_CUDA_GRAPH=true SGLANG_NPU_DISABLE_ACL_FORMAT_WEIGHT=1
export SGLANG_NPU_PRE_OFFLOAD_FENCE=1 SGLANG_ENABLE_JIT_DEEPGEMM=False
export SGLANG_RUST_BUILD_MODE=never
export SGLANG_OPT_DEEPGEMM_HC_PRENORM=0 SGLANG_OPT_USE_TILELANG_MHC_PRE=0 SGLANG_OPT_USE_TILELANG_MHC_POST=0

# The full checkpoint has 45 layers and 288 routed experts.
python - "$HF_CHECKPOINT/config.json" <<'PY'
import json
import sys

with open(sys.argv[1]) as stream:
    config = json.load(stream)
text = config.get("text_config", config)
for key, expected in (("num_hidden_layers", 45), ("n_routed_experts", 288), ("num_experts_per_tok", 8)):
    if text.get(key) != expected:
        raise SystemExit(f"Expected GLM-5.3 Flash 300B {key}={expected}, got {text.get(key)!r}")
PY
source "$SLIME_ROOT/scripts/models/glm5.3-flash-300B.sh"

CLUSTER_ARGS=(
    --actor-num-nodes 8
    --actor-num-gpus-per-node 8
    --num-gpus-per-node 8
    --rollout-num-gpus 64
    --colocate
)

CKPT_ARGS=(
    --hf-checkpoint "$HF_CHECKPOINT"
    --load "$HF_CHECKPOINT" --megatron-to-hf-mode raw --finetune --start-rollout-id 0
)

ROLLOUT_ARGS=(
    --prompt-data "$PROMPT_DATA"
    --input-key "${INPUT_KEY:-problem}"
    --label-key "${LABEL_KEY:-answer}"
    --apply-chat-template
    --multimodal-keys '{"image":"images"}'
    --rm-type "${RM_TYPE:-deepscaler}"
    --seed 522
    --num-rollout "$NUM_ROLLOUT"
    --num-steps-per-rollout 1
    --rollout-session-id "$ROLLOUT_SESSION_ID"
    --rollout-batch-size 16
    --n-samples-per-prompt 8
    --global-batch-size 128
    --micro-batch-size 1
    --rollout-max-response-len 2048
    --rollout-temperature 1
    --rollout-top-p 1
    --rollout-top-k -1
    --rollout-seed 42
    --rollout-max-prompt-len 2048
    --rollout-max-context-len 4096
)
CHAT_TEMPLATE_KWARGS=${CHAT_TEMPLATE_KWARGS:-'{}'}
ROLLOUT_ARGS+=(--apply-chat-template-kwargs "$CHAT_TEMPLATE_KWARGS")

GRPO_ARGS=(
    --advantage-estimator grpo
    --pg-loss-type reinforce
    --entropy-coef 0 --kl-coef 0 --kl-loss-coef 0
    --eps-clip 0.2 --eps-clip-high 0.2
    --tis-clip-low 0 --tis-clip 2.0
)

PERF_ARGS=(
    --tensor-model-parallel-size 1
    --pipeline-model-parallel-size 4
    --decoder-first-pipeline-num-layers 12
    --decoder-last-pipeline-num-layers 11
    --context-parallel-size 1
    --expert-model-parallel-size 16
    --expert-tensor-parallel-size 1
    --moe-token-dispatcher-type alltoall
    --recompute-granularity full
    --recompute-method uniform
    --recompute-num-layers 1
    --seq-length 4096
    --max-position-embeddings 65536
    --use-dynamic-batch-size
    --max-tokens-per-gpu 4096
    --log-probs-max-tokens-per-gpu 4096
    --data-pad-size-multiplier 128
    --log-probs-chunk-size 256
)

OPTIMIZER_ARGS=(
    --optimizer adam
    --lr 1e-6
    --lr-decay-style constant
    --weight-decay 0.1
    --adam-beta1 0.9
    --adam-beta2 0.98
    --adam-eps 1e-8 --clip-grad 1.0
    --no-load-optim
    --no-load-rng
    --no-save-optim
    --freeze-params-name-list 'model.visual.*'
    --optimizer-cpu-offload
    --optimizer-offload-fraction 1.0
    --use-distributed-optimizer
    --use-precision-aware-optimizer
    --no-pin-cpu-grads --no-pin-cpu-params
    --overlap-cpu-optimizer-d2h-h2d
)

SGLANG_ARGS=(
    # Each TP16 engine spans two 8-NPU nodes.
    --rollout-num-gpus-per-engine 16
    --sglang-device npu
    --sglang-attention-backend ascend
    --sglang-dp-size 1 --sglang-attn-dp-size 16
    --sglang-moe-a2a-backend deepep
    --sglang-ep-size 16 --sglang-enable-dp-lm-head --sglang-moe-dense-tp-size 1
    --sglang-mm-enable-dp-encoder
    --sglang-disable-shared-experts-fusion
    --sglang-weight-loader-prefetch-checkpoints
    --sglang-weight-loader-prefetch-num-threads 1
    --sglang-mem-fraction-static 0.65
    --sglang-context-length 4096
    --sglang-max-running-requests 64
    --sglang-chunked-prefill-size 8192
    --sglang-disable-overlap-schedule
    --sglang-cuda-graph-bs-decode 1 2 4 8 16 24 32 64
    --sglang-page-size 512
    --sglang-mamba-track-interval 512
    --sglang-mamba-full-memory-ratio 1.0
    --sglang-hybrid-cache-checkpoints-level 3
    --sglang-disable-prefill-cuda-graph
    --sglang-kv-cache-dtype bfloat16
    --sglang-watchdog-timeout 1200
    --sglang-server-concurrency 512
)

TRAINING_ARGS=(
    --router-policy round_robin
    --attention-dropout 0
    --hidden-dropout 0
    --bf16
    --accumulate-allreduce-grads-in-fp32
    --attention-softmax-in-fp32
    --rollout-health-check-first-wait 600
    --rollout-health-check-interval 600
    --rollout-health-check-timeout 600
    --distributed-timeout-minutes 60
    --update-weight-buffer-size 268435456
    --update-weight-mode full --update-weight-transport nccl
    --rollout-data-transport object-store
    --use-rollout-routing-replay
    --routing-replay-prefetch-microbatches 1
)

TRAIN_ENV_JSON=$(python - <<'PY'
import json
import os

settings = dict(
    BASH_ENV="/dev/null",
    HCCL_OP_EXPANSION_MODE="AI_CPU",
    GLM53_CONV_BACKEND="ascendc",
    GLM53_MHC_BACKEND="ascendc",
    GLM53_KPOOL_BACKEND="ascendc",
    GLM53_SWIGLU_BACKEND="ascendc",
    GLM53_MOE_DISPATCH_CHUNK_SIZE="512",
    GLM53_EXPERT_TOKEN_CHUNK_SIZE="1024",
    GLM53_KDA_SEQUENCE_MODE="packed",
    TASK_QUEUE_ENABLE="0",
    HCCL_HOST_SOCKET_PORT_RANGE="9200-9299",
    HCCL_NPU_SOCKET_PORT_RANGE="9300-9399",
)
settings.update({k: v for k, v in os.environ.items() if k.startswith("GLM53_")})
settings.update(json.loads(os.environ.get("TRAIN_ENV_JSON", "{}")))
print(json.dumps(settings))
PY
)
CLUSTER_ARGS+=(--train-env-vars "$TRAIN_ENV_JSON")

RUNTIME_ENV=$(python - <<'PY'
import json
import os

prefixes = ("GLM53_", "SGLANG_", "TMS_", "HCCL_", "FLA_NPU_")
worker_keys = {
    "RAY_ADDRESS", "ACL_DEVICE_SYNC_TIMEOUT", "ASCEND_CUSTOM_OPP_PATH", "ASCEND_USE_FIA", "CUDA_DEVICE_MAX_CONNECTIONS",
    "DEEPEP_HCCL_BUFFSIZE", "GLOO_SOCKET_IFNAME", "OMP_NUM_THREADS", "PYTORCH_NPU_ALLOC_CONF",
    "RAY_EXPERIMENTAL_NOSET_ASCEND_RT_VISIBLE_DEVICES", "RAY_ACCEL_ENV_VAR_OVERRIDE_ON_ZERO",
    "SLIME_ACCELERATOR", "SLIME_DESTROY_WORLD_PROCESS_GROUP", "TOKENIZERS_PARALLELISM",
    "TORCH_DEVICE_BACKEND_AUTOLOAD", "TORCH_GLOO_LAZY_INIT", "TASK_QUEUE_ENABLE", "USE_LIBUV",
}
env = {k: v for k, v in os.environ.items() if k.startswith(prefixes) or k in worker_keys}
print(json.dumps({"env_vars": env}))
PY
)
ARGS=("${MODEL_ARGS[@]}" "${CLUSTER_ARGS[@]}" "${CKPT_ARGS[@]}" "${ROLLOUT_ARGS[@]}"
      "${PERF_ARGS[@]}" "${GRPO_ARGS[@]}" "${OPTIMIZER_ARGS[@]}" "${SGLANG_ARGS[@]}" "${TRAINING_ARGS[@]}" "$@")
if [[ "$mode" == check ]]; then
    exec python - "${ARGS[@]}" <<'PY'
import sys
from slime.backends.sglang_utils.arguments import add_sglang_arguments
from slime.utils.arguments import parse_args
import argparse
parser = add_sglang_arguments(argparse.ArgumentParser(add_help=False))
unused = [arg for arg in parser.parse_known_args()[1] if arg.startswith("--sglang-")]
if unused:
    raise SystemExit(f"Unknown SGLang options: {unused}")
args = parse_args()
for key in ("pin_cpu_grads", "pin_cpu_params", "actor_num_nodes", "actor_num_gpus_per_node", "num_experts",
            "tensor_model_parallel_size", "pipeline_model_parallel_size", "context_parallel_size",
            "expert_model_parallel_size", "sglang_tp_size", "sglang_attn_dp_size", "sglang_ep_size"):
    print(f"CHECK {key}={getattr(args, key)}")
assert args.pin_cpu_grads is False and args.pin_cpu_params is False
PY
fi
[[ "$SLIME_HOST_IP" == "$head_ip" ]]
python - <<'PY'
import os
import ray
ray.init(address=os.environ["RAY_ADDRESS"], logging_level="ERROR")
actual = {n["NodeManagerAddress"]: n["Resources"].get("NPU", 0) for n in ray.nodes() if n["Alive"]}
expected = {f"197.53.{n}.1": 8 for n in range(37, 45)}
if actual != expected:
    raise SystemExit(f"Expected 8 x 8 Ray inventory, got {actual}")
ray.shutdown()
PY
exec ray job submit --address http://127.0.0.1:28653 --submission-id="geo3k-$RUN_ID" --runtime-env-json "$RUNTIME_ENV" -- python -u "$SLIME_ROOT/train.py" "${ARGS[@]}" >"$log_dir/launcher.log" 2>&1
```

</details>

<details><summary>native-model-args.sh</summary>

```bash
#!/usr/bin/env bash

# GLM-5.3 Flash (checkpoint model_type: glm5_next).
# KDA / no-RoPE MLA, 4-token pooled DSA, 4-stream mHC, and CogViT.
MODEL_ARGS=(
    --spec slime_plugins.models.glm5_next.model get_glm5_next_model_provider
    --model-name glm5_next
    --num-layers 45
    --hidden-size 4096
    --ffn-hidden-size 12288
    --num-attention-heads 64
    --num-query-groups 64
    --kv-channels 256
    --q-lora-rank 1536
    --kv-lora-rank 512
    --vocab-size 154880
    --make-vocab-size-divisible-by 64
    --disable-bias-linear
    --swiglu
    --untie-embeddings-and-output-weights
    --position-embedding-type none
    --normalization RMSNorm
    --norm-epsilon 1e-5
    --rotary-base 800000
    --num-experts 288
    --moe-layer-freq '[0]*3+[1]*42'
    --moe-ffn-hidden-size 2048
    --moe-shared-expert-intermediate-size 2048
    --moe-router-topk 8
    --moe-router-score-function sigmoid
    --moe-router-pre-softmax
    --moe-router-enable-expert-bias
    --moe-router-bias-update-rate 0
    --moe-router-load-balancing-type seq_aux_loss
    --moe-router-topk-scaling-factor 2.5
    --moe-aux-loss-coeff 0
    --moe-router-dtype fp32
    --moe-grouped-gemm
    --moe-permute-fusion
    --freeze-indexer
    --enable-experimental
)
```

</details>

<details><summary>native-command.sh</summary>

```bash
python -u /mnt/share/l00804615/glm5.3_flash_pr142/src/slime-ascend/slime/train.py --spec slime_plugins.models.glm5_next.model get_glm5_next_model_provider --model-name glm5_next --num-layers 45 --hidden-size 4096 --ffn-hidden-size 12288 --num-attention-heads 64 --num-query-groups 64 --kv-channels 256 --q-lora-rank 1536 --kv-lora-rank 512 --vocab-size 154880 --make-vocab-size-divisible-by 64 --disable-bias-linear --swiglu --untie-embeddings-and-output-weights --position-embedding-type none --normalization RMSNorm --norm-epsilon 1e-5 --rotary-base 800000 --num-experts 288 --moe-layer-freq '[0]*3+[1]*42' --moe-ffn-hidden-size 2048 --moe-shared-expert-intermediate-size 2048 --moe-router-topk 8 --moe-router-score-function sigmoid --moe-router-pre-softmax --moe-router-enable-expert-bias --moe-router-bias-update-rate 0 --moe-router-load-balancing-type seq_aux_loss --moe-router-topk-scaling-factor 2.5 --moe-aux-loss-coeff 0 --moe-router-dtype fp32 --moe-grouped-gemm --moe-permute-fusion --freeze-indexer --enable-experimental --actor-num-nodes 8 --actor-num-gpus-per-node 8 --num-gpus-per-node 8 --rollout-num-gpus 64 --colocate --train-env-vars '{"BASH_ENV": "/dev/null", "HCCL_OP_EXPANSION_MODE": "AI_CPU", "GLM53_CONV_BACKEND": "ascendc", "GLM53_MHC_BACKEND": "ascendc", "GLM53_KPOOL_BACKEND": "ascendc", "GLM53_SWIGLU_BACKEND": "ascendc", "GLM53_MOE_DISPATCH_CHUNK_SIZE": "512", "GLM53_EXPERT_TOKEN_CHUNK_SIZE": "1024", "GLM53_KDA_SEQUENCE_MODE": "packed", "TASK_QUEUE_ENABLE": "0", "HCCL_HOST_SOCKET_PORT_RANGE": "9200-9299", "HCCL_NPU_SOCKET_PORT_RANGE": "9300-9399", "GLM53_KDA_FWD_HEAD_CHUNK_SIZE": "1", "GLM53_COMPARISON_OWNER": "rl5_1203_topo_222826-native", "GLM53_KDA_BWD_HEAD_CHUNK_SIZE": "64", "GLM53_R3_DIRECT_WORKERS": "1"}' --hf-checkpoint /mnt/weight/GLM-5.3-Flash-BF16 --load /mnt/weight/GLM-5.3-Flash-BF16 --megatron-to-hf-mode raw --finetune --start-rollout-id 0 --prompt-data /mnt/share/l00804615/datasets/geo3k_imgurl/train.jsonl --input-key problem --label-key answer --apply-chat-template --multimodal-keys '{"image":"images"}' --rm-type deepscaler --seed 522 --num-rollout 5 --num-steps-per-rollout 1 --rollout-session-id full-native-20261203_222827 --rollout-batch-size 16 --n-samples-per-prompt 8 --global-batch-size 128 --micro-batch-size 1 --rollout-max-response-len 2048 --rollout-temperature 1 --rollout-top-p 1 --rollout-top-k -1 --rollout-seed 42 --rollout-max-prompt-len 2048 --rollout-max-context-len 4096 --apply-chat-template-kwargs '{}' --tensor-model-parallel-size 1 --pipeline-model-parallel-size 4 --decoder-first-pipeline-num-layers 12 --decoder-last-pipeline-num-layers 11 --context-parallel-size 1 --expert-model-parallel-size 16 --expert-tensor-parallel-size 1 --moe-token-dispatcher-type alltoall --recompute-granularity full --recompute-method uniform --recompute-num-layers 1 --seq-length 4096 --max-position-embeddings 65536 --use-dynamic-batch-size --max-tokens-per-gpu 4096 --log-probs-max-tokens-per-gpu 4096 --data-pad-size-multiplier 128 --log-probs-chunk-size 256 --advantage-estimator grpo --pg-loss-type reinforce --entropy-coef 0 --kl-coef 0 --kl-loss-coef 0 --eps-clip 0.2 --eps-clip-high 0.2 --tis-clip-low 0 --tis-clip 2.0 --optimizer adam --lr 1e-6 --lr-decay-style constant --weight-decay 0.1 --adam-beta1 0.9 --adam-beta2 0.98 --adam-eps 1e-8 --clip-grad 1.0 --no-load-optim --no-load-rng --no-save-optim --freeze-params-name-list 'model.visual.*' --optimizer-cpu-offload --optimizer-offload-fraction 1.0 --use-distributed-optimizer --use-precision-aware-optimizer --no-pin-cpu-grads --no-pin-cpu-params --overlap-cpu-optimizer-d2h-h2d --rollout-num-gpus-per-engine 16 --sglang-device npu --sglang-attention-backend ascend --sglang-dp-size 1 --sglang-attn-dp-size 16 --sglang-moe-a2a-backend deepep --sglang-ep-size 16 --sglang-enable-dp-lm-head --sglang-moe-dense-tp-size 1 --sglang-mm-enable-dp-encoder --sglang-disable-shared-experts-fusion --sglang-weight-loader-prefetch-checkpoints --sglang-weight-loader-prefetch-num-threads 1 --sglang-mem-fraction-static 0.65 --sglang-context-length 4096 --sglang-max-running-requests 64 --sglang-chunked-prefill-size 8192 --sglang-disable-overlap-schedule --sglang-cuda-graph-bs-decode 1 2 4 8 16 24 32 64 --sglang-page-size 512 --sglang-mamba-track-interval 512 --sglang-mamba-full-memory-ratio 1.0 --sglang-hybrid-cache-checkpoints-level 3 --sglang-disable-prefill-cuda-graph --sglang-kv-cache-dtype bfloat16 --sglang-watchdog-timeout 1200 --sglang-server-concurrency 512 --router-policy round_robin --attention-dropout 0 --hidden-dropout 0 --bf16 --accumulate-allreduce-grads-in-fp32 --attention-softmax-in-fp32 --rollout-health-check-first-wait 600 --rollout-health-check-interval 600 --rollout-health-check-timeout 600 --distributed-timeout-minutes 60 --update-weight-buffer-size 268435456 --update-weight-mode full --update-weight-transport nccl --rollout-data-transport object-store --use-rollout-routing-replay --routing-replay-prefetch-microbatches 1
```

</details>

<details><summary>advance.py</summary>

```python
"""Advance this specific 8-node comparison after the aligned launch succeeds."""
import json
import os
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path
from extract_metrics import extract

folder = Path(__file__).resolve().parent
rank = int(sys.argv[1])
run = folder.name
native_id = (folder / 'native-run-id').read_text().strip()
native_script = '/mnt/share/w00876333/glm5.3/new_base_1203/run-glm53-pr142-geo3k-8x8-round-robin.sh'
native_root = Path('/mnt/share/l00804615/glm5.3_flash_pr142')
native_log = native_root / 'cache/work' / (native_id + '_geo3k_full288_8x8/rack11os1/launcher.log')
aligned_folder = folder / 'logs' / run
node = folder / ('sequence-%s' % rank)
node.mkdir(exist_ok=True)
tag = 'GLM53_COMPARISON_OWNER=' + run + '-native'
env = dict(os.environ, RUN_ID=native_id, NUM_ROLLOUT='5', GLM53_COMPARISON_OWNER=run+'-native', ROLLOUT_SESSION_ID='full-native-'+native_id)
abort = folder / 'sequence-abort'

def note(name, data):
    tmp = name.with_name(name.name + '.tmp-' + str(os.getpid()))
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n')
    tmp.replace(name)

def wait_for(test, minutes=180):
    end = time.monotonic() + minutes * 60
    while True:
        if abort.exists():
            raise RuntimeError('sequence abort: '+abort.read_text()[:300])
        if test(): return
        if time.monotonic() > end: raise TimeoutError(str(test))
        time.sleep(5)

def all_done(name):
    return all((folder / ('sequence-%d' % r) / name).is_file() for r in range(21,29))

def npu(label):
    r = subprocess.run(['npu-smi','info'], capture_output=True, text=True, timeout=60, check=True)
    (node / label).write_text(r.stdout)
    return r.stdout.count('No running processes found') == 8

def verify(log, arm):
    m = extract(log,5,0)
    note(folder/(arm+'-metrics.json'),m)
    if (m['missing_training_ids'] or m['missing_rl_step_time_ids'] or
            m['training_steps_recorded'] != 5 or m['rl_step_times_recorded'] != 5):
        raise RuntimeError(arm+' lacks five complete RL step records')

def owned():
    pids = []
    for p in Path('/proc').glob('[0-9]*'):
        try:
            if tag.encode() in (p/'environ').read_bytes().split(b'\0'): pids.append(int(p.name))
        except (OSError, ValueError): pass
    return pids

def cleanup():
    before=owned()
    for sig,seconds in [(signal.SIGTERM,10),(signal.SIGKILL,3)]:
        pids=owned()
        if not pids:break
        for pid in pids:
            try: os.kill(pid,sig)
            except ProcessLookupError:pass
        time.sleep(seconds)
    note(node/'native-cleanup.json',{'before':before,'after':owned()})
    if owned():raise RuntimeError('run-owned native processes remain')

def port_ready(host,port):
    try:
        with socket.create_connection((host,port),timeout=2):return True
    except OSError:return False

started=False
try:
    if rank==21:
        wait_for((aligned_folder/'head-exit-code').is_file)
        if (aligned_folder/'head-exit-code').read_text().strip()!='0':raise RuntimeError('aligned exited with error')
        verify(aligned_folder/'node21/launcher.log','aligned')
        note(folder/'aligned-five-verified',True)
    wait_for((folder/'aligned-five-verified').is_file)
    def available():
        return subprocess.run(['pgrep','-x','raylet'],stdout=subprocess.DEVNULL).returncode==1 and npu('before-native.txt')
    wait_for(available,10)
    note(node/'ready', True)
    wait_for(lambda:all_done('ready'),10)
    if rank!=21:wait_for(lambda:port_ready('197.53.37.1',28654),5)
    with (node/'native-node.log').open('w') as f:
        p=subprocess.Popen(['bash',str(folder/'driver-topology.sh'),'bash',native_script,'node'], env=env,stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
    started=True
    note(node/'native-process.json', {'pid':p.pid,'run_id':native_id})
    if rank==21:
        wait_for(lambda:port_ready('127.0.0.1',28653),8)
        check="import ray,time; ray.init(address='197.53.37.1:28654'); end=time.monotonic()+500\nwhile time.monotonic()<end:\n nodes={n['NodeManagerAddress']:n['Resources'].get('NPU') for n in ray.nodes() if n['Alive']}\n if nodes=={'197.53.%d.1'%i:8 for i in range(37,45)}: print(nodes);break\n time.sleep(4)\nelse:raise RuntimeError(nodes)\nray.shutdown()"
        with (node/'cluster-inventory.log').open('w') as f:
            subprocess.run(['bash','-c','source "$1/miniconda3/etc/profile.d/conda.sh" && conda activate "$1/envs/glm53" && exec python -c "$2"','inventory',str(native_root),check],stdout=f,stderr=subprocess.STDOUT,timeout=600,check=True)
        with (node/'submit.log').open('w') as f:
            driver=subprocess.Popen(['bash',str(folder/'driver-topology.sh'),'bash',native_script,'submit'],env=env,stdout=f,stderr=subprocess.STDOUT)
            while driver.poll() is None:
                if abort.is_file():raise RuntimeError('worker reported an error')
                time.sleep(5)
        if driver.returncode:raise RuntimeError('native driver exit '+str(driver.returncode))
        verify(native_log,'native')
        note(folder/'native-five-verified',True)
    else:
        def finished():
            if (folder/'native-five-verified').exists():return True
            if p.poll() is not None:raise RuntimeError('native ray start exited '+str(p.returncode))
            return False
        wait_for(finished)
    cleanup()
    started=False
    wait_for(lambda:npu('released-npu.txt'),5)
    note(node/'released',True)
    wait_for(lambda:all_done('released'),5)
    msg='任务完成，机时已释放'
    r=subprocess.run(['wall'],input=msg+'\n',text=True,capture_output=True,check=True,timeout=20)
    note(node/'wall.json',{'message':msg,'returncode':r.returncode,'node':socket.gethostname(),'epoch':time.time()})
except BaseException as e:
    note(node/'error.json',{'error':repr(e)})
    if not abort.exists():note(abort,{'node':rank,'error':repr(e)})
    if started:cleanup()
    raise
```

</details>

<details><summary>print-env.txt</summary>

```text
[all nodes: explicit platform environment]
SLIME_ACCELERATOR=npu
ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
RAY_EXPERIMENTAL_NOSET_ASCEND_RT_VISIBLE_DEVICES=1
RAY_ACCEL_ENV_VAR_OVERRIDE_ON_ZERO=0
USE_LIBUV=1
HCCL_BUFFSIZE=256
HCCL_HOST_SOCKET_PORT_RANGE=9000-9099
HCCL_NPU_SOCKET_PORT_RANGE=9100-9199
HCCL_CONNECT_TIMEOUT=3600
HCCL_EXEC_TIMEOUT=3600
ACL_DEVICE_SYNC_TIMEOUT=3600
TASK_QUEUE_ENABLE=0
PYTORCH_NPU_ALLOC_CONF=expandable_segments:False
TMS_HOOK_MODE=preload
TMS_PRESERVE_PRELOAD_MODE=1
SGLANG_MEMORY_SAVER_CUDA_GRAPH=true
SGLANG_NPU_DISABLE_ACL_FORMAT_WEIGHT=1
ASCEND_USE_FIA=1
SGLANG_ENABLE_JIT_DEEPGEMM=False
SGLANG_OPT_DEEPGEMM_HC_PRENORM=0
SGLANG_OPT_USE_TILELANG_MHC_PRE=0
SGLANG_OPT_USE_TILELANG_MHC_POST=0
SGLANG_RUST_BUILD_MODE=never
GLM53_R3_DIRECT_WORKERS=0
GLM53_RAY_SIGINT_NONE_COMPAT=1
TORCH_DEVICE_BACKEND_AUTOLOAD=0
FLA_NPU_DISABLE_PTH=1
PYTHONNOUSERSITE=1
PYTHONDONTWRITEBYTECODE=1
OMP_NUM_THREADS=4
TOKENIZERS_PARALLELISM=false
CUDA_DEVICE_MAX_CONNECTIONS=1
GLOO_SOCKET_IFNAME=enp39s0f0
HCCL_SOCKET_IFNAME=enp39s0f0
SLIME_HOST_IP=<this node communication IP>
HCCL_OP_EXPANSION_MODE=AICPU_TS
[training actors only]
{
  "HCCL_HOST_SOCKET_PORT_RANGE":"9200-9299",
  "HCCL_NPU_SOCKET_PORT_RANGE":"9300-9399",
  "GLM53_MOE_DISPATCH_CHUNK_SIZE":"512",
  "GLM53_EXPERT_TOKEN_CHUNK_SIZE":"1024",
  "TASK_QUEUE_ENABLE":"0",
  "GLM53_CONV_BACKEND":"ascendc",
  "GLM53_MHC_BACKEND":"ascendc",
  "GLM53_KPOOL_BACKEND":"ascendc",
  "GLM53_SWIGLU_BACKEND":"ascendc",
  "GLM53_KDA_SEQUENCE_MODE":"packed"
}
CANN package manifest: shared default (no private override)
```

</details>

<details><summary>aligned-runtime-args.txt</summary>

```text
account_for_embedding_in_pipeline_split ......... False
account_for_loss_in_pipeline_split .............. False
accumulate_allreduce_grads_in_fp32 .............. True
activation_func_clamp_value ..................... None
activation_offload_fraction ..................... 1.0
actor_num_gpus_per_node ......................... 8
actor_num_nodes ................................. 8
adam_beta1 ...................................... 0.9
adam_beta2 ...................................... 0.98
adam_eps ........................................ 1e-08
add_bias_linear ................................. False
add_position_embedding .......................... True
add_qkv_bias .................................... False
adlr_autoresume ................................. False
adlr_autoresume_interval ........................ 1000
advantage_estimator ............................. grpo
align_grad_reduce ............................... True
align_param_gather .............................. False
allgather_cp .................................... False
allow_ambiguous_pad_tokens ...................... False
app_tag_run_name ................................ None
app_tag_run_version ............................. 0.0.0
apply_chat_template ............................. True
apply_chat_template_kwargs ...................... {}
apply_query_key_layer_scaling ................... False
apply_residual_connection_post_layernorm ........ False
apply_rope_fusion ............................... False
apply_wd_to_qk_layernorm ........................ False
async_ckpt_cpu_priority ......................... 10
async_ckpt_io_priority .......................... 3
async_ckpt_use_cpu_shm .......................... False
async_save ...................................... False
async_strategy .................................. mcore
attention_backend ............................... AttnBackend.auto
attention_dropout ............................... 0.0
attention_output_gate ........................... False
attention_softmax_in_fp32 ....................... True
auto_detect_ckpt_format ......................... False
balance_by_flops ................................ False
balance_data .................................... False
barrier_with_L1_time ............................ True
batch_invariant_mode ............................ False
bert_binary_head ................................ True
bert_embedder_type .............................. megatron
bert_load ....................................... None
bf16 ............................................ True
bias_dropout_fusion ............................. True
bias_gelu_fusion ................................ False
bias_swiglu_fusion .............................. True
biencoder_projection_dim ........................ 0
biencoder_shared_query_context_model ............ False
block_data_path ................................. None
buffer_filter_path .............................. None
buffer_sort_by_staleness ........................ False
cache_mla_latents ............................... False
calc_ft_timeouts ................................ False
calculate_per_token_loss ........................ False
chat_template ................................... None
check_for_large_grads ........................... False
check_for_nan_in_loss_and_grad .................. True
check_for_spiky_loss ............................ False
check_weight_hash_across_dp_replicas_interval ... None
check_weight_update_equal ....................... False
ci_disable_kl_checker ........................... False
ci_load_grad_norm ............................... None
ci_save_grad_norm ............................... None
ci_test ......................................... False
ci_train_rollout_logprob_abs_diff_threshold ..... 0.1
ckpt_assume_constant_structure .................. True
ckpt_convert_format ............................. None
ckpt_convert_save ............................... None
ckpt_convert_update_legacy_dist_opt_format ...... False
ckpt_format ..................................... torch_dist
ckpt_fully_parallel_load ........................ True
ckpt_fully_parallel_load_exchange_algo .......... broadcast
ckpt_fully_parallel_load_process_group .......... dp
ckpt_fully_parallel_save ........................ True
ckpt_fully_parallel_save_deprecated ............. False
ckpt_fully_parallel_save_process_group .......... dp
ckpt_load_validate_sharding_integrity ........... True
ckpt_step ....................................... None
classes_fraction ................................ 1.0
clip_grad ....................................... 1.0
clone_scatter_output_in_embedding ............... True
colocate ........................................ True
compute_advantages_and_returns .................. True
config_logger_dir ...............................
consumed_train_samples .......................... 0
consumed_valid_samples .......................... 0
context_parallel_size ........................... 1
cp_comm_type .................................... ['p2p']
cpu_offloading_num_layers ....................... 0
cpu_offloading_retain_pinned_cpu_buffers ........ False
create_all_gather_group ......................... False
create_attention_mask_in_dataloader ............. True
critic_num_gpus_per_node ........................ 8
critic_num_nodes ................................ 8
cross_entropy_fusion_impl ....................... native
cross_entropy_loss_fusion ....................... False
cuda_graph_impl ................................. none
cuda_graph_modules .............................. []
cuda_graph_warmup_steps ......................... 3
custom_advantage_function_path .................. None
custom_config_path .............................. None
custom_convert_samples_to_train_data_path ....... None
custom_eval_rollout_log_function_path ........... None
custom_generate_function_path ................... None
custom_loss_function_path ....................... None
custom_megatron_before_log_prob_hook_path ....... None
custom_megatron_before_train_step_hook_path ..... None
custom_megatron_init_path ....................... None
custom_model_provider_path ...................... None
custom_pg_loss_reducer_function_path ............ None
custom_reward_post_process_path ................. None
custom_rm_path .................................. None
custom_rollout_log_function_path ................ None
custom_tis_function_path ........................ None
custom_update_weight_post_write_path ............ None
data_args_path .................................. None
data_cache_path ................................. None
data_pad_size_multiplier ........................ 128
data_parallel_random_init ....................... False
data_parallel_sharding_strategy ................. optim_grads_params
data_parallel_size .............................. 16
data_path ....................................... None
data_per_class_fraction ......................... 1.0
data_sharding ................................... True
data_source_path ................................ slime.data.data_source.RolloutDataSourceWithBuffer
dataloader_defer_npy_index_mmap ................. False
dataloader_fast_cache_load ...................... False
dataloader_inter_document_masking ............... False
dataloader_type ................................. single
ddp_average_in_collective ....................... False
ddp_bucket_size ................................. None
ddp_num_buckets ................................. None
ddp_pad_buckets_for_high_nccl_busbw ............. False
ddp_reduce_scatter_with_fp32_accumulation ....... False
debug_rollout_only .............................. False
debug_train_only ................................ False
decode_only_cuda_graphs ......................... False
decoder_first_pipeline_num_layers ............... 12
decoder_last_pipeline_num_layers ................ 11
decoder_num_layers .............................. None
decoder_seq_length .............................. None
decoupled_lr .................................... None
decoupled_min_lr ................................ None
decrease_batch_size_if_needed ................... False
defer_embedding_wgrad_compute ................... False
delay_offload_until_cuda_graph .................. False
delay_wgrad_compute ............................. False
delta_offload_bytes_across_pp_ranks ............. 0
deprecated_use_mcore_models ..................... False
deterministic_mode .............................. False
dino_bottleneck_size ............................ 256
dino_freeze_last_layer .......................... 1
dino_head_hidden_size ........................... 2048
dino_local_crops_number ......................... 10
dino_local_img_size ............................. 96
dino_norm_last_layer ............................ False
dino_teacher_temp ............................... 0.07
dino_warmup_teacher_temp ........................ 0.04
dino_warmup_teacher_temp_epochs ................. 30
disable_bf16_reduced_precision_matmul ........... False
disable_grad_buffers_cpu_backup ................. True
disable_jit_fuser ............................... False
disable_msc_deprecated .......................... False
disable_param_buffers_cpu_backup ................ True
disable_straggler_on_startup .................... False
disable_symmetric_registration .................. False
dist_ckpt_format_deprecated ..................... None
dist_ckpt_optim_fully_reshardable ............... False
dist_ckpt_save_pre_mcore_014 .................... True
dist_ckpt_strictness ............................ assume_ok_unexpected
dist_ckpt_workers ............................... 1
distrib_optim_fully_reshardable_mem_efficient ... False
distribute_saved_activations .................... False
distributed_backend ............................. nccl
distributed_timeout_minutes ..................... 60
distributed_timeout_seconds_after_init .......... None
dsa_indexer_head_dim ............................ None
dsa_indexer_k_norm_epsilon ...................... None
dsa_indexer_k_norm_fp32 ......................... False
dsa_indexer_loss_coeff .......................... None
dsa_indexer_n_heads ............................. None
dsa_indexer_rope_interleaved .................... False
dsa_indexer_rotate_activation ................... True
dsa_indexer_scoring_relu ........................ True
dsa_indexer_skip_topk_offset .................... 0
dsa_indexer_topk ................................ None
dsa_indexer_topk_freq ........................... 1
dsa_indexer_use_sparse_loss ..................... False
dsa_kernel_backend .............................. none
dump_details .................................... None
dump_param_to_param_group_map ................... None
dynamic_sampling_filter_path .................... None
embedding_init_method_std ....................... None
embedding_path .................................. None
empty_unused_memory_level ....................... 0
enable_chunked_prefill .......................... False
enable_cuda_graph ............................... False
enable_experimental ............................. True
enable_ft_package ............................... False
enable_full_sharding_in_hsdp .................... False
enable_gloo_process_groups ...................... True
enable_msc ...................................... False
enable_mtp_training ............................. False
enable_one_logger ............................... True
encoder_num_layers .............................. 45
encoder_seq_length .............................. 4096
end_weight_decay ................................ 0.1
entropy_coef .................................... 0.0
eod_mask_loss ................................... False
ep_overlap_early_attn_memory_release ............ False
eps_clip ........................................ 0.2
eps_clip_c ...................................... None
eps_clip_high ................................... 0.2
error_injection_rate ............................ 0
error_injection_type ............................ transient_error
eval_config ..................................... None
eval_datasets ................................... []
eval_function_path .............................. slime.rollout.sglang_rollout.generate_rollout
eval_global_batch_size .......................... 128
eval_input_key .................................. None
eval_interval ................................... None
eval_iters ...................................... 100
eval_label_key .................................. None
eval_max_context_len ............................ 4096
eval_max_prompt_len ............................. None
eval_max_response_len ........................... None
eval_micro_batch_size ........................... 1
eval_min_new_tokens ............................. None
eval_prompt_data ................................ None
eval_reward_key ................................. None
eval_temperature ................................ None
eval_tool_key ................................... None
eval_top_k ...................................... None
eval_top_p ...................................... None
evidence_data_path .............................. None
exit_duration_in_mins ........................... None
exit_interval ................................... None
exit_on_missing_checkpoint ...................... False
exit_signal ..................................... 15
exit_signal_handler ............................. False
exit_signal_handler_for_dataloader .............. False
exit_signal_handler_for_training ................ False
exp_avg_dtype ................................... torch.float32
exp_avg_sq_dtype ................................ torch.float32
experimental_attention_variant .................. None
expert_gtp_weight_remat_size .................... 1
expert_model_parallel_size ...................... 16
expert_tensor_parallel_num_weight_shards ........ 1
expert_tensor_parallel_size ..................... 1
external_cuda_graph ............................. False
fake_process_group .............................. False
fault_injector_delay_start_iteration ............ None
fault_injector_fault_delay ...................... None
fault_injector_fault_probabilities .............. None
fault_injector_fault_types ...................... None
fault_injector_mtti_seconds ..................... None
fault_injector_num_ranks ........................ None
fault_injector_offset_seconds ................... None
fault_injector_ranks ............................ None
fault_injector_seed ............................. None
fetch_trajectory_retry_times .................... -1
ffn_hidden_size ................................. 12288
fim_data ........................................ False
fim_eod_token ................................... <|endoftext|>
fim_fragment_rate ............................... None
fim_middle_token ................................ <fim_middle>
fim_no_prefix ................................... None
fim_pad_token ................................... <fim_pad>
fim_prefix_token ................................ <fim_prefix>
fim_rate ........................................ 0.5
fim_split_sample ................................ None
fim_spm_rate .................................... 0.5
fim_suffix_token ................................ <fim_suffix>
fine_grained_activation_offloading .............. False
fine_grained_offloading_max_inflight_offloads ... None
finetune ........................................ True
first_last_layers_bf16 .......................... False
flash_attention_version ......................... None
flash_decode .................................... False
flight_recorder_dump_on_timeout ................. True
flight_recorder_dump_path ....................... None
flight_recorder_extra_dump_on_exec .............. True
flight_recorder_include_only_active ............. True
flight_recorder_include_stack_trace ............. False
flight_recorder_trace_buffer_size ............... 2000
flush_cache_interval ............................ 1
force_fp8_ue8m0_scale ........................... False
fp16 ............................................ False
fp16_lm_cross_entropy ........................... False
fp32_residual_connection ........................ False
fp4 ............................................. None
fp4_param_gather ................................ False
fp4_quantizer_factory ........................... None
fp4_recipe ...................................... nvfp4
fp8 ............................................. None
fp8_amax_compute_algo ........................... most_recent
fp8_amax_history_len ............................ 1
fp8_interval .................................... 1
fp8_margin ...................................... 0
fp8_output_proj ................................. False
fp8_param_gather ................................ False
fp8_quantizer_factory ........................... None
fp8_recipe ...................................... delayed
fp8_wgrad ....................................... True
freeze_all_layers ............................... False
freeze_indexer .................................. True
freeze_params_name_list ......................... ['model.visual.*']
fsdp_db_use_persist_buf_on_alloc_fail ........... False
fsdp_double_buffer .............................. False
fsdp_manual_registration ........................ False
ft_num_warmup_iters ............................. 5
full_validation ................................. False
fully_async_group_prefetch_factor ............... 1
fused_residual_rmsnorm .......................... False
gamma ........................................... 1.0
get_mismatch_metrics ............................ False
global_batch_size ............................... 128
glu_linear_offset ............................... 0.0
gpu_sniff_test_interval ......................... None
grad_reduce_in_bf16 ............................. False
gradient_accumulation_fusion .................... True
gradient_reduce_div_fusion ...................... True
group_query_attention ........................... False
group_rm ........................................ False
grpo_clamp_eps_lower ............................ 0.01
grpo_clamp_eps_upper ............................ 0.01
grpo_entropy_term_weight ........................ 0.0
grpo_filter_groups_with_same_reward ............. False
grpo_group_size ................................. 2
grpo_iterations ................................. 2
grpo_kl_beta .................................... 0.001
grpo_prompts_per_step ........................... 32
grpo_std_normalization .......................... True
gtp_weight_remat_size ........................... 1
head_lr_mult .................................... 1.0
heterogeneous_layers_config_encoded_json ........ None
heterogeneous_layers_config_path ................ None
hf_checkpoint ................................... /mnt/weight/GLM-5.3-Flash-BF16
hidden_dropout .................................. 0.0
hidden_size ..................................... 4096
hierarchical_context_parallel_sizes ............. None
high_priority_a2a_comm_stream ................... False
high_priority_stream_groups ..................... []
http_proxy ...................................... None
hybrid_context_parallel ......................... False
hybrid_layer_pattern ............................ None
hybrid_override_pattern ......................... None
hysteresis ...................................... 2
ict_head_size ................................... None
ict_load ........................................ None
img_h ........................................... 224
img_w ........................................... 224
indexer_batch_size .............................. 128
indexer_log_interval ............................ 1000
inference_batch_times_seqlen_threshold .......... -1
inference_coordinator_port ...................... None
inference_cuda_graph_all_prefills ............... False
inference_cuda_graph_max_tokens ................. 512
inference_cuda_graph_scope ...................... InferenceCudaGraphScope.none
inference_disable_ep_consensus .................. False
inference_disable_triton_nvls_kernels ........... False
inference_dynamic_batching ...................... False
inference_dynamic_batching_async_sched_mode ..... legacy
inference_dynamic_batching_block_size ........... 256
inference_dynamic_batching_buffer_size_gb ....... 40.0
inference_dynamic_batching_logprobs_mode ........ raw_logprobs
inference_dynamic_batching_mamba_memory_ratio ... None
inference_dynamic_batching_max_requests ......... None
inference_dynamic_batching_max_tokens ........... None
inference_dynamic_batching_num_cuda_graphs ...... 16
inference_dynamic_batching_sampling_backend ..... torch
inference_fuse_tp_communication ................. False
inference_grouped_gemm_backend .................. vllm
inference_logging_step_interval ................. 0
inference_max_requests .......................... 8
inference_max_seq_length ........................ 2560
inference_moe_disable_fused_quant_kernels ....... False
inference_moe_token_dispatcher_type ............. nvls
inference_rng_tracker ........................... False
inference_shards ................................ None
inference_text_gen_server_logging ............... False
inference_use_synchronous_zmq_collectives ....... False
inference_wandb_logging ......................... False
init_method_std ................................. 0.02
init_method_xavier_uniform ...................... False
init_model_with_meta_device ..................... False
initial_loss_scale .............................. 4294967296
inprocess_active_world_size ..................... 1
inprocess_barrier_timeout ....................... 120
inprocess_completion_timeout .................... 120
inprocess_empty_cuda_cache ...................... False
inprocess_granularity ........................... node
inprocess_hard_timeout .......................... 90
inprocess_heartbeat_interval .................... 30
inprocess_heartbeat_timeout ..................... 60
inprocess_last_call_wait ........................ 1
inprocess_max_iterations ........................ None
inprocess_monitor_process_interval .............. 1.0
inprocess_monitor_thread_interval ............... 1.0
inprocess_progress_watchdog_interval ............ 1.0
inprocess_restart ............................... False
inprocess_soft_timeout .......................... 60
inprocess_termination_grace_time ................ 1
input_key ....................................... problem
is_hybrid_model ................................. False
iter_per_epoch .................................. 1250
iterations_to_skip .............................. []
keep_fp8_transpose_cache ........................ False
kitchen_attention_backend ....................... sdpa
kl_coef ......................................... 0.0
kl_loss_coef .................................... 0.0
kl_loss_type .................................... k1
kv_channels ..................................... 256
kv_lora_rank .................................... 512
label_key ....................................... answer
lambd ........................................... 1.0
langrl_env_config ............................... None
layernorm_epsilon ............................... 1e-05
layernorm_zero_centered_gamma ................... False
lazy_mpu_init ................................... False
linear_attention_freq ........................... None
linear_conv_kernel_dim .......................... 4
linear_key_head_dim ............................. 128
linear_num_key_heads ............................ 16
linear_num_value_heads .......................... 32
linear_value_head_dim ........................... 128
lion_beta1 ...................................... 0.95
lion_beta2 ...................................... 0.98
load ............................................ /mnt/weight/GLM-5.3-Flash-BF16
load_debug_rollout_data ......................... None
load_debug_rollout_data_subsample ............... None
load_forge_rollout_data ......................... None
load_main_params_from_ckpt ...................... False
local_rank ...................................... 0
log_correct_samples ............................. False
log_device_memory_used .......................... False
log_energy ...................................... False
log_interval .................................... 100
log_loss_scale_to_tensorboard ................... True
log_max_attention_logit ......................... False
log_memory_interval ............................. None
log_memory_to_tensorboard ....................... False
log_multi_turn .................................. False
log_num_zeros_in_grad ........................... False
log_params_norm ................................. False
log_passrate .................................... False
log_probs_chunk_size ............................ 256
log_probs_max_tokens_per_gpu .................... 4096
log_progress .................................... False
log_reward_category ............................. None
log_straggler ................................... False
log_throughput .................................. False
log_timers_to_tensorboard ....................... False
log_validation_ppl_to_tensorboard ............... False
log_world_size_to_tensorboard ................... False
logging_level ................................... None
logits_load_decode_threads ...................... 4
logits_load_dir ................................. None
logits_load_ignore_errors ....................... False
logits_load_kd_loss_alpha ....................... 1.0
logits_load_msc_prefetch_depth .................. 2
logits_load_prefetch_factor ..................... 3
logits_save_dir ................................. None
logits_save_dtype ............................... fp16
logits_save_top_k ............................... None
logits_save_top_p ............................... None
logits_save_top_p_min_k ......................... 1
loss_mask_type .................................. qwen
loss_scale ...................................... None
loss_scale_window ............................... 1000
loss_type ....................................... policy_loss
lr .............................................. 1e-06
lr_decay_iters .................................. None
lr_decay_samples ................................ None
lr_decay_style .................................. constant
lr_warmup_fraction .............................. None
lr_warmup_init .................................. 0.0
lr_warmup_iters ................................. 0
lr_warmup_samples ............................... 0
lr_wsd_decay_iters .............................. None
lr_wsd_decay_samples ............................ None
lr_wsd_decay_style .............................. exponential
main_grads_dtype ................................ torch.float32
main_params_dtype ............................... torch.float32
make_vocab_size_divisible_by .................... 64
mamba_head_dim .................................. 64
mamba_inference_conv_states_dtype ............... torch.bfloat16
mamba_inference_ssm_states_dtype ................ torch.bfloat16
mamba_num_groups ................................ 8
mamba_num_heads ................................. None
mamba_state_dim ................................. 128
mamba_training_ssm_states_dtype ................. None
manual_gc ....................................... False
manual_gc_eval .................................. True
manual_gc_interval .............................. 0
mask_factor ..................................... 1.0
mask_offpolicy_in_partial_rollout ............... False
mask_prob ....................................... 0.15
mask_type ....................................... random
masked_softmax_fusion ........................... True
max_position_embeddings ......................... 65536
max_seqlen_per_dp_cp_rank ....................... None
max_tokens_per_gpu .............................. 4096
max_tokens_to_oom ............................... 12000
megatron_config_path ............................ /mnt/share/w00876333/glm5.3/rl_8x8_1203/rl5_1203_topo_222826/logs/rl5_1203_topo_222826/node21/actor.yaml
megatron_deepgemm_forward_layers ................ None
megatron_deepgemm_forward_modules ............... None
megatron_deepgemm_moe_forward_layers ............ None
megatron_deepgemm_moe_forward_modules ........... None
megatron_fsdp_enable_fine_grained_param_gather .. False
megatron_fsdp_grad_comm_dtype ................... None
megatron_fsdp_main_grads_dtype .................. None
megatron_fsdp_main_params_dtype ................. torch.float32
megatron_fsdp_max_pool_double_buffer ............ False
memory_recorder ................................. torch
memory_snapshot_dir ............................. .
memory_snapshot_num_steps ....................... None
memory_snapshot_path ............................ snapshot.pickle
merge_file ...................................... None
metadata_key .................................... metadata
metadata_path ................................... None
micro_batch_size ................................ 1
microbatch_group_size_per_vp_stage .............. None
mid_level_dataset_surplus ....................... 0.005
min_batch_collection_ratio ...................... 1
min_loss_scale .................................. 1.0
min_lr .......................................... 0.0
min_offloaded_tensor_size ....................... 1048576
mla_down_proj_fusion ............................ False
mlp_chunks_for_prefill .......................... 1
mlp_chunks_for_training ......................... 1
mmap_bin_files .................................. True
mock_data ....................................... False
model_name ...................................... glm5_next
moe_apply_probs_on_input ........................ False
moe_aux_loss_coeff .............................. 0.0
moe_deepep_num_sms .............................. None
moe_enable_deepep ............................... False
moe_enable_routing_replay ....................... False
moe_expert_capacity_factor ...................... None
moe_expert_rank_capacity_factor ................. None
moe_ffn_hidden_size ............................. 2048
moe_flex_dispatcher_backend ..................... deepep
moe_flex_dispatcher_num_sms ..................... None
moe_grouped_gemm ................................ True
moe_hybridep_num_blocks_permute ................. None
moe_hybridep_num_blocks_unpermute ............... None
moe_hybridep_num_sms ............................ None
moe_hybridep_num_sms_preprocessing .............. 108
moe_hybridep_pad_uneven_dispatch_inputs ......... False
moe_input_jitter_eps ............................ None
moe_latent_size ................................. None
moe_layer_freq .................................. [0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]
moe_layer_recompute ............................. False
moe_mlp_glu_interleave_size ..................... None
moe_ncclep_static_shape ......................... False
moe_ncclep_zero_copy ............................ False
moe_pad_expert_input_to_capacity ................ False
moe_pad_experts_for_cuda_graph_inference ........ False
moe_paged_stash ................................. False
moe_paged_stash_buffer_size_factor_cpu .......... 0.0
moe_paged_stash_buffer_size_factor_cuda ......... 1.1
moe_paged_stash_page_size ....................... 64
moe_per_layer_logging ........................... False
moe_permute_fusion .............................. True
moe_permute_fusion_into_hybridep ................ False
moe_router_bias_update_rate ..................... 0.0
moe_router_dtype ................................ fp32
moe_router_enable_expert_bias ................... True
moe_router_force_biased ......................... None
moe_router_force_load_balancing ................. False
moe_router_fusion ............................... False
moe_router_group_topk ........................... None
moe_router_load_balancing_type .................. seq_aux_loss
moe_router_num_groups ........................... None
moe_router_padding_for_fp8 ...................... False
moe_router_padding_for_quantization ............. False
moe_router_pre_softmax .......................... True
moe_router_quantile_balancing_ema ............... 0.0
moe_router_score_function ....................... sigmoid
moe_router_topk ................................. 8
moe_router_topk_scaling_factor .................. 2.5
moe_routing_trace_capture_hidden_states ......... False
moe_routing_trace_capture_logits ................ False
moe_routing_trace_dump_weights .................. False
moe_routing_trace_max_training_iters ............ None
moe_routing_trace_path .......................... None
moe_shared_expert_gate .......................... False
moe_shared_expert_glu_interleave_size ........... None
moe_shared_expert_intermediate_size ............. 2048
moe_shared_expert_overlap ....................... False
moe_single_grouped_bias ......................... False
moe_single_grouped_weight ....................... False
moe_token_dispatcher_type ....................... alltoall
moe_token_drop_policy ........................... probs
moe_upcycling_granularity ....................... 1
moe_use_upcycling ............................... False
moe_z_loss_coeff ................................ None
mrope_section ................................... None
mscale .......................................... 1.0
mscale_all_dim .................................. 0.0
mtp_detach_heads ................................ True
mtp_hybrid_override_pattern ..................... None
mtp_loss_scaling_factor ......................... 0.2
mtp_num_layers .................................. None
mtp_standalone .................................. False
mtp_use_repeated_layer .......................... False
multi_latent_attention .......................... False
multimodal_keys ................................. {'image': 'images'}
multiple_validation_sets ........................ False
muon_coefficient_type ........................... quintic
muon_extra_scale_factor ......................... 1.0
muon_fp32_matmul_prec ........................... medium
muon_momentum ................................... 0.9
muon_nesterov ................................... False
muon_num_ns_steps ............................... 5
muon_scalar_optimizer ........................... adam
muon_scale_mode ................................. spectral
muon_split_qkv .................................. True
muon_tp_mode .................................... blockwise
mup_attn_scale_power ............................ 1.0
mup_base_head_dim ............................... None
mup_base_hidden_size ............................ None
mup_embedding_mult .............................. 1.0
mup_output_mult ................................. 1.0
mup_width_mult .................................. 1.0
n_samples_per_eval_prompt ....................... 1
n_samples_per_prompt ............................ 8
nccl_all_reduce_for_prefill ..................... False
nccl_communicator_config_path ................... None
nccl_ub ......................................... False
no_load_optim ................................... True
no_load_rng ..................................... True
no_persist_layer_norm ........................... False
no_rope_freq .................................... None
no_save_optim ................................... False
no_save_rng ..................................... None
no_weight_decay_cond_type ....................... None
non_persistent_ckpt_type ........................ None
non_persistent_global_ckpt_dir .................. None
non_persistent_local_ckpt_algo .................. fully_parallel
non_persistent_local_ckpt_dir ................... None
non_persistent_save_interval .................... None
normalization ................................... RMSNorm
normalize_advantages ............................ False
npu_datadump .................................... False
npu_deterministic ............................... False
null_tokenizer_eod_id ........................... None
null_tokenizer_pad_id ........................... -1
num_attention_heads ............................. 64
num_channels .................................... 3
num_classes ..................................... 1000
num_critic_only_steps ........................... 0
num_dataset_builder_threads ..................... 1
num_distributed_optimizer_instances ............. 1
num_epoch ....................................... None
num_experts ..................................... 288
num_gpus_per_node ............................... 8
num_layers ...................................... 45
num_layers_at_end_in_bf16 ....................... 1
num_layers_at_start_in_bf16 ..................... 1
num_layers_per_virtual_pipeline_stage ........... None
num_query_groups ................................ 64
num_rollout ..................................... 5
num_speculative_tokens .......................... 0
num_steps_per_rollout ........................... None
num_virtual_stages_per_pipeline_rank ............ None
num_workers ..................................... 2
nvtx_ranges ..................................... False
object_storage_cache_path ....................... None
offload_modules ................................. []
offload_rollout ................................. True
offload_train ................................... True
offset_sampling_seed_by_dp_rank ................. True
one_logger_async ................................ False
one_logger_project .............................. megatron-lm
one_logger_run_name ............................. None
only_train_params_name_list ..................... None
onnx_safe ....................................... None
opd_kl_coef ..................................... 1.0
opd_teacher_ckpt_step ........................... None
opd_teacher_load ................................ None
opd_type ........................................ None
openai_gelu ..................................... False
opsm_delta ...................................... 0.0001
optimizer ....................................... adam
optimizer_cpu_offload ........................... True
optimizer_cuda_graph ............................ False
optimizer_offload_fraction ...................... 1.0
outer_dp_sharding_strategy ...................... no_shard
output_bert_embeddings .......................... False
over_sampling_batch_size ........................ 16
overlap_cpu_optimizer_d2h_h2d ................... True
overlap_dispatch_backward_with_experts_wgrad .... False
overlap_grad_reduce ............................. False
overlap_moe_expert_parallel_comm ................ False
overlap_p2p_comm ................................ False
overlap_p2p_comm_warmup_flush ................... False
overlap_param_gather ............................ False
overlap_param_gather_with_optimizer_step ........ False
override_ckpt_iteration ......................... None
override_opt_param_scheduler .................... False
pad_vocab_size .................................. True
padded_vocab_size ............................... 154880
params_dtype .................................... torch.bfloat16
partial_rollout ................................. False
patch_dim ....................................... 16
per_dataset_sequences_path ...................... None
per_split_data_args_path ........................ None
perform_initialization .......................... True
perform_rl_step ................................. False
pg_loss_type .................................... reinforce
phase_transition_iterations ..................... None
pin_cpu_grads ................................... False
pin_cpu_params .................................. False
pipeline_model_parallel_comm_backend ............ None
pipeline_model_parallel_layout .................. None
pipeline_model_parallel_size .................... 4
position_embedding_type ......................... none
post_mlp_layernorm .............................. False
post_self_attn_layernorm ........................ False
prefill_num_servers ............................. None
pretrained_checkpoint ........................... None
profile ......................................... False
profile_level ................................... level0
profile_ranks ................................... []
profile_record_shapes ........................... False
profile_save_path ............................... ./profile_dir
profile_step_end ................................ 12
profile_step_start .............................. 10
profile_with_cpu ................................ False
profile_with_memory ............................. False
profile_with_stack .............................. False
prompt_data ..................................... /mnt/share/l00804615/datasets/geo3k_imgurl/train.jsonl
pytorch_profiler_collect_callstack .............. False
pytorch_profiler_collect_chakra ................. False
pytorch_profiler_collect_shapes ................. False
q_lora_rank ..................................... 1536
qk_clip ......................................... False
qk_clip_alpha ................................... 0.5
qk_clip_threshold ............................... 100
qk_head_dim ..................................... 128
qk_l2_norm ...................................... False
qk_layernorm .................................... False
qk_pos_emb_head_dim ............................. 64
query_in_block_prob ............................. 0.1
quick_geglu ..................................... False
qwen_gdn_backend ................................ fla
qwen_gdn_implementation ......................... replicated
rampup_batch_size ............................... None
rank ............................................ 0
recompute_granularity ........................... full
recompute_loss_function ......................... False
recompute_method ................................ uniform
recompute_modules ............................... None
recompute_num_layers ............................ 1
record_memory_history ........................... False
record_shapes ................................... False
ref_ckpt_step ................................... None
ref_load ........................................ None
ref_update_interval ............................. None
refit_method .................................... gloo
relative_attention_max_distance ................. 128
relative_attention_num_buckets .................. 32
release_train ................................... False
replication ..................................... False
replication_factor .............................. 2
replication_jump ................................ None
rerun_mode ...................................... validate_results
reset_attention_mask ............................ False
reset_optimizer_states .......................... False
reset_position_ids .............................. False
result_rejected_tracker_filename ................ None
retriever_report_topk_accuracies ................ []
retriever_score_scaling ......................... False
reuse_grad_buf_for_mxfp8_param_ag ............... False
reward_key ...................................... None
rewards_normalization ........................... True
rl_consumption_granularity ...................... B
rl_default_temperature .......................... 1.0
rl_default_top_k ................................ -1
rl_default_top_p ................................ 0
rl_generation_lag ............................... 0
rl_importance_sampling_truncation_coef .......... None
rl_inference_expert_model_parallel_size ......... None
rl_inference_expert_tensor_model_parallel_size .. None
rl_inference_logprobs_is_correction ............. False
rl_inference_model_unified_memory_level ......... 0
rl_inference_parsers ............................ []
rl_inference_pipeline_model_parallel_size ....... None
rl_inference_tensor_model_parallel_size ......... None
rl_kv_cache_management_mode ..................... persist
rl_offload_inference_model_weights_when_idle .... False
rl_offload_optimizer_during_inference ........... False
rl_partial_rollouts ............................. False
rl_persist_cuda_graphs .......................... False
rl_profile ...................................... False
rl_profile_dir .................................. None
rl_prompts_per_eval ............................. 32
rl_sequence_packing_algo ........................ fifo
rl_sequence_packing_max_sequences_per_bin ....... 50
rl_skip_bos_token ............................... False
rl_submission_granularity ....................... B
rl_training_cuda_graphs ......................... False
rl_use_sequence_packing ......................... False
rl_verify_model_weights_swap .................... False
rm_type ......................................... deepscaler
rm_url .......................................... None
rollout_all_samples_process_path ................ None
rollout_batch_size .............................. 16
rollout_buffer_url .............................. None
rollout_cleanup_timeout ......................... 60.0
rollout_data_dir ................................ None
rollout_data_postprocess_path ................... None
rollout_data_transport .......................... object-store
rollout_external ................................ False
rollout_external_engine_addrs ................... None
rollout_function_path ........................... slime.rollout.sglang_rollout.generate_rollout
rollout_health_check_first_wait ................. 2400.0
rollout_health_check_interval ................... 600.0
rollout_health_check_timeout .................... 600.0
rollout_ignore_eos .............................. False
rollout_io_concurrency .......................... 4
rollout_max_context_len ......................... 4096
rollout_max_prompt_len .......................... 2048
rollout_max_response_len ........................ 2048
rollout_min_new_tokens .......................... None
rollout_num_gpus ................................ 64
rollout_num_gpus_per_engine ..................... 16
rollout_queue_lease_seconds ..................... 300
rollout_queue_online_gc ......................... False
rollout_queue_run_id ............................ rollout
rollout_queue_segment_mib ....................... None
rollout_sample_filter_path ...................... None
rollout_sample_hook_path ........................ []
rollout_seed .................................... 42
rollout_session_id .............................. glm53-full-1201-validation
rollout_shuffle ................................. False
rollout_skip_special_tokens ..................... False
rollout_stop .................................... None
rollout_stop_token_ids .......................... None
rollout_storage_declaration ..................... None
rollout_storage_profile ......................... local
rollout_task_type ............................... math
rollout_temperature ............................. 1.0
rollout_top_k ................................... -1
rollout_top_p ................................... 1.0
rope_scaling_factor ............................. 8.0
rope_type ....................................... rope
rotary_base ..................................... 800000
rotary_interleaved .............................. False
rotary_percent .................................. 1.0
rotary_scaling_factor ........................... 1.0
rotary_seq_len_interpolation_factor ............. None
router_assignment_mode .......................... random
router_backend .................................. sglang
router_balance_abs_threshold .................... 10
router_balance_rel_threshold .................... 1.2
router_bucket_adjust_interval_secs .............. 5
router_ca_cert_paths ............................ []
router_cache_threshold .......................... 0.3
router_cb_failure_threshold ..................... 10
router_cb_success_threshold ..................... 3
router_cb_timeout_duration_secs ................. 60
router_cb_window_duration_secs .................. 120
router_chat_template ............................ None
router_client_cert_path ......................... None
router_client_key_path .......................... None
router_control_plane_audit_enabled .............. False
router_cors_allowed_origins ..................... []
router_decode ................................... None
router_decode_policy ............................ None
router_decode_selector .......................... {}
router_disable_circuit_breaker .................. False
router_disable_health_check ..................... False
router_disable_retries .......................... False
router_dp_aware ................................. False
router_enable_igw ............................... False
router_enable_trace ............................. False
router_eviction_interval_secs ................... 60
router_health_check_endpoint .................... /health
router_health_check_interval_secs ............... 60
router_health_check_timeout_secs ................ 5
router_health_failure_threshold ................. 3
router_health_success_threshold ................. 2
router_history_backend .......................... memory
router_jwt_audience ............................. None
router_jwt_issuer ............................... None
router_jwt_jwks_uri ............................. None
router_jwt_role_mapping ......................... []
router_log_dir .................................. None
router_log_level ................................ warn
router_max_concurrent_requests .................. -1
router_max_idle_secs ............................ 14400
router_max_payload_size ......................... 536870912
router_max_tree_size ............................ 67108864
router_mcp_config_path .......................... None
router_mini_lb .................................. False
router_model_path ............................... None
router_oracle_connect_descriptor ................ None
router_oracle_pool_max .......................... 16
router_oracle_pool_min .......................... 1
router_oracle_pool_timeout_secs ................. 30
router_oracle_tns_alias ......................... None
router_oracle_username .......................... None
router_oracle_wallet_path ....................... None
router_otlp_traces_endpoint ..................... localhost:4317
router_pd_disaggregation ........................ False
router_policy ................................... round_robin
router_postgres_db_url .......................... None
router_postgres_pool_max ........................ 16
router_prefill .................................. None
router_prefill_policy ........................... None
router_prefill_selector ......................... {}
router_prometheus_duration_buckets .............. None
router_prometheus_host .......................... 0.0.0.0
router_prometheus_port .......................... 29000
router_queue_size ............................... 100
router_queue_timeout_secs ....................... 60
router_rate_limit_tokens_per_second ............. None
router_reasoning_parser ......................... None
router_redis_pool_max ........................... 16
router_redis_retention_days ..................... 30
router_redis_url ................................ None
router_request_id_headers ....................... None
router_request_timeout_secs ..................... 1800
router_retry_backoff_multiplier ................. 1.5
router_retry_initial_backoff_ms ................. 50
router_retry_jitter_factor ...................... 0.2
router_retry_max_backoff_ms ..................... 30000
router_retry_max_retries ........................ 5
router_selector ................................. {}
router_service_discovery ........................ False
router_service_discovery_namespace .............. None
router_service_discovery_port ................... 80
router_shutdown_grace_period_secs ............... 180
router_tls_cert_path ............................ None
router_tls_key_path ............................. None
router_tokenizer_cache_enable_l0 ................ False
router_tokenizer_cache_enable_l1 ................ False
router_tokenizer_cache_l0_max_entries ........... 10000
router_tokenizer_cache_l1_max_memory ............ 52428800
router_tokenizer_path ........................... None
router_tool_call_parser ......................... None
router_worker_startup_check_interval ............ 30
router_worker_startup_timeout_secs .............. 1800
routing_replay_prefetch_microbatches ............ 1
run_workload_inspector_server ................... False
sample_rate ..................................... 1.0
save ............................................ None
save_activations_interval ....................... None
save_debug_rollout_data ......................... None
save_debug_train_data ........................... None
save_dgrads_interval ............................ None
save_hf ......................................... None
save_interval ................................... None
save_params_interval ............................ None
save_retain_interval ............................ None
save_tokens_per_expert_interval ................. None
save_wgrads_interval ............................ None
score_centering_top_k ........................... 128
seed ............................................ 522
seq_length ...................................... 4096
sequence_parallel ............................... False
sft ............................................. False
sft_tokenizer_prompt_format ..................... nemotron-h-aligned
sgd_momentum .................................... 0.9
sglang_abort_on_priority_when_disabled .......... False
sglang_allow_auto_truncate ...................... False
sglang_allow_local_media_files .................. True
sglang_allowed_media_domains .................... []
sglang_asr_max_buffer_seconds ................... 60
sglang_asr_max_concurrent_sessions .............. 32
sglang_attention_backend ........................ ascend
sglang_attn_cp_size ............................. 1
sglang_attn_dp_size ............................. 16
sglang_batch_notify_size ........................ 16
sglang_bf16_gemm_backend ........................ auto
sglang_boundary_reduction ....................... rs+rsv
sglang_bucket_e2e_request_latency ............... None
sglang_bucket_inter_token_latency ............... None
sglang_bucket_time_to_first_token ............... None
sglang_c128_page_size ........................... 16
sglang_chat_template ............................ None
sglang_chunked_prefill_size ..................... 8192
sglang_completion_template ...................... None
sglang_config ................................... None
sglang_constrained_json_disable_any_whitespace .. False
sglang_constrained_json_max_whitespace_cnt ...... None
sglang_constrained_json_whitespace_pattern ...... None
sglang_context_length ........................... 4096
sglang_cp_kv_layout ............................. None
sglang_cp_strategy .............................. None
sglang_cpu_offload_gb ........................... 0
sglang_crash_dump_folder ........................ None
sglang_cuda_graph_backend_decode ................ None
sglang_cuda_graph_backend_prefill ............... None
sglang_cuda_graph_bs_decode ..................... [1, 2, 4, 8, 16, 24, 32, 64]
sglang_cuda_graph_bs_prefill .................... None
sglang_cuda_graph_config ........................ None
sglang_cuda_graph_max_bs_decode ................. None
sglang_cuda_graph_max_bs_prefill ................ None
sglang_cuda_graph_max_seq_len_prefill ........... None
sglang_cuda_graph_prefill_max_context ........... None
sglang_custom_weight_loader ..................... None
sglang_dcp_comm_backend ......................... None
sglang_dcp_replicate_q_proj ..................... None
sglang_dcp_size ................................. 1
sglang_debug_cuda_graph ......................... False
sglang_debug_tensor_dump_input_file ............. None
sglang_debug_tensor_dump_layers ................. None
sglang_debug_tensor_dump_output_folder .......... None
sglang_decode_attention_backend ................. None
sglang_decode_log_interval ...................... 40
sglang_decoupled_spec_bind_endpoint ............. None
sglang_decoupled_spec_connect_endpoints ......... None
sglang_decoupled_spec_rank ...................... None
sglang_decoupled_spec_role ...................... null
sglang_decrypted_config_file .................... None
sglang_decrypted_draft_config_file .............. None
sglang_deepep_config ............................ None
sglang_deepep_dispatcher_output_dtype ........... auto
sglang_deepep_mode .............................. auto
sglang_deepep_v2_mode ........................... direct
sglang_default_chat_template_kwargs ............. None
sglang_default_priority_value ................... None
sglang_delete_ckpt_after_loading ................ False
sglang_detokenizer_worker_num ................... 1
sglang_device ................................... npu
sglang_disable_attn_tp_gather ................... False
sglang_disable_chunked_prefix_cache ............. False
sglang_disable_cuda_graph ....................... False
sglang_disable_cuda_graph_padding ............... False
sglang_disable_custom_all_reduce ................ False
sglang_disable_decode_cuda_graph ................ False
sglang_disable_fast_image_processor ............. False
sglang_disable_flashinfer_autotune .............. False
sglang_disable_hybrid_swa_memory ................ False
sglang_disable_normalize_embedding .............. False
sglang_disable_overlap_schedule ................. True
sglang_disable_prefill_cuda_graph ............... True
sglang_disable_priority_preemption .............. False
sglang_disable_radix_cache ...................... False
sglang_disable_shared_experts_fusion ............ True
sglang_disable_tokenizer_batch_decode ........... False
sglang_disaggregation_bootstrap_port ............ 8998
sglang_disaggregation_decode_allocation_policy .. early
sglang_disaggregation_decode_extra_slots ........ None
sglang_disaggregation_decode_polling_interval ... 1
sglang_disaggregation_decode_retraction_backup .. None
sglang_disaggregation_enable_kv_checksum ........ False
sglang_disaggregation_ib_device ................. None
sglang_disaggregation_max_top_logprobs_num ...... 128
sglang_disaggregation_mode ...................... null
sglang_disaggregation_transfer_backend .......... mooncake
sglang_dist_timeout ............................. None
sglang_dllm_algorithm ........................... None
sglang_dllm_algorithm_config .................... None
sglang_dllm_fdfo ................................ True
sglang_download_dir ............................. None
sglang_dp_size .................................. 1
sglang_dsa_decode_backend ....................... None
sglang_dsa_paged_mqa_logits_backend ............. auto
sglang_dsa_prefill_backend ...................... None
sglang_dsa_topk_backend ......................... sgl-kernel
sglang_dsa_triton_union ......................... 0
sglang_dsv4_attn_backend ........................ auto
sglang_dsv4_prefill_backend ..................... auto
sglang_dtype .................................... auto
sglang_dwdp_size ................................ 1
sglang_dynamic_batch_tokenizer_batch_size ....... 32
sglang_dynamic_batch_tokenizer_batch_timeout .... 0.002
sglang_elastic_ep_backend ....................... None
sglang_elastic_ep_initial_size .................. None
sglang_elastic_ep_scale_timeout ................. 600
sglang_enable_adaptive_dispatch_to_encoder ...... False
sglang_enable_aiter_allreduce_fusion ............ False
sglang_enable_amd_monokernel .................... False
sglang_enable_attn_tp_input_scattered ........... False
sglang_enable_broadcast_mm_inputs_process ....... False
sglang_enable_cache_report ...................... False
sglang_enable_cp_decode_attn_tp ................. False
sglang_enable_cudagraph_gc ...................... False
sglang_enable_custom_logit_processor ............ False
sglang_enable_decoder_swa_bounded_replay ........ None
sglang_enable_deepseek_v4_fp4_indexer ........... False
sglang_enable_dense_mlp_attn_tp ................. False
sglang_enable_deterministic_inference ........... True
sglang_enable_dp_attention ...................... False
sglang_enable_dp_lm_head ........................ True
sglang_enable_draft_weights_cpu_backup .......... False
sglang_enable_dsa_cache_layer_split ............. False
sglang_enable_dsa_fused_indexer ................. None
sglang_enable_dynamic_batch_tokenizer ........... False
sglang_enable_dynamic_chunking .................. False
sglang_enable_elastic_expert_backup ............. False
sglang_enable_encoder_swa_bounded_replay ........ False
sglang_enable_eplb .............................. False
sglang_enable_flashinfer_allreduce_fusion ....... False
sglang_enable_flexkv ............................ False
sglang_enable_forward_pass_metrics .............. False
sglang_enable_fp32_lm_head ...................... False
sglang_enable_fp4_indexer ....................... False
sglang_enable_fused_moe_sum_all_reduce .......... False
sglang_enable_fused_qk_norm_rope ................ None
sglang_enable_hierarchical_cache ................ False
sglang_enable_hisparse .......................... False
sglang_enable_http2 ............................. False
sglang_enable_http_worker_reuseport ............. False
sglang_enable_int8_mamba_checkpoint ............. False
sglang_enable_kv_cache_sharding ................. False
sglang_enable_layernorm_sp ...................... False
sglang_enable_layerwise_nvtx_marker ............. False
sglang_enable_lean_attention .................... None
sglang_enable_linear_replayssm .................. False
sglang_enable_linear_replayssm_spec ............. False
sglang_enable_linker_mla_dedup .................. False
sglang_enable_lmcache ........................... False
sglang_enable_lora .............................. None
sglang_enable_lora_overlap_loading .............. None
sglang_enable_mamba_cache_stochastic_rounding ... False
sglang_enable_megamoe_for_layernorm_sp .......... None
sglang_enable_metrics ........................... False
sglang_enable_metrics_for_all_schedulers ........ False
sglang_enable_mfu_metrics ....................... False
sglang_enable_mis ............................... False
sglang_enable_mixed_chunk ....................... False
sglang_enable_mm_global_cache ................... False
sglang_enable_mscclpp ........................... False
sglang_enable_multi_layer_eagle ................. False
sglang_enable_multimodal ........................ None
sglang_enable_nccl_nvls ......................... False
sglang_enable_nvidia_megakernel ................. False
sglang_enable_p2p_check ......................... False
sglang_enable_page_major_kv_layout .............. False
sglang_enable_paged_experts ..................... False
sglang_enable_pd_role_switch .................... False
sglang_enable_precise_embedding_interpolation ... False
sglang_enable_prefill_cp ........................ False
sglang_enable_prefill_delayer ................... False
sglang_enable_prefill_weight_versions ........... False
sglang_enable_prefix_mm_cache ................... False
sglang_enable_priority_scheduling ............... False
sglang_enable_profile_cuda_graph ................ False
sglang_enable_quant_communications .............. False
sglang_enable_request_time_stats_logging ........ False
sglang_enable_response_store .................... False
sglang_enable_return_aux_hidden_states .......... False
sglang_enable_return_hidden_states .............. False
sglang_enable_return_indexer_topk ............... False
sglang_enable_scattered_sconv ................... False
sglang_enable_session_radix_cache ............... False
sglang_enable_shared_experts_attn_tp ............ False
sglang_enable_single_batch_overlap .............. False
sglang_enable_ssl_refresh ....................... False
sglang_enable_streaming_session ................. False
sglang_enable_strict_thinking ................... False
sglang_enable_symm_mem .......................... False
sglang_enable_tf32_matmul ....................... None
sglang_enable_token_space_processor ............. False
sglang_enable_tokenizer_batch_encode ............ False
sglang_enable_torch_compile ..................... False
sglang_enable_torch_compile_debug_mode .......... False
sglang_enable_torch_symm_mem .................... False
sglang_enable_tp_lm_head_all_to_all ............. None
sglang_enable_trace ............................. False
sglang_enable_two_batch_overlap ................. False
sglang_enable_unified_cache_external_linker ..... False
sglang_enable_unified_memory .................... False
sglang_enable_w4a4_mxfp4_megamoe ................ False
sglang_enable_waterfill ......................... False
sglang_enable_watermark ......................... False
sglang_enable_weights_cpu_backup ................ False
sglang_encoder_bootstrap_port ................... 8997
sglang_encoder_only ............................. False
sglang_encoder_register_urls .................... []
sglang_encoder_transfer_backend ................. auto
sglang_encoder_urls ............................. []
sglang_enforce_shared_experts_fusion ............ False
sglang_engine_info_bootstrap_port ............... 6789
sglang_engram_config ............................ None
sglang_ep_dispatch_algorithm .................... None
sglang_ep_join_mode ............................. None
sglang_ep_join_rank_offset ...................... 0
sglang_ep_num_redundant_experts ................. 0
sglang_ep_size .................................. 16
sglang_eplb_algorithm ........................... auto
sglang_eplb_rebalance_layers_per_chunk .......... None
sglang_eplb_rebalance_num_iterations ............ 1000
sglang_expert_balancedness_report_mode .......... off
sglang_expert_distribution_recorder_mode ........ None
sglang_experts_shared_outer_loras ............... None
sglang_export_metrics_to_file ................... False
sglang_export_metrics_to_file_dir ............... None
sglang_extra_metric_labels ...................... None
sglang_fastapi_root_path ........................
sglang_file_storage_path ........................ None
sglang_flashinfer_a2a_dispatch_type ............. None
sglang_flashinfer_allreduce_fusion_backend ...... None
sglang_flashinfer_autotune_skip_ops ............. None
sglang_flashinfer_mla_disable_ragged ............ False
sglang_flashinfer_mxfp4_moe_precision ........... default
sglang_flexkv_config_file ....................... None
sglang_forward_hooks ............................ None
sglang_forward_pass_metrics_ipc_name ............ None
sglang_forward_pass_metrics_worker_id ...........
sglang_fp4_gemm_runner_backend .................. auto
sglang_fp8_gemm_runner_backend .................. auto
sglang_fuseep_mode .............................. 2
sglang_gated_launch_port ........................ None
sglang_gc_threshold ............................. None
sglang_gc_warning_threshold_secs ................ 0.0
sglang_generation_tokens_buckets ................ None
sglang_grammar_backend .......................... None
sglang_grpc_mode ................................ False
sglang_grpc_port ................................ None
sglang_grpc_response_timeout_secs ............... 300
sglang_hf_chat_template_name .................... None
sglang_hicache_host_memory_fraction ............. 0.8
sglang_hicache_host_memory_mode ................. cache
sglang_hicache_io_backend ....................... kernel
sglang_hicache_mem_layout ....................... page_first
sglang_hicache_ratio ............................ None
sglang_hicache_size ............................. 0
sglang_hicache_storage_backend .................. None
sglang_hicache_storage_backend_extra_config ..... None
sglang_hicache_storage_head_partition ........... None
sglang_hicache_storage_key_scheme ............... rank-suffix
sglang_hicache_storage_layer_partition .......... None
sglang_hicache_storage_prefetch_policy .......... timeout
sglang_hicache_write_policy ..................... write_through
sglang_hisparse_config .......................... None
sglang_host ..................................... 127.0.0.1
sglang_http2_initial_connection_window_size ..... 1048576
sglang_http2_max_concurrent_streams ............. 200
sglang_hybrid_cache_checkpoints_level ........... 3
sglang_image_processor_backend .................. auto
sglang_incremental_streaming_output ............. False
sglang_indexer_kv_cache_dtype ................... None
sglang_init_expert_location ..................... trivial
sglang_int8_mamba_ckpt_size ..................... None
sglang_is_embedding ............................. False
sglang_json_model_override_args ................. {}
sglang_kt_cpuinfer .............................. None
sglang_kt_max_deferred_experts_per_token ........ None
sglang_kt_method ................................ AMXINT4
sglang_kt_num_gpu_experts ....................... None
sglang_kt_threadpool_count ...................... 2
sglang_kt_weight_path ........................... None
sglang_kv_cache_dtype ........................... bfloat16
sglang_kv_canary ................................ none
sglang_kv_canary_real_data ...................... none
sglang_kv_canary_sweep_interval ................. 0
sglang_kv_events_config ......................... None
sglang_language_model_only ...................... False
sglang_language_only ............................ False
sglang_layernorm_sp_min_tokens .................. 0
sglang_limit_mm_data_per_request ................ None
sglang_linear_attn_backend ...................... triton
sglang_linear_attn_decode_backend ............... triton
sglang_linear_attn_prefill_backend .............. None
sglang_linear_attn_verify_backend ............... None
sglang_linear_replayssm_cache_len ............... 16
sglang_lmcache_config_file ...................... None
sglang_load_balance_method ...................... auto
sglang_load_format .............................. auto
sglang_load_publish_endpoint .................... None
sglang_load_snapshot_publish_interval ........... 15
sglang_log_level ................................ info
sglang_log_level_http ........................... None
sglang_log_requests ............................. False
sglang_log_requests_format ...................... text
sglang_log_requests_level ....................... 2
sglang_log_requests_target ...................... None
sglang_log_schedule_decisions ................... False
sglang_lora_backend ............................. csgmv
sglang_lora_drain_wait_threshold ................ 0.0
sglang_lora_eviction_policy ..................... lru
sglang_lora_paths ............................... None
sglang_lora_strict_loading ...................... False
sglang_lora_target_modules ...................... None
sglang_lora_use_virtual_experts ................. False
sglang_mamba_backend ............................ triton
sglang_mamba_cache_philox_rounds ................ 0
sglang_mamba_full_memory_ratio .................. 1.0
sglang_mamba_max_states_per_path ................ None
sglang_mamba_radix_cache_strategy ............... extra_buffer
sglang_mamba_ssm_dtype .......................... float32
sglang_mamba_track_interval ..................... 512
sglang_max_ep_size .............................. None
sglang_max_loaded_loras ......................... None
sglang_max_lora_chunk_size ...................... 16
sglang_max_lora_rank ............................ None
sglang_max_loras_per_batch ...................... 8
sglang_max_mamba_cache_size ..................... None
sglang_max_prefill_tokens ....................... 16384
sglang_max_queued_requests ...................... None
sglang_max_running_requests ..................... 64
sglang_max_total_tokens ......................... None
sglang_media_url_max_file_size_mb ............... 64
sglang_media_url_timeout ........................ None
sglang_mem_fraction_static ...................... 0.65
sglang_min_free_slots_delay ..................... None
sglang_mlx_enable_sampling ...................... False
sglang_mm_attention_backend ..................... None
sglang_mm_enable_dp_encoder ..................... True
sglang_mm_feature_transport ..................... None
sglang_mm_global_cache_backend .................. mooncake
sglang_mm_io_worker_num ......................... 0
sglang_mm_preprocess_cache_size_mb .............. None
sglang_mm_process_config ........................ None
sglang_mm_processor_worker_num .................. 0
sglang_model_checksum ........................... None
sglang_model_config_parser ...................... auto
sglang_model_impl ............................... auto
sglang_model_loader_extra_config ................ {}
sglang_modelexpress_config ...................... None
sglang_modelopt_checkpoint_restore_path ......... None
sglang_modelopt_checkpoint_save_path ............ None
sglang_modelopt_export_path ..................... None
sglang_modelopt_quant ........................... None
sglang_moe_a2a_backend .......................... none
sglang_moe_ascend_ops_config .................... None
sglang_moe_dense_tp_size ........................ 1
sglang_moe_dp_size .............................. 1
sglang_moe_runner_backend ....................... auto
sglang_mooncake_ib_device ....................... None
sglang_msprobe_dump_config ...................... None
sglang_num_continuous_decode_steps .............. 1
sglang_num_reserved_decode_tokens ............... 512
sglang_numa_node ................................ None
sglang_offload_group_size ....................... -1
sglang_offload_mode ............................. cpu
sglang_offload_num_in_group ..................... 1
sglang_offload_prefetch_step .................... 1
sglang_optimistic_prefill_attempts .............. 0
sglang_otlp_service_name ........................ None
sglang_otlp_traces_endpoint ..................... localhost:4317
sglang_page_size ................................ 512
sglang_paged_experts_enable_disk ................ False
sglang_paged_experts_host_memory_gb ............. None
sglang_paged_experts_num_resident ............... None
sglang_ple_offload_backend ...................... pinned
sglang_ple_offload_dir .......................... None
sglang_ple_offload_embedding .................... None
sglang_pp_async_batch_depth ..................... 0
sglang_pp_max_micro_batch_size .................. None
sglang_pp_size .................................. 1
sglang_pre_warm_nccl ............................ False
sglang_preferred_sampling_params ................ None
sglang_prefill_attention_backend ................ None
sglang_prefill_decode_interval .................. None
sglang_prefill_decode_interval_min_bs ........... 0
sglang_prefill_delayer_forward_passes_buckets ... None
sglang_prefill_delayer_max_delay_ms ............. None
sglang_prefill_delayer_max_delay_passes ......... 30
sglang_prefill_delayer_queue_min_ratio .......... None
sglang_prefill_delayer_wait_seconds_buckets ..... None
sglang_prefill_kv_cache_dequant_dtype ........... auto
sglang_prefill_max_requests ..................... None
sglang_prefill_only_disable_kv_cache ............ False
sglang_prompt_tokens_buckets .................... None
sglang_python_executable ........................ None
sglang_qsa_indexer_dtype ........................ auto
sglang_quantization ............................. None
sglang_quantization_param_path .................. None
sglang_quantize_and_serve ....................... False
sglang_radix_cache_backend ...................... None
sglang_radix_eviction_policy .................... lru
sglang_radix_eviction_policy_config ............. None
sglang_reasoning_parser ......................... None
sglang_remote_instance_weight_loader_backend .... nccl
sglang_retraction_policy ........................ length
sglang_return_aux_hidden_state_layer_ids ........ None
sglang_return_hidden_states_mode ................ None
sglang_return_input_ids ......................... False
sglang_return_output_ids ........................ False
sglang_revision ................................. None
sglang_rl_on_policy_target ...................... None
sglang_rl_quant_profile ......................... None
sglang_router_ip ................................ None
sglang_router_port .............................. None
sglang_router_request_timeout_secs .............. 14400
sglang_sampling_backend ......................... ascend
sglang_sampling_defaults ........................ model
sglang_sampling_mask_max_tokens ................. 4096
sglang_schedule_conservativeness ................ 1.0
sglang_schedule_low_priority_values_first ....... False
sglang_schedule_policy .......................... fcfs
sglang_scheduler_recv_interval .................. 1
sglang_served_model_name ........................ None
sglang_server_concurrency ....................... 512
sglang_shared_experts_tp_size ................... None
sglang_shortest_prefill_aging_factor ............ 0.0
sglang_sidecar .................................. None
sglang_sidecar_args ............................. None
sglang_skip_tokenizer_init ...................... False
sglang_sleep_on_idle ............................ False
sglang_soft_watchdog_timeout .................... None
sglang_spec_trace_dir ........................... None
sglang_speculative_accept_threshold_acc ......... 1.0
sglang_speculative_accept_threshold_single ...... 1.0
sglang_speculative_adaptive ..................... False
sglang_speculative_adaptive_config .............. None
sglang_speculative_algorithm .................... None
sglang_speculative_attention_mode ............... prefill
sglang_speculative_dflash_block_size ............ None
sglang_speculative_domino_candidate_pool_size ... 2048
sglang_speculative_draft_attention_backend ...... None
sglang_speculative_draft_kv_cache_dtype ......... None
sglang_speculative_draft_load_format ............ None
sglang_speculative_draft_model_path ............. None
sglang_speculative_draft_model_quantization ..... None
sglang_speculative_draft_model_revision ......... None
sglang_speculative_draft_sink_size .............. None
sglang_speculative_draft_window_size ............ None
sglang_speculative_dsa_topk_backend ............. sgl-kernel
sglang_speculative_dspark_block_size ............ None
sglang_speculative_dspark_confidence_sts_path ... None
sglang_speculative_dspark_lm_head_dtype ......... None
sglang_speculative_dspark_sps_table_path ........ None
sglang_speculative_eagle_topk ................... None
sglang_speculative_enable_w4a4_mxfp4_megamoe .... None
sglang_speculative_moe_a2a_backend .............. None
sglang_speculative_moe_runner_backend ........... None
sglang_speculative_ngram_capacity ............... 10000000
sglang_speculative_ngram_external_corpus_path ... None
sglang_speculative_ngram_external_sam_budget .... 0
sglang_speculative_ngram_match_type ............. BFS
sglang_speculative_ngram_max_bfs_breadth ........ 10
sglang_speculative_ngram_max_trie_depth ......... 18
sglang_speculative_ngram_min_bfs_breadth ........ 1
sglang_speculative_num_draft_tokens ............. None
sglang_speculative_num_steps .................... None
sglang_speculative_token_map .................... None
sglang_speculative_use_block_verification ....... False
sglang_speculative_use_rejection_sampling ....... False
sglang_ssl_ca_certs ............................. None
sglang_ssl_certfile ............................. None
sglang_ssl_keyfile .............................. None
sglang_startup_weight_load_mode ................. serial
sglang_stream_interval .......................... 1
sglang_stream_response_default_include_usage .... False
sglang_strip_thinking_cache ..................... False
sglang_swa_full_tokens_ratio .................... None
sglang_swa_prefix_tails ......................... None
sglang_tbo_token_distribution_threshold ......... 0.48
sglang_tensor_parallel_size ..................... 16
sglang_tokenizer_backend ........................ huggingface
sglang_tokenizer_metrics_allowed_custom_labels .. None
sglang_tokenizer_metrics_custom_labels_header ... x-custom-labels
sglang_tokenizer_mode ........................... auto
sglang_tokenizer_path ........................... None
sglang_tokenizer_worker_num ..................... 1
sglang_tool_call_parser ......................... None
sglang_tool_server .............................. None
sglang_torch_compile_max_bs ..................... 32
sglang_trace_modules ............................ request
sglang_triton_attention_num_kv_splits ........... 8
sglang_triton_attention_split_tile_size ......... None
sglang_trust_mm_content_hashes .................. False
sglang_trust_request_chat_template .............. False
sglang_unified_cache_external_linker_backend .... mooncake
sglang_unified_cache_external_linker_config ..... None
sglang_uno_lora_path ............................ None
sglang_uocr_doc_page_window ..................... 1
sglang_uocr_doc_split ........................... False
sglang_uocr_max_page_tokens ..................... 0
sglang_use_ray .................................. False
sglang_uvicorn_access_log_exclude_prefixes ...... []
sglang_warmups .................................. None
sglang_watchdog_timeout ......................... 1200.0
sglang_watermark_config ......................... None
sglang_weight_cache_mode ........................ off
sglang_weight_cache_socket ...................... None
sglang_weight_cache_timeout ..................... 1800
sglang_weight_loader_disable_mmap ............... False
sglang_weight_loader_drop_cache_after_load ...... False
sglang_weight_loader_prefetch_checkpoints ....... True
sglang_weight_loader_prefetch_num_threads ....... 1
sglang_weight_version ........................... default
sharp_enabled_group ............................. None
short_seq_prob .................................. 0.1
skip_eval_before_train .......................... False
skip_train ...................................... False
skipped_train_samples ........................... 0
softmax_type .................................... vanilla
spec ............................................ ['slime_plugins.models.glm5_next.model', 'get_glm5_next_model_provider']
special_tokens .................................. None
split ........................................... None
squared_relu .................................... False
start_eval_at_iter .............................. None
start_rollout_id ................................ 0
start_weight_decay .............................. 0.1
step_batch_size_schedule ........................ None
straggler_ctrlr_port ............................ 65535
straggler_minmax_count .......................... 1
stream_ckpt_dequant ............................. True
strict_fsdp_dtensor_load ........................ True
suggested_communication_unit_size ............... None
swiglu .......................................... True
swin_backbone_type .............................. tiny
symmetric_ar_type ............................... None
tb_experiment_name .............................. None
tb_project_name ................................. None
te_precision_config_file ........................ None
te_rng_tracker .................................. False
tensor_model_parallel_size ...................... 1
tensor_parallel_num_weight_shards ............... 1
tensorboard_dir ................................. None
tensorboard_log_interval ........................ 1
tensorboard_queue_size .......................... 1000
test_data_path .................................. None
test_mode ....................................... False
tiktoken_num_special_tokens ..................... 1000
tiktoken_pattern ................................ None
timing_log_level ................................ 0
timing_log_option ............................... minmax
tis_clip ........................................ 2.0
tis_clip_low .................................... 0
titles_data_path ................................ None
tokenizer_hf_no_include_special_tokens .......... False
tokenizer_hf_no_use_fast ........................ False
tokenizer_model ................................. /mnt/weight/GLM-5.3-Flash-BF16
tokenizer_sentencepiece_legacy .................. False
tokenizer_type .................................. HuggingFaceTokenizer
tool_key ........................................ tools
torch_fsdp2_reshard_after_forward ............... True
tp_comm_bootstrap_backend ....................... nccl
tp_comm_bulk_dgrad .............................. True
tp_comm_bulk_wgrad .............................. True
tp_comm_overlap ................................. False
tp_comm_overlap_ag .............................. True
tp_comm_overlap_cfg ............................. None
tp_comm_overlap_rs .............................. True
tp_comm_overlap_rs_dgrad ........................ False
tp_comm_split_ag ................................ True
tp_comm_split_rs ................................ True
train_backend ................................... megatron
train_data_path ................................. None
train_env_vars .................................. {'HCCL_HOST_SOCKET_PORT_RANGE': '9200-9299', 'HCCL_NPU_SOCKET_PORT_RANGE': '9300-9399', 'GLM53_MOE_DISPATCH_CHUNK_SIZE': '512', 'GLM53_EXPERT_TOKEN_CHUNK_SIZE': '1024', 'TASK_QUEUE_ENABLE': '0', 'GLM53_CONV_BACKEND': 'ascendc', 'GLM53_MHC_BACKEND': 'ascendc', 'GLM53_KPOOL_BACKEND': 'ascendc', 'GLM53_SWIGLU_BACKEND': 'ascendc', 'GLM53_KDA_SEQUENCE_MODE': 'packed'}
train_iters ..................................... None
train_samples ................................... None
train_sync_interval ............................. None
transformer_impl ................................ transformer_engine
transformer_pipeline_model_parallel_size ........ 4
trust_remote_code ............................... True
untie_embeddings_and_output_weights ............. True
update_weight_buffer_size ....................... 268435456
update_weight_delta_checksum .................... xxh3-128
update_weight_delta_encoding .................... xor
update_weight_disk_dir .......................... None
update_weight_disk_keep_files ................... False
update_weight_local_checkpoint_dir .............. None
update_weight_mode .............................. full
update_weight_transport ......................... nccl
use_checkpoint_args ............................. False
use_checkpoint_opt_param_scheduler .............. False
use_cpu_initialization .......................... None
use_critic ...................................... False
use_dist_ckpt ................................... True
use_dist_ckpt_deprecated ........................ False
use_distributed_optimizer ....................... True
use_distributed_post ............................ False
use_dynamic_batch_size .......................... True
use_fault_tolerance ............................. False
use_flash_attn .................................. False
use_fused_weighted_squared_relu ................. False
use_gated_attention ............................. False
use_gloo_process_groups ......................... True
use_grouped_gemm_for_dense_mlp .................. False
use_grouped_gemm_for_shared_expert .............. False
use_kitchen_attention ........................... False
use_kl_loss ..................................... False
use_layer_wise_distributed_optimizer ............ False
use_layer_wise_param_layout ..................... True
use_legacy_static_engine ........................ False
use_mamba_mem_eff_path .......................... True
use_megatron_fsdp ............................... False
use_mp_args_from_checkpoint_args ................ False
use_mup ......................................... False
use_one_sent_docs ............................... False
use_opd ......................................... False
use_opsm ........................................ False
use_persistent_ckpt_worker ...................... True
use_precision_aware_optimizer ................... True
use_pytorch_profiler ............................ False
use_ring_exchange_p2p ........................... False
use_rollout_entropy ............................. False
use_rollout_logprobs ............................ False
use_rollout_routing_replay ...................... False
use_rope_scaling ................................ False
use_rotary_position_embeddings .................. False
use_routing_replay .............................. False
use_score_centering ............................. False
use_sharp ....................................... False
use_stateless_adam .............................. False
use_te_activation_func .......................... False
use_tensorboard ................................. False
use_tis ......................................... False
use_tokenizer_model_from_checkpoint_args ........ True
use_torch_fsdp2 ................................. False
use_torch_optimizer_for_cpu_offload ............. False
use_tp_pp_dp_mapping ............................ False
use_transformer_engine_op_fuser ................. False
use_unbiased_kl ................................. False
use_wandb ....................................... False
v_head_dim ...................................... 128
valid_data_path ................................. None
validation_set_names ............................ None
value_clip ...................................... 0.2
variable_seq_lengths ............................ False
verify_integrity ................................ False
virtual_pipeline_model_parallel_size ............ None
vision_backbone_type ............................ vit
vision_pretraining .............................. False
vision_pretraining_type ......................... classify
vocab_extra_ids ................................. 0
vocab_file ...................................... None
vocab_size ...................................... 154880
wandb_always_use_train_step ..................... False
wandb_dir ....................................... None
wandb_entity .................................... None
wandb_exp_name .................................. None
wandb_group ..................................... None
wandb_host ...................................... None
wandb_key ....................................... None
wandb_mode ...................................... None
wandb_project ................................... None
wandb_random_suffix ............................. True
wandb_run_id .................................... None
wandb_save_dir .................................. None
wandb_team ...................................... None
weight_decay .................................... 0.1
weight_decay_incr_style ......................... constant
wgrad_deferral_limit ............................ 0
window_attn_skip_freq ........................... None
window_size ..................................... None
worker_urls ..................................... []
world_size ...................................... 64
yaml_cfg ........................................ None
yarn_beta_fast .................................. None
yarn_beta_slow .................................. None
yarn_correction_range_round_to_int .............. None
yarn_original_max_position_embeddings ........... None
```

</details>

<details><summary>native-runtime-args.txt</summary>

```text
account_for_embedding_in_pipeline_split ......... False
account_for_loss_in_pipeline_split .............. False
accumulate_allreduce_grads_in_fp32 .............. True
activation_func_clamp_value ..................... None
activation_offload_fraction ..................... 1.0
actor_num_gpus_per_node ......................... 8
actor_num_nodes ................................. 8
adam_beta1 ...................................... 0.9
adam_beta2 ...................................... 0.98
adam_eps ........................................ 1e-08
add_bias_linear ................................. False
add_position_embedding .......................... True
add_qkv_bias .................................... False
adlr_autoresume ................................. False
adlr_autoresume_interval ........................ 1000
advantage_estimator ............................. grpo
align_grad_reduce ............................... True
align_param_gather .............................. False
allgather_cp .................................... False
allow_ambiguous_pad_tokens ...................... False
app_tag_run_name ................................ None
app_tag_run_version ............................. 0.0.0
apply_chat_template ............................. True
apply_chat_template_kwargs ...................... {}
apply_query_key_layer_scaling ................... False
apply_residual_connection_post_layernorm ........ False
apply_rope_fusion ............................... False
apply_wd_to_qk_layernorm ........................ False
async_ckpt_cpu_priority ......................... 10
async_ckpt_io_priority .......................... 3
async_ckpt_use_cpu_shm .......................... False
async_save ...................................... False
async_strategy .................................. mcore
attention_backend ............................... AttnBackend.auto
attention_dropout ............................... 0.0
attention_output_gate ........................... False
attention_softmax_in_fp32 ....................... True
auto_detect_ckpt_format ......................... False
balance_by_flops ................................ False
balance_data .................................... False
barrier_with_L1_time ............................ True
batch_invariant_mode ............................ False
bert_binary_head ................................ True
bert_embedder_type .............................. megatron
bert_load ....................................... None
bf16 ............................................ True
bias_dropout_fusion ............................. True
bias_gelu_fusion ................................ False
bias_swiglu_fusion .............................. True
biencoder_projection_dim ........................ 0
biencoder_shared_query_context_model ............ False
block_data_path ................................. None
buffer_filter_path .............................. None
buffer_sort_by_staleness ........................ False
cache_mla_latents ............................... False
calc_ft_timeouts ................................ False
calculate_per_token_loss ........................ False
chat_template ................................... None
check_for_large_grads ........................... False
check_for_nan_in_loss_and_grad .................. True
check_for_spiky_loss ............................ False
check_weight_hash_across_dp_replicas_interval ... None
check_weight_update_equal ....................... False
ci_disable_kl_checker ........................... False
ci_load_grad_norm ............................... None
ci_save_grad_norm ............................... None
ci_test ......................................... False
ci_train_rollout_logprob_abs_diff_threshold ..... 0.1
ckpt_assume_constant_structure .................. True
ckpt_convert_format ............................. None
ckpt_convert_save ............................... None
ckpt_convert_update_legacy_dist_opt_format ...... False
ckpt_format ..................................... torch_dist
ckpt_fully_parallel_load ........................ True
ckpt_fully_parallel_load_exchange_algo .......... broadcast
ckpt_fully_parallel_load_process_group .......... dp
ckpt_fully_parallel_save ........................ True
ckpt_fully_parallel_save_deprecated ............. False
ckpt_fully_parallel_save_process_group .......... dp
ckpt_load_validate_sharding_integrity ........... True
ckpt_step ....................................... None
classes_fraction ................................ 1.0
clip_grad ....................................... 1.0
clone_scatter_output_in_embedding ............... True
colocate ........................................ True
compute_advantages_and_returns .................. True
config_logger_dir ...............................
consumed_train_samples .......................... 0
consumed_valid_samples .......................... 0
context_parallel_size ........................... 1
cp_comm_type .................................... ['p2p']
cpu_offloading_num_layers ....................... 0
cpu_offloading_retain_pinned_cpu_buffers ........ False
create_all_gather_group ......................... False
create_attention_mask_in_dataloader ............. True
critic_num_gpus_per_node ........................ 8
critic_num_nodes ................................ 8
cross_entropy_fusion_impl ....................... native
cross_entropy_loss_fusion ....................... False
cuda_graph_impl ................................. none
cuda_graph_modules .............................. []
cuda_graph_warmup_steps ......................... 3
custom_advantage_function_path .................. None
custom_config_path .............................. None
custom_convert_samples_to_train_data_path ....... None
custom_eval_rollout_log_function_path ........... None
custom_generate_function_path ................... None
custom_loss_function_path ....................... None
custom_megatron_before_log_prob_hook_path ....... None
custom_megatron_before_train_step_hook_path ..... None
custom_megatron_init_path ....................... None
custom_model_provider_path ...................... None
custom_pg_loss_reducer_function_path ............ None
custom_reward_post_process_path ................. None
custom_rm_path .................................. None
custom_rollout_log_function_path ................ None
custom_tis_function_path ........................ None
custom_update_weight_post_write_path ............ None
data_args_path .................................. None
data_cache_path ................................. None
data_pad_size_multiplier ........................ 128
data_parallel_random_init ....................... False
data_parallel_sharding_strategy ................. optim_grads_params
data_parallel_size .............................. 16
data_path ....................................... None
data_per_class_fraction ......................... 1.0
data_sharding ................................... True
data_source_path ................................ slime.data.data_source.RolloutDataSourceWithBuffer
dataloader_defer_npy_index_mmap ................. False
dataloader_fast_cache_load ...................... False
dataloader_inter_document_masking ............... False
dataloader_type ................................. single
ddp_average_in_collective ....................... False
ddp_bucket_size ................................. None
ddp_num_buckets ................................. None
ddp_pad_buckets_for_high_nccl_busbw ............. False
ddp_reduce_scatter_with_fp32_accumulation ....... False
debug_rollout_only .............................. False
debug_train_only ................................ False
decode_only_cuda_graphs ......................... False
decoder_first_pipeline_num_layers ............... 12
decoder_last_pipeline_num_layers ................ 11
decoder_num_layers .............................. None
decoder_seq_length .............................. None
decoupled_lr .................................... None
decoupled_min_lr ................................ None
decrease_batch_size_if_needed ................... False
defer_embedding_wgrad_compute ................... False
delay_offload_until_cuda_graph .................. False
delay_wgrad_compute ............................. False
delta_offload_bytes_across_pp_ranks ............. 0
deprecated_use_mcore_models ..................... False
deterministic_mode .............................. False
dino_bottleneck_size ............................ 256
dino_freeze_last_layer .......................... 1
dino_head_hidden_size ........................... 2048
dino_local_crops_number ......................... 10
dino_local_img_size ............................. 96
dino_norm_last_layer ............................ False
dino_teacher_temp ............................... 0.07
dino_warmup_teacher_temp ........................ 0.04
dino_warmup_teacher_temp_epochs ................. 30
disable_bf16_reduced_precision_matmul ........... False
disable_grad_buffers_cpu_backup ................. True
disable_jit_fuser ............................... False
disable_msc_deprecated .......................... False
disable_param_buffers_cpu_backup ................ True
disable_straggler_on_startup .................... False
disable_symmetric_registration .................. False
dist_ckpt_format_deprecated ..................... None
dist_ckpt_optim_fully_reshardable ............... False
dist_ckpt_save_pre_mcore_014 .................... True
dist_ckpt_strictness ............................ assume_ok_unexpected
dist_ckpt_workers ............................... 1
distrib_optim_fully_reshardable_mem_efficient ... False
distribute_saved_activations .................... False
distributed_backend ............................. nccl
distributed_timeout_minutes ..................... 60
distributed_timeout_seconds_after_init .......... None
dsa_indexer_head_dim ............................ None
dsa_indexer_k_norm_epsilon ...................... None
dsa_indexer_k_norm_fp32 ......................... False
dsa_indexer_loss_coeff .......................... None
dsa_indexer_n_heads ............................. None
dsa_indexer_rope_interleaved .................... False
dsa_indexer_rotate_activation ................... True
dsa_indexer_scoring_relu ........................ True
dsa_indexer_skip_topk_offset .................... 0
dsa_indexer_topk ................................ None
dsa_indexer_topk_freq ........................... 1
dsa_indexer_use_sparse_loss ..................... False
dsa_kernel_backend .............................. none
dump_details .................................... None
dump_param_to_param_group_map ................... None
dynamic_sampling_filter_path .................... None
embedding_init_method_std ....................... None
embedding_path .................................. None
empty_unused_memory_level ....................... 0
enable_chunked_prefill .......................... False
enable_cuda_graph ............................... False
enable_experimental ............................. True
enable_ft_package ............................... False
enable_full_sharding_in_hsdp .................... False
enable_gloo_process_groups ...................... True
enable_msc ...................................... False
enable_mtp_training ............................. False
enable_one_logger ............................... True
encoder_num_layers .............................. 45
encoder_seq_length .............................. 4096
end_weight_decay ................................ 0.1
entropy_coef .................................... 0.0
eod_mask_loss ................................... False
ep_overlap_early_attn_memory_release ............ False
eps_clip ........................................ 0.2
eps_clip_c ...................................... None
eps_clip_high ................................... 0.2
error_injection_rate ............................ 0
error_injection_type ............................ transient_error
eval_config ..................................... None
eval_datasets ................................... []
eval_function_path .............................. slime.rollout.sglang_rollout.generate_rollout
eval_global_batch_size .......................... 128
eval_input_key .................................. None
eval_interval ................................... None
eval_iters ...................................... 100
eval_label_key .................................. None
eval_max_context_len ............................ 4096
eval_max_prompt_len ............................. None
eval_max_response_len ........................... None
eval_micro_batch_size ........................... 1
eval_min_new_tokens ............................. None
eval_prompt_data ................................ None
eval_reward_key ................................. None
eval_temperature ................................ None
eval_tool_key ................................... None
eval_top_k ...................................... None
eval_top_p ...................................... None
evidence_data_path .............................. None
exit_duration_in_mins ........................... None
exit_interval ................................... None
exit_on_missing_checkpoint ...................... False
exit_signal ..................................... 15
exit_signal_handler ............................. False
exit_signal_handler_for_dataloader .............. False
exit_signal_handler_for_training ................ False
exp_avg_dtype ................................... torch.float32
exp_avg_sq_dtype ................................ torch.float32
experimental_attention_variant .................. None
expert_gtp_weight_remat_size .................... 1
expert_model_parallel_size ...................... 16
expert_tensor_parallel_num_weight_shards ........ 1
expert_tensor_parallel_size ..................... 1
external_cuda_graph ............................. False
fake_process_group .............................. False
fault_injector_delay_start_iteration ............ None
fault_injector_fault_delay ...................... None
fault_injector_fault_probabilities .............. None
fault_injector_fault_types ...................... None
fault_injector_mtti_seconds ..................... None
fault_injector_num_ranks ........................ None
fault_injector_offset_seconds ................... None
fault_injector_ranks ............................ None
fault_injector_seed ............................. None
fetch_trajectory_retry_times .................... -1
ffn_hidden_size ................................. 12288
fim_data ........................................ False
fim_eod_token ................................... <|endoftext|>
fim_fragment_rate ............................... None
fim_middle_token ................................ <fim_middle>
fim_no_prefix ................................... None
fim_pad_token ................................... <fim_pad>
fim_prefix_token ................................ <fim_prefix>
fim_rate ........................................ 0.5
fim_split_sample ................................ None
fim_spm_rate .................................... 0.5
fim_suffix_token ................................ <fim_suffix>
fine_grained_activation_offloading .............. False
fine_grained_offloading_max_inflight_offloads ... None
finetune ........................................ True
first_last_layers_bf16 .......................... False
flash_attention_version ......................... None
flash_decode .................................... False
flight_recorder_dump_on_timeout ................. True
flight_recorder_dump_path ....................... None
flight_recorder_extra_dump_on_exec .............. True
flight_recorder_include_only_active ............. True
flight_recorder_include_stack_trace ............. False
flight_recorder_trace_buffer_size ............... 2000
flush_cache_interval ............................ 1
force_fp8_ue8m0_scale ........................... False
fp16 ............................................ False
fp16_lm_cross_entropy ........................... False
fp32_residual_connection ........................ False
fp4 ............................................. None
fp4_param_gather ................................ False
fp4_quantizer_factory ........................... None
fp4_recipe ...................................... nvfp4
fp8 ............................................. None
fp8_amax_compute_algo ........................... most_recent
fp8_amax_history_len ............................ 1
fp8_interval .................................... 1
fp8_margin ...................................... 0
fp8_output_proj ................................. False
fp8_param_gather ................................ False
fp8_quantizer_factory ........................... None
fp8_recipe ...................................... delayed
fp8_wgrad ....................................... True
freeze_all_layers ............................... False
freeze_indexer .................................. True
freeze_params_name_list ......................... ['model.visual.*']
fsdp_db_use_persist_buf_on_alloc_fail ........... False
fsdp_double_buffer .............................. False
fsdp_manual_registration ........................ False
ft_num_warmup_iters ............................. 5
full_validation ................................. False
fully_async_group_prefetch_factor ............... 1
fused_residual_rmsnorm .......................... False
gamma ........................................... 1.0
get_mismatch_metrics ............................ False
global_batch_size ............................... 128
glu_linear_offset ............................... 0.0
gpu_sniff_test_interval ......................... None
grad_reduce_in_bf16 ............................. False
gradient_accumulation_fusion .................... True
gradient_reduce_div_fusion ...................... True
group_query_attention ........................... False
group_rm ........................................ False
grpo_clamp_eps_lower ............................ 0.01
grpo_clamp_eps_upper ............................ 0.01
grpo_entropy_term_weight ........................ 0.0
grpo_filter_groups_with_same_reward ............. False
grpo_group_size ................................. 2
grpo_iterations ................................. 2
grpo_kl_beta .................................... 0.001
grpo_prompts_per_step ........................... 32
grpo_std_normalization .......................... True
gtp_weight_remat_size ........................... 1
head_lr_mult .................................... 1.0
heterogeneous_layers_config_encoded_json ........ None
heterogeneous_layers_config_path ................ None
hf_checkpoint ................................... /mnt/weight/GLM-5.3-Flash-BF16
hidden_dropout .................................. 0.0
hidden_size ..................................... 4096
hierarchical_context_parallel_sizes ............. None
high_priority_a2a_comm_stream ................... False
high_priority_stream_groups ..................... []
http_proxy ...................................... None
hybrid_context_parallel ......................... False
hybrid_layer_pattern ............................ None
hybrid_override_pattern ......................... None
hysteresis ...................................... 2
ict_head_size ................................... None
ict_load ........................................ None
img_h ........................................... 224
img_w ........................................... 224
indexer_batch_size .............................. 128
indexer_log_interval ............................ 1000
inference_batch_times_seqlen_threshold .......... -1
inference_coordinator_port ...................... None
inference_cuda_graph_all_prefills ............... False
inference_cuda_graph_max_tokens ................. 512
inference_cuda_graph_scope ...................... InferenceCudaGraphScope.none
inference_disable_ep_consensus .................. False
inference_disable_triton_nvls_kernels ........... False
inference_dynamic_batching ...................... False
inference_dynamic_batching_async_sched_mode ..... legacy
inference_dynamic_batching_block_size ........... 256
inference_dynamic_batching_buffer_size_gb ....... 40.0
inference_dynamic_batching_logprobs_mode ........ raw_logprobs
inference_dynamic_batching_mamba_memory_ratio ... None
inference_dynamic_batching_max_requests ......... None
inference_dynamic_batching_max_tokens ........... None
inference_dynamic_batching_num_cuda_graphs ...... 16
inference_dynamic_batching_sampling_backend ..... torch
inference_fuse_tp_communication ................. False
inference_grouped_gemm_backend .................. vllm
inference_logging_step_interval ................. 0
inference_max_requests .......................... 8
inference_max_seq_length ........................ 2560
inference_moe_disable_fused_quant_kernels ....... False
inference_moe_token_dispatcher_type ............. nvls
inference_rng_tracker ........................... False
inference_shards ................................ None
inference_text_gen_server_logging ............... False
inference_use_synchronous_zmq_collectives ....... False
inference_wandb_logging ......................... False
init_method_std ................................. 0.02
init_method_xavier_uniform ...................... False
init_model_with_meta_device ..................... False
initial_loss_scale .............................. 4294967296
inprocess_active_world_size ..................... 1
inprocess_barrier_timeout ....................... 120
inprocess_completion_timeout .................... 120
inprocess_empty_cuda_cache ...................... False
inprocess_granularity ........................... node
inprocess_hard_timeout .......................... 90
inprocess_heartbeat_interval .................... 30
inprocess_heartbeat_timeout ..................... 60
inprocess_last_call_wait ........................ 1
inprocess_max_iterations ........................ None
inprocess_monitor_process_interval .............. 1.0
inprocess_monitor_thread_interval ............... 1.0
inprocess_progress_watchdog_interval ............ 1.0
inprocess_restart ............................... False
inprocess_soft_timeout .......................... 60
inprocess_termination_grace_time ................ 1
input_key ....................................... problem
is_hybrid_model ................................. False
iter_per_epoch .................................. 1250
iterations_to_skip .............................. []
keep_fp8_transpose_cache ........................ False
kitchen_attention_backend ....................... sdpa
kl_coef ......................................... 0.0
kl_loss_coef .................................... 0.0
kl_loss_type .................................... k1
kv_channels ..................................... 256
kv_lora_rank .................................... 512
label_key ....................................... answer
lambd ........................................... 1.0
langrl_env_config ............................... None
layernorm_epsilon ............................... 1e-05
layernorm_zero_centered_gamma ................... False
lazy_mpu_init ................................... False
linear_attention_freq ........................... None
linear_conv_kernel_dim .......................... 4
linear_key_head_dim ............................. 128
linear_num_key_heads ............................ 16
linear_num_value_heads .......................... 32
linear_value_head_dim ........................... 128
lion_beta1 ...................................... 0.95
lion_beta2 ...................................... 0.98
load ............................................ /mnt/weight/GLM-5.3-Flash-BF16
load_debug_rollout_data ......................... None
load_debug_rollout_data_subsample ............... None
load_forge_rollout_data ......................... None
load_main_params_from_ckpt ...................... False
local_rank ...................................... 0
log_correct_samples ............................. False
log_device_memory_used .......................... False
log_energy ...................................... False
log_interval .................................... 100
log_loss_scale_to_tensorboard ................... True
log_max_attention_logit ......................... False
log_memory_interval ............................. None
log_memory_to_tensorboard ....................... False
log_multi_turn .................................. False
log_num_zeros_in_grad ........................... False
log_params_norm ................................. False
log_passrate .................................... False
log_probs_chunk_size ............................ 256
log_probs_max_tokens_per_gpu .................... 4096
log_progress .................................... False
log_reward_category ............................. None
log_straggler ................................... False
log_throughput .................................. False
log_timers_to_tensorboard ....................... False
log_validation_ppl_to_tensorboard ............... False
log_world_size_to_tensorboard ................... False
logging_level ................................... None
logits_load_decode_threads ...................... 4
logits_load_dir ................................. None
logits_load_ignore_errors ....................... False
logits_load_kd_loss_alpha ....................... 1.0
logits_load_msc_prefetch_depth .................. 2
logits_load_prefetch_factor ..................... 3
logits_save_dir ................................. None
logits_save_dtype ............................... fp16
logits_save_top_k ............................... None
logits_save_top_p ............................... None
logits_save_top_p_min_k ......................... 1
loss_mask_type .................................. qwen
loss_scale ...................................... None
loss_scale_window ............................... 1000
loss_type ....................................... policy_loss
lr .............................................. 1e-06
lr_decay_iters .................................. None
lr_decay_samples ................................ None
lr_decay_style .................................. constant
lr_warmup_fraction .............................. None
lr_warmup_init .................................. 0.0
lr_warmup_iters ................................. 0
lr_warmup_samples ............................... 0
lr_wsd_decay_iters .............................. None
lr_wsd_decay_samples ............................ None
lr_wsd_decay_style .............................. exponential
main_grads_dtype ................................ torch.float32
main_params_dtype ............................... torch.float32
make_vocab_size_divisible_by .................... 64
mamba_head_dim .................................. 64
mamba_inference_conv_states_dtype ............... torch.bfloat16
mamba_inference_ssm_states_dtype ................ torch.bfloat16
mamba_num_groups ................................ 8
mamba_num_heads ................................. None
mamba_state_dim ................................. 128
mamba_training_ssm_states_dtype ................. None
manual_gc ....................................... False
manual_gc_eval .................................. True
manual_gc_interval .............................. 0
mask_factor ..................................... 1.0
mask_offpolicy_in_partial_rollout ............... False
mask_prob ....................................... 0.15
mask_type ....................................... random
masked_softmax_fusion ........................... True
max_position_embeddings ......................... 65536
max_seqlen_per_dp_cp_rank ....................... None
max_tokens_per_gpu .............................. 4096
max_tokens_to_oom ............................... 12000
megatron_config_path ............................ None
megatron_deepgemm_forward_layers ................ None
megatron_deepgemm_forward_modules ............... None
megatron_deepgemm_moe_forward_layers ............ None
megatron_deepgemm_moe_forward_modules ........... None
megatron_fsdp_enable_fine_grained_param_gather .. False
megatron_fsdp_grad_comm_dtype ................... None
megatron_fsdp_main_grads_dtype .................. None
megatron_fsdp_main_params_dtype ................. torch.float32
megatron_fsdp_max_pool_double_buffer ............ False
memory_recorder ................................. torch
memory_snapshot_dir ............................. .
memory_snapshot_num_steps ....................... None
memory_snapshot_path ............................ snapshot.pickle
merge_file ...................................... None
metadata_key .................................... metadata
metadata_path ................................... None
micro_batch_size ................................ 1
microbatch_group_size_per_vp_stage .............. None
mid_level_dataset_surplus ....................... 0.005
min_batch_collection_ratio ...................... 1
min_loss_scale .................................. 1.0
min_lr .......................................... 0.0
min_offloaded_tensor_size ....................... 1048576
mla_down_proj_fusion ............................ False
mlp_chunks_for_prefill .......................... 1
mlp_chunks_for_training ......................... 1
mmap_bin_files .................................. True
mock_data ....................................... False
model_name ...................................... glm5_next
moe_apply_probs_on_input ........................ False
moe_aux_loss_coeff .............................. 0.0
moe_deepep_num_sms .............................. None
moe_enable_deepep ............................... False
moe_enable_routing_replay ....................... False
moe_expert_capacity_factor ...................... None
moe_expert_rank_capacity_factor ................. None
moe_ffn_hidden_size ............................. 2048
moe_flex_dispatcher_backend ..................... deepep
moe_flex_dispatcher_num_sms ..................... None
moe_grouped_gemm ................................ True
moe_hybridep_num_blocks_permute ................. None
moe_hybridep_num_blocks_unpermute ............... None
moe_hybridep_num_sms ............................ None
moe_hybridep_num_sms_preprocessing .............. 108
moe_hybridep_pad_uneven_dispatch_inputs ......... False
moe_input_jitter_eps ............................ None
moe_latent_size ................................. None
moe_layer_freq .................................. [0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]
moe_layer_recompute ............................. False
moe_mlp_glu_interleave_size ..................... None
moe_ncclep_static_shape ......................... False
moe_ncclep_zero_copy ............................ False
moe_pad_expert_input_to_capacity ................ False
moe_pad_experts_for_cuda_graph_inference ........ False
moe_paged_stash ................................. False
moe_paged_stash_buffer_size_factor_cpu .......... 0.0
moe_paged_stash_buffer_size_factor_cuda ......... 1.1
moe_paged_stash_page_size ....................... 64
moe_per_layer_logging ........................... False
moe_permute_fusion .............................. True
moe_permute_fusion_into_hybridep ................ False
moe_router_bias_update_rate ..................... 0.0
moe_router_dtype ................................ fp32
moe_router_enable_expert_bias ................... True
moe_router_force_biased ......................... None
moe_router_force_load_balancing ................. False
moe_router_fusion ............................... False
moe_router_group_topk ........................... None
moe_router_load_balancing_type .................. seq_aux_loss
moe_router_num_groups ........................... None
moe_router_padding_for_fp8 ...................... False
moe_router_padding_for_quantization ............. False
moe_router_pre_softmax .......................... True
moe_router_quantile_balancing_ema ............... 0.0
moe_router_score_function ....................... sigmoid
moe_router_topk ................................. 8
moe_router_topk_scaling_factor .................. 2.5
moe_routing_trace_capture_hidden_states ......... False
moe_routing_trace_capture_logits ................ False
moe_routing_trace_dump_weights .................. False
moe_routing_trace_max_training_iters ............ None
moe_routing_trace_path .......................... None
moe_shared_expert_gate .......................... False
moe_shared_expert_glu_interleave_size ........... None
moe_shared_expert_intermediate_size ............. 2048
moe_shared_expert_overlap ....................... False
moe_single_grouped_bias ......................... False
moe_single_grouped_weight ....................... False
moe_token_dispatcher_type ....................... alltoall
moe_token_drop_policy ........................... probs
moe_upcycling_granularity ....................... 1
moe_use_upcycling ............................... False
moe_z_loss_coeff ................................ None
mrope_section ................................... None
mscale .......................................... 1.0
mscale_all_dim .................................. 0.0
mtp_detach_heads ................................ True
mtp_hybrid_override_pattern ..................... None
mtp_loss_scaling_factor ......................... 0.2
mtp_num_layers .................................. None
mtp_standalone .................................. False
mtp_use_repeated_layer .......................... False
multi_latent_attention .......................... False
multimodal_keys ................................. {'image': 'images'}
multiple_validation_sets ........................ False
muon_coefficient_type ........................... quintic
muon_extra_scale_factor ......................... 1.0
muon_fp32_matmul_prec ........................... medium
muon_momentum ................................... 0.9
muon_nesterov ................................... False
muon_num_ns_steps ............................... 5
muon_scalar_optimizer ........................... adam
muon_scale_mode ................................. spectral
muon_split_qkv .................................. True
muon_tp_mode .................................... blockwise
mup_attn_scale_power ............................ 1.0
mup_base_head_dim ............................... None
mup_base_hidden_size ............................ None
mup_embedding_mult .............................. 1.0
mup_output_mult ................................. 1.0
mup_width_mult .................................. 1.0
n_samples_per_eval_prompt ....................... 1
n_samples_per_prompt ............................ 8
nccl_all_reduce_for_prefill ..................... False
nccl_communicator_config_path ................... None
nccl_ub ......................................... False
no_load_optim ................................... True
no_load_rng ..................................... True
no_persist_layer_norm ........................... False
no_rope_freq .................................... None
no_save_optim ................................... True
no_save_rng ..................................... None
no_weight_decay_cond_type ....................... None
non_persistent_ckpt_type ........................ None
non_persistent_global_ckpt_dir .................. None
non_persistent_local_ckpt_algo .................. fully_parallel
non_persistent_local_ckpt_dir ................... None
non_persistent_save_interval .................... None
normalization ................................... RMSNorm
normalize_advantages ............................ False
npu_datadump .................................... False
npu_deterministic ............................... False
null_tokenizer_eod_id ........................... None
null_tokenizer_pad_id ........................... -1
num_attention_heads ............................. 64
num_channels .................................... 3
num_classes ..................................... 1000
num_critic_only_steps ........................... 0
num_dataset_builder_threads ..................... 1
num_distributed_optimizer_instances ............. 1
num_epoch ....................................... None
num_experts ..................................... 288
num_gpus_per_node ............................... 8
num_layers ...................................... 45
num_layers_at_end_in_bf16 ....................... 1
num_layers_at_start_in_bf16 ..................... 1
num_layers_per_virtual_pipeline_stage ........... None
num_query_groups ................................ 64
num_rollout ..................................... 5
num_speculative_tokens .......................... 0
num_steps_per_rollout ........................... 1
num_virtual_stages_per_pipeline_rank ............ None
num_workers ..................................... 2
nvtx_ranges ..................................... False
object_storage_cache_path ....................... None
offload_modules ................................. []
offload_rollout ................................. True
offload_train ................................... True
offset_sampling_seed_by_dp_rank ................. True
one_logger_async ................................ False
one_logger_project .............................. megatron-lm
one_logger_run_name ............................. None
only_train_params_name_list ..................... None
onnx_safe ....................................... None
opd_kl_coef ..................................... 1.0
opd_teacher_ckpt_step ........................... None
opd_teacher_load ................................ None
opd_type ........................................ None
openai_gelu ..................................... False
opsm_delta ...................................... 0.0001
optimizer ....................................... adam
optimizer_cpu_offload ........................... True
optimizer_cuda_graph ............................ False
optimizer_offload_fraction ...................... 1.0
outer_dp_sharding_strategy ...................... no_shard
output_bert_embeddings .......................... False
over_sampling_batch_size ........................ 16
overlap_cpu_optimizer_d2h_h2d ................... True
overlap_dispatch_backward_with_experts_wgrad .... False
overlap_grad_reduce ............................. False
overlap_moe_expert_parallel_comm ................ False
overlap_p2p_comm ................................ False
overlap_p2p_comm_warmup_flush ................... False
overlap_param_gather ............................ False
overlap_param_gather_with_optimizer_step ........ False
override_ckpt_iteration ......................... None
override_opt_param_scheduler .................... False
pad_vocab_size .................................. True
padded_vocab_size ............................... 154880
params_dtype .................................... torch.bfloat16
partial_rollout ................................. False
patch_dim ....................................... 16
per_dataset_sequences_path ...................... None
per_split_data_args_path ........................ None
perform_initialization .......................... True
perform_rl_step ................................. False
pg_loss_type .................................... reinforce
phase_transition_iterations ..................... None
pin_cpu_grads ................................... False
pin_cpu_params .................................. False
pipeline_model_parallel_comm_backend ............ None
pipeline_model_parallel_layout .................. None
pipeline_model_parallel_size .................... 4
position_embedding_type ......................... none
post_mlp_layernorm .............................. False
post_self_attn_layernorm ........................ False
prefill_num_servers ............................. None
pretrained_checkpoint ........................... None
profile ......................................... False
profile_level ................................... level0
profile_ranks ................................... []
profile_record_shapes ........................... False
profile_save_path ............................... ./profile_dir
profile_step_end ................................ 12
profile_step_start .............................. 10
profile_with_cpu ................................ False
profile_with_memory ............................. False
profile_with_stack .............................. False
prompt_data ..................................... /mnt/share/l00804615/datasets/geo3k_imgurl/train.jsonl
pytorch_profiler_collect_callstack .............. False
pytorch_profiler_collect_chakra ................. False
pytorch_profiler_collect_shapes ................. False
q_lora_rank ..................................... 1536
qk_clip ......................................... False
qk_clip_alpha ................................... 0.5
qk_clip_threshold ............................... 100
qk_head_dim ..................................... 128
qk_l2_norm ...................................... False
qk_layernorm .................................... False
qk_pos_emb_head_dim ............................. 64
query_in_block_prob ............................. 0.1
quick_geglu ..................................... False
qwen_gdn_backend ................................ fla
qwen_gdn_implementation ......................... replicated
rampup_batch_size ............................... None
rank ............................................ 0
recompute_granularity ........................... full
recompute_loss_function ......................... False
recompute_method ................................ uniform
recompute_modules ............................... None
recompute_num_layers ............................ 1
record_memory_history ........................... False
record_shapes ................................... False
ref_ckpt_step ................................... None
ref_load ........................................ None
ref_update_interval ............................. None
refit_method .................................... gloo
relative_attention_max_distance ................. 128
relative_attention_num_buckets .................. 32
release_train ................................... False
replication ..................................... False
replication_factor .............................. 2
replication_jump ................................ None
rerun_mode ...................................... validate_results
reset_attention_mask ............................ False
reset_optimizer_states .......................... False
reset_position_ids .............................. False
result_rejected_tracker_filename ................ None
retriever_report_topk_accuracies ................ []
retriever_score_scaling ......................... False
reuse_grad_buf_for_mxfp8_param_ag ............... False
reward_key ...................................... None
rewards_normalization ........................... True
rl_consumption_granularity ...................... B
rl_default_temperature .......................... 1.0
rl_default_top_k ................................ -1
rl_default_top_p ................................ 0
rl_generation_lag ............................... 0
rl_importance_sampling_truncation_coef .......... None
rl_inference_expert_model_parallel_size ......... None
rl_inference_expert_tensor_model_parallel_size .. None
rl_inference_logprobs_is_correction ............. False
rl_inference_model_unified_memory_level ......... 0
rl_inference_parsers ............................ []
rl_inference_pipeline_model_parallel_size ....... None
rl_inference_tensor_model_parallel_size ......... None
rl_kv_cache_management_mode ..................... persist
rl_offload_inference_model_weights_when_idle .... False
rl_offload_optimizer_during_inference ........... False
rl_partial_rollouts ............................. False
rl_persist_cuda_graphs .......................... False
rl_profile ...................................... False
rl_profile_dir .................................. None
rl_prompts_per_eval ............................. 32
rl_sequence_packing_algo ........................ fifo
rl_sequence_packing_max_sequences_per_bin ....... 50
rl_skip_bos_token ............................... False
rl_submission_granularity ....................... B
rl_training_cuda_graphs ......................... False
rl_use_sequence_packing ......................... False
rl_verify_model_weights_swap .................... False
rm_type ......................................... deepscaler
rm_url .......................................... None
rollout_all_samples_process_path ................ None
rollout_batch_size .............................. 16
rollout_buffer_url .............................. None
rollout_cleanup_timeout ......................... 60.0
rollout_data_dir ................................ None
rollout_data_postprocess_path ................... None
rollout_data_transport .......................... object-store
rollout_external ................................ False
rollout_external_engine_addrs ................... None
rollout_function_path ........................... slime.rollout.sglang_rollout.generate_rollout
rollout_health_check_first_wait ................. 600.0
rollout_health_check_interval ................... 600.0
rollout_health_check_timeout .................... 600.0
rollout_io_concurrency .......................... 4
rollout_max_context_len ......................... 4096
rollout_max_prompt_len .......................... 2048
rollout_max_response_len ........................ 2048
rollout_num_gpus ................................ 64
rollout_num_gpus_per_engine ..................... 16
rollout_queue_lease_seconds ..................... 300
rollout_queue_online_gc ......................... False
rollout_queue_run_id ............................ rollout
rollout_queue_segment_mib ....................... None
rollout_sample_filter_path ...................... None
rollout_sample_hook_path ........................ []
rollout_seed .................................... 42
rollout_session_id .............................. full-native-20261203_222827
rollout_shuffle ................................. False
rollout_skip_special_tokens ..................... False
rollout_stop .................................... None
rollout_stop_token_ids .......................... None
rollout_storage_declaration ..................... None
rollout_storage_profile ......................... local
rollout_task_type ............................... math
rollout_temperature ............................. 1.0
rollout_top_k ................................... -1
rollout_top_p ................................... 1.0
rope_scaling_factor ............................. 8.0
rope_type ....................................... rope
rotary_base ..................................... 800000
rotary_interleaved .............................. False
rotary_percent .................................. 1.0
rotary_scaling_factor ........................... 1.0
rotary_seq_len_interpolation_factor ............. None
router_assignment_mode .......................... random
router_backend .................................. sglang
router_balance_abs_threshold .................... 10
router_balance_rel_threshold .................... 1.2
router_bucket_adjust_interval_secs .............. 5
router_ca_cert_paths ............................ []
router_cache_threshold .......................... 0.3
router_cb_failure_threshold ..................... 10
router_cb_success_threshold ..................... 3
router_cb_timeout_duration_secs ................. 60
router_cb_window_duration_secs .................. 120
router_chat_template ............................ None
router_client_cert_path ......................... None
router_client_key_path .......................... None
router_control_plane_audit_enabled .............. False
router_cors_allowed_origins ..................... []
router_decode ................................... None
router_decode_policy ............................ None
router_decode_selector .......................... {}
router_disable_circuit_breaker .................. False
router_disable_health_check ..................... False
router_disable_retries .......................... False
router_dp_aware ................................. False
router_enable_igw ............................... False
router_enable_trace ............................. False
router_eviction_interval_secs ................... 60
router_health_check_endpoint .................... /health
router_health_check_interval_secs ............... 60
router_health_check_timeout_secs ................ 5
router_health_failure_threshold ................. 3
router_health_success_threshold ................. 2
router_history_backend .......................... memory
router_json_log ................................. False
router_jwt_audience ............................. None
router_jwt_issuer ............................... None
router_jwt_jwks_uri ............................. None
router_jwt_role_mapping ......................... []
router_log_dir .................................. None
router_log_level ................................ warn
router_max_concurrent_requests .................. -1
router_max_idle_secs ............................ 14400
router_max_payload_size ......................... 536870912
router_max_tree_size ............................ 67108864
router_mcp_config_path .......................... None
router_mini_lb .................................. False
router_model_path ............................... None
router_oracle_connect_descriptor ................ None
router_oracle_pool_max .......................... 16
router_oracle_pool_min .......................... 1
router_oracle_pool_timeout_secs ................. 30
router_oracle_tns_alias ......................... None
router_oracle_username .......................... None
router_oracle_wallet_path ....................... None
router_otlp_traces_endpoint ..................... localhost:4317
router_pd_disaggregation ........................ False
router_policy ................................... round_robin
router_postgres_db_url .......................... None
router_postgres_pool_max ........................ 16
router_prefill .................................. None
router_prefill_policy ........................... None
router_prefill_selector ......................... {}
router_prometheus_duration_buckets .............. None
router_prometheus_host .......................... 0.0.0.0
router_prometheus_port .......................... 29000
router_queue_size ............................... 100
router_queue_timeout_secs ....................... 60
router_rate_limit_tokens_per_second ............. None
router_reasoning_parser ......................... None
router_redis_pool_max ........................... 16
router_redis_retention_days ..................... 30
router_redis_url ................................ None
router_request_id_headers ....................... None
router_request_timeout_secs ..................... 1800
router_retry_backoff_multiplier ................. 1.5
router_retry_initial_backoff_ms ................. 50
router_retry_jitter_factor ...................... 0.2
router_retry_max_backoff_ms ..................... 30000
router_retry_max_retries ........................ 5
router_selector ................................. {}
router_service_discovery ........................ False
router_service_discovery_namespace .............. None
router_service_discovery_port ................... 80
router_shutdown_grace_period_secs ............... 180
router_test_external_dp_routing ................. False
router_tls_cert_path ............................ None
router_tls_key_path ............................. None
router_tokenizer_cache_enable_l0 ................ False
router_tokenizer_cache_enable_l1 ................ False
router_tokenizer_cache_l0_max_entries ........... 10000
router_tokenizer_cache_l1_max_memory ............ 52428800
router_tokenizer_path ........................... None
router_tool_call_parser ......................... None
router_worker_startup_check_interval ............ 30
router_worker_startup_timeout_secs .............. 1800
routing_replay_prefetch_microbatches ............ 1
run_workload_inspector_server ................... False
sample_rate ..................................... 1.0
save ............................................ None
save_activations_interval ....................... None
save_debug_rollout_data ......................... None
save_debug_train_data ........................... None
save_dgrads_interval ............................ None
save_hf ......................................... None
save_interval ................................... None
save_params_interval ............................ None
save_retain_interval ............................ None
save_tokens_per_expert_interval ................. None
save_wgrads_interval ............................ None
score_centering_top_k ........................... 128
seed ............................................ 522
seq_length ...................................... 4096
sequence_parallel ............................... False
sft ............................................. False
sft_tokenizer_prompt_format ..................... nemotron-h-aligned
sgd_momentum .................................... 0.9
sglang_abort_on_priority_when_disabled .......... False
sglang_allow_auto_truncate ...................... False
sglang_allow_local_media_files .................. True
sglang_allowed_media_domains .................... []
sglang_asr_max_buffer_seconds ................... 60
sglang_asr_max_concurrent_sessions .............. 32
sglang_attention_backend ........................ ascend
sglang_attn_cp_size ............................. 1
sglang_attn_dp_size ............................. 16
sglang_batch_notify_size ........................ 16
sglang_bf16_gemm_backend ........................ auto
sglang_boundary_reduction ....................... auto
sglang_bucket_e2e_request_latency ............... None
sglang_bucket_inter_token_latency ............... None
sglang_bucket_time_to_first_token ............... None
sglang_c128_page_size ........................... 16
sglang_chat_template ............................ None
sglang_chunked_prefill_size ..................... 8192
sglang_completion_template ...................... None
sglang_config ................................... None
sglang_constrained_json_disable_any_whitespace .. False
sglang_constrained_json_max_whitespace_cnt ...... None
sglang_constrained_json_whitespace_pattern ...... None
sglang_context_length ........................... 4096
sglang_cp_kv_layout ............................. None
sglang_cp_strategy .............................. None
sglang_cpu_offload_gb ........................... 0
sglang_crash_dump_folder ........................ None
sglang_cuda_graph_backend_decode ................ None
sglang_cuda_graph_backend_prefill ............... None
sglang_cuda_graph_bs_decode ..................... [1, 2, 4, 8, 16, 24, 32, 64]
sglang_cuda_graph_bs_prefill .................... None
sglang_cuda_graph_config ........................ None
sglang_cuda_graph_max_bs_decode ................. None
sglang_cuda_graph_max_bs_prefill ................ None
sglang_cuda_graph_max_seq_len_prefill ........... None
sglang_cuda_graph_persistence ................... None
sglang_cuda_graph_persistence_config ............ None
sglang_cuda_graph_prefill_max_context ........... None
sglang_custom_weight_loader ..................... None
sglang_dcp_comm_backend ......................... None
sglang_dcp_replicate_q_proj ..................... None
sglang_dcp_size ................................. 1
sglang_debug_cuda_graph ......................... False
sglang_debug_tensor_dump_input_file ............. None
sglang_debug_tensor_dump_layers ................. None
sglang_debug_tensor_dump_output_folder .......... None
sglang_decode_attention_backend ................. None
sglang_decode_log_interval ...................... 40
sglang_decoupled_spec_bind_endpoint ............. None
sglang_decoupled_spec_connect_endpoints ......... None
sglang_decoupled_spec_rank ...................... None
sglang_decoupled_spec_role ...................... null
sglang_decrypted_config_file .................... None
sglang_decrypted_draft_config_file .............. None
sglang_deepep_config ............................ None
sglang_deepep_dispatcher_output_dtype ........... auto
sglang_deepep_mode .............................. auto
sglang_deepep_v2_mode ........................... direct
sglang_default_chat_template_kwargs ............. None
sglang_default_priority_value ................... None
sglang_delete_ckpt_after_loading ................ False
sglang_detokenizer_worker_num ................... 1
sglang_device ................................... npu
sglang_disable_attn_tp_gather ................... False
sglang_disable_chunked_prefix_cache ............. False
sglang_disable_cuda_graph_padding ............... False
sglang_disable_custom_all_reduce ................ False
sglang_disable_decode_cuda_graph ................ False
sglang_disable_flashinfer_autotune .............. False
sglang_disable_hybrid_swa_memory ................ False
sglang_disable_multimodal ....................... False
sglang_disable_normalize_embedding .............. False
sglang_disable_overlap_schedule ................. True
sglang_disable_prefill_cuda_graph ............... True
sglang_disable_priority_preemption .............. False
sglang_disable_radix_cache ...................... False
sglang_disable_shared_experts_fusion ............ True
sglang_disable_tokenizer_batch_decode ........... False
sglang_disaggregation_bootstrap_port ............ 8998
sglang_disaggregation_decode_allocation_policy .. early
sglang_disaggregation_decode_extra_slots ........ None
sglang_disaggregation_decode_polling_interval ... 1
sglang_disaggregation_decode_retraction_backup .. None
sglang_disaggregation_enable_kv_checksum ........ False
sglang_disaggregation_ib_device ................. None
sglang_disaggregation_max_top_logprobs_num ...... 128
sglang_disaggregation_mode ...................... null
sglang_disaggregation_transfer_backend .......... mooncake
sglang_dist_timeout ............................. None
sglang_dllm_algorithm ........................... None
sglang_dllm_algorithm_config .................... None
sglang_dllm_fdfo ................................ True
sglang_download_dir ............................. None
sglang_dp_size .................................. 1
sglang_dsa_decode_backend ....................... None
sglang_dsa_paged_mqa_logits_backend ............. auto
sglang_dsa_prefill_backend ...................... None
sglang_dsa_topk_backend ......................... sgl-kernel
sglang_dsa_triton_union ......................... 0
sglang_dsv4_attn_backend ........................ auto
sglang_dsv4_prefill_backend ..................... auto
sglang_dtype .................................... auto
sglang_dwdp_size ................................ 1
sglang_dynamic_batch_tokenizer_batch_size ....... 32
sglang_dynamic_batch_tokenizer_batch_timeout .... 0.002
sglang_elastic_ep_backend ....................... None
sglang_elastic_ep_initial_size .................. None
sglang_elastic_ep_scale_timeout ................. 600
sglang_enable_adaptive_dispatch_to_encoder ...... False
sglang_enable_aiter_allreduce_fusion ............ False
sglang_enable_amd_monokernel .................... False
sglang_enable_attn_tp_input_scattered ........... False
sglang_enable_broadcast_mm_inputs_process ....... False
sglang_enable_cache_report ...................... False
sglang_enable_cp_decode_attn_tp ................. False
sglang_enable_cudagraph_gc ...................... False
sglang_enable_custom_logit_processor ............ False
sglang_enable_decoder_swa_bounded_replay ........ None
sglang_enable_deepseek_v4_fp4_indexer ........... False
sglang_enable_dense_mlp_attn_tp ................. False
sglang_enable_deterministic_inference ........... False
sglang_enable_dp_lm_head ........................ True
sglang_enable_draft_weights_cpu_backup .......... False
sglang_enable_dsa_cache_layer_split ............. False
sglang_enable_dsa_fp4_indexer ................... False
sglang_enable_dsa_fused_indexer ................. None
sglang_enable_dynamic_batch_tokenizer ........... False
sglang_enable_dynamic_chunking .................. False
sglang_enable_elastic_expert_backup ............. False
sglang_enable_encoder_swa_bounded_replay ........ False
sglang_enable_eplb .............................. False
sglang_enable_flashmla_prefill_token_packing .... None
sglang_enable_flexkv ............................ False
sglang_enable_forward_pass_metrics .............. False
sglang_enable_fp32_lm_head ...................... False
sglang_enable_fp4_indexer ....................... False
sglang_enable_fused_moe_sum_all_reduce .......... False
sglang_enable_fused_qk_norm_rope ................ None
sglang_enable_hierarchical_cache ................ False
sglang_enable_hisparse .......................... False
sglang_enable_http2 ............................. False
sglang_enable_http_worker_reuseport ............. False
sglang_enable_int8_mamba_checkpoint ............. False
sglang_enable_kv_cache_sharding ................. False
sglang_enable_layernorm_sp ...................... False
sglang_enable_layerwise_nvtx_marker ............. False
sglang_enable_lean_attention .................... None
sglang_enable_linear_replayssm .................. False
sglang_enable_linear_replayssm_spec ............. False
sglang_enable_linker_mla_dedup .................. False
sglang_enable_lmcache ........................... False
sglang_enable_lora .............................. None
sglang_enable_lora_overlap_loading .............. None
sglang_enable_mamba_cache_stochastic_rounding ... False
sglang_enable_megamoe_for_layernorm_sp .......... None
sglang_enable_metrics ........................... False
sglang_enable_metrics_for_all_schedulers ........ False
sglang_enable_mfu_metrics ....................... False
sglang_enable_mis ............................... False
sglang_enable_mixed_chunk ....................... False
sglang_enable_mm_global_cache ................... False
sglang_enable_mscclpp ........................... False
sglang_enable_multi_layer_eagle ................. False
sglang_enable_multimodal ........................ None
sglang_enable_nccl_nvls ......................... False
sglang_enable_nvidia_megakernel ................. False
sglang_enable_p2p_check ......................... False
sglang_enable_page_major_kv_layout .............. False
sglang_enable_paged_experts ..................... False
sglang_enable_pd_role_switch .................... False
sglang_enable_precise_embedding_interpolation ... False
sglang_enable_prefill_cp ........................ False
sglang_enable_prefill_delayer ................... False
sglang_enable_prefill_weight_versions ........... False
sglang_enable_prefix_mm_cache ................... False
sglang_enable_priority_scheduling ............... False
sglang_enable_profile_cuda_graph ................ False
sglang_enable_quant_communications .............. False
sglang_enable_request_time_stats_logging ........ False
sglang_enable_response_store .................... False
sglang_enable_return_aux_hidden_states .......... False
sglang_enable_return_hidden_states .............. False
sglang_enable_return_indexer_topk ............... False
sglang_enable_scattered_sconv ................... False
sglang_enable_session_radix_cache ............... False
sglang_enable_shared_experts_attn_tp ............ False
sglang_enable_single_batch_overlap .............. False
sglang_enable_ssl_refresh ....................... False
sglang_enable_streaming_session ................. False
sglang_enable_strict_thinking ................... False
sglang_enable_symm_mem .......................... False
sglang_enable_tf32_matmul ....................... None
sglang_enable_token_space_processor ............. False
sglang_enable_tokenizer_batch_encode ............ False
sglang_enable_torch_compile ..................... False
sglang_enable_torch_compile_debug_mode .......... False
sglang_enable_torch_symm_mem .................... False
sglang_enable_tp_lm_head_all_to_all ............. None
sglang_enable_trace ............................. False
sglang_enable_two_batch_overlap ................. False
sglang_enable_uniboost_gamma_ada ................ False
sglang_enable_unified_cache_external_linker ..... False
sglang_enable_unified_memory .................... False
sglang_enable_w4a4_mxfp4_megamoe ................ False
sglang_enable_waterfill ......................... False
sglang_enable_watermark ......................... False
sglang_enable_weights_cpu_backup ................ False
sglang_encoder_bootstrap_port ................... 8997
sglang_encoder_only ............................. False
sglang_encoder_register_urls .................... []
sglang_encoder_transfer_backend ................. auto
sglang_encoder_urls ............................. []
sglang_enforce_shared_experts_fusion ............ False
sglang_engine_info_bootstrap_port ............... 6789
sglang_engram_config ............................ None
sglang_ep_dispatch_algorithm .................... None
sglang_ep_join_mode ............................. None
sglang_ep_join_rank_offset ...................... 0
sglang_ep_num_redundant_experts ................. 0
sglang_ep_size .................................. 16
sglang_eplb_algorithm ........................... auto
sglang_eplb_rebalance_layers_per_chunk .......... None
sglang_eplb_rebalance_num_iterations ............ 1000
sglang_expert_balancedness_report_mode .......... off
sglang_expert_distribution_recorder_mode ........ None
sglang_experts_shared_outer_loras ............... None
sglang_export_metrics_to_file ................... False
sglang_export_metrics_to_file_dir ............... None
sglang_extra_metric_labels ...................... None
sglang_fastapi_root_path ........................
sglang_file_storage_path ........................ None
sglang_flashinfer_a2a_dispatch_type ............. None
sglang_flashinfer_allreduce_fusion_backend ...... None
sglang_flashinfer_autotune_skip_ops ............. None
sglang_flashinfer_mla_disable_ragged ............ False
sglang_flashinfer_mxfp4_moe_precision ........... default
sglang_flexkv_config_file ....................... None
sglang_forward_hooks ............................ None
sglang_forward_pass_metrics_ipc_name ............ None
sglang_forward_pass_metrics_worker_id ...........
sglang_fp4_gemm_runner_backend .................. auto
sglang_fp8_gemm_runner_backend .................. auto
sglang_fuseep_mode .............................. 2
sglang_gated_launch_port ........................ None
sglang_gc_freeze_on_idle_secs ................... 0.0
sglang_gc_threshold ............................. None
sglang_gc_warning_threshold_secs ................ 0.0
sglang_generation_tokens_buckets ................ None
sglang_grammar_backend .......................... None
sglang_grpc_mode ................................ False
sglang_grpc_port ................................ None
sglang_grpc_response_timeout_secs ............... 300
sglang_hf_chat_template_name .................... None
sglang_hicache_host_memory_fraction ............. 0.8
sglang_hicache_host_memory_mode ................. cache
sglang_hicache_io_backend ....................... kernel
sglang_hicache_mem_layout ....................... page_first
sglang_hicache_ratio ............................ None
sglang_hicache_size ............................. 0
sglang_hicache_storage_backend .................. None
sglang_hicache_storage_backend_extra_config ..... None
sglang_hicache_storage_head_partition ........... None
sglang_hicache_storage_key_scheme ............... rank-suffix
sglang_hicache_storage_layer_partition .......... None
sglang_hicache_storage_prefetch_policy .......... timeout
sglang_hicache_write_policy ..................... write_through
sglang_hisparse_config .......................... None
sglang_host ..................................... 127.0.0.1
sglang_http2_initial_connection_window_size ..... 1048576
sglang_http2_max_concurrent_streams ............. 200
sglang_hybrid_cache_checkpoints_level ........... 3
sglang_image_processor_backend .................. auto
sglang_incremental_streaming_output ............. False
sglang_indexer_kv_cache_dtype ................... None
sglang_init_expert_location ..................... trivial
sglang_int8_mamba_ckpt_size ..................... None
sglang_is_embedding ............................. False
sglang_json_model_override_args ................. {}
sglang_kda_dwdp_size ............................ None
sglang_kt_cpuinfer .............................. None
sglang_kt_max_deferred_experts_per_token ........ None
sglang_kt_method ................................ AMXINT4
sglang_kt_num_gpu_experts ....................... None
sglang_kt_threadpool_count ...................... 2
sglang_kt_weight_path ........................... None
sglang_kv_cache_dtype ........................... bfloat16
sglang_kv_canary ................................ none
sglang_kv_canary_real_data ...................... none
sglang_kv_canary_sweep_interval ................. 0
sglang_kv_events_config ......................... None
sglang_language_model_only ...................... False
sglang_language_only ............................ False
sglang_layernorm_sp_min_tokens .................. 0
sglang_limit_mm_data_per_request ................ None
sglang_linear_attn_backend ...................... triton
sglang_linear_attn_decode_backend ............... None
sglang_linear_attn_prefill_backend .............. None
sglang_linear_attn_verify_backend ............... None
sglang_linear_replayssm_cache_len ............... 16
sglang_lmcache_config_file ...................... None
sglang_load_balance_method ...................... auto
sglang_load_format .............................. auto
sglang_load_publish_endpoint .................... None
sglang_load_snapshot_publish_interval ........... 15
sglang_log_level ................................ info
sglang_log_level_http ........................... None
sglang_log_requests ............................. False
sglang_log_requests_format ...................... text
sglang_log_requests_level ....................... 2
sglang_log_requests_target ...................... None
sglang_log_schedule_decisions ................... False
sglang_lora_backend ............................. csgmv
sglang_lora_drain_wait_threshold ................ 0.0
sglang_lora_eviction_policy ..................... lru
sglang_lora_paths ............................... None
sglang_lora_strict_loading ...................... False
sglang_lora_target_modules ...................... None
sglang_lora_use_virtual_experts ................. False
sglang_mamba_backend ............................ triton
sglang_mamba_cache_philox_rounds ................ 0
sglang_mamba_full_memory_ratio .................. 1.0
sglang_mamba_max_states_per_path ................ None
sglang_mamba_radix_cache_strategy ............... auto
sglang_mamba_ssm_dtype .......................... None
sglang_mamba_track_interval ..................... 512
sglang_max_ep_size .............................. None
sglang_max_loaded_loras ......................... None
sglang_max_lora_chunk_size ...................... 16
sglang_max_lora_rank ............................ None
sglang_max_loras_per_batch ...................... 8
sglang_max_mamba_cache_size ..................... None
sglang_max_prefill_tokens ....................... 16384
sglang_max_queued_requests ...................... None
sglang_max_running_requests ..................... 64
sglang_max_total_tokens ......................... None
sglang_media_url_max_file_size_mb ............... 64
sglang_media_url_timeout ........................ None
sglang_mem_fraction_static ...................... 0.65
sglang_min_free_slots_delay ..................... None
sglang_mlx_enable_sampling ...................... False
sglang_mm_attention_backend ..................... None
sglang_mm_enable_dp_encoder ..................... True
sglang_mm_feature_transport ..................... None
sglang_mm_global_cache_backend .................. mooncake
sglang_mm_io_worker_num ......................... 0
sglang_mm_preprocess_cache_size_mb .............. None
sglang_mm_process_config ........................ None
sglang_mm_processor_worker_num .................. 0
sglang_model_checksum ........................... None
sglang_model_config_parser ...................... auto
sglang_model_impl ............................... auto
sglang_model_loader_extra_config ................ {}
sglang_modelexpress_config ...................... None
sglang_modelopt_checkpoint_restore_path ......... None
sglang_modelopt_checkpoint_save_path ............ None
sglang_modelopt_export_path ..................... None
sglang_modelopt_quant ........................... None
sglang_moe_a2a_backend .......................... deepep
sglang_moe_ascend_ops_config .................... None
sglang_moe_dense_tp_size ........................ 1
sglang_moe_dp_size .............................. 1
sglang_moe_runner_backend ....................... auto
sglang_mooncake_ib_device ....................... None
sglang_msprobe_dump_config ...................... None
sglang_num_continuous_decode_steps .............. 1
sglang_num_reserved_decode_tokens ............... 512
sglang_numa_node ................................ None
sglang_offload_group_size ....................... -1
sglang_offload_mode ............................. cpu
sglang_offload_num_in_group ..................... 1
sglang_offload_prefetch_step .................... 1
sglang_optimistic_prefill_attempts .............. 0
sglang_otlp_service_name ........................ None
sglang_otlp_traces_endpoint ..................... localhost:4317
sglang_page_size ................................ 512
sglang_paged_experts_enable_disk ................ False
sglang_paged_experts_host_memory_gb ............. None
sglang_paged_experts_num_resident ............... None
sglang_ple_offload_backend ...................... pinned
sglang_ple_offload_dir .......................... None
sglang_ple_offload_embedding .................... None
sglang_pp_async_batch_depth ..................... 0
sglang_pp_max_micro_batch_size .................. None
sglang_pp_size .................................. 1
sglang_pre_warm_nccl ............................ False
sglang_preferred_sampling_params ................ None
sglang_prefill_attention_backend ................ None
sglang_prefill_decode_interval .................. None
sglang_prefill_decode_interval_min_bs ........... 0
sglang_prefill_delayer_forward_passes_buckets ... None
sglang_prefill_delayer_max_delay_ms ............. None
sglang_prefill_delayer_max_delay_passes ......... 30
sglang_prefill_delayer_queue_min_ratio .......... None
sglang_prefill_delayer_wait_seconds_buckets ..... None
sglang_prefill_kv_cache_dequant_dtype ........... auto
sglang_prefill_max_requests ..................... None
sglang_prefill_only_disable_kv_cache ............ False
sglang_prompt_tokens_buckets .................... None
sglang_python_executable ........................ None
sglang_qsa_indexer_dtype ........................ auto
sglang_quantization ............................. None
sglang_quantization_param_path .................. None
sglang_quantize_and_serve ....................... False
sglang_radix_cache_backend ...................... None
sglang_radix_eviction_policy .................... lru
sglang_radix_eviction_policy_config ............. None
sglang_reasoning_parser ......................... None
sglang_remote_instance_weight_loader_backend .... nccl
sglang_retraction_policy ........................ length
sglang_return_aux_hidden_state_layer_ids ........ None
sglang_return_hidden_states_mode ................ None
sglang_return_input_ids ......................... False
sglang_return_output_ids ........................ False
sglang_revision ................................. None
sglang_rl_on_policy_target ...................... None
sglang_rl_quant_profile ......................... None
sglang_router_ip ................................ None
sglang_router_port .............................. None
sglang_router_request_timeout_secs .............. 14400
sglang_sampling_backend ......................... None
sglang_sampling_defaults ........................ model
sglang_sampling_mask_max_tokens ................. 4096
sglang_schedule_conservativeness ................ 1.0
sglang_schedule_low_priority_values_first ....... False
sglang_schedule_policy .......................... fcfs
sglang_scheduler_recv_interval .................. 1
sglang_served_model_name ........................ None
sglang_server_concurrency ....................... 512
sglang_shared_experts_tp_size ................... None
sglang_shortest_prefill_aging_factor ............ 0.0
sglang_shortest_prefill_budget_doubling_chunks .. None
sglang_shortest_prefill_budget_min_ratio ........ None
sglang_sidecar .................................. None
sglang_sidecar_args ............................. None
sglang_skip_tokenizer_init ...................... False
sglang_sleep_on_idle ............................ False
sglang_soft_watchdog_timeout .................... None
sglang_spec_trace_dir ........................... None
sglang_speculative_accept_threshold_acc ......... 1.0
sglang_speculative_accept_threshold_single ...... 1.0
sglang_speculative_adaptive ..................... False
sglang_speculative_adaptive_config .............. None
sglang_speculative_algorithm .................... None
sglang_speculative_attention_mode ............... prefill
sglang_speculative_dflash_block_size ............ None
sglang_speculative_domino_candidate_pool_size ... 2048
sglang_speculative_draft_attention_backend ...... None
sglang_speculative_draft_kv_cache_dtype ......... None
sglang_speculative_draft_load_format ............ None
sglang_speculative_draft_model_path ............. None
sglang_speculative_draft_model_quantization ..... None
sglang_speculative_draft_model_revision ......... None
sglang_speculative_draft_sink_size .............. None
sglang_speculative_draft_window_size ............ None
sglang_speculative_dsa_topk_backend ............. sgl-kernel
sglang_speculative_dspark_block_size ............ None
sglang_speculative_dspark_confidence_sts_path ... None
sglang_speculative_dspark_lm_head_dtype ......... None
sglang_speculative_dspark_sps_table_path ........ None
sglang_speculative_eagle_topk ................... None
sglang_speculative_enable_w4a4_mxfp4_megamoe .... None
sglang_speculative_moe_a2a_backend .............. None
sglang_speculative_moe_runner_backend ........... None
sglang_speculative_ngram_capacity ............... 10000000
sglang_speculative_ngram_external_corpus_path ... None
sglang_speculative_ngram_external_sam_budget .... 0
sglang_speculative_ngram_match_type ............. BFS
sglang_speculative_ngram_max_bfs_breadth ........ 10
sglang_speculative_ngram_max_trie_depth ......... 18
sglang_speculative_ngram_min_bfs_breadth ........ 1
sglang_speculative_num_draft_tokens ............. None
sglang_speculative_num_steps .................... None
sglang_speculative_token_map .................... None
sglang_speculative_use_block_verification ....... False
sglang_speculative_use_rejection_sampling ....... False
sglang_ssl_ca_certs ............................. None
sglang_ssl_certfile ............................. None
sglang_ssl_keyfile .............................. None
sglang_startup_weight_load_mode ................. serial
sglang_stream_interval .......................... 1
sglang_stream_response_default_include_usage .... False
sglang_strip_thinking_cache ..................... False
sglang_swa_full_tokens_ratio .................... None
sglang_swa_prefix_tails ......................... None
sglang_tbo_token_distribution_threshold ......... 0.48
sglang_tensor_parallel_size ..................... 16
sglang_tokenizer_backend ........................ huggingface
sglang_tokenizer_metrics_allowed_custom_labels .. None
sglang_tokenizer_metrics_custom_labels_header ... x-custom-labels
sglang_tokenizer_mode ........................... auto
sglang_tokenizer_path ........................... None
sglang_tokenizer_worker_num ..................... 1
sglang_tool_call_parser ......................... None
sglang_tool_server .............................. None
sglang_torch_compile_max_bs ..................... 32
sglang_trace_modules ............................ request
sglang_triton_attention_num_kv_splits ........... 8
sglang_triton_attention_split_tile_size ......... None
sglang_trust_mm_content_hashes .................. False
sglang_trust_request_chat_template .............. False
sglang_uniboost_gamma ........................... 10.0
sglang_unified_cache_external_linker_backend .... mooncake
sglang_unified_cache_external_linker_config ..... None
sglang_uno_lora_path ............................ None
sglang_uocr_doc_page_window ..................... 1
sglang_uocr_doc_split ........................... False
sglang_uocr_max_page_tokens ..................... 0
sglang_use_ray .................................. False
sglang_uvicorn_access_log_exclude_prefixes ...... []
sglang_warmups .................................. None
sglang_watchdog_timeout ......................... 1200.0
sglang_watermark_algorithm ...................... gumbel
sglang_watermark_config ......................... None
sglang_weight_cache_mode ........................ off
sglang_weight_cache_socket ...................... None
sglang_weight_cache_timeout ..................... 1800
sglang_weight_cache_transport ................... auto
sglang_weight_loader_disable_mmap ............... False
sglang_weight_loader_drop_cache_after_load ...... False
sglang_weight_loader_prefetch_checkpoints ....... True
sglang_weight_loader_prefetch_num_threads ....... 1
sglang_weight_version ........................... default
sharp_enabled_group ............................. None
short_seq_prob .................................. 0.1
skip_eval_before_train .......................... False
skip_train ...................................... False
skipped_train_samples ........................... 0
softmax_type .................................... vanilla
spec ............................................ ['slime_plugins.models.glm5_next.model', 'get_glm5_next_model_provider']
special_tokens .................................. None
split ........................................... None
squared_relu .................................... False
start_eval_at_iter .............................. None
start_rollout_id ................................ 0
start_weight_decay .............................. 0.1
step_batch_size_schedule ........................ None
straggler_ctrlr_port ............................ 65535
straggler_minmax_count .......................... 1
stream_ckpt_dequant ............................. True
strict_fsdp_dtensor_load ........................ True
suggested_communication_unit_size ............... None
swiglu .......................................... True
swin_backbone_type .............................. tiny
symmetric_ar_type ............................... None
tb_experiment_name .............................. None
tb_project_name ................................. None
te_precision_config_file ........................ None
te_rng_tracker .................................. False
tensor_model_parallel_size ...................... 1
tensor_parallel_num_weight_shards ............... 1
tensorboard_dir ................................. None
tensorboard_log_interval ........................ 1
tensorboard_queue_size .......................... 1000
test_data_path .................................. None
test_mode ....................................... False
tiktoken_num_special_tokens ..................... 1000
tiktoken_pattern ................................ None
timing_log_level ................................ 0
timing_log_option ............................... minmax
tis_clip ........................................ 2.0
tis_clip_low .................................... 0.0
titles_data_path ................................ None
tokenizer_hf_no_include_special_tokens .......... False
tokenizer_hf_no_use_fast ........................ False
tokenizer_model ................................. /mnt/weight/GLM-5.3-Flash-BF16
tokenizer_sentencepiece_legacy .................. False
tokenizer_type .................................. HuggingFaceTokenizer
tool_key ........................................ tools
torch_fsdp2_reshard_after_forward ............... True
tp_comm_bootstrap_backend ....................... nccl
tp_comm_bulk_dgrad .............................. True
tp_comm_bulk_wgrad .............................. True
tp_comm_overlap ................................. False
tp_comm_overlap_ag .............................. True
tp_comm_overlap_cfg ............................. None
tp_comm_overlap_rs .............................. True
tp_comm_overlap_rs_dgrad ........................ False
tp_comm_split_ag ................................ True
tp_comm_split_rs ................................ True
train_backend ................................... megatron
train_data_path ................................. None
train_env_vars .................................. {'BASH_ENV': '/dev/null', 'HCCL_OP_EXPANSION_MODE': 'AI_CPU', 'GLM53_CONV_BACKEND': 'ascendc', 'GLM53_MHC_BACKEND': 'ascendc', 'GLM53_KPOOL_BACKEND': 'ascendc', 'GLM53_SWIGLU_BACKEND': 'ascendc', 'GLM53_MOE_DISPATCH_CHUNK_SIZE': '512', 'GLM53_EXPERT_TOKEN_CHUNK_SIZE': '1024', 'GLM53_KDA_SEQUENCE_MODE': 'packed', 'TASK_QUEUE_ENABLE': '0', 'HCCL_HOST_SOCKET_PORT_RANGE': '9200-9299', 'HCCL_NPU_SOCKET_PORT_RANGE': '9300-9399', 'GLM53_KDA_FWD_HEAD_CHUNK_SIZE': '1', 'GLM53_COMPARISON_OWNER': 'rl5_1203_topo_222826-native', 'GLM53_KDA_BWD_HEAD_CHUNK_SIZE': '64', 'GLM53_R3_DIRECT_WORKERS': '1'}
train_iters ..................................... None
train_samples ................................... None
train_sync_interval ............................. None
transformer_impl ................................ transformer_engine
transformer_pipeline_model_parallel_size ........ 4
trust_remote_code ............................... True
untie_embeddings_and_output_weights ............. True
update_weight_buffer_size ....................... 268435456
update_weight_delta_checksum .................... xxh3-128
update_weight_delta_encoding .................... xor
update_weight_disk_dir .......................... None
update_weight_disk_keep_files ................... False
update_weight_local_checkpoint_dir .............. None
update_weight_mode .............................. full
update_weight_transport ......................... nccl
use_checkpoint_args ............................. False
use_checkpoint_opt_param_scheduler .............. False
use_cpu_initialization .......................... None
use_critic ...................................... False
use_dist_ckpt ................................... True
use_dist_ckpt_deprecated ........................ False
use_distributed_optimizer ....................... True
use_distributed_post ............................ False
use_dynamic_batch_size .......................... True
use_fault_tolerance ............................. False
use_flash_attn .................................. False
use_fused_weighted_squared_relu ................. False
use_gated_attention ............................. False
use_gloo_process_groups ......................... True
use_grouped_gemm_for_dense_mlp .................. False
use_grouped_gemm_for_shared_expert .............. False
use_kitchen_attention ........................... False
use_kl_loss ..................................... False
use_layer_wise_distributed_optimizer ............ False
use_layer_wise_param_layout ..................... True
use_legacy_static_engine ........................ False
use_mamba_mem_eff_path .......................... True
use_megatron_fsdp ............................... False
use_mp_args_from_checkpoint_args ................ False
use_mup ......................................... False
use_one_sent_docs ............................... False
use_opd ......................................... False
use_opsm ........................................ False
use_persistent_ckpt_worker ...................... True
use_precision_aware_optimizer ................... True
use_pytorch_profiler ............................ False
use_ring_exchange_p2p ........................... False
use_rollout_entropy ............................. False
use_rollout_logprobs ............................ False
use_rollout_routing_replay ...................... True
use_rope_scaling ................................ False
use_rotary_position_embeddings .................. False
use_routing_replay .............................. True
use_score_centering ............................. False
use_sharp ....................................... False
use_stateless_adam .............................. False
use_te_activation_func .......................... False
use_tensorboard ................................. False
use_tis ......................................... False
use_tokenizer_model_from_checkpoint_args ........ True
use_torch_fsdp2 ................................. False
use_torch_optimizer_for_cpu_offload ............. False
use_tp_pp_dp_mapping ............................ False
use_transformer_engine_op_fuser ................. False
use_unbiased_kl ................................. False
use_wandb ....................................... False
v_head_dim ...................................... 128
valid_data_path ................................. None
validation_set_names ............................ None
value_clip ...................................... 0.2
variable_seq_lengths ............................ False
verify_integrity ................................ False
virtual_pipeline_model_parallel_size ............ None
vision_backbone_type ............................ vit
vision_pretraining .............................. False
vision_pretraining_type ......................... classify
vocab_extra_ids ................................. 0
vocab_file ...................................... None
vocab_size ...................................... 154880
wandb_always_use_train_step ..................... False
wandb_dir ....................................... None
wandb_entity .................................... None
wandb_exp_name .................................. None
wandb_group ..................................... None
wandb_host ...................................... None
wandb_key ....................................... None
wandb_mode ...................................... None
wandb_project ................................... None
wandb_random_suffix ............................. True
wandb_run_id .................................... None
wandb_save_dir .................................. None
wandb_team ...................................... None
weight_decay .................................... 0.1
weight_decay_incr_style ......................... constant
wgrad_deferral_limit ............................ 0
window_attn_skip_freq ........................... None
window_size ..................................... None
worker_urls ..................................... []
world_size ...................................... 64
yaml_cfg ........................................ None
yarn_beta_fast .................................. None
yarn_beta_slow .................................. None
yarn_correction_range_round_to_int .............. None
yarn_original_max_position_embeddings ........... None
```

</details>

<details><summary>native-args.txt</summary>

```text
account_for_embedding_in_pipeline_split ......... False
  account_for_loss_in_pipeline_split .............. False
  accumulate_allreduce_grads_in_fp32 .............. True
  activation_func_clamp_value ..................... None
  activation_offload_fraction ..................... 1.0
  actor_num_gpus_per_node ......................... 8
  actor_num_nodes ................................. 8
  adam_beta1 ...................................... 0.9
  adam_beta2 ...................................... 0.98
  adam_eps ........................................ 1e-08
  add_bias_linear ................................. False
  add_position_embedding .......................... True
  add_qkv_bias .................................... False
  adlr_autoresume ................................. False
  adlr_autoresume_interval ........................ 1000
  advantage_estimator ............................. grpo
  align_grad_reduce ............................... True
  align_param_gather .............................. False
  allgather_cp .................................... False
  allow_ambiguous_pad_tokens ...................... False
  app_tag_run_name ................................ None
  app_tag_run_version ............................. 0.0.0
  apply_chat_template ............................. True
  apply_chat_template_kwargs ...................... {}
  apply_query_key_layer_scaling ................... False
  apply_residual_connection_post_layernorm ........ False
  apply_rope_fusion ............................... False
  apply_wd_to_qk_layernorm ........................ False
  async_ckpt_cpu_priority ......................... 10
  async_ckpt_io_priority .......................... 3
  async_ckpt_use_cpu_shm .......................... False
  async_save ...................................... False
  async_strategy .................................. mcore
  attention_backend ............................... AttnBackend.auto
  attention_dropout ............................... 0.0
  attention_output_gate ........................... False
  attention_softmax_in_fp32 ....................... True
  auto_detect_ckpt_format ......................... False
  balance_by_flops ................................ False
  balance_data .................................... False
  barrier_with_L1_time ............................ True
  batch_invariant_mode ............................ False
  bert_binary_head ................................ True
  bert_embedder_type .............................. megatron
  bert_load ....................................... None
  bf16 ............................................ True
  bias_dropout_fusion ............................. True
  bias_gelu_fusion ................................ False
  bias_swiglu_fusion .............................. True
  biencoder_projection_dim ........................ 0
  biencoder_shared_query_context_model ............ False
  block_data_path ................................. None
  buffer_filter_path .............................. None
  buffer_sort_by_staleness ........................ False
  cache_mla_latents ............................... False
  calc_ft_timeouts ................................ False
  calculate_per_token_loss ........................ False
  chat_template ................................... None
  check_for_large_grads ........................... False
  check_for_nan_in_loss_and_grad .................. True
  check_for_spiky_loss ............................ False
  check_weight_hash_across_dp_replicas_interval ... None
  check_weight_update_equal ....................... False
  ci_disable_kl_checker ........................... False
  ci_load_grad_norm ............................... None
  ci_save_grad_norm ............................... None
  ci_test ......................................... False
  ci_train_rollout_logprob_abs_diff_threshold ..... 0.1
  ckpt_assume_constant_structure .................. True
  ckpt_convert_format ............................. None
  ckpt_convert_save ............................... None
  ckpt_convert_update_legacy_dist_opt_format ...... False
  ckpt_format ..................................... torch_dist
  ckpt_fully_parallel_load ........................ True
  ckpt_fully_parallel_load_exchange_algo .......... broadcast
  ckpt_fully_parallel_load_process_group .......... dp
  ckpt_fully_parallel_save ........................ True
  ckpt_fully_parallel_save_deprecated ............. False
  ckpt_fully_parallel_save_process_group .......... dp
  ckpt_load_validate_sharding_integrity ........... True
  ckpt_step ....................................... None
  classes_fraction ................................ 1.0
  clip_grad ....................................... 1.0
  clone_scatter_output_in_embedding ............... True
  colocate ........................................ True
  compute_advantages_and_returns .................. True
  config_logger_dir ............................... 
  consumed_train_samples .......................... 0
  consumed_valid_samples .......................... 0
  context_parallel_size ........................... 1
  cp_comm_type .................................... ['p2p']
  cpu_offloading_num_layers ....................... 0
  cpu_offloading_retain_pinned_cpu_buffers ........ False
  create_all_gather_group ......................... False
  create_attention_mask_in_dataloader ............. True
  critic_num_gpus_per_node ........................ 8
  critic_num_nodes ................................ 8
  cross_entropy_fusion_impl ....................... native
  cross_entropy_loss_fusion ....................... False
  cuda_graph_impl ................................. none
  cuda_graph_modules .............................. []
  cuda_graph_warmup_steps ......................... 3
  custom_advantage_function_path .................. None
  custom_config_path .............................. None
  custom_convert_samples_to_train_data_path ....... None
  custom_eval_rollout_log_function_path ........... None
  custom_generate_function_path ................... None
  custom_loss_function_path ....................... None
  custom_megatron_before_log_prob_hook_path ....... None
  custom_megatron_before_train_step_hook_path ..... None
  custom_megatron_init_path ....................... None
  custom_model_provider_path ...................... None
  custom_pg_loss_reducer_function_path ............ None
  custom_reward_post_process_path ................. None
  custom_rm_path .................................. None
  custom_rollout_log_function_path ................ None
  custom_tis_function_path ........................ None
  custom_update_weight_post_write_path ............ None
  data_args_path .................................. None
  data_cache_path ................................. None
  data_pad_size_multiplier ........................ 128
  data_parallel_random_init ....................... False
  data_parallel_sharding_strategy ................. optim_grads_params
  data_parallel_size .............................. 16
  data_path ....................................... None
  data_per_class_fraction ......................... 1.0
  data_sharding ................................... True
  data_source_path ................................ slime.data.data_source.RolloutDataSourceWithBuffer
  dataloader_defer_npy_index_mmap ................. False
  dataloader_fast_cache_load ...................... False
  dataloader_inter_document_masking ............... False
  dataloader_type ................................. single
  ddp_average_in_collective ....................... False
  ddp_bucket_size ................................. None
  ddp_num_buckets ................................. None
  ddp_pad_buckets_for_high_nccl_busbw ............. False
  ddp_reduce_scatter_with_fp32_accumulation ....... False
  debug_rollout_only .............................. False
  debug_train_only ................................ False
  decode_only_cuda_graphs ......................... False
  decoder_first_pipeline_num_layers ............... 12
  decoder_last_pipeline_num_layers ................ 11
  decoder_num_layers .............................. None
  decoder_seq_length .............................. None
  decoupled_lr .................................... None
  decoupled_min_lr ................................ None
  decrease_batch_size_if_needed ................... False
  defer_embedding_wgrad_compute ................... False
  delay_offload_until_cuda_graph .................. False
  delay_wgrad_compute ............................. False
  delta_offload_bytes_across_pp_ranks ............. 0
  deprecated_use_mcore_models ..................... False
  deterministic_mode .............................. False
  dino_bottleneck_size ............................ 256
  dino_freeze_last_layer .......................... 1
  dino_head_hidden_size ........................... 2048
  dino_local_crops_number ......................... 10
  dino_local_img_size ............................. 96
  dino_norm_last_layer ............................ False
  dino_teacher_temp ............................... 0.07
  dino_warmup_teacher_temp ........................ 0.04
  dino_warmup_teacher_temp_epochs ................. 30
  disable_bf16_reduced_precision_matmul ........... False
  disable_grad_buffers_cpu_backup ................. True
  disable_jit_fuser ............................... False
  disable_msc_deprecated .......................... False
  disable_param_buffers_cpu_backup ................ True
  disable_straggler_on_startup .................... False
  disable_symmetric_registration .................. False
  dist_ckpt_format_deprecated ..................... None
  dist_ckpt_optim_fully_reshardable ............... False
  dist_ckpt_save_pre_mcore_014 .................... True
  dist_ckpt_strictness ............................ assume_ok_unexpected
  dist_ckpt_workers ............................... 1
  distrib_optim_fully_reshardable_mem_efficient ... False
  distribute_saved_activations .................... False
  distributed_backend ............................. nccl
  distributed_timeout_minutes ..................... 60
  distributed_timeout_seconds_after_init .......... None
  dsa_indexer_head_dim ............................ None
  dsa_indexer_k_norm_epsilon ...................... None
  dsa_indexer_k_norm_fp32 ......................... False
  dsa_indexer_loss_coeff .......................... None
  dsa_indexer_n_heads ............................. None
  dsa_indexer_rope_interleaved .................... False
  dsa_indexer_rotate_activation ................... True
  dsa_indexer_scoring_relu ........................ True
  dsa_indexer_skip_topk_offset .................... 0
  dsa_indexer_topk ................................ None
  dsa_indexer_topk_freq ........................... 1
  dsa_indexer_use_sparse_loss ..................... False
  dsa_kernel_backend .............................. none
  dump_details .................................... None
  dump_param_to_param_group_map ................... None
  dynamic_sampling_filter_path .................... None
  embedding_init_method_std ....................... None
  embedding_path .................................. None
  empty_unused_memory_level ....................... 0
  enable_chunked_prefill .......................... False
  enable_cuda_graph ............................... False
  enable_experimental ............................. True
  enable_ft_package ............................... False
  enable_full_sharding_in_hsdp .................... False
  enable_gloo_process_groups ...................... True
  enable_msc ...................................... False
  enable_mtp_training ............................. False
  enable_one_logger ............................... True
  encoder_num_layers .............................. 45
  encoder_seq_length .............................. 4096
  end_weight_decay ................................ 0.1
  entropy_coef .................................... 0.0
  eod_mask_loss ................................... False
  ep_overlap_early_attn_memory_release ............ False
  eps_clip ........................................ 0.2
  eps_clip_c ...................................... None
  eps_clip_high ................................... 0.2
  error_injection_rate ............................ 0
  error_injection_type ............................ transient_error
  eval_config ..................................... None
  eval_datasets ................................... []
  eval_function_path .............................. slime.rollout.sglang_rollout.generate_rollout
  eval_global_batch_size .......................... 128
  eval_input_key .................................. None
  eval_interval ................................... None
  eval_iters ...................................... 100
  eval_label_key .................................. None
  eval_max_context_len ............................ 4096
  eval_max_prompt_len ............................. None
  eval_max_response_len ........................... None
  eval_micro_batch_size ........................... 1
  eval_min_new_tokens ............................. None
  eval_prompt_data ................................ None
  eval_reward_key ................................. None
  eval_temperature ................................ None
  eval_tool_key ................................... None
  eval_top_k ...................................... None
  eval_top_p ...................................... None
  evidence_data_path .............................. None
  exit_duration_in_mins ........................... None
  exit_interval ................................... None
  exit_on_missing_checkpoint ...................... False
  exit_signal ..................................... 15
  exit_signal_handler ............................. False
  exit_signal_handler_for_dataloader .............. False
  exit_signal_handler_for_training ................ False
  exp_avg_dtype ................................... torch.float32
  exp_avg_sq_dtype ................................ torch.float32
  experimental_attention_variant .................. None
  expert_gtp_weight_remat_size .................... 1
  expert_model_parallel_size ...................... 16
  expert_tensor_parallel_num_weight_shards ........ 1
  expert_tensor_parallel_size ..................... 1
  external_cuda_graph ............................. False
  fake_process_group .............................. False
  fault_injector_delay_start_iteration ............ None
  fault_injector_fault_delay ...................... None
  fault_injector_fault_probabilities .............. None
  fault_injector_fault_types ...................... None
  fault_injector_mtti_seconds ..................... None
  fault_injector_num_ranks ........................ None
  fault_injector_offset_seconds ................... None
  fault_injector_ranks ............................ None
  fault_injector_seed ............................. None
  fetch_trajectory_retry_times .................... -1
  ffn_hidden_size ................................. 12288
  fim_data ........................................ False
  fim_eod_token ................................... <|endoftext|>
  fim_fragment_rate ............................... None
  fim_middle_token ................................ <fim_middle>
  fim_no_prefix ................................... None
  fim_pad_token ................................... <fim_pad>
  fim_prefix_token ................................ <fim_prefix>
  fim_rate ........................................ 0.5
  fim_split_sample ................................ None
  fim_spm_rate .................................... 0.5
  fim_suffix_token ................................ <fim_suffix>
  fine_grained_activation_offloading .............. False
  fine_grained_offloading_max_inflight_offloads ... None
  finetune ........................................ True
  first_last_layers_bf16 .......................... False
  flash_attention_version ......................... None
  flash_decode .................................... False
  flight_recorder_dump_on_timeout ................. True
  flight_recorder_dump_path ....................... None
  flight_recorder_extra_dump_on_exec .............. True
  flight_recorder_include_only_active ............. True
  flight_recorder_include_stack_trace ............. False
  flight_recorder_trace_buffer_size ............... 2000
  flush_cache_interval ............................ 1
  force_fp8_ue8m0_scale ........................... False
  fp16 ............................................ False
  fp16_lm_cross_entropy ........................... False
  fp32_residual_connection ........................ False
  fp4 ............................................. None
  fp4_param_gather ................................ False
  fp4_quantizer_factory ........................... None
  fp4_recipe ...................................... nvfp4
  fp8 ............................................. None
  fp8_amax_compute_algo ........................... most_recent
  fp8_amax_history_len ............................ 1
  fp8_interval .................................... 1
  fp8_margin ...................................... 0
  fp8_output_proj ................................. False
  fp8_param_gather ................................ False
  fp8_quantizer_factory ........................... None
  fp8_recipe ...................................... delayed
  fp8_wgrad ....................................... True
  freeze_all_layers ............................... False
  freeze_indexer .................................. True
  freeze_params_name_list ......................... ['model.visual.*']
  fsdp_db_use_persist_buf_on_alloc_fail ........... False
  fsdp_double_buffer .............................. False
  fsdp_manual_registration ........................ False
  ft_num_warmup_iters ............................. 5
  full_validation ................................. False
  fully_async_group_prefetch_factor ............... 1
  fused_residual_rmsnorm .......................... False
  gamma ........................................... 1.0
  get_mismatch_metrics ............................ False
  global_batch_size ............................... 128
  glu_linear_offset ............................... 0.0
  gpu_sniff_test_interval ......................... None
  grad_reduce_in_bf16 ............................. False
  gradient_accumulation_fusion .................... True
  gradient_reduce_div_fusion ...................... True
  group_query_attention ........................... False
  group_rm ........................................ False
  grpo_clamp_eps_lower ............................ 0.01
  grpo_clamp_eps_upper ............................ 0.01
  grpo_entropy_term_weight ........................ 0.0
  grpo_filter_groups_with_same_reward ............. False
  grpo_group_size ................................. 2
  grpo_iterations ................................. 2
  grpo_kl_beta .................................... 0.001
  grpo_prompts_per_step ........................... 32
  grpo_std_normalization .......................... True
  gtp_weight_remat_size ........................... 1
  head_lr_mult .................................... 1.0
  heterogeneous_layers_config_encoded_json ........ None
  heterogeneous_layers_config_path ................ None
  hf_checkpoint ................................... /mnt/weight/GLM-5.3-Flash-BF16
  hidden_dropout .................................. 0.0
  hidden_size ..................................... 4096
  hierarchical_context_parallel_sizes ............. None
  high_priority_a2a_comm_stream ................... False
  high_priority_stream_groups ..................... []
  http_proxy ...................................... None
  hybrid_context_parallel ......................... False
  hybrid_layer_pattern ............................ None
  hybrid_override_pattern ......................... None
  hysteresis ...................................... 2
  ict_head_size ................................... None
  ict_load ........................................ None
  img_h ........................................... 224
  img_w ........................................... 224
  indexer_batch_size .............................. 128
  indexer_log_interval ............................ 1000
  inference_batch_times_seqlen_threshold .......... -1
  inference_coordinator_port ...................... None
  inference_cuda_graph_all_prefills ............... False
  inference_cuda_graph_max_tokens ................. 512
  inference_cuda_graph_scope ...................... InferenceCudaGraphScope.none
  inference_disable_ep_consensus .................. False
  inference_disable_triton_nvls_kernels ........... False
  inference_dynamic_batching ...................... False
  inference_dynamic_batching_async_sched_mode ..... legacy
  inference_dynamic_batching_block_size ........... 256
  inference_dynamic_batching_buffer_size_gb ....... 40.0
  inference_dynamic_batching_logprobs_mode ........ raw_logprobs
  inference_dynamic_batching_mamba_memory_ratio ... None
  inference_dynamic_batching_max_requests ......... None
  inference_dynamic_batching_max_tokens ........... None
  inference_dynamic_batching_num_cuda_graphs ...... 16
  inference_dynamic_batching_sampling_backend ..... torch
  inference_fuse_tp_communication ................. False
  inference_grouped_gemm_backend .................. vllm
  inference_logging_step_interval ................. 0
  inference_max_requests .......................... 8
  inference_max_seq_length ........................ 2560
  inference_moe_disable_fused_quant_kernels ....... False
  inference_moe_token_dispatcher_type ............. nvls
  inference_rng_tracker ........................... False
  inference_shards ................................ None
  inference_text_gen_server_logging ............... False
  inference_use_synchronous_zmq_collectives ....... False
  inference_wandb_logging ......................... False
  init_method_std ................................. 0.02
  init_method_xavier_uniform ...................... False
  init_model_with_meta_device ..................... False
  initial_loss_scale .............................. 4294967296
  inprocess_active_world_size ..................... 1
  inprocess_barrier_timeout ....................... 120
  inprocess_completion_timeout .................... 120
  inprocess_empty_cuda_cache ...................... False
  inprocess_granularity ........................... node
  inprocess_hard_timeout .......................... 90
  inprocess_heartbeat_interval .................... 30
  inprocess_heartbeat_timeout ..................... 60
  inprocess_last_call_wait ........................ 1
  inprocess_max_iterations ........................ None
  inprocess_monitor_process_interval .............. 1.0
  inprocess_monitor_thread_interval ............... 1.0
  inprocess_progress_watchdog_interval ............ 1.0
  inprocess_restart ............................... False
  inprocess_soft_timeout .......................... 60
  inprocess_termination_grace_time ................ 1
  input_key ....................................... problem
  is_hybrid_model ................................. False
  iter_per_epoch .................................. 1250
  iterations_to_skip .............................. []
  keep_fp8_transpose_cache ........................ False
  kitchen_attention_backend ....................... sdpa
  kl_coef ......................................... 0.0
  kl_loss_coef .................................... 0.0
  kl_loss_type .................................... k1
  kv_channels ..................................... 256
  kv_lora_rank .................................... 512
  label_key ....................................... answer
  lambd ........................................... 1.0
  langrl_env_config ............................... None
  layernorm_epsilon ............................... 1e-05
  layernorm_zero_centered_gamma ................... False
  lazy_mpu_init ................................... False
  linear_attention_freq ........................... None
  linear_conv_kernel_dim .......................... 4
  linear_key_head_dim ............................. 128
  linear_num_key_heads ............................ 16
  linear_num_value_heads .......................... 32
  linear_value_head_dim ........................... 128
  lion_beta1 ...................................... 0.95
  lion_beta2 ...................................... 0.98
  load ............................................ /mnt/weight/GLM-5.3-Flash-BF16
  load_debug_rollout_data ......................... None
  load_debug_rollout_data_subsample ............... None
  load_forge_rollout_data ......................... None
  load_main_params_from_ckpt ...................... False
  local_rank ...................................... 0
  log_correct_samples ............................. False
  log_device_memory_used .......................... False
  log_energy ...................................... False
  log_interval .................................... 100
  log_loss_scale_to_tensorboard ................... True
  log_max_attention_logit ......................... False
  log_memory_interval ............................. None
  log_memory_to_tensorboard ....................... False
  log_multi_turn .................................. False
  log_num_zeros_in_grad ........................... False
  log_params_norm ................................. False
  log_passrate .................................... False
  log_probs_chunk_size ............................ 256
  log_probs_max_tokens_per_gpu .................... 4096
  log_progress .................................... False
  log_reward_category ............................. None
  log_straggler ................................... False
  log_throughput .................................. False
  log_timers_to_tensorboard ....................... False
  log_validation_ppl_to_tensorboard ............... False
  log_world_size_to_tensorboard ................... False
  logging_level ................................... None
  logits_load_decode_threads ...................... 4
  logits_load_dir ................................. None
  logits_load_ignore_errors ....................... False
  logits_load_kd_loss_alpha ....................... 1.0
  logits_load_msc_prefetch_depth .................. 2
  logits_load_prefetch_factor ..................... 3
  logits_save_dir ................................. None
  logits_save_dtype ............................... fp16
  logits_save_top_k ............................... None
  logits_save_top_p ............................... None
  logits_save_top_p_min_k ......................... 1
  loss_mask_type .................................. qwen
  loss_scale ...................................... None
  loss_scale_window ............................... 1000
  loss_type ....................................... policy_loss
  lr .............................................. 1e-06
  lr_decay_iters .................................. None
  lr_decay_samples ................................ None
  lr_decay_style .................................. constant
  lr_warmup_fraction .............................. None
  lr_warmup_init .................................. 0.0
  lr_warmup_iters ................................. 0
  lr_warmup_samples ............................... 0
  lr_wsd_decay_iters .............................. None
  lr_wsd_decay_samples ............................ None
  lr_wsd_decay_style .............................. exponential
  main_grads_dtype ................................ torch.float32
  main_params_dtype ............................... torch.float32
  make_vocab_size_divisible_by .................... 64
  mamba_head_dim .................................. 64
  mamba_inference_conv_states_dtype ............... torch.bfloat16
  mamba_inference_ssm_states_dtype ................ torch.bfloat16
  mamba_num_groups ................................ 8
  mamba_num_heads ................................. None
  mamba_state_dim ................................. 128
  mamba_training_ssm_states_dtype ................. None
  manual_gc ....................................... False
  manual_gc_eval .................................. True
  manual_gc_interval .............................. 0
  mask_factor ..................................... 1.0
  mask_offpolicy_in_partial_rollout ............... False
  mask_prob ....................................... 0.15
  mask_type ....................................... random
  masked_softmax_fusion ........................... True
  max_position_embeddings ......................... 65536
  max_seqlen_per_dp_cp_rank ....................... None
  max_tokens_per_gpu .............................. 4096
  max_tokens_to_oom ............................... 12000
  megatron_config_path ............................ None
  megatron_deepgemm_forward_layers ................ None
  megatron_deepgemm_forward_modules ............... None
  megatron_deepgemm_moe_forward_layers ............ None
  megatron_deepgemm_moe_forward_modules ........... None
  megatron_fsdp_enable_fine_grained_param_gather .. False
  megatron_fsdp_grad_comm_dtype ................... None
  megatron_fsdp_main_grads_dtype .................. None
  megatron_fsdp_main_params_dtype ................. torch.float32
  megatron_fsdp_max_pool_double_buffer ............ False
  memory_recorder ................................. torch
  memory_snapshot_dir ............................. .
  memory_snapshot_num_steps ....................... None
  memory_snapshot_path ............................ snapshot.pickle
  merge_file ...................................... None
  metadata_key .................................... metadata
  metadata_path ................................... None
  micro_batch_size ................................ 1
  microbatch_group_size_per_vp_stage .............. None
  mid_level_dataset_surplus ....................... 0.005
  min_batch_collection_ratio ...................... 1
  min_loss_scale .................................. 1.0
  min_lr .......................................... 0.0
  min_offloaded_tensor_size ....................... 1048576
  mla_down_proj_fusion ............................ False
  mlp_chunks_for_prefill .......................... 1
  mlp_chunks_for_training ......................... 1
  mmap_bin_files .................................. True
  mock_data ....................................... False
  model_name ...................................... glm5_next
  moe_apply_probs_on_input ........................ False
  moe_aux_loss_coeff .............................. 0.0
  moe_deepep_num_sms .............................. None
  moe_enable_deepep ............................... False
  moe_enable_routing_replay ....................... False
  moe_expert_capacity_factor ...................... None
  moe_expert_rank_capacity_factor ................. None
  moe_ffn_hidden_size ............................. 2048
  moe_flex_dispatcher_backend ..................... deepep
  moe_flex_dispatcher_num_sms ..................... None
  moe_grouped_gemm ................................ True
  moe_hybridep_num_blocks_permute ................. None
  moe_hybridep_num_blocks_unpermute ............... None
  moe_hybridep_num_sms ............................ None
  moe_hybridep_num_sms_preprocessing .............. 108
  moe_hybridep_pad_uneven_dispatch_inputs ......... False
  moe_input_jitter_eps ............................ None
  moe_latent_size ................................. None
  moe_layer_freq .................................. [0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]
  moe_layer_recompute ............................. False
  moe_mlp_glu_interleave_size ..................... None
  moe_ncclep_static_shape ......................... False
  moe_ncclep_zero_copy ............................ False
  moe_pad_expert_input_to_capacity ................ False
  moe_pad_experts_for_cuda_graph_inference ........ False
  moe_paged_stash ................................. False
  moe_paged_stash_buffer_size_factor_cpu .......... 0.0
  moe_paged_stash_buffer_size_factor_cuda ......... 1.1
  moe_paged_stash_page_size ....................... 64
  moe_per_layer_logging ........................... False
  moe_permute_fusion .............................. True
  moe_permute_fusion_into_hybridep ................ False
  moe_router_bias_update_rate ..................... 0.0
  moe_router_dtype ................................ fp32
  moe_router_enable_expert_bias ................... True
  moe_router_force_biased ......................... None
  moe_router_force_load_balancing ................. False
  moe_router_fusion ............................... False
  moe_router_group_topk ........................... None
  moe_router_load_balancing_type .................. seq_aux_loss
  moe_router_num_groups ........................... None
  moe_router_padding_for_fp8 ...................... False
  moe_router_padding_for_quantization ............. False
  moe_router_pre_softmax .......................... True
  moe_router_quantile_balancing_ema ............... 0.0
  moe_router_score_function ....................... sigmoid
  moe_router_topk ................................. 8
  moe_router_topk_scaling_factor .................. 2.5
  moe_routing_trace_capture_hidden_states ......... False
  moe_routing_trace_capture_logits ................ False
  moe_routing_trace_dump_weights .................. False
  moe_routing_trace_max_training_iters ............ None
  moe_routing_trace_path .......................... None
  moe_shared_expert_gate .......................... False
  moe_shared_expert_glu_interleave_size ........... None
  moe_shared_expert_intermediate_size ............. 2048
  moe_shared_expert_overlap ....................... False
  moe_single_grouped_bias ......................... False
  moe_single_grouped_weight ....................... False
  moe_token_dispatcher_type ....................... alltoall
  moe_token_drop_policy ........................... probs
  moe_upcycling_granularity ....................... 1
  moe_use_upcycling ............................... False
  moe_z_loss_coeff ................................ None
  mrope_section ................................... None
  mscale .......................................... 1.0
  mscale_all_dim .................................. 0.0
  mtp_detach_heads ................................ True
  mtp_hybrid_override_pattern ..................... None
  mtp_loss_scaling_factor ......................... 0.2
  mtp_num_layers .................................. None
  mtp_standalone .................................. False
  mtp_use_repeated_layer .......................... False
  multi_latent_attention .......................... False
  multimodal_keys ................................. {'image': 'images'}
  multiple_validation_sets ........................ False
  muon_coefficient_type ........................... quintic
  muon_extra_scale_factor ......................... 1.0
  muon_fp32_matmul_prec ........................... medium
  muon_momentum ................................... 0.9
  muon_nesterov ................................... False
  muon_num_ns_steps ............................... 5
  muon_scalar_optimizer ........................... adam
  muon_scale_mode ................................. spectral
  muon_split_qkv .................................. True
  muon_tp_mode .................................... blockwise
  mup_attn_scale_power ............................ 1.0
  mup_base_head_dim ............................... None
  mup_base_hidden_size ............................ None
  mup_embedding_mult .............................. 1.0
  mup_output_mult ................................. 1.0
  mup_width_mult .................................. 1.0
  n_samples_per_eval_prompt ....................... 1
  n_samples_per_prompt ............................ 8
  nccl_all_reduce_for_prefill ..................... False
  nccl_communicator_config_path ................... None
  nccl_ub ......................................... False
  no_load_optim ................................... True
  no_load_rng ..................................... True
  no_persist_layer_norm ........................... False
  no_rope_freq .................................... None
  no_save_optim ................................... True
  no_save_rng ..................................... None
  no_weight_decay_cond_type ....................... None
  non_persistent_ckpt_type ........................ None
  non_persistent_global_ckpt_dir .................. None
  non_persistent_local_ckpt_algo .................. fully_parallel
  non_persistent_local_ckpt_dir ................... None
  non_persistent_save_interval .................... None
  normalization ................................... RMSNorm
  normalize_advantages ............................ False
  npu_datadump .................................... False
  npu_deterministic ............................... False
  null_tokenizer_eod_id ........................... None
  null_tokenizer_pad_id ........................... -1
  num_attention_heads ............................. 64
  num_channels .................................... 3
  num_classes ..................................... 1000
  num_critic_only_steps ........................... 0
  num_dataset_builder_threads ..................... 1
  num_distributed_optimizer_instances ............. 1
  num_epoch ....................................... None
  num_experts ..................................... 288
  num_gpus_per_node ............................... 8
  num_layers ...................................... 45
  num_layers_at_end_in_bf16 ....................... 1
  num_layers_at_start_in_bf16 ..................... 1
  num_layers_per_virtual_pipeline_stage ........... None
  num_query_groups ................................ 64
  num_rollout ..................................... 5
  num_speculative_tokens .......................... 0
  num_steps_per_rollout ........................... 1
  num_virtual_stages_per_pipeline_rank ............ None
  num_workers ..................................... 2
  nvtx_ranges ..................................... False
  object_storage_cache_path ....................... None
  offload_modules ................................. []
  offload_rollout ................................. True
  offload_train ................................... True
  offset_sampling_seed_by_dp_rank ................. True
  one_logger_async ................................ False
  one_logger_project .............................. megatron-lm
  one_logger_run_name ............................. None
  only_train_params_name_list ..................... None
  onnx_safe ....................................... None
  opd_kl_coef ..................................... 1.0
  opd_teacher_ckpt_step ........................... None
  opd_teacher_load ................................ None
  opd_type ........................................ None
  openai_gelu ..................................... False
  opsm_delta ...................................... 0.0001
  optimizer ....................................... adam
  optimizer_cpu_offload ........................... True
  optimizer_cuda_graph ............................ False
  optimizer_offload_fraction ...................... 1.0
  outer_dp_sharding_strategy ...................... no_shard
  output_bert_embeddings .......................... False
  over_sampling_batch_size ........................ 16
  overlap_cpu_optimizer_d2h_h2d ................... True
  overlap_dispatch_backward_with_experts_wgrad .... False
  overlap_grad_reduce ............................. False
  overlap_moe_expert_parallel_comm ................ False
  overlap_p2p_comm ................................ False
  overlap_p2p_comm_warmup_flush ................... False
  overlap_param_gather ............................ False
  overlap_param_gather_with_optimizer_step ........ False
  override_ckpt_iteration ......................... None
  override_opt_param_scheduler .................... False
  pad_vocab_size .................................. True
  padded_vocab_size ............................... 154880
  params_dtype .................................... torch.bfloat16
  partial_rollout ................................. False
  patch_dim ....................................... 16
  per_dataset_sequences_path ...................... None
  per_split_data_args_path ........................ None
  perform_initialization .......................... True
  perform_rl_step ................................. False
  pg_loss_type .................................... reinforce
  phase_transition_iterations ..................... None
  pin_cpu_grads ................................... False
  pin_cpu_params .................................. False
  pipeline_model_parallel_comm_backend ............ None
  pipeline_model_parallel_layout .................. None
  pipeline_model_parallel_size .................... 4
  position_embedding_type ......................... none
  post_mlp_layernorm .............................. False
  post_self_attn_layernorm ........................ False
  prefill_num_servers ............................. None
  pretrained_checkpoint ........................... None
  profile ......................................... False
  profile_level ................................... level0
  profile_ranks ................................... []
  profile_record_shapes ........................... False
  profile_save_path ............................... ./profile_dir
  profile_step_end ................................ 12
  profile_step_start .............................. 10
  profile_with_cpu ................................ False
  profile_with_memory ............................. False
  profile_with_stack .............................. False
  prompt_data ..................................... /mnt/share/l00804615/datasets/geo3k_imgurl/train.jsonl
  pytorch_profiler_collect_callstack .............. False
  pytorch_profiler_collect_chakra ................. False
  pytorch_profiler_collect_shapes ................. False
  q_lora_rank ..................................... 1536
  qk_clip ......................................... False
  qk_clip_alpha ................................... 0.5
  qk_clip_threshold ............................... 100
  qk_head_dim ..................................... 128
  qk_l2_norm ...................................... False
  qk_layernorm .................................... False
  qk_pos_emb_head_dim ............................. 64
  query_in_block_prob ............................. 0.1
  quick_geglu ..................................... False
  qwen_gdn_backend ................................ fla
  qwen_gdn_implementation ......................... replicated
  rampup_batch_size ............................... None
  rank ............................................ 0
  recompute_granularity ........................... full
  recompute_loss_function ......................... False
  recompute_method ................................ uniform
  recompute_modules ............................... None
  recompute_num_layers ............................ 1
  record_memory_history ........................... False
  record_shapes ................................... False
  ref_ckpt_step ................................... None
  ref_load ........................................ None
  ref_update_interval ............................. None
  refit_method .................................... gloo
  relative_attention_max_distance ................. 128
  relative_attention_num_buckets .................. 32
  release_train ................................... False
  replication ..................................... False
  replication_factor .............................. 2
  replication_jump ................................ None
  rerun_mode ...................................... validate_results
  reset_attention_mask ............................ False
  reset_optimizer_states .......................... False
  reset_position_ids .............................. False
  result_rejected_tracker_filename ................ None
  retriever_report_topk_accuracies ................ []
  retriever_score_scaling ......................... False
  reuse_grad_buf_for_mxfp8_param_ag ............... False
  reward_key ...................................... None
  rewards_normalization ........................... True
  rl_consumption_granularity ...................... B
  rl_default_temperature .......................... 1.0
  rl_default_top_k ................................ -1
  rl_default_top_p ................................ 0
  rl_generation_lag ............................... 0
  rl_importance_sampling_truncation_coef .......... None
  rl_inference_expert_model_parallel_size ......... None
  rl_inference_expert_tensor_model_parallel_size .. None
  rl_inference_logprobs_is_correction ............. False
  rl_inference_model_unified_memory_level ......... 0
  rl_inference_parsers ............................ []
  rl_inference_pipeline_model_parallel_size ....... None
  rl_inference_tensor_model_parallel_size ......... None
  rl_kv_cache_management_mode ..................... persist
  rl_offload_inference_model_weights_when_idle .... False
  rl_offload_optimizer_during_inference ........... False
  rl_partial_rollouts ............................. False
  rl_persist_cuda_graphs .......................... False
  rl_profile ...................................... False
  rl_profile_dir .................................. None
  rl_prompts_per_eval ............................. 32
  rl_sequence_packing_algo ........................ fifo
  rl_sequence_packing_max_sequences_per_bin ....... 50
  rl_skip_bos_token ............................... False
  rl_submission_granularity ....................... B
  rl_training_cuda_graphs ......................... False
  rl_use_sequence_packing ......................... False
  rl_verify_model_weights_swap .................... False
  rm_type ......................................... deepscaler
  rm_url .......................................... None
  rollout_all_samples_process_path ................ None
  rollout_batch_size .............................. 16
  rollout_buffer_url .............................. None
  rollout_cleanup_timeout ......................... 60.0
  rollout_data_dir ................................ None
  rollout_data_postprocess_path ................... None
  rollout_data_transport .......................... object-store
  rollout_external ................................ False
  rollout_external_engine_addrs ................... None
  rollout_function_path ........................... slime.rollout.sglang_rollout.generate_rollout
  rollout_health_check_first_wait ................. 600.0
  rollout_health_check_interval ................... 600.0
  rollout_health_check_timeout .................... 600.0
  rollout_io_concurrency .......................... 4
  rollout_max_context_len ......................... 4096
  rollout_max_prompt_len .......................... 2048
  rollout_max_response_len ........................ 2048
  rollout_num_gpus ................................ 64
  rollout_num_gpus_per_engine ..................... 16
  rollout_queue_lease_seconds ..................... 300
  rollout_queue_online_gc ......................... False
  rollout_queue_run_id ............................ rollout
  rollout_queue_segment_mib ....................... None
  rollout_sample_filter_path ...................... None
  rollout_sample_hook_path ........................ []
  rollout_seed .................................... 42
  rollout_session_id .............................. 3a0da0e455034ddb95107c9f26cc5239
  rollout_shuffle ................................. False
  rollout_skip_special_tokens ..................... False
  rollout_stop .................................... None
  rollout_stop_token_ids .......................... None
  rollout_storage_declaration ..................... None
  rollout_storage_profile ......................... local
  rollout_task_type ............................... math
  rollout_temperature ............................. 1.0
  rollout_top_k ................................... -1
  rollout_top_p ................................... 1.0
  rope_scaling_factor ............................. 8.0
  rope_type ....................................... rope
  rotary_base ..................................... 800000
  rotary_interleaved .............................. False
  rotary_percent .................................. 1.0
  rotary_scaling_factor ........................... 1.0
  rotary_seq_len_interpolation_factor ............. None
  router_assignment_mode .......................... random
  router_backend .................................. sglang
  router_balance_abs_threshold .................... 10
  router_balance_rel_threshold .................... 1.2
  router_bucket_adjust_interval_secs .............. 5
  router_ca_cert_paths ............................ []
  router_cache_threshold .......................... 0.3
  router_cb_failure_threshold ..................... 10
  router_cb_success_threshold ..................... 3
  router_cb_timeout_duration_secs ................. 60
  router_cb_window_duration_secs .................. 120
  router_chat_template ............................ None
  router_client_cert_path ......................... None
  router_client_key_path .......................... None
  router_control_plane_audit_enabled .............. False
  router_cors_allowed_origins ..................... []
  router_decode ................................... None
  router_decode_policy ............................ None
  router_decode_selector .......................... {}
  router_disable_circuit_breaker .................. False
  router_disable_health_check ..................... False
  router_disable_retries .......................... False
  router_dp_aware ................................. False
  router_enable_igw ............................... False
  router_enable_trace ............................. False
  router_eviction_interval_secs ................... 60
  router_health_check_endpoint .................... /health
  router_health_check_interval_secs ............... 60
  router_health_check_timeout_secs ................ 5
  router_health_failure_threshold ................. 3
  router_health_success_threshold ................. 2
  router_history_backend .......................... memory
  router_json_log ................................. False
  router_jwt_audience ............................. None
  router_jwt_issuer ............................... None
  router_jwt_jwks_uri ............................. None
  router_jwt_role_mapping ......................... []
  router_log_dir .................................. None
  router_log_level ................................ warn
  router_max_concurrent_requests .................. -1
  router_max_idle_secs ............................ 14400
  router_max_payload_size ......................... 536870912
  router_max_tree_size ............................ 67108864
  router_mcp_config_path .......................... None
  router_mini_lb .................................. False
  router_model_path ............................... None
  router_oracle_connect_descriptor ................ None
  router_oracle_pool_max .......................... 16
  router_oracle_pool_min .......................... 1
  router_oracle_pool_timeout_secs ................. 30
  router_oracle_tns_alias ......................... None
  router_oracle_username .......................... None
  router_oracle_wallet_path ....................... None
  router_otlp_traces_endpoint ..................... localhost:4317
  router_pd_disaggregation ........................ False
  router_policy ................................... round_robin
  router_postgres_db_url .......................... None
  router_postgres_pool_max ........................ 16
  router_prefill .................................. None
  router_prefill_policy ........................... None
  router_prefill_selector ......................... {}
  router_prometheus_duration_buckets .............. None
  router_prometheus_host .......................... 0.0.0.0
  router_prometheus_port .......................... 29000
  router_queue_size ............................... 100
  router_queue_timeout_secs ....................... 60
  router_rate_limit_tokens_per_second ............. None
  router_reasoning_parser ......................... None
  router_redis_pool_max ........................... 16
  router_redis_retention_days ..................... 30
  router_redis_url ................................ None
  router_request_id_headers ....................... None
  router_request_timeout_secs ..................... 1800
  router_retry_backoff_multiplier ................. 1.5
  router_retry_initial_backoff_ms ................. 50
  router_retry_jitter_factor ...................... 0.2
  router_retry_max_backoff_ms ..................... 30000
  router_retry_max_retries ........................ 5
  router_selector ................................. {}
  router_service_discovery ........................ False
  router_service_discovery_namespace .............. None
  router_service_discovery_port ................... 80
  router_shutdown_grace_period_secs ............... 180
  router_test_external_dp_routing ................. False
  router_tls_cert_path ............................ None
  router_tls_key_path ............................. None
  router_tokenizer_cache_enable_l0 ................ False
  router_tokenizer_cache_enable_l1 ................ False
  router_tokenizer_cache_l0_max_entries ........... 10000
  router_tokenizer_cache_l1_max_memory ............ 52428800
  router_tokenizer_path ........................... None
  router_tool_call_parser ......................... None
  router_worker_startup_check_interval ............ 30
  router_worker_startup_timeout_secs .............. 1800
  routing_replay_prefetch_microbatches ............ 1
  run_workload_inspector_server ................... False
  sample_rate ..................................... 1.0
  save ............................................ None
  save_activations_interval ....................... None
  save_debug_rollout_data ......................... None
  save_debug_train_data ........................... None
  save_dgrads_interval ............................ None
  save_hf ......................................... None
  save_interval ................................... None
  save_params_interval ............................ None
  save_retain_interval ............................ None
  save_tokens_per_expert_interval ................. None
  save_wgrads_interval ............................ None
  score_centering_top_k ........................... 128
  seed ............................................ 522
  seq_length ...................................... 4096
  sequence_parallel ............................... False
  sft ............................................. False
  sft_tokenizer_prompt_format ..................... nemotron-h-aligned
  sgd_momentum .................................... 0.9
  sglang_abort_on_priority_when_disabled .......... False
  sglang_allow_auto_truncate ...................... False
  sglang_allow_local_media_files .................. True
  sglang_allowed_media_domains .................... []
  sglang_asr_max_buffer_seconds ................... 60
  sglang_asr_max_concurrent_sessions .............. 32
  sglang_attention_backend ........................ ascend
  sglang_attn_cp_size ............................. 1
  sglang_attn_dp_size ............................. 16
  sglang_batch_notify_size ........................ 16
  sglang_bf16_gemm_backend ........................ auto
  sglang_boundary_reduction ....................... auto
  sglang_bucket_e2e_request_latency ............... None
  sglang_bucket_inter_token_latency ............... None
  sglang_bucket_time_to_first_token ............... None
  sglang_c128_page_size ........................... 16
  sglang_chat_template ............................ None
  sglang_chunked_prefill_size ..................... 8192
  sglang_completion_template ...................... None
  sglang_config ................................... None
  sglang_constrained_json_disable_any_whitespace .. False
  sglang_constrained_json_max_whitespace_cnt ...... None
  sglang_constrained_json_whitespace_pattern ...... None
  sglang_context_length ........................... 4096
  sglang_cp_kv_layout ............................. None
  sglang_cp_strategy .............................. None
  sglang_cpu_offload_gb ........................... 0
  sglang_crash_dump_folder ........................ None
  sglang_cuda_graph_backend_decode ................ None
  sglang_cuda_graph_backend_prefill ............... None
  sglang_cuda_graph_bs_decode ..................... [1, 2, 4, 8, 16, 24, 32, 64]
  sglang_cuda_graph_bs_prefill .................... None
  sglang_cuda_graph_config ........................ None
  sglang_cuda_graph_max_bs_decode ................. None
  sglang_cuda_graph_max_bs_prefill ................ None
  sglang_cuda_graph_max_seq_len_prefill ........... None
  sglang_cuda_graph_persistence ................... None
  sglang_cuda_graph_persistence_config ............ None
  sglang_cuda_graph_prefill_max_context ........... None
  sglang_custom_weight_loader ..................... None
  sglang_dcp_comm_backend ......................... None
  sglang_dcp_replicate_q_proj ..................... None
  sglang_dcp_size ................................. 1
  sglang_debug_cuda_graph ......................... False
  sglang_debug_tensor_dump_input_file ............. None
  sglang_debug_tensor_dump_layers ................. None
  sglang_debug_tensor_dump_output_folder .......... None
  sglang_decode_attention_backend ................. None
  sglang_decode_log_interval ...................... 40
  sglang_decoupled_spec_bind_endpoint ............. None
  sglang_decoupled_spec_connect_endpoints ......... None
  sglang_decoupled_spec_rank ...................... None
  sglang_decoupled_spec_role ...................... null
  sglang_decrypted_config_file .................... None
  sglang_decrypted_draft_config_file .............. None
  sglang_deepep_config ............................ None
  sglang_deepep_dispatcher_output_dtype ........... auto
  sglang_deepep_mode .............................. auto
  sglang_deepep_v2_mode ........................... direct
  sglang_default_chat_template_kwargs ............. None
  sglang_default_priority_value ................... None
  sglang_delete_ckpt_after_loading ................ False
  sglang_detokenizer_worker_num ................... 1
  sglang_device ................................... npu
  sglang_disable_attn_tp_gather ................... False
  sglang_disable_chunked_prefix_cache ............. False
  sglang_disable_cuda_graph_padding ............... False
  sglang_disable_custom_all_reduce ................ False
  sglang_disable_decode_cuda_graph ................ False
  sglang_disable_flashinfer_autotune .............. False
  sglang_disable_hybrid_swa_memory ................ False
  sglang_disable_multimodal ....................... False
  sglang_disable_normalize_embedding .............. False
  sglang_disable_overlap_schedule ................. True
  sglang_disable_prefill_cuda_graph ............... True
  sglang_disable_priority_preemption .............. False
  sglang_disable_radix_cache ...................... False
  sglang_disable_shared_experts_fusion ............ True
  sglang_disable_tokenizer_batch_decode ........... False
  sglang_disaggregation_bootstrap_port ............ 8998
  sglang_disaggregation_decode_allocation_policy .. early
  sglang_disaggregation_decode_extra_slots ........ None
  sglang_disaggregation_decode_polling_interval ... 1
  sglang_disaggregation_decode_retraction_backup .. None
  sglang_disaggregation_enable_kv_checksum ........ False
  sglang_disaggregation_ib_device ................. None
  sglang_disaggregation_max_top_logprobs_num ...... 128
  sglang_disaggregation_mode ...................... null
  sglang_disaggregation_transfer_backend .......... mooncake
  sglang_dist_timeout ............................. None
  sglang_dllm_algorithm ........................... None
  sglang_dllm_algorithm_config .................... None
  sglang_dllm_fdfo ................................ True
  sglang_download_dir ............................. None
  sglang_dp_size .................................. 1
  sglang_dsa_decode_backend ....................... None
  sglang_dsa_paged_mqa_logits_backend ............. auto
  sglang_dsa_prefill_backend ...................... None
  sglang_dsa_topk_backend ......................... sgl-kernel
  sglang_dsa_triton_union ......................... 0
  sglang_dsv4_attn_backend ........................ auto
  sglang_dsv4_prefill_backend ..................... auto
  sglang_dtype .................................... auto
  sglang_dwdp_size ................................ 1
  sglang_dynamic_batch_tokenizer_batch_size ....... 32
  sglang_dynamic_batch_tokenizer_batch_timeout .... 0.002
  sglang_elastic_ep_backend ....................... None
  sglang_elastic_ep_initial_size .................. None
  sglang_elastic_ep_scale_timeout ................. 600
  sglang_enable_adaptive_dispatch_to_encoder ...... False
  sglang_enable_aiter_allreduce_fusion ............ False
  sglang_enable_amd_monokernel .................... False
  sglang_enable_attn_tp_input_scattered ........... False
  sglang_enable_broadcast_mm_inputs_process ....... False
  sglang_enable_cache_report ...................... False
  sglang_enable_cp_decode_attn_tp ................. False
  sglang_enable_cudagraph_gc ...................... False
  sglang_enable_custom_logit_processor ............ False
  sglang_enable_decoder_swa_bounded_replay ........ None
  sglang_enable_deepseek_v4_fp4_indexer ........... False
  sglang_enable_dense_mlp_attn_tp ................. False
  sglang_enable_deterministic_inference ........... False
  sglang_enable_dp_lm_head ........................ True
  sglang_enable_draft_weights_cpu_backup .......... False
  sglang_enable_dsa_cache_layer_split ............. False
  sglang_enable_dsa_fp4_indexer ................... False
  sglang_enable_dsa_fused_indexer ................. None
  sglang_enable_dynamic_batch_tokenizer ........... False
  sglang_enable_dynamic_chunking .................. False
  sglang_enable_elastic_expert_backup ............. False
  sglang_enable_encoder_swa_bounded_replay ........ False
  sglang_enable_eplb .............................. False
  sglang_enable_flashmla_prefill_token_packing .... None
  sglang_enable_flexkv ............................ False
  sglang_enable_forward_pass_metrics .............. False
  sglang_enable_fp32_lm_head ...................... False
  sglang_enable_fp4_indexer ....................... False
  sglang_enable_fused_moe_sum_all_reduce .......... False
  sglang_enable_fused_qk_norm_rope ................ None
  sglang_enable_hierarchical_cache ................ False
  sglang_enable_hisparse .......................... False
  sglang_enable_http2 ............................. False
  sglang_enable_http_worker_reuseport ............. False
  sglang_enable_int8_mamba_checkpoint ............. False
  sglang_enable_kv_cache_sharding ................. False
  sglang_enable_layernorm_sp ...................... False
  sglang_enable_layerwise_nvtx_marker ............. False
  sglang_enable_lean_attention .................... None
  sglang_enable_linear_replayssm .................. False
  sglang_enable_linear_replayssm_spec ............. False
  sglang_enable_linker_mla_dedup .................. False
  sglang_enable_lmcache ........................... False
  sglang_enable_lora .............................. None
  sglang_enable_lora_overlap_loading .............. None
  sglang_enable_mamba_cache_stochastic_rounding ... False
  sglang_enable_megamoe_for_layernorm_sp .......... None
  sglang_enable_metrics ........................... False
  sglang_enable_metrics_for_all_schedulers ........ False
  sglang_enable_mfu_metrics ....................... False
  sglang_enable_mis ............................... False
  sglang_enable_mixed_chunk ....................... False
  sglang_enable_mm_global_cache ................... False
  sglang_enable_mscclpp ........................... False
  sglang_enable_multi_layer_eagle ................. False
  sglang_enable_multimodal ........................ None
  sglang_enable_nccl_nvls ......................... False
  sglang_enable_nvidia_megakernel ................. False
  sglang_enable_p2p_check ......................... False
  sglang_enable_page_major_kv_layout .............. False
  sglang_enable_paged_experts ..................... False
  sglang_enable_pd_role_switch .................... False
  sglang_enable_precise_embedding_interpolation ... False
  sglang_enable_prefill_cp ........................ False
  sglang_enable_prefill_delayer ................... False
  sglang_enable_prefill_weight_versions ........... False
  sglang_enable_prefix_mm_cache ................... False
  sglang_enable_priority_scheduling ............... False
  sglang_enable_profile_cuda_graph ................ False
  sglang_enable_quant_communications .............. False
  sglang_enable_request_time_stats_logging ........ False
  sglang_enable_response_store .................... False
  sglang_enable_return_aux_hidden_states .......... False
  sglang_enable_return_hidden_states .............. False
  sglang_enable_return_indexer_topk ............... False
  sglang_enable_scattered_sconv ................... False
  sglang_enable_session_radix_cache ............... False
  sglang_enable_shared_experts_attn_tp ............ False
  sglang_enable_single_batch_overlap .............. False
  sglang_enable_ssl_refresh ....................... False
  sglang_enable_streaming_session ................. False
  sglang_enable_strict_thinking ................... False
  sglang_enable_symm_mem .......................... False
  sglang_enable_tf32_matmul ....................... None
  sglang_enable_token_space_processor ............. False
  sglang_enable_tokenizer_batch_encode ............ False
  sglang_enable_torch_compile ..................... False
  sglang_enable_torch_compile_debug_mode .......... False
  sglang_enable_torch_symm_mem .................... False
  sglang_enable_tp_lm_head_all_to_all ............. None
  sglang_enable_trace ............................. False
  sglang_enable_two_batch_overlap ................. False
  sglang_enable_uniboost_gamma_ada ................ False
  sglang_enable_unified_cache_external_linker ..... False
  sglang_enable_unified_memory .................... False
  sglang_enable_w4a4_mxfp4_megamoe ................ False
  sglang_enable_waterfill ......................... False
  sglang_enable_watermark ......................... False
  sglang_enable_weights_cpu_backup ................ False
  sglang_encoder_bootstrap_port ................... 8997
  sglang_encoder_only ............................. False
  sglang_encoder_register_urls .................... []
  sglang_encoder_transfer_backend ................. auto
  sglang_encoder_urls ............................. []
  sglang_enforce_shared_experts_fusion ............ False
  sglang_engine_info_bootstrap_port ............... 6789
  sglang_engram_config ............................ None
  sglang_ep_dispatch_algorithm .................... None
  sglang_ep_join_mode ............................. None
  sglang_ep_join_rank_offset ...................... 0
  sglang_ep_num_redundant_experts ................. 0
  sglang_ep_size .................................. 16
  sglang_eplb_algorithm ........................... auto
  sglang_eplb_rebalance_layers_per_chunk .......... None
  sglang_eplb_rebalance_num_iterations ............ 1000
  sglang_expert_balancedness_report_mode .......... off
  sglang_expert_distribution_recorder_mode ........ None
  sglang_experts_shared_outer_loras ............... None
  sglang_export_metrics_to_file ................... False
  sglang_export_metrics_to_file_dir ............... None
  sglang_extra_metric_labels ...................... None
  sglang_fastapi_root_path ........................ 
  sglang_file_storage_path ........................ None
  sglang_flashinfer_a2a_dispatch_type ............. None
  sglang_flashinfer_allreduce_fusion_backend ...... None
  sglang_flashinfer_autotune_skip_ops ............. None
  sglang_flashinfer_mla_disable_ragged ............ False
  sglang_flashinfer_mxfp4_moe_precision ........... default
  sglang_flexkv_config_file ....................... None
  sglang_forward_hooks ............................ None
  sglang_forward_pass_metrics_ipc_name ............ None
  sglang_forward_pass_metrics_worker_id ........... 
  sglang_fp4_gemm_runner_backend .................. auto
  sglang_fp8_gemm_runner_backend .................. auto
  sglang_fuseep_mode .............................. 2
  sglang_gated_launch_port ........................ None
  sglang_gc_freeze_on_idle_secs ................... 0.0
  sglang_gc_threshold ............................. None
  sglang_gc_warning_threshold_secs ................ 0.0
  sglang_generation_tokens_buckets ................ None
  sglang_grammar_backend .......................... None
  sglang_grpc_mode ................................ False
  sglang_grpc_port ................................ None
  sglang_grpc_response_timeout_secs ............... 300
  sglang_hf_chat_template_name .................... None
  sglang_hicache_host_memory_fraction ............. 0.8
  sglang_hicache_host_memory_mode ................. cache
  sglang_hicache_io_backend ....................... kernel
  sglang_hicache_mem_layout ....................... page_first
  sglang_hicache_ratio ............................ None
  sglang_hicache_size ............................. 0
  sglang_hicache_storage_backend .................. None
  sglang_hicache_storage_backend_extra_config ..... None
  sglang_hicache_storage_head_partition ........... None
  sglang_hicache_storage_key_scheme ............... rank-suffix
  sglang_hicache_storage_layer_partition .......... None
  sglang_hicache_storage_prefetch_policy .......... timeout
  sglang_hicache_write_policy ..................... write_through
  sglang_hisparse_config .......................... None
  sglang_host ..................................... 127.0.0.1
  sglang_http2_initial_connection_window_size ..... 1048576
  sglang_http2_max_concurrent_streams ............. 200
  sglang_hybrid_cache_checkpoints_level ........... 3
  sglang_image_processor_backend .................. auto
  sglang_incremental_streaming_output ............. False
  sglang_indexer_kv_cache_dtype ................... None
  sglang_init_expert_location ..................... trivial
  sglang_int8_mamba_ckpt_size ..................... None
  sglang_is_embedding ............................. False
  sglang_json_model_override_args ................. {}
  sglang_kda_dwdp_size ............................ None
  sglang_kt_cpuinfer .............................. None
  sglang_kt_max_deferred_experts_per_token ........ None
  sglang_kt_method ................................ AMXINT4
  sglang_kt_num_gpu_experts ....................... None
  sglang_kt_threadpool_count ...................... 2
  sglang_kt_weight_path ........................... None
  sglang_kv_cache_dtype ........................... bfloat16
  sglang_kv_canary ................................ none
  sglang_kv_canary_real_data ...................... none
  sglang_kv_canary_sweep_interval ................. 0
  sglang_kv_events_config ......................... None
  sglang_language_model_only ...................... False
  sglang_language_only ............................ False
  sglang_layernorm_sp_min_tokens .................. 0
  sglang_limit_mm_data_per_request ................ None
  sglang_linear_attn_backend ...................... triton
  sglang_linear_attn_decode_backend ............... None
  sglang_linear_attn_prefill_backend .............. None
  sglang_linear_attn_verify_backend ............... None
  sglang_linear_replayssm_cache_len ............... 16
  sglang_lmcache_config_file ...................... None
  sglang_load_balance_method ...................... auto
  sglang_load_format .............................. auto
  sglang_load_publish_endpoint .................... None
  sglang_load_snapshot_publish_interval ........... 15
  sglang_log_level ................................ info
  sglang_log_level_http ........................... None
  sglang_log_requests ............................. False
  sglang_log_requests_format ...................... text
  sglang_log_requests_level ....................... 2
  sglang_log_requests_target ...................... None
  sglang_log_schedule_decisions ................... False
  sglang_lora_backend ............................. csgmv
  sglang_lora_drain_wait_threshold ................ 0.0
  sglang_lora_eviction_policy ..................... lru
  sglang_lora_paths ............................... None
  sglang_lora_strict_loading ...................... False
  sglang_lora_target_modules ...................... None
  sglang_lora_use_virtual_experts ................. False
  sglang_mamba_backend ............................ triton
  sglang_mamba_cache_philox_rounds ................ 0
  sglang_mamba_full_memory_ratio .................. 1.0
  sglang_mamba_max_states_per_path ................ None
  sglang_mamba_radix_cache_strategy ............... auto
  sglang_mamba_ssm_dtype .......................... None
  sglang_mamba_track_interval ..................... 512
  sglang_max_ep_size .............................. None
  sglang_max_loaded_loras ......................... None
  sglang_max_lora_chunk_size ...................... 16
  sglang_max_lora_rank ............................ None
  sglang_max_loras_per_batch ...................... 8
  sglang_max_mamba_cache_size ..................... None
  sglang_max_prefill_tokens ....................... 16384
  sglang_max_queued_requests ...................... None
  sglang_max_running_requests ..................... 64
  sglang_max_total_tokens ......................... None
  sglang_media_url_max_file_size_mb ............... 64
  sglang_media_url_timeout ........................ None
  sglang_mem_fraction_static ...................... 0.65
  sglang_min_free_slots_delay ..................... None
  sglang_mlx_enable_sampling ...................... False
  sglang_mm_attention_backend ..................... None
  sglang_mm_enable_dp_encoder ..................... True
  sglang_mm_feature_transport ..................... None
  sglang_mm_global_cache_backend .................. mooncake
  sglang_mm_io_worker_num ......................... 0
  sglang_mm_preprocess_cache_size_mb .............. None
  sglang_mm_process_config ........................ None
  sglang_mm_processor_worker_num .................. 0
  sglang_model_checksum ........................... None
  sglang_model_config_parser ...................... auto
  sglang_model_impl ............................... auto
  sglang_model_loader_extra_config ................ {}
  sglang_modelexpress_config ...................... None
  sglang_modelopt_checkpoint_restore_path ......... None
  sglang_modelopt_checkpoint_save_path ............ None
  sglang_modelopt_export_path ..................... None
  sglang_modelopt_quant ........................... None
  sglang_moe_a2a_backend .......................... deepep
  sglang_moe_ascend_ops_config .................... None
  sglang_moe_dense_tp_size ........................ 1
  sglang_moe_dp_size .............................. 1
  sglang_moe_runner_backend ....................... auto
  sglang_mooncake_ib_device ....................... None
  sglang_msprobe_dump_config ...................... None
  sglang_num_continuous_decode_steps .............. 1
  sglang_num_reserved_decode_tokens ............... 512
  sglang_numa_node ................................ None
  sglang_offload_group_size ....................... -1
  sglang_offload_mode ............................. cpu
  sglang_offload_num_in_group ..................... 1
  sglang_offload_prefetch_step .................... 1
  sglang_optimistic_prefill_attempts .............. 0
  sglang_otlp_service_name ........................ None
  sglang_otlp_traces_endpoint ..................... localhost:4317
  sglang_page_size ................................ 512
  sglang_paged_experts_enable_disk ................ False
  sglang_paged_experts_host_memory_gb ............. None
  sglang_paged_experts_num_resident ............... None
  sglang_ple_offload_backend ...................... pinned
  sglang_ple_offload_dir .......................... None
  sglang_ple_offload_embedding .................... None
  sglang_pp_async_batch_depth ..................... 0
  sglang_pp_max_micro_batch_size .................. None
  sglang_pp_size .................................. 1
  sglang_pre_warm_nccl ............................ False
  sglang_preferred_sampling_params ................ None
  sglang_prefill_attention_backend ................ None
  sglang_prefill_decode_interval .................. None
  sglang_prefill_decode_interval_min_bs ........... 0
  sglang_prefill_delayer_forward_passes_buckets ... None
  sglang_prefill_delayer_max_delay_ms ............. None
  sglang_prefill_delayer_max_delay_passes ......... 30
  sglang_prefill_delayer_queue_min_ratio .......... None
  sglang_prefill_delayer_wait_seconds_buckets ..... None
  sglang_prefill_kv_cache_dequant_dtype ........... auto
  sglang_prefill_max_requests ..................... None
  sglang_prefill_only_disable_kv_cache ............ False
  sglang_prompt_tokens_buckets .................... None
  sglang_python_executable ........................ None
  sglang_qsa_indexer_dtype ........................ auto
  sglang_quantization ............................. None
  sglang_quantization_param_path .................. None
  sglang_quantize_and_serve ....................... False
  sglang_radix_cache_backend ...................... None
  sglang_radix_eviction_policy .................... lru
  sglang_radix_eviction_policy_config ............. None
  sglang_reasoning_parser ......................... None
  sglang_remote_instance_weight_loader_backend .... nccl
  sglang_retraction_policy ........................ length
  sglang_return_aux_hidden_state_layer_ids ........ None
  sglang_return_hidden_states_mode ................ None
  sglang_return_input_ids ......................... False
  sglang_return_output_ids ........................ False
  sglang_revision ................................. None
  sglang_rl_on_policy_target ...................... None
  sglang_rl_quant_profile ......................... None
  sglang_router_ip ................................ None
  sglang_router_port .............................. None
  sglang_router_request_timeout_secs .............. 14400
  sglang_sampling_backend ......................... None
  sglang_sampling_defaults ........................ model
  sglang_sampling_mask_max_tokens ................. 4096
  sglang_schedule_conservativeness ................ 1.0
  sglang_schedule_low_priority_values_first ....... False
  sglang_schedule_policy .......................... fcfs
  sglang_scheduler_recv_interval .................. 1
  sglang_served_model_name ........................ None
  sglang_server_concurrency ....................... 512
  sglang_shared_experts_tp_size ................... None
  sglang_shortest_prefill_aging_factor ............ 0.0
  sglang_shortest_prefill_budget_doubling_chunks .. None
  sglang_shortest_prefill_budget_min_ratio ........ None
  sglang_sidecar .................................. None
  sglang_sidecar_args ............................. None
  sglang_skip_tokenizer_init ...................... False
  sglang_sleep_on_idle ............................ False
  sglang_soft_watchdog_timeout .................... None
  sglang_spec_trace_dir ........................... None
  sglang_speculative_accept_threshold_acc ......... 1.0
  sglang_speculative_accept_threshold_single ...... 1.0
  sglang_speculative_adaptive ..................... False
  sglang_speculative_adaptive_config .............. None
  sglang_speculative_algorithm .................... None
  sglang_speculative_attention_mode ............... prefill
  sglang_speculative_dflash_block_size ............ None
  sglang_speculative_domino_candidate_pool_size ... 2048
  sglang_speculative_draft_attention_backend ...... None
  sglang_speculative_draft_kv_cache_dtype ......... None
  sglang_speculative_draft_load_format ............ None
  sglang_speculative_draft_model_path ............. None
  sglang_speculative_draft_model_quantization ..... None
  sglang_speculative_draft_model_revision ......... None
  sglang_speculative_draft_sink_size .............. None
  sglang_speculative_draft_window_size ............ None
  sglang_speculative_dsa_topk_backend ............. sgl-kernel
  sglang_speculative_dspark_block_size ............ None
  sglang_speculative_dspark_confidence_sts_path ... None
  sglang_speculative_dspark_lm_head_dtype ......... None
  sglang_speculative_dspark_sps_table_path ........ None
  sglang_speculative_eagle_topk ................... None
  sglang_speculative_enable_w4a4_mxfp4_megamoe .... None
  sglang_speculative_moe_a2a_backend .............. None
  sglang_speculative_moe_runner_backend ........... None
  sglang_speculative_ngram_capacity ............... 10000000
  sglang_speculative_ngram_external_corpus_path ... None
  sglang_speculative_ngram_external_sam_budget .... 0
  sglang_speculative_ngram_match_type ............. BFS
  sglang_speculative_ngram_max_bfs_breadth ........ 10
  sglang_speculative_ngram_max_trie_depth ......... 18
  sglang_speculative_ngram_min_bfs_breadth ........ 1
  sglang_speculative_num_draft_tokens ............. None
  sglang_speculative_num_steps .................... None
  sglang_speculative_token_map .................... None
  sglang_speculative_use_block_verification ....... False
  sglang_speculative_use_rejection_sampling ....... False
  sglang_ssl_ca_certs ............................. None
  sglang_ssl_certfile ............................. None
  sglang_ssl_keyfile .............................. None
  sglang_startup_weight_load_mode ................. serial
  sglang_stream_interval .......................... 1
  sglang_stream_response_default_include_usage .... False
  sglang_strip_thinking_cache ..................... False
  sglang_swa_full_tokens_ratio .................... None
  sglang_swa_prefix_tails ......................... None
  sglang_tbo_token_distribution_threshold ......... 0.48
  sglang_tensor_parallel_size ..................... 16
  sglang_tokenizer_backend ........................ huggingface
  sglang_tokenizer_metrics_allowed_custom_labels .. None
  sglang_tokenizer_metrics_custom_labels_header ... x-custom-labels
  sglang_tokenizer_mode ........................... auto
  sglang_tokenizer_path ........................... None
  sglang_tokenizer_worker_num ..................... 1
  sglang_tool_call_parser ......................... None
  sglang_tool_server .............................. None
  sglang_torch_compile_max_bs ..................... 32
  sglang_trace_modules ............................ request
  sglang_triton_attention_num_kv_splits ........... 8
  sglang_triton_attention_split_tile_size ......... None
  sglang_trust_mm_content_hashes .................. False
  sglang_trust_request_chat_template .............. False
  sglang_uniboost_gamma ........................... 10.0
  sglang_unified_cache_external_linker_backend .... mooncake
  sglang_unified_cache_external_linker_config ..... None
  sglang_uno_lora_path ............................ None
  sglang_uocr_doc_page_window ..................... 1
  sglang_uocr_doc_split ........................... False
  sglang_uocr_max_page_tokens ..................... 0
  sglang_use_ray .................................. False
  sglang_uvicorn_access_log_exclude_prefixes ...... []
  sglang_warmups .................................. None
  sglang_watchdog_timeout ......................... 1200.0
  sglang_watermark_algorithm ...................... gumbel
  sglang_watermark_config ......................... None
  sglang_weight_cache_mode ........................ off
  sglang_weight_cache_socket ...................... None
  sglang_weight_cache_timeout ..................... 1800
  sglang_weight_cache_transport ................... auto
  sglang_weight_loader_disable_mmap ............... False
  sglang_weight_loader_drop_cache_after_load ...... False
  sglang_weight_loader_prefetch_checkpoints ....... True
  sglang_weight_loader_prefetch_num_threads ....... 1
  sglang_weight_version ........................... default
  sharp_enabled_group ............................. None
  short_seq_prob .................................. 0.1
  skip_eval_before_train .......................... False
  skip_train ...................................... False
  skipped_train_samples ........................... 0
  softmax_type .................................... vanilla
  spec ............................................ ['slime_plugins.models.glm5_next.model', 'get_glm5_next_model_provider']
  special_tokens .................................. None
  split ........................................... None
  squared_relu .................................... False
  start_eval_at_iter .............................. None
  start_rollout_id ................................ 0
  start_weight_decay .............................. 0.1
  step_batch_size_schedule ........................ None
  straggler_ctrlr_port ............................ 65535
  straggler_minmax_count .......................... 1
  stream_ckpt_dequant ............................. True
  strict_fsdp_dtensor_load ........................ True
  suggested_communication_unit_size ............... None
  swiglu .......................................... True
  swin_backbone_type .............................. tiny
  symmetric_ar_type ............................... None
  tb_experiment_name .............................. None
  tb_project_name ................................. None
  te_precision_config_file ........................ None
  te_rng_tracker .................................. False
  tensor_model_parallel_size ...................... 1
  tensor_parallel_num_weight_shards ............... 1
  tensorboard_dir ................................. None
  tensorboard_log_interval ........................ 1
  tensorboard_queue_size .......................... 1000
  test_data_path .................................. None
  test_mode ....................................... False
  tiktoken_num_special_tokens ..................... 1000
  tiktoken_pattern ................................ None
  timing_log_level ................................ 0
  timing_log_option ............................... minmax
  tis_clip ........................................ 2.0
  tis_clip_low .................................... 0.0
  titles_data_path ................................ None
  tokenizer_hf_no_include_special_tokens .......... False
  tokenizer_hf_no_use_fast ........................ False
  tokenizer_model ................................. /mnt/weight/GLM-5.3-Flash-BF16
  tokenizer_sentencepiece_legacy .................. False
  tokenizer_type .................................. HuggingFaceTokenizer
  tool_key ........................................ tools
  torch_fsdp2_reshard_after_forward ............... True
  tp_comm_bootstrap_backend ....................... nccl
  tp_comm_bulk_dgrad .............................. True
  tp_comm_bulk_wgrad .............................. True
  tp_comm_overlap ................................. False
  tp_comm_overlap_ag .............................. True
  tp_comm_overlap_cfg ............................. None
  tp_comm_overlap_rs .............................. True
  tp_comm_overlap_rs_dgrad ........................ False
  tp_comm_split_ag ................................ True
  tp_comm_split_rs ................................ True
  train_backend ................................... megatron
  train_data_path ................................. None
  train_env_vars .................................. {'BASH_ENV': '/dev/null', 'HCCL_OP_EXPANSION_MODE': 'AI_CPU', 'GLM53_CONV_BACKEND': 'ascendc', 'GLM53_MHC_BACKEND': 'ascendc', 'GLM53_KPOOL_BACKEND': 'ascendc', 'GLM53_SWIGLU_BACKEND': 'ascendc', 'GLM53_MOE_DISPATCH_CHUNK_SIZE': '512', 'GLM53_EXPERT_TOKEN_CHUNK_SIZE': '1024', 'GLM53_KDA_SEQUENCE_MODE': 'packed', 'TASK_QUEUE_ENABLE': '0', 'HCCL_HOST_SOCKET_PORT_RANGE': '9200-9299', 'HCCL_NPU_SOCKET_PORT_RANGE': '9300-9399', 'GLM53_KDA_FWD_HEAD_CHUNK_SIZE': '1', 'GLM53_KDA_BWD_HEAD_CHUNK_SIZE': '64', 'GLM53_R3_DIRECT_WORKERS': '1'}
  train_iters ..................................... None
  train_samples ................................... None
  train_sync_interval ............................. None
  transformer_impl ................................ transformer_engine
  transformer_pipeline_model_parallel_size ........ 4
  trust_remote_code ............................... True
  untie_embeddings_and_output_weights ............. True
  update_weight_buffer_size ....................... 268435456
  update_weight_delta_checksum .................... xxh3-128
  update_weight_delta_encoding .................... xor
  update_weight_disk_dir .......................... None
  update_weight_disk_keep_files ................... False
  update_weight_local_checkpoint_dir .............. None
  update_weight_mode .............................. full
  update_weight_transport ......................... nccl
  use_checkpoint_args ............................. False
  use_checkpoint_opt_param_scheduler .............. False
  use_cpu_initialization .......................... None
  use_critic ...................................... False
  use_dist_ckpt ................................... True
  use_dist_ckpt_deprecated ........................ False
  use_distributed_optimizer ....................... True
  use_distributed_post ............................ False
  use_dynamic_batch_size .......................... True
  use_fault_tolerance ............................. False
  use_flash_attn .................................. False
  use_fused_weighted_squared_relu ................. False
  use_gated_attention ............................. False
  use_gloo_process_groups ......................... True
  use_grouped_gemm_for_dense_mlp .................. False
  use_grouped_gemm_for_shared_expert .............. False
  use_kitchen_attention ........................... False
  use_kl_loss ..................................... False
  use_layer_wise_distributed_optimizer ............ False
  use_layer_wise_param_layout ..................... True
  use_legacy_static_engine ........................ False
  use_mamba_mem_eff_path .......................... True
  use_megatron_fsdp ............................... False
  use_mp_args_from_checkpoint_args ................ False
  use_mup ......................................... False
  use_one_sent_docs ............................... False
  use_opd ......................................... False
  use_opsm ........................................ False
  use_persistent_ckpt_worker ...................... True
  use_precision_aware_optimizer ................... True
  use_pytorch_profiler ............................ False
  use_ring_exchange_p2p ........................... False
  use_rollout_entropy ............................. False
  use_rollout_logprobs ............................ False
  use_rollout_routing_replay ...................... True
  use_rope_scaling ................................ False
  use_rotary_position_embeddings .................. False
  use_routing_replay .............................. True
  use_score_centering ............................. False
  use_sharp ....................................... False
  use_stateless_adam .............................. False
  use_te_activation_func .......................... False
  use_tensorboard ................................. False
  use_tis ......................................... False
  use_tokenizer_model_from_checkpoint_args ........ True
  use_torch_fsdp2 ................................. False
  use_torch_optimizer_for_cpu_offload ............. False
  use_tp_pp_dp_mapping ............................ False
  use_transformer_engine_op_fuser ................. False
  use_unbiased_kl ................................. False
  use_wandb ....................................... False
  v_head_dim ...................................... 128
  valid_data_path ................................. None
  validation_set_names ............................ None
  value_clip ...................................... 0.2
  variable_seq_lengths ............................ False
  verify_integrity ................................ False
  virtual_pipeline_model_parallel_size ............ None
  vision_backbone_type ............................ vit
  vision_pretraining .............................. False
  vision_pretraining_type ......................... classify
  vocab_extra_ids ................................. 0
  vocab_file ...................................... None
  vocab_size ...................................... 154880
  wandb_always_use_train_step ..................... False
  wandb_dir ....................................... None
  wandb_entity .................................... None
  wandb_exp_name .................................. None
  wandb_group ..................................... None
  wandb_host ...................................... None
  wandb_key ....................................... None
  wandb_mode ...................................... None
  wandb_project ................................... None
  wandb_random_suffix ............................. True
  wandb_run_id .................................... None
  wandb_save_dir .................................. None
  wandb_team ...................................... None
  weight_decay .................................... 0.1
  weight_decay_incr_style ......................... constant
  wgrad_deferral_limit ............................ 0
  window_attn_skip_freq ........................... None
  window_size ..................................... None
  worker_urls ..................................... []
  world_size ...................................... 64
  yaml_cfg ........................................ None
  yarn_beta_fast .................................. None
  yarn_beta_slow .................................. None
  yarn_correction_range_round_to_int .............. None
  yarn_original_max_position_embeddings ........... None
```

</details>

<details><summary>source-hashes.json</summary>

```json
{
  "aligned": {
    "/mnt/share/w00876333/glm5.3/new_base_zero_mismatch_1201/src/slime-ascend/slime/train.py": "9ab1d9a987182dc5ae57d19ca82a3807fd18adee8cecf0afe118cadbd8939939",
    "/mnt/share/w00876333/glm5.3/new_base_zero_mismatch_1201/src/slime-ascend/slime/scripts/models/glm5.3-flash-300B.sh": "6dd09b5714f33c46fd67698c26e818d610052dde63a732b679005865e9d4e91a",
    "/mnt/share/w00876333/glm5.3/new_base_zero_mismatch_1201/src/sglang/python/sglang/srt/layers/attention/linear/kda_backend.py": "bedf3469af0dee26ad732e45a600f743669b61a34c6705c2e595b4ded22febc4",
    "/mnt/share/w00876333/glm5.3/new_base_zero_mismatch_1201/src/slime-ascend/slime/slime/backends/megatron_utils/model.py": "e058052f26d45c4cd4d3ec12c172454f5f2206ee0301b606920a07f59814c337",
    "/mnt/share/w00876333/glm5.3/new_base_zero_mismatch_1201/script/run-glm53-8node-validate-first3.sh": "f5609e4626ab6cb7a367b784f0932a95591b4cb47ceaf66091f9b8d5feca06f0",
    "/mnt/share/w00876333/glm5.3/rl_8x8_1203/rl5_1203_topo_222826/script/run-glm53-8node-validate-first3.sh": "ff693e8fc51297ea79c0177279d61b1c9baba204415a1b83656fdddc19d67124",
    "/mnt/share/w00876333/glm5.3/new_base_zero_mismatch_1201/script/env.sh": "1f66c3034d3bf893beb83af02a467d46bd1f90a844d3a70cda6402a031716618",
    "/mnt/share/w00876333/glm5.3/new_base_zero_mismatch_1201/script/launch_common.sh": "a3261ada2a9cc3c3b55b4afc066536c6709463ebc0f39ae7706ba4014148c7a3"
  },
  "native": {
    "/mnt/share/l00804615/glm5.3_flash_pr142/src/slime-ascend/slime/train.py": "9ab1d9a987182dc5ae57d19ca82a3807fd18adee8cecf0afe118cadbd8939939",
    "/mnt/share/l00804615/glm5.3_flash_pr142/src/slime-ascend/slime/scripts/models/glm5.3-flash-300B.sh": "df7d09e38bf1b9ab175369990c45746f448af30c7a55d08110df828cf7feef2c",
    "/mnt/share/l00804615/glm5.3_flash_pr142/src/sglang/python/sglang/srt/layers/attention/linear/kda_backend.py": "eb6abe38f89f8817ca96f290e64a94dd470824334ee8ff515bb0173a62fef6bd",
    "/mnt/share/l00804615/glm5.3_flash_pr142/src/slime-ascend/slime/slime/backends/megatron_utils/model.py": "d94c3f60cfda14d79fde3cb7a3e11b77db9a331f66367d4f5aca49c9d58ea490",
    "/mnt/share/w00876333/glm5.3/new_base_1203/run-glm53-pr142-geo3k-8x8-round-robin.sh": "58fff47fe8df767aae525b6225f067765f76091569422e80996b28e6ee07afb9"
  },
  "inputs": {
    "/mnt/weight/GLM-5.3-Flash-BF16/config.json": "33e63ec7fe607658be712bd6dd3c16c6549960d8e7f0483d34b939881b55f943",
    "/mnt/weight/GLM-5.3-Flash-BF16/model.safetensors.index.json": "e6007bd58fb7e07f9fe69544257ee2713f252ef5855bbf685b48c991d524ef0f",
    "/mnt/share/l00804615/datasets/geo3k_imgurl/train.jsonl": "b03dbf271c09422b649caa86353eddb86cf76440cf1609bc1719d4acc88cbaa1"
  },
  "launcher": {
    "driver-topology.sh": "efbec7acc281b5eb201ebcdae710e98669a61d8e09b68d792e96cc54430e0cf6"
  }
}
```

</details>
