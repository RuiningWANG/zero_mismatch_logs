# GLM-5.3-Flash 训推一致实验记录

**12/26 · 四机固定输出 2K**　[性能对比](#perf2k) · [逐步数据](experiments/2026-12-26_01_glm53-45l-288e_4node-fixed-2k/steps.csv) · [实验记录与复算](experiments/2026-12-26_01_glm53-45l-288e_4node-fixed-2k/README.md)

采用减层优化前的修复版 PyTorch 采样实现作为训推一致最终版。相对含 SGLang PR #56222 的基线，整步耗时 **−4.19%**，Rollout 耗时 **+8.11%**，两项均在 10% 以内。一致版 **10/10 步 logpdiff=0**。

按模型结构查阅 [GLM-5.3 Flash 训推一致性的代码改动对照与性能优化](docs/glm53-flash-zero-mismatch.md)，包含基线与对齐源码、八机逐 token 验收和两项 KDA 优化的四卡配对实测。

**12/22 · 四机 100 步**　[实验报告](experiments/2026-12-22_01_glm53-45l-288e_4node-pytorch-100/README.md) · [性能](#perf100) · [训练奖励与一致性](#quality100) · [五项曲线](experiments/2026-12-22_01_glm53-45l-288e_4node-pytorch-100/trends.png) · [脱敏日志](experiments/2026-12-22_01_glm53-45l-288e_4node-pytorch-100/logs/driver.log) · [启动脚本](experiments/2026-12-22_01_glm53-45l-288e_4node-pytorch-100/launch/scripts/pytorch/run.sh) · [逐步指标](experiments/2026-12-22_01_glm53-45l-288e_4node-pytorch-100/logs/steps.csv) · [代码取舍](experiments/2026-12-22_01_glm53-45l-288e_4node-pytorch-100/README.md#changes)

**12/21 · Geo3K 训练后验证**　[原生版 65.06% 与修复一致版 66.56%](experiments/2026-12-21_01_glm53-45l-288e_dual-pp1-geo3k-validation/README.md) · [200 题配对数据](experiments/2026-12-21_01_glm53-45l-288e_dual-pp1-geo3k-validation/questions.csv) · [验证指标](experiments/2026-12-21_01_glm53-45l-288e_dual-pp1-geo3k-validation/evaluations.csv) · [复算](experiments/2026-12-21_01_glm53-45l-288e_dual-pp1-geo3k-validation/README.md#verify)

[性能时间线](#performance) · [精度与训推一致性时间线](#quality) · [12/20–21 八机基线与四机最终一致版](experiments/2026-12-20_01_glm53-45l-288e_4node-vs-8node/README.md) · [逐步数据](experiments/2026-12-20_01_glm53-45l-288e_4node-vs-8node/steps.csv) · [复算脚本](experiments/2026-12-20_01_glm53-45l-288e_4node-vs-8node/verify.py)

本次代码增补见 [KDA 门控与反向修复](docs/glm53-flash-zero-mismatch.md#gate32) 和 [四机内存适配](docs/glm53-flash-zero-mismatch.md#memory32)。[查看本轮计时](#perf32) · [查看训练曲线](#quality32)

归档覆盖 2026 年 11 月 16 日至 12 月 26 日。实验目录按 `YYYY-MM-DD_序号_模型层数与专家数_实验类型` 命名。每个实验目录附材料索引和文件清单，区分日志、脚本、结构化输出及图表。

长度按提示词、回复、总上下文上限排列，单位为 token。批量按题数 × 每题采样数排列。RL 的等式结果为全局 batch，micro batch 为 1。独立评分批量为每版每轮送评规模。E 是每个 MoE 层的路由专家数，模型权重均为 BF16。四层模型为 3 层 KDA 加 1 层 DSA，含 3 层稠密 FFN 和 1 层 MoE。45 层模型含 3 层稠密 FFN 和 42 层 MoE。

并行配置先列训练 PP、DP、EP，再列 SGLang 引擎数及每引擎 TP、Attention DP（ADP）与 EP。训练 TP、CP、ETP 均为 1。表中的训练配置也适用于有训练侧独立重算的行。

<a id="performance"></a>

## 性能时间线

耗时单位为秒/步。11 月至 12 月 4 日的实验按各次启动剔除首步后求均值，12 月 20–21 日的对照取第 3–32 步。整步使用日志 `perf/step_time`，11 月 20 日固定回放使用作业记录的整步墙钟。时间线中同一行的百分比以相同模型和并行布局的原生均值为分母。不同拓扑分行列出。

| 日期 / 实验 | 模型结构 | 并行配置（训练 / 推理） | 长度上限与批量 | 计时步数 | RL 整步 | Rollout | Actor |
|---|---|---|---|---:|---:|---:|---:|
| [11/17 · Geo3K 短档验收](https://github.com/RuiningWANG/zero_mismatch_logs/tree/main/experiments/2026-11-17_01_glm53-45l-16e_geo3k-short-parity) | 45 层 16E，减专家 | 8 卡 · PP4/DP2/EP2 · 1×(TP1/ADP1/EP1) | 1,024 / 256 / 2,048 · 2×2=4 | 2 | 156.320 | 50.580 | 15.330 |
| [11/18 · 自然生成三步](https://github.com/RuiningWANG/zero_mismatch_logs/tree/main/experiments/2026-11-18_01_glm53-45l-16e_natural-rl) | 45 层 16E，减专家 | 8 卡 · PP4/DP2/EP2 · 1×(TP8/ADP1/EP1) | 1,024 / 2,048 / 4,096 · 8×8=64 | 各 2 | 136.931 → 116.942（−14.60%） | 67.508 → 72.073（+6.76%） | 47.153 → 29.242（−37.98%） |
| [11/19 · C2 一致版长跑](https://github.com/RuiningWANG/zero_mismatch_logs/tree/main/experiments/2026-11-19_01_glm53-45l-16e_c2-long-rl) | 45 层 16E，减专家 | 8 卡 · PP4/DP2/EP2 · 1×(TP8/ADP1/EP1) | 1,024 / 2,048 / 4,096 · 8×8=64 | 219 | 122.740 | 69.430 | 32.188 |
| [11/20 · 固定回放，调优前](https://github.com/RuiningWANG/zero_mismatch_logs/tree/main/experiments/2026-11-20_01_glm53-45l-16e_fixed-replay-tuning) | 45 层 16E，减专家 | 8 卡 · PP4/DP2/EP2 · 1×(TP8/ADP1/EP1) | 1,024 / 2,048 / 4,096 · 8×8=64 | 各 3 | 93.678 → 117.118（+25.02%） | 56.897 → 72.975（+28.26%） | 20.543 → 28.430（+38.39%） |
| [11/20 · 固定回放，调优后](https://github.com/RuiningWANG/zero_mismatch_logs/tree/main/experiments/2026-11-20_01_glm53-45l-16e_fixed-replay-tuning) | 45 层 16E，减专家 | 8 卡 · PP4/DP2/EP2 · 1×(TP8/ADP1/EP1) | 1,024 / 2,048 / 4,096 · 8×8=64 | 各 3 | 93.678 → 110.437（+17.89%） | 56.897 → 70.011（+23.05%） | 20.543 → 25.576（+24.50%） |
| [11/23 · 单机模拟四引擎，一致版](https://github.com/RuiningWANG/zero_mismatch_logs/tree/main/experiments/2026-11-23_02_glm53-45l-32e_four-engine-rl) | 45 层 32E，减专家 | 8 卡 · PP4/DP2/EP2 · 4×(TP2/ADP2/EP2) | 2,048 / 2,048 / 4,096 · 16×8=128 | 2 | 774.950 | 488.170 | 245.720 |
| [11/24–25 · 旧基线八机，自然生成](https://github.com/RuiningWANG/zero_mismatch_logs/tree/main/experiments/2026-11-24_02_glm53-45l-288e_8node-online-pair) | 45 层 288E，全量 | 64 卡 · PP4/DP16/EP16 · 4×(TP16/ADP16/EP16) | 2,048 / 2,048 / 4,096 · 16×8=128 | 各 2 | 236.241 → 299.748（+26.88%） | 98.136 → 117.644（+19.88%） | 104.807 → 99.019（−5.52%） |
| [11/25 · 独立评分后续跑，一致版](https://github.com/RuiningWANG/zero_mismatch_logs/tree/main/experiments/2026-11-25_01_glm53-45l-288e_8node-quality-online) | 45 层 288E，全量 | 64 卡 · PP4/DP16/EP16 · 4×(TP16/ADP16/EP16) | 2,048 / 2,048 / 4,096 · 16×8=128 | 2 | 271.082 | 105.958 | 95.560 |
| [11/26 · 双机 PP1，一致版](https://github.com/RuiningWANG/zero_mismatch_logs/tree/main/experiments/2026-11-26_01_glm53-45l-288e_release-dual-pp1) | 45 层 288E，全量 | 16 卡 · PP1/DP16/EP16 · 1×(TP16/ADP16/EP16) | 2,048 / 2,048 / 4,096 · 16×2=32 | 2 | 191.262 | 112.452 | 22.164 |
| [11/27 · 新基线八机正式验收，一致版](https://github.com/RuiningWANG/zero_mismatch_logs/tree/main/experiments/2026-11-27_02_glm53-45l-288e_8node-online-aligned) | 45 层 288E，全量 | 64 卡 · PP4/DP16/EP16 · 4×(TP16/ADP16/EP16) | 2,048 / 2,048 / 4,096 · 16×8=128 | 2 | 364.992 | 110.621 | 166.955 |
| [11/27 · 八机 PR142 原生参考](https://github.com/RuiningWANG/zero_mismatch_logs/tree/main/experiments/2026-11-27_03_glm53-45l-288e_8node-pr142-reference) | 45 层 288E，全量 | 64 卡 · PP4/DP16/EP16 · 4×(TP16/ADP16/EP16) | 2,048 / 2,048 / 4,096 · 16×8=128 | 10 | 636.543 | 369.533 | 171.601 |
| [11/30 · 四卡整版对照](https://github.com/RuiningWANG/zero_mismatch_logs/tree/main/experiments/2026-11-30_01_glm53-4l-288e_4card-module-ablation) | 4 层 288E，减层 | 4 卡 · PP2/DP2/EP2 · 2×(TP2/ADP2/EP2) | 2,048 / 固定 512 / 4,096 · 4×8=32 | 各 3 | 36.175 → 56.188（+55.32%） | 21.256 → 34.971（+64.52%） | 9.555 → 14.375（+50.45%） |
| [12/01 · KDA 最终版交错启动](https://github.com/RuiningWANG/zero_mismatch_logs/tree/main/experiments/2026-12-01_01_glm53-4l-288e_kda-slot-optimization) | 4 层 288E，减层 | 4 卡 · PP2/DP2/EP2 · 2×(TP2/ADP2/EP2) | 2,048 / 固定 512 / 4,096 · 4×8=32 | 各 6 | 22.507 → 21.884（−2.77%） | 6.982 → 7.615（+9.07%） | 7.825 → 8.950（+14.38%） |
| [12/01 · KDA 最终版独立复测](https://github.com/RuiningWANG/zero_mismatch_logs/tree/main/experiments/2026-12-01_02_glm53-4l-288e_kda-warm-recheck) | 4 层 288E，减层 | 4 卡 · PP2/DP2/EP2 · 2×(TP2/ADP2/EP2) | 2,048 / 固定 512 / 4,096 · 4×8=32 | 各 4 | 20.631 → 23.406（+13.45%） | 7.491 → 8.543（+14.03%） | 7.721 → 9.692（+25.53%） |
| [12/01 · Attention 复测中的完整一致版](https://github.com/RuiningWANG/zero_mismatch_logs/tree/main/experiments/2026-12-01_03_glm53-4l-288e_attention-ablation-recheck) | 4 层 288E，减层 | 4 卡 · PP2/DP2/EP2 · 2×(TP2/ADP2/EP2) | 2,048 / 固定 512 / 4,096 · 4×8=32 | 原生 8／一致 4 | 18.404 → 22.424（+21.85%） | 6.466 → 7.594（+17.45%） | 7.039 → 9.414（+33.75%） |
| [12/01 · 八机三步验收，一致版](https://github.com/RuiningWANG/zero_mismatch_logs/tree/main/experiments/2026-12-01_04_glm53-45l-288e_8node-gate) | 45 层 288E，全量 | 64 卡 · PP4/DP16/EP16 · 4×(TP16/ADP16/EP16) | 2,048 / 2,048 / 4,096 · 16×8=128 | 2 | 389.605 | 110.093 | 167.718 |
| [12/01 · 八机长跑首次启动，一致版](https://github.com/RuiningWANG/zero_mismatch_logs/tree/main/experiments/2026-12-01_05_glm53-45l-288e_8node-long-first) | 45 层 288E，全量 | 64 卡 · PP4/DP16/EP16 · 4×(TP16/ADP16/EP16) | 2,048 / 2,048 / 4,096 · 16×8=128 | 9 | 227.434 | 87.101 | 102.268 |
| [12/02 · 八机长跑再次启动，一致版](https://github.com/RuiningWANG/zero_mismatch_logs/tree/main/experiments/2026-12-02_01_glm53-45l-288e_8node-long-restart) | 45 层 288E，全量 | 64 卡 · PP4/DP16/EP16 · 4×(TP16/ADP16/EP16) | 2,048 / 2,048 / 4,096 · 16×8=128 | 9 | 214.745 | 82.220 | 94.447 |
| [12/02 · 模块消融首组，一致版](https://github.com/RuiningWANG/zero_mismatch_logs/tree/main/experiments/2026-12-02_02_glm53-4l-288e_4card-2k-ablation-partial) | 4 层 288E，减层 | 4 卡 · PP2/DP2/EP2 · 2×(TP2/ADP2/EP2) | 2,048 / 固定 2,048 / 4,096 · 16×8=128 | 4 | 171.777 | 109.504 | 55.650 |
| [12/03 · 四卡固定 2K 输出](https://github.com/RuiningWANG/zero_mismatch_logs/tree/main/experiments/2026-12-03_01_glm53-4l-288e_4card-fixed-2k) | 4 层 288E，减层 | 4 卡 · PP2/DP2/EP2 · 2×(TP2/ADP2/EP2) | 2,048 / 固定 2,048 / 4,096 · 16×8=128 | 各 3 | 136.675 → 171.548（+25.52%） | 93.878 → 108.628（+15.71%） | 35.811 → 57.110（+59.47%） |
| [12/03 · 四卡自然生成](https://github.com/RuiningWANG/zero_mismatch_logs/tree/main/experiments/2026-12-03_02_glm53-4l-288e_4card-natural-2k) | 4 层 288E，减层 | 4 卡 · PP2/DP2/EP2 · 2×(TP2/ADP2/EP2) | 2,048 / 2,048 / 4,096 · 16×8=128 | 各 3 | 147.747 → 170.691（+15.53%） | 105.962 → 108.541（+2.43%） | 36.190 → 55.346（+52.93%） |
| [12/03 · 双机 PP1 在线，一致版](https://github.com/RuiningWANG/zero_mismatch_logs/tree/main/experiments/2026-12-03_03_glm53-45l-288e_dual-pp1-online-eval) | 45 层 288E，全量，仅更新 mHC 和 LM Head | 16 卡 · PP1/DP16/EP16 · 1×(TP16/ADP16/EP16) | 2,048 / 2,048 / 4,096 · 16×8=128 | 1 | 345.443 | 276.841 | 38.229 |
| [12/03–04 · 八机五步正式复测](https://github.com/RuiningWANG/zero_mismatch_logs/tree/main/experiments/2026-12-03_04_glm53-45l-288e_8node-five-step) | 45 层 288E，全量 | 64 卡 · PP4/DP16/EP16 · 4×(TP16/ADP16/EP16) | 2,048 / 2,048 / 4,096 · 16×8=128 | 各 4 | 305.657 → 278.285（−8.96%） | 142.538 → 81.256（−42.99%） | 85.498 → 82.486（−3.52%） |
| [12/20 · 八机基线（含 PR #56222）](experiments/2026-12-20_01_glm53-45l-288e_4node-vs-8node/README.md#performance) | 45 层 288E，全量 | 64 卡 · PP4/DP16/EP16 · 4×(TP16/ADP16/EP16) | 2,048 / 2,048 / 4,096 · 16×8=128 | 30（第 3–32 步） | 284.782 | 66.705 | 121.520 |
| [12/21 · 四机最终一致版（KDA 反向修复）](experiments/2026-12-20_01_glm53-45l-288e_4node-vs-8node/README.md#performance) | 45 层 288E，全量 | 32 卡 · PP2/DP16/EP16 · 2×(TP16/ADP16/EP16) | 2,048 / 2,048 / 4,096 · 16×8=128 | 30（第 3–32 步） | 222.848 | 79.436 | 100.051 |
| [12/22 · 四机原生版，含 PR #56222](experiments/2026-12-22_01_glm53-45l-288e_4node-pytorch-100/README.md#performance) | 45 层 288E，全量 | 32 卡 · PP2/DP16/EP16 · 2×(TP16/ADP16/EP16) | 2,048 / 2,048 / 4,096 · 16×8=128 | 5（第 6–10 步） | 250.006 | 72.842 | 137.192 |
| [12/22 · 四机一致版，同步号对照](experiments/2026-12-22_01_glm53-45l-288e_4node-pytorch-100/README.md#performance) | 45 层 288E，全量 | 32 卡 · PP2/DP16/EP16 · 2×(TP16/ADP16/EP16) | 2,048 / 2,048 / 4,096 · 16×8=128 | 5（第 6–10 步） | 229.092（−8.37%） | 82.613（+13.41%） | 105.086（−23.40%） |
| [12/22 · 四机一致版，自然采样全程](experiments/2026-12-22_01_glm53-45l-288e_4node-pytorch-100/README.md#performance) | 45 层 288E，全量 | 32 卡 · PP2/DP16/EP16 · 2×(TP16/ADP16/EP16) | 2,048 / 2,048 / 4,096 · 16×8=128 | 100（含首步） | 207.171 | 74.182 | 94.570 |
| [12/26 · 四机基线，含 PR #56222](experiments/2026-12-26_01_glm53-45l-288e_4node-fixed-2k/README.md#performance) | 45 层 288E，全量 | 32 卡 · PP2/DP16/EP16 · 2×(TP16/ADP16/EP16) | 2,048 / 固定 2,048 / 4,096 · 16×8=128 | 5（第 6–10 步） | 278.616 | 77.697 | 140.358 |
| [12/26 · 四机最终一致版，PyTorch 采样](experiments/2026-12-26_01_glm53-45l-288e_4node-fixed-2k/README.md#performance) | 45 层 288E，全量 | 32 卡 · PP2/DP16/EP16 · 2×(TP16/ADP16/EP16) | 2,048 / 固定 2,048 / 4,096 · 16×8=128 | 5（第 6–10 步） | 266.947（−4.19%） | 84.001（+8.11%） | 131.952（−5.99%） |

12 月 3 日四卡自然生成的后续三步实际回复均长为原生 2,028.63、优化版 2,048 token。八机正式复测的后四步实际均长为原生 1,295.06、一致版 1,262.35 token。自然生成耗时包含两版实际输出负载的差别。

<a id="perf32"></a>

### 12/20–21 的保存开销与跨拓扑对照

八机基线第 21 步保存 checkpoint 用了 1,325.148 秒。四机一致版没有保存。两边都保留该步时，整步均值分别为 **284.782 和 222.848 秒**。同时去掉该步后，剩余 29 步分别为 **241.136 和 223.038 秒**，差距从 21.75% 缩至 7.51%。

八机基线用 PP4 和 4 个推理引擎，四机一致版用 PP2 和 2 个推理引擎。第 3–32 步内一致版的平均输出短 31.02%。这些差异限制了归因，不能将整步变化解释为同等资源下的代码加速。[查看计时明细](experiments/2026-12-20_01_glm53-45l-288e_4node-vs-8node/README.md#performance)

<details>
<summary>展开第 3–32 步的整步、Rollout、Actor 和权重同步对比</summary>

下表以八机基线为分母，负值表示四机用时较短。

| 秒/步 | 基线 · 8 机 | 一致版 · 4 机 | 相对变化 |
|---|---:|---:|---:|
| **RL 整步** | **284.782** | **222.848** | **−21.75%** |
| Rollout | 66.705 | 79.436 | +19.08% |
| Actor 训练 | 121.520 | 100.051 | −17.67% |
| 权重同步 | 37.069 | 30.389 | −18.02% |

</details>

<a id="perf100"></a>

### 12/22 四机 100 步的性能

四机一致版 100 步平均 **207.171 秒/步**，第 3–100 步为 **196.062 秒/步**。同机原生只跑了 10 步。第 6–10 步整步均值低 8.37%，但同时去掉两版第 9 步后变为高 3.49%。Rollout 耗时增加 13.41%，同期输出量增加 15.32%，输出吞吐提高 1.68%。这五步不足以确认稳定加速。

| 第 1–60 步，含首步 | RL 整步（秒） | Rollout（秒） | Actor（秒） | 权重同步（秒） |
|---|---:|---:|---:|---:|
| 12/20 八机原生 | 274.524 | 65.197 | 117.338 | 37.380 |
| 12/22 四机一致 | 226.466 | 79.355 | 106.553 | 24.055 |

八机第 21、41 步包含保存开销。保留这两步时四机整步用时低 17.51%，两版同时去掉后低 3.40%。两次的 PP、引擎数和生成长度不同，跨拓扑结果不能用于估算代码提速。[完整窗口与复算方法](experiments/2026-12-22_01_glm53-45l-288e_4node-pytorch-100/README.md#performance)

<a id="perf2k"></a>

### 12/26 四机固定输出 2K 性能对比

同一组 32 卡、同一初始权重、逐步匹配输入。每版运行 10 步，每条回答实际生成 2,048 token。下表取第 6–10 步算术均值，单位为秒/步。变化按未舍入的均值计算。

| 版本 | RL 整步 | Rollout | Actor 训练 | 权重同步 |
|---|---:|---:|---:|---:|
| 基线，含 SGLang PR #56222 | 278.616 | 77.697 | 140.358 | 43.880 |
| 训推一致最终版，PyTorch 采样 | 266.947 | 84.001 | 131.952 | 33.180 |
| 相对基线 | **−4.19%** | **+8.11%** | −5.99% | −24.39% |

整步和 Rollout 均通过耗时增幅 ≤10% 的要求。整步平均减少 11.669 秒，其中权重同步减少 10.700 秒。两版先后运行，不能把全部差异归因于代码。两版各 10 步梯度均非零，一致版 10 步独立重算的 logpdiff 均严格为 0。固定长度对照不评估自然回答精度。

[版本与负载](experiments/2026-12-26_01_glm53-45l-288e_4node-fixed-2k/README.md) · [20 条逐步记录](experiments/2026-12-26_01_glm53-45l-288e_4node-fixed-2k/steps.csv) · [复算方法](experiments/2026-12-26_01_glm53-45l-288e_4node-fixed-2k/README.md#verify)

<a id="quality"></a>

## 精度与训推一致性时间线

独立评分按正确数及总数列示。`raw_reward` 是该批训练回复的原始得分均值。`logpdiff` 衡量同一生成轨迹上训练重算与推理返回的 logprob 差异。

| 日期 / 实验 | 模型结构 | 并行配置（训练 / 推理） | 长度上限与批量 | 答题得分或训练奖励 | 训推一致性 |
|---|---|---|---|---|---|
| [11/16 · 四层合成文本验收](https://github.com/RuiningWANG/zero_mismatch_logs/tree/main/experiments/2026-11-16_01_glm53-4l-288e_synthetic-parity) | 4 层 288E，减层 | 2 卡 · PP1/DP2/EP2 · 1×(TP1/ADP1/EP1) | 256/24/1,024 与 640/64/1,024 · 2×2=4 | 合成文本验收 | 704 回复 token 零位差 |
| [11/18 · 独立评分及长序列验收](https://github.com/RuiningWANG/zero_mismatch_logs/tree/main/experiments/2026-11-18_02_glm53-45l-16e_quality-and-parity) | 45 层 16E，减专家 | 8 卡 · PP4/DP2/EP2 · 1×(TP8/ADP1/EP1) | 1,024/2,048/4,096 · 评测 173×8=1,384／轮，RL 8×8=64 | 原生 532、565、559／1,384。一致版 581/1,384（41.9798%），较最低原生轮 +3.5405 个百分点 | 28,453 token 零位差，KDA 合批复验 22,996 token 零位差 |
| [11/19 · 16 专家长跑](https://github.com/RuiningWANG/zero_mismatch_logs/tree/main/experiments/2026-11-19_01_glm53-45l-16e_c2-long-rl) | 45 层 16E，减专家 | 8 卡 · PP4/DP2/EP2 · 1×(TP8/ADP1/EP1) | 1,024 / 2,048 / 4,096 · 8×8=64 | — | 220/220 步 logpdiff=0，2,565,205 token 零位差 |
| [11/20 · 调优版在线和固定回放](https://github.com/RuiningWANG/zero_mismatch_logs/tree/main/experiments/2026-11-20_01_glm53-45l-16e_fixed-replay-tuning) | 45 层 16E，减专家 | 8 卡 · PP4/DP2/EP2 · 1×(TP8/ADP1/EP1) | 1,024 / 2,048 / 4,096 · 8×8=64 | — | 在线两步 19,104 token 零位差。固定轨迹 23,770 token 评分逐位一致 |
| [11/23 · Top32 三题独立评分](https://github.com/RuiningWANG/zero_mismatch_logs/tree/main/experiments/2026-11-23_01_glm53-45l-32e_paired-quality) | 45 层 32E，减专家 | 仅推理 · 每版 2 卡 · 1×(TP2/ADP2/EP2) | 回复上限 2,048，上下文 4,096 · 3×1=3／版 | 两版 0/3，均为已知失败题 | — |
| [11/23 · Top32 三步 RL](https://github.com/RuiningWANG/zero_mismatch_logs/tree/main/experiments/2026-11-23_02_glm53-45l-32e_four-engine-rl) | 45 层 32E，减专家 | 8 卡 · PP4/DP2/EP2 · 4×(TP2/ADP2/EP2) | 2,048 / 2,048 / 4,096 · 16×8=128 | 384 条原始奖励均为 0，另用诊断奖励验证更新 | 727,902 token 零位差 |
| [11/24 · 双机全量冻结前向](https://github.com/RuiningWANG/zero_mismatch_logs/tree/main/experiments/2026-11-24_01_glm53-45l-288e_dual-ep16-frozen) | 45 层 288E，全量 | 16 卡 · PP1/DP16/EP16 · 1×(TP16/ADP16/EP16) | 2,048 / 2,048 / 4,096 · 16×8=128 | 冻结轨迹评分 | 155,095 token 零位差 |
| [11/25 · 旧基线八机独立评分](https://github.com/RuiningWANG/zero_mismatch_logs/tree/main/experiments/2026-11-25_01_glm53-45l-288e_8node-quality-online) | 45 层 288E，全量 | 仅推理 · 64 卡 · 4×(TP16/ADP16/EP16) | 2,048 / 2,048 / 4,096 · 评测 601×1=601／版 | 422/601（70.2163%）→ 425/601（70.7155%），+0.4992 个百分点 | 一致版在线三步 logpdiff=0 |
| [11/26 · 新基线双机在线](https://github.com/RuiningWANG/zero_mismatch_logs/tree/main/experiments/2026-11-26_01_glm53-45l-288e_release-dual-pp1) | 45 层 288E，全量 | 16 卡 · PP1/DP16/EP16 · 1×(TP16/ADP16/EP16) | 2,048 / 2,048 / 4,096 · 16×2=32 | 三步 raw_reward 0.75000、0.71875、0.68750 | 3/3 步 logpdiff=0，113,952 token 零位差 |
| [11/27 · 新基线八机独立评分](https://github.com/RuiningWANG/zero_mismatch_logs/tree/main/experiments/2026-11-27_01_glm53-45l-288e_8node-quality) | 45 层 288E，全量 | 仅推理 · 64 卡 · 4×(TP16/ADP16/EP16) · 共享专家 TP1 | 2,048 / 2,048 / 4,096 · 评测 601×1=601／版 | 455/601（75.7072%）→ 454/601（75.5408%），−0.1664 个百分点 | 独立答题验收通过 |
| [11/27 · 共享专家 TP16 候选](https://github.com/RuiningWANG/zero_mismatch_logs/tree/main/experiments/2026-11-27_01_glm53-45l-288e_8node-quality) | 45 层 288E，全量 | 仅推理 · 64 卡 · 4×(TP16/ADP16/EP16) · 共享专家 TP16 | 2,048 / 2,048 / 4,096 · 评测 601×1=601／版 | 447/601（74.3760%） | 分片不同，单列得分 |
| [11/27 · 八机在线正式验收](https://github.com/RuiningWANG/zero_mismatch_logs/tree/main/experiments/2026-11-27_02_glm53-45l-288e_8node-online-aligned) | 45 层 288E，全量 | 64 卡 · PP4/DP16/EP16 · 4×(TP16/ADP16/EP16) | 2,048 / 2,048 / 4,096 · 16×8=128 | — | 3/3 步 logpdiff=0，464,535 token 零位差 |
| [11/30 · 四卡固定负载](https://github.com/RuiningWANG/zero_mismatch_logs/tree/main/experiments/2026-11-30_01_glm53-4l-288e_4card-module-ablation) | 4 层 288E，减层 | 4 卡 · PP2/DP2/EP2 · 2×(TP2/ADP2/EP2) | 2,048 / 固定 512 / 4,096 · 4×8=32 | raw_reward=0 | 一致版 4/4 步 logpdiff=0 |
| [12/01 · KDA 最终版交错 / 诊断回归](https://github.com/RuiningWANG/zero_mismatch_logs/tree/main/experiments/2026-12-01_01_glm53-4l-288e_kda-slot-optimization) | 4 层 288E，减层 | 4 卡 · PP2/DP2/EP2 · 2×(TP2/ADP2/EP2) | 2,048 / 固定 512 / 4,096 · 4×8=32 | 固定 Geo3K 负载 raw_reward=0 | 交错 8 步及非零梯度诊断 3 步 logpdiff=0 |
| [12/01 · KDA 最终版独立复测](https://github.com/RuiningWANG/zero_mismatch_logs/tree/main/experiments/2026-12-01_02_glm53-4l-288e_kda-warm-recheck) | 4 层 288E，减层 | 4 卡 · PP2/DP2/EP2 · 2×(TP2/ADP2/EP2) | 2,048 / 固定 512 / 4,096 · 4×8=32 | 固定 Geo3K 负载 raw_reward=0 | 5/5 步 logpdiff=0 |
| [12/01 · 八机长跑首次启动](https://github.com/RuiningWANG/zero_mismatch_logs/tree/main/experiments/2026-12-01_05_glm53-45l-288e_8node-long-first) | 45 层 288E，全量 | 64 卡 · PP4/DP16/EP16 · 4×(TP16/ADP16/EP16) | 2,048 / 2,048 / 4,096 · 16×8=128 | 训练 raw_reward 0.5703125–0.8125 | 10/10 步 logpdiff=0 |
| [12/02 · 八机长跑再次启动](https://github.com/RuiningWANG/zero_mismatch_logs/tree/main/experiments/2026-12-02_01_glm53-45l-288e_8node-long-restart) | 45 层 288E，全量 | 64 卡 · PP4/DP16/EP16 · 4×(TP16/ADP16/EP16) | 2,048 / 2,048 / 4,096 · 16×8=128 | 训练 raw_reward 0.5703125–0.8125 | 10/10 步 logpdiff=0 |
| [12/02 · 四卡模块消融首组](https://github.com/RuiningWANG/zero_mismatch_logs/tree/main/experiments/2026-12-02_02_glm53-4l-288e_4card-2k-ablation-partial) | 4 层 288E，减层 | 4 卡 · PP2/DP2/EP2 · 2×(TP2/ADP2/EP2) | 2,048 / 固定 2,048 / 4,096 · 16×8=128 | raw_reward=0，原生未完成配对 | 5/5 步 logpdiff=0 |
| [12/03 · 四卡固定 2K](https://github.com/RuiningWANG/zero_mismatch_logs/tree/main/experiments/2026-12-03_01_glm53-4l-288e_4card-fixed-2k) | 4 层 288E，减层 | 4 卡 · PP2/DP2/EP2 · 2×(TP2/ADP2/EP2) | 2,048 / 固定 2,048 / 4,096 · 16×8=128 | 两版 raw_reward=0 | 一致版 4/4 步 logpdiff=0，原生约 0.0117 |
| [12/03 · 四卡自然生成](https://github.com/RuiningWANG/zero_mismatch_logs/tree/main/experiments/2026-12-03_02_glm53-4l-288e_4card-natural-2k) | 4 层 288E，减层 | 4 卡 · PP2/DP2/EP2 · 2×(TP2/ADP2/EP2) | 2,048 / 2,048 / 4,096 · 16×8=128 | 两版 raw_reward=0，日志抽样各 0/6 给出终答 | 一致版 4/4 步 logpdiff=0，原生约 0.0117 |
| [12/03 · 双机在线验证](https://github.com/RuiningWANG/zero_mismatch_logs/tree/main/experiments/2026-12-03_03_glm53-45l-288e_dual-pp1-online-eval) | 45 层 288E，全量，仅更新 mHC 和 LM Head | 16 卡 · PP1/DP16/EP16 · 1×(TP16/ADP16/EP16) | 2,048/2,048/4,096 · RL 16×8=128，验证 200×8=1,600 | 验证在 1,246/1,600 条后停止，未出完整得分。训练 raw_reward 0.7421875、0.6796875 | 2/2 步 logpdiff=0，梯度范数 0.06411431、0.05075313 |
| [12/03–04 · 八机五步正式复测](https://github.com/RuiningWANG/zero_mismatch_logs/tree/main/experiments/2026-12-03_04_glm53-45l-288e_8node-five-step) | 45 层 288E，全量 | 64 卡 · PP4/DP16/EP16 · 4×(TP16/ADP16/EP16) | 2,048 / 2,048 / 4,096 · 16×8=128 | 后四步 raw_reward 均值 0.654297 → 0.658203，独立评测未开启 | 一致版 5/5 步 logpdiff=0，原生后四步均值 0.005452 |
| [12/20 · 八机基线（含 PR #56222）](experiments/2026-12-20_01_glm53-45l-288e_4node-vs-8node/README.md#quality) | 45 层 288E，全量 | 64 卡 · PP4/DP16/EP16 · 4×(TP16/ADP16/EP16) | 2,048 / 2,048 / 4,096 · 16×8=128 | 前 32 步训练 reward 69.04%（2,828/4,096） | 0/32 步 logpdiff=0，均值 0.005661 |
| [12/21 · 四机最终一致版（KDA 反向修复）](experiments/2026-12-20_01_glm53-45l-288e_4node-vs-8node/README.md#quality) | 45 层 288E，全量 | 32 卡 · PP2/DP16/EP16 · 2×(TP16/ADP16/EP16) | 2,048 / 2,048 / 4,096 · 16×8=128 | 前 32 步训练 reward 75.66%（3,099/4,096） | 32/32 步 logpdiff=0 |
| [12/21 · 双机原生版（含 PR #56222）](experiments/2026-12-21_01_glm53-45l-288e_dual-pp1-geo3k-validation/README.md) | 45 层 288E，仅更新 mHC 与输出层 | 16 卡 · PP1/DP16/EP16 · 1×(TP16/ADP16/EP16) | 2,048 / 2,048 / 4,096 · 验证 200×8 | 训练 10 步后正确率 65.0625%（1,041/1,600） | 训练 0/10 步 logpdiff=0 |
| [12/21 · 双机修复一致版](experiments/2026-12-21_01_glm53-45l-288e_dual-pp1-geo3k-validation/README.md) | 45 层 288E，仅更新 mHC 与输出层 | 16 卡 · PP1/DP16/EP16 · 1×(TP16/ADP16/EP16) | 2,048 / 2,048 / 4,096 · 验证 200×8 | 训练 10 步后正确率 66.5625%（1,065/1,600） | 训练 10/10 步 logpdiff=0 |
| [12/22 · 四机原生版，含 PR #56222](experiments/2026-12-22_01_glm53-45l-288e_4node-pytorch-100/README.md#quality) | 45 层 288E，全量 | 32 卡 · PP2/DP16/EP16 · 2×(TP16/ADP16/EP16) | 2,048 / 2,048 / 4,096 · 16×8=128 | 前 10 步训练 reward 72.11%（923/1,280） | 0/10 步 logpdiff=0，均值 0.005751 |
| [12/22 · 四机一致版，同步号对照](experiments/2026-12-22_01_glm53-45l-288e_4node-pytorch-100/README.md#quality) | 45 层 288E，全量 | 32 卡 · PP2/DP16/EP16 · 2×(TP16/ADP16/EP16) | 2,048 / 2,048 / 4,096 · 16×8=128 | 前 10 步训练 reward 70.63%（904/1,280） | 10/10 步 logpdiff=0 |
| [12/22 · 四机一致版，自然采样全程](experiments/2026-12-22_01_glm53-45l-288e_4node-pytorch-100/README.md#quality) | 45 层 288E，全量 | 32 卡 · PP2/DP16/EP16 · 2×(TP16/ADP16/EP16) | 2,048 / 2,048 / 4,096 · 16×8=128 | 100 步训练 reward 82.36%（10,542/12,800） | **100/100 步 logpdiff=0** |

<a id="quality32"></a>

### 12/20–21 的 32 步训练趋势

两版各统计 32 步、4,096 条回答。**一致版 32 步的 logpdiff 均严格等于零，在线训练 reward 高 6.62 个百分点。** 这两次运行均未启用独立验证集，尚不能判断泛化精度是否提升。训练奖励、梯度和损失统计均包含第 21 步。

| 指标 | 基线 · 8 机 | 一致版 · 4 机 |
|---|---:|---:|
| 训练 reward | 69.04% | 75.66% |
| 截断率 | 26.64% | 18.80% |
| grad_norm 中位数 | 0.169662 | 0.264589 |
| 触发梯度裁剪 | 0 / 32 | 0 / 32 |
| train_loss 均值 | −0.011752 | −0.013358 |
| logpdiff 严格为零的步数 | 0 / 32 | 32 / 32 |

![八机基线与四机一致版前 32 步的 reward、grad_norm 与 train_loss 趋势](experiments/2026-12-20_01_glm53-45l-288e_4node-vs-8node/trends.png)

- [KDA 反向修复与回归](experiments/2026-12-20_01_glm53-45l-288e_4node-vs-8node/README.md#kda) 说明为什么前向分数相同仍可能出现异常梯度，以及如何验证修复。
- [采样种子和回复长度](experiments/2026-12-20_01_glm53-45l-288e_4node-vs-8node/README.md#sampling) 区分引擎种子、请求种子与数据打乱，并列出思考段和最终回答的配对观察。
- [第 18 步为何出现零梯度](experiments/2026-12-20_01_glm53-45l-288e_4node-vs-8node/README.md#quality) 结合每题 8 条回复的组内奖励解释。

<a id="quality100"></a>

### 12/22 四机一致版与 12/20 八机基线

| 运行与区间 | 训练 Reward | 截断率 | 回答均长（token） | logpdiff 均值 | grad_norm 均值 |
|---|---:|---:|---:|---:|---:|
| 八机基线 · 第 1–60 步 | 75.89% | 18.67% | 1,185.1 | 0.005852 | 0.171895 |
| 四机一致版 · 第 1–60 步 | 78.97% | 15.38% | 860.5 | 0 | 0.231280 |
| 四机一致版 · 第 1–100 步 | 82.36% | 10.31% | 702.5 | 0 | 0.257721 |

前 60 步每版各 7,680 条回答，一致版训练奖励高 3.09 个百分点，截断率低 3.29 个百分点，回答平均短 324.6 个 token。差值按未舍入均值计算。相同四机配置下，前 10 步一致版奖励低 1.48 个百分点。本轮 100 步训练未评测独立验证集。[12 月 21 日的验证成绩](experiments/2026-12-21_01_glm53-45l-288e_dual-pp1-geo3k-validation/README.md)来自另一组只更新 mHC 和输出层的双机实验。

四机一致版有 99 步梯度非零。第 72 步的 16 题全部组内同分，13 题全对、3 题全错。[原始分组记录](experiments/2026-12-22_01_glm53-45l-288e_4node-pytorch-100/logs/driver.log#L30925-L30991) · [采样和代码修改](experiments/2026-12-22_01_glm53-45l-288e_4node-pytorch-100/README.md#changes) · [复算](experiments/2026-12-22_01_glm53-45l-288e_4node-pytorch-100/verify.py)

<details>
<summary>展开 100 步与 60 步的五项训练曲线及均值表</summary>

![训练奖励、截断率、回答均长、logpdiff 和梯度范数](experiments/2026-12-22_01_glm53-45l-288e_4node-pytorch-100/trends.png)

</details>

## 减层固定512负载模块消融结论

四卡运行 4 层、288 专家模型，每条 Geo3K 回复固定生成 512 token。首轮各组单独启用对应模块的改动，取第 1–3 步 `perf/step_time` 均值，与同轮原生基线比较。正值表示整步变慢，负值表示整步变快。

| 模块或归因项 | RL 整步耗时相对原生 |
|---|---:|
| 视觉编码器 ViT | -7.77% |
| Attention | +49.89% |
| FFN / MoE | -6.79% |
| mHC 与残差 | -1.85% |
| LM Head | -3.00% |
| 采样与 logprob | -2.64% |
| 跨模块交互及未独立归因的差额 | +27.49% |

首轮 Attention 的整步耗时增幅最大。最后一行是完整一致版的整步增量减去六项独立消融增量之和，包含模块交互与运行波动。 [首轮消融记录](experiments/2026-11-30_01_glm53-4l-288e_4card-module-ablation/README.md)

12 月 1 日复测中，采用优化后的 KDA 路径，Attention 整组相对该轮原生基线的整步耗时增加 **4.59%**。 [Attention 复测记录](experiments/2026-12-01_03_glm53-4l-288e_attention-ablation-recheck/README.md)

## 归档说明

早期发布副本保留服务器路径，密码和凭据隐藏。12 月 20–21 日的对照仅发布所选参数、数值、图表、文件指纹及复算脚本。各实验的文件清单分别记录原始和发布副本的 SHA-256。各目录的 `README.md` 列出当前可取得的日志、脚本、输出、图和报告。站点专用命令需结合实际机器地址和依赖路径使用。

[12/22 归档](experiments/2026-12-22_01_glm53-45l-288e_4node-pytorch-100/README.md#evidence) 提供保持行号的脱敏主日志、四个节点的启动记录、参数与脚本、摘要和复算工具。机时和平台依赖见[脚本说明](experiments/2026-12-22_01_glm53-45l-288e_4node-pytorch-100/README.md#launch)。

[原始时间线（截至 12/04）](HISTORY.md) · [全部实验目录](experiments/) · [机器可读索引](index.json)
