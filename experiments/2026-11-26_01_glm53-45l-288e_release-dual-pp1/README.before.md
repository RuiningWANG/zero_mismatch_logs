# GLM-5.3 Flash 新基线训推一致性适配

交付目录为 `/mnt/share/w00876333/glm5.3/new_base_zero_mismatch_1125`。完整源码在 `src`，与本次适配有关的 BI、Ray 和内存卸载组件在 `dependencies`。八机启动脚本在 `script`。运行时使用新基线配套的 Conda、CANN 和已安装的 `sgl_kernel_npu`，项目的一致性逻辑随完整源码加载。

| 有效代码 | 旧基线 | 新基线 |
|---|---|---|
| Slime | `full_laryer_zero_mismatch_1124/slime` 工作树快照 | `src/slime-ascend/slime`，HEAD `00230407f1d1609c1bdfcace93358a0869232ec1` |
| SGLang | `ec617fb315d2d8b7f1ab6152eb99ea07bcaa4f5f` | `ce1d3470350a42edc3a2b4c95dc7bd2d8ae13017` |
| Megatron-LM | `2715c3d1b86dc04f48c7375bfd3736ecb2fabfee` | `8e3b7a068d6c7db08027597258a19736d8aa2439` |
| MegatronAdaptor、TransformerEngineNPU | `f710cd34`、`fd09a928` | 同上 |

| 模块 | 基线差异 | 一致性适配 |
|---|---|---|
| Slime 与 Megatron | 新增融合 Q/KV 投影、VPP 层号和流水线 shape 处理、router/权重归并及 NPU 稀疏注意力路径 | 保留融合投影、VPP 与新的原生 SFA 反向。八机一致性分支通过模型 builder 选择 EP16 专家类和 512/1024 分块，保留该分支的原生 Megatron 反向来源 |
| KDA | SGLang 重构 dispatcher、卷积和缓存元数据，增加 prefill 图路径 | 在新后端接入逐序列卷积、递推和 FP32 缓存快照。训练继续采用一致的前向值并由新基线的原生路径反传 |
| K-pool / radix | 旧 NPU K-pool 文件和独立 Mamba radix 类退出主路径。Index 选择、尾缓存写入改用 `sgl_kernel_npu`，前缀状态由统一缓存组件管理 | 训练和推理共用新版 PoolKeyIndexer，统一投影与权重舍入。常规解码改用在线 softmax 缓存写入，Mamba 组件仅接收完整压缩页的检查点 |
| MoE 和 mHC | 归约迁入 FFN layer boundary。NPU expert runner、SwiGLU 与 routed/shared 合并行为更新 | 在新 FFN 边界做 EP16 源 rank 顺序 FP32 累加。对齐分支保持 SwiGLU 及 routed/shared BF16 舍入边界 |
| Logprob 和 BI | 新基线保留 FIA `.out` 和图处理，采样实现新增 Ascend 分支 | 保留 release 图接口和 seed 采样。共享 BI log-softmax 与末层 mean，训练从自身 logits 计算 token logprob |
| 启动与内存 | release 的原入口默认为 8 卡、16 专家、PP4/CP2/EP2、推理 TP8、R3 开启 | 交付独立八机全层入口。Ray 信号兼容写入随包 Ray 源码，TMS 可分页 CPU 备份使用 release CANN 重新构建 |

默认使用 45 层、288 专家的 `/mnt/weight/GLM-5.3-Flash-BF16` 和 Geo3K。训练使用 TP1 / PP4 / CP1 / DP16 / EP16 / ETP1，分层 12/11/11/11。推理使用四个 16 卡引擎，每个引擎 TP16 / Attention DP16 / EP16，模型副本 DP1。八机一致性入口开启 deterministic level 3 和 `--use-rollout-logprobs`，R3 与 `--check-weight-update-equal` 关闭。默认运行三轮。

推理使用 512-token 缓存页和检查点间隔。prefill 总预算为 8192，Attention DP16 分摊后每 rank 为 512，满足缓存页约束。模型上下文上限为 4096，训练打包预算为 4096。Prefill 使用 eager 路径，decode 保留图模式。

在服务器上查看参数和输入，或在之后的可用时段使用同一 run-id 在八个节点执行启动命令。

```bash
ROOT=/mnt/share/w00876333/glm5.3/new_base_zero_mismatch_1125
bash "$ROOT/script/run-glm5.3-flash-300B-8nodes-geo3k-npu.sh" --print-command
bash "$ROOT/script/run-glm5.3-flash-300B-8nodes-geo3k-npu.sh" --check
NUM_ROLLOUT=3 bash "$ROOT/script/run-glm5.3-flash-300B-8nodes-geo3k-npu.sh" --run-id release_full288_try1
```

`validation/baseline_diff.json` 列出修改前的旧、新基线文件差异。 `source_changes.json` 记录本次适配位置与 SHA256。 `validation/RESULT.json` 保存完整检查状态。双机同批复算与八机 PP4 的验收状态分别记录。

## 双机 Geo3K 验收

两台 8 卡服务器已通过 45 层、288 专家全量 BF16 的 Geo3K 同批复算。32 个样本的 1,024 个生成 token 均逐位一致，`logpdiff=0`。验证范围为双机 PP1 冻结策略前向。

[双机验收记录](validation/20261126_dual_ep16/双机训推一致性验收.md)
