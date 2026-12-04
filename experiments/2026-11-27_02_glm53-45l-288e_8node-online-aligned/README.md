# 八机三步正式验收

index.json 记录原始文件和发布副本的 SHA-256。发布副本遮盖 177.x.x.1 型节点地址的第一段和末段，并隐藏凭据。服务器路径保持原样。

| 文件 | 内容 |
|---|---|
| [command.sh](command.sh) | 启动脚本或实际命令 |
| [job-driver-glm53-full-20261127_align8_sharedtp1_fastio_first3_02.log](job-driver-glm53-full-20261127_align8_sharedtp1_fastio_first3_02.log) | 原始日志 |
| [launch_snapshot/script/env.sh](launch_snapshot/script/env.sh) | 启动脚本或实际命令 |
| [launch_snapshot/script/launch_common.sh](launch_snapshot/script/launch_common.sh) | 启动脚本或实际命令 |
| [launch_snapshot/script/run-aligned-quality-fp32head-fixed-once.sh](launch_snapshot/script/run-aligned-quality-fp32head-fixed-once.sh) | 启动脚本或实际命令 |
| [launch_snapshot/script/run-aligned-quality-fp32head-once.sh](launch_snapshot/script/run-aligned-quality-fp32head-once.sh) | 启动脚本或实际命令 |
| [launch_snapshot/script/run-aligned-quality-once.sh](launch_snapshot/script/run-aligned-quality-once.sh) | 启动脚本或实际命令 |
| [launch_snapshot/script/run-aligned-quality-sharedtp1-once.sh](launch_snapshot/script/run-aligned-quality-sharedtp1-once.sh) | 启动脚本或实际命令 |
| [launch_snapshot/script/run-alignment-three-steps.sh](launch_snapshot/script/run-alignment-three-steps.sh) | 启动脚本或实际命令 |
| [launch_snapshot/script/run-first3-save-fp32fixed.sh](launch_snapshot/script/run-first3-save-fp32fixed.sh) | 启动脚本或实际命令 |
| [launch_snapshot/script/run-first3-save-sharedtp1-fastio.sh](launch_snapshot/script/run-first3-save-sharedtp1-fastio.sh) | 启动脚本或实际命令 |
| [launch_snapshot/script/run-first3-save-sharedtp1-fixedckpt.sh](launch_snapshot/script/run-first3-save-sharedtp1-fixedckpt.sh) | 启动脚本或实际命令 |
| [launch_snapshot/script/run-first3-save-sharedtp1.sh](launch_snapshot/script/run-first3-save-sharedtp1.sh) | 启动脚本或实际命令 |
| [launch_snapshot/script/run-glm5.3-flash-300B-2nodes-geo3k-npu.sh](launch_snapshot/script/run-glm5.3-flash-300B-2nodes-geo3k-npu.sh) | 启动脚本或实际命令 |
| [launch_snapshot/script/run-glm5.3-flash-300B-8nodes-geo3k-long150-fp32fixed.sh](launch_snapshot/script/run-glm5.3-flash-300B-8nodes-geo3k-long150-fp32fixed.sh) | 启动脚本或实际命令 |
| [launch_snapshot/script/run-glm5.3-flash-300B-8nodes-geo3k-long150-sharedtp1-fixedckpt.sh](launch_snapshot/script/run-glm5.3-flash-300B-8nodes-geo3k-long150-sharedtp1-fixedckpt.sh) | 启动脚本或实际命令 |
| [launch_snapshot/script/run-glm5.3-flash-300B-8nodes-geo3k-long150-sharedtp1-memeff.sh](launch_snapshot/script/run-glm5.3-flash-300B-8nodes-geo3k-long150-sharedtp1-memeff.sh) | 启动脚本或实际命令 |
| [launch_snapshot/script/run-glm5.3-flash-300B-8nodes-geo3k-long150-sharedtp1.sh](launch_snapshot/script/run-glm5.3-flash-300B-8nodes-geo3k-long150-sharedtp1.sh) | 启动脚本或实际命令 |
| [launch_snapshot/script/run-glm5.3-flash-300B-8nodes-geo3k-long150.sh](launch_snapshot/script/run-glm5.3-flash-300B-8nodes-geo3k-long150.sh) | 启动脚本或实际命令 |
| [launch_snapshot/script/run-glm5.3-flash-300B-8nodes-geo3k-npu.sh](launch_snapshot/script/run-glm5.3-flash-300B-8nodes-geo3k-npu.sh) | 启动脚本或实际命令 |
| [launch_snapshot/script/run-glm53-eval-aligned-fp32head-fixed.sh](launch_snapshot/script/run-glm53-eval-aligned-fp32head-fixed.sh) | 启动脚本或实际命令 |
| [launch_snapshot/script/run-glm53-eval-aligned-fp32head.sh](launch_snapshot/script/run-glm53-eval-aligned-fp32head.sh) | 启动脚本或实际命令 |
| [launch_snapshot/script/run-glm53-eval-aligned-sharedtp1.sh](launch_snapshot/script/run-glm53-eval-aligned-sharedtp1.sh) | 启动脚本或实际命令 |
| [launch_snapshot/script/run-glm53-eval-aligned.sh](launch_snapshot/script/run-glm53-eval-aligned.sh) | 启动脚本或实际命令 |
| [launch_snapshot/script/run-long150-fp32fixed.sh](launch_snapshot/script/run-long150-fp32fixed.sh) | 启动脚本或实际命令 |
| [launch_snapshot/script/run-long150-sharedtp1-fastio.sh](launch_snapshot/script/run-long150-sharedtp1-fastio.sh) | 启动脚本或实际命令 |
| [launch_snapshot/script/run-long150-sharedtp1-fixedckpt.sh](launch_snapshot/script/run-long150-sharedtp1-fixedckpt.sh) | 启动脚本或实际命令 |
| [launch_snapshot/script/run-long150-sharedtp1-memeff.sh](launch_snapshot/script/run-long150-sharedtp1-memeff.sh) | 启动脚本或实际命令 |
| [launch_snapshot/script/run-long150-sharedtp1.sh](launch_snapshot/script/run-long150-sharedtp1.sh) | 启动脚本或实际命令 |
| [launch_snapshot/script/run-long150.sh](launch_snapshot/script/run-long150.sh) | 启动脚本或实际命令 |
| [reports/GLM5.3-flash报告1130.md](reports/GLM5.3-flash%E6%8A%A5%E5%91%8A1130.md) | 报告 |
| [step-summary.json](step-summary.json) | 结构化记录 |
| [verification/checkpoint2-structural-verification.json](verification/checkpoint2-structural-verification.json) | 结构化记录 |
| [verification/strict-token-comparison-step0.json](verification/strict-token-comparison-step0.json) | 结构化记录 |
| [verification/strict-token-comparison-step1.json](verification/strict-token-comparison-step1.json) | 结构化记录 |
| [verification/strict-token-comparison.json](verification/strict-token-comparison.json) | 结构化记录 |
| [八机全层验收与性能报告_1126.md](%E5%85%AB%E6%9C%BA%E5%85%A8%E5%B1%82%E9%AA%8C%E6%94%B6%E4%B8%8E%E6%80%A7%E8%83%BD%E6%8A%A5%E5%91%8A_1126.md) | 报告 |
