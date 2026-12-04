# 单机固定轨迹性能调优

index.json 记录原始文件和发布副本的 SHA-256。发布副本遮盖 177.x.x.1 型节点地址的第一段和末段，并隐藏凭据。服务器路径保持原样。

| 文件 | 内容 |
|---|---|
| [accuracy-progress.json](accuracy-progress.json) | 结构化记录 |
| [accuracy-verified.json](accuracy-verified.json) | 结构化记录 |
| [archive-manifest.json](archive-manifest.json) | 结构化记录 |
| [c2-fixed/c2-fixed-a-retry1/jobs/20261120_104707_rack09os4_poQGFq/command.sh](c2-fixed/c2-fixed-a-retry1/jobs/20261120_104707_rack09os4_poQGFq/command.sh) | 启动脚本或实际命令 |
| [c2-fixed/c2-fixed-a-retry1/jobs/20261120_104707_rack09os4_poQGFq/ray-driver.log](c2-fixed/c2-fixed-a-retry1/jobs/20261120_104707_rack09os4_poQGFq/ray-driver.log) | 原始日志 |
| [c2-fixed/native-fixed-a/jobs/20261120_112601_rack09os4_sCxORm/command.sh](c2-fixed/native-fixed-a/jobs/20261120_112601_rack09os4_sCxORm/command.sh) | 启动脚本或实际命令 |
| [c2-fixed/native-fixed-a/jobs/20261120_112601_rack09os4_sCxORm/ray-driver.log](c2-fixed/native-fixed-a/jobs/20261120_112601_rack09os4_sCxORm/ray-driver.log) | 原始日志 |
| [candidate-scoped/scoped-fixed-accuracy/jobs/20261120_141412_rack09os4_yeBBlK/ray-driver.log](candidate-scoped/scoped-fixed-accuracy/jobs/20261120_141412_rack09os4_yeBBlK/ray-driver.log) | 原始日志 |
| [candidate-scoped/scoped-fixed/jobs/20261120_123241_rack09os4_0ITbpS/command.sh](candidate-scoped/scoped-fixed/jobs/20261120_123241_rack09os4_0ITbpS/command.sh) | 启动脚本或实际命令 |
| [candidate-scoped/scoped-fixed/jobs/20261120_123241_rack09os4_0ITbpS/ray-driver.log](candidate-scoped/scoped-fixed/jobs/20261120_123241_rack09os4_0ITbpS/ray-driver.log) | 原始日志 |
| [candidate-scoped/scoped-online-gate/jobs/20261120_131536_rack09os4_gzRkgu/command.sh](candidate-scoped/scoped-online-gate/jobs/20261120_131536_rack09os4_gzRkgu/command.sh) | 启动脚本或实际命令 |
| [candidate-scoped/scoped-online-gate/jobs/20261120_131536_rack09os4_gzRkgu/ray-driver.log](candidate-scoped/scoped-online-gate/jobs/20261120_131536_rack09os4_gzRkgu/ray-driver.log) | 原始日志 |
| [candidate-selection.json](candidate-selection.json) | 结构化记录 |
| [candidate-shape-guard.json](candidate-shape-guard.json) | 结构化记录 |
| [kda-wrapper-source.json](kda-wrapper-source.json) | 结构化记录 |
| [matrix-progress-first-start-failed.json](matrix-progress-first-start-failed.json) | 结构化记录 |
| [matrix-progress.json](matrix-progress.json) | 结构化记录 |
| [matrix-verified.json](matrix-verified.json) | 结构化记录 |
| [operator-checks.json](operator-checks.json) | 结构化记录 |
| [post-tuning-checkpoint-digest.json](post-tuning-checkpoint-digest.json) | 结构化记录 |
| [post-tuning-integrity.json](post-tuning-integrity.json) | 结构化记录 |
| [reject-all-shapes-trial.json](reject-all-shapes-trial.json) | 结构化记录 |
| [scoped-performance.json](scoped-performance.json) | 结构化记录 |
| [serving-shape-guard.json](serving-shape-guard.json) | 结构化记录 |
| [source-receipt.json](source-receipt.json) | 结构化记录 |
| [全层16专家固定负载RL单步调优报告.md](%E5%85%A8%E5%B1%8216%E4%B8%93%E5%AE%B6%E5%9B%BA%E5%AE%9A%E8%B4%9F%E8%BD%BDRL%E5%8D%95%E6%AD%A5%E8%B0%83%E4%BC%98%E6%8A%A5%E5%91%8A.md) | 报告 |
| [candidate-scoped/scoped-fixed-accuracy/rollout-summary-*.json](candidate-scoped/scoped-fixed-accuracy) | 2 份逐步 Rollout 记录，完整文件名见 index.json |
| [candidate-scoped/scoped-fixed/rollout-summary-*.json](candidate-scoped/scoped-fixed) | 4 份逐步 Rollout 记录，完整文件名见 index.json |
| [candidate-scoped/scoped-online-gate/rollout-summary-*.json](candidate-scoped/scoped-online-gate) | 2 份逐步 Rollout 记录，完整文件名见 index.json |
