# 单机自然生成三步对照

index.json 记录原始文件和发布副本的 SHA-256。发布副本遮盖 177.x.x.1 型节点地址的第一段和末段，并隐藏凭据。服务器路径保持原样。

| 文件 | 内容 |
|---|---|
| [aligned/api-log-snapshot.json](aligned/api-log-snapshot.json) | 结构化记录 |
| [aligned/jobs/20261118_114457_rack09os3_aa7G9Q/command.sh](aligned/jobs/20261118_114457_rack09os3_aa7G9Q/command.sh) | 启动脚本或实际命令 |
| [aligned/jobs/20261118_114457_rack09os3_aa7G9Q/ray-driver.log](aligned/jobs/20261118_114457_rack09os3_aa7G9Q/ray-driver.log) | 原始日志 |
| [aligned/run-summary.json](aligned/run-summary.json) | 结构化记录 |
| [native/api-log-snapshot.json](native/api-log-snapshot.json) | 结构化记录 |
| [native/jobs/20261118_105820_rack09os3_VvLcy3/command.sh](native/jobs/20261118_105820_rack09os3_VvLcy3/command.sh) | 启动脚本或实际命令 |
| [native/jobs/20261118_105820_rack09os3_VvLcy3/ray-driver.log](native/jobs/20261118_105820_rack09os3_VvLcy3/ray-driver.log) | 原始日志 |
| [native/run-summary.json](native/run-summary.json) | 结构化记录 |
| [native/server-info.json](native/server-info.json) | 结构化记录 |
| [aligned/rollout-summary-*.json](aligned) | 3 份逐步 Rollout 记录，完整文件名见 index.json |
| [native/rollout-summary-*.json](native) | 3 份逐步 Rollout 记录，完整文件名见 index.json |
