# Top32 四引擎三步更新

本地归档保留了实际启动命令、阶段计时和逐样本审计，当前无独立全量 Ray driver 文件。

index.json 记录原始文件和发布副本的 SHA-256。发布副本遮盖 177.x.x.1 型节点地址的第一段和末段，并隐藏凭据。服务器路径保持原样。

| 文件 | 内容 |
|---|---|
| [audit/diagnostic-rewards.jsonl](audit/diagnostic-rewards.jsonl) | 逐条输出或评分回执 |
| [audit/optimizer-weight-rank-0.jsonl](audit/optimizer-weight-rank-0.jsonl) | 逐条输出或评分回执 |
| [audit/optimizer-weight-rank-1.jsonl](audit/optimizer-weight-rank-1.jsonl) | 逐条输出或评分回执 |
| [audit/optimizer-weight-rank-2.jsonl](audit/optimizer-weight-rank-2.jsonl) | 逐条输出或评分回执 |
| [audit/optimizer-weight-rank-3.jsonl](audit/optimizer-weight-rank-3.jsonl) | 逐条输出或评分回执 |
| [audit/optimizer-weight-rank-4.jsonl](audit/optimizer-weight-rank-4.jsonl) | 逐条输出或评分回执 |
| [audit/optimizer-weight-rank-5.jsonl](audit/optimizer-weight-rank-5.jsonl) | 逐条输出或评分回执 |
| [audit/optimizer-weight-rank-6.jsonl](audit/optimizer-weight-rank-6.jsonl) | 逐条输出或评分回执 |
| [audit/optimizer-weight-rank-7.jsonl](audit/optimizer-weight-rank-7.jsonl) | 逐条输出或评分回执 |
| [audit/strict-actor-audit-rank-6.jsonl](audit/strict-actor-audit-rank-6.jsonl) | 逐条输出或评分回执 |
| [audit/strict-actor-audit-rank-7.jsonl](audit/strict-actor-audit-rank-7.jsonl) | 逐条输出或评分回执 |
| [check_nonzero.py](check_nonzero.py) | 实验工具 |
| [command.sh](command.sh) | 启动脚本或实际命令 |
| [config-receipt.json](config-receipt.json) | 结构化记录 |
| [diagnostic_hooks.py](diagnostic_hooks.py) | 实验工具 |
| [final-state.json](final-state.json) | 结构化记录 |
| [reports/GLM5.3-flash报告1123.md](reports/GLM5.3-flash%E6%8A%A5%E5%91%8A1123.md) | 报告 |
| [run-glm53-single-node-eight-sim.sh](run-glm53-single-node-eight-sim.sh) | 启动脚本或实际命令 |
| [submission.json](submission.json) | 结构化记录 |
| [verification.json](verification.json) | 结构化记录 |
| [verify_sim_run.py](verify_sim_run.py) | 实验工具 |
| [三步非零梯度与训推一致性.md](%E4%B8%89%E6%AD%A5%E9%9D%9E%E9%9B%B6%E6%A2%AF%E5%BA%A6%E4%B8%8E%E8%AE%AD%E6%8E%A8%E4%B8%80%E8%87%B4%E6%80%A7.md) | 报告 |
| [阶段性能计时.json](%E9%98%B6%E6%AE%B5%E6%80%A7%E8%83%BD%E8%AE%A1%E6%97%B6.json) | 结构化记录 |
