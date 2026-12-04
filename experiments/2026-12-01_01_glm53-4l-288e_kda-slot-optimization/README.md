# KDA 跨槽及四点历史连续写入

index.json 记录原始文件和发布副本的 SHA-256。发布副本遮盖 177.x.x.1 型节点地址的第一段和末段，并隐藏凭据。服务器路径保持原样。

| 文件 | 内容 |
|---|---|
| [GLM5.3-Flash-KDA性能优化原理与实现报告.md](GLM5.3-Flash-KDA%E6%80%A7%E8%83%BD%E4%BC%98%E5%8C%96%E5%8E%9F%E7%90%86%E4%B8%8E%E5%AE%9E%E7%8E%B0%E6%8A%A5%E5%91%8A.md) | 报告 |
| [cross-slot/KDA跨槽优化实测.md](cross-slot/KDA%E8%B7%A8%E6%A7%BD%E4%BC%98%E5%8C%96%E5%AE%9E%E6%B5%8B.md) | 报告 |
| [cross-slot/candidate.json](cross-slot/candidate.json) | 结构化记录 |
| [cross-slot/logs/slots_candidate_1201_103627/driver.log](cross-slot/logs/slots_candidate_1201_103627/driver.log) | 原始日志 |
| [cross-slot/logs/slots_reference_1201_105446/driver.log](cross-slot/logs/slots_reference_1201_105446/driver.log) | 原始日志 |
| [cross-slot/logs/slots_update_1201_110913/driver.log](cross-slot/logs/slots_update_1201_110913/driver.log) | 原始日志 |
| [cross-slot/reference.json](cross-slot/reference.json) | 结构化记录 |
| [cross-slot/run_probe.sh](cross-slot/run_probe.sh) | 启动脚本或实际命令 |
| [cross-slot/script/env.sh](cross-slot/script/env.sh) | 启动脚本或实际命令 |
| [cross-slot/script/launch_common.sh](cross-slot/script/launch_common.sh) | 启动脚本或实际命令 |
| [cross-slot/script/model.sh](cross-slot/script/model.sh) | 启动脚本或实际命令 |
| [cross-slot/script/run.sh](cross-slot/script/run.sh) | 启动脚本或实际命令 |
| [cross-slot/status.json](cross-slot/status.json) | 结构化记录 |
| [cross-slot/update.json](cross-slot/update.json) | 结构化记录 |
| [figures/GLM5.3-Flash-KDA性能优化时间线1201.png](figures/GLM5.3-Flash-KDA%E6%80%A7%E8%83%BD%E4%BC%98%E5%8C%96%E6%97%B6%E9%97%B4%E7%BA%BF1201.png) | 图表 |
| [interleaved/KDA四卡优化与原生基线复测.md](interleaved/KDA%E5%9B%9B%E5%8D%A1%E4%BC%98%E5%8C%96%E4%B8%8E%E5%8E%9F%E7%94%9F%E5%9F%BA%E7%BA%BF%E5%A4%8D%E6%B5%8B.md) | 报告 |
| [interleaved/logs/native_a_144405/command.sh](interleaved/logs/native_a_144405/command.sh) | 启动脚本或实际命令 |
| [interleaved/logs/native_a_144405/driver.log](interleaved/logs/native_a_144405/driver.log) | 原始日志 |
| [interleaved/logs/native_b_160038/command.sh](interleaved/logs/native_b_160038/command.sh) | 启动脚本或实际命令 |
| [interleaved/logs/native_b_160038/driver.log](interleaved/logs/native_b_160038/driver.log) | 原始日志 |
| [interleaved/logs/optimized2_a_152405/command.sh](interleaved/logs/optimized2_a_152405/command.sh) | 启动脚本或实际命令 |
| [interleaved/logs/optimized2_a_152405/driver.log](interleaved/logs/optimized2_a_152405/driver.log) | 原始日志 |
| [interleaved/logs/optimized2_b_153615/command.sh](interleaved/logs/optimized2_b_153615/command.sh) | 启动脚本或实际命令 |
| [interleaved/logs/optimized2_b_153615/driver.log](interleaved/logs/optimized2_b_153615/driver.log) | 原始日志 |
| [interleaved/logs/portable_a_150151/driver.log](interleaved/logs/portable_a_150151/driver.log) | 原始日志 |
| [interleaved/logs/portable_b_154853/driver.log](interleaved/logs/portable_b_154853/driver.log) | 原始日志 |
| [interleaved/logs/update_optimized2_161106/driver.log](interleaved/logs/update_optimized2_161106/driver.log) | 原始日志 |
| [interleaved/paired_tables.md](interleaved/paired_tables.md) | 报告 |
| [interleaved/records/optimized2_source.json](interleaved/records/optimized2_source.json) | 结构化记录 |
| [interleaved/records/paired_performance.json](interleaved/records/paired_performance.json) | 结构化记录 |
| [interleaved/records/workload.json](interleaved/records/workload.json) | 结构化记录 |
| [interleaved/reproduce.sh](interleaved/reproduce.sh) | 启动脚本或实际命令 |
| [interleaved/阶段记录.md](interleaved/%E9%98%B6%E6%AE%B5%E8%AE%B0%E5%BD%95.md) | 报告 |
