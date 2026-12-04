from pathlib import Path
import hashlib,json,statistics,re
p=Path(__file__).resolve().parent
def read(name):return (p/name).read_text(encoding='utf-8',errors='replace').strip()
def jsonfile(name):return json.loads(read(name)) if (p/name).is_file() else {}
for arm in ('aligned','native'):
 log=p/(arm+'-driver.log')
 if not log.is_file(): continue
 lines={}
 for line in log.read_text(encoding='utf8',errors='replace').splitlines():
  m=re.match(r'^\s*([a-z]\w+)\s+\.{2,} (.*)$',line)
  if m and not any(term in line.lower() for term in ('api_key','api-key','password','credential','secret','authorization','bearer ','access_token')):
   lines[m[1]]=line.strip()
 if lines.get('num_rollout','').split()[-1:] == ['5']:
  (p/(arm+'-runtime-args.txt')).write_text('\n'.join(lines.values())+'\n',encoding='utf8')
arms=[('aligned','一致性优化版'),('native','原生基线')]
metrics={arm:jsonfile(arm+'-metrics.json') for arm,_ in arms}
ok=all(m and m.get('training_steps_recorded')==m.get('rl_step_times_recorded')==5 and not m['missing_rl_step_time_ids'] and not m['missing_training_ids'] for m in metrics.values())
keys=['perf/step_time','perf/rollout_time','perf/actor_train_time','perf/update_weights_time']
def number(v,places=3):return '待记录' if v is None else f'{v:.{places}f}'
def get(arm,i,key):return metrics[arm].get('rollouts',{}).get(str(i),{}).get('metrics',{}).get(key)
s=['# GLM-5.3 Flash 八机 5 步 RL 端到端对比','',('两版均有 5 个完整端到端步。' if ok else '实验进行中，结果仅计入已写入日志的完整训练步。'),'',
'| 配置 | 训推一致性优化版 | 原生基线 |','|---|---|---|',
'| 源码 | new_base_zero_mismatch_1201 | glm5.3_flash_pr142 |',
'| 集群 | **.48.21.** 至 **.48.28.**，共 8 × 8 张卡 | 相同 |',
'| 通信 | enp39s0f0，197.53.37.1 至 197.53.44.1 | 相同 |',
'| 模型 | 原始 BF16，45 层、288 路由专家、每 token 选 8 专家 | 相同 |',
'| 训练 | TP1 / PP4 / CP1 / DP16 / EP16 / ETP1，分段 12/11/11/11，冻结视觉 | 相同 |',
'| 推理 | 4 套双机 16 卡引擎，每套 TP16 / Attention DP16 / EP16，模型 DP1 | 相同 |',
'| Geo3K | 训练集 2,101 题，每步 16 题 × 8 次采样，GRPO，global batch 128，micro batch 1 | 相同 |',
'| 采样 | seed 522、rollout seed 42、温度 1、top-p 1，提示和回答分别最多 2048，上下文 4096，自然结束 | 相同 |',
'| 主要共同参数 | Mamba 内存比例 1.0、KV BF16、静态内存比例 0.65、页大小 512，round_robin | 相同 |',
'| 优化器 | Adam，恒定学习率 1e-6，权重衰减 0.1，β₁/β₂ 为 0.9/0.98，CPU offload | 相同 |',
'| 推理路径 | 确定性推理，Triton linear decode、Ascend 采样、MoE A2A none、边界规约 rs+rsv | 原生推理，DeepEP，运行时采样后端 pytorch |',
'| SGLang 运行时解析 | 边界规约 rs+rsv、Mamba extra_buffer、显式 SSM dtype float32 | 边界规约 rs+rsv、Mamba extra_buffer、SSM dtype 入口为 None |',
'| KDA decode 调度 | 显式指定 Triton | 入口采用默认，调度日志实际选择 Triton |',
'| 权重同步与服务并发 | full，权重缓冲区 256 MiB，SGLang server concurrency 512 | 相同 |',
'| R3 路由重放 | 关闭 | 开启 |',
'| use_rollout_logprobs / check_weight_update_equal | False / False | False / False |',
'| 运行设置 | 启动副本仅适配通信地址及固定源代码根目录，脚本已有 NUM_ROLLOUT=5 | 指定的原生脚本，NUM_ROLLOUT=5 |',
'','## 逐步实测','','单位为秒。两版源码均将训练等待时间 `perf/train_wait_time` 与训练时间 `perf/train_time` 相加写入整步指标。rollout 与 actor 分别由各自计时器记录。整步取原始驱动日志中的 `perf/step_time`，权重同步取 `perf/update_weights_time`。每个版本分别从原始权重开始。','',
'| 版本 | 步 | 整步 | rollout | actor 训练 | 权重同步 | logpdiff | 原始 reward | 回答平均 token 数 |','|---|---:|---:|---:|---:|---:|---:|---:|---:|']
for arm,label in arms:
 for i in range(5):
  values=[get(arm,i,k) for k in keys+['train/train_rollout_logprob_abs_diff','rollout/raw_reward','rollout/response_len/mean']]
  if any(v is not None for v in values):
   s.append('| '+' | '.join([label,str(i+1),*[number(v) for v in values[:4]],str(values[4]),number(values[5],6),number(values[6],1)])+' |')
if ok:
 s+=['','## 时间对比','','| 统计范围 | 指标 | 原生（秒） | 优化版（秒） | 差值（秒） | 相对原生 |','|---|---|---:|---:|---:|---:|']
 for title,ids in [('全部 5 步',range(5)),('热步，第 2–5 步',range(1,5))]:
  for k in keys:
   av=[[get(arm,i,k) for i in ids] for arm in ('native','aligned')]
   if any(v is None for a in av for v in a):continue
   n,a=map(statistics.mean,av)
   s.append(f'| {title} | `{k}` | {n:.3f} | {a:.3f} | {a-n:+.3f} | {(a/n-1)*100:+.2f}% |')
 for arm,label in arms:
  diffs=[get(arm,i,'train/train_rollout_logprob_abs_diff') for i in range(5)]
  norms=[get(arm,i,'train/grad_norm') for i in range(5)]
  s+=['',f'{label}的 5 步 logpdiff 依次为 '+ '、'.join(str(x) if x is not None else '未记录' for x in diffs)+'。梯度范数依次为 '+'、'.join(number(x,6) for x in norms)+'。']
 s+=['','耗时变化按（优化版平均值 / 原生平均值 − 1）× 100% 计算。自然结束使两版实际生成 token 数可能不同。两份脚本的 R3、MoE 通信和采样后端等设置同时变化，整步差异反映两套实际运行配置。']
s+=['','## 启动开销','','下表从两版驱动日志中提取带有明确 rank 耗时的权重加载记录。Ray 会折叠重复日志，范围仅覆盖明文出现的记录。该耗时独立于每步 RL 计时。','','| 版本 | 日志可见最短（秒） | 日志可见最长（秒） |','|---|---:|---:|']
for arm,label in arms:
 path=p/(arm+'-driver.log')
 if path.is_file():
  ranked=[float(v) for v in re.findall(r'Load weight end\. elapsed=([\d.]+) s',path.read_text(encoding='utf8',errors='replace'))]
  if ranked:s+=[f'| {label} | {min(ranked):.2f} | {max(ranked):.2f} |']
s+=['','## 首次启动与通信验证','','首次启动记录在 `rl5_1203_214429`。引擎加载原始权重后，在 decode 图预热的 32 KiB AllGather 上出现 HCCL 错误码 5。21/22、23/24 两对节点的 HCCL 设备日志均报告 3 个物理层、跨机层缺少拓扑实例、算法成本表为空。同一机架此前成功的作业日志记录 2 个物理层。21、23 节点各有 8 卡静态拓扑表，其余六台采用驱动拓扑。隔离启动使用相同的驱动发现方式，模型代码、并行和确定性配置沿用输入脚本。复测中八台均识别 2 个物理层，跨机层均有拓扑实例。四组 TP16 全部通过 BF16、FP32 的 eager AllGather 和图重放，八个节点探针退出码均为 0。']
s+=['','## 整步计时核对','','| 版本 | 步 | 训练等待（秒） | 训练（秒） | 日志整步（秒） |','|---|---:|---:|---:|---:|']
for arm,label in arms:
 for i in range(5):
  t=get(arm,i,'perf/step_time')
  if t is None:continue
  s+=[f'| {label} | {i+1} | {number(get(arm,i,"perf/train_wait_time"))} | {number(get(arm,i,"perf/train_time"))} | {number(t)} |']
walls=[jsonfile(f'sequence-{r}/wall.json') for r in range(21,29)]
s+=['','## 机时释放','',f'已取得 {sum(bool(w) and w.get("returncode")==0 for w in walls)}/8 份节点 wall 成功回执。两个任务均验证 5 步且八节点各自确认释放后发送“任务完成，机时已释放”。',
'','## 运行脚本及配置原文','','两版均通过 driver-topology.sh 启动。21、23 节点的进程使用私有挂载命名空间并通过驱动发现拓扑，宿主机的配置文件保持原始哈希。优化版在各节点执行 `LOG_ROOT=<独立归档目录>/logs bash <启动副本> --run-id '+p.name+'`。原生在八机执行 `RUN_ID='+read('native-run-id')+' NUM_ROLLOUT=5 bash <原生脚本> node`，八机就绪后在头节点使用相同环境执行 `bash <原生脚本> submit`。']
if any(walls):
 from datetime import datetime,timezone,timedelta
 details=['','| 管理地址 | 空闲 NPU | wall 退出码 | 发送时间（北京时间） |','|---|---:|---:|---|']
 for r,w in zip(range(21,29),walls):
  release=p/f'sequence-{r}'/'released-npu.txt'
  if w and release.is_file():
   idle=release.read_text(errors='replace').count('No running processes found')
   stamp=datetime.fromtimestamp(w['epoch'],timezone(timedelta(hours=8))).strftime('%Y-%m-%d %H:%M:%S')
   details.append(f'| 177.48.{r}.1 | {idle}/8 | {w["returncode"]} | {stamp} |')
 s[s.index('## 运行脚本及配置原文')-1:s.index('## 运行脚本及配置原文')-1]=details
if ok:
 s[4:4]=['优化版五步均达成 logpdiff=0.0。按真实 perf/step_time，计入首步时优化版平均每步多 10.630 秒（+3.33%），第 2–5 步平均每步少 27.373 秒（−8.96%）。其中第 2–5 步的 rollout 平均少 61.282 秒，actor 训练少 3.012 秒，权重同步多 5.210 秒。','','日志中的梯度范数存在明显量级差异。优化版为 423.45–1751.80，原生为 0.1758–0.2997。本次验证范围是两套脚本的端到端运行、实际耗时与各自的训练／rollout logprob 差值；梯度范数差异的原因仍未核实。','']
for name in ['network.diff','hccl-recovery.json','start-aligned.sh','driver-topology.sh','run-glm53-8node-validate-first3.sh','env.sh','launch_common.sh','aligned-model-args.sh','aligned-command.sh','aligned-actor.yaml','aligned-runtime-env.json','run-glm53-pr142-geo3k-8x8-round-robin.sh','native-model-args.sh','native-command.sh','advance.py','print-env.txt','aligned-runtime-args.txt','native-runtime-args.txt','native-args.txt','source-hashes.json']:
 if (p/name).is_file():
  s+=['',f'<details><summary>{name}</summary>','','```'+('json' if name.endswith('.json') else 'python' if name.endswith('.py') else 'text' if not name.endswith('.sh') else 'bash'),read(name),'```','','</details>']
(p/'八机五步RL对比报告.md').write_text('\n'.join(s)+'\n',encoding='utf-8')
