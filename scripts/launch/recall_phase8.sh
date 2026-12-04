#!/bin/bash
# Phase 8 of scripts/recall_memory.py (second-review controls) and the DansS / CTsq1S probe retrains.
# Re-runnable: finished runs are skipped and interrupted runs resume. Runs are dealt to workers in priority order
# (decisive cells first), each to the least-loaded worker. Usage: [GPUS='0 1'] [PER_GPU=10] recall_phase8.sh
cd /home/kasm-user/Documents/CTM-Transformer
export LD_LIBRARY_PATH=~/.local/share/ctm-nvidia-driver/usr/lib/x86_64-linux-gnu PYTHONPATH=. OMP_NUM_THREADS=2
L=research/results/recall_memory/logs; tag=$(date -u +%m%d%H%M)
GPUS="${GPUS:-0 1}" PER_GPU="${PER_GPU:-10}" ~/.venvs/ctm-research/bin/python - <<'PY' > $L/phase8_plan_$tag.txt
import os
R='research/results/recall_memory'
cells=[('control2',c) for c in ('CTsq0S','CTsqMS','CTsqM0S','CTsq','DansF','DansT2')]+[('probe',c) for c in ('DansS','CTsq1S')]
cost={'CTsq0S':1.7,'CTsqMS':1.75,'CTsqM0S':1.75,'CTsq':1.65,'DansF':1.5,'DansT2':0.3,'DansS':1.6,'CTsq1S':1.65}  # s/update alone
gpus=[int(g) for g in os.environ['GPUS'].split()];n=int(os.environ['PER_GPU'])*len(gpus)
load=[0.0]*n;jobs=[[] for _ in range(n)]
for phase,c in cells:
    for s in range(5,25):
        if os.path.exists(f'{R}/{phase}_{c}_cur_seed{s}.json'):continue
        w=min(range(n),key=lambda i:load[i]);load[w]+=cost[c];jobs[w].append((phase,f'{c}:cur:{s}'))
for w,j in enumerate(jobs):
    if j:print(gpus[w%len(gpus)],w,' '.join(f'{p}/{r}' for p,r in j))
PY
while read gpu w runs; do
  cmd=""
  for pr in $runs; do cmd+="~/.venvs/ctm-research/bin/python -u -m scripts.recall_memory --phase ${pr%%/*} --gpu $gpu --runs ${pr#*/}; "; done
  TORCHINDUCTOR_CACHE_DIR=$HOME/.cache/torchinductor_recall_w$w setsid nohup bash -c "$cmd" > $L/phase8_${tag}_w$w.log 2>&1 < /dev/null &
done < $L/phase8_plan_$tag.txt
echo "launched $(wc -l < $L/phase8_plan_$tag.txt) workers; plan $L/phase8_plan_$tag.txt"
