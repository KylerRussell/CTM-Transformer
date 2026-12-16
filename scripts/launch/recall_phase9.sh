#!/bin/bash
# Phase 9 of scripts/recall_memory.py (third-review controls): five new cells on seeds 5-24, then seeds 25-84 of CTsqS, CTsq0S, CTsq.
# Re-runnable: finished runs are skipped and interrupted runs resume. Runs are dealt to workers in priority order
# (decisive cells first), each to the least-loaded worker. Usage: [GPUS='0 1'] [PER_GPU=10] recall_phase9.sh
cd /home/kasm-user/Documents/CTM-Transformer
export LD_LIBRARY_PATH=~/.local/share/ctm-nvidia-driver/usr/lib/x86_64-linux-gnu PYTHONPATH=. OMP_NUM_THREADS=2
L=research/results/recall_memory/logs; tag=$(date -u +%m%d%H%M)
GPUS="${GPUS:-0 1}" PER_GPU="${PER_GPU:-10}" ~/.venvs/ctm-research/bin/python - <<'PY' > $L/phase9_plan_$tag.txt
import os
R='research/results/recall_memory'
cells=[('control3',c,s) for c in ('DansK2','DansK4','CTsqMSu','CTsqFSu','CTsqMSw') for s in range(5,25)]+[('control3',c,s) for s in range(25,85) for c in ('CTsqS','CTsq0S','CTsq')]
cost={'DansK2':1.3,'DansK4':1.4,'CTsqMSu':1.75,'CTsqFSu':1.7,'CTsqMSw':1.75,'CTsqS':1.75,'CTsq0S':1.7,'CTsq':1.65}  # s/update alone (estimates)
gpus=[int(g) for g in os.environ['GPUS'].split()];n=int(os.environ['PER_GPU'])*len(gpus)
load=[0.0]*n;jobs=[[] for _ in range(n)]
for phase,c,s in cells:
    if True:
        if os.path.exists(f'{R}/{phase}_{c}_cur_seed{s}.json'):continue
        w=min(range(n),key=lambda i:load[i]);load[w]+=cost[c];jobs[w].append((phase,f'{c}:cur:{s}'))
for w,j in enumerate(jobs):
    if j:print(gpus[w%len(gpus)],w,' '.join(f'{p}/{r}' for p,r in j))
PY
while read gpu w runs; do
  cmd=""
  for pr in $runs; do cmd+="~/.venvs/ctm-research/bin/python -u -m scripts.recall_memory --phase ${pr%%/*} --gpu $gpu --runs ${pr#*/}; "; done
  TORCHINDUCTOR_CACHE_DIR=$HOME/.cache/torchinductor_recall_w$w setsid nohup bash -c "$cmd" > $L/phase9_${tag}_w$w.log 2>&1 < /dev/null &
done < $L/phase9_plan_$tag.txt
echo "launched $(wc -l < $L/phase9_plan_$tag.txt) workers; plan $L/phase9_plan_$tag.txt"
