#!/bin/bash
# Watches the lm_review2 queue by its output files only (never by process). Exits with one line when a run of an arm
# finishes its five seeds or its grid (milestones not in SKIP), when both workers report "queue empty", or on failure.
# Usage: watch_review5.sh [SKIP...]   Milestones: grid_CTnlm, grid_T67, seeds_CTnlm, seeds_T67, empty.
cd /home/kasm-user/Documents/CTM-Transformer
L=research/results/lm_review2/logs; SKIP=" $* "
tb(){ cat $L/worker_gpu*.log 2>/dev/null | grep -c "^Traceback"; }; base=$(tb)
fin(){ grep -h "exit 0" $L/worker_gpu*.log 2>/dev/null | grep -o "run $1" | sort -u | wc -l; }
while true; do
  [ $(tb) -gt $base ] && { echo "FAILURE: new traceback in a worker log $(date -u)"; exit 1; }
  for d in research/runs/review2/*/; do [ -f $d/failed ] && [[ $d != */.failed_* ]] && { echo "LM run failed: $d $(date -u)"; exit 1; }; done
  [[ $SKIP != *" grid_CTnlm "* ]] && [ $(fin 'CTnlm_lr[0-9.]*_s1234 ') -ge 2 ] && { echo "grid_CTnlm finished $(date -u)"; exit 0; }
  [[ $SKIP != *" grid_T67 "* ]] && [ $(fin 'T67_lr[0-9.]*_s1234 ') -ge 3 ] && { echo "grid_T67 finished $(date -u)"; exit 0; }
  [[ $SKIP != *" seeds_CTnlm "* ]] && [ $(fin 'CTnlm_lr[0-9.]*_s[2-5] ') -ge 3 ] && { echo "seeds_CTnlm finished $(date -u)"; exit 0; }
  [[ $SKIP != *" seeds_T67 "* ]] && [ $(fin 'T67_lr[0-9.]*_s[2-5] ') -ge 4 ] && { echo "seeds_T67 finished $(date -u)"; exit 0; }
  [[ $SKIP != *" empty "* ]] && [ $(cat $L/worker_gpu*.log | grep -c "queue empty") -ge 2 ] && { echo "queue empty $(date -u)"; exit 0; }
  sleep 600
done
