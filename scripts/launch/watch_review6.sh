#!/bin/bash
# Watches the third-review work by output files only (never by process). Exits with one line at a milestone not in
# SKIP, when a new LM run finishes (beyond those finished at start), or on any new failure.
# Usage: watch_review6.sh [SKIP...]   Milestones: cells (100 phase-9 runs of the five new cells), recall (all 280).
cd /home/kasm-user/Documents/CTM-Transformer
R=research/results/recall_memory; L=research/results/lm_review3/logs; SKIP=" $* "
count(){ ls $@ 2>/dev/null | wc -l; }
tb(){ cat $R/logs/phase9_*_w*.log $L/worker_gpu*.log 2>/dev/null | grep -c "^Traceback"; }
fin(){ cat $L/worker_gpu*.log 2>/dev/null | grep -c " exit 0 "; }
b_tb=$(tb); b_fin=$(fin)
while true; do
  [ $(tb) -gt $b_tb ] && { echo "FAILURE: new traceback in $(grep -l '^Traceback' $R/logs/phase9_*_w*.log $L/worker_gpu*.log 2>/dev/null | xargs ls -t | head -1) $(date -u)"; exit 1; }
  ls research/runs/review3/*/failed >/dev/null 2>&1 && { echo "LM run failed: $(ls research/runs/review3/*/failed) $(date -u)"; exit 1; }
  [ $(fin) -gt $b_fin ] && { echo "LM run finished: $(grep ' exit 0 ' $L/worker_gpu*.log | tail -n 1) $(date -u)"; exit 0; }
  [[ $SKIP != *" cells "* ]] && [ $(count $R/control3_DansK*.json $R/control3_CTsqMSu_*.json $R/control3_CTsqFSu_*.json $R/control3_CTsqMSw_*.json) -ge 100 ] && { echo "cells finished $(date -u)"; exit 0; }
  [[ $SKIP != *" recall "* ]] && [ $(count $R/control3_*.json) -ge 280 ] && { echo "recall finished $(date -u)"; exit 0; }
  sleep 600
done
