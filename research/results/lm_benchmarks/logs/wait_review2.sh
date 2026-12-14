#!/bin/bash
# Waits (by output files) for the 12 CTnlm, CTnlm16 and T67 benchmark results, or a traceback in their logs.
cd /home/kasm-user/Documents/CTM-Transformer; L=research/results/lm_benchmarks
while true; do
  grep -l "^Traceback" $L/logs/score_review2_gpu*.log 2>/dev/null && { echo "FAILURE $(date -u)"; exit 1; }
  [ $(ls $L/CTnlm*_lr0.002*.json $L/T67_*.json 2>/dev/null | wc -l) -ge 12 ] && { echo "done $(date -u)"; exit 0; }
  sleep 300
done
