#!/bin/bash
# Fires when any of the three last review studies fails or finishes (each reported once: pass the names already reported).
cd "$(dirname "$0")/../.." || exit 1
done_warm(){ [ $(ls research/runs/warm/*/complete.json 2>/dev/null | wc -l) -ge 5 ]; }
done_size(){ grep -q "queue empty" research/results/lm_size/logs/worker_gpu0_a.log research/results/lm_size/logs/worker_gpu0_b.log 2>/dev/null && [ $(grep -l "queue empty" research/results/lm_size/logs/*.log | wc -l) -ge 3 ]; }
done_recall(){ [ $(ls research/results/recall_interference/*_s*.json 2>/dev/null | wc -l) -ge 15 ]; }
while true; do
  f=$(ls research/runs/warm/*/failed research/runs/size_d384/*/failed research/runs/recall_interference/*/failed 2>/dev/null; grep -l "Traceback" research/results/lm_warm/logs/*.log research/results/lm_size/logs/*.log research/results/recall_interference/logs/*.log 2>/dev/null)
  [ -n "$f" ] && { echo "FAILURE $(date -u): $f"; exit 1; }
  for s in warm size recall; do case " $* " in *" $s "*) continue;; esac; done_$s && { echo "$s finished $(date -u)"; exit 0; }; done
  sleep 300
done
