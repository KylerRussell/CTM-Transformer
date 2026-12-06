#!/bin/bash
# Watches the second-review work by its output files only (never by process). Exits with one line when a milestone
# not listed in SKIP is reached, or on any failure. Usage: watch_review4.sh [SKIP...]
# Milestones: bench (28 benchmark results), exit (15 real-exit results), decisive (80 phase-8 runs of CTsq0S, CTsqMS,
# CTsqM0S, CTsq), recall (all 160 phase-8 and probe-retrain runs), pilots (3 CTM-loss pilots finished).
cd /home/kasm-user/Documents/CTM-Transformer
R=research/results/recall_memory; SKIP=" $* "
count(){ ls $@ 2>/dev/null | wc -l; }
tb(){ cat $R/logs/phase8_*_w*.log research/results/lm_benchmarks/logs/score*.log research/results/lm_real_exit/logs/score.log research/results/lm_review2/logs/worker_gpu*.log 2>/dev/null | grep -c "^Traceback"; }
base=$(tb)  # failures already handled when the watcher starts
while true; do
  [ $(tb) -gt $base ] && { echo "FAILURE: a new traceback ($(tb) against $base at start): $(grep -l '^Traceback' $R/logs/phase8_*_w*.log research/results/lm_*/logs/*.log 2>/dev/null | xargs ls -t | head -1) $(date -u)"; exit 1; }
  ls research/runs/review2/*/failed >/dev/null 2>&1 && { echo "LM run failed: $(ls research/runs/review2/*/failed) $(date -u)"; exit 1; }
  [[ $SKIP != *" bench "* ]] && [ $(count research/results/lm_benchmarks/*.json) -ge 28 ] && { echo "bench finished $(date -u)"; exit 0; }
  [[ $SKIP != *" exit "* ]] && [ $(count research/results/lm_real_exit/*.json) -ge 15 ] && { echo "exit finished $(date -u)"; exit 0; }
  [[ $SKIP != *" decisive "* ]] && [ $(count $R/control2_CTsq0S_*.json $R/control2_CTsqMS_*.json $R/control2_CTsqM0S_*.json $R/control2_CTsq_cur_*.json) -ge 80 ] && { echo "decisive finished $(date -u)"; exit 0; }
  [[ $SKIP != *" recall "* ]] && [ $(count $R/control2_*.json $R/probe_DansS_*.json $R/probe_CTsq1S_*.json) -ge 160 ] && { echo "recall finished $(date -u)"; exit 0; }
  [[ $SKIP != *" pilots "* ]] && [ $(grep -h "exit" research/results/lm_review2/logs/worker_gpu*.log 2>/dev/null | grep "_pilot exit 0" | sort -u | wc -l) -ge 3 ] && { echo "pilots finished $(date -u)"; exit 0; }
  sleep 300
done
