#!/bin/bash
# Per GPU: the warm-start queue (scripts/lm_warm.py), then the harder recall-in-text queue (scripts/recall_interference.py).
# Both workers wait for enough free GPU memory before each run. Usage: scripts/launch/warm_then_recall.sh GPU
cd "$(dirname "$0")/../.." || exit 1
export LD_LIBRARY_PATH=$HOME/.local/share/ctm-nvidia-driver/usr/lib/x86_64-linux-gnu PYTHONPATH=.
PY=$HOME/.venvs/ctm-research/bin/python; G=$1
$PY -u -m scripts.lm_warm --queue --gpu $G >> research/results/lm_warm/logs/worker_gpu$G.log 2>&1
echo "warm queue done on gpu $G $(date -u)" >> research/results/lm_warm/logs/worker_gpu$G.log
$PY -u -m scripts.recall_interference --queue --gpu $G >> research/results/recall_interference/logs/worker_gpu$G.log 2>&1
