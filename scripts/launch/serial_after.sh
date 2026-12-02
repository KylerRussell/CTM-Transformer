#!/bin/bash
# Run queues on one GPU strictly one after another, so that no two studies co-schedule on it (2026-12-02: two queues
# that each checked free memory started runs together on GPU 0 and ran it out of memory).
# Usage: scripts/launch/serial_after.sh GPU WAIT_LOG MODULE...   waits for "queue empty" in WAIT_LOG, then runs each
# module's queue worker on GPU in turn (logs to research/results/<study>/logs/serial_gpuGPU.log).
cd "$(dirname "$0")/../.." || exit 1
export LD_LIBRARY_PATH=$HOME/.local/share/ctm-nvidia-driver/usr/lib/x86_64-linux-gnu PYTHONPATH=.
G=$1; W=$2; shift 2
until grep -q "queue empty" "$W" 2>/dev/null; do sleep 120; done
for M in "$@"; do
  L=research/results/$(case $M in lm_warm) echo lm_warm;; recall_interference) echo recall_interference;; esac)/logs/serial_gpu$G.log
  echo "start $M on gpu $G $(date -u)" >> $L; $HOME/.venvs/ctm-research/bin/python -u -m scripts.$M --queue --gpu $G >> $L 2>&1
done
