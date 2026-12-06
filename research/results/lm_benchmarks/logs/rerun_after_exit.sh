#!/bin/bash
# Scores the remaining benchmark checkpoints on GPU 0 once the real-exit job has written its 15 results (its memory is then free).
cd /home/kasm-user/Documents/CTM-Transformer
export LD_LIBRARY_PATH=~/.local/share/ctm-nvidia-driver/usr/lib/x86_64-linux-gnu PYTHONPATH=.
until [ $(ls research/results/lm_real_exit/*.json 2>/dev/null | wc -l) -ge 15 ]; do sleep 300; done
sleep 120
R=$(~/.venvs/ctm-research/bin/python -c "from scripts.lm_selective import RUNS;print(' '.join(RUNS))")
exec ~/.venvs/ctm-research/bin/python -u -m scripts.lm_benchmarks --gpu 0 --runs $R
