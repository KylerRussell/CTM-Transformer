# Second-review language-model runs

Protocol and rules: `scripts/lm_review2.py`. Held-out loss, 1,024 windows, 16 ticks (Transformers one pass).

## CTM loss with truncated backpropagation: pilots

| Pilot | Train loss, updates 191-200 | Max gradient norm after 100 | Passes |
|---|---:|---:|---|
| CTsqLT8 | 7.041 | 16.88 | no |
| CTsqLT4 | 7.296 | 1.46 | no |
| CTsqLFT8 | 5.929 | 1.48 | no |
- No pilot passes: truncation does not stabilize the CTM loss as merged here.

## CTnlm (neuron-level models)

| lr | 0.0014 | 0.002 | 0.0028 | Selected |
|---|---:|---:|---:|---|
| seed 1234 | 3.5961 | 3.5699 | 3.5873 | 0.002 |
- Seeds: 3.5699, 3.5741, 3.5774, 3.5725, 3.5719
- **CTnlm against Dans:** equivalent to Dans (mean 3.5731 vs 3.5747; difference -0.0015, 90% CI -0.0061 to +0.0030, 95% CI -0.0073 to +0.0042)
- Reported: paired difference -0.0015 (one-sided p higher 0.899); seeds 3-5 alone -0.0012 (p 0.932)
- Reported, CTnlm16: running, running (CTnlm on the same seeds: 3.5699, 3.5741)

## T67 (67-layer Transformer, Dans's training FLOPs)

| lr | 0.001 | 0.0014 | 0.002 | Selected |
|---|---:|---:|---:|---|
| seed 1234 | 3.6586 | 3.5914 | 3.6064 | 0.0014 |
- Seeds: 3.5914, -, -, -, -
