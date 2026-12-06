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
| seed 1234 | - | 3.5699 | - | pending |

## T67 (67-layer Transformer, Dans's training FLOPs)

| lr | 0.001 | 0.0014 | 0.002 | Selected |
|---|---:|---:|---:|---|
| seed 1234 | - | - | - | pending |
