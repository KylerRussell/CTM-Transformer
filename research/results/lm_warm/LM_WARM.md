# Warm-started CTM Transformer

Protocol and rules: `scripts/lm_warm.py`. Held-out loss, 1,024 windows, 16 ticks.

| Arm | Seeds | Per seed | Mean |
|---|---:|---|---:|
| CTsqS (zero init) | 5 | 3.5791, 3.5925, 3.5874, 3.5807, 3.5789 | 3.5837 |
| CTsqSW (warm) | 3 | 3.5782, 3.5908, 3.5859 | 3.5850 |
| Dans | 5 | 3.5689, 3.5791, 3.5795, 3.5736, 3.5723 | 3.5747 |
| CTnlmW (warm) | 2 | 3.5738, 3.5685 | 3.5711 |
| CTnlm (zero init) | 2 | 3.5699, 3.5741 | 3.5720 |

## Rule outcomes

- **W1:** no difference shown (CTsqSW minus CTsqS +0.0012, 95% CI -0.0113 to +0.0138; one-sided p lower 0.600, higher 0.400)
- Reported: CTsqSW minus Dans +0.0103; CTnlmW minus CTnlm -0.0009 (two seeds, no test)

## Cost of removing a mechanism at evaluation (nats)

| Run | Arm | Intact | Mechanism removed: cost |
|---|---|---:|---|
| CTnlmW_lr0.002_s1234 | CTnlmW | 3.5738 | neuron_models +0.1462 |
| CTnlmW_lr0.002_s2 | CTnlmW | 3.5685 | neuron_models +0.1325 |
| CTnlm_lr0.002 | CTnlm | 3.5699 | neuron_models +0.0090 |
| CTnlm_lr0.002_s2 | CTnlm | 3.5741 | neuron_models +0.0070 |
| CTsqSW_lr0.002_s1234 | CTsqSW | 3.5782 | sync_query +0.0690, attention_sink +0.0145 |
| CTsqSW_lr0.002_s2 | CTsqSW | 3.5908 | sync_query +0.0872, attention_sink +0.0225 |
| CTsqS_lr0.002 | CTsqS | 3.5791 | sync_query +0.0710, attention_sink +0.0046 |
| CTsqS_lr0.002_s2 | CTsqS | 3.5925 | sync_query +0.0693, attention_sink +0.0048 |
