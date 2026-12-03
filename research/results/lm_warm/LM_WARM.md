# Warm-started CTM Transformer

Protocol and rules: `scripts/lm_warm.py`. Held-out loss, 1,024 windows, 16 ticks.

| Arm | Seeds | Per seed | Mean |
|---|---:|---|---:|
| CTsqS (zero init) | 5 | 3.5791, 3.5925, 3.5874, 3.5807, 3.5789 | 3.5837 |
| CTsqSW (warm) | 3 | 3.5782, 3.5908, 3.5859 | 3.5850 |
| Dans | 5 | 3.5689, 3.5791, 3.5795, 3.5736, 3.5723 | 3.5747 |
| CTnlm (zero init) | 2 | 3.5699, 3.5741 | 3.5720 |

## Rule outcomes

- **W1:** no difference shown (CTsqSW minus CTsqS +0.0012, 95% CI -0.0113 to +0.0138; one-sided p lower 0.600, higher 0.400)
- Reported: CTsqSW minus Dans +0.0103
