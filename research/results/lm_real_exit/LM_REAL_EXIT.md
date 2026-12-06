# Early exit with real freezing

Protocol and rules: `scripts/lm_real_exit.py`. 1,024 windows; T_MAX 32.

| Arm | Seeds | Ticks to within 0.01 of 16-tick loss (exit) | Same, fixed ticks | Certainty exit at 4 ticks minus fixed 4-tick loss |
|---|---:|---:|---:|---:|
| CTsqS | 5 | 3.95 | 5.0 | +0.265 |
| CTsq | 5 | 3.97 | 5.0 | +0.276 |
| Dans | 5 | 3.83 | 5.0 | +0.240 |

## Rule outcomes

- **CTsq:** not more efficient than Dans (Holm p 1.000)
- **CTsqS:** not more efficient than Dans (Holm p 1.000)
- Certainty as a stopping signal, CTsqS: not usable (+0.265 nats at a mean of 4 ticks)
- Certainty as a stopping signal, CTsq: not usable (+0.276 nats at a mean of 4 ticks)
- Certainty as a stopping signal, Dans: not usable (+0.240 nats at a mean of 4 ticks)
