# Recall memory: phase 8, second-review controls (seeds 5-24)
Protocol and rules: `scripts/recall_memory.py`.

| Cell | Eval ticks | Bound | ID | OOD of bound runs | Updates to 90% (bound runs) |
|---|---:|---:|---:|---:|---:|
| T8 | - | 19/20 | 96.6 | 82.3 | 3789 |
| Dans | - | 2/20 | 41.1 | 57.4 | 7000 |
| CTsqS | - | 15/20 | 82.9 | 82.1 | 4200 |
| DansS | 16 | 1/20 | 36.6 | 75.6 | 5000 |
| CTsq1S | 16 | 3/20 | 42.0 | 83.9 | 4333 |
| DansT4 | 4 | 5/20 | 48.9 | 85.3 | 4600 |
| CTsq | 16 | 10/20 | 65.7 | 78.0 | 4900 |
| CTsq0S | 16 | 11/20 | 72.1 | 78.5 | 4455 |
| CTsqMS | 16 | 1/20 | 35.2 | 80.1 | 5000 |
| CTsqM0S | 16 | 1/20 | 35.5 | 75.2 | 5000 |
| DansF | 16 | 4/20 | 47.1 | 71.0 | 6250 |
| DansT2 | 2 | 14/20 | 79.5 | 82.0 | 4286 |

## Rule outcomes (one-sided Fisher exact; Holm over the six primary tests)

- **F1: CTsq binds more reliably than Dans:** yes (10/20 vs 2/20, p = 0.0069, Holm 0.0207; log-rank z = 2.83, p = 0.0047)
- **A1: CTsqS binds more reliably than CTsq0S:** no (15/20 vs 11/20, p = 0.1601, Holm 0.3203; log-rank z = 1.59, p = 0.1115)
- **A2: CTsqS binds more reliably than CTsqMS:** yes (15/20 vs 1/20, p = 0.0000, Holm 0.0000; log-rank z = 4.63, p = 0.0000)
- **A3: CTsqS binds more reliably than CTsqM0S:** yes (15/20 vs 1/20, p = 0.0000, Holm 0.0000; log-rank z = 4.63, p = 0.0000)
- **R1: DansF binds more reliably than Dans:** no (4/20 vs 2/20, p = 0.3307, Holm 0.3307; log-rank z = 0.90, p = 0.3663)
- **R2: DansT2 binds more reliably than Dans:** yes (14/20 vs 2/20, p = 0.0001, Holm 0.0005; log-rank z = 4.07, p = 0.0000)

- **Attribution (fixed rule):** the binding gain is attributed to pairwise products of the state, not their accumulation over ticks.
- **DansF closes the gap:** no (R1 Holm 0.3307; CTsqS > DansF unadjusted p = 0.0006)
- **DansT2 closes the gap:** yes (R2 Holm 0.0005; CTsqS > DansT2 unadjusted p = 0.5000)
- Reported: CTsqS against CTsq, two-sided: 15/20 vs 10/20, p = 0.1908
