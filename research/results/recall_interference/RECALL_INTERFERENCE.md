# Harder recall inside text (reassigned keys; five base models per arm)

Protocol and rules: `scripts/recall_interference.py`. Accuracy (%) of the last value at "="; 16 ticks (T8 one pass).

| Arm | Runs | ID | OOD | Stale (ID / OOD) | Text loss |
|---|---:|---|---|---|---:|
| CTsqS | 5 | 100.0 (100, 100, 100, 100, 100) | 91.8 (94, 95, 87, 90, 92) | 0.0 / 0.3 | 3.6759 |
| Dans | 5 | 99.8 (100, 100, 100, 99, 100) | 91.2 (93, 90, 95, 87, 92) | 0.1 / 0.6 | 3.6729 |
| T8 | 5 | 100.0 (100, 100, 100, 100, 100) | 93.6 (95, 96, 94, 89, 94) | 0.0 / 0.6 | 3.7250 |

## Rule outcomes

- CTsqS beats Dans by at least 5 points on id: no (difference +0.2; Holm p 1.000)
- CTsqS beats Dans by at least 5 points on ood: no (difference +0.5; Holm p 1.000)
- Dans beats CTsqS by at least 5 points on id: no (difference -0.2; Holm p 1.000)
- Dans beats CTsqS by at least 5 points on ood: no (difference -0.5; Holm p 1.000)
- Reported, CTsqS minus T8 on id: -0.0 (two-sided p = 0.374)
- Reported, CTsqS minus T8 on ood: -1.8 (two-sided p = 0.350)
- Reported, Dans minus T8 on id: -0.2 (two-sided p = 0.374)
- Reported, Dans minus T8 on ood: -2.3 (two-sided p = 0.238)
