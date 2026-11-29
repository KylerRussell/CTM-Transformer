# Selective prediction, language models

Protocol and rules: `scripts/lm_selective.py`. 1,024 held-out windows; 16 ticks (Transformers: one pass).

| Arm | Seeds | Top-1 accuracy | AUROC, max prob | AUROC, certainty | AURC, max prob | AUROC at 4 ticks |
|---|---:|---:|---:|---:|---:|---:|
| Dans | 5 | 0.3554 | 0.8179 | 0.7978 | 0.3906 | 0.8176 |
| CTsq | 5 | 0.3549 | 0.8179 | 0.7979 | 0.3911 | 0.8175 |
| CTsqS | 5 | 0.3546 | 0.8176 | 0.7977 | 0.3917 | 0.8173 |
| T8 | 5 | 0.3490 | 0.8162 | 0.7958 | 0.3988 | - |
| T20 | 5 | 0.3556 | 0.8182 | 0.7979 | 0.3902 | - |
| T8x | 3 | 0.3969 | 0.8244 | 0.8069 | 0.3414 | - |

## Rule outcomes

- **Primary, max-probability AUROC, CTsq:** no difference shown (difference -0.0000; Holm p better-by-0.005 1.000, p worse 0.479)
- **Primary, max-probability AUROC, CTsqS:** no difference shown (difference -0.0003; Holm p better-by-0.005 1.000, p worse 0.202)
- **Secondary, certainty AUROC, CTsq:** no difference shown (difference +0.0001; Holm p better-by-0.005 1.000, p worse 0.677)
- **Secondary, certainty AUROC, CTsqS:** no difference shown (difference -0.0001; Holm p better-by-0.005 1.000, p worse 0.677)
- Reported, T8 against Dans (max-probability AUROC): -0.0017, two-sided p = 0.000
- Reported, T20 against Dans (max-probability AUROC): +0.0003, two-sided p = 0.173
- Reported, T8x against Dans (max-probability AUROC): +0.0065, two-sided p = 0.000
