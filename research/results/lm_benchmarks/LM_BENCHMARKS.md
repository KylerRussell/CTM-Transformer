# Downstream benchmarks

Protocol and rules: `scripts/lm_benchmarks.py`. Recurrent models at 16 ticks.

| Arm | Seeds | LAMBADA accuracy (%) | LAMBADA NLL | BLiMP accuracy (%) |
|---|---:|---:|---:|---:|
| CTsqS | 5 | 13.13 | 6.751 | 75.35 |
| CTsq | 5 | 13.45 | 6.772 | 75.50 |
| Dans | 5 | 13.17 | 6.761 | 75.34 |
| T20 | 5 | 12.41 | 6.798 | 75.44 |
| T8 | 5 | 12.08 | 7.001 | 73.93 |
| T8x | 3 | 24.08 | 4.851 | 78.60 |

## Rule outcomes

- **CTsq against Dans, lambada:** no difference shown (+0.29 points, 95% CI -0.32 to +0.89; Holm p 1.000)
- **CTsq against Dans, blimp:** no difference shown (+0.16 points, 95% CI -0.91 to +1.24; Holm p 1.000)
- **CTsqS against Dans, lambada:** no difference shown (-0.03 points, 95% CI -0.90 to +0.84; Holm p 1.000)
- **CTsqS against Dans, blimp:** no difference shown (+0.01 points, 95% CI -1.19 to +1.22; Holm p 1.000)
- Reported, T8 against Dans, lambada: -1.08 points (95% CI -2.25 to +0.08; p 0.063)
- Reported, T8 against Dans, blimp: -1.41 points (95% CI -2.49 to -0.33; p 0.017)
- Reported, T20 against Dans, lambada: -0.76 points (95% CI -1.48 to -0.03; p 0.043)
- Reported, T20 against Dans, blimp: +0.11 points (95% CI -1.04 to +1.25; p 0.838)
- Reported, T8x against Dans, lambada: +10.92 points (95% CI +9.43 to +12.40; p 0.000)
- Reported, T8x against Dans, blimp: +3.26 points (95% CI +2.25 to +4.28; p 0.000)
