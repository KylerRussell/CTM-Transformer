# Language models at d384
Protocol and rules: `scripts/lm_revision.py`. Held-out loss, 1,024 windows, 16 ticks (Transformers: one pass).

## Phase A, learning-rate grid (seed 1234)

| Arm | 0.0007 | 0.001 | 0.0014 | 0.002 | 0.0028 | 0.004 | 0.0056 | 0.008 | Selected |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Dans | - | - | 4.4007 | 4.2652 | 4.2264 | 4.2144 | 4.2826 | - | 0.004 |
| CTsq | - | - | 4.3877 | 4.2629 | 4.2370 | 4.2423 | - | - | 0.0028 |
| CTsqS | - | - | 4.3840 | 4.2742 | 4.2453 | 4.2140 | 4.2565 | - | 0.004 |
| T8 | - | - | 4.4456 | 4.3124 | 4.2758 | 4.2406 | 4.3025 | - | 0.004 |

## Phase B and C, seeds

| Arm | lr | Seeds | Mean | 95% interval |
|---|---:|---:|---:|---|
| Dans | 0.004 | 5 | 4.2388 | 4.1989 to 4.2787 |
| CTsq | 0.0028 | 5 | 4.2497 | 4.2185 to 4.2808 |
| CTsqS | 0.004 | 5 | 4.2381 | 4.2020 to 4.2742 |
| T8 | 0.004 | 5 | 4.2564 | 4.2401 to 4.2726 |
| T8x | 0.004 | 3 | 3.5298 | 3.5209 to 3.5387 |

## Rule outcomes

- **CTsq against Dans:** inconclusive at this power (difference +0.0109, 90% CI -0.0233 to +0.0451; Holm p worse 0.567, p beats-by-0.02 1.000)
- **CTsqS against Dans:** inconclusive at this power (difference -0.0007, 90% CI -0.0368 to +0.0354; Holm p worse 0.567, p beats-by-0.02 1.000)
- **Dans against T8:** Dans does not beat it by 0.02 (difference -0.0176, 95% CI -0.0568 to +0.0216, p = 0.559)
- **Dans against T8x:** Dans does not beat it by 0.02 (difference +0.7090, 95% CI +0.6693 to +0.7487, p = 1.000)

## Across sizes (difference from Dans, nats; change d384 minus d704 with Welch 95% interval)

| Arm | d704 | d384 | Change |
|---|---:|---:|---|
| CTsq | +0.0062 | +0.0109 | +0.0047 (-0.0316 to +0.0409) |
| CTsqS | +0.0091 | -0.0007 | -0.0097 (-0.0483 to +0.0288) |
| T8 | +0.0555 | +0.0176 | -0.0379 (-0.0694 to -0.0064) |
