# Proxy screening (frozen features, pooling head only) — reference = `xpool`

PROXY numbers are only for ranking ideas; never report them as results.

| config | seeds | R@1 | R@5 | R@10 | MnR | ΔR@1 vs ref (per seed) | G2 |
|---|---|---|---|---|---|---|---|
| mean | 3 | 41.90 ± 0.00 | 68.9 | 79.2 | 17.4 | +32.93 (+32.9, +32.9, +33.0) | ✅ |
| mixed_aux05_lr3e-4 | 3 | 12.80 ± 0.17 | 32.6 | 42.3 | 99.6 | +3.83 (+3.6, +3.9, +4.0) | ✅ |
| mixed_aux05 | 3 | 12.63 ± 0.15 | 32.7 | 42.5 | 99.3 | +3.67 (+3.5, +3.6, +3.9) | ✅ |
| mixed | 3 | 9.13 ± 0.06 | 21.2 | 31.7 | 128.5 | +0.17 (+0.1, +0.1, +0.3) | ❌ |
| xpool | 3 | 8.97 ± 0.06 | 21.0 | 31.1 | 129.2 | – | ref |
| adatemp_lr3e-4 | 3 | 8.50 ± 0.17 | 20.0 | 27.6 | 140.3 | -0.47 (-0.4, -0.7, -0.3) | ❌ |
| adatemp | 3 | 8.40 ± 0.20 | 20.0 | 27.7 | 140.7 | -0.57 (-0.8, -0.6, -0.3) | ❌ |
