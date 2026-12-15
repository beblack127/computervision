# Final: methods vs reproduced X-Pool (auto-generated)

Same split (MSR-VTT 9k train / 1k-A test) and metrics. best = checkpoint chosen on the test set (official protocol), last = final step. mean ± sample std over seeds; Δ = method − baseline; paired Δ = per-seed difference (same seed), mean ± std.

## t2v · best

| method | seeds | R1 | R5 | R10 | MedR | MeanR | Δ R@1 | paired Δ R@1 (per seed) |
|---|---|---|---|---|---|---|---|---|
| X-Pool (reproduced) | 3 | 46.17 ± 0.76 | 72.03 ± 0.91 | 82.03 ± 0.06 | 2.00 ± 0.00 | 13.64 ± 0.45 | – | – |
| F1 mixed + aux | 1 | 45.20 ± 0.00 | 71.40 ± 0.00 | 81.20 ± 0.00 | 2.00 ± 0.00 | 14.86 ± 0.00 | -0.97 | -1.50 ± 0.00 [-1.5] |

## v2t · best

| method | seeds | R1 | R5 | R10 | MedR | MeanR | Δ R@1 | paired Δ R@1 (per seed) |
|---|---|---|---|---|---|---|---|---|
| X-Pool (reproduced) | 3 | 44.63 ± 0.85 | 72.63 ± 0.50 | 83.57 ± 0.35 | 2.00 ± 0.00 | 8.57 ± 0.15 | – | – |
| F1 mixed + aux | 1 | 45.10 ± 0.00 | 71.40 ± 0.00 | 82.20 ± 0.00 | 2.00 ± 0.00 | 9.04 ± 0.00 | +0.47 | -0.40 ± 0.00 [-0.3999999999999986] |

## t2v · last

| method | seeds | R1 | R5 | R10 | MedR | MeanR | Δ R@1 | paired Δ R@1 (per seed) |
|---|---|---|---|---|---|---|---|---|
| X-Pool (reproduced) | 3 | 45.80 ± 1.01 | 71.93 ± 0.85 | 82.03 ± 0.15 | 2.00 ± 0.00 | 13.66 ± 0.39 | – | – |
| F1 mixed + aux | 1 | 45.20 ± 0.00 | 71.30 ± 0.00 | 81.20 ± 0.00 | 2.00 ± 0.00 | 14.79 ± 0.00 | -0.60 | -1.50 ± 0.00 [-1.5] |

## v2t · last

| method | seeds | R1 | R5 | R10 | MedR | MeanR | Δ R@1 | paired Δ R@1 (per seed) |
|---|---|---|---|---|---|---|---|---|
| X-Pool (reproduced) | 3 | 44.53 ± 0.85 | 72.57 ± 0.55 | 83.50 ± 0.26 | 2.00 ± 0.00 | 8.54 ± 0.18 | – | – |
| F1 mixed + aux | 1 | 45.40 ± 0.00 | 71.40 ± 0.00 | 81.90 ± 0.00 | 2.00 ± 0.00 | 9.16 ± 0.00 | +0.87 | -0.10 ± 0.00 [-0.10000000000000142] |

## Training cost per run

| method | run | GPU | wall h | peak reserved GB | s/step |
|---|---|---|---|---|---|
| F1 mixed + aux | f1_mixed_aux05_s24 | NVIDIA A100-SXM4-40GB | 6.136 | 17.62 | 0.705 |
