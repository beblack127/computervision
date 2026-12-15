# Two-stage + ensemble re-ranking (best checkpoints, auto-generated)

Models: xpool_9k_s24, xpool_9k_s0, xpool_9k_s1. Score normalisation before averaging: raw. Main setting fixed in advance: P = 20. t2v, MSR-VTT 1k-A. Cost = X-Pool evaluations per query (full ranking of one model = 1000).

| method | models | first stage | P | X-Pool evals/query | R@1 | R@5 | R@10 | MdR | MnR |
|---|---|---|---|---|---|---|---|---|---|
| X-Pool (single model, full) | xpool_9k_s24 | – | all | 1000 | 46.7 | 71.9 | 82.0 | 2.0 | 13.8 |
| two-stage single (own U-Pool → own X-Pool) | xpool_9k_s24 | U-Pool xpool_9k_s24 | 5 | 5 | 45.9 | 68.4 | 80.5 | 2.0 | 15.9 |
| two-stage single (own U-Pool → own X-Pool) | xpool_9k_s24 | U-Pool xpool_9k_s24 | 10 | 10 | 46.3 | 71.0 | 80.5 | 2.0 | 15.7 |
| two-stage single (own U-Pool → own X-Pool) | xpool_9k_s24 | U-Pool xpool_9k_s24 | 20 | 20 | 46.7 | 72.0 | 81.2 | 2.0 | 15.6 |
| two-stage single (own U-Pool → own X-Pool) | xpool_9k_s24 | U-Pool xpool_9k_s24 | 30 | 30 | 46.8 | 72.2 | 81.5 | 2.0 | 15.5 |
| two-stage single (own U-Pool → own X-Pool) | xpool_9k_s24 | U-Pool xpool_9k_s24 | 50 | 50 | 46.7 | 72.3 | 81.6 | 2.0 | 15.4 |
| two-stage single (own U-Pool → own X-Pool) | xpool_9k_s24 | U-Pool xpool_9k_s24 | 100 | 100 | 46.9 | 72.0 | 81.9 | 2.0 | 14.8 |
| X-Pool (single model, full) | xpool_9k_s0 | – | all | 1000 | 46.5 | 71.2 | 82.1 | 2.0 | 14.0 |
| two-stage single (own U-Pool → own X-Pool) | xpool_9k_s0 | U-Pool xpool_9k_s0 | 5 | 5 | 45.4 | 68.4 | 79.0 | 2.0 | 16.0 |
| two-stage single (own U-Pool → own X-Pool) | xpool_9k_s0 | U-Pool xpool_9k_s0 | 10 | 10 | 46.5 | 70.3 | 79.0 | 2.0 | 15.9 |
| two-stage single (own U-Pool → own X-Pool) | xpool_9k_s0 | U-Pool xpool_9k_s0 | 20 | 20 | 46.9 | 71.2 | 81.0 | 2.0 | 15.7 |
| two-stage single (own U-Pool → own X-Pool) | xpool_9k_s0 | U-Pool xpool_9k_s0 | 30 | 30 | 46.8 | 71.2 | 81.7 | 2.0 | 15.6 |
| two-stage single (own U-Pool → own X-Pool) | xpool_9k_s0 | U-Pool xpool_9k_s0 | 50 | 50 | 46.8 | 71.0 | 81.6 | 2.0 | 15.6 |
| two-stage single (own U-Pool → own X-Pool) | xpool_9k_s0 | U-Pool xpool_9k_s0 | 100 | 100 | 46.5 | 71.1 | 81.9 | 2.0 | 14.9 |
| X-Pool (single model, full) | xpool_9k_s1 | – | all | 1000 | 45.3 | 73.0 | 82.0 | 2.0 | 13.1 |
| two-stage single (own U-Pool → own X-Pool) | xpool_9k_s1 | U-Pool xpool_9k_s1 | 5 | 5 | 44.8 | 69.6 | 78.7 | 2.0 | 15.3 |
| two-stage single (own U-Pool → own X-Pool) | xpool_9k_s1 | U-Pool xpool_9k_s1 | 10 | 10 | 44.7 | 71.4 | 78.7 | 2.0 | 15.3 |
| two-stage single (own U-Pool → own X-Pool) | xpool_9k_s1 | U-Pool xpool_9k_s1 | 20 | 20 | 45.0 | 72.4 | 80.7 | 2.0 | 15.1 |
| two-stage single (own U-Pool → own X-Pool) | xpool_9k_s1 | U-Pool xpool_9k_s1 | 30 | 30 | 45.1 | 72.7 | 81.4 | 2.0 | 14.9 |
| two-stage single (own U-Pool → own X-Pool) | xpool_9k_s1 | U-Pool xpool_9k_s1 | 50 | 50 | 45.2 | 72.8 | 81.8 | 2.0 | 14.7 |
| two-stage single (own U-Pool → own X-Pool) | xpool_9k_s1 | U-Pool xpool_9k_s1 | 100 | 100 | 45.1 | 72.7 | 81.7 | 2.0 | 14.2 |
| ensemble of 2 (full) | xpool_9k_s24, xpool_9k_s0 | – | all | 2000 | 46.7 | 71.9 | 81.7 | 2.0 | 13.7 |
| two-stage + ensemble of 2 | xpool_9k_s24, xpool_9k_s0 | mean U-Pool of 2 | 5 | 10 | 46.0 | 68.4 | 80.3 | 2.0 | 15.8 |
| two-stage + ensemble of 2 | xpool_9k_s24, xpool_9k_s0 | mean U-Pool of 2 | 10 | 20 | 46.7 | 70.9 | 80.3 | 2.0 | 15.7 |
| two-stage + ensemble of 2 | xpool_9k_s24, xpool_9k_s0 | mean U-Pool of 2 | 20 | 40 | 46.9 | 71.8 | 81.4 | 2.0 | 15.5 |
| two-stage + ensemble of 2 | xpool_9k_s24, xpool_9k_s0 | mean U-Pool of 2 | 30 | 60 | 46.8 | 71.9 | 81.7 | 2.0 | 15.4 |
| two-stage + ensemble of 2 | xpool_9k_s24, xpool_9k_s0 | mean U-Pool of 2 | 50 | 100 | 46.8 | 72.0 | 81.4 | 2.0 | 15.3 |
| two-stage + ensemble of 2 | xpool_9k_s24, xpool_9k_s0 | mean U-Pool of 2 | 100 | 200 | 46.8 | 71.7 | 81.5 | 2.0 | 14.8 |
| ensemble of 2 (full) | xpool_9k_s24, xpool_9k_s1 | – | all | 2000 | 46.0 | 72.7 | 82.7 | 2.0 | 13.2 |
| two-stage + ensemble of 2 | xpool_9k_s24, xpool_9k_s1 | mean U-Pool of 2 | 5 | 10 | 45.2 | 68.8 | 79.5 | 2.0 | 15.4 |
| two-stage + ensemble of 2 | xpool_9k_s24, xpool_9k_s1 | mean U-Pool of 2 | 10 | 20 | 45.5 | 71.0 | 79.5 | 2.0 | 15.3 |
| two-stage + ensemble of 2 | xpool_9k_s24, xpool_9k_s1 | mean U-Pool of 2 | 20 | 40 | 45.9 | 72.3 | 81.6 | 2.0 | 15.1 |
| two-stage + ensemble of 2 | xpool_9k_s24, xpool_9k_s1 | mean U-Pool of 2 | 30 | 60 | 45.9 | 72.6 | 82.3 | 2.0 | 15.0 |
| two-stage + ensemble of 2 | xpool_9k_s24, xpool_9k_s1 | mean U-Pool of 2 | 50 | 100 | 45.9 | 72.7 | 82.4 | 2.0 | 14.8 |
| two-stage + ensemble of 2 | xpool_9k_s24, xpool_9k_s1 | mean U-Pool of 2 | 100 | 200 | 45.9 | 72.5 | 82.6 | 2.0 | 14.4 |
| ensemble of 2 (full) | xpool_9k_s0, xpool_9k_s1 | – | all | 2000 | 45.9 | 72.6 | 82.2 | 2.0 | 13.4 |
| two-stage + ensemble of 2 | xpool_9k_s0, xpool_9k_s1 | mean U-Pool of 2 | 5 | 10 | 45.4 | 68.9 | 78.9 | 2.0 | 15.5 |
| two-stage + ensemble of 2 | xpool_9k_s0, xpool_9k_s1 | mean U-Pool of 2 | 10 | 20 | 45.7 | 71.0 | 78.9 | 2.0 | 15.4 |
| two-stage + ensemble of 2 | xpool_9k_s0, xpool_9k_s1 | mean U-Pool of 2 | 20 | 40 | 46.0 | 72.4 | 81.3 | 2.0 | 15.1 |
| two-stage + ensemble of 2 | xpool_9k_s0, xpool_9k_s1 | mean U-Pool of 2 | 30 | 60 | 46.0 | 72.6 | 81.9 | 2.0 | 15.0 |
| two-stage + ensemble of 2 | xpool_9k_s0, xpool_9k_s1 | mean U-Pool of 2 | 50 | 100 | 46.0 | 72.4 | 81.8 | 2.0 | 14.9 |
| two-stage + ensemble of 2 | xpool_9k_s0, xpool_9k_s1 | mean U-Pool of 2 | 100 | 200 | 45.8 | 72.3 | 81.9 | 2.0 | 14.4 |
| ensemble of 3 (full) | xpool_9k_s24, xpool_9k_s0, xpool_9k_s1 | – | all | 3000 | 45.7 | 72.1 | 81.7 | 2.0 | 13.4 |
| two-stage + ensemble of 3 | xpool_9k_s24, xpool_9k_s0, xpool_9k_s1 | mean U-Pool of 3 | 5 | 15 | 45.1 | 68.5 | 79.6 | 2.0 | 15.5 |
| two-stage + ensemble of 3 | xpool_9k_s24, xpool_9k_s0, xpool_9k_s1 | mean U-Pool of 3 | 10 | 30 | 45.6 | 70.8 | 79.6 | 2.0 | 15.4 |
| two-stage + ensemble of 3 | xpool_9k_s24, xpool_9k_s0, xpool_9k_s1 | mean U-Pool of 3 | 20 | 60 | 45.9 | 71.9 | 81.1 | 2.0 | 15.2 |
| two-stage + ensemble of 3 | xpool_9k_s24, xpool_9k_s0, xpool_9k_s1 | mean U-Pool of 3 | 30 | 90 | 45.8 | 72.0 | 81.7 | 2.0 | 15.0 |
| two-stage + ensemble of 3 | xpool_9k_s24, xpool_9k_s0, xpool_9k_s1 | mean U-Pool of 3 | 50 | 150 | 45.8 | 71.9 | 81.6 | 2.0 | 15.0 |
| two-stage + ensemble of 3 | xpool_9k_s24, xpool_9k_s0, xpool_9k_s1 | mean U-Pool of 3 | 100 | 300 | 45.8 | 71.9 | 81.5 | 2.0 | 14.4 |
| two-stage + ensemble of 3 | xpool_9k_s24, xpool_9k_s0, xpool_9k_s1 | U-Pool xpool_9k_s24 only | 20 | 60 | 45.8 | 71.7 | 81.0 | 2.0 | 15.6 |

Mean R@1 of the single models: 46.17; main setting: 45.90

## Paired bootstrap over the 1,000 queries (2,000 resamples)

| comparison | ΔR@1 | 95% CI | P(Δ ≤ 0) | queries fixed | queries broken |
|---|---|---|---|---|---|
| two-stage + ensemble of 3 (P=20) vs xpool_9k_s24 | -0.8 | [-2.2, +0.6] | 0.872 | 22 | 30 |
| two-stage + ensemble of 3 (P=20) vs xpool_9k_s0 | -0.6 | [-2.0, +0.8] | 0.821 | 22 | 28 |
| two-stage + ensemble of 3 (P=20) vs xpool_9k_s1 | +0.6 | [-0.6, +1.8] | 0.203 | 23 | 17 |
