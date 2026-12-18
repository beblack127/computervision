"""Dual softmax (CAMoE-style DSL) at inference: s * softmax_over_queries(s / T). Uses ALL test queries jointly
(transductive). T = 1/100 (CLIP logit scale), fixed a priori. Paired bootstrap vs the same model without DSL."""
import json, numpy as np, torch
from xp import metrics
rng = np.random.default_rng(0); idx = rng.integers(0, 1000, (10000, 1000))
out = {}
for n in ['xpool_9k_s24_last', 'xpool_9k_s0_last', 'xpool_9k_s1_last', 'soup3_last']:
    s = torch.from_numpy(np.load(f'data/{n}__sims.npy')).float()
    d = s * torch.softmax(s * 100, dim=0)
    m0, r0 = metrics(s); m1, r1 = metrics(d)
    diff = (r1 == 0).astype(float) - (r0 == 0); bs = diff[idx].mean(1) * 100
    out[n] = {'plain': m0, 'dsl': m1, 'diff_R1': round(100 * diff.mean(), 2),
              'ci95': [round(float(np.percentile(bs, 2.5)), 2), round(float(np.percentile(bs, 97.5)), 2)]}
    print(n, round(m0['R1'], 1), '->', round(m1['R1'], 1), 'R5', round(m1['R5'], 1), 'MnR', round(m1['MnR'], 2), out[n]['ci95'])
json.dump(out, open('dsl_check.json', 'w'), indent=1)
