import json, torch, numpy as np
from xp import *
from soup_twostage import two_stage
rng = np.random.default_rng(0); B = 10000
idx = rng.integers(0, 1000, (B, 1000))
heads = [load(f'xpool_9k_s{x}_last')['head'] for x in (24, 0, 1)]
def hits(name, sd):
    d = load(name); h = Head(sd); P = prep(h, d['frames'])
    full = xpool_scores(h, d['text'], d['frames'], P=P); up = xpool_scores(h, d['text'], d['frames'], P=P, alpha=0.0)
    return {'full': metrics(full)[1] == 0, 'p20': metrics(two_stage(up, full, 20))[1] == 0}
S = hits('soup3_last', soup_head(heads))
base = {x: hits(f'xpool_9k_s{x}_last', h)['full'] for x, h in zip((24, 0, 1), heads)}
mean_base = np.mean([base[x] for x in base], 0)          # per-query 3-seed average hit
def cmp(a, b):
    d = a.astype(float) - b.astype(float); bs = d[idx].mean(1) * 100
    return {'diff': round(100 * d.mean(), 2), 'ci95': [round(float(np.percentile(bs, 2.5)), 2), round(float(np.percentile(bs, 97.5)), 2)],
            'p_le0': round(float((bs <= 0).mean()), 4), 'wins': int(((a == 1) & (b < 1)).sum()) if b.dtype != bool else int((a & ~b).sum()),
            'losses': int(((a == 0) & (b > 0)).sum()) if b.dtype != bool else int((~a & b).sum())}
out = {}
for k in ('full', 'p20'):
    for x in (24, 0, 1): out[f'soup_{k}_vs_s{x}_last'] = cmp(S[k], base[x])
    out[f'soup_{k}_vs_mean3_last'] = cmp(S[k], mean_base)
for k, v in out.items(): print(k, v)
json.dump({'B': B, 'seed': 0, 'unit': 'R@1 points, paired over the 1000 test queries', 'results': out}, open('soup_bootstrap.json', 'w'), indent=1)
