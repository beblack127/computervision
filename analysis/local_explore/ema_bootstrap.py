"""Paired bootstrap (10k resamples over the 1000 test queries) for the EMA run (ema_xpool_s24)."""
import json, numpy as np, torch
from xp import metrics
rng = np.random.default_rng(0); idx = rng.integers(0, 1000, (10000, 1000))
L = lambda p: torch.from_numpy(np.load(p)).float()
S = {'ema': L('data_ema/ema_xpool_s24_model_ema__sims.npy'), 'ema_run_last': L('data_ema/ema_xpool_s24_model_last__sims.npy'),
     'soup3_last': L('data/soup3_last__sims.npy')}
for x in (24, 0, 1): S[f's{x}_last'] = L(f'data/xpool_9k_s{x}_last__sims.npy')
M, H = {}, {}
for k, s in S.items():
    m, r = metrics(s); M[k] = m; H[k] = (r == 0).astype(float)
H['mean3_last'] = np.mean([H['s24_last'], H['s0_last'], H['s1_last']], 0)
def cmp(a, b):
    d = H[a] - H[b]; bs = d[idx].mean(1) * 100
    return {'diff': round(100 * d.mean(), 2), 'ci95': [round(float(np.percentile(bs, 2.5)), 2), round(float(np.percentile(bs, 97.5)), 2)],
            'p_le0': round(float((bs <= 0).mean()), 4), 'only_a': int(((H[a] == 1) & (H[b] == 0)).sum()), 'only_b': int(((H[a] == 0) & (H[b] == 1)).sum())}
out = {'metrics': M, 'compare': {f'{a}_vs_{b}': cmp(a, b) for a, b in
       [('ema', 'ema_run_last'), ('ema', 's24_last'), ('ema', 'mean3_last'), ('ema', 'soup3_last'), ('ema_run_last', 's24_last')]}}
for k, v in out['compare'].items(): print(k, v)
print({k: round(v['R1'], 1) for k, v in M.items()})
json.dump(out, open('ema_bootstrap.json', 'w'), indent=1)
