"""Controls for U-Pool gallery augmentation: (1) neighbour source: U-Pool vs mean-pooled raw CLIP frames vs random;
(2) robustness band of (k, w) on the models NOT used for selection; (3) pooled paired test over held-out models."""
import json, numpy as np, torch, torch.nn.functional as F
from scipy.stats import binomtest
from xp import load, Head, soup_head, prep, metrics
from dba_upool import upool_video, refine, models
rng = np.random.default_rng(0); idx = rng.integers(0, 1000, (10000, 1000))
out = {'neighbour_source_k5_w0.1': {}, 'band_heldout': {}, 'pooled_heldout': {}}
hits = {}
for n, sd in models.items():
    d = load(n); h = Head(sd); s = d['sims']
    srcs = {'upool': upool_video(h, d['frames']), 'mean_clip_frames': F.normalize(d['frames'].mean(1), dim=-1)}
    g = torch.Generator().manual_seed(0); srcs['random'] = F.normalize(torch.randn(1000, 64, generator=g), dim=-1)
    out['neighbour_source_k5_w0.1'][n] = {'base': round(metrics(s)[0]['R1'], 1)}
    for nm, z in srcs.items():
        vv = z @ z.t(); vv.fill_diagonal_(-9)
        m, r = metrics(refine(s, vv, 5, 0.1)); out['neighbour_source_k5_w0.1'][n][nm] = {'R1': round(m['R1'], 1), 'R10': round(m['R10'], 1), 'MnR': round(m['MnR'], 2)}
        if nm == 'upool':
            hits[n] = ((r == 0).astype(int), (metrics(s)[1] == 0).astype(int))
            out['band_heldout'][n] = {f'k{k}_w{w}': round(metrics(refine(s, vv, k, w))[0]['R1'], 1) for k in (2, 5, 10) for w in (0.05, 0.1)}
    print(n, out['neighbour_source_k5_w0.1'][n]); print('  band', out['band_heldout'][n])
for name, ms in [('s0+s1', ['xpool_9k_s0_last', 'xpool_9k_s1_last'])]:
    a = np.concatenate([hits[m][0] for m in ms]); b = np.concatenate([hits[m][1] for m in ms])
    imp, wor = int(((a == 1) & (b == 0)).sum()), int(((a == 0) & (b == 1)).sum())
    d = (a - b).astype(float); I = np.random.default_rng(1).integers(0, len(d), (10000, len(d))); bs = d[I].mean(1) * 100
    out['pooled_heldout'][name] = {'diff_R1': round(100 * d.mean(), 2), 'ci95': [round(float(np.percentile(bs, 2.5)), 2), round(float(np.percentile(bs, 97.5)), 2)],
                                   'fixed': imp, 'broken': wor, 'sign_p': round(binomtest(imp, imp + wor, 0.5).pvalue, 4)}
    print(name, out['pooled_heldout'][name])
json.dump(out, open('dba_controls.json', 'w'), indent=1)
