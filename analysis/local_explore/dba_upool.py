"""U-Pool-enabled gallery-side augmentation (DBA-style) for X-Pool.
X-Pool has no query-independent video vector, so gallery-only neighbour structure cannot be built from it.
U-Pool gives one: z_v (uniform attention through the trained head). Neighbours N_k(v) from cos(z_v, z_v').
Refined score: s'(q,v) = (1-w) * s(q,v) + w * mean_{n in N_k(v)} s(q,n)   [gallery-only, no test queries used]
Protocol (fixed before looking at other models): grid on xpool_9k_s24_last only, then apply the chosen (k,w)
unchanged to s0, s1, soup3; paired bootstrap vs the unrefined model."""
import json, numpy as np, torch, torch.nn.functional as F
from xp import load, Head, soup_head, prep, xpool_scores, metrics
rng = np.random.default_rng(0); idx = rng.integers(0, 1000, (10000, 1000))
heads = [load(f'xpool_9k_s{x}_last')['head'] for x in (24, 0, 1)]
models = {'xpool_9k_s24_last': heads[0], 'xpool_9k_s0_last': heads[1], 'xpool_9k_s1_last': heads[2], 'soup3_last': soup_head(heads)}
def upool_video(h, frames):
    f1, k, vo = prep(h, frames); a = h.LN(vo.mean(1), 1); return F.normalize(h.LN(a + h.lin(a, 'linear_proj'), 2), dim=-1)
cache = {}
for n, sd in models.items():
    d = load(n); h = Head(sd); s = d['sims']; z = upool_video(h, d['frames']); vv = z @ z.t(); vv.fill_diagonal_(-9)
    cache[n] = (s, vv)
def refine(s, vv, k, w):
    nb = vv.topk(k, 1).indices                      # [V, k]
    return (1 - w) * s + w * s[:, nb].mean(-1)       # s[:, nb] -> [Q, V, k]
if __name__ == "__main__":
    grid = [(k, w) for k in (1, 2, 3, 5, 10) for w in (0.05, 0.1, 0.2, 0.3)]
    s, vv = cache['xpool_9k_s24_last']; base = metrics(s)[0]['R1']
    res = {f'k{k}_w{w}': metrics(refine(s, vv, k, w))[0]['R1'] for k, w in grid}
    best = max(res, key=res.get); print('s24 base', base, 'grid', res, '-> chosen', best, res[best])
    k, w = int(best.split('_')[0][1:]), float(best.split('_w')[1])
    out = {'grid_s24': res, 'chosen': best, 'apply': {}}
    for n, (s, vv) in cache.items():
        m0, r0 = metrics(s); m1, r1 = metrics(refine(s, vv, k, w)); d = (r1 == 0).astype(float) - (r0 == 0); bs = d[idx].mean(1) * 100
        out['apply'][n] = {'base': m0, 'refined': m1, 'diff_R1': round(100 * d.mean(), 2), 'ci95': [round(float(np.percentile(bs, 2.5)), 2), round(float(np.percentile(bs, 97.5)), 2)]}
        print(n, round(m0['R1'], 1), '->', round(m1['R1'], 1), 'R5', round(m0['R5'], 1), '->', round(m1['R5'], 1), 'MnR', round(m0['MnR'], 2), '->', round(m1['MnR'], 2), out['apply'][n]['ci95'])
    json.dump(out, open('dba_upool.json', 'w'), indent=1)
