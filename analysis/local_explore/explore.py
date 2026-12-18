import os, sys, time, json, math
import torch, torch.nn.functional as F, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from xp import load, Head, soup_head, prep, xpool_scores, metrics

MODELS = sys.argv[1].split(',') if len(sys.argv) > 1 else ['xpool_9k_s24_last', 'xpool_9k_s0_last', 'xpool_9k_s1_last', 'soup3_last']
IDEAS = sys.argv[2].split(',') if len(sys.argv) > 2 else ['alpha', 'multialpha', 'idf', 'redund', 'framemax', 'prf']


@torch.no_grad()
def frame_idf(frames, K=100, chunk=1000):
    """Gallery-only prior: how 'generic' each frame is = mean of its top-K cosines to frames of OTHER videos."""
    V, Fn, D = frames.shape
    G = F.normalize(frames.reshape(V * Fn, D), dim=-1)
    vid = torch.arange(V).repeat_interleave(Fn)
    out = torch.empty(V * Fn)
    for i in range(0, V * Fn, chunk):
        S = G[i:i + chunk] @ G.t()
        S[vid[i:i + chunk][:, None] == vid[None, :]] = -2
        out[i:i + chunk] = S.topk(K, dim=1).values.mean(1)
    out = out.reshape(V, Fn)
    return (out - out.mean()) / out.std()


@torch.no_grad()
def redundancy(frames, tau=0.05):
    """Intra-video density of each frame: log sum_f' exp((cos(f,f')-1)/tau). High = many near-duplicates."""
    Fn_ = F.normalize(frames, dim=-1)
    C = torch.einsum('vfd,vgd->vfg', Fn_, Fn_)
    return torch.logsumexp((C - 1) / tau, dim=-1)                                   # [V, F]


def run(name, data, h, P):
    t, fr = data['text'], data['frames']
    base = xpool_scores(h, t, fr, P=P)
    res = {'repro_err': float((base - data['sims']).abs().max()), 'base': metrics(base)[0]}
    if 'alpha' in IDEAS:
        res['alpha'] = {a: metrics(xpool_scores(h, t, fr, P=P, alpha=a))[0]['R1'] for a in [0.5, 0.75, 1.25, 1.5, 2.0, 3.0]}
    if 'multialpha' in IDEAS:
        S = {a: xpool_scores(h, t, fr, P=P, alpha=a) for a in [0.75, 1.0, 1.5, 2.0]}
        res['multialpha'] = {'1+1.5': metrics((S[1.0] + S[1.5]) / 2)[0]['R1'], '1+2': metrics((S[1.0] + S[2.0]) / 2)[0]['R1'],
                             '.75+1+1.5': metrics((S[0.75] + S[1.0] + S[1.5]) / 3)[0]['R1'],
                             'all4': metrics(sum(S.values()) / 4)[0]['R1']}
    if 'idf' in IDEAS:
        idf = frame_idf(fr)
        res['idf'] = {g: metrics(xpool_scores(h, t, fr, P=P, logit_bias=-g * idf))[0]['R1'] for g in [0.25, 0.5, 1.0, 2.0, 4.0]}
    if 'redund' in IDEAS:
        for tau in [0.02, 0.05]:
            r = redundancy(fr, tau)
            res[f'redund_tau{tau}'] = {b: metrics(xpool_scores(h, t, fr, P=P, logit_bias=-b * r))[0]['R1'] for b in [0.25, 0.5, 1.0]}
    if 'framemax' in IDEAS:
        fm = torch.einsum('qd,vfd->qvf', F.normalize(t, dim=-1), F.normalize(fr, dim=-1)).max(-1).values
        res['framemax'] = {g: metrics(base + g * fm)[0]['R1'] for g in [0.1, 0.25, 0.5, 1.0]}
    if 'lenalpha' in IDEAS:
        meta = json.load(open(os.path.join(os.environ.get('XP_DATA', 'data'), 'meta.json')))
        L = torch.tensor([len(x.split()) for x in meta['texts']]).float()
        S = {a: xpool_scores(h, t, fr, P=P, alpha=a) for a in [0.75, 1.0, 1.5]}
        out = {}
        for cut in [6, 9, 12]:
            for lo, hi in [(0.75, 1.0), (1.0, 1.5), (0.75, 1.5), (1.5, 1.0), (1.0, 0.75)]:
                sel = torch.where((L <= cut)[:, None], S[lo], S[hi])
                out[f'<= {cut}:{lo} else {hi}'] = metrics(sel)[0]['R1']
        res['lenalpha'] = out
    if 'prf' in IDEAS:
        out = {}
        # cheaper PRF: expand the attention query with the mean frame feature of the top-k videos' attended frames
        tn = F.normalize(t, dim=-1)
        vm = F.normalize(fr.mean(1), dim=-1)                                         # mean frame vector per video
        for k in [3, 5, 10]:
            top = base.topk(k, dim=1).indices
            fb = vm[top].mean(1)                                                     # [Q, D]
            for beta in [0.25, 0.5, 1.0]:
                q = F.normalize(tn + beta * fb, dim=-1) * t.norm(dim=-1, keepdim=True)
                out[f'k{k}_b{beta}_attn'] = metrics(xpool_scores(h, t, fr, P=P, query=q))[0]['R1']
        res['prf'] = out
    return res


heads = {}
for m in MODELS:
    data = load(m)
    if data['head'] is None:                       # soup: average the three seed heads of the same checkpoint kind
        kind = m.split('_')[-1]
        data['head'] = soup_head([load(f'xpool_9k_s{s}_{kind}')['head'] for s in (24, 0, 1)])
    h = Head(data['head'])
    P = prep(h, data['frames'])
    t0 = time.time()
    r = run(m, data, h, P)
    print(json.dumps({m: r}), flush=True)
    print(f'# {m} done in {time.time()-t0:.0f}s', flush=True)
