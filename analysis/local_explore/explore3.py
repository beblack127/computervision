import os, sys, time, json, math
import torch, torch.nn.functional as F, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from xp import load, Head, soup_head, prep, xpool_scores, metrics

MODELS = sys.argv[1].split(',')


@torch.no_grad()
def xpool_custom(h, text, frames, P, logits_fn=None, frame_mask=None, chunk=100):
    """X-Pool with a custom transform of the attention logits [c, V, F] (e.g. temporal smoothing),
    or a frame subset mask [S, F] (segments) -> returns scores [Q, V] (or [S, Q, V] with masks)."""
    f1, k, vo = P
    q = h.lin(h.LN(text, 0), 'q_proj')
    tn = F.normalize(text, dim=-1)
    outs = []
    for i in range(0, q.shape[0], chunk):
        logits = torch.einsum('qd,vfd->qvf', q[i:i + chunk], k) / math.sqrt(512)
        if logits_fn is not None:
            logits = logits_fn(logits)
        masks = [None] if frame_mask is None else list(frame_mask)
        res = []
        for m in masks:
            lg = logits if m is None else logits.masked_fill(~m[None, None, :], -1e9)
            w = lg.softmax(-1)
            a = h.LN(torch.einsum('qvf,vfd->qvd', w, vo), 1)
            o = h.LN(a + h.lin(a, 'linear_proj'), 2)
            res.append(torch.einsum('qd,qvd->qv', tn[i:i + chunk], F.normalize(o, dim=-1)))
        outs.append(torch.stack(res))
    out = torch.cat(outs, dim=1)
    return out[0] if frame_mask is None else out


def smooth(rho):
    def fn(lg):
        pad = F.pad(lg, (1, 1), mode='replicate')
        nb = (pad[..., :-2] + pad[..., 2:]) / 2
        return (1 - rho) * lg + rho * nb
    return fn


for m in MODELS:
    data = load(m)
    if data['head'] is None:
        data['head'] = soup_head([load(f'xpool_9k_s{s}_last')['head'] for s in (24, 0, 1)])
    h = Head(data['head']); t, fr = data['text'], data['frames']; P = prep(h, fr)
    t0 = time.time()
    base = xpool_scores(h, t, fr, P=P)
    r = {'base': metrics(base)[0]['R1']}
    # (d) temporal smoothing of attention logits
    r['smooth'] = {rho: metrics(xpool_custom(h, t, fr, P, logits_fn=smooth(rho)))[0]['R1'] for rho in [0.25, 0.5, 0.75]}
    # (b) frame-norm prior (raw CLIP frame norm, z-scored over the gallery)
    nz = fr.norm(dim=-1); nz = (nz - nz.mean()) / nz.std()
    r['normprior'] = {g: metrics(xpool_custom(h, t, fr, P, logits_fn=lambda lg, g=g: lg + g * nz[None]))[0]['R1'] for g in [-0.5, 0.5, 1.0]}
    # (e) segment-level pooling: max over temporal segments, blended with the global score
    for nseg in [2, 3, 4]:
        L = 12 // nseg
        masks = torch.zeros(nseg, 12, dtype=torch.bool)
        for s in range(nseg):
            masks[s, s * L:(s + 1) * L] = True
        seg = xpool_custom(h, t, fr, P, frame_mask=masks)          # [S, Q, V]
        segmax = seg.max(0).values
        r[f'seg{nseg}'] = {lam: metrics((1 - lam) * base + lam * segmax)[0]['R1'] for lam in [0.1, 0.25, 0.5, 1.0]}
    print(json.dumps({m: r}), flush=True)
    print(f'# {m} {time.time()-t0:.0f}s', flush=True)
