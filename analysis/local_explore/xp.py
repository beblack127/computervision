"""Local exploration toolkit: exact X-Pool scoring from exported test embeddings + pooling head.
Mirrors third_party/xpool/modules/transformer.py (num_mha_heads=1, eval mode -> no dropout)."""
import glob, json, math, os
import numpy as np
import torch
import torch.nn.functional as F
torch.set_num_threads(2)
D = 512


def load(name, root=os.environ.get('XP_DATA', 'data')):
    t = torch.from_numpy(np.load(f'{root}/{name}__text.npy')).float()
    s = torch.from_numpy(np.load(f'{root}/{name}__sims.npy')).float()
    fr = torch.from_numpy(np.concatenate([np.load(f'{root}/{name}__frames{i}.npy') for i in range(3)])).float()
    hp = f'{root}/{name}__head.pt'
    head = torch.load(hp, weights_only=False) if os.path.exists(hp) else None
    return {'text': t, 'frames': fr, 'sims': s, 'head': head}


def soup_head(heads):
    return {k: sum(h[k].float() for h in heads) / len(heads) for k in heads[0]}


class Head:
    def __init__(self, sd):
        g = lambda k: sd['pool_frames.' + k].float()
        self.ln = [(g(f'layer_norm{i}.weight'), g(f'layer_norm{i}.bias')) for i in (1, 2, 3)]
        self.W = {n: (g(f'cross_attn.{n}.weight'), g(f'cross_attn.{n}.bias')) for n in ('q_proj', 'k_proj', 'v_proj', 'out_proj')}
        self.W['linear_proj'] = (g('linear_proj.weight'), g('linear_proj.bias'))

    def lin(self, x, n):
        W, b = self.W[n]
        return x @ W.t() + b

    def LN(self, x, i):
        w, b = self.ln[i]
        return F.layer_norm(x, (D,), w, b)


def metrics(s):
    """s: [Q, V], GT of query i is video i."""
    gt = s.diag()[:, None]
    ranks = (s > gt).sum(1).numpy()
    return {'R1': 100 * np.mean(ranks == 0), 'R5': 100 * np.mean(ranks < 5), 'R10': 100 * np.mean(ranks < 10),
            'MdR': float(np.median(ranks) + 1), 'MnR': float(np.mean(ranks) + 1)}, ranks


@torch.no_grad()
def prep(h, frames):
    """Per-frame quantities that do not depend on the query."""
    f1 = h.LN(frames, 0)                         # [V, F, D]
    k = h.lin(f1, 'k_proj')                      # [V, F, D]
    vo = h.lin(h.lin(f1, 'v_proj'), 'out_proj')  # out_proj is linear -> apply per frame: [V, F, D]
    return f1, k, vo


@torch.no_grad()
def xpool_scores(h, text, frames, P=None, alpha=1.0, logit_bias=None, query=None, chunk=100, return_w=False):
    """Exact X-Pool score for all pairs, with optional test-time modifications:
       alpha: attention temperature multiplier; logit_bias: [V, F] added to attention logits (gallery-only priors);
       query: [Q, D] text used as the attention query (default: text). Similarity always uses `text`."""
    f1, k, vo = P if P is not None else prep(h, frames)
    qtext = text if query is None else query
    q = h.lin(h.LN(qtext, 0), 'q_proj')                                           # [Q, D]
    tn = F.normalize(text, dim=-1)
    out = []
    for i in range(0, q.shape[0], chunk):
        qi = q[i:i + chunk]
        logits = torch.einsum('qd,vfd->qvf', qi, k) / math.sqrt(D) * alpha         # [c, V, F]
        if logit_bias is not None:
            logits = logits + logit_bias[None]
        w = logits.softmax(-1)
        a = torch.einsum('qvf,vfd->qvd', w, vo) + 0                                # out_proj(attention)
        a = a + 0  # bias of out_proj already inside vo (sum of weights = 1)
        a = h.LN(a, 1)
        o = h.LN(a + h.lin(a, 'linear_proj'), 2)                                    # [c, V, D]
        out.append(torch.einsum('qd,qvd->qv', tn[i:i + chunk], F.normalize(o, dim=-1)))
    return torch.cat(out)
