"""Is the trained pooling head equivalent to a weight-decay-shrunk identity? Replace every head parameter by
c*I (linear), c*1 (LN gamma), 0 (biases/beta) with c = the trained layer's mean diagonal, and score again."""
import json, torch
from xp import *
out = {}
for x in (24, 0, 1):
    name = f'xpool_9k_s{x}_last'; d = load(name); sd = d['head']; sh = {}
    for k, v in sd.items():
        v = v.float()
        if v.ndim == 2: sh[k] = torch.eye(v.shape[0]) * v.diag().mean()
        elif k.endswith('bias'): sh[k] = torch.zeros_like(v)
        else: sh[k] = torch.ones_like(v) * v.mean()      # LN gamma
    r = {}
    for tag, s in (('trained', sd), ('shrunk_identity', sh)):
        h = Head(s); P = prep(h, d['frames'])
        r[tag] = metrics(xpool_scores(h, d['text'], d['frames'], P=P))[0]
        r[tag + '_upool'] = metrics(xpool_scores(h, d['text'], d['frames'], P=P, alpha=0.0))[0]
    out[name] = r
    print(name, {k: (round(v['R1'], 1), round(v['R5'], 1), round(v['R10'], 1), round(v['MnR'], 2)) for k, v in r.items()}, flush=True)
json.dump(out, open('shrink_identity.json', 'w'), indent=1)
