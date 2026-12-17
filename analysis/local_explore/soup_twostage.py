import json, torch, numpy as np
from xp import *
def two_stage(first, full, P):
    s = first.clone(); top = first.topk(P, 1).indices
    big = first.max() + 10
    s.scatter_(1, top, full.gather(1, top) + big)
    return s
if __name__ == "__main__":
    res = {}
    heads = [load(f'xpool_9k_s{x}_last')['head'] for x in (24, 0, 1)]
    for name, sd in [('soup3_last', soup_head(heads))] + [(f'xpool_9k_s{x}_last', h) for x, h in zip((24,0,1), heads)]:
        d = load(name); h = Head(sd); P = prep(h, d['frames'])
        full = xpool_scores(h, d['text'], d['frames'], P=P)
        up = xpool_scores(h, d['text'], d['frames'], P=P, alpha=0.0)
        r = {'dump_check_maxdiff': float((full - d['sims']).abs().max()), 'xpool': metrics(full)[0], 'upool': metrics(up)[0]}
        for p in (5, 10, 20, 50): r[f'2stage_P{p}'] = metrics(two_stage(up, full, p))[0]
        res[name] = r
        print(name, {k: (round(v['R1'],1), round(v['R5'],1), round(v['R10'],1), round(v['MnR'],2)) if isinstance(v, dict) else v for k, v in r.items()}, flush=True)
    json.dump(res, open('soup_twostage.json', 'w'), indent=1)
