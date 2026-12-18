"""Final analysis (local): do the weight-averaged models change the failure types found in the Intermediate?
Same definitions as analysis/analyze_dump.py (length buckets, hubness k=10, query-vs-wrong-caption cosine).
Caption similarity uses ONE fixed reference text embedding (xpool_9k_s24_last) for every model, so the
near-duplicate share is comparable across models. Also writes text-only qualitative examples."""
import collections, json, numpy as np, torch
rng = np.random.default_rng(0); idx = rng.integers(0, 1000, (10000, 1000))
meta = json.load(open('data/meta.json')); texts = meta['texts']; vids = meta['video_ids']
L = lambda p: torch.from_numpy(np.load(p)).float()
S = {f's{x}_last': L(f'data/xpool_9k_s{x}_last__sims.npy') for x in (24, 0, 1)}
S['soup3_last'] = L('data/soup3_last__sims.npy')
S['ema_run_last_s24'] = L('data_ema/ema_xpool_s24_model_last__sims.npy')
S['ema_s24'] = L('data_ema/ema_xpool_s24_model_ema__sims.npy')
te = L('data/xpool_9k_s24_last__text.npy'); te = te / te.norm(dim=-1, keepdim=True)
nw = np.array([len(t.split()) for t in texts])
B = {'<=6': nw <= 6, '7-9': (nw >= 7) & (nw <= 9), '10-12': (nw >= 10) & (nw <= 12), '>=13': nw >= 13}
def analyse(s):
    order = s.argsort(1, descending=True).numpy(); ranks = (s > s.diag()[:, None]).sum(1).numpy()
    hit = ranks == 0; top1 = collections.Counter(order[:, 0].tolist())
    nk = np.bincount(order[:, :10].reshape(-1), minlength=1000).astype(float)
    fails = np.where(~hit)[0]; tt = (te[fails] * te[order[fails, 0]]).sum(-1).numpy()
    return {'R1': 100 * hit.mean(), 'per_length_R1': {b: 100 * hit[m].mean() for b, m in B.items()},
            'hub': {'videos_never_top1': int(1000 - len(top1)), 'max_N1': int(max(top1.values())),
                    'N10_skew': float(((nk - nk.mean()) ** 3).mean() / (nk.std() ** 3))},
            'fail': {'n': int(len(fails)), 'share_cos_ge_0.9': float((tt >= 0.9).mean()), 'n_cos_ge_0.9': int((tt >= 0.9).sum())}}, hit, ranks, order
R, H, RK, OR = {}, {}, {}, {}
for k, s in S.items(): R[k], H[k], RK[k], OR[k] = analyse(s)
H['mean3_last'] = np.mean([H[f's{x}_last'] for x in (24, 0, 1)], 0).astype(float)
def bucket_diff(a, b):
    out = {}
    for name, m in list(B.items()) + [('all', np.ones(1000, bool))]:
        d = (H[a].astype(float) - H[b].astype(float)) * m; bs = d[idx].sum(1) / np.maximum(m[idx].sum(1), 1) * 100
        out[name] = {'n': int(m.sum()), 'diff': round(100 * d.sum() / m.sum(), 2),
                     'ci95': [round(float(np.percentile(bs, 2.5)), 2), round(float(np.percentile(bs, 97.5)), 2)]}
    return out
R['bucket_diff_soup3_vs_mean3'] = bucket_diff('soup3_last', 'mean3_last')
R['bucket_diff_ema_vs_same_run_last'] = bucket_diff('ema_s24', 'ema_run_last_s24')
# near-duplicate failures of the baseline: are they the ones that get fixed?
def nd_fix(a, b):
    o = OR[b]; f = np.where(~H[b].astype(bool))[0]; tt = (te[f] * te[o[f, 0]]).sum(-1).numpy()
    nd, other = f[tt >= 0.9], f[tt < 0.9]
    return {'baseline_fails_near_dup': int(len(nd)), 'fixed_near_dup': int(H[a][nd].sum()),
            'baseline_fails_other': int(len(other)), 'fixed_other': int(H[a][other].sum())}
R['near_dup_fix_ema_vs_same_run_last'] = nd_fix('ema_s24', 'ema_run_last_s24')
R['near_dup_fix_soup3_vs_s24_last'] = nd_fix('soup3_last', 's24_last')
json.dump(R, open('final_breakdown.json', 'w'), indent=1, default=float)
# ---- text-only qualitative examples ----
def ex(qi, before, after):
    ob, oa = OR[before][qi], OR[after][qi]
    return {'query_idx': int(qi), 'video': vids[qi], 'query': texts[qi], 'n_words': int(nw[qi]),
            'gt_rank_before': int(RK[before][qi]) + 1, 'gt_rank_after': int(RK[after][qi]) + 1,
            'top1_before': {'video': vids[ob[0]], 'its_test_caption': texts[ob[0]], 'cos_to_query': round(float(te[qi] @ te[ob[0]]), 3)},
            'top1_after': {'video': vids[oa[0]], 'its_test_caption': texts[oa[0]]}}
Q = {}
seeds_miss = sum((~H[f's{x}_last'].astype(bool)).astype(int) for x in (24, 0, 1))
fixed = np.where(H['soup3_last'] & (seeds_miss == 3))[0]; broken = np.where(~H['soup3_last'] & (seeds_miss == 0))[0]
Q['soup3_fixed_all3_seeds_missed'] = [ex(q, 's24_last', 'soup3_last') for q in fixed]
Q['soup3_broken_all3_seeds_hit'] = [ex(q, 's24_last', 'soup3_last') for q in broken]
fe = np.where(H['ema_s24'] & ~H['ema_run_last_s24'])[0]; be = np.where(~H['ema_s24'] & H['ema_run_last_s24'])[0]
Q['ema_fixed_vs_same_run_last'] = [ex(q, 'ema_run_last_s24', 'ema_s24') for q in fe]
Q['ema_broken_vs_same_run_last'] = [ex(q, 'ema_run_last_s24', 'ema_s24') for q in be]
json.dump(Q, open('final_qualitative.json', 'w'), indent=1)
# ---- print ----
for k in S: r = R[k]; print(f"{k:18s} R1 {r['R1']:.1f} | len " + ' '.join(f"{b}:{v:.1f}" for b, v in r['per_length_R1'].items()) + f" | never_top1 {r['hub']['videos_never_top1']} maxN1 {r['hub']['max_N1']} skew {r['hub']['N10_skew']:.2f} | fails {r['fail']['n']} neardup {100*r['fail']['share_cos_ge_0.9']:.1f}%")
for k in ('bucket_diff_soup3_vs_mean3', 'bucket_diff_ema_vs_same_run_last', 'near_dup_fix_ema_vs_same_run_last', 'near_dup_fix_soup3_vs_s24_last'): print(k, R[k])
print({k: len(v) for k, v in Q.items()})
