"""Headroom check for the Final methods (no training, uses trained baseline runs).

Question: before spending A100 hours, how much could F1 (query-wise mixing of the query-dependent X-Pool
vector z_x and the query-agnostic U-Pool vector z_u) or F2 (query-adaptive attention temperature) gain
*if* the per-query choice were perfect?  These are ORACLE upper bounds (they look at the ground truth),
reported only as motivation, never as results.

Per run (dump_model_best/dump_original.pt + model_best.pth):
  * embedding-space mixing z(b) = (1-b) z_x + b z_u (exactly what F1 computes), b on a grid:
      - fixed b for all queries (b=0 is X-Pool, b=1 is U-Pool)
      - oracle b per query (best rank over the grid)
  * attention temperature alpha on a grid: fixed alpha vs oracle alpha per query
  * oracle choice between X-Pool and U-Pool scores
  * does the preferred b / alpha depend on the query? (by query length; share of queries whose best b > 0)

  python analysis/headroom.py --runs RUNS/xpool_9k_s24 RUNS/xpool_9k_s0 RUNS/xpool_9k_s1 --out_dir OUT
"""
import argparse
import json
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.dirname(__file__))
from cost_tradeoff import metrics, ranks_of, xpool_kv  # noqa: E402
from failure_gallery import load_pooling  # noqa: E402
from pooling_budget import _head, upool_embed, xpool_sims_alpha  # noqa: E402

LEN_BUCKETS = [(0, 6, "<=6"), (7, 9, "7-9"), (10, 12, "10-12"), (13, 10 ** 9, ">=13")]


@torch.no_grad()
def mixing_parts(pool, text, frames, chunk=64):
    """Pieces to score z(b) = (1-b) z_x + b z_u for any b without recomputing attention.
    Returns [T, V] matrices: tx = t^.z_x, nx2 = |z_x|^2, xu = z_x.z_u ; and [T, V] tu = t^.z_u, [V] nu2."""
    import math
    ca = pool.cross_attn
    H, hd = ca.num_heads, ca.head_dim
    Q, D = text.shape
    k, v = xpool_kv(pool, frames)
    q = ca.q_proj(pool.layer_norm1(text)).view(Q, H, hd)
    tn = F.normalize(text, dim=-1)
    z_u = upool_embed(pool, frames)                                       # [V, D]
    tx, nx2, xu = [], [], []
    for i in range(0, frames.shape[0], chunk):
        kk, vv = k[i:i + chunk], v[i:i + chunk]
        w = F.softmax(torch.einsum("qhd,nhfd->nqhf", q, kk) / math.sqrt(hd), dim=-1)
        z_x = _head(pool, torch.einsum("nqhf,nhfd->nqhd", w, vv).reshape(kk.shape[0], Q, D))  # [n, Q, D]
        tx.append(torch.einsum("qd,nqd->qn", tn, z_x))
        nx2.append((z_x * z_x).sum(-1).t())
        xu.append(torch.einsum("nqd,nd->qn", z_x, z_u[i:i + chunk]))
    tu = tn @ z_u.t()
    return torch.cat(tx, 1), torch.cat(nx2, 1), torch.cat(xu, 1), tu, (z_u * z_u).sum(-1)


def mixed_sims(parts, b):
    """cos(t, (1-b) z_x + b z_u) for scalar b or per-query b [T]."""
    tx, nx2, xu, tu, nu2 = parts
    b = torch.as_tensor(b, dtype=tx.dtype)
    b = b[:, None] if b.ndim == 1 else b
    num = (1 - b) * tx + b * tu
    den = ((1 - b) ** 2 * nx2 + b ** 2 * nu2[None, :] + 2 * b * (1 - b) * xu).clamp_min(1e-12).sqrt()
    return num / den


def oracle_ranks(rank_list):
    """rank_list: list of [T] rank arrays (one per choice) -> per-query best rank and argmin index."""
    R = np.stack(rank_list, 0)
    return R.min(0), R.argmin(0)


def length_of(texts):
    return np.array([len(t.split()) for t in texts])


def by_length(values, lengths):
    out = {}
    for lo, hi, name in LEN_BUCKETS:
        m = (lengths >= lo) & (lengths <= hi)
        out[name] = {"n": int(m.sum()), "mean": float(np.mean(values[m])) if m.any() else None}
    return out


def analyze_run(run_dir, a, device):
    d = torch.load(os.path.join(run_dir, "dump_model_best", "dump_original.pt"), weights_only=False)
    assert list(d["query_video_ids"]) == list(d["video_ids"])
    text, frames = d["text_embeds"].float().to(device), d["vid_embeds"].float().to(device)
    pool = load_pooling(os.path.join(run_dir, "model_best.pth")).to(device).eval()
    lengths = length_of(d["texts"])
    R = {"run": os.path.basename(os.path.normpath(run_dir))}

    parts = tuple(p.cpu() for p in mixing_parts(pool, text, frames))
    s_x_check = mixed_sims(parts, 0.0)
    R["sanity_b0_vs_dump_max_abs_diff"] = float((s_x_check - d["sims"].float()).abs().max())

    # ---- F1: embedding-space mixing
    grid_b = a.b_grid
    ranks_b = [ranks_of(mixed_sims(parts, b)) for b in grid_b]
    R["mix_fixed_b"] = [dict(metrics(r), b=b) for b, r in zip(grid_b, ranks_b)]
    best_rank, arg = oracle_ranks(ranks_b)
    R["mix_oracle_b"] = metrics(best_rank)
    # "best b" counted only for queries where b changes the rank (ties -> smallest b = X-Pool side)
    changes = np.stack(ranks_b).std(0) > 0
    b_star = np.asarray(grid_b)[arg]
    R["mix_best_b"] = {"share_queries_where_b_matters": float(changes.mean()),
                       "share_best_b_gt0_among_those": float((b_star[changes] > 0).mean()) if changes.any() else None,
                       "mean_best_b_by_length(where b matters)": by_length(b_star[changes], lengths[changes]),
                       "corr_best_b_vs_length(where b matters)": float(np.corrcoef(b_star[changes], lengths[changes])[0, 1])
                       if changes.sum() > 2 else None}

    # ---- oracle between the two score rules (what score-level gating could reach)
    rx, ru = ranks_b[0], ranks_b[-1]
    R["oracle_xpool_or_upool"] = metrics(np.minimum(rx, ru))
    R["_xpool_ranks"] = [int(x) for x in rx]   # for the across-seed control in summarize()

    # ---- F2: attention temperature
    ranks_a = []
    for al in a.alpha_grid:
        s = xpool_sims_alpha(pool, text, frames, al).cpu()
        ranks_a.append(ranks_of(s))
    R["temp_fixed_alpha"] = [dict(metrics(r), alpha=al) for al, r in zip(a.alpha_grid, ranks_a)]
    best_a, arg_a = oracle_ranks(ranks_a)
    R["temp_oracle_alpha"] = metrics(best_a)
    ch_a = np.stack(ranks_a).std(0) > 0
    a_star = np.asarray(a.alpha_grid)[arg_a]
    R["temp_best_alpha"] = {"share_queries_where_alpha_matters": float(ch_a.mean()),
                            "mean_best_alpha_by_length(where alpha matters)": by_length(a_star[ch_a], lengths[ch_a]),
                            "corr_best_alpha_vs_length(where alpha matters)": float(np.corrcoef(a_star[ch_a], lengths[ch_a])[0, 1])
                            if ch_a.sum() > 2 else None}
    return R


def _ms(v):
    v = np.asarray([x for x in v if x is not None], dtype=float)
    return {"mean": float(v.mean()), "std": float(v.std(ddof=1)) if len(v) > 1 else 0.0, "values": v.tolist()}


def summarize(runs):
    S = {"runs": [r["run"] for r in runs], "n": len(runs),
         "note": "ORACLE upper bounds use the ground truth; motivation only, never a result."}
    m = ["R1", "R5", "R10", "MnR"]
    S["mix_fixed_b"] = [{"b": row["b"], **{k: _ms([r["mix_fixed_b"][i][k] for r in runs]) for k in m}}
                        for i, row in enumerate(runs[0]["mix_fixed_b"])]
    S["temp_fixed_alpha"] = [{"alpha": row["alpha"], **{k: _ms([r["temp_fixed_alpha"][i][k] for r in runs]) for k in m}}
                             for i, row in enumerate(runs[0]["temp_fixed_alpha"])]
    for key in ["mix_oracle_b", "temp_oracle_alpha", "oracle_xpool_or_upool"]:
        S[key] = {k: _ms([r[key][k] for r in runs]) for k in m}
    if len(runs) > 1:
        # CONTROL for oracle selection bias: pick, per query, the best of the SAME method trained with different
        # seeds. Any gain here comes from choosing with the ground truth, not from a better method.
        X = np.stack([np.asarray(r["_xpool_ranks"]) for r in runs])
        S["control_oracle_across_seeds_xpool"] = metrics(X.min(0))
        S["control_note"] = (f"best-of-{len(runs)} seeds of plain X-Pool per query; compare oracle gains against this "
                             "(oracle b uses 11 choices, oracle alpha 9 choices, so even this control is conservative)")
    S["mix_best_b"] = {k: _ms([r["mix_best_b"][k] for r in runs])
                       for k in ["share_queries_where_b_matters", "share_best_b_gt0_among_those",
                                 "corr_best_b_vs_length(where b matters)"]}
    S["mix_best_b_by_length"] = {b: _ms([r["mix_best_b"]["mean_best_b_by_length(where b matters)"][b]["mean"] for r in runs])
                                 for b in [x[2] for x in LEN_BUCKETS]}
    S["temp_best_alpha"] = {k: _ms([r["temp_best_alpha"][k] for r in runs])
                            for k in ["share_queries_where_alpha_matters", "corr_best_alpha_vs_length(where alpha matters)"]}
    S["temp_best_alpha_by_length"] = {b: _ms([r["temp_best_alpha"]["mean_best_alpha_by_length(where alpha matters)"][b]["mean"]
                                              for r in runs]) for b in [x[2] for x in LEN_BUCKETS]}
    return S


def f(x, p=1):
    return f"{x['mean']:.{p}f} ± {x['std']:.{p}f}"


def to_md(S):
    L = [f"# Headroom for F1 / F2 (auto-generated, {S['n']} runs: {', '.join(S['runs'])})", "",
         "⚠️ " + S["note"], "",
         "## F1: mixing z = (1-b)·z_x + b·z_u (b=0 X-Pool, b=1 U-Pool)", "",
         "| b (same for all queries) | R@1 | R@5 | R@10 | MnR |", "|---|---|---|---|---|"]
    L += [f"| {r['b']} | {f(r['R1'])} | {f(r['R5'])} | {f(r['R10'])} | {f(r['MnR'])} |" for r in S["mix_fixed_b"]]
    o = S["mix_oracle_b"]
    L += [f"| **oracle b per query** | {f(o['R1'])} | {f(o['R5'])} | {f(o['R10'])} | {f(o['MnR'])} |", "",
          f"- queries whose rank depends on b: {f(S['mix_best_b']['share_queries_where_b_matters'], 3)}",
          f"- of those, best b > 0 (wants some query-agnostic part): {f(S['mix_best_b']['share_best_b_gt0_among_those'], 3)}",
          f"- corr(best b, query length): {f(S['mix_best_b']['corr_best_b_vs_length(where b matters)'], 3)}",
          "- mean best b by query length: " + ", ".join(f"{k} {f(v, 2)}" for k, v in S["mix_best_b_by_length"].items()),
          f"- oracle choice between X-Pool and U-Pool scores: R@1 {f(S['oracle_xpool_or_upool']['R1'])}",
          (f"- CONTROL (selection bias): best of {S['n']} seeds of plain X-Pool per query: "
           f"R@1 {S['control_oracle_across_seeds_xpool']['R1']:.1f}" if "control_oracle_across_seeds_xpool" in S else ""), "",
          "## F2: attention logits × alpha", "", "| alpha | R@1 | R@5 | R@10 | MnR |", "|---|---|---|---|---|"]
    L += [f"| {r['alpha']} | {f(r['R1'])} | {f(r['R5'])} | {f(r['R10'])} | {f(r['MnR'])} |" for r in S["temp_fixed_alpha"]]
    o = S["temp_oracle_alpha"]
    L += [f"| **oracle alpha per query** | {f(o['R1'])} | {f(o['R5'])} | {f(o['R10'])} | {f(o['MnR'])} |", "",
          f"- queries whose rank depends on alpha: {f(S['temp_best_alpha']['share_queries_where_alpha_matters'], 3)}",
          f"- corr(best alpha, query length): {f(S['temp_best_alpha']['corr_best_alpha_vs_length(where alpha matters)'], 3)}",
          "- mean best alpha by query length: " + ", ".join(f"{k} {f(v, 2)}" for k, v in S["temp_best_alpha_by_length"].items()),
          ""]
    return "\n".join(L) + "\n"


def plot(S, out_dir):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as e:  # noqa: BLE001
        print("plot skipped:", e)
        return
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.2))
    for ax, key, okey, x, lab in [(axes[0], "mix_fixed_b", "mix_oracle_b", "b", "b (0 = X-Pool, 1 = U-Pool)"),
                                  (axes[1], "temp_fixed_alpha", "temp_oracle_alpha", "alpha", "alpha (1 = X-Pool)")]:
        xs = [r[x] for r in S[key]]
        ax.errorbar(xs, [r["R1"]["mean"] for r in S[key]], yerr=[r["R1"]["std"] for r in S[key]],
                    marker="o", capsize=2, label="same value for all queries")
        ax.axhline(S[okey]["R1"]["mean"], color="C3", ls="--", label="oracle per query (upper bound)")
        ax.set_xlabel(lab); ax.set_ylabel("t2v R@1 (%)"); ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(os.path.join(out_dir, "headroom.png"), dpi=150); plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", nargs="+", required=True)
    p.add_argument("--out_dir", required=True)
    p.add_argument("--b_grid", type=float, nargs="+", default=[0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    p.add_argument("--alpha_grid", type=float, nargs="+", default=[0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 3.0])
    a = p.parse_args()
    assert a.b_grid[0] == 0.0 and a.b_grid[-1] == 1.0
    os.makedirs(a.out_dir, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    runs = []
    for r in a.runs:
        R = analyze_run(r, a, dev)
        json.dump({k: v for k, v in R.items() if not k.startswith("_")},
                  open(os.path.join(a.out_dir, f"{R['run']}.json"), "w"), indent=2)
        print(f"[{R['run']}] sanity {R['sanity_b0_vs_dump_max_abs_diff']:.1e} | oracle-b R@1 {R['mix_oracle_b']['R1']:.1f} "
              f"| oracle-alpha R@1 {R['temp_oracle_alpha']['R1']:.1f}", flush=True)
        runs.append(R)
    S = summarize(runs)
    json.dump(S, open(os.path.join(a.out_dir, "summary.json"), "w"), indent=2, default=float)
    open(os.path.join(a.out_dir, "headroom_report.md"), "w").write(to_md(S))
    plot(S, a.out_dir)
    print(to_md(S))


if __name__ == "__main__":
    main()
