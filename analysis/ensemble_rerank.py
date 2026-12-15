"""Two-stage retrieval with an ensemble re-ranker (inference only, no training).

Idea (from the Intermediate budget analysis): re-ranking only the U-Pool top-P with X-Pool keeps R@1
(P = 20 already matches full X-Pool) while needing P instead of 1000 X-Pool evaluations per query.
Here the saved budget is spent on M independently trained X-Pool models: the top-P is re-ranked by the
mean of their scores. Cost per query = M * P X-Pool evaluations (vs 1000 for one model, full ranking).

  python analysis/ensemble_rerank.py --runs RUNS/xpool_9k_s24 RUNS/xpool_9k_s0 RUNS/xpool_9k_s1 \
      --ckpt best --out_dir OUT/ensemble_best

Each run dir needs dump_model_<ckpt>/dump_original.pt (text/frame embeddings + full X-Pool sims, written
by notebook 01) and model_<ckpt>.pth (for its U-Pool head). Everything is on MSR-VTT 1k-A, t2v.
P = 20 is fixed in advance (Intermediate); the full P curve is reported for transparency, not for picking.
Numbers only; interpretation belongs in the report.
"""
import argparse
import itertools
import json
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(__file__)
sys.path.insert(0, os.path.join(HERE, "..", "src"))
sys.path.insert(0, HERE)
from cost_tradeoff import metrics, ranks_of  # noqa: E402
from failure_gallery import load_pooling  # noqa: E402
from pooling_budget import two_stage_var, upool_sims  # noqa: E402

V_GALLERY = 1000


def load_run(run_dir, ckpt):
    d = torch.load(os.path.join(run_dir, f"dump_model_{ckpt}", "dump_original.pt"), weights_only=False)
    assert list(d["query_video_ids"]) == list(d["video_ids"]), "expects 1k-A layout"
    pool = load_pooling(os.path.join(run_dir, f"model_{ckpt}.pth"))
    text, frames = d["text_embeds"].float(), d["vid_embeds"].float()
    with torch.no_grad():
        s_u = upool_sims(pool, text, frames).float()
    return {"name": os.path.basename(os.path.normpath(run_dir)), "ids": list(d["video_ids"]),
            "s_x": d["sims"].float(), "s_u": s_u}


def zscore(s):
    return (s - s.mean(1, keepdim=True)) / s.std(1, keepdim=True).clamp_min(1e-6)


def ens(mats, norm):
    return torch.stack([zscore(m) if norm == "z" else m for m in mats]).mean(0)


def bootstrap_delta(r_new, r_ref, n=2000, seed=0):
    """Paired bootstrap over queries of ΔR@1 (percentage points) -> mean, 95% CI, P(Δ <= 0)."""
    a, b = (np.asarray(r_new) == 0).astype(float), (np.asarray(r_ref) == 0).astype(float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(a), size=(n, len(a)))
    d = 100 * (a[idx].mean(1) - b[idx].mean(1))
    return {"delta": float(100 * (a.mean() - b.mean())), "ci95": [float(np.quantile(d, 0.025)), float(np.quantile(d, 0.975))],
            "p_le_0": float(np.mean(d <= 0)), "n_fixed": int(((a == 1) & (b == 0)).sum()),
            "n_broken": int(((a == 0) & (b == 1)).sum())}


def analyze(runs, P_list, P_main, norm):
    names = [r["name"] for r in runs]
    for r in runs[1:]:
        assert r["ids"] == runs[0]["ids"], "runs must share the test order"
    M = len(runs)
    R = {"runs": names, "norm": norm, "P_main": P_main, "rows": [], "bootstrap": {}}

    def add(method, models, first, P, ranks):
        n_x = len(models) * (V_GALLERY if P is None else P)
        R["rows"].append(dict(metrics(ranks), method=method, models=models, first_stage=first, P=P,
                              xpool_evals_per_query=n_x))
        return ranks

    single = {}
    for r in runs:                                                 # the reproduced baselines, one model each
        single[r["name"]] = add("X-Pool (single model, full)", [r["name"]], None, None, ranks_of(r["s_x"]))
        for P in P_list:
            add("two-stage single (own U-Pool → own X-Pool)", [r["name"]], "U-Pool " + r["name"], P,
                two_stage_var(r["s_u"], r["s_x"], P))

    main = None
    for k in range(2, M + 1):
        for sub in itertools.combinations(range(M), k):
            ms = [names[i] for i in sub]
            s_ens = ens([runs[i]["s_x"] for i in sub], norm)
            add(f"ensemble of {k} (full)", ms, None, None, ranks_of(s_ens))
            s_first = torch.stack([runs[i]["s_u"] for i in sub]).mean(0)   # first stage: mean U-Pool score
            for P in P_list:
                rk = add(f"two-stage + ensemble of {k}", ms, f"mean U-Pool of {k}", P, two_stage_var(s_first, s_ens, P))
                if k == M and P == P_main:
                    main = rk
            if k == M:   # cheaper first stage: one model's U-Pool index only
                add(f"two-stage + ensemble of {k}", ms, "U-Pool " + names[0] + " only", P_main,
                    two_stage_var(runs[0]["s_u"], s_ens, P_main))

    for n, rk in single.items():
        R["bootstrap"][f"two-stage + ensemble of {M} (P={P_main}) vs {n}"] = bootstrap_delta(main, rk)
    R["single_mean_R1"] = float(np.mean([100 * np.mean(rk == 0) for rk in single.values()]))
    R["main_R1"] = float(100 * np.mean(main == 0))
    return R


def to_md(R, ckpt):
    L = [f"# Two-stage + ensemble re-ranking ({ckpt} checkpoints, auto-generated)", "",
         f"Models: {', '.join(R['runs'])}. Score normalisation before averaging: {R['norm']}. "
         f"Main setting fixed in advance: P = {R['P_main']}. t2v, MSR-VTT 1k-A. "
         "Cost = X-Pool evaluations per query (full ranking of one model = 1000).", "",
         "| method | models | first stage | P | X-Pool evals/query | R@1 | R@5 | R@10 | MdR | MnR |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for x in R["rows"]:
        L.append(f"| {x['method']} | {', '.join(x['models'])} | {x['first_stage'] or '–'} | {x['P'] or 'all'} | "
                 f"{x['xpool_evals_per_query']} | {x['R1']:.1f} | {x['R5']:.1f} | {x['R10']:.1f} | {x['MdR']:.1f} | {x['MnR']:.1f} |")
    L += ["", f"Mean R@1 of the single models: {R['single_mean_R1']:.2f}; main setting: {R['main_R1']:.2f}", "",
          "## Paired bootstrap over the 1,000 queries (2,000 resamples)", "",
          "| comparison | ΔR@1 | 95% CI | P(Δ ≤ 0) | queries fixed | queries broken |", "|---|---|---|---|---|---|"]
    for k, b in R["bootstrap"].items():
        L.append(f"| {k} | {b['delta']:+.1f} | [{b['ci95'][0]:+.1f}, {b['ci95'][1]:+.1f}] | {b['p_le_0']:.3f} | "
                 f"{b['n_fixed']} | {b['n_broken']} |")
    return "\n".join(L) + "\n"


def plot(R, out_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(5.6, 3.8))
    M = len(R["runs"])
    for name in R["runs"]:
        xs = [(x["xpool_evals_per_query"], x["R1"]) for x in R["rows"]
              if x["method"].startswith("two-stage single") and x["models"] == [name]]
        ax.plot(*zip(*sorted(xs)), color="#9aa5b1", lw=1, marker=".", label="two-stage, single model" if name == R["runs"][0] else None)
        full = [x for x in R["rows"] if x["method"] == "X-Pool (single model, full)" and x["models"] == [name]][0]
        ax.scatter([full["xpool_evals_per_query"]], [full["R1"]], color="#4C72B0", marker="s", zorder=3,
                   label="X-Pool full, single model" if name == R["runs"][0] else None)
    xs = [(x["xpool_evals_per_query"], x["R1"]) for x in R["rows"]
          if x["method"] == f"two-stage + ensemble of {M}" and x["first_stage"].startswith("mean")]
    ax.plot(*zip(*sorted(xs)), color="#C44E52", marker="o", label=f"two-stage + ensemble of {M}")
    full = [x for x in R["rows"] if x["method"] == f"ensemble of {M} (full)"][0]
    ax.scatter([full["xpool_evals_per_query"]], [full["R1"]], color="#C44E52", marker="*", s=90, zorder=3,
               label=f"ensemble of {M}, full")
    ax.set_xscale("log")
    ax.set_xlabel("X-Pool evaluations per query (log)")
    ax.set_ylabel("t2v R@1 (MSR-VTT 1k-A)")
    ax.legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "ensemble_rerank.png"), dpi=150)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", nargs="+", required=True)
    p.add_argument("--ckpt", choices=["best", "last"], default="best")
    p.add_argument("--P", type=int, nargs="+", default=[5, 10, 20, 30, 50, 100])
    p.add_argument("--P_main", type=int, default=20)
    p.add_argument("--norm", choices=["raw", "z"], default="raw")
    p.add_argument("--out_dir", required=True)
    a = p.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    runs = [load_run(r, a.ckpt) for r in a.runs]
    P_list = sorted(set(a.P) | {a.P_main})
    R = analyze(runs, P_list, a.P_main, a.norm)
    R["ckpt"] = a.ckpt
    json.dump(R, open(os.path.join(a.out_dir, "ensemble_rerank.json"), "w"), indent=2)
    open(os.path.join(a.out_dir, "ensemble_rerank.md"), "w").write(to_md(R, a.ckpt))
    plot(R, a.out_dir)
    print(to_md(R, a.ckpt))


if __name__ == "__main__":
    main()
