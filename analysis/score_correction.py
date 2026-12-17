"""Inference-only score corrections for X-Pool (no training, no other test queries used).

  python analysis/score_correction.py \
      --model xpool_9k_s24=RUNS/xpool_9k_s24/dump_model_last/dump_original.pt,RUNS/xpool_9k_s24/model_last.pth \
      --model ... --select_on xpool_9k_s24 --out_dir OUT/score_correction_last

Three corrections, each with one strength parameter (value 0 = the official X-Pool score):
  pmi      s = cos(t, z_x(v|t)) - lam * cos(t, z_u(v))
           subtract the query-agnostic match of the SAME model (U-Pool path: same layers, uniform frame
           weights). Keeps only the evidence that appears when the video is pooled for this query.
  center   z' = n(z_x(v|t)) - gam * mean_v n(z_x(v|t));  s = cos(t, z')
           per-query centering of the text-conditioned video vectors over the gallery.
  central  s = cos(t, z_x(v|t)) - mu * (c(v) - mean_v c(v)),  c(v) = mean of the top-k U-Pool cosines
           between v and the other gallery videos (gallery-only hub prior, computed once offline).
All three use only the query itself and the gallery (no other test queries, unlike dual-softmax).
The strength is chosen on ONE model (--select_on) and applied unchanged to the others.
Numbers only; interpretation belongs in the report.
"""
import argparse
import json
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(__file__)
sys.path.insert(0, os.path.join(HERE, "..", "src"))
sys.path.insert(0, HERE)
from cost_tradeoff import metrics, ranks_of  # noqa: E402
from ensemble_rerank import bootstrap_delta  # noqa: E402
from failure_gallery import load_pooling  # noqa: E402
from pooling_budget import upool_embed  # noqa: E402

GRIDS = {"pmi": [0.0, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.7, 1.0],
         "center": [0.0, 0.25, 0.5, 0.75, 0.9, 1.0],
         "central": [0.0, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5]}
PARAM = {"pmi": "lam", "center": "gam", "central": "mu"}


@torch.no_grad()
def model_scores(dump_path, ckpt_path, device, chunk=50, k_central=10):
    d = torch.load(dump_path, weights_only=False)
    assert list(d["query_video_ids"]) == list(d["video_ids"]), "expects 1k-A layout"
    text, frames, s_x = d["text_embeds"].float(), d["vid_embeds"].float(), d["sims"].float()
    pool = load_pooling(ckpt_path).to(device)
    fr, tx = frames.to(device), text.to(device)
    U = F.normalize(upool_embed(pool, fr), dim=-1)                    # [V, D] query-agnostic, same model
    tn = F.normalize(tx, dim=-1)
    s_u = (tn @ U.t()).cpu()
    S = U @ U.t()
    S.fill_diagonal_(-float("inf"))
    c = S.topk(min(k_central, S.shape[0] - 1), dim=1).values.mean(1).cpu()                # gallery centrality of each video
    center = {g: [] for g in GRIDS["center"]}
    for i in range(0, tx.shape[0], chunk):
        zn = F.normalize(pool(tx[i:i + chunk], fr), dim=-1)            # [V, c, D] official X-Pool vectors
        m = zn.mean(0, keepdim=True)                                   # [1, c, D] per-query gallery mean
        for g in GRIDS["center"]:
            z = F.normalize(zn - g * m, dim=-1)
            center[g].append(torch.einsum("cd,vcd->cv", tn[i:i + chunk], z).cpu())
    center = {g: torch.cat(v) for g, v in center.items()}
    pool.cpu()
    recompute_err = float((center[0.0] - s_x).abs().max())
    return {"s_x": s_x, "s_u": s_u, "c": c, "center": center, "recompute_err": recompute_err}


def corrected(sc, method, p):
    if method == "pmi":
        return sc["s_x"] - p * sc["s_u"]
    if method == "center":
        return sc["center"][p]
    if method == "central":
        return sc["s_x"] - p * (sc["c"] - sc["c"].mean())[None, :]
    raise ValueError(method)


def analyze(models, select_on):
    R = {"select_on": select_on, "models": list(models), "recompute_err": {}, "grid": {}, "selected": {}, "final": {}}
    for n, sc in models.items():
        R["recompute_err"][n] = sc["recompute_err"]
    base_ranks = {n: ranks_of(sc["s_x"]) for n, sc in models.items()}
    for method, grid in GRIDS.items():
        R["grid"][method] = {n: [dict(metrics(ranks_of(corrected(sc, method, p))), param=p) for p in grid]
                             for n, sc in models.items()}
        sel = max(R["grid"][method][select_on], key=lambda x: (x["R1"], -x["param"]))["param"]
        R["selected"][method] = sel
        R["final"][method] = {}
        for n, sc in models.items():
            rk = ranks_of(corrected(sc, method, sel))
            R["final"][method][n] = {"base": metrics(base_ranks[n]), "corrected": metrics(rk),
                                     "bootstrap": bootstrap_delta(rk, base_ranks[n])}
    return R


def to_md(R, title):
    L = [f"# Inference-only score corrections ({title}, auto-generated)", "",
         f"Strength chosen on **{R['select_on']}** only, then applied unchanged to every model. "
         "Value 0 = official X-Pool score. No other test queries are used. "
         "Recompute check (centering with γ=0 vs dumped sims), max |Δ|: "
         + ", ".join(f"{n} {e:.1e}" for n, e in R["recompute_err"].items()), ""]
    for method in GRIDS:
        sel = R["selected"][method]
        L += [f"## {method} ({PARAM[method]} = {sel} selected)", "",
              "| model | R@1 base | R@1 corr | Δ R@1 | 95% CI | R@5 base → corr | R@10 base → corr | MnR base → corr |",
              "|---|---|---|---|---|---|---|---|"]
        for n, x in R["final"][method].items():
            b, c, bs = x["base"], x["corrected"], x["bootstrap"]
            L.append(f"| {n} | {b['R1']:.1f} | {c['R1']:.1f} | {bs['delta']:+.1f} | [{bs['ci95'][0]:+.1f}, {bs['ci95'][1]:+.1f}] | "
                     f"{b['R5']:.1f} → {c['R5']:.1f} | {b['R10']:.1f} → {c['R10']:.1f} | {b['MnR']:.1f} → {c['MnR']:.1f} |")
        L += ["", f"R@1 over the grid of {PARAM[method]}:", "",
              "| model | " + " | ".join(str(p) for p in GRIDS[method]) + " |", "|---|" + "---|" * len(GRIDS[method])]
        for n, rows in R["grid"][method].items():
            L.append(f"| {n} | " + " | ".join(f"{r['R1']:.1f}" for r in rows) + " |")
        L.append("")
    return "\n".join(L) + "\n"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", action="append", required=True, help="name=dump_original.pt,model.pth (repeatable)")
    p.add_argument("--select_on", required=True)
    p.add_argument("--title", default="t2v, MSR-VTT 1k-A")
    p.add_argument("--out_dir", required=True)
    a = p.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    models = {}
    for item in a.model:
        name, paths = item.split("=", 1)
        dump, ckpt = paths.split(",")
        models[name] = model_scores(dump, ckpt, dev)
    assert a.select_on in models, a.select_on
    R = analyze(models, a.select_on)
    json.dump(R, open(os.path.join(a.out_dir, "score_correction.json"), "w"), indent=2)
    open(os.path.join(a.out_dir, "score_correction.md"), "w").write(to_md(R, a.title))
    print(to_md(R, a.title))


if __name__ == "__main__":
    main()
