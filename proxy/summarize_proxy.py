"""Summarize proxy runs: one JSON per (config, seed) written by proxy_train.py --out DIR/<config>__s<seed>.json.

  python proxy/summarize_proxy.py --dir RUNS/proxy --ref xpool --out RUNS/proxy/proxy_summary
Reports mean ± std over seeds of t2v R@1/R@5/R@10/MnR, the gain over the reference config with the SAME seed,
and whether the gain is positive for every seed (G2 rule: >= +0.5 R@1 on average and consistent).
"""
import argparse
import glob
import json
import os
from collections import defaultdict

import numpy as np


def load(dir_):
    runs = defaultdict(dict)
    for p in sorted(glob.glob(os.path.join(dir_, "*__s*.json"))):
        name = os.path.basename(p)[:-5]
        cfg, seed = name.rsplit("__s", 1)
        r = json.load(open(p))
        runs[cfg][int(seed)] = r["final"]["t2v"]
    return runs


def summarize(runs, ref):
    S = {}
    for cfg, by_seed in runs.items():
        seeds = sorted(by_seed)
        row = {"seeds": seeds}
        for k in ["R1", "R5", "R10", "MeanR"]:
            v = np.array([by_seed[s][k] for s in seeds], dtype=float)
            row[k] = {"mean": float(v.mean()), "std": float(v.std(ddof=1)) if len(v) > 1 else 0.0}
        if ref in runs and cfg != ref:
            common = [s for s in seeds if s in runs[ref]]
            d = np.array([by_seed[s]["R1"] - runs[ref][s]["R1"] for s in common], dtype=float)
            row["dR1_vs_ref"] = {"mean": float(d.mean()) if len(d) else None, "per_seed": d.tolist(),
                                 "all_positive": bool(len(d) and (d > 0).all())}
            row["passes_G2"] = bool(len(d) and d.mean() >= 0.5 and (d > 0).all())
        S[cfg] = row
    return S


def to_md(S, ref):
    L = [f"# Proxy screening (frozen features, pooling head only) — reference = `{ref}`", "",
         "PROXY numbers are only for ranking ideas; never report them as results.", "",
         "| config | seeds | R@1 | R@5 | R@10 | MnR | ΔR@1 vs ref (per seed) | G2 |", "|---|---|---|---|---|---|---|---|"]
    for cfg, r in sorted(S.items(), key=lambda kv: -kv[1]["R1"]["mean"]):
        d = r.get("dR1_vs_ref")
        ds = f"{d['mean']:+.2f} ({', '.join(f'{x:+.1f}' for x in d['per_seed'])})" if d and d["mean"] is not None else "–"
        g = ("✅" if r.get("passes_G2") else "❌") if "passes_G2" in r else "ref"
        L.append(f"| {cfg} | {len(r['seeds'])} | {r['R1']['mean']:.2f} ± {r['R1']['std']:.2f} | {r['R5']['mean']:.1f} | "
                 f"{r['R10']['mean']:.1f} | {r['MeanR']['mean']:.1f} | {ds} | {g} |")
    return "\n".join(L) + "\n"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dir", required=True)
    p.add_argument("--ref", default="xpool")
    p.add_argument("--out", required=True, help="path without extension")
    a = p.parse_args()
    S = summarize(load(a.dir), a.ref)
    json.dump(S, open(a.out + ".json", "w"), indent=2)
    open(a.out + ".md", "w").write(to_md(S, a.ref))
    print(to_md(S, a.ref))


if __name__ == "__main__":
    main()
