"""Final report: every method vs the reproduced X-Pool baseline (same split 9k / 1k-A, same metrics).

  python analysis/final_compare.py \
      --baseline xpool_9k_s24 xpool_9k_s0 xpool_9k_s1 \
      --method "F1 mixed (aux 0.5)=f1_mixed_aux05_s24,f1_mixed_aux05_s0,f1_mixed_aux05_s1" \
      --method "H U-Pool hard neg (k 8)=h_hardneg_k8_s24" \
      --out experiments/results/final_compare

Each run dir under experiments/results/ needs eval_original.json (best-on-test, official protocol),
eval_last_original.json (last step) and run_meta.json (written by notebook 01).
Reports mean ± sample std, the difference of means, and the PAIRED per-seed difference
(same seed -> same data order and init of the shared parts), for both best and last checkpoints.
Tables only; no interpretation.
"""
import argparse
import json
import os
import re
import statistics as st
import sys

sys.path.insert(0, os.path.dirname(__file__))
from seed_summary import ROOT, summarize  # noqa: E402

KEYS = ["R1", "R5", "R10", "MedR", "MeanR"]


def seed_of(run):
    m = re.search(r"_s(\d+)$", run)
    return int(m.group(1)) if m else None


def _ms(v):
    return {"mean": st.mean(v), "std": st.stdev(v) if len(v) > 1 else 0.0, "n": len(v), "values": v}


def compare(baseline, methods, root=ROOT):
    B = summarize(baseline, root)
    out = {"baseline": {"runs": baseline, "summary": B}, "methods": {}}
    base_by_seed = {seed_of(r): r for r in baseline}
    for name, runs in methods.items():
        S = summarize(runs, root)
        M = {"runs": runs, "summary": S, "delta_of_means": {}, "paired": {}}
        for sel in ["best", "last"]:
            for task in ["t2v", "v2t"]:
                key = f"{sel}_{task}"
                M["delta_of_means"][key] = {k: S[key][k]["mean"] - B[key][k]["mean"] for k in KEYS}
                pairs = [(r, base_by_seed[seed_of(r)]) for r in runs if seed_of(r) in base_by_seed]
                M["paired"][key] = {k: _ms([S["runs"][r][sel][task][k] - B["runs"][b][sel][task][k]
                                            for r, b in pairs]) for k in KEYS} if pairs else {}
                M["paired"][key + "_seeds"] = [seed_of(r) for r, _ in pairs]
        M["cost"] = {r: {k: S["runs"][r][k] for k in ["gpus", "total_wall_hours", "peak_gpu_mem_reserved_GB",
                                                       "sec_per_step_median"]} for r in runs}
        out["methods"][name] = M
    return out


def f(x, d=1):
    return f"{x:.{d}f}"


def to_md(C):
    B = C["baseline"]["summary"]
    L = ["# Final: methods vs reproduced X-Pool (auto-generated)", "",
         "Same split (MSR-VTT 9k train / 1k-A test) and metrics. best = checkpoint chosen on the test set "
         "(official protocol), last = final step. mean ± sample std over seeds; Δ = method − baseline; "
         "paired Δ = per-seed difference (same seed), mean ± std.", ""]
    for sel in ["best", "last"]:
        for task in ["t2v", "v2t"]:
            key = f"{sel}_{task}"
            L += [f"## {task} · {sel}", "",
                  "| method | seeds | " + " | ".join(KEYS) + " | Δ R@1 | paired Δ R@1 (per seed) |",
                  "|---|---|" + "---|" * len(KEYS) + "---|---|"]
            L.append(f"| X-Pool (reproduced) | {len(C['baseline']['runs'])} | "
                     + " | ".join(f"{f(B[key][k]['mean'], 2)} ± {f(B[key][k]['std'], 2)}" for k in KEYS) + " | – | – |")
            for name, M in C["methods"].items():
                S = M["summary"][key]
                p = M["paired"].get(key) or {}
                pr = (f"{f(p['R1']['mean'], 2)} ± {f(p['R1']['std'], 2)} {p['R1']['values']}" if p else "–")
                L.append(f"| {name} | {len(M['runs'])} | "
                         + " | ".join(f"{f(S[k]['mean'], 2)} ± {f(S[k]['std'], 2)}" for k in KEYS)
                         + f" | {M['delta_of_means'][key]['R1']:+.2f} | {pr} |")
            L.append("")
    L += ["## Training cost per run", "", "| method | run | GPU | wall h | peak reserved GB | s/step |", "|---|---|---|---|---|---|"]
    for name, M in C["methods"].items():
        for r, c in M["cost"].items():
            sps = f"{c['sec_per_step_median']:.3f}" if c["sec_per_step_median"] else "–"
            L.append(f"| {name} | {r} | {', '.join(c['gpus'])} | {c['total_wall_hours']} | "
                     f"{c['peak_gpu_mem_reserved_GB']} | {sps} |")
    return "\n".join(L) + "\n"


def parse_methods(items):
    out = {}
    for it in items:
        name, runs = it.split("=", 1)
        out[name.strip()] = [r.strip() for r in runs.split(",") if r.strip()]
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--baseline", nargs="+", required=True)
    p.add_argument("--method", action="append", required=True, help='"name=run1,run2,..." (repeatable)')
    p.add_argument("--out", required=True, help="output path without extension")
    p.add_argument("--root", default=ROOT)
    a = p.parse_args()
    methods = parse_methods(a.method)
    present = {n: [r for r in rs if os.path.exists(os.path.join(a.root, r, "eval_original.json"))]
               for n, rs in methods.items()}
    for n, rs in methods.items():
        missing = sorted(set(rs) - set(present[n]))
        if missing:
            print(f"[final_compare] {n}: skipping runs without results yet: {missing}")
    present = {n: rs for n, rs in present.items() if rs}
    C = compare(a.baseline, present, a.root)
    json.dump(C, open(a.out + ".json", "w"), indent=2)
    open(a.out + ".md", "w").write(to_md(C))
    print(to_md(C))


if __name__ == "__main__":
    main()
