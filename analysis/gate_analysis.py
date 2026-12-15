"""F1 (query-wise mixed pooling) after training: what did the gate learn, and what does each path give?

  python analysis/gate_analysis.py --run RUNS/f1_mixed_aux05_s24 --out_dir RUNS/f1_mixed_aux05_s24/gate \
      [--gate_mode query] [--data_dir third_party/xpool/data/MSRVTT]

Needs RUN/dump_model_best/dump_original.pt and RUN/model_best.pth (notebook 01). Inference only.
 1. Paths of the SAME trained model: z_x only (b = 0), z_u only (b = 1, query-agnostic, pre-computable),
    the learned mix, and plain mean pooling of the frames.
 2. Gate b(t) on the 1k-A queries: distribution, vs query length (Spearman), per MSR-VTT category,
    R@1 of each path by b tercile, queries with the highest / lowest b.
 3. Two-stage retrieval with the trained query-agnostic path as first stage (re-rank top-P with the mix),
    vs mean-pooling first stage.
Numbers only; interpretation belongs in the report.
"""
import argparse
import json
import os
import sys
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(__file__)
sys.path.insert(0, os.path.join(HERE, "..", "src"))
sys.path.insert(0, HERE)
from cost_tradeoff import mean_pool_sims, metrics, ranks_of  # noqa: E402
from pooling_budget import two_stage_var  # noqa: E402
from tvr.compat import safe_torch_load  # noqa: E402
from tvr.pooling_ext import MixedPool  # noqa: E402


def load_mixed(ckpt, gate_mode="query", gate_hidden=128):
    sd = safe_torch_load(ckpt)
    sd = sd.get("state_dict", sd)
    pool_sd = {k[len("pool_frames."):]: v for k, v in sd.items() if k.startswith("pool_frames.")}
    m = MixedPool(SimpleNamespace(embed_dim=512, num_mha_heads=1, transformer_dropout=0.3,
                                  gate_mode=gate_mode, gate_hidden=gate_hidden))
    m.load_state_dict(pool_sd, strict=True)
    return m.eval()


@torch.no_grad()
def path_sims(m, text, frames, device, chunk=64):
    """-> s_x [Q, V] (text-conditioned path), s_u [Q, V] (query-agnostic path), b [Q], s_mix [Q, V]."""
    m = m.to(device)
    fr = frames.to(device)
    z_u = F.normalize(m.uniform(fr), dim=-1)                                   # [V, D]
    tn = F.normalize(text.to(device), dim=-1)
    s_u = (tn @ z_u.t()).cpu()
    b = m.mix_weight(text.to(device)).cpu()
    s_x, s_mix = [], []
    for i in range(0, text.shape[0], chunk):
        t = text[i:i + chunk].to(device)
        z_x = m.attend(t, fr)                                                   # [V, c, D]
        bb = b[i:i + chunk].to(device)[None, :, None]
        z_m = (1 - bb) * z_x + bb * m.uniform(fr)[:, None, :]
        tc = F.normalize(t, dim=-1)
        s_x.append(torch.einsum("cd,vcd->cv", tc, F.normalize(z_x, dim=-1)).cpu())
        s_mix.append(torch.einsum("cd,vcd->cv", tc, F.normalize(z_m, dim=-1)).cpu())
    m.cpu()
    return torch.cat(s_x), s_u, b, torch.cat(s_mix)


def spearman(a, b):
    ra = np.argsort(np.argsort(a)).astype(float)
    rb = np.argsort(np.argsort(b)).astype(float)
    return float(np.corrcoef(ra, rb)[0, 1])


def categories(data_dir, video_ids):
    p = os.path.join(data_dir or "", "MSRVTT_data.json")
    if not data_dir or not os.path.exists(p):
        return None
    db = json.load(open(p))
    cat = {v["video_id"]: v["category"] for v in db["videos"]}
    return [cat.get(v) for v in video_ids]


def analyze(run, a, device):
    d = torch.load(os.path.join(run, "dump_model_best", "dump_original.pt"), weights_only=False)
    assert list(d["query_video_ids"]) == list(d["video_ids"]), "expects 1k-A layout"
    text, frames, s_dump = d["text_embeds"].float(), d["vid_embeds"].float(), d["sims"].float()
    m = load_mixed(os.path.join(run, "model_best.pth"), a.gate_mode, a.gate_hidden)
    s_x, s_u, b, s_mix = path_sims(m, text, frames, device)
    R = {"run": os.path.basename(os.path.normpath(run)), "gate_mode": a.gate_mode,
         "sanity_mix_vs_dump_max_abs_diff": float((s_mix - s_dump).abs().max())}

    r = {"mean": ranks_of(mean_pool_sims(text, frames)), "z_u only (b=1)": ranks_of(s_u),
         "z_x only (b=0)": ranks_of(s_x), "learned mix": ranks_of(s_mix)}
    R["paths"] = {k: metrics(v) for k, v in r.items()}

    bn = b.numpy()
    R["gate"] = {"mean": float(bn.mean()), "std": float(bn.std(ddof=1)), "min": float(bn.min()),
                 "max": float(bn.max()), "quantiles": {q: float(np.quantile(bn, q)) for q in (0.1, 0.25, 0.5, 0.75, 0.9)}}
    lengths = np.array([len(t.split()) for t in d["texts"]])
    R["gate"]["spearman_b_vs_query_words"] = spearman(bn, lengths)

    terc = np.quantile(bn, [1 / 3, 2 / 3])
    groups = {"low b (most X-Pool-like)": bn <= terc[0], "mid b": (bn > terc[0]) & (bn <= terc[1]),
              "high b (most U-Pool-like)": bn > terc[1]}
    R["by_b_tercile"] = {g: {"n": int(mask.sum()), "b_mean": float(bn[mask].mean()),
                             **{k: float(100 * np.mean(v[mask] == 0)) for k, v in r.items()}}
                         for g, mask in groups.items()}

    cats = categories(a.data_dir, d["video_ids"])
    if cats is not None:
        per = {}
        for c in sorted({c for c in cats if c is not None}):
            mask = np.array([x == c for x in cats])
            per[int(c)] = {"n": int(mask.sum()), "b_mean": float(bn[mask].mean()),
                           "R1_mix": float(100 * np.mean(r["learned mix"][mask] == 0)),
                           "R1_z_x": float(100 * np.mean(r["z_x only (b=0)"][mask] == 0))}
        R["by_category_id"] = per  # MSR-VTT category ids; names are not in the official json

    order = np.argsort(bn)
    ex = lambda i: {"b": float(bn[i]), "text": d["texts"][i], "rank_mix": int(r["learned mix"][i]) + 1,
                    "rank_z_x": int(r["z_x only (b=0)"][i]) + 1, "rank_z_u": int(r["z_u only (b=1)"][i]) + 1}
    R["examples_lowest_b"] = [ex(i) for i in order[: a.n_examples]]
    R["examples_highest_b"] = [ex(i) for i in order[::-1][: a.n_examples]]

    s_m = mean_pool_sims(text, frames)
    R["two_stage"] = {"first=z_u (trained, own)": [], "first=mean": []}
    for P in a.fixed_P:
        R["two_stage"]["first=z_u (trained, own)"].append(dict(metrics(two_stage_var(s_u, s_mix, P)), P=P))
        R["two_stage"]["first=mean"].append(dict(metrics(two_stage_var(s_m, s_mix, P)), P=P))
    return R, bn, lengths


def to_md(R):
    L = [f"# Gate analysis: {R['run']} (auto-generated)", "",
         f"gate_mode = {R['gate_mode']}; sanity |mix − dump| max = {R['sanity_mix_vs_dump_max_abs_diff']:.2e}", "",
         "## 1. Paths of the same trained model (t2v, 1k-A)", "", "| scoring | R@1 | R@5 | R@10 | MdR | MnR |",
         "|---|---|---|---|---|---|"]
    for k, v in R["paths"].items():
        L.append(f"| {k} | {v['R1']:.1f} | {v['R5']:.1f} | {v['R10']:.1f} | {v['MdR']:.1f} | {v['MnR']:.1f} |")
    g = R["gate"]
    L += ["", "## 2. Gate b(t) on the test queries", "",
          f"mean {g['mean']:.3f}, std {g['std']:.3f}, min {g['min']:.3f}, max {g['max']:.3f}; quantiles "
          + ", ".join(f"q{int(float(q) * 100)}={v:.3f}" for q, v in g["quantiles"].items()),
          f"Spearman(b, words in query) = {g['spearman_b_vs_query_words']:.3f}", "",
          "| tercile of b | n | mean b | " + " | ".join(f"R@1 {k}" for k in R["paths"]) + " |",
          "|---|---|---|" + "---|" * len(R["paths"])]
    for name, v in R["by_b_tercile"].items():
        L.append(f"| {name} | {v['n']} | {v['b_mean']:.3f} | " + " | ".join(f"{v[k]:.1f}" for k in R["paths"]) + " |")
    if "by_category_id" in R:
        L += ["", "| category id | n | mean b | R@1 mix | R@1 z_x |", "|---|---|---|---|---|"]
        for c, v in R["by_category_id"].items():
            L.append(f"| {c} | {v['n']} | {v['b_mean']:.3f} | {v['R1_mix']:.1f} | {v['R1_z_x']:.1f} |")
    for key in ["examples_lowest_b", "examples_highest_b"]:
        L += ["", f"### {key}", "", "| b | query | rank mix | rank z_x | rank z_u |", "|---|---|---|---|---|"]
        for e in R[key]:
            L.append(f"| {e['b']:.3f} | {e['text']} | {e['rank_mix']} | {e['rank_z_x']} | {e['rank_z_u']} |")
    L += ["", "## 3. Two-stage retrieval (re-rank top-P with the learned mix)", "",
          "| first stage | P | R@1 | R@5 | R@10 | MnR |", "|---|---|---|---|---|---|"]
    for fam, rows in R["two_stage"].items():
        for x in rows:
            L.append(f"| {fam} | {x['P']} | {x['R1']:.1f} | {x['R5']:.1f} | {x['R10']:.1f} | {x['MnR']:.1f} |")
    return "\n".join(L) + "\n"


def plot(bn, lengths, out_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.4))
    ax[0].hist(bn, bins=40, color="#4C72B0")
    ax[0].set_xlabel("b(t)  (weight of the query-agnostic path)")
    ax[0].set_ylabel("queries")
    ax[1].scatter(lengths, bn, s=6, alpha=0.5, color="#4C72B0")
    ax[1].set_xlabel("words in query")
    ax[1].set_ylabel("b(t)")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "gate.png"), dpi=150)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    p.add_argument("--out_dir", required=True)
    p.add_argument("--gate_mode", default="query", choices=["query", "scalar", "none"])
    p.add_argument("--gate_hidden", type=int, default=128)
    p.add_argument("--data_dir", default=None, help="dir with MSRVTT_data.json (for per-category b)")
    p.add_argument("--fixed_P", type=int, nargs="+", default=[1, 5, 10, 20, 50, 100])
    p.add_argument("--n_examples", type=int, default=10)
    a = p.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    R, bn, lengths = analyze(a.run, a, dev)
    json.dump(R, open(os.path.join(a.out_dir, "gate_analysis.json"), "w"), indent=2)
    open(os.path.join(a.out_dir, "gate_analysis.md"), "w").write(to_md(R))
    plot(bn, lengths, a.out_dir)
    print(to_md(R))


if __name__ == "__main__":
    main()
