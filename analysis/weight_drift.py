"""How far did the X-Pool pooling head move away from its identity initialisation?

  python analysis/weight_drift.py --ckpts RUNS/xpool_9k_s24/model_last.pth ... --out_dir OUT/weight_drift

Official init (third_party/xpool/modules/transformer.py::_init_parameters): every Linear whose name
contains 'linear' or 'proj' (q/k/v/out_proj, linear_proj) starts as W = I, b = 0; LayerNorms start
at gamma = 1, beta = 0. Training uses AdamW with weight_decay 0.2, which pulls W towards 0 (not I).
Per Linear we report ||W - I||_F / ||I||_F, the mean/std of the diagonal, the RMS of the off-diagonal
entries, ||W||_F / ||I||_F and ||b||. An untrained head is included as the reference row.
Numbers only.
"""
import argparse
import json
import os
import sys
from types import SimpleNamespace

import torch

HERE = os.path.dirname(__file__)
sys.path.insert(0, os.path.join(HERE, "..", "src"))
sys.path.insert(0, HERE)
from failure_gallery import load_pooling  # noqa: E402
from tvr.xpool_bridge import ensure_xpool_on_path  # noqa: E402

ensure_xpool_on_path()
from modules.transformer import Transformer  # noqa: E402  (official)

LINEARS = ["cross_attn.q_proj", "cross_attn.k_proj", "cross_attn.v_proj", "cross_attn.out_proj", "linear_proj"]
LNS = ["layer_norm1", "layer_norm2", "layer_norm3"]


def stats(pool):
    sd = pool.state_dict()
    out = {}
    for name in LINEARS:
        W, b = sd[f"{name}.weight"].float(), sd[f"{name}.bias"].float()
        n = W.shape[0]
        I = torch.eye(n)
        off = W - torch.diag(torch.diag(W))
        out[name] = {"rel_dev_from_I": float((W - I).norm() / I.norm()), "diag_mean": float(W.diag().mean()),
                     "diag_std": float(W.diag().std()), "offdiag_rms": float(off.pow(2).sum().div(n * n - n).sqrt()),
                     "rel_norm": float(W.norm() / I.norm()), "bias_norm": float(b.norm())}
    for name in LNS:
        g, be = sd[f"{name}.weight"].float(), sd[f"{name}.bias"].float()
        out[name] = {"gamma_mean": float(g.mean()), "gamma_std": float(g.std()), "beta_norm": float(be.norm())}
    return out


def to_md(rows):
    L = ["# Pooling head: drift from the identity initialisation (auto-generated)", "",
         "Linear layers: ‖W−I‖/‖I‖, diagonal mean ± std, off-diagonal RMS, ‖W‖/‖I‖, ‖b‖. "
         "Reference row = untrained head (official init).", "",
         "| checkpoint | layer | ‖W−I‖/‖I‖ | diag mean | diag std | off-diag RMS | ‖W‖/‖I‖ | ‖b‖ |",
         "|---|---|---|---|---|---|---|---|"]
    for name, st in rows.items():
        for layer in LINEARS:
            x = st[layer]
            L.append(f"| {name} | {layer} | {x['rel_dev_from_I']:.3f} | {x['diag_mean']:.3f} | {x['diag_std']:.3f} | "
                     f"{x['offdiag_rms']:.4f} | {x['rel_norm']:.3f} | {x['bias_norm']:.3f} |")
    L += ["", "| checkpoint | LayerNorm | γ mean | γ std | ‖β‖ |", "|---|---|---|---|---|"]
    for name, st in rows.items():
        for layer in LNS:
            x = st[layer]
            L.append(f"| {name} | {layer} | {x['gamma_mean']:.3f} | {x['gamma_std']:.3f} | {x['beta_norm']:.3f} |")
    return "\n".join(L) + "\n"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpts", nargs="+", required=True, help="name=path or path")
    p.add_argument("--out_dir", required=True)
    a = p.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    rows = {"untrained (identity init)": stats(Transformer(SimpleNamespace(embed_dim=512, num_mha_heads=1,
                                                                           transformer_dropout=0.3)))}
    for item in a.ckpts:
        name, path = item.split("=", 1) if "=" in item else (os.path.basename(os.path.dirname(item)) + "/" +
                                                             os.path.basename(item), item)
        rows[name] = stats(load_pooling(path))
    json.dump(rows, open(os.path.join(a.out_dir, "weight_drift.json"), "w"), indent=2)
    open(os.path.join(a.out_dir, "weight_drift.md"), "w").write(to_md(rows))
    print(to_md(rows))


if __name__ == "__main__":
    main()
