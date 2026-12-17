"""Model soup: average the weights of several fine-tuned X-Pool checkpoints into ONE model.

  python analysis/model_soup.py --ckpts RUNS/xpool_9k_s24/model_last.pth RUNS/xpool_9k_s0/model_last.pth \
      RUNS/xpool_9k_s1/model_last.pth --out /content/soups/soup3_last.pth

Uniform soup (Wortsman et al., ICML 2022): all checkpoints share the same pre-trained CLIP init and the
pooling head is identity-initialised in every run, so their weights can be averaged element-wise.
Inference cost = one model. Floating-point tensors are averaged; integer buffers (e.g. position_ids)
are taken from the first checkpoint and must be identical across checkpoints.
The output has the same format as our checkpoints, so tvr.evaluate --ckpt can load it unchanged.
"""
import argparse
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from tvr.compat import safe_torch_load  # noqa: E402


def load_sd(path):
    sd = safe_torch_load(path)
    return sd.get("state_dict", sd)


def soup(paths, weights=None):
    sds = [load_sd(p) for p in paths]
    w = [1.0 / len(sds)] * len(sds) if weights is None else [x / sum(weights) for x in weights]
    keys = list(sds[0].keys())
    for p, sd in zip(paths, sds):
        if set(sd.keys()) != set(keys):
            raise SystemExit(f"[soup] {p} has different keys than {paths[0]}")
    out = {}
    for k in keys:
        t0 = sds[0][k]
        if torch.is_floating_point(t0):
            out[k] = sum(wi * sd[k].float() for wi, sd in zip(w, sds)).to(t0.dtype)
        else:
            if not all(torch.equal(t0, sd[k]) for sd in sds[1:]):
                raise SystemExit(f"[soup] non-float tensor {k} differs between checkpoints")
            out[k] = t0.clone()
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpts", nargs="+", required=True)
    p.add_argument("--weights", type=float, nargs="+", default=None)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    if a.weights is not None and len(a.weights) != len(a.ckpts):
        raise SystemExit("--weights must match --ckpts")
    sd = soup(a.ckpts, a.weights)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    torch.save({"state_dict": sd, "soup_of": a.ckpts, "soup_weights": a.weights}, a.out)
    print(f"[soup] {len(a.ckpts)} checkpoints -> {a.out}")


if __name__ == "__main__":
    main()
