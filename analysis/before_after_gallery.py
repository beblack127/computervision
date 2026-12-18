"""Qualitative figure for the Final report: how the top-1 video of a query changes between two models
(e.g. the EMA run's last checkpoint vs its EMA weights). For each query: ground-truth video, top-1 before,
top-1 after, `--n_frames` uniformly spaced frames each. Frames are decoded straight from the videos with the
official uniform sampling (tvr.frame_cache.decode_uint8), so no frame cache is needed. Runs on CPU.

  python analysis/before_after_gallery.py \
      --dump_before RUN/dump_model_last/dump_original.pt --dump_after RUN/dump_model_ema/dump_original.pt \
      --videos_dir /content/data/msrvtt/videos --videos video8925 video7113 video7506 video8440 \
      --labels "last" "EMA" --out_dir OUT
"""
import argparse
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from tvr.frame_cache import decode_uint8  # noqa: E402


def load(p):
    d = torch.load(p, map_location="cpu", weights_only=False)
    s = d["sims"].float().squeeze()
    order = torch.argsort(s, dim=1, descending=True).numpy()
    ranks = (order == np.arange(s.shape[0])[:, None]).argmax(1)
    return d["texts"], list(d["video_ids"]), order, ranks


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dump_before", required=True)
    p.add_argument("--dump_after", required=True)
    p.add_argument("--videos_dir", required=True)
    p.add_argument("--videos", nargs="+", required=True, help="ground-truth video ids of the queries to draw")
    p.add_argument("--labels", nargs=2, default=["before", "after"])
    p.add_argument("--n_frames", type=int, default=6, help="frames shown per video (taken from the 12 used by X-Pool)")
    p.add_argument("--out_dir", required=True)
    a = p.parse_args()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    os.makedirs(a.out_dir, exist_ok=True)
    texts, vids, ob, rb = load(a.dump_before)
    texts2, vids2, oa, ra = load(a.dump_after)
    assert vids == vids2, "the two dumps must use the same test order"
    pick = np.linspace(0, 11, a.n_frames).round().astype(int)
    frames = {}

    def get(v):
        if v not in frames:
            frames[v] = decode_uint8(os.path.join(a.videos_dir, f"{v}.mp4"))[0]
        return frames[v]

    for v in a.videos:
        qi = vids.index(v)
        rows = [(f"GT ({v})", v),
                (f"top-1 {a.labels[0]} ({vids[ob[qi, 0]]})", vids[ob[qi, 0]]),
                (f"top-1 {a.labels[1]} ({vids[oa[qi, 0]]})", vids[oa[qi, 0]])]
        fig, axes = plt.subplots(3, a.n_frames, figsize=(2.0 * a.n_frames, 4.6))
        for r, (label, vid) in enumerate(rows):
            fr = get(vid)
            for j, f in enumerate(pick):
                ax = axes[r, j]
                ax.imshow(fr[f]); ax.set_xticks([]); ax.set_yticks([])
                for sp in ax.spines.values():
                    sp.set_edgecolor("#2f855a" if vid == v else "#c53030"); sp.set_linewidth(2)
            axes[r, 0].set_ylabel(label, fontsize=8)
        fig.suptitle(f'"{texts[qi]}"  |  GT rank: {a.labels[0]} {rb[qi] + 1} → {a.labels[1]} {ra[qi] + 1}', fontsize=10)
        fig.tight_layout()
        out = os.path.join(a.out_dir, f"before_after_{v}.png")
        fig.savefig(out, dpi=150)
        plt.close(fig)
        print("wrote", out)


if __name__ == "__main__":
    main()
