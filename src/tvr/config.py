"""Argument parsing that mirrors the official X-Pool AllConfig *exactly* (same names,
same defaults), plus a few clearly separated extra options for this project.

Official defaults are reproduced from third_party/xpool/config/all_config.py
(commit bc88718). If you change anything in the "official" block, you are no
longer running the baseline -- add a new option in the "project" block instead.
"""
import argparse
import os
from types import SimpleNamespace

from tvr.xpool_bridge import XPOOL_DATA


def add_official_args(p: argparse.ArgumentParser):
    g = p.add_argument_group("official X-Pool arguments (defaults identical to all_config.py)")
    # data
    g.add_argument("--dataset_name", type=str, default="MSRVTT")
    g.add_argument("--videos_dir", type=str, default="data/MSRVTT/vids",
                   help="Raw .mp4 directory (only used when --cache_dir is not given)")
    g.add_argument("--msrvtt_train_file", type=str, default="9k")
    g.add_argument("--num_frames", type=int, default=12)
    g.add_argument("--video_sample_type", default="uniform", help="'rand'/'uniform'")
    g.add_argument("--input_res", type=int, default=224)
    # experiment
    g.add_argument("--exp_name", type=str, required=True)
    g.add_argument("--output_dir", type=str, default="./outputs")
    g.add_argument("--save_every", type=int, default=1)
    g.add_argument("--log_step", type=int, default=10)
    g.add_argument("--evals_per_epoch", type=int, default=10)
    g.add_argument("--load_epoch", type=int)
    g.add_argument("--eval_window_size", type=int, default=5)
    g.add_argument("--metric", type=str, default="t2v")
    # model
    g.add_argument("--huggingface", action="store_true", default=False)
    g.add_argument("--arch", type=str, default="clip_transformer")
    g.add_argument("--clip_arch", type=str, default="ViT-B/32")
    g.add_argument("--embed_dim", type=int, default=512)
    # training
    g.add_argument("--loss", type=str, default="clip")
    g.add_argument("--clip_lr", type=float, default=1e-6)
    g.add_argument("--noclip_lr", type=float, default=1e-5)
    g.add_argument("--batch_size", type=int, default=32)
    g.add_argument("--num_epochs", type=int, default=5)
    g.add_argument("--weight_decay", type=float, default=0.2)
    g.add_argument("--warmup_proportion", type=float, default=0.1)
    # pooling
    g.add_argument("--pooling_type", type=str)
    g.add_argument("--k", type=int, default=-1)
    g.add_argument("--attention_temperature", type=float, default=0.01)
    g.add_argument("--num_mha_heads", type=int, default=1)
    g.add_argument("--transformer_dropout", type=float, default=0.3)
    # system
    g.add_argument("--num_workers", type=int, default=8)
    g.add_argument("--seed", type=int, default=24)
    g.add_argument("--no_tensorboard", action="store_true", default=False)
    g.add_argument("--tb_log_dir", type=str, default="logs")


def add_project_args(p: argparse.ArgumentParser):
    g = p.add_argument_group("project-only arguments (do not change the baseline math)")
    g.add_argument("--data_dir", type=str, default=XPOOL_DATA,
                   help="Directory with MSRVTT_data.json / *_train.*.csv / JSFUSION_test.csv")
    g.add_argument("--cache_dir", type=str, default=None,
                   help="Frame cache built by tvr.frame_cache (bit-identical to on-the-fly decoding)")
    g.add_argument("--max_steps", type=int, default=-1,
                   help="Stop after this many train steps (benchmarking only; -1 = full schedule)")
    g.add_argument("--save_optimizer", action="store_true", default=False,
                   help="Also store optimizer state in model_best.pth (official code does; ~3x larger)")
    g.add_argument("--save_last", action="store_true", default=True,
                   help="Store last-step weights as model_last.pth (for 'last checkpoint' reporting)")
    g.add_argument("--resume_state", type=str, default=None,
                   help="Path to resume_state.pth written at the end of an epoch (Colab disconnects)")
    g.add_argument("--notes", type=str, default="", help="Free text stored in run_meta.json")
    f = p.add_argument_group("Final-report pooling variants (tvr.pooling_ext); defaults = official baseline")
    f.add_argument("--pool_variant", choices=["xpool", "mixed", "adatemp"], default="xpool",
                   help="xpool = official (unchanged). mixed = F1 query-wise mixed pooling. adatemp = F2")
    f.add_argument("--gate_hidden", type=int, default=128, help="hidden size of gate_mlp / temp_mlp")
    f.add_argument("--gate_init_bias", type=float, default=0.0,
                   help="mixed: initial logit of b(t), weight of the query-agnostic path (0 -> 0.5)")
    f.add_argument("--upool_aux_weight", type=float, default=0.0,
                   help="mixed: lambda of the auxiliary InfoNCE on the query-agnostic path")
    f.add_argument("--pool_extra_lr", type=float, default=None,
                   help="lr of the new gate/temperature parameters (default: --noclip_lr)")
    f.add_argument("--gate_mode", choices=["query", "scalar", "none"], default="query",
                   help="mixed: query = b(t) per query (F1); scalar = one learned b (ablation A2); "
                        "none = no mixing, use with --upool_aux_weight for 'aux loss only' (ablation A1)")
    h = p.add_argument_group("H: U-Pool-mined hard negatives (tvr.pooling_ext.UPoolHardNegatives); off by default")
    h.add_argument("--hardneg_k", type=int, default=0, help="hard negatives per caption (0 = off = baseline)")
    h.add_argument("--hardneg_pool", type=int, default=50, help="sample them from the U-Pool top-N of the bank")
    h.add_argument("--hardneg_weight", type=float, default=1.0, help="weight of the extra t2v loss term")
    h.add_argument("--hardneg_start", type=int, default=-1, help="first step with mining (-1 = end of warm-up)")
    h.add_argument("--hardneg_refresh", type=int, default=100, help="recompute bank U-Pool vectors every N steps")
    h.add_argument("--hardneg_bank", type=int, default=10000, help="bank capacity (videos)")
    h.add_argument("--hardneg_min_bank", type=int, default=2000, help="start mining once this many videos are stored")
    hd = p.add_argument_group("Head training (diagnosis 12/17: the official recipe leaves the pooling head at a weight-decayed identity)")
    hd.add_argument("--pool_weight_decay", type=float, default=None,
                    help="weight decay for the pooling head only (default: same as --weight_decay, official)")
    e = p.add_argument_group("D1: EMA of the weights (tvr.ema); off by default, training unchanged")
    e.add_argument("--ema_decay", type=float, default=0.0, help="e.g. 0.9999; 0 = off. Saves model_ema.pth at the end")
    e.add_argument("--ema_start", type=int, default=-1, help="first step of the EMA (-1 = end of warm-up)")
    i = p.add_argument_group("F1-FT: start from a trained run instead of CLIP (off by default)")
    i.add_argument("--init_from_run", default=None,
                   help="run prefix, e.g. xpool_9k -> loads <output_dir>/<prefix>_s<seed>/model_<init_which>.pth "
                        "(same seed) before training; new parameters (gate) keep their init")
    i.add_argument("--init_ckpt", default=None, help="explicit checkpoint path (overrides --init_from_run)")
    i.add_argument("--init_which", choices=["last", "best"], default="last",
                   help="last = final step (no test-set selection); best = official best-on-test")


def build_parser(description="X-Pool (project wrapper)"):
    p = argparse.ArgumentParser(description=description)
    add_official_args(p)
    add_project_args(p)
    return p


def finalize(args):
    """Same post-processing as AllConfig.parse_args (paths), without deleting anything."""
    args.model_path = os.path.join(args.output_dir, args.exp_name)
    args.tb_log_dir = os.path.join(args.tb_log_dir, args.exp_name)
    os.makedirs(args.model_path, exist_ok=True)
    os.makedirs(args.tb_log_dir, exist_ok=True)
    return SimpleNamespace(**vars(args))
