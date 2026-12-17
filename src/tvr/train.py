"""Train X-Pool on MSR-VTT with the official recipe (project wrapper).

Official command being reproduced (README of the authors, MSR-VTT-9k):
  python train.py --exp_name=... --videos_dir=... --batch_size=32 --noclip_lr=3e-5 \
      --transformer_dropout=0.3 --huggingface --dataset_name=MSRVTT --msrvtt_train_file=9k

Equivalent here:
  python -m tvr.train --exp_name xpool_9k_s24 --cache_dir /content/cache --batch_size 32 \
      --noclip_lr 3e-5 --transformer_dropout 0.3 --huggingface --dataset_name MSRVTT \
      --msrvtt_train_file 9k --output_dir "/content/drive/MyDrive/컴비 프로젝트/runs"

Benchmark mode (go/no-go): add --max_steps 200 --evals_per_epoch 0
"""
import json
import os
import random
import time

import numpy as np
import torch

from tvr.config import build_parser, finalize
from tvr.compat import build_tokenizer
from tvr.data import get_data_loader
from tvr.compat import safe_torch_load
from tvr.pooling_ext import EXTRA_PARAM_KEYS, IdTap, UPoolHardNegatives, apply_pool_variant, param_groups, wrap_loss
from tvr.ema import WeightEMA, attach
from tvr.runlog import RunLogger, TimedLoader
from tvr.trainer_ext import ProjectTrainer
from tvr.xpool_bridge import REPO_ROOT, ensure_xpool_on_path, xpool_commit

ensure_xpool_on_path()
from model.model_factory import ModelFactory  # noqa: E402  (official)
from modules.loss import LossFactory  # noqa: E402
from modules.metrics import t2v_metrics, v2t_metrics  # noqa: E402
from modules.optimization import AdamW, get_cosine_schedule_with_warmup  # noqa: E402


def seed_everything(seed):
    # identical to the official train.py
    if seed >= 0:
        torch.manual_seed(seed)
        np.random.seed(seed)
        torch.cuda.manual_seed_all(seed)
        random.seed(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def build_everything(config, for_training=True):
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    seed_everything(config.seed)
    tokenizer = build_tokenizer(config.huggingface)
    train_loader = get_data_loader(config, "train") if for_training else None
    valid_loader = get_data_loader(config, "test")
    model = apply_pool_variant(ModelFactory.get_model(config), config)  # 'xpool' = untouched
    metrics = t2v_metrics if config.metric == "t2v" else v2t_metrics
    loss = wrap_loss(LossFactory.get_loss(config), model, config)
    return tokenizer, train_loader, valid_loader, model, metrics, loss


# Method flags that must not change when a run is resumed (missing in old run_meta = default value)
METHOD_KEYS = {"pool_variant": "xpool", "gate_mode": "query", "gate_hidden": 128, "gate_init_bias": 0.0,
               "upool_aux_weight": 0.0, "pool_extra_lr": None, "hardneg_k": 0, "hardneg_pool": 50,
               "hardneg_weight": 1.0, "seed": None, "init_from_run": None, "init_ckpt": None}


def check_resume_matches(config):
    """Refuse to resume a run directory that was started with different method flags
    (e.g. a run named f1_* that was actually started as plain X-Pool)."""
    meta = os.path.join(config.model_path, "run_meta.json")
    if not (config.resume_state and os.path.exists(meta)):
        return
    old = json.load(open(meta)).get("config", {})
    diff = {k: (old.get(k, d), getattr(config, k, d)) for k, d in METHOD_KEYS.items()
            if old.get(k, d) != getattr(config, k, d)}
    if diff:
        raise SystemExit(f"[resume] {config.model_path} was started with different settings "
                         f"(saved -> now): {diff}. Use a new --exp_name, or rename/delete that run folder.")


def init_checkpoint_path(config):
    if getattr(config, "init_ckpt", None):
        return config.init_ckpt
    if getattr(config, "init_from_run", None):
        return os.path.join(config.output_dir, f"{config.init_from_run}_s{config.seed}",
                            f"model_{config.init_which}.pth")
    return None


def load_init(model, path):
    """Start from a trained run: load all its weights; only the new parameters (gate/temperature) may be
    missing. Returns a small record for run_meta."""
    if not os.path.exists(path):
        raise SystemExit(f"[init] checkpoint not found: {path}")
    sd = safe_torch_load(path)
    sd = sd.get("state_dict", sd)
    sd = {k: v for k, v in sd.items() if not k.endswith("position_ids")}
    res = model.load_state_dict(sd, strict=False)
    bad_missing = [k for k in res.missing_keys if not k.endswith("position_ids")
                   and not any(e in k for e in EXTRA_PARAM_KEYS)]
    if bad_missing or res.unexpected_keys:
        raise SystemExit(f"[init] {path}: missing {bad_missing[:5]}, unexpected {res.unexpected_keys[:5]}")
    print(f"[init] loaded {path} (new parameters kept at init: {len(res.missing_keys)})", flush=True)
    return {"init_checkpoint": path, "init_new_params": len(res.missing_keys)}


def main():
    args = build_parser("Train X-Pool (project wrapper)").parse_args()
    config = finalize(args)
    check_resume_matches(config)
    run_logger = RunLogger(config.model_path, config, REPO_ROOT, xpool_commit())
    tokenizer, train_loader, valid_loader, model, metrics, loss = build_everything(config)
    init_path = init_checkpoint_path(config)
    init_rec = load_init(model, init_path) if (init_path and not config.resume_state) else None

    groups = param_groups(model, config)  # baseline: exactly [clip, non-clip] as in the official train.py
    noclip_params = [p for g in groups[1:] for p in g["params"]]
    optimizer = AdamW(groups, weight_decay=config.weight_decay)
    num_training_steps = len(train_loader) * config.num_epochs  # full schedule, even when benchmarking
    num_warmup_steps = int(config.warmup_proportion * num_training_steps)
    scheduler = get_cosine_schedule_with_warmup(optimizer, num_warmup_steps=num_warmup_steps,
                                                num_training_steps=num_training_steps)

    feed = train_loader
    hn = loss if isinstance(loss, UPoolHardNegatives) else None
    if hn is not None:  # H only: tell the loss which videos are in each batch; start mining after warm-up
        hn.start = num_warmup_steps if config.hardneg_start < 0 else config.hardneg_start
        feed = IdTap(train_loader, hn)
    timed = TimedLoader(feed, config.max_steps)
    writer = None
    if not config.no_tensorboard:
        from torch.utils.tensorboard.writer import SummaryWriter
        writer = SummaryWriter(log_dir=config.tb_log_dir)

    trainer = ProjectTrainer(model, loss, metrics, optimizer, config=config,
                             train_data_loader=timed, valid_data_loader=valid_loader,
                             lr_scheduler=scheduler, writer=writer, tokenizer=tokenizer,
                             run_logger=run_logger, save_optimizer=config.save_optimizer,
                             save_last=config.save_last)
    run_logger.update(n_train_pairs=len(train_loader.dataset), steps_per_epoch=len(train_loader),
                      total_steps=num_training_steps, warmup_steps=num_warmup_steps,
                      n_test_pairs=len(valid_loader.dataset),
                      n_params_total=sum(p.numel() for p in model.parameters()),
                      n_params_pooling=sum(p.numel() for p in noclip_params))
    if init_rec:
        run_logger.update(**init_rec)
    if config.ema_decay > 0:  # D1: weight EMA, updated after every optimizer step
        ema_start = num_warmup_steps if config.ema_start < 0 else config.ema_start
        trainer.ema = WeightEMA(model, config.ema_decay, ema_start)
        attach(optimizer, trainer.ema, model)
        run_logger.update(ema={"decay": config.ema_decay, "start_step": ema_start})

    if config.resume_state:
        trainer.load_resume_state(config.resume_state)
        if hn is not None:
            hn.step = trainer.global_step  # keep the mining schedule; the bank refills within ~300 steps
        if trainer.ema is not None and trainer.ema.step == 0:
            trainer.ema.step = trainer.global_step  # resume state had no EMA yet: keep the schedule

    t0 = time.time()
    if config.max_steps > 0:  # benchmark: one truncated epoch, nothing saved but timings
        trainer._train_epoch(1)
        bench = timed.summary()
        bench["train_seconds"] = round(time.time() - t0, 1)
        if valid_loader is not None and config.evals_per_epoch == 0:
            te = time.time()
            trainer._valid_epoch_step(0, 0, 0)
            bench["one_eval_seconds"] = round(time.time() - te, 1)
        spe = len(train_loader)
        n_evals = 10  # official evals_per_epoch for the real run
        est = (bench["sec_per_step_median"] * spe * config.num_epochs
               + bench.get("one_eval_seconds", 0) * n_evals * config.num_epochs) / 3600
        bench["estimated_full_run_hours"] = round(est, 2)
        run_logger.finish(benchmark=bench)
        print(json.dumps(bench, indent=2))
        return

    trainer.train()
    run_logger.finish(train_seconds=round(time.time() - t0, 1),
                      sec_per_step=timed.summary())


if __name__ == "__main__":
    main()
