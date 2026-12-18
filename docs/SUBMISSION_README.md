# ITE4052 Assignment 2 — code for X-Pool (CVPR'22) reproduction, analysis and improvement

MSR-VTT, 9k train / 1k-A test, CLIP ViT-B/32, official X-Pool recipe. All training and GPU evaluation ran on
Google Colab (A100 40/80GB); analyses marked *local* ran on CPU from exported test embeddings.

## Layout
```
src/tvr/           wrapper around the official X-Pool code (the official code itself is NOT modified)
  config.py        official arguments (same defaults) + project flags (every new idea is behind a flag)
  compat.py        2026-environment fixes that keep the original behaviour (antialias=False, position_ids, torch.load)
  frame_cache.py   frame cache, bit-identical to the official decoding (build / verify / stats)
  data.py          MSR-VTT loader (cache, frame-order probes)
  train.py         training (resume from epoch state, --init_from_run for fine-tuning)
  trainer_ext.py   official Trainer + logging, light checkpoints, EMA saving
  evaluate.py      official 1k-A protocol + per-query dumps
  pooling_ext.py   F1 mixed pooling, adaptive temperature, U-Pool hard negatives, head weight-decay option
  ema.py           weight EMA (shadow copy; does not change training)
  runlog.py        GPU / memory / time records
analysis/          limitation analysis and all post-hoc experiments (see table below)
  local_explore/   exact CPU re-implementation of X-Pool scoring (xp.py) + local experiments
proxy/             frozen-feature proxy used to screen pooling ideas
scripts/           setup_xpool.sh (clones official code at the pinned commit), prepare_msrvtt.py,
                   make_notebooks.py (generates notebooks/), make_submission.py (this zip)
notebooks/         00 go/no-go · 01 training (presets) · 02 analysis · 03 pooling budget · 04 proxy screening ·
                   05 final eval · 06 ensemble · 07 model soup · 08 head drift + score corrections
tests/             frame-cache identity, compatibility, CPU end-to-end pipeline (tiny CLIP)
experiments/results/  small JSON/MD result files: every number in the report comes from here
```

## Setup
```bash
bash scripts/setup_xpool.sh                 # official X-Pool at commit bc88718 -> third_party/xpool
pip install -r requirements-colab.txt
PYTHONPATH=src python -m pytest -q tests/   # 41 tests, CPU only
```
Colab: open `notebooks/01_train_baseline.ipynb`, choose a preset in `QUEUE` (cell 0), run all. Data download,
frame cache, training (resumable), evaluation of best/last/EMA checkpoints and result collection are automatic.

## Experiments → code → results
| experiment | how to run | results |
|---|---|---|
| baseline reproduction (seeds 24, 0, 1) | notebook 01, preset `xpool_9k` | `experiments/results/xpool_9k_s*/`, `reproduction_3seed.*` |
| official checkpoint check | notebook 00 | `go_no_go.json` |
| failure analysis, frame-order probes | notebook 02 (`analysis/analyze_dump.py`, `failure_gallery.py`) | `xpool_9k_s24/analysis/` |
| U-Pool, two-stage retrieval, QB-Norm, score fusion, timing | notebook 03 (`analysis/pooling_budget.py`, `cost_tradeoff.py`) | `pooling_budget/` |
| proxy screening of pooling variants | notebook 04 (`proxy/`) | `final_screening/` |
| F1 query-wise mixed pooling | notebook 01, preset `f1_mixed_aux05` | `f1_mixed_aux05_s24/`, `final/gate/` |
| H U-Pool-mined hard negatives (stopped early) | preset `h_hardneg_k8` | `h_hardneg_k8_s24/STATUS.md` |
| F1 fine-tuning from the reproduced model | presets `ft_mixed_noaux`, `ft_mixed_aux05`, `ft_xpool_ctrl` | `ft_*_s24/` |
| comparison vs baseline (paired) | `analysis/final_compare.py` | `final_compare_*.{json,md}` |
| score ensemble + two-stage | notebook 06 (`analysis/ensemble_rerank.py`) | `final/ensemble_*/` |
| model soup | notebook 07 (`analysis/model_soup.py`) | `final/soup/soup_summary.md` |
| head drift from identity, score corrections | notebook 08 (`analysis/weight_drift.py`, `score_correction.py`) | `final/drift/`, `final/score_correction_last/` |
| head-training fix C1 (stopped at 68%) | preset `headfree_lr1e4` | curve only (see report) |
| weight EMA (D1) | preset `ema_xpool` | `ema_xpool_s*/`, `final/ema_bootstrap.json` |
| test-time variants (temperature, IDF, PRF, smoothing, ...) | *local* `analysis/local_explore/explore*.py` | `final/local_explore/*.jsonl` |
| trained head vs shrunk identity | *local* `local_explore/shrink_identity.py` | `final/soup/shrink_identity.json` |
| soup + U-Pool two-stage, bootstrap | *local* `local_explore/soup_twostage.py`, `soup_bootstrap.py` | `final/soup/soup_twostage.json`, `soup_bootstrap.json` |
| failure-type breakdown, rank changes, qualitative examples | *local* `local_explore/final_breakdown.py` | `final/final_breakdown.json`, `final_qualitative.json` |
| dual softmax (transductive, reference only) | *local* `local_explore/dsl_check.py` | `final/dsl_check.json` |

*Local* scripts read exported test embeddings (`<model>__text.npy`, `__frames{0,1,2}.npy`, `__sims.npy`, `__head.pt`,
`meta.json`) from the folder in `$XP_DATA` (default `./data`). The exports come from the evaluation dumps
(`runs/<exp>/dump_model_*/dump_original.pt`) and are not included because of their size.

## Notes
- Model selection: the official code picks `model_best` on the 1k-A test set (no validation split). We report
  both best and last; post-hoc methods use last checkpoints, and test-time strengths were chosen on seed 24 only.
- Checkpoints (≈600 MB each), videos and frame caches are not included.
