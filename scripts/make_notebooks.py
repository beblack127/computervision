"""Generate the Colab notebooks in notebooks/ (keeps them reviewable as code).

  python scripts/make_notebooks.py
"""
import os

import nbformat as nbf

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
OUT = os.path.join(ROOT, "notebooks")

SETUP = r'''# ==== 0. Settings (edit if needed) ====
DRIVE_DIR  = "/content/drive/MyDrive/컴비 프로젝트"  # Google Drive folder (persistent: data copy, checkpoints, runs)
DRIVE_ROOT = "/content/cv_drive"                   # space-free alias (symlink) of DRIVE_DIR, used in all shell commands
REPO_URL   = "https://github.com/beblack127/computervision.git"
BRANCH     = "main"
REPO       = "/content/computervision"
LOCAL_DATA = "/content/data/msrvtt"                # fast local disk (wiped when runtime ends)
CACHE_DIR  = "/content/cache/msrvtt_u12"           # frame cache (uniform 12 frames, raw uint8)
NUM_WORKERS = 8                                    # official default; keep fixed across runs

from google.colab import drive
drive.mount("/content/drive")
import os, subprocess, json, time
os.makedirs(DRIVE_DIR, exist_ok=True)
# The folder name contains a space, which would split unquoted paths in `!` shell commands -> use a symlink
if os.path.islink(DRIVE_ROOT) and os.readlink(DRIVE_ROOT) != DRIVE_DIR:
    os.remove(DRIVE_ROOT)
if not os.path.exists(DRIVE_ROOT):
    os.symlink(DRIVE_DIR, DRIVE_ROOT)
print("Drive folder:", DRIVE_DIR, "->", DRIVE_ROOT, "| contents:", sorted(os.listdir(DRIVE_ROOT)))
!nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
!nproc && free -g | head -2 && df -h /content | tail -1
'''

CLONE = r'''# ==== 1. Code: repo + pinned official X-Pool + deps ====
if not os.path.isdir(REPO):
    !git clone -b {BRANCH} {REPO_URL} {REPO}
else:
    !git -C {REPO} pull --ff-only
%cd {REPO}
!pip -q install -r requirements-colab.txt
!bash scripts/setup_xpool.sh
import sys; sys.path.insert(0, f"{REPO}/src")
!PYTHONPATH=src python -m pytest -q tests/ 2>&1 | tail -3
'''

DATA = r'''# ==== 2. MSR-VTT videos (first time: download ~6.5GB and copy to Drive; later: copy from Drive) ====
t = time.time()
!python scripts/prepare_msrvtt.py --drive_dir {DRIVE_ROOT}/data --local_dir {LOCAL_DATA}
print(f"data ready in {time.time()-t:.0f}s")
'''

CACHE = r'''# ==== 3. Frame cache (bit-identical to official decoding) + verification on real videos ====
t = time.time()
!PYTHONPATH=src python -m tvr.frame_cache build --videos_dir {LOCAL_DATA}/videos --cache_dir {CACHE_DIR}
!PYTHONPATH=src python -m tvr.frame_cache stats --cache_dir {CACHE_DIR}
!PYTHONPATH=src python -m tvr.frame_cache verify --videos_dir {LOCAL_DATA}/videos --cache_dir {CACHE_DIR} --n 50
print(f"cache step: {time.time()-t:.0f}s")
!du -sh {CACHE_DIR}
!df -h /content | tail -1
'''

COMMON = ('--huggingface --dataset_name MSRVTT --msrvtt_train_file 9k --cache_dir {CACHE_DIR} '
          '--num_workers {NUM_WORKERS} --batch_size 32')


def go_no_go():
    nb = nbf.v4.new_notebook()
    nb.cells = [
        nbf.v4.new_markdown_cell(
            "# 00 · Go/No-Go for X-Pool on Colab\n"
            "Runtime: **A100, High-RAM**. Purpose: measure, before the proposal (11/15), whether a faithful "
            "full-scale X-Pool reproduction fits our compute.\n\n"
            "**Decision rule** (also written to `go_no_go.json`):\n"
            "- official 9k checkpoint re-evaluated with our pipeline: |R@1 − 46.9| ≤ 1.0, and\n"
            "- estimated full training run (5 epochs, 50 evals) ≤ 6 h on this GPU\n\n"
            "→ **GO** with full MSR-VTT-9k. Otherwise see docs/ROADMAP.md §Fallbacks (7k split / plan B).\n\n"
            "Expected wall time: ~1–1.5 h the first time (download dominates)."),
        nbf.v4.new_code_cell(SETUP),
        nbf.v4.new_code_cell(CLONE),
        nbf.v4.new_code_cell(DATA),
        nbf.v4.new_code_cell(CACHE),
        nbf.v4.new_code_cell(
            "# ==== 4. Official checkpoint -> our evaluation pipeline (expect t2v R@1 ≈ 46.9) ====\n"
            "!bash scripts/download_checkpoints.sh {DRIVE_ROOT}/checkpoints\n"
            "!PYTHONPATH=src python -m tvr.evaluate --exp_name official_9k_eval " + COMMON +
            " --output_dir {DRIVE_ROOT}/runs --ckpt {DRIVE_ROOT}/checkpoints/official_9k/model_best.pth"
            " --dump_dir {DRIVE_ROOT}/runs/official_9k_eval/dump\n"),
        nbf.v4.new_code_cell(
            "# ==== 5. Speed benchmark: 200 real training steps (no evals) + 1 eval ====\n"
            "!PYTHONPATH=src python -m tvr.train --exp_name bench_9k " + COMMON +
            " --noclip_lr 3e-5 --transformer_dropout 0.3 --output_dir {DRIVE_ROOT}/runs"
            " --max_steps 200 --evals_per_epoch 0 --no_tensorboard\n"),
        nbf.v4.new_code_cell(
            "# ==== 6. Summary + decision ====\n"
            "ev = json.load(open(f'{DRIVE_ROOT}/runs/official_9k_eval/dump/eval_original.json'))\n"
            "bm = json.load(open(f'{DRIVE_ROOT}/runs/bench_9k/run_meta.json'))\n"
            "prep = json.load(open(f'{LOCAL_DATA}/prepare_report.json'))\n"
            "cache = json.load(open(f'{CACHE_DIR}/index.json'))\n"
            "r1 = ev['t2v']['R1']; hours = bm['benchmark']['estimated_full_run_hours']\n"
            "summary = {\n"
            "  'gpu': bm['env'].get('gpu_name'), 'gpu_mem_GB': bm['env'].get('gpu_total_memory_GB'),\n"
            "  'cpu_count': bm['env'].get('cpu_count'), 'ram_GB': bm['env'].get('ram_total_GB'),\n"
            "  'data_source': prep['source'], 'n_videos': prep['n_unique_ids'], 'n_missing': prep['n_missing'],\n"
            "  'cache_build_seconds': cache['build_seconds'], 'cache_GB': round(cache['total_bytes_raw']/1e9, 1),\n"
            "  'official_ckpt_t2v': ev['t2v'], 'official_ckpt_v2t': ev['v2t'], 'eval_seconds': ev['eval_seconds'],\n"
            "  'benchmark': bm['benchmark'], 'peak_gpu_mem_GB': bm.get('peak_gpu_mem_reserved_GB'),\n"
            "  'versions': {k: bm['env'].get(k) for k in ['torch','torchvision','transformers','opencv','python']},\n"
            "}\n"
            "summary['GO'] = bool(abs(r1 - 46.9) <= 1.0 and hours <= 6)\n"
            "os.makedirs(f'{REPO}/experiments/results', exist_ok=True)\n"
            "for path in [f'{DRIVE_ROOT}/go_no_go.json', f'{REPO}/experiments/results/go_no_go.json']:\n"
            "    json.dump(summary, open(path, 'w'), indent=2, default=float)\n"
            "print(json.dumps(summary, indent=2, default=float))\n"
            "print('\\nDECISION:', 'GO ✅' if summary['GO'] else 'NO-GO ⚠️  -> see docs/ROADMAP.md Fallbacks')\n"),
        nbf.v4.new_markdown_cell(
            "## After running\n"
            "1. Download `experiments/results/go_no_go.json` (or copy from Drive `컴비 프로젝트/go_no_go.json`) and commit it "
            "in VSCode (`experiments/results/go_no_go.json`).\n"
            "2. Paste the printed summary into `docs/HANDOFF.md` (Status section) so Claude/Codex can plan the next step.\n"
            "3. These numbers (GPU, memory, timings) feed the Proposal's *Dataset & compute* section."),
    ]
    return nb


def train_baseline():
    nb = nbf.v4.new_notebook()
    nb.cells = [
        nbf.v4.new_markdown_cell(
            "# 01 · Train X-Pool baseline (MSR-VTT 9k, official recipe)\n"
            "Runs every seed in `SEEDS` **in order**: train → evaluate (best/last + frame-order probes) → collect "
            "small result files into Drive `results/<run>/`. Baseline seeds 24/0/1 are done; for the Final pick a preset in "
            "cell 0 (F1 / ablations / H). ~6.2 h per seed on A100.\n\n"
            "**If Colab disconnects, just re-run all cells.** Finished seeds/steps are skipped and training resumes "
            "from the last finished epoch (`resume_state.pth` on Drive). If training crashes inside a session it is "
            "resumed automatically (up to 3 attempts)."),
        nbf.v4.new_code_cell(SETUP + r"""
# ==== Which run? pick ONE preset name and the seeds (finished seeds are skipped) ====
# Final plan (12/13): tonight F1 seed 24 and H seed 24, then the winner's seeds 0/1 and its ablations.
PRESETS = {
    'xpool_9k':          '',                                        # baseline (done: 24, 0, 1)
    # F1 query-wise mixed pooling (main). Gate starts near X-Pool (b = sigmoid(-2) = 0.12) with its own lr.
    'f1_mixed_aux05':    '--pool_variant mixed --gate_mode query --upool_aux_weight 0.5 --gate_init_bias -2 --pool_extra_lr 1e-4',
    # F1 ablations (same settings, one thing removed)
    'a1_auxonly_aux05':  '--pool_variant mixed --gate_mode none --upool_aux_weight 0.5',          # no mixing, aux loss only
    'a2_scalar_aux05':   '--pool_variant mixed --gate_mode scalar --upool_aux_weight 0.5 --gate_init_bias -2 --pool_extra_lr 1e-4',  # one b for all queries
    'a3_mixed_noaux':    '--pool_variant mixed --gate_mode query --gate_init_bias -2 --pool_extra_lr 1e-4',  # gate without aux loss
    # H U-Pool-mined hard negatives (official X-Pool head, 8 extra negatives per caption from the U-Pool top-50)
    'h_hardneg_k8':      '--hardneg_k 8 --hardneg_pool 50',
    # H control: same number of extra negatives, but random from the bank (is HARDNESS what helps?)
    'h_randneg_k8':      '--hardneg_k 8 --hardneg_pool 10000',
    # F1-FT (12/15): start from the reproduced X-Pool of the same seed (model_last.pth, no test selection),
    # add the gate and train 1 more epoch. Control: same extra epoch without the gate.
    'ft_mixed_noaux':    '--init_from_run xpool_9k --num_epochs 1 --pool_variant mixed --gate_mode query --gate_init_bias -2 --pool_extra_lr 1e-4',
    'ft_mixed_aux05':    '--init_from_run xpool_9k --num_epochs 1 --pool_variant mixed --gate_mode query --upool_aux_weight 0.5 --gate_init_bias -2 --pool_extra_lr 1e-4',
    'ft_xpool_ctrl':     '--init_from_run xpool_9k --num_epochs 1',
    # Head training fix (12/17): the official recipe leaves the pooling head at a weight-decayed identity
    # (notebook 08: diag 0.92 = pure weight-decay shrink). Let the head actually train: 3.3x head lr, no head decay.
    'headfree_lr1e4':    '--noclip_lr 1e-4 --pool_weight_decay 0',
    # D1 (12/17): official recipe + EMA of the weights (decay 0.9999 from the end of warm-up) -> model_ema.pth.
    # One run gives both the plain model (model_last) and its weight average (model_ema): a paired comparison.
    'ema_xpool':         '--ema_decay 0.9999',
}
# QUEUE = runs in this order, unattended: [(preset name, seeds), ...]; finished runs are skipped
QUEUE = [('ema_xpool', [2])]   # 12/18 morning: 4th baseline seed + 2nd EMA pair (EMA does not change training)
for _p, _s in QUEUE:
    print(f'{_p:16s} seeds {_s} | {PRESETS[_p]}')
"""),
        nbf.v4.new_code_cell(CLONE),
        nbf.v4.new_code_cell(DATA),
        nbf.v4.new_code_cell(CACHE),
        nbf.v4.new_code_cell(
            "# ==== 4. For each seed: train -> evaluate -> collect (re-running skips what is already done) ====\n"
            "import glob, shutil\n"
            "for RUN_PREFIX, SEEDS, VARIANT_ARGS, SEED in [(p, s, PRESETS[p], x) for p, s in QUEUE for x in s]:\n"
            "    EXP = f'{RUN_PREFIX}_s{SEED}'\n"
            "    RUN_DIR = f'{DRIVE_ROOT}/runs/{EXP}'; os.makedirs(RUN_DIR, exist_ok=True)\n"
            "    print(f'\\n========== {EXP} ==========', flush=True)\n"
            "    # -- train (official 9k hyper-parameters); model_last.pth exists only after all 5 epochs --\n"
            "    for attempt in range(1, 4):\n"
            "        if os.path.exists(f'{RUN_DIR}/model_last.pth'):\n"
            "            break\n"
            "        resume = f'--resume_state {RUN_DIR}/resume_state.pth' if os.path.exists(f'{RUN_DIR}/resume_state.pth') else ''\n"
            "        print(f'[{EXP}] train attempt {attempt}, resume: {bool(resume)}', flush=True)\n"
            "        !PYTHONPATH=src python -m tvr.train --exp_name {EXP} --seed {SEED} " + COMMON +
            " --noclip_lr 3e-5 --transformer_dropout 0.3 --output_dir {DRIVE_ROOT}/runs"
            " --tb_log_dir {DRIVE_ROOT}/tb {VARIANT_ARGS} --notes '{VARIANT_ARGS}' {resume} 2>&1 | tee -a {RUN_DIR}/train.log"
            " | grep --line-buffered -E 'Val Epoch|R@1|Best|Saving|resume|runlog|Error|Traceback'\n"
            "    if not os.path.exists(f'{RUN_DIR}/model_last.pth'):\n"
            "        raise RuntimeError(f'{EXP}: training did not finish after 3 attempts, see {RUN_DIR}/train.log')\n"
            "    print(f'[{EXP}] training finished', flush=True)\n"
            "    # -- evaluate best (official protocol) and last, plus temporal probes on best --\n"
            "    for ck in ['model_best', 'model_last', 'model_ema']:\n"
            "        if os.path.exists(f'{RUN_DIR}/{ck}.pth') and not os.path.exists(f'{RUN_DIR}/dump_{ck}/eval_original.json'):\n"
            "            !PYTHONPATH=src python -m tvr.evaluate --exp_name {EXP}_eval_{ck} " + COMMON +
            " --output_dir {DRIVE_ROOT}/runs --ckpt {RUN_DIR}/{ck}.pth --dump_dir {RUN_DIR}/dump_{ck} {VARIANT_ARGS} 2>&1 | tail -20\n"
            "    for order in ['reversed', 'shuffled', 'middle']:\n"
            "        if not os.path.exists(f'{RUN_DIR}/dump_model_best/eval_{order}.json'):\n"
            "            !PYTHONPATH=src python -m tvr.evaluate --exp_name {EXP}_eval_probe " + COMMON +
            " --output_dir {DRIVE_ROOT}/runs --ckpt {RUN_DIR}/model_best.pth --dump_dir {RUN_DIR}/dump_model_best"
            " --frame_order {order} {VARIANT_ARGS} 2>&1 | tail -20\n"
            "    # -- collect small files: Drive results/<run>/ (download this folder) + repo copy --\n"
            "    for dst in [f'{DRIVE_ROOT}/results/{EXP}', f'{REPO}/experiments/results/{EXP}']:\n"
            "        os.makedirs(dst, exist_ok=True)\n"
            "        for f in ['run_meta.json', 'eval_history.jsonl', 'train.log']:\n"
            "            if os.path.exists(f'{RUN_DIR}/{f}'):\n"
            "                shutil.copy(f'{RUN_DIR}/{f}', dst)\n"
            "        for f in glob.glob(f'{RUN_DIR}/dump_model_best/eval_*.json'):\n"
            "            shutil.copy(f, dst)\n"
            "        if os.path.exists(f'{RUN_DIR}/dump_model_last/eval_original.json'):\n"
            "            shutil.copy(f'{RUN_DIR}/dump_model_last/eval_original.json', f'{dst}/eval_last_original.json')\n"
            "        if os.path.exists(f'{RUN_DIR}/dump_model_ema/eval_original.json'):\n"
            "            shutil.copy(f'{RUN_DIR}/dump_model_ema/eval_original.json', f'{dst}/eval_ema_original.json')\n"
            "    best = json.load(open(f'{RUN_DIR}/dump_model_best/eval_original.json'))['t2v']\n"
            "    last = json.load(open(f'{RUN_DIR}/dump_model_last/eval_original.json'))['t2v']\n"
            "    ema = json.load(open(f'{RUN_DIR}/dump_model_ema/eval_original.json'))['t2v']['R1'] if os.path.exists(f'{RUN_DIR}/dump_model_ema/eval_original.json') else '-'\n"
            "    print(f'[{EXP}] DONE  t2v R@1 best {best[\"R1\"]} / last {last[\"R1\"]} / ema {ema}  ->  {DRIVE_DIR}/results/{EXP}/', flush=True)\n"
            "print('\\nALL SEEDS DONE:', SEEDS)\n"),
    ]
    return nb


def analysis():
    nb = nbf.v4.new_notebook()
    nb.cells = [
        nbf.v4.new_markdown_cell(
            "# 02 · Limitation analysis on a trained run\n"
            "Inputs: `dump_model_best/dump_*.pt` + `model_best.pth` written by notebook 01 (seed 24 already has them "
            "on Drive), and the frame cache (only for gallery thumbnails).\n\n"
            "Runtime: **A100 recommended** so the cost timings (cell 5) are meaningful; cells 3–4 also run on CPU.\n\n"
            "Outputs go to Drive `runs/<EXP>/analysis/` and are copied to `results/<EXP>/analysis/` (download that "
            "folder and commit it as `experiments/results/<EXP>/analysis/`)."),
        nbf.v4.new_code_cell(SETUP + "\nEXP = 'xpool_9k_s24'   # <- change to xpool_9k_s0 / _s1 once they exist\nRUN_DIR = f'{DRIVE_ROOT}/runs/{EXP}'\nassert os.path.exists(f'{RUN_DIR}/dump_model_best/dump_original.pt'), 'run notebook 01 for this seed first'\n"),
        nbf.v4.new_code_cell(CLONE),
        nbf.v4.new_code_cell(
            "# ==== Analysis report: per-category, query length, temporal words, hubness, frame-order probes ====\n"
            "!PYTHONPATH=src python analysis/analyze_dump.py --dump_dir {RUN_DIR}/dump_model_best "
            "--data_dir third_party/xpool/data/MSRVTT --out_dir {RUN_DIR}/analysis\n"
            "print(open(f'{RUN_DIR}/analysis/analysis_report.md').read())\n"),
        nbf.v4.new_code_cell(
            "# ==== Failure-case gallery and attention over frames (needs the frame cache for thumbnails) ====\n"
            "# Rebuild cache only if missing (CPU runtime: ~slower but fine)\n"
            "if not os.path.exists(f'{CACHE_DIR}/index.json'):\n"
            "    !python scripts/prepare_msrvtt.py --drive_dir {DRIVE_ROOT}/data --local_dir {LOCAL_DATA}\n"
            "    !PYTHONPATH=src python -m tvr.frame_cache build --videos_dir {LOCAL_DATA}/videos --cache_dir {CACHE_DIR}\n"
            "!PYTHONPATH=src python analysis/failure_gallery.py --dump {RUN_DIR}/dump_model_best/dump_original.pt "
            "--ckpt {RUN_DIR}/model_best.pth --cache_dir {CACHE_DIR} --out_dir {RUN_DIR}/analysis/gallery --n 12\n"
            "!PYTHONPATH=src python analysis/failure_gallery.py --dump {RUN_DIR}/dump_model_best/dump_original.pt "
            "--ckpt {RUN_DIR}/model_best.pth --cache_dir {CACHE_DIR} --out_dir {RUN_DIR}/analysis/gallery_near_miss "
            "--n 12 --select near_miss\n"),
        nbf.v4.new_code_cell(
            "# ==== 5. Query-dependent pooling vs cost (proposal feedback): accuracy, per-query gain, two-stage, timing ====\n"
            "!PYTHONPATH=src python analysis/cost_tradeoff.py --dump {RUN_DIR}/dump_model_best/dump_original.pt "
            "--ckpt {RUN_DIR}/model_best.pth --data_dir third_party/xpool/data/MSRVTT --out_dir {RUN_DIR}/analysis/cost\n"
            "print(open(f'{RUN_DIR}/analysis/cost/cost_report.md').read())\n"),
        nbf.v4.new_code_cell(
            "# ==== 6. Collect analysis outputs (small files) into Drive results/<EXP>/analysis/ ====\n"
            "import shutil\n"
            "dst = f'{DRIVE_ROOT}/results/{EXP}/analysis'\n"
            "if os.path.exists(dst):\n"
            "    shutil.rmtree(dst)\n"
            "shutil.copytree(f'{RUN_DIR}/analysis', dst)\n"
            "!du -sh {dst}\n"
            "print('download this folder and commit it as experiments/results/' + EXP + '/analysis/ :', dst)\n"),
    ]
    return nb


def pooling_budget():
    nb = nbf.v4.new_notebook()
    nb.cells = [
        nbf.v4.new_markdown_cell(
            "# 03 · Query-dependent pooling on a budget (Intermediate: limitation + initial idea)\n"
            "Inference only (no training). Uses `runs/<EXP>/dump_model_best/dump_original.pt` and "
            "`runs/<EXP>/model_best.pth` of every finished seed.\n\n"
            "Runtime: **A100** (timing table). Expected: about 10–20 minutes. Run ALL cells in order "
            "(cell 1 pulls the latest code; do not skip it)."),
        nbf.v4.new_code_cell(SETUP + "\nEXPS = ['xpool_9k_s24', 'xpool_9k_s0', 'xpool_9k_s1']\n"
                             "RUN_DIRS = [f'{DRIVE_ROOT}/runs/{e}' for e in EXPS]\n"
                             "for r in RUN_DIRS:\n"
                             "    assert os.path.exists(f'{r}/dump_model_best/dump_original.pt') and os.path.exists(f'{r}/model_best.pth'), r\n"
                             "OUT = f'{DRIVE_ROOT}/runs/pooling_budget'\n"),
        nbf.v4.new_code_cell(CLONE),
        nbf.v4.new_code_cell(
            "# ==== 2a. QB-Norm querybank: 5,000 TRAINING captions embedded with each run's text encoder ====\n"
            "for r in RUN_DIRS:\n"
            "    if not os.path.exists(f'{r}/querybank_9k_5000.pt'):\n"
            "        !PYTHONPATH=src python analysis/embed_querybank.py --ckpt {r}/model_best.pth "
            "--data_dir third_party/xpool/data/MSRVTT --out {r}/querybank_9k_5000.pt\n"),
        nbf.v4.new_code_cell(
            "# ==== 2. Mean vs U-Pool vs X-Pool, attention sharpness, two-stage budgets, hubness, QB-Norm, fusion, timing ====\n"
            "runs = ' '.join(RUN_DIRS)\n"
            "!PYTHONPATH=src python analysis/pooling_budget.py --runs {runs} --out_dir {OUT}\n"),
        nbf.v4.new_code_cell(
            "# ==== 3. Copy results (small files) to Drive results/pooling_budget/ ====\n"
            "import shutil\n"
            "dst = f'{DRIVE_ROOT}/results/pooling_budget'\n"
            "if os.path.exists(dst):\n"
            "    shutil.rmtree(dst)\n"
            "shutil.copytree(OUT, dst)\n"
            "!ls -la {dst}\n"),
    ]
    return nb


def final_screening():
    nb = nbf.v4.new_notebook()
    nb.cells = [
        nbf.v4.new_markdown_cell(
            "# 04 · Final screening v3: headroom (+control) + proxy on ZERO-SHOT CLIP features\n"
            "v3 (12/08): fixes the proxy logit scale (v1/v2 used 4.6 instead of 100, so every trained head collapsed). "
            "Features and headroom from v2 are reused (cells 2–5 skip).\n"
            "v1 (12/07) proxy was invalid: features came from the fine-tuned seed-24 encoder, whose TRAIN features are "
            "over-fitted, so every trained head got worse each epoch (x-pool head 12.2 → 9.0 R@1, below untrained mean "
            "pooling 41.9). v2 uses zero-shot CLIP features (same for train and test) and logs epoch 0.\n\n"
            "Runtime: **A100**. Run ALL cells in order. Expected ~2 h (data + cache ≈ 20 min, features ≈ 10 min, "
            "proxy 9 configs × 3 seeds ≈ 90 min). Re-running skips finished parts."),
        nbf.v4.new_code_cell(SETUP + "\nBASE_RUNS = [f'{DRIVE_ROOT}/runs/xpool_9k_s{s}' for s in (24, 0, 1)]\n"
                             "OUT = f'{DRIVE_ROOT}/runs/final_screening'\n"
                             "FEATS = f'{OUT}/feats_zeroshot_clip.pt'\n"
                             "PROXY = f'{OUT}/proxy_v3'   # v1/v2 invalid (logit-scale bug, see proxy_train.log_logit_scale)\n"
                             "os.makedirs(PROXY, exist_ok=True)\n"),
        nbf.v4.new_code_cell(CLONE),
        nbf.v4.new_code_cell(
            "# ==== 2. Headroom v2 (oracle upper bounds + selection-bias control across seeds) ====\n"
            "if not os.path.exists(f'{OUT}/headroom_v2/summary.json'):\n"
            "    runs = ' '.join(BASE_RUNS)\n"
            "    !PYTHONPATH=src python analysis/headroom.py --runs {runs} --out_dir {OUT}/headroom_v2\n"
            "print(open(f'{OUT}/headroom_v2/headroom_report.md').read())\n"),
        nbf.v4.new_code_cell("# ==== 3. Videos (skipped if features already exist) ====\n"
                             "if not os.path.exists(FEATS):\n" + "\n".join("    " + l for l in DATA.splitlines()) + "\n"),
        nbf.v4.new_code_cell("# ==== 4. Frame cache (skipped if features already exist) ====\n"
                             "if not os.path.exists(FEATS):\n" + "\n".join("    " + l for l in CACHE.splitlines()) + "\n"),
        nbf.v4.new_code_cell(
            "# ==== 5. Zero-shot CLIP features (no --ckpt): identical treatment of train and test ====\n"
            "if not os.path.exists(FEATS):\n"
            "    !PYTHONPATH=src python proxy/extract_features.py "
            "--cache_dir {CACHE_DIR} --data_dir third_party/xpool/data/MSRVTT --out {FEATS}\n"
            "print('features:', os.path.getsize(FEATS) / 1e9, 'GB')\n"),
        nbf.v4.new_code_cell(
            "# ==== 6. Proxy grid v2: config x seed (finished runs are skipped) ====\n"
            "CONFIGS = {'mean': '--head mean'}\n"
            "for lr in ('3e-5', '1e-4'):\n"
            "    CONFIGS[f'xpool_lr{lr}'] = f'--head xpool --lr {lr}'\n"
            "    CONFIGS[f'mixed_lr{lr}'] = f'--head mixed --lr {lr}'\n"
            "    CONFIGS[f'mixed_aux05_lr{lr}'] = f'--head mixed --upool_aux_weight 0.5 --lr {lr}'\n"
            "    CONFIGS[f'adatemp_lr{lr}'] = f'--head adatemp --lr {lr}'\n"
            "for seed in (0, 1, 2):\n"
            "    for name, args in CONFIGS.items():\n"
            "        out = f'{PROXY}/{name}__s{seed}.json'\n"
            "        if os.path.exists(out):\n"
            "            continue\n"
            "        print(f'--- {name} seed {seed}', flush=True)\n"
            "        !PYTHONPATH=src python proxy/proxy_train.py --feats {FEATS} {args} --seed {seed} --out {out} 2>&1 | grep -E 'epoch|Error|Traceback'\n"
            "for lr in ('3e-5', '1e-4'):\n"
            "    !PYTHONPATH=src python proxy/summarize_proxy.py --dir {PROXY} --ref xpool_lr{lr} --out {OUT}/proxy_v3_summary_ref_lr{lr}\n"),
        nbf.v4.new_code_cell(
            "# ==== 7. Copy small results to Drive results/final_screening/ (no features) ====\n"
            "import shutil, glob\n"
            "dst = f'{DRIVE_ROOT}/results/final_screening'\n"
            "os.makedirs(dst, exist_ok=True)\n"
            "shutil.copytree(f'{OUT}/headroom_v2', f'{dst}/headroom_v2', dirs_exist_ok=True)\n"
            "shutil.copytree(PROXY, f'{dst}/proxy_v3', dirs_exist_ok=True)\n"
            "for f in glob.glob(f'{OUT}/proxy_v3_summary_*'):\n"
            "    shutil.copy(f, dst)\n"
            "!ls -la {dst}\n"),
    ]
    return nb


def final_eval():
    nb = nbf.v4.new_notebook()
    nb.cells = [
        nbf.v4.new_markdown_cell(
            "# 05 · Final evaluation: methods vs baseline, F1 gate analysis, two-stage with the trained models\n"
            "Inference only. Run after notebook 01 has finished the runs listed in cell 0 (unfinished runs are "
            "skipped). Runtime: A100 (or any GPU). Expected 10–30 min. Outputs go to Drive `results/final/` "
            "(download that folder and commit it as `experiments/results/final/`)."),
        nbf.v4.new_code_cell(SETUP + r"""
BASELINE = ['xpool_9k_s24', 'xpool_9k_s0', 'xpool_9k_s1']
METHODS = {                       # report name -> run prefix (seeds are found automatically)
    'F1 mixed + aux':            'f1_mixed_aux05',
    'A1 aux only (no mixing)':   'a1_auxonly_aux05',
    'A2 one b for all queries':  'a2_scalar_aux05',
    'A3 gate without aux':       'a3_mixed_noaux',
    'H U-Pool hard negatives':   'h_hardneg_k8',
    'H control: random extra negatives': 'h_randneg_k8',
}
GATE_MODE = {'f1_mixed_aux05': 'query', 'a2_scalar_aux05': 'scalar', 'a3_mixed_noaux': 'query',
             'a1_auxonly_aux05': 'none'}       # mixed-variant runs -> gate analysis
OUT = f'{DRIVE_ROOT}/runs/final'
os.makedirs(OUT, exist_ok=True)
"""),
        nbf.v4.new_code_cell(CLONE),
        nbf.v4.new_code_cell(
            "# ==== 2. Methods vs baseline (best and last checkpoints, mean ± std, paired per-seed Δ) ====\n"
            "import glob, re\n"
            "RES = f'{DRIVE_ROOT}/results'\n"
            "args = []\n"
            "for name, prefix in METHODS.items():\n"
            "    runs = sorted(os.path.basename(p) for p in glob.glob(f'{RES}/{prefix}_s*') if re.search(r'_s\\d+$', p)\n"
            "                  and os.path.exists(f'{p}/eval_original.json'))\n"
            "    if runs:\n"
            "        args.append(f'--method \"{name}={\",\".join(runs)}\"')\n"
            "print(args)\n"
            "margs = ' '.join(args)\n"
            "base = ' '.join(BASELINE)\n"
            "!PYTHONPATH=src python analysis/final_compare.py --root {RES} --baseline {base} {margs} --out {OUT}/final_compare\n"),
        nbf.v4.new_code_cell(
            "# ==== 3. F1 family: what did the gate learn? paths of the same model, two-stage with trained U-Pool ====\n"
            "for prefix, mode in GATE_MODE.items():\n"
            "    for r in sorted(glob.glob(f'{DRIVE_ROOT}/runs/{prefix}_s*')):\n"
            "        if not os.path.exists(f'{r}/dump_model_best/dump_original.pt'):\n"
            "            continue\n"
            "        name = os.path.basename(r)\n"
            "        !PYTHONPATH=src python analysis/gate_analysis.py --run {r} --gate_mode {mode} "
            "--data_dir third_party/xpool/data/MSRVTT --out_dir {OUT}/gate/{name} | head -40\n"),
        nbf.v4.new_code_cell(
            "# ==== 4. H family (official head names): mean vs U-Pool vs X-Pool, two-stage budgets, hubness ====\n"
            "for prefix in ['h_hardneg_k8', 'h_randneg_k8']:\n"
            "    runs = [r for r in sorted(glob.glob(f'{DRIVE_ROOT}/runs/{prefix}_s*'))\n"
            "            if os.path.exists(f'{r}/dump_model_best/dump_original.pt')]\n"
            "    if runs:\n"
            "        rr = ' '.join(runs)\n"
            "        !PYTHONPATH=src python analysis/pooling_budget.py --runs {rr} --out_dir {OUT}/budget_{prefix} "
            "--skip_timing | tail -5\n"),
        nbf.v4.new_code_cell(
            "# ==== 5. Copy small results to Drive results/final/ ====\n"
            "import shutil\n"
            "dst = f'{DRIVE_ROOT}/results/final'\n"
            "shutil.copytree(OUT, dst, dirs_exist_ok=True)\n"
            "!find {dst} -maxdepth 2 | head -50\n"),
    ]
    return nb


def ensemble_eval():
    nb = nbf.v4.new_notebook()
    nb.cells = [
        nbf.v4.new_markdown_cell(
            "# 06 · Final: two-stage + ensemble re-ranking, F1 analysis (inference only)\n"
            "No training and no video data needed: uses the saved test dumps and checkpoints on Drive. "
            "Any GPU (L4 is fine), ~30–60 min. Outputs go to Drive `results/final/` "
            "(download and commit as `experiments/results/final/`)."),
        nbf.v4.new_code_cell(SETUP + r"""
BASELINE = ['xpool_9k_s24', 'xpool_9k_s0', 'xpool_9k_s1']   # the reproduced X-Pool models
F1_RUNS  = ['f1_mixed_aux05_s24']                            # F1 run(s) for the gate analysis
OUT = f'{DRIVE_ROOT}/runs/final'
os.makedirs(OUT, exist_ok=True)
"""),
        nbf.v4.new_code_cell(CLONE),
        nbf.v4.new_code_cell(
            "# ==== 2. Two-stage + ensemble of the 3 baseline models (best and last checkpoints) ====\n"
            "runs = ' '.join(f'{DRIVE_ROOT}/runs/{r}' for r in BASELINE)\n"
            "for ck in ['best', 'last']:\n"
            "    if all(os.path.exists(f'{DRIVE_ROOT}/runs/{r}/dump_model_{ck}/dump_original.pt') for r in BASELINE):\n"
            "        !PYTHONPATH=src python analysis/ensemble_rerank.py --runs {runs} --ckpt {ck} --out_dir {OUT}/ensemble_{ck}\n"
            "    else:\n"
            "        print('missing dumps for', ck)\n"
            "# sensitivity: per-query z-normalised scores before averaging (best checkpoints)\n"
            "!PYTHONPATH=src python analysis/ensemble_rerank.py --runs {runs} --ckpt best --norm z --out_dir {OUT}/ensemble_best_z | tail -8\n"),
        nbf.v4.new_code_cell(
            "# ==== 3. F1: what the gate learned, each path of the same model, two-stage with its trained U-Pool ====\n"
            "for r in F1_RUNS:\n"
            "    !PYTHONPATH=src python analysis/gate_analysis.py --run {DRIVE_ROOT}/runs/{r} --gate_mode query "
            "--data_dir third_party/xpool/data/MSRVTT --out_dir {OUT}/gate/{r} | head -60\n"),
        nbf.v4.new_code_cell(
            "# ==== 4. F1 vs reproduced baseline (best/last, paired per seed) ====\n"
            "RES = f'{DRIVE_ROOT}/results'\n"
            "base = ' '.join(BASELINE)\n"
            "f1 = ','.join(F1_RUNS)\n"
            "!PYTHONPATH=src python analysis/final_compare.py --root {RES} --baseline {base} "
            "--method \"F1 mixed + aux={f1}\" --out {OUT}/final_compare | head -30\n"),
        nbf.v4.new_code_cell(
            "# ==== 5. Copy small results to Drive results/final/ ====\n"
            "import shutil\n"
            "dst = f'{DRIVE_ROOT}/results/final'\n"
            "shutil.copytree(OUT, dst, dirs_exist_ok=True)\n"
            "!find {dst} -maxdepth 2 | head -50\n"),
    ]
    return nb


def soup_eval():
    nb = nbf.v4.new_notebook()
    nb.cells = [
        nbf.v4.new_markdown_cell(
            "# 07 · Model soup: average the weights of trained X-Pool models (no training)\n"
            "Checks whether reducing seed variance helps: the weights of the reproduced X-Pool runs are averaged "
            "into one model (same inference cost as one model) and evaluated on 1k-A. Needs the frame cache "
            "(cells 2–3, like notebook 01). L4 is fine; ~15 min data/cache + ~2 min per soup. "
            "Results: Drive `results/final/soup/`."),
        nbf.v4.new_code_cell(SETUP + r"""
R = f'{DRIVE_ROOT}/runs'
ck = lambda run, which: f'{R}/{run}/model_{which}.pth'
S = ['xpool_9k_s24', 'xpool_9k_s0', 'xpool_9k_s1']
SOUPS = {   # name -> checkpoints to average (uniform)
    'soup3_last':      [ck(r, 'last') for r in S],        # main: no test-set selection
    'soup3_best':      [ck(r, 'best') for r in S],
    'soup2_last_24_0': [ck(S[0], 'last'), ck(S[1], 'last')],
    'soup2_last_24_1': [ck(S[0], 'last'), ck(S[2], 'last')],
    'soup2_last_0_1':  [ck(S[1], 'last'), ck(S[2], 'last')],
    'within_s0':       [ck(S[1], 'best'), ck(S[1], 'last')],   # same run, two checkpoints (1x training cost)
    'within_s1':       [ck(S[2], 'best'), ck(S[2], 'last')],
    # 12/18: the ema_xpool runs train exactly like the baseline (EMA is a shadow copy), so their model_last is
    # a 4th reproduced X-Pool seed; their model_ema is the EMA variant. Skipped until the files exist.
    'soup4_last':      [ck(r, 'last') for r in S] + [ck('ema_xpool_s2', 'last')],
    'soup2_ema':       [ck('ema_xpool_s24', 'ema'), ck('ema_xpool_s2', 'ema')],
}
OUT = f'{R}/soup'
os.makedirs(OUT, exist_ok=True)
"""),
        nbf.v4.new_code_cell(CLONE),
        nbf.v4.new_code_cell(DATA),
        nbf.v4.new_code_cell(CACHE),
        nbf.v4.new_code_cell(
            "# ==== 4. Build each soup (local disk) -> evaluate (dump to Drive) ====\n"
            "for name, cks in SOUPS.items():\n"
            "    if os.path.exists(f'{OUT}/{name}/eval_original.json'):\n"
            "        print('done:', name); continue\n"
            "    missing = [c for c in cks if not os.path.exists(c)]\n"
            "    if missing:\n"
            "        print('skip', name, 'missing', missing); continue\n"
            "    local = f'/content/soups/{name}.pth'\n"
            "    args = ' '.join(cks)\n"
            "    !PYTHONPATH=src python analysis/model_soup.py --ckpts {args} --out {local}\n"
            "    !PYTHONPATH=src python -m tvr.evaluate --exp_name soup_{name} " + COMMON +
            " --output_dir {R} --ckpt {local} --dump_dir {OUT}/{name} 2>&1 | tail -6\n"
            "    os.remove(local)\n"),
        nbf.v4.new_code_cell(
            "# ==== 5. Table: single models vs soups (t2v / v2t R@1, 1k-A) ====\n"
            "import json, shutil\n"
            "rows = []\n"
            "for r in S + ['ema_xpool_s24', 'ema_xpool_s2']:\n"
            "    for which, f in [('best', 'eval_original.json'), ('last', 'eval_last_original.json'), ('ema', 'eval_ema_original.json')]:\n"
            "        p = f'{DRIVE_ROOT}/results/{r}/{f}'\n"
            "        if os.path.exists(p):\n"
            "            e = json.load(open(p)); rows.append((f'{r} ({which})', e['t2v'], e['v2t']))\n"
            "for name in SOUPS:\n"
            "    p = f'{OUT}/{name}/eval_original.json'\n"
            "    if os.path.exists(p):\n"
            "        e = json.load(open(p)); rows.append((name, e['t2v'], e['v2t']))\n"
            "lines = ['| model | t2v R@1 | R@5 | R@10 | MnR | v2t R@1 |', '|---|---|---|---|---|---|']\n"
            "lines += [f\"| {n} | {t['R1']:.1f} | {t['R5']:.1f} | {t['R10']:.1f} | {t['MeanR']:.1f} | {v['R1']:.1f} |\" for n, t, v in rows]\n"
            "md = '\\n'.join(lines); print(md)\n"
            "dst = f'{DRIVE_ROOT}/results/final/soup'\n"
            "os.makedirs(dst, exist_ok=True)\n"
            "open(f'{dst}/soup_summary.md', 'w').write(md + '\\n')\n"
            "for name in SOUPS:\n"
            "    for f in ['eval_original.json']:\n"
            "        if os.path.exists(f'{OUT}/{name}/{f}'):\n"
            "            os.makedirs(f'{dst}/{name}', exist_ok=True); shutil.copy(f'{OUT}/{name}/{f}', f'{dst}/{name}/{f}')\n"),
    ]
    return nb


def score_correction_eval():
    nb = nbf.v4.new_notebook()
    nb.cells = [
        nbf.v4.new_markdown_cell(
            "# 08 · Pooling-head drift + inference-only score corrections (no training, no video data)\n"
            "① how far the pooling weights moved from the identity init, ② U-Pool subtraction (pmi), "
            "③ per-query centering, ④ gallery centrality penalty — on the 3 reproduced models and the soup. "
            "Strengths are chosen on xpool_9k_s24 only and applied unchanged to the others. "
            "Any GPU (L4 fine), ~15–25 min. Results: Drive `results/final/score_correction_*`, `weight_drift`."),
        nbf.v4.new_code_cell(SETUP + r"""
R = f'{DRIVE_ROOT}/runs'
S = ['xpool_9k_s24', 'xpool_9k_s0', 'xpool_9k_s1']
OUT = f'{R}/final'
os.makedirs(OUT, exist_ok=True)
os.makedirs('/content/soups', exist_ok=True)
"""),
        nbf.v4.new_code_cell(CLONE),
        nbf.v4.new_code_cell(
            "# ==== 2. Rebuild the soups locally (weights only; notebook 07 already evaluated them) ====\n"
            "for which in ['last', 'best']:\n"
            "    local = f'/content/soups/soup3_{which}.pth'\n"
            "    if not os.path.exists(local):\n"
            "        cks = ' '.join(f'{R}/{r}/model_{which}.pth' for r in S)\n"
            "        !PYTHONPATH=src python analysis/model_soup.py --ckpts {cks} --out {local}\n"),
        nbf.v4.new_code_cell(
            "# ==== 3. ① Pooling-head drift from the identity initialisation ====\n"
            "cks = ' '.join([f'{r}_{w}={R}/{r}/model_{w}.pth' for r in S for w in ['last', 'best']]\n"
            "               + [f'soup3_last=/content/soups/soup3_last.pth'])\n"
            "!PYTHONPATH=src python analysis/weight_drift.py --ckpts {cks} --out_dir {OUT}/weight_drift | head -45\n"),
        nbf.v4.new_code_cell(
            "# ==== 4. ②③④ Score corrections, last checkpoints (main: no test-set selection) ====\n"
            "args = ' '.join(f'--model {r}={R}/{r}/dump_model_last/dump_original.pt,{R}/{r}/model_last.pth' for r in S)\n"
            "args += f' --model soup3_last={R}/soup/soup3_last/dump_original.pt,/content/soups/soup3_last.pth'\n"
            "!PYTHONPATH=src python analysis/score_correction.py {args} --select_on xpool_9k_s24 "
            "--title 'last checkpoints' --out_dir {OUT}/score_correction_last\n"),
        nbf.v4.new_code_cell(
            "# ==== 5. Same with best checkpoints (official protocol) ====\n"
            "args = ' '.join(f'--model {r}={R}/{r}/dump_model_best/dump_original.pt,{R}/{r}/model_best.pth' for r in S)\n"
            "args += f' --model soup3_best={R}/soup/soup3_best/dump_original.pt,/content/soups/soup3_best.pth'\n"
            "!PYTHONPATH=src python analysis/score_correction.py {args} --select_on xpool_9k_s24 "
            "--title 'best checkpoints' --out_dir {OUT}/score_correction_best | head -20\n"),
        nbf.v4.new_code_cell(
            "# ==== 6. Copy small results to Drive results/final/ ====\n"
            "import shutil\n"
            "for d in ['weight_drift', 'score_correction_last', 'score_correction_best']:\n"
            "    if os.path.exists(f'{OUT}/{d}'):\n"
            "        shutil.copytree(f'{OUT}/{d}', f'{DRIVE_ROOT}/results/final/{d}', dirs_exist_ok=True)\n"
            "!ls -R {DRIVE_ROOT}/results/final | head -40\n"),
    ]
    return nb


def main():
    import sys
    os.makedirs(OUT, exist_ok=True)
    allnb = [("00_go_no_go.ipynb", go_no_go), ("01_train_baseline.ipynb", train_baseline),
             ("02_analysis.ipynb", analysis), ("03_pooling_budget.ipynb", pooling_budget),
             ("04_final_screening.ipynb", final_screening), ("05_final_eval.ipynb", final_eval),
             ("06_ensemble_eval.ipynb", ensemble_eval),
             ("07_soup_eval.ipynb", soup_eval),
             ("08_score_correction.ipynb", score_correction_eval)]
    only = sys.argv[1:]  # optional: names of notebooks to (re)generate, e.g. 03_pooling_budget.ipynb
    for name, fn in allnb:
        if only and name not in only:
            continue
        nb = fn()
        nb.metadata["accelerator"] = "GPU"
        nb.metadata["colab"] = {"provenance": [], "gpuType": "A100", "machine_shape": "hm"}
        nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3"}
        nbf.write(nb, os.path.join(OUT, name))
        print("wrote", name)


if __name__ == "__main__":
    main()
