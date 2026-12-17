"""End-to-end smoke test on CPU with a tiny randomly initialised CLIP and synthetic data.

Checks that train (benchmark + full mini-run with evals/checkpointing/resume) and the
official-protocol evaluation run without errors on the current software stack, and that
checkpoints with legacy transformers-4.6 buffers load.
"""
import json
import os
import sys

import pandas as pd
import pytest
import torch


def tiny_clip():
    from transformers import CLIPConfig, CLIPModel
    cfg = CLIPConfig(
        projection_dim=512,
        text_config={"hidden_size": 64, "intermediate_size": 128, "num_hidden_layers": 2,
                     "num_attention_heads": 2, "max_position_embeddings": 77},
        vision_config={"hidden_size": 64, "intermediate_size": 128, "num_hidden_layers": 2,
                       "num_attention_heads": 2, "image_size": 224, "patch_size": 32},
    )
    return CLIPModel(cfg)


class FakeTokenizer:
    """Mimics the HF CLIP tokenizer call signature; EOS gets the largest id (pooled position)."""

    def __call__(self, texts, return_tensors="pt", padding=True, truncation=True):
        ids = [[49406] + [1 + (hash(w) % 49000) for w in t.split()][:20] + [49407] for t in texts]
        L = max(len(x) for x in ids)
        input_ids = torch.zeros(len(ids), L, dtype=torch.long)
        mask = torch.zeros(len(ids), L, dtype=torch.long)
        for i, x in enumerate(ids):
            input_ids[i, :len(x)] = torch.tensor(x)
            mask[i, :len(x)] = 1
        return {"input_ids": input_ids, "attention_mask": mask}


@pytest.fixture()
def tiny_world(synth_videos, tmp_path, monkeypatch):
    videos_dir, specs = synth_videos
    data_dir = tmp_path / "ann"
    data_dir.mkdir()
    vids = sorted(specs)
    sentences = []
    for v in vids:
        for j in range(3):
            sentences.append({"caption": f"a synthetic clip {v} number {j}", "video_id": v, "sen_id": len(sentences)})
    db = {"info": {}, "videos": [{"video_id": v, "category": i % 3, "split": "train"} for i, v in enumerate(vids)],
          "sentences": sentences}
    json.dump(db, open(data_dir / "MSRVTT_data.json", "w"))
    pd.DataFrame({"video_id": vids[:4]}).to_csv(data_dir / "MSRVTT_train.9k.csv", index=False)
    test = vids[4:]
    pd.DataFrame({"key": [f"ret{i}" for i in range(len(test))], "vid_key": test, "video_id": test,
                  "sentence": [f"a synthetic clip {v} number 0" for v in test]}).to_csv(
        data_dir / "MSRVTT_JSFUSION_test.csv", index=False)

    from tvr import frame_cache
    cache = tmp_path / "cache"
    frame_cache.build(videos_dir, str(cache), workers=2)

    # official _valid_epoch_step hard-codes .cuda(); make it a no-op on CPU-only test machines
    if not torch.cuda.is_available():
        monkeypatch.setattr(torch.nn.Module, "cuda", lambda self, *a, **k: self)
    import transformers
    monkeypatch.setattr(transformers.CLIPModel, "from_pretrained", staticmethod(lambda *a, **k: tiny_clip()))
    import tvr.compat as compat
    monkeypatch.setattr(compat, "build_tokenizer", lambda hf=True: FakeTokenizer())
    import tvr.train as train_mod
    import tvr.evaluate as eval_mod
    monkeypatch.setattr(train_mod, "build_tokenizer", lambda hf=True: FakeTokenizer())
    monkeypatch.setattr(eval_mod, "build_tokenizer", lambda hf=True: FakeTokenizer())
    common = ["--huggingface", "--dataset_name", "MSRVTT", "--msrvtt_train_file", "9k",
              "--data_dir", str(data_dir), "--cache_dir", str(cache), "--batch_size", "2",
              "--num_workers", "0", "--no_tensorboard", "--output_dir", str(tmp_path / "runs"),
              "--tb_log_dir", str(tmp_path / "tb")]
    return {"common": common, "tmp": tmp_path, "train": train_mod, "eval": eval_mod}


def _run(mod, argv, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["x"] + argv)
    mod.main()


def test_benchmark_mode(tiny_world, monkeypatch):
    w = tiny_world
    _run(w["train"], w["common"] + ["--exp_name", "bench", "--max_steps", "3", "--evals_per_epoch", "0"], monkeypatch)
    meta = json.load(open(w["tmp"] / "runs" / "bench" / "run_meta.json"))
    assert "benchmark" in meta and meta["benchmark"]["steps_measured"] >= 1
    assert meta["n_train_pairs"] == 12 and meta["steps_per_epoch"] == 6


def test_full_mini_run_eval_and_resume(tiny_world, monkeypatch):
    w = tiny_world
    _run(w["train"], w["common"] + ["--exp_name", "mini", "--num_epochs", "2", "--evals_per_epoch", "2"], monkeypatch)
    run = w["tmp"] / "runs" / "mini"
    for f in ["model_best.pth", "model_last.pth", "resume_state.pth", "eval_history.jsonl", "run_meta.json"]:
        assert (run / f).exists(), f
    hist = [json.loads(line) for line in open(run / "eval_history.jsonl")]
    assert sum(1 for h in hist if "R1" in h) == 4  # 2 epochs x 2 evals

    # evaluate best checkpoint with dumps and a temporal probe
    dump = w["tmp"] / "dump"
    for order in ["original", "shuffled"]:
        _run(w["eval"], w["common"] + ["--exp_name", "mini_eval", "--ckpt", str(run / "model_best.pth"),
                                       "--dump_dir", str(dump), "--frame_order", order], monkeypatch)
        res = json.load(open(dump / f"eval_{order}.json"))
        assert 0 <= res["t2v"]["R1"] <= 100
    d = torch.load(dump / "dump_original.pt", weights_only=False)
    assert d["sims"].shape == (2, 2) and len(d["texts"]) == 2

    # analysis tools run on the dumps
    import subprocess
    env = dict(os.environ, PYTHONPATH=os.path.join(os.path.dirname(__file__), "..", "src"))
    data_dir = [w["common"][i + 1] for i, x in enumerate(w["common"]) if x == "--data_dir"][0]
    cache_dir = [w["common"][i + 1] for i, x in enumerate(w["common"]) if x == "--cache_dir"][0]
    root = os.path.join(os.path.dirname(__file__), "..")
    subprocess.check_call([sys.executable, os.path.join(root, "analysis", "analyze_dump.py"), "--dump_dir", str(dump),
                           "--data_dir", data_dir, "--out_dir", str(w["tmp"] / "ana")], env=env)
    rep = json.load(open(w["tmp"] / "ana" / "analysis.json"))
    assert "frame_order_probes" in rep and "shuffled" in rep["frame_order_probes"]
    subprocess.check_call([sys.executable, os.path.join(root, "analysis", "failure_gallery.py"),
                           "--dump", str(dump / "dump_original.pt"), "--ckpt", str(run / "model_best.pth"),
                           "--cache_dir", cache_dir, "--out_dir", str(w["tmp"] / "gal"), "--n", "2",
                           "--select", "random"], env=env)

    # legacy transformers-4.6.1 buffers are tolerated, anything else is not
    from tvr.compat import load_xpool_state_dict
    from tvr.xpool_bridge import ensure_xpool_on_path
    ensure_xpool_on_path()
    from types import SimpleNamespace
    from model.clip_transformer import CLIPTransformer
    cfg = SimpleNamespace(huggingface=True, embed_dim=512, num_mha_heads=1, transformer_dropout=0.3,
                          input_res=224, num_frames=12)
    m = CLIPTransformer(cfg)
    sd = dict(torch.load(run / "model_best.pth", weights_only=False)["state_dict"])
    sd["clip.text_model.embeddings.position_ids"] = torch.arange(77)[None]
    sd["clip.vision_model.embeddings.position_ids"] = torch.arange(50)[None]
    info = load_xpool_state_dict(m, {"state_dict": sd}, verbose=False)
    assert len(info["dropped_legacy_keys"]) == 2
    sd["clip.some_unexpected"] = torch.zeros(1)
    with pytest.raises(RuntimeError):
        load_xpool_state_dict(m, {"state_dict": sd}, verbose=False)

    # resume from end of epoch 1 state file (written after epoch 2 here; just check it loads)
    meta1 = json.load(open(run / "run_meta.json"))
    assert meta1["n_sessions"] == 1 and all(h["session"] == 0 for h in hist if "R1" in h)
    _run(w["train"], w["common"] + ["--exp_name", "mini", "--num_epochs", "2", "--evals_per_epoch", "2",
                                    "--resume_state", str(run / "resume_state.pth")], monkeypatch)
    # session bookkeeping survives the resume (total time = all sessions, not only the last one)
    meta2 = json.load(open(run / "run_meta.json"))
    assert meta2["n_sessions"] == 2 and meta2["sessions"][0] == meta1["sessions"][0]
    assert meta2["sessions"][1]["resumed"] is True
    assert meta2["total_wall_hours"] >= meta1["total_wall_hours"]
    assert meta2["started_at"] == meta1["started_at"] and "best_checkpoint" in meta2


def test_runlog_upgrades_legacy_meta(tmp_path):
    """run_meta.json written before session tracking (seed 24 run) is kept as session 0."""
    from types import SimpleNamespace
    from tvr.runlog import RunLogger
    legacy = {"started_at": "2026-11-13 02:09:53", "finished_at": "2026-11-13 03:23:09", "total_wall_hours": 1.221,
              "train_seconds": 4356.1, "env": {"gpu_name": "NVIDIA A100-SXM4-80GB"}, "best_checkpoint": {"epoch": 5}}
    json.dump(legacy, open(tmp_path / "run_meta.json", "w"))
    rl = RunLogger(str(tmp_path), SimpleNamespace(exp_name="x", resume_state="r.pth"))
    meta = json.load(open(tmp_path / "run_meta.json"))
    assert meta["n_sessions"] == 2 and meta["sessions"][0]["wall_hours"] == 1.221
    assert meta["sessions"][0]["gpu_name"] == "NVIDIA A100-SXM4-80GB" and meta["best_checkpoint"] == {"epoch": 5}
    rl.log_eval({"R1": 1.0})
    assert json.loads(open(tmp_path / "eval_history.jsonl").readline())["session"] == 1


def test_proxy_extract_and_train(tiny_world, monkeypatch, tmp_path):
    """Feature extraction (zero-shot tiny CLIP) + proxy head training for every registered head."""
    w = tiny_world
    root = os.path.join(os.path.dirname(__file__), "..")
    sys.path.insert(0, os.path.join(root, "proxy"))
    import extract_features as ef
    import proxy_train as pt
    monkeypatch.setattr(ef, "build_tokenizer", lambda hf=True: FakeTokenizer())
    data_dir = [w["common"][i + 1] for i, x in enumerate(w["common"]) if x == "--data_dir"][0]
    cache_dir = [w["common"][i + 1] for i, x in enumerate(w["common"]) if x == "--cache_dir"][0]
    feats = tmp_path / "feats.pt"
    _run(ef, ["--cache_dir", cache_dir, "--data_dir", data_dir, "--out", str(feats), "--bs_videos", "4"], monkeypatch)
    f = torch.load(feats, weights_only=False)
    assert f["vid_feats"].shape == (6, 12, 512) and f["test_feats"].shape[0] == 2
    for head in sorted(pt.HEADS):
        out = tmp_path / f"{head}.json"
        _run(pt, ["--feats", str(feats), "--head", head, "--epochs", "1", "--bs", "4", "--data_dir", data_dir,
                  "--out", str(out)], monkeypatch)
        r = json.load(open(out))
        assert 0 <= r["final"]["t2v"]["R1"] <= 100


def test_bookkeeping_survives_transient_drive_errors(tmp_path):
    """A momentary FileNotFoundError on Drive must not stop training (seed 24, session 1)."""
    from types import SimpleNamespace
    from tvr.runlog import RunLogger, retry_io
    calls = {"n": 0}

    def flaky():
        calls["n"] += 1
        if calls["n"] < 3:
            raise FileNotFoundError("drive hiccup")
        return "ok"
    assert retry_io(flaky, "flaky", wait=0) == "ok" and calls["n"] == 3
    with pytest.raises(FileNotFoundError):
        retry_io(lambda: open(tmp_path / "missing" / "x"), "fatal", tries=2, wait=0)

    rl = RunLogger(str(tmp_path / "run"), SimpleNamespace(exp_name="x"))
    good = rl.hist_path
    rl.hist_path = str(tmp_path / "gone" / "eval_history.jsonl")  # directory vanished for a moment
    import tvr.runlog as runlog
    orig, runlog.time.sleep = runlog.time.sleep, (lambda s: None)
    try:
        rl.log_eval({"R1": 1.0})  # must not raise
    finally:
        runlog.time.sleep = orig
    rl.hist_path = good
    rl.log_eval({"R1": 2.0})  # the missed line is written now, in order
    lines = [json.loads(x) for x in open(good)]
    assert [x["R1"] for x in lines] == [1.0, 2.0]


def test_mini_run_with_pool_variants(tiny_world, monkeypatch):
    """F1/F2 train and evaluate through the same wrapper (flags only)."""
    w = tiny_world
    for variant, extra in [("mixed", ["--upool_aux_weight", "0.5", "--pool_extra_lr", "1e-4"]), ("adatemp", [])]:
        name = f"mini_{variant}"
        _run(w["train"], w["common"] + ["--exp_name", name, "--num_epochs", "1", "--evals_per_epoch", "1",
                                        "--pool_variant", variant] + extra, monkeypatch)
        run = w["tmp"] / "runs" / name
        sd = torch.load(run / "model_best.pth", weights_only=False)["state_dict"]
        key = "gate_mlp" if variant == "mixed" else "temp_mlp"
        assert any(key in k for k in sd)
        dump = w["tmp"] / f"dump_{variant}"
        _run(w["eval"], w["common"] + ["--exp_name", name + "_eval", "--ckpt", str(run / "model_best.pth"),
                                       "--dump_dir", str(dump), "--pool_variant", variant], monkeypatch)
        assert 0 <= json.load(open(dump / "eval_original.json"))["t2v"]["R1"] <= 100


def test_mini_run_ablations_and_hardneg(tiny_world, monkeypatch):
    """A1/A2 gate modes and H (hard negatives) train, log their stats and evaluate through flags only."""
    w = tiny_world
    runs = {
        "a1_none": ["--pool_variant", "mixed", "--gate_mode", "none", "--upool_aux_weight", "0.5"],
        "a2_scalar": ["--pool_variant", "mixed", "--gate_mode", "scalar", "--upool_aux_weight", "0.5"],
        "h_xpool": ["--hardneg_k", "1", "--hardneg_pool", "2", "--hardneg_start", "0", "--hardneg_min_bank", "1",
                    "--hardneg_refresh", "1"],
        "h_mixed": ["--pool_variant", "mixed", "--upool_aux_weight", "0.5", "--hardneg_k", "1",
                    "--hardneg_pool", "2", "--hardneg_start", "0", "--hardneg_min_bank", "1"],
    }
    for name, extra in runs.items():
        _run(w["train"], w["common"] + ["--exp_name", name, "--num_epochs", "2", "--evals_per_epoch", "1"] + extra,
             monkeypatch)
        run = w["tmp"] / "runs" / name
        hist = [json.loads(line) for line in open(run / "eval_history.jsonl")]
        evals = [h for h in hist if "R1" in h]
        if name == "a2_scalar":
            assert "gate_b_mean" in evals[-1] and evals[-1]["gate_b_std"] == 0.0     # one b for all queries
        if name.startswith("h_"):
            assert evals[-1]["hn_steps"] > 0 and evals[-1]["hn_bank"] == 4
        sd = torch.load(run / "model_best.pth", weights_only=False)["state_dict"]
        if name == "h_xpool":  # H keeps the official parameter names -> old analysis tools load it
            ensure = [k for k in sd if k.startswith("pool_frames.")]
            assert not any(x in k for k in ensure for x in ("gate", "temp"))
        dump = w["tmp"] / f"dump_{name}"
        _run(w["eval"], w["common"] + ["--exp_name", name + "_eval", "--ckpt", str(run / "model_best.pth"),
                                       "--dump_dir", str(dump)] + extra, monkeypatch)
        assert 0 <= json.load(open(dump / "eval_original.json"))["t2v"]["R1"] <= 100


def test_gate_analysis_and_final_compare(tiny_world, monkeypatch, tmp_path):
    """Final analysis tools run on a trained F1 mini-run and on result folders."""
    import shutil
    import subprocess
    w = tiny_world
    extra = ["--pool_variant", "mixed", "--upool_aux_weight", "0.5"]
    _run(w["train"], w["common"] + ["--exp_name", "f1_s24", "--num_epochs", "1", "--evals_per_epoch", "1"] + extra,
         monkeypatch)
    run = w["tmp"] / "runs" / "f1_s24"
    _run(w["eval"], w["common"] + ["--exp_name", "f1_eval", "--ckpt", str(run / "model_best.pth"),
                                   "--dump_dir", str(run / "dump_model_best")] + extra, monkeypatch)
    root = os.path.join(os.path.dirname(__file__), "..")
    env = dict(os.environ, PYTHONPATH=os.path.join(root, "src"))
    data_dir = [w["common"][i + 1] for i, x in enumerate(w["common"]) if x == "--data_dir"][0]
    subprocess.check_call([sys.executable, os.path.join(root, "analysis", "gate_analysis.py"), "--run", str(run),
                           "--out_dir", str(tmp_path / "gate"), "--data_dir", data_dir, "--fixed_P", "1", "2",
                           "--n_examples", "2"], env=env)
    R = json.load(open(tmp_path / "gate" / "gate_analysis.json"))
    assert R["sanity_mix_vs_dump_max_abs_diff"] < 1e-4 and set(R["paths"]) >= {"learned mix", "z_x only (b=0)"}

    # final_compare on fake result folders (baseline 2 seeds, method 2 seeds + 1 missing)
    res = tmp_path / "results"
    def fake(name, seed, r1):
        d = res / name
        d.mkdir(parents=True)
        e = {"t2v": {"R1": r1, "R5": 70.0, "R10": 80.0, "MedR": 2.0, "MeanR": 14.0},
             "v2t": {"R1": r1 - 1, "R5": 70.0, "R10": 80.0, "MedR": 2.0, "MeanR": 14.0}}
        json.dump(e, open(d / "eval_original.json", "w"))
        json.dump(e, open(d / "eval_last_original.json", "w"))
        json.dump({"config": {"seed": seed}, "env": {"gpu_name": "A100"}, "total_wall_hours": 6.0}, open(d / "run_meta.json", "w"))
    for s, r1 in [(24, 46.0), (0, 46.4)]:
        fake(f"xpool_9k_s{s}", s, r1)
        fake(f"m_s{s}", s, r1 + 1.0)
    out = tmp_path / "cmp"
    subprocess.check_call([sys.executable, os.path.join(root, "analysis", "final_compare.py"), "--root", str(res),
                           "--baseline", "xpool_9k_s24", "xpool_9k_s0", "--method", "M=m_s24,m_s0,m_s1",
                           "--out", str(out)], env=env)
    C = json.load(open(str(out) + ".json"))
    p = C["methods"]["M"]["paired"]["best_t2v"]["R1"]
    assert abs(p["mean"] - 1.0) < 1e-9 and p["n"] == 2


def test_resume_refuses_different_method(tiny_world, monkeypatch):
    """A run folder started as plain X-Pool must not be resumed with F1 flags (12/14 incident)."""
    w = tiny_world
    base = w["common"] + ["--exp_name", "wrong_s24", "--num_epochs", "1", "--evals_per_epoch", "1"]
    _run(w["train"], base, monkeypatch)
    run = w["tmp"] / "runs" / "wrong_s24"
    state = [str(p) for p in run.glob("resume_state*.pth")] or [str(run / "model_last.pth")]
    with pytest.raises(SystemExit, match="different settings"):
        _run(w["train"], base + ["--resume_state", state[0], "--pool_variant", "mixed"], monkeypatch)


def test_ensemble_rerank_on_mini_runs(tiny_world, monkeypatch, tmp_path):
    """analysis/ensemble_rerank.py runs on two trained baseline mini-runs (best and last checkpoints)."""
    import subprocess
    w = tiny_world
    runs = []
    for seed in (24, 0):
        name = f"base_s{seed}"
        _run(w["train"], w["common"] + ["--exp_name", name, "--seed", str(seed), "--num_epochs", "1",
                                        "--evals_per_epoch", "1"], monkeypatch)
        run = w["tmp"] / "runs" / name
        for ck in ("best", "last"):
            _run(w["eval"], w["common"] + ["--exp_name", f"{name}_{ck}", "--ckpt", str(run / f"model_{ck}.pth"),
                                           "--dump_dir", str(run / f"dump_model_{ck}")], monkeypatch)
        runs.append(str(run))
    root = os.path.join(os.path.dirname(__file__), "..")
    env = dict(os.environ, PYTHONPATH=os.path.join(root, "src"))
    for ck in ("best", "last"):
        out = tmp_path / ck
        subprocess.check_call([sys.executable, os.path.join(root, "analysis", "ensemble_rerank.py"), "--runs", *runs,
                               "--ckpt", ck, "--P", "1", "2", "--P_main", "2", "--out_dir", str(out)], env=env)
        R = json.load(open(out / "ensemble_rerank.json"))
        singles = [x for x in R["rows"] if x["method"] == "X-Pool (single model, full)"]
        for x in singles:  # must reproduce the official evaluation of each model
            ev = json.load(open(os.path.join(w["tmp"], "runs", x["models"][0], f"dump_model_{ck}", "eval_original.json")))
            assert abs(x["R1"] - ev["t2v"]["R1"]) < 1e-6
        full2 = [x for x in R["rows"] if x["method"] == "ensemble of 2 (full)"][0]
        ts2 = [x for x in R["rows"] if x["method"] == "two-stage + ensemble of 2" and x["P"] == 2
               and x["first_stage"].startswith("mean")][0]
        assert ts2["R1"] == full2["R1"]        # P >= gallery size (2) -> identical to the full ensemble
        assert len(R["bootstrap"]) == 2


def test_finetune_from_trained_run(tiny_world, monkeypatch):
    """F1-FT: --init_from_run loads the same-seed run (all weights; only the gate is new)."""
    w = tiny_world
    base = w["common"] + ["--num_epochs", "1", "--evals_per_epoch", "1"]
    _run(w["train"], base + ["--exp_name", "pre_s24"], monkeypatch)
    for name, extra, n_new in [("ftmix_s24", ["--pool_variant", "mixed", "--gate_init_bias", "-2"], 6),
                               ("ftctrl_s24", [], 0)]:
        _run(w["train"], base + ["--exp_name", name, "--init_from_run", "pre"] + extra, monkeypatch)
        meta = json.load(open(w["tmp"] / "runs" / name / "run_meta.json"))
        assert meta["init_checkpoint"].endswith("pre_s24/model_last.pth") and meta["init_new_params"] == n_new
    with pytest.raises(SystemExit, match="not found"):
        _run(w["train"], base + ["--exp_name", "ftbad_s24", "--init_from_run", "nope"], monkeypatch)


def test_model_soup(tiny_world, monkeypatch, tmp_path):
    """Soup of one checkpoint with itself == that checkpoint; soup of two runs evaluates through tvr.evaluate."""
    import subprocess
    w = tiny_world
    runs = []
    for seed in (24, 0):
        name = f"soupbase_s{seed}"
        _run(w["train"], w["common"] + ["--exp_name", name, "--seed", str(seed), "--num_epochs", "1",
                                        "--evals_per_epoch", "1"], monkeypatch)
        runs.append(w["tmp"] / "runs" / name / "model_last.pth")
    root = os.path.join(os.path.dirname(__file__), "..")
    env = dict(os.environ, PYTHONPATH=os.path.join(root, "src"))
    script = os.path.join(root, "analysis", "model_soup.py")
    same = tmp_path / "same.pth"
    subprocess.check_call([sys.executable, script, "--ckpts", str(runs[0]), str(runs[0]), "--out", str(same)], env=env)
    a = torch.load(runs[0], weights_only=False)["state_dict"]
    b = torch.load(same, weights_only=False)["state_dict"]
    assert all(torch.allclose(a[k].float(), b[k].float(), atol=1e-6) for k in a)
    two = tmp_path / "two.pth"
    subprocess.check_call([sys.executable, script, "--ckpts", *map(str, runs), "--out", str(two)], env=env)
    c = torch.load(two, weights_only=False)["state_dict"]
    a2 = torch.load(runs[1], weights_only=False)["state_dict"]
    k = next(k for k in c if torch.is_floating_point(c[k]) and not torch.equal(a[k], a2[k]))
    assert torch.allclose(c[k], (a[k] + a2[k]) / 2, atol=1e-6)
    _run(w["eval"], w["common"] + ["--exp_name", "soup_eval", "--ckpt", str(two), "--dump_dir", str(tmp_path / "d")],
         monkeypatch)
    assert 0 <= json.load(open(tmp_path / "d" / "eval_original.json"))["t2v"]["R1"] <= 100


def test_weight_drift_and_score_correction(tiny_world, monkeypatch, tmp_path):
    """Notebook 08 tools run on mini-runs; value 0 reproduces the official scores; untrained head = identity."""
    import subprocess
    w = tiny_world
    models = []
    for seed in (24, 0):
        name = f"sc_s{seed}"
        _run(w["train"], w["common"] + ["--exp_name", name, "--seed", str(seed), "--num_epochs", "1",
                                        "--evals_per_epoch", "1"], monkeypatch)
        run = w["tmp"] / "runs" / name
        _run(w["eval"], w["common"] + ["--exp_name", name + "_e", "--ckpt", str(run / "model_last.pth"),
                                       "--dump_dir", str(run / "dump_model_last")], monkeypatch)
        models.append((name, run))
    root = os.path.join(os.path.dirname(__file__), "..")
    env = dict(os.environ, PYTHONPATH=os.path.join(root, "src"))
    subprocess.check_call([sys.executable, os.path.join(root, "analysis", "weight_drift.py"), "--ckpts",
                           *[f"{n}={r / 'model_last.pth'}" for n, r in models], "--out_dir", str(tmp_path / "wd")], env=env)
    WD = json.load(open(tmp_path / "wd" / "weight_drift.json"))
    assert WD["untrained (identity init)"]["linear_proj"]["rel_dev_from_I"] == 0.0
    assert WD["sc_s24"]["cross_attn.q_proj"]["rel_dev_from_I"] >= 0.0
    args = sum([["--model", f"{n}={r / 'dump_model_last' / 'dump_original.pt'},{r / 'model_last.pth'}"] for n, r in models], [])
    subprocess.check_call([sys.executable, os.path.join(root, "analysis", "score_correction.py"), *args,
                           "--select_on", "sc_s24", "--out_dir", str(tmp_path / "sc")], env=env)
    R = json.load(open(tmp_path / "sc" / "score_correction.json"))
    assert all(e < 1e-4 for e in R["recompute_err"].values())
    for n, r in models:
        ev = json.load(open(r / "dump_model_last" / "eval_original.json"))["t2v"]["R1"]
        for method in ("pmi", "center", "central"):
            assert abs(R["grid"][method][n][0]["R1"] - ev) < 1e-6      # strength 0 == official evaluation
    assert set(R["selected"]) == {"pmi", "center", "central"}


def test_weight_ema(tiny_world, monkeypatch):
    """D1: --ema_decay saves model_ema.pth (a weight average != last weights), keeps it in resume_state, evaluates."""
    w = tiny_world
    args = w["common"] + ["--exp_name", "ema_s24", "--num_epochs", "2", "--evals_per_epoch", "1",
                          "--ema_decay", "0.5", "--ema_start", "0"]
    _run(w["train"], args, monkeypatch)
    run = w["tmp"] / "runs" / "ema_s24"
    ema = torch.load(run / "model_ema.pth", weights_only=False)
    last = torch.load(run / "model_last.pth", weights_only=False)["state_dict"]
    assert ema["ema_updates"] > 0 and set(ema["state_dict"]) == set(last)
    assert any(not torch.equal(ema["state_dict"][k], last[k]) for k in last if last[k].dtype.is_floating_point)
    assert torch.load(run / "resume_state.pth", weights_only=False)["ema"]["num_updates"] == ema["ema_updates"]
    meta = json.load(open(run / "run_meta.json"))
    assert meta["ema"] == {"decay": 0.5, "start_step": 0}
    _run(w["eval"], w["common"] + ["--exp_name", "ema_eval", "--ckpt", str(run / "model_ema.pth"),
                                   "--dump_dir", str(run / "dump_model_ema")], monkeypatch)
    assert 0 <= json.load(open(run / "dump_model_ema" / "eval_original.json"))["t2v"]["R1"] <= 100
