"""F1 (mixed) / F2 (adatemp) pooling variants: exactness against the official module, flag-off identity."""
import os
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn as nn

from tvr.xpool_bridge import ensure_xpool_on_path

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "analysis"))
ensure_xpool_on_path()
from modules.transformer import Transformer  # noqa: E402


def cfg(**kw):
    c = SimpleNamespace(embed_dim=512, num_mha_heads=1, transformer_dropout=0.3)
    c.__dict__.update(kw)
    return c


def perturbed_official(seed=0):
    torch.manual_seed(seed)
    t = Transformer(cfg()).eval()
    with torch.no_grad():
        for p in t.parameters():
            p.add_(0.05 * torch.randn_like(p))
    return t


def data(T=5, V=7, seed=1):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(T, 512, generator=g), torch.randn(V, 12, 512, generator=g)


def test_attend_and_adatemp_init_equal_official():
    from tvr.pooling_ext import AdaTempPool, MixedPool
    off = perturbed_official()
    text, video = data()
    ref = off(text, video)
    for cls in (MixedPool, AdaTempPool):
        m = cls(cfg()).eval()
        m.load_state_dict(off.state_dict(), strict=False)
        assert torch.allclose(m.attend(text, video), ref, atol=1e-5)
    m = AdaTempPool(cfg()).eval()
    m.load_state_dict(off.state_dict(), strict=False)
    assert torch.allclose(m.temperature(text), torch.ones(text.shape[0]))
    assert torch.allclose(m(text, video), ref, atol=1e-5)          # F2 starts exactly as X-Pool


def test_mixed_limits_and_upool():
    from tvr.pooling_ext import MixedPool
    import pooling_budget as pb
    off = perturbed_official()
    text, video = data()
    m = MixedPool(cfg()).eval()
    m.load_state_dict(off.state_dict(), strict=False)
    assert torch.allclose(m.uniform(video), pb.upool_embed(off, video), atol=1e-5)
    with torch.no_grad():
        m.gate_mlp[-1].bias.fill_(-50.0)                              # b -> 0 : X-Pool
    assert torch.allclose(m(text, video), off(text, video), atol=1e-5)
    with torch.no_grad():
        m.gate_mlp[-1].bias.fill_(50.0)                               # b -> 1 : U-Pool for every text
    out = m(text, video)
    assert torch.allclose(out, m.uniform(video)[:, None, :].expand_as(out), atol=1e-5)
    with torch.no_grad():
        m.gate_mlp[-1].bias.fill_(0.0)
    b = m.mix_weight(text)
    assert torch.allclose(b, torch.full_like(b, 0.5))                 # default init: half/half
    with torch.no_grad():                                             # in-place eval path == autograd path
        e = m(text, video)
    torch.set_grad_enabled(True)
    assert torch.allclose(e, m(text, video), atol=1e-6)


def test_aux_loss_only_in_training():
    from tvr.pooling_ext import AuxUPoolLoss, MixedPool
    ensure_xpool_on_path()
    from modules.loss import CLIPLoss
    m = MixedPool(cfg())
    text, video = data(T=4, V=4)
    ls = torch.tensor(np.log(100.0))
    loss = AuxUPoolLoss(CLIPLoss(), m, 0.5)
    from modules.metrics import sim_matrix_training
    m.train()
    sims = sim_matrix_training(text, m(text, video), "transformer")
    with_aux = loss(sims, ls)
    assert m._cache is None                                           # consumed
    base = CLIPLoss()(sims, ls)
    assert with_aux > base
    with_aux.backward()
    assert m.gate_mlp[-1].weight.grad is not None
    m.eval()
    with torch.no_grad():
        sims = sim_matrix_training(text, m(text, video), "transformer")
        assert torch.allclose(loss(sims, ls), CLIPLoss()(sims, ls))


class FakeModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.clip = nn.Linear(3, 3)
        self.pool_frames = Transformer(cfg())


def test_flag_off_is_untouched_and_param_groups():
    from tvr.pooling_ext import apply_pool_variant, param_groups
    c = cfg(pool_variant="xpool", clip_lr=1e-6, noclip_lr=3e-5)
    m = FakeModel()
    pool = m.pool_frames
    assert apply_pool_variant(m, c) is m and m.pool_frames is pool   # baseline: same object, no change
    g = param_groups(m, c)
    names = [n for n, _ in m.named_parameters()]
    assert len(g) == 2 and [id(p) for p in g[0]["params"]] == [id(p) for n, p in m.named_parameters() if "clip." in n]
    assert [id(p) for p in g[1]["params"]] == [id(p) for n, p in m.named_parameters() if "clip." not in n]
    for variant, key in [("mixed", "gate_mlp"), ("adatemp", "temp_mlp")]:
        m2 = FakeModel()
        before = {k: v.clone() for k, v in m2.pool_frames.state_dict().items()}
        apply_pool_variant(m2, cfg(pool_variant=variant))
        sd = m2.pool_frames.state_dict()
        assert all(torch.equal(sd[k], v) for k, v in before.items())  # X-Pool weights carried over
        g = param_groups(m2, cfg(clip_lr=1e-6, noclip_lr=3e-5, pool_extra_lr=3e-4))
        assert len(g) == 3 and g[2]["lr"] == 3e-4 and all(
            any(p is q for n, q in m2.named_parameters() if key in n) for p in g[2]["params"])


def test_headroom_mixing_formula_and_script(tmp_path):
    import headroom as hr
    import cost_tradeoff as ct
    import pooling_budget as pb
    import test_pooling_budget as tpb
    run, pool, text, frames, s_x = tpb.make_run(tmp_path)
    parts = hr.mixing_parts(pool, text, frames, chunk=7)
    assert torch.allclose(hr.mixed_sims(parts, 0.0), s_x, atol=1e-5)
    assert torch.allclose(hr.mixed_sims(parts, 1.0), pb.upool_sims(pool, text, frames), atol=1e-5)
    from tvr.pooling_ext import MixedPool
    m = MixedPool(cfg()).eval()
    m.load_state_dict(pool.state_dict(), strict=False)                # b = 0.5 for every text
    ref = ct.mean_pool_sims  # noqa: F841  (keep import used)
    out = torch.nn.functional.normalize(m(text, frames), dim=-1)      # [V, T, D]
    s_m = torch.einsum("td,vtd->tv", torch.nn.functional.normalize(text, dim=-1), out)
    assert torch.allclose(hr.mixed_sims(parts, 0.5), s_m, atol=1e-5)  # analysis formula == F1 forward
    import subprocess
    env = dict(os.environ, PYTHONPATH=os.path.join(ROOT, "src"))
    out_dir = tmp_path / "hr"
    run2 = tpb.make_run(tmp_path, "run_b", seed=1)[0]
    subprocess.check_call([sys.executable, os.path.join(ROOT, "analysis", "headroom.py"), "--runs", str(run), str(run2),
                           "--out_dir", str(out_dir), "--alpha_grid", "0", "1", "2"], env=env)
    import json
    S = json.load(open(out_dir / "summary.json"))
    c = S["control_oracle_across_seeds_xpool"]["R1"]
    assert c >= max(S["mix_fixed_b"][0]["R1"]["values"]) - 1e-9   # best-of-seeds >= each seed
    assert S["mix_oracle_b"]["R1"]["mean"] >= max(r["R1"]["mean"] for r in S["mix_fixed_b"])
    assert (out_dir / "headroom_report.md").exists() and (out_dir / "headroom.png").exists()


def test_proxy_summary(tmp_path):
    import json
    sys.path.insert(0, os.path.join(ROOT, "proxy"))
    import summarize_proxy as sp
    for cfg, r1s in [("xpool", [40.0, 41.0, 40.5]), ("mixed_a", [41.0, 41.8, 41.2]), ("mixed_b", [41.0, 40.5, 41.5])]:
        for s, r1 in enumerate(r1s):
            json.dump({"final": {"t2v": {"R1": r1, "R5": 70, "R10": 80, "MeanR": 15}}}, open(tmp_path / f"{cfg}__s{s}.json", "w"))
    S = sp.summarize(sp.load(str(tmp_path)), "xpool")
    assert S["mixed_a"]["passes_G2"] and not S["mixed_b"]["passes_G2"]
    assert abs(S["mixed_a"]["dR1_vs_ref"]["mean"] - (1.0 + 0.8 + 0.7) / 3) < 1e-9
    assert "mixed_a" in sp.to_md(S, "xpool")


def test_proxy_logit_scale_is_log():
    sys.path.insert(0, os.path.join(ROOT, "proxy"))
    import math
    import proxy_train as pt
    assert abs(math.exp(pt.log_logit_scale(math.log(100.0))) - 100.0) < 1e-6   # stored HF value (log)
    assert abs(math.exp(pt.log_logit_scale(100.0)) - 100.0) < 1e-6             # already exponentiated
    assert abs(math.exp(pt.log_logit_scale(None)) - 100.0) < 1e-6
