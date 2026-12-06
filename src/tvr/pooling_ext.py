"""Final-report pooling variants, behind the --pool_variant flag (default 'xpool' = official, untouched).

F1 'mixed'   query-wise mixed pooling (main method).
    One shared X-Pool module produces two video representations:
      z_x(v|t) : official text-conditioned attention          (query-dependent)
      z_u(v)   : the same layers with uniform frame weights   (query-agnostic, "U-Pool", pre-computable)
    and mixes them per query:  z(v|t) = (1 - b(t)) * z_x(v|t) + b(t) * z_u(v),  b(t) = sigmoid(MLP(t)).
    Optional auxiliary loss lambda * InfoNCE(t, z_u) keeps z_u a usable first-stage index.
    Motivation (Intermediate, experiments/results/pooling_budget/): attention adds ~70% of X-Pool's gain
    but hurts some queries (37/1000 broken), fixed-ratio score fusion failed -> the ratio must depend on t.

F2 'adatemp' query-adaptive attention temperature (backup method, idea adapted from TCMA arXiv 2510.10180).
    attention logits * a(t),  a(t) = exp(MLP(t)), last layer zero-initialised -> a = 1 at init.

Both reuse third_party/xpool/modules/transformer.Transformer (not modified) and keep its parameter names,
so the X-Pool part loads/behaves exactly like the baseline. New parameters live in `gate_mlp` / `temp_mlp`
(names without 'linear'/'proj', so the official identity initialisation does not touch them).
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from tvr.xpool_bridge import ensure_xpool_on_path

ensure_xpool_on_path()
from modules.transformer import Transformer  # noqa: E402  (official)

VARIANTS = ("xpool", "mixed", "adatemp")
EXTRA_PARAM_KEYS = ("gate_mlp", "temp_mlp")


def _mlp(d, hidden):
    return nn.Sequential(nn.LayerNorm(d), nn.Linear(d, hidden), nn.GELU(), nn.Linear(hidden, 1))


class _Shared(Transformer):
    """Official Transformer + helpers that expose the two halves of its forward pass."""

    def _kv(self, video):  # video [V, F, D] (after layer_norm1) -> k, v [V, H, F, hd]
        ca = self.cross_attn
        V, Fn, _ = video.shape
        k = ca.k_proj(video).reshape(V, Fn, ca.num_heads, ca.head_dim).permute(0, 2, 1, 3)
        v = ca.v_proj(video).reshape(V, Fn, ca.num_heads, ca.head_dim).permute(0, 2, 1, 3)
        return k, v

    def _head(self, att):  # attention output before out_proj [..., D] -> pooled [..., D] (official order)
        attn_out = self.layer_norm2(self.cross_attn.out_proj(att))
        return self.layer_norm3(attn_out + self.dropout(self.linear_proj(attn_out)))

    def attend(self, text, video, scale=None):
        """Official text-conditioned pooling with optional per-text logit scale [T]. -> [V, T, D]"""
        ca = self.cross_attn
        t = self.layer_norm1(text)
        vn = self.layer_norm1(video)
        q = ca.q_proj(t).reshape(t.shape[0], ca.num_heads, ca.head_dim)       # [T, H, hd]
        k, v = self._kv(vn)                                                   # [V, H, F, hd]
        logits = torch.einsum("thd,vhfd->vhft", q, k) / math.sqrt(ca.head_dim)
        if scale is not None:
            logits = logits * scale[None, None, None, :]
        w = F.softmax(logits, dim=2)                                          # over frames
        att = torch.einsum("vhft,vhfd->vthd", w, v).reshape(video.shape[0], t.shape[0], self.embed_dim)
        return self._head(att)

    def uniform(self, video):
        """U-Pool: same layers, uniform frame weights -> query-agnostic [V, D]."""
        _, v = self._kv(self.layer_norm1(video))
        return self._head(v.mean(2).reshape(video.shape[0], self.embed_dim))


class MixedPool(_Shared):
    def __init__(self, config):
        super().__init__(config)
        self.gate_mlp = _mlp(self.embed_dim, getattr(config, "gate_hidden", 128))
        nn.init.zeros_(self.gate_mlp[-1].weight)
        nn.init.constant_(self.gate_mlp[-1].bias, getattr(config, "gate_init_bias", 0.0))
        self._cache = None  # (text, z_u) of the last training forward, for the auxiliary loss

    def mix_weight(self, text):  # b(t) in (0, 1): weight of the query-agnostic path
        return torch.sigmoid(self.gate_mlp(text)).squeeze(-1)

    def forward(self, text_embeds, video_embeds):
        z_x = self.attend(text_embeds, video_embeds)                 # [V, T, D]
        z_u = self.uniform(video_embeds)                             # [V, D]
        b = self.mix_weight(text_embeds)                             # [T]
        self._cache = (text_embeds, z_u) if self.training else None
        if not torch.is_grad_enabled():  # evaluation over all pairs: avoid extra [V, T, D] copies
            return z_x.mul_((1 - b)[None, :, None]).add_(b[None, :, None] * z_u[:, None, :])
        return (1 - b)[None, :, None] * z_x + b[None, :, None] * z_u[:, None, :]


class AdaTempPool(_Shared):
    def __init__(self, config):
        super().__init__(config)
        self.temp_mlp = _mlp(self.embed_dim, getattr(config, "gate_hidden", 128))
        nn.init.zeros_(self.temp_mlp[-1].weight)
        nn.init.zeros_(self.temp_mlp[-1].bias)                       # a(t) = 1 -> official X-Pool at init

    def temperature(self, text):
        return torch.exp(self.temp_mlp(text).squeeze(-1).clamp(-3.0, 3.0))

    def forward(self, text_embeds, video_embeds):
        return self.attend(text_embeds, video_embeds, scale=self.temperature(text_embeds))


class AuxUPoolLoss(nn.Module):
    """base_loss(sims) + weight * base_loss(sims of text vs U-Pool) during training of MixedPool."""

    def __init__(self, base, pool, weight):
        super().__init__()
        self.base, self.pool, self.weight = base, pool, weight

    def forward(self, sims, logit_scale):
        loss = self.base(sims, logit_scale)
        cache = getattr(self.pool, "_cache", None)
        if self.weight > 0 and self.pool.training and cache is not None:
            t, z_u = cache
            s_u = F.normalize(t, dim=-1) @ F.normalize(z_u, dim=-1).t()
            loss = loss + self.weight * self.base(s_u, logit_scale)
            self.pool._cache = None
        return loss


def apply_pool_variant(model, config):
    """Swap model.pool_frames according to config.pool_variant. 'xpool' leaves the model untouched."""
    variant = getattr(config, "pool_variant", "xpool")
    if variant == "xpool":
        return model
    cls = {"mixed": MixedPool, "adatemp": AdaTempPool}[variant]
    old = model.pool_frames
    new = cls(config).to(next(old.parameters()).device)
    missing, unexpected = new.load_state_dict(old.state_dict(), strict=False)  # identical X-Pool init
    assert not unexpected and all(k.split(".")[0] in EXTRA_PARAM_KEYS for k in missing), (missing, unexpected)
    model.pool_frames = new
    return model


def wrap_loss(loss, model, config):
    if getattr(config, "pool_variant", "xpool") == "mixed" and getattr(config, "upool_aux_weight", 0.0) > 0:
        return AuxUPoolLoss(loss, model.pool_frames, config.upool_aux_weight)
    return loss


def param_groups(model, config):
    """CLIP / X-Pool / new parameters. New ones get --pool_extra_lr (default = noclip_lr)."""
    clip, base, extra = [], [], []
    for n, p in model.named_parameters():
        if "clip." in n:
            clip.append(p)
        elif any(k in n for k in EXTRA_PARAM_KEYS):
            extra.append(p)
        else:
            base.append(p)
    groups = [{"params": clip, "lr": config.clip_lr}, {"params": base, "lr": config.noclip_lr}]
    if extra:
        lr = getattr(config, "pool_extra_lr", None) or config.noclip_lr
        groups.append({"params": extra, "lr": lr})
    return groups
