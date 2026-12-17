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

H  (--hardneg_k > 0, any variant) U-Pool-mined hard negatives (see UPoolHardNegatives below).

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
EXTRA_PARAM_KEYS = ("gate_mlp", "gate_scalar", "temp_mlp")
GATE_MODES = ("query", "scalar", "none")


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

    # ---- hard-negative support (H): the module remembers the last training batch --------------
    hn_enabled = False
    _hn_cache = None

    def _maybe_cache(self, text, video):
        self._hn_cache = (text, video) if (self.training and self.hn_enabled) else None

    def forward(self, text_embeds, video_embeds):  # plain X-Pool (used when only --hardneg_k is on)
        self._maybe_cache(text_embeds, video_embeds)
        return super().forward(text_embeds, video_embeds)

    def pair_attend(self, text, frames, scale=None):
        """Pooling of text i with ITS OWN K videos only. text [B, D], frames [B, K, F, D] -> [B, K, D]."""
        ca = self.cross_attn
        B, K, Fn, D = frames.shape
        q = ca.q_proj(self.layer_norm1(text)).reshape(B, ca.num_heads, ca.head_dim)
        k, v = self._kv(self.layer_norm1(frames.reshape(B * K, Fn, D)))          # [B*K, H, F, hd]
        k = k.reshape(B, K, ca.num_heads, Fn, ca.head_dim)
        v = v.reshape(B, K, ca.num_heads, Fn, ca.head_dim)
        logits = torch.einsum("bhd,bkhfd->bkhf", q, k) / math.sqrt(ca.head_dim)
        if scale is not None:
            logits = logits * scale[:, None, None, None]
        w = F.softmax(logits, dim=-1)
        att = torch.einsum("bkhf,bkhfd->bkhd", w, v).reshape(B, K, self.embed_dim)
        return self._head(att)

    def pair_pool(self, text, frames):
        return self.pair_attend(text, frames)

    @property
    def stats(self):
        return {}


class MixedPool(_Shared):
    """gate_mode: query  = b(t) from gate_mlp (F1, main)
                  scalar = one learned b for all queries (ablation A2: is per-query mixing needed?)
                  none   = no mixing, z = z_x; with --upool_aux_weight this is "aux loss only" (ablation A1)"""

    def __init__(self, config):
        super().__init__(config)
        self.gate_mode = getattr(config, "gate_mode", "query")
        assert self.gate_mode in GATE_MODES, self.gate_mode
        init = getattr(config, "gate_init_bias", 0.0)
        if self.gate_mode == "query":
            self.gate_mlp = _mlp(self.embed_dim, getattr(config, "gate_hidden", 128))
            nn.init.zeros_(self.gate_mlp[-1].weight)
            nn.init.constant_(self.gate_mlp[-1].bias, init)
        elif self.gate_mode == "scalar":
            self.gate_scalar = nn.Parameter(torch.tensor(float(init)))
        self._cache = None  # (text, z_u) of the last training forward, for the auxiliary loss
        self._b_stats = {}

    def mix_weight(self, text):  # b(t) in (0, 1): weight of the query-agnostic path
        if self.gate_mode == "query":
            return torch.sigmoid(self.gate_mlp(text)).squeeze(-1)
        if self.gate_mode == "scalar":
            return torch.sigmoid(self.gate_scalar).expand(text.shape[0])
        return text.new_zeros(text.shape[0])

    def _record(self, b):
        b = b.detach().float()
        self._b_stats = {"gate_b_mean": float(b.mean()), "gate_b_std": float(b.std()) if b.numel() > 1 else 0.0,
                         "gate_b_min": float(b.min()), "gate_b_max": float(b.max())}

    @property
    def stats(self):
        return dict(self._b_stats)

    def forward(self, text_embeds, video_embeds):
        self._maybe_cache(text_embeds, video_embeds)
        z_x = self.attend(text_embeds, video_embeds)                 # [V, T, D]
        if self.gate_mode == "none":
            self._cache = (text_embeds, self.uniform(video_embeds)) if self.training else None
            return z_x
        z_u = self.uniform(video_embeds)                             # [V, D]
        b = self.mix_weight(text_embeds)                             # [T]
        if not self.training:
            self._record(b)                                          # b(t) over the evaluated queries
        self._cache = (text_embeds, z_u) if self.training else None
        if not torch.is_grad_enabled():  # evaluation over all pairs: avoid extra [V, T, D] copies
            return z_x.mul_((1 - b)[None, :, None]).add_(b[None, :, None] * z_u[:, None, :])
        return (1 - b)[None, :, None] * z_x + b[None, :, None] * z_u[:, None, :]

    def pair_pool(self, text, frames):
        z_x = self.pair_attend(text, frames)                         # [B, K, D]
        if self.gate_mode == "none":
            return z_x
        B, K, Fn, D = frames.shape
        z_u = self.uniform(frames.reshape(B * K, Fn, D)).reshape(B, K, D)
        b = self.mix_weight(text)[:, None, None]
        return (1 - b) * z_x + b * z_u


class AdaTempPool(_Shared):
    def __init__(self, config):
        super().__init__(config)
        self.temp_mlp = _mlp(self.embed_dim, getattr(config, "gate_hidden", 128))
        nn.init.zeros_(self.temp_mlp[-1].weight)
        nn.init.zeros_(self.temp_mlp[-1].bias)                       # a(t) = 1 -> official X-Pool at init

    def temperature(self, text):
        return torch.exp(self.temp_mlp(text).squeeze(-1).clamp(-3.0, 3.0))

    def forward(self, text_embeds, video_embeds):
        self._maybe_cache(text_embeds, video_embeds)
        return self.attend(text_embeds, video_embeds, scale=self.temperature(text_embeds))

    def pair_pool(self, text, frames):
        return self.pair_attend(text, frames, scale=self.temperature(text))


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

    @property
    def stats(self):
        return dict(getattr(self.base, "stats", {}))


class UPoolHardNegatives(nn.Module):
    """H: hard negatives for the query-conditioned head, mined with the model's OWN query-agnostic path.

    Why: at test time the two-stage pipeline (Intermediate, pooling_budget) lets X-Pool re-rank only the
    U-Pool top-P, i.e. the videos that are already confusable for a query. In training, X-Pool only sees
    31 random in-batch negatives (batch 32), mostly easy ones. Here, for every caption we
      1) score it against a bank of training videos with U-Pool (one vector per video, cheap),
      2) take the top `pool` videos (excluding its own video and the in-batch videos) and sample K of them,
      3) pool these K videos WITH the caption (X-Pool / mixed head, gradients flow into the head and the
         text encoder; the stored frame features are detached),
      4) add  weight * CE_t2v([in-batch sims | K hard sims])  to the official loss.
    Bank = CLIP frame features of recently seen training videos (stale but CLIP lr is 1e-6), fp16 on GPU
    (10k x 12 x 512 x 2 B = 123 MB). The U-Pool vectors of the bank are refreshed every `refresh` steps.
    Mining starts after `start` steps (default: end of warm-up) and once `min_bank` videos are stored.
    """

    def __init__(self, base, pool, k=8, pool_size=50, weight=1.0, start=0, refresh=100,
                 capacity=10000, min_bank=2000):
        super().__init__()
        self.base, self.pool = base, pool
        self.k, self.pool_size, self.weight = k, pool_size, weight
        self.start, self.refresh, self.capacity, self.min_bank = start, refresh, capacity, min_bank
        self.current_ids = None          # set by IdTap for every training batch
        self.id2idx = {}
        self.bank = None                 # [cap, F, D] fp16
        self.valid = None
        self.upool = None                # [cap, D] normalised U-Pool vectors (refreshed)
        self.upool_valid = None          # bank entries that had a vector at the last refresh
        self.step = 0
        self._last_refresh = -10 ** 9
        self._stats = {"hn_steps": 0, "win": 0, "hn_loss_sum": 0.0, "hn_gap_sum": 0.0}  # win = since last log
        pool.hn_enabled = True

    # ---- bank ---------------------------------------------------------------------------------
    def _idx(self, ids):
        out = []
        for i in ids:
            if i not in self.id2idx:
                if len(self.id2idx) >= self.capacity:
                    raise RuntimeError("hard-negative bank full: raise --hardneg_bank")
                self.id2idx[i] = len(self.id2idx)
            out.append(self.id2idx[i])
        return out

    @torch.no_grad()
    def update(self, ids, frames):
        if self.bank is None:
            self.bank = frames.new_zeros((self.capacity,) + tuple(frames.shape[1:]), dtype=torch.float16)
            self.valid = torch.zeros(self.capacity, dtype=torch.bool, device=frames.device)
        idx = torch.tensor(self._idx(ids), device=frames.device)
        self.bank[idx] = frames.detach().to(torch.float16)
        self.valid[idx] = True

    @torch.no_grad()
    def refresh_upool(self, chunk=2048):
        was = self.pool.training
        self.pool.eval()                                     # no dropout in the index
        out = torch.zeros(self.capacity, self.bank.shape[-1], device=self.bank.device)
        for s in range(0, len(self.id2idx), chunk):
            e = min(s + chunk, len(self.id2idx))
            out[s:e] = F.normalize(self.pool.uniform(self.bank[s:e].float()), dim=-1)
        self.upool = out
        self.upool_valid = self.valid.clone()
        self.pool.train(was)
        self._last_refresh = self.step

    @torch.no_grad()
    def mine(self, text, ids):
        """-> bank indices [B, K] of hard negatives for each caption (None if the bank is too small)."""
        s = F.normalize(text.detach().float(), dim=-1) @ self.upool.t()          # [B, cap]
        s[:, ~self.upool_valid] = -float("inf")
        batch_idx = torch.tensor([self.id2idx[i] for i in ids], device=s.device)
        s[:, batch_idx] = -float("inf")                     # own video + in-batch videos (already negatives)
        P = min(self.pool_size, int(self.upool_valid.sum()) - len(set(ids)))
        if P < self.k:
            return None
        top = s.topk(P, dim=1).indices                       # [B, P]
        pick = torch.rand(top.shape, device=s.device).argsort(dim=1)[:, : self.k]
        return top.gather(1, pick)

    def active(self):
        return (self.step >= self.start and self.valid is not None
                and int(self.valid.sum()) >= max(self.min_bank, self.pool_size + 1))

    # ---- loss ---------------------------------------------------------------------------------
    def forward(self, sims, logit_scale):
        loss = self.base(sims, logit_scale)
        cache = getattr(self.pool, "_hn_cache", None)
        if not (self.pool.training and cache is not None and self.current_ids is not None):
            return loss
        text, frames = cache
        self.pool._hn_cache = None
        ids = list(self.current_ids)
        self.update(ids, frames)
        self.step += 1
        if self.weight <= 0 or self.k <= 0 or not self.active():
            return loss
        if self.upool is None or self.step - self._last_refresh >= self.refresh:
            self.refresh_upool()
        neg = self.mine(text, ids)                                                # [B, K]
        if neg is None:
            return loss
        z = self.pool.pair_pool(text, self.bank[neg].float())                     # [B, K, D]
        s_hard = (F.normalize(text, dim=-1)[:, None, :] * F.normalize(z, dim=-1)).sum(-1)  # [B, K]
        logits = torch.cat([sims, s_hard], dim=1) * logit_scale.exp()
        target = torch.arange(sims.shape[0], device=sims.device)
        hn = F.cross_entropy(logits, target)
        self._stats["hn_steps"] += 1
        self._stats["win"] += 1
        self._stats["hn_loss_sum"] += float(hn.detach())
        self._stats["hn_gap_sum"] += float((s_hard.detach().max(1).values - sims.detach().diag()).mean())
        return loss + self.weight * hn

    @property
    def stats(self):
        """Averages since the previous call (called once per evaluation by the trainer)."""
        st = dict(getattr(self.base, "stats", {}))
        n = max(self._stats["win"], 1)
        st.update(hn_steps=self._stats["hn_steps"], hn_loss=self._stats["hn_loss_sum"] / n,
                  hn_hardest_minus_pos=self._stats["hn_gap_sum"] / n,
                  hn_bank=int(self.valid.sum()) if self.valid is not None else 0)
        self._stats.update(win=0, hn_loss_sum=0.0, hn_gap_sum=0.0)
        return st


class IdTap:
    """Wraps the training DataLoader and tells the hard-negative loss which videos are in the batch."""

    def __init__(self, loader, miner):
        self.loader, self.miner = loader, miner

    def __len__(self):
        return len(self.loader)

    def __iter__(self):
        for batch in self.loader:
            self.miner.current_ids = list(batch["video_id"])
            yield batch


def hardneg_on(config):
    return getattr(config, "hardneg_k", 0) > 0


def apply_pool_variant(model, config):
    """Swap model.pool_frames according to config.pool_variant. 'xpool' leaves the model untouched."""
    variant = getattr(config, "pool_variant", "xpool")
    if variant == "xpool" and not hardneg_on(config):
        return model
    # 'xpool' + hard negatives: _Shared computes exactly the official forward, plus pair pooling
    cls = {"xpool": _Shared, "mixed": MixedPool, "adatemp": AdaTempPool}[variant]
    old = model.pool_frames
    new = cls(config).to(next(old.parameters()).device)
    missing, unexpected = new.load_state_dict(old.state_dict(), strict=False)  # identical X-Pool init
    assert not unexpected and all(k.split(".")[0] in EXTRA_PARAM_KEYS for k in missing), (missing, unexpected)
    model.pool_frames = new
    return model


def wrap_loss(loss, model, config):
    if getattr(config, "pool_variant", "xpool") == "mixed" and getattr(config, "upool_aux_weight", 0.0) > 0:
        loss = AuxUPoolLoss(loss, model.pool_frames, config.upool_aux_weight)
    if hardneg_on(config):
        loss = UPoolHardNegatives(loss, model.pool_frames, k=config.hardneg_k, pool_size=config.hardneg_pool,
                                  weight=config.hardneg_weight, start=max(config.hardneg_start, 0),
                                  refresh=config.hardneg_refresh, capacity=config.hardneg_bank,
                                  min_bank=config.hardneg_min_bank)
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
    pwd = getattr(config, "pool_weight_decay", None)
    if pwd is not None:  # head-only weight decay override (default: the global --weight_decay, as official)
        for g in groups[1:]:
            g["weight_decay"] = pwd
    return groups
