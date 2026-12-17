"""Exponential moving average of the model weights during training (D1, 12/17).

Motivation (our results): averaging the WEIGHTS of the three reproduced seeds (model soup) improved every
metric, while averaging their SCORES (ensemble) did not. A weight average along ONE training trajectory
gives the same kind of averaging at 1x training cost. The training itself is unchanged: the EMA copy is
only read at the end (model_ema.pth); model selection during training still uses the live weights.
"""
import torch


class WeightEMA:
    def __init__(self, model, decay, start_step=0):
        self.decay, self.start_step = decay, start_step
        self.step = 0
        self.num_updates = 0
        self.shadow = None

    @torch.no_grad()
    def update(self, model):
        self.step += 1
        if self.step < self.start_step:
            return
        sd = model.state_dict()
        if self.shadow is None:
            self.shadow = {k: v.detach().clone().float() for k, v in sd.items() if v.dtype.is_floating_point}
        else:
            d = self.decay
            for k, s in self.shadow.items():
                s.mul_(d).add_(sd[k].detach().float(), alpha=1 - d)
        self.num_updates += 1

    def full_state_dict(self, model):
        sd = model.state_dict()
        if self.shadow is None:
            return sd
        return {k: (self.shadow[k].to(v.dtype) if k in self.shadow else v) for k, v in sd.items()}

    def state(self):
        return {"decay": self.decay, "start_step": self.start_step, "step": self.step,
                "num_updates": self.num_updates,
                "shadow": None if self.shadow is None else {k: v.cpu() for k, v in self.shadow.items()}}

    def load(self, s, device):
        self.step, self.num_updates = s["step"], s["num_updates"]
        self.shadow = None if s["shadow"] is None else {k: v.to(device) for k, v in s["shadow"].items()}


def attach(optimizer, ema, model):
    """Update the EMA right after every optimizer step (the official training loop is untouched)."""
    orig = optimizer.step

    def step(*args, **kwargs):
        out = orig(*args, **kwargs)
        ema.update(model)
        return out

    optimizer.step = step
    return optimizer
