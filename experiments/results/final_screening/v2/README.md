# final_screening v2 (12/08) — headroom valid (with control), proxy INVALID (bug)

- `headroom_report.md`: oracle upper bounds + CONTROL. Best-of-3-seeds plain X-Pool per query reaches R@1 51.8,
  i.e. MORE than the per-query oracle mixing weight (50.1, 11 choices) and close to the per-query oracle temperature
  (52.6, 9 choices). The oracle numbers are therefore explained by selection with the ground truth, not by real headroom.
- proxy v2: zero-shot features fixed the train/test asymmetry (epoch 0: x-pool head 31.7 > mean 30.0), but every head
  still collapsed after training (31.7 → 9.0). Cause: proxy_train took log() of an already-log logit scale
  (effective scale 4.6 instead of 100). Fixed in `proxy_train.log_logit_scale`; v3 reruns the grid.
- The full-training code was never affected (it uses model.clip.logit_scale as the official trainer does).
