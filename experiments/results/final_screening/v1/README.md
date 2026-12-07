# final_screening v1 (12/07) — proxy INVALID, headroom valid

- `headroom_report.md`: oracle upper bounds on the 3 baseline seeds (valid; v2 adds a selection-bias control).
- `proxy_*`: **invalid as a screen.** Features came from the fine-tuned seed-24 encoder; its training-set features are
  over-fitted, so every trained head degraded each epoch (x-pool head 12.2 → 9.0 R@1 on 1k-A) and ended far below
  untrained mean pooling (41.9). Kept only as a record of a failed screening setup. v2 uses zero-shot CLIP features.
