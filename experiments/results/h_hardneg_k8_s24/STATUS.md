# h_hardneg_k8_s24: stopped early (12/14, by decision)

Training was stopped by the user at about step 15.2k of 28,125 (3.4 h, A100 40GB) after the curve
had stayed 5–6 R@1 below the baseline seed 24 at the same steps since hard-negative mining started
(step 2,813 = end of warm-up). No final evaluation (best checkpoint = step 2,250, before mining).
Evidence: eval_history.jsonl (R@1 per evaluation + hn_* mining statistics), run_meta.json (config).
