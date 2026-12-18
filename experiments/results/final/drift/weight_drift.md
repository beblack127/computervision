# Pooling head: drift from the identity initialisation (auto-generated)

Linear layers: ‖W−I‖/‖I‖, diagonal mean ± std, off-diagonal RMS, ‖W‖/‖I‖, ‖b‖. Reference row = untrained head (official init).

| checkpoint | layer | ‖W−I‖/‖I‖ | diag mean | diag std | off-diag RMS | ‖W‖/‖I‖ | ‖b‖ |
|---|---|---|---|---|---|---|---|
| untrained (identity init) | cross_attn.q_proj | 0.000 | 1.000 | 0.000 | 0.0000 | 1.000 | 0.000 |
| untrained (identity init) | cross_attn.k_proj | 0.000 | 1.000 | 0.000 | 0.0000 | 1.000 | 0.000 |
| untrained (identity init) | cross_attn.v_proj | 0.000 | 1.000 | 0.000 | 0.0000 | 1.000 | 0.000 |
| untrained (identity init) | cross_attn.out_proj | 0.000 | 1.000 | 0.000 | 0.0000 | 1.000 | 0.000 |
| untrained (identity init) | linear_proj | 0.000 | 1.000 | 0.000 | 0.0000 | 1.000 | 0.000 |
| xpool_9k_s24_last | cross_attn.q_proj | 0.123 | 0.918 | 0.006 | 0.0041 | 0.923 | 0.089 |
| xpool_9k_s24_last | cross_attn.k_proj | 0.122 | 0.918 | 0.006 | 0.0040 | 0.923 | 0.000 |
| xpool_9k_s24_last | cross_attn.v_proj | 0.110 | 0.920 | 0.004 | 0.0034 | 0.924 | 0.040 |
| xpool_9k_s24_last | cross_attn.out_proj | 0.110 | 0.920 | 0.004 | 0.0034 | 0.924 | 0.048 |
| xpool_9k_s24_last | linear_proj | 0.117 | 0.913 | 0.006 | 0.0035 | 0.917 | 0.084 |
| xpool_9k_s24_best | cross_attn.q_proj | 0.123 | 0.918 | 0.006 | 0.0041 | 0.923 | 0.089 |
| xpool_9k_s24_best | cross_attn.k_proj | 0.122 | 0.918 | 0.006 | 0.0040 | 0.923 | 0.000 |
| xpool_9k_s24_best | cross_attn.v_proj | 0.110 | 0.920 | 0.004 | 0.0034 | 0.924 | 0.040 |
| xpool_9k_s24_best | cross_attn.out_proj | 0.110 | 0.920 | 0.004 | 0.0034 | 0.924 | 0.048 |
| xpool_9k_s24_best | linear_proj | 0.117 | 0.913 | 0.006 | 0.0035 | 0.917 | 0.084 |
| xpool_9k_s0_last | cross_attn.q_proj | 0.124 | 0.918 | 0.006 | 0.0041 | 0.923 | 0.089 |
| xpool_9k_s0_last | cross_attn.k_proj | 0.123 | 0.918 | 0.006 | 0.0040 | 0.923 | 0.000 |
| xpool_9k_s0_last | cross_attn.v_proj | 0.110 | 0.921 | 0.004 | 0.0034 | 0.924 | 0.040 |
| xpool_9k_s0_last | cross_attn.out_proj | 0.110 | 0.920 | 0.004 | 0.0034 | 0.924 | 0.048 |
| xpool_9k_s0_last | linear_proj | 0.117 | 0.913 | 0.006 | 0.0035 | 0.917 | 0.085 |
| xpool_9k_s0_best | cross_attn.q_proj | 0.124 | 0.918 | 0.006 | 0.0041 | 0.923 | 0.089 |
| xpool_9k_s0_best | cross_attn.k_proj | 0.123 | 0.918 | 0.006 | 0.0040 | 0.923 | 0.000 |
| xpool_9k_s0_best | cross_attn.v_proj | 0.110 | 0.921 | 0.004 | 0.0034 | 0.924 | 0.040 |
| xpool_9k_s0_best | cross_attn.out_proj | 0.110 | 0.921 | 0.004 | 0.0034 | 0.924 | 0.048 |
| xpool_9k_s0_best | linear_proj | 0.117 | 0.913 | 0.006 | 0.0035 | 0.917 | 0.085 |
| xpool_9k_s1_last | cross_attn.q_proj | 0.123 | 0.918 | 0.006 | 0.0041 | 0.923 | 0.088 |
| xpool_9k_s1_last | cross_attn.k_proj | 0.123 | 0.918 | 0.006 | 0.0040 | 0.923 | 0.000 |
| xpool_9k_s1_last | cross_attn.v_proj | 0.110 | 0.920 | 0.004 | 0.0034 | 0.924 | 0.039 |
| xpool_9k_s1_last | cross_attn.out_proj | 0.110 | 0.920 | 0.004 | 0.0034 | 0.924 | 0.047 |
| xpool_9k_s1_last | linear_proj | 0.117 | 0.913 | 0.006 | 0.0035 | 0.917 | 0.084 |
| xpool_9k_s1_best | cross_attn.q_proj | 0.123 | 0.919 | 0.006 | 0.0041 | 0.923 | 0.088 |
| xpool_9k_s1_best | cross_attn.k_proj | 0.122 | 0.919 | 0.006 | 0.0040 | 0.923 | 0.000 |
| xpool_9k_s1_best | cross_attn.v_proj | 0.110 | 0.921 | 0.004 | 0.0034 | 0.924 | 0.039 |
| xpool_9k_s1_best | cross_attn.out_proj | 0.110 | 0.921 | 0.004 | 0.0034 | 0.924 | 0.047 |
| xpool_9k_s1_best | linear_proj | 0.117 | 0.914 | 0.006 | 0.0035 | 0.917 | 0.083 |
| soup3_last | cross_attn.q_proj | 0.118 | 0.918 | 0.006 | 0.0037 | 0.922 | 0.086 |
| soup3_last | cross_attn.k_proj | 0.117 | 0.918 | 0.005 | 0.0037 | 0.922 | 0.000 |
| soup3_last | cross_attn.v_proj | 0.106 | 0.920 | 0.003 | 0.0031 | 0.923 | 0.040 |
| soup3_last | cross_attn.out_proj | 0.106 | 0.920 | 0.004 | 0.0031 | 0.923 | 0.047 |
| soup3_last | linear_proj | 0.112 | 0.913 | 0.006 | 0.0031 | 0.916 | 0.084 |

| checkpoint | LayerNorm | γ mean | γ std | ‖β‖ |
|---|---|---|---|---|
| untrained (identity init) | layer_norm1 | 1.000 | 0.000 | 0.000 |
| untrained (identity init) | layer_norm2 | 1.000 | 0.000 | 0.000 |
| untrained (identity init) | layer_norm3 | 1.000 | 0.000 | 0.000 |
| xpool_9k_s24_last | layer_norm1 | 0.922 | 0.004 | 0.041 |
| xpool_9k_s24_last | layer_norm2 | 0.921 | 0.004 | 0.056 |
| xpool_9k_s24_last | layer_norm3 | 0.920 | 0.006 | 0.157 |
| xpool_9k_s24_best | layer_norm1 | 0.922 | 0.004 | 0.041 |
| xpool_9k_s24_best | layer_norm2 | 0.921 | 0.004 | 0.056 |
| xpool_9k_s24_best | layer_norm3 | 0.920 | 0.006 | 0.157 |
| xpool_9k_s0_last | layer_norm1 | 0.922 | 0.004 | 0.041 |
| xpool_9k_s0_last | layer_norm2 | 0.921 | 0.004 | 0.055 |
| xpool_9k_s0_last | layer_norm3 | 0.920 | 0.006 | 0.159 |
| xpool_9k_s0_best | layer_norm1 | 0.922 | 0.004 | 0.041 |
| xpool_9k_s0_best | layer_norm2 | 0.921 | 0.004 | 0.055 |
| xpool_9k_s0_best | layer_norm3 | 0.921 | 0.006 | 0.159 |
| xpool_9k_s1_last | layer_norm1 | 0.922 | 0.004 | 0.040 |
| xpool_9k_s1_last | layer_norm2 | 0.921 | 0.004 | 0.054 |
| xpool_9k_s1_last | layer_norm3 | 0.920 | 0.006 | 0.156 |
| xpool_9k_s1_best | layer_norm1 | 0.922 | 0.004 | 0.040 |
| xpool_9k_s1_best | layer_norm2 | 0.921 | 0.004 | 0.054 |
| xpool_9k_s1_best | layer_norm3 | 0.921 | 0.006 | 0.156 |
| soup3_last | layer_norm1 | 0.922 | 0.004 | 0.040 |
| soup3_last | layer_norm2 | 0.921 | 0.004 | 0.055 |
| soup3_last | layer_norm3 | 0.920 | 0.006 | 0.156 |
