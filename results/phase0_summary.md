# Phase 0 Full Summary

| model | steps | final relative L2 | spectral error mean | rho max |
|---|---:|---:|---:|---:|
| fixed_stoch_one | 96 | 7.51754e+09 | 3.6342e+23 | 3.70219 |
| fixed_det_one | 96 | 3.99053e+12 | 3.20018e+29 | 1.47208 |
| fixed_det_rollout | 96 | 0.376212 | 108.335 | 3.50637 |
| learned_stoch_one | 96 | 0.534268 | 43.1255 | 0.893775 |
| learned_det_one | 96 | 0.508995 | 69.3881 | 0.909231 |
| learned_det_rollout | 96 | 0.376312 | 0.916961 | 0.923882 |
| learned_det_rollout_128 | 128 | 0.364054 | 1.12701 | 0.923882 |

Best checkpoint: `outputs/phase0_full/checkpoints/nca_learned_det_rollout_long.safetensors`
Best full-trajectory eval: `outputs/phase0_full/eval_learned_det_rollout_long_128`