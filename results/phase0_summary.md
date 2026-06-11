# Phase 0 Full Summary

| model | steps | final relative L2 | spectral err (weighted) | spectral err (median) | band error | rho max |
|---|---:|---:|---:|---:|---:|---:|
| fixed_stoch_one | 96 | 7.51754e+09 | 6.45886e+17 | 1.78835e+18 | 1.48196 | 3.70219 |
| fixed_det_one | 96 | 3.99053e+12 | 1.0869e+23 | 1.05687e+23 | 1.45104 | 1.47208 |
| fixed_det_rollout | 96 | 0.376212 | 0.0325512 | 7.50077 | 0.236201 | 3.50637 |
| learned_stoch_one | 96 | 0.534268 | 0.0298328 | 1.90498 | 0.148122 | 0.893775 |
| learned_det_one | 96 | 0.508995 | 0.114648 | 2.80718 | 0.123161 | 0.90884 |
| learned_det_rollout | 96 | 0.376312 | 0.0313171 | 0.498326 | 0.168867 | 0.923379 |
| learned_det_rollout_128 | 128 | 0.364054 | 0.0716385 | 0.556528 | 0.168867 | 0.923882 |

Best checkpoint: `outputs/phase0_full/checkpoints/nca_learned_det_rollout_long.safetensors`
Best full-trajectory eval: `outputs/phase0_full/eval_learned_det_rollout_long_128`