# Supplementary Experiments: Residual Decay and Adaptive Error Feedback

This update supplements the original CKKS sparse federated learning project with residual decay sensitivity studies and adaptive error feedback experiments.

## Experiment groups

| Folder / Script | Purpose |
|---|---|
| `experiments/run_gamma_sweep_5seeds_dense.py` | Dense sensitivity study for residual decay `gamma` over MNIST/Fashion-MNIST and keep-ratio 0.10/0.25. |
| `experiments/run_adaptive_ef_5seeds.py` | Vector-level adaptive error feedback using local/global/hybrid cosine signals. |
| `experiments/run_adaptive_ef_v2_5seeds.py` | Anchored adaptive EF variants after observing that direct cosine gating is too conservative. |
| `experiments/run_adaptive_ef_v3_quick.py` | Quick diagnostic of softboost adaptive EF on MNIST keep-ratio 0.10. |
| `experiments/run_adaptive_ef_v4_packwise.py` | Pack-wise adaptive EF; each pack uses its own adaptive residual replay coefficient. |
| `experiments/run_adaptive_ef_v5_packwise_refined.py` | Refined pack-wise EF with narrower gamma intervals and late-stage variants. |

## Main implementation changes

- `sparsification/error_feedback.py`: adds fixed residual decay, vector-level adaptive EF, anchored softboost EF, and pack-wise adaptive EF variants.
- `fl/trainer.py`: integrates adaptive residual replay modes into the federated training loop and records adaptive gamma statistics.

## Result folders

| Result folder | Meaning |
|---|---|
| `results/gamma_sweep_dense_5seeds/` | Residual decay sensitivity results. |
| `results/adaptive_ef_5seeds/` | Vector-level adaptive EF aggregate results. |
| `results/adaptive_ef_v3_quick/` | Softboost quick diagnostic results. |
| `results/adaptive_ef_v4_packwise/` | Pack-wise adaptive EF results. |
| `results/adaptive_ef_v5_packwise_refined/` | Refined pack-wise EF results. |

If a result folder only contains aggregate files, the full raw `runs.csv` can be regenerated using the corresponding script.

## Key finding

The initial residual decay `gamma=0.5` is an empirical setting. A dense sensitivity study indicates that `gamma=0.8` is a stronger fixed baseline on MNIST under both keep-ratio 0.10 and 0.25. Direct vector-level adaptive EF can be too conservative because cosine-based gamma values are often much lower than 0.8. Therefore, later variants use `gamma=0.8` as an anchor and apply softboost-style residual replay. Pack-wise adaptive EF further matches the pack-level sparsification structure by assigning a separate residual replay coefficient to each pack.

## Example commands

```powershell
python -u experiments/run_gamma_sweep_5seeds_dense.py
python -u experiments/run_adaptive_ef_5seeds.py
python -u experiments/run_adaptive_ef_v3_quick.py
python -u experiments/run_adaptive_ef_v4_packwise.py
python -u experiments/run_adaptive_ef_v5_packwise_refined.py
```

For safer CPU usage on Windows PowerShell:

```powershell
$env:OMP_NUM_THREADS="4"
$env:MKL_NUM_THREADS="4"
$env:NUMEXPR_NUM_THREADS="4"
```
