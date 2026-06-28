# Adaptive EF V5 refined pack-wise experiment

This version continues from the V4 pack-wise results and tests three targeted refinements:

1. `packwise_softboost_08_0925`: a softer upper bound than 0.95.
2. `packwise_softboost_085_095`: a stronger lower bound, testing whether more residual replay helps.
3. `late_packwise_softboost_08_095`: fixed gamma=0.8 during the first 10 rounds, then pack-wise softboost.

Default experiment:
- Dataset: MNIST
- keep-ratio: 0.10 and 0.25
- 5 methods × 2 keep-ratios × 5 seeds = 50 runs
- 50 FL rounds per run

Run:

```powershell
cd C:\Users\jiami\Desktop\v5packproj
.\RUN_ADAPTIVE_EF_V5_PACKWISE_REFINED.ps1
```

Results:

```text
results/adaptive_ef_v5_packwise_refined/adaptive_ef_v5_packwise_refined_aggregate.csv
results/adaptive_ef_v5_packwise_refined/adaptive_ef_v5_packwise_refined_best_by_dataset_keep_ratio.csv
```
