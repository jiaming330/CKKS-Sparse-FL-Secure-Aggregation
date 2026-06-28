# Adaptive EF V4 Pack-wise Diagnostic

This version tests pack-wise adaptive error feedback for CKKS sparse FL.
Each CKKS pack gets its own residual replay coefficient `gamma_k`, based on the cosine similarity between the current local update pack and the historical residual pack.

Default experiment:
- Dataset: MNIST
- keep_ratio: 0.10 and 0.25
- Seeds: 42, 43, 44, 45, 46
- Methods: fixed08, fixed09, vector softboost, and three pack-wise methods
- Total: 60 runs, 3000 FL rounds

Run:

```powershell
cd C:\Users\jiami\Desktop\v4packproj
.\RUN_ADAPTIVE_EF_V4_PACKWISE.ps1
```

View aggregate:

```powershell
Import-Csv .\results\adaptive_ef_v4_packwise\adaptive_ef_v4_packwise_aggregate.csv |
Select-Object dataset,keep_ratio,method_tag,final_acc_mean,final_acc_std,best_acc_mean,mean_acc_last5_mean,mean_adaptive_gamma_last5,mean_gamma_std_last5 |
Sort-Object dataset,keep_ratio,final_acc_mean -Descending |
Format-Table -AutoSize
```
