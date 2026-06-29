# Refined Pack-wise Adaptive Error Feedback V5

This document summarizes the refined pack-wise adaptive error feedback experiments in the CKKS sparse federated learning secure aggregation project.

## Motivation

Previous experiments showed that fixed residual decay with `gamma = 0.8` performed better than the original empirical setting `gamma = 0.5`, especially on MNIST under both keep-ratio `0.10` and `0.25`.

However, a single fixed residual decay value is still coarse-grained. Since the proposed sparse aggregation framework operates at the pack level, the residual replay mechanism can also be refined at the pack level.

V5 further investigates whether refined pack-wise adaptive residual replay can improve the fixed `gamma = 0.8` baseline.

## Compared Methods

The V5 experiment compares the following methods:

| Method | Description |
|---|---|
| `fixed08` | Fixed residual decay with `gamma = 0.8` |
| `packwise_softboost_08_095` | Pack-wise adaptive residual replay with gamma range `[0.8, 0.95]` |
| `packwise_softboost_08_0925` | Pack-wise adaptive residual replay with gamma range `[0.8, 0.925]` |
| `packwise_softboost_085_095` | Pack-wise adaptive residual replay with gamma range `[0.85, 0.95]` |
| `late_packwise_softboost_08_095` | Fixed `gamma = 0.8` in early rounds, then pack-wise adaptive softboost in later rounds |

The key idea of `late_packwise_softboost_08_095` is to keep training stable in early rounds and enable pack-wise adaptive residual replay after the model update direction becomes more stable.

## Experimental Setting

| Item | Setting |
|---|---|
| Dataset | MNIST |
| keep-ratio | `0.10`, `0.25` |
| Number of seeds | 5 |
| Rounds per run | 50 |
| Total runs | 50 |
| Total communication rounds | 2500 |
| Model | MLP |
| Pack size | 4096 |
| Number of clients | 10 |
| Client participation ratio | 0.5 |
| Data partition | Dirichlet Non-IID |

## Main Results

### MNIST, keep-ratio = 0.10

| Method | Final Acc. Mean | Final Acc. Std | Best Acc. Mean | Last-5 Mean |
|---|---:|---:|---:|---:|
| `late_packwise_softboost_08_095` | **96.808%** | 0.232% | **96.962%** | **96.702%** |
| `fixed08` | 96.732% | 0.299% | 96.946% | 96.670% |
| `packwise_softboost_08_095` | 96.724% | **0.175%** | 96.940% | 96.687% |
| `packwise_softboost_08_0925` | 96.710% | 0.205% | 96.918% | 96.655% |
| `packwise_softboost_085_095` | 96.694% | 0.255% | 96.958% | 96.628% |

### MNIST, keep-ratio = 0.25

| Method | Final Acc. Mean | Final Acc. Std | Best Acc. Mean | Last-5 Mean |
|---|---:|---:|---:|---:|
| `late_packwise_softboost_08_095` | **97.380%** | 0.150% | 97.538% | 97.282% |
| `packwise_softboost_08_095` | 97.374% | **0.147%** | 97.552% | **97.285%** |
| `packwise_softboost_085_095` | 97.354% | 0.231% | 97.564% | 97.282% |
| `fixed08` | 97.312% | 0.240% | 97.506% | 97.271% |
| `packwise_softboost_08_0925` | 97.306% | 0.299% | **97.576%** | 97.280% |

## Key Observation

`late_packwise_softboost_08_095` achieves the highest final accuracy under both MNIST keep-ratio `0.10` and `0.25`.

Compared with the fixed `gamma = 0.8` baseline:

- Under keep-ratio `0.10`, final accuracy improves from `96.732%` to `96.808%`.
- Under keep-ratio `0.25`, final accuracy improves from `97.312%` to `97.380%`.

This suggests that using fixed residual decay in early training and enabling pack-wise adaptive residual replay in later rounds can slightly improve the compensation effect of Stable Error Feedback.

## Communication Cost

The V5 methods do not change the number of uploaded packs.

Therefore, the communication cost remains the same as the corresponding sparse CKKS setting:

- keep-ratio `0.10`: upload ratio `10.34%`
- keep-ratio `0.25`: upload ratio `25.86%`

The improvement comes from better residual replay control rather than additional communication.

## Result Files

The V5 result files are stored in:

```text
results/adaptive_ef_v5_packwise_refined/
```

Important files:

```text
adaptive_ef_v5_packwise_refined_runs.csv
adaptive_ef_v5_packwise_refined_aggregate.csv
adaptive_ef_v5_packwise_refined_best_by_dataset_keep_ratio.csv
```

## Conclusion

The V5 refined experiment further supports the effectiveness of pack-wise adaptive error feedback.

Although the improvement over `fixed08` is not large, the result is consistent across both MNIST keep-ratio settings. This provides additional evidence that residual replay should be adapted at the pack level, which is aligned with the pack-level sparsification design of the proposed CKKS sparse secure aggregation framework.
