# CKKS-Sparse-FL-Secure-Aggregation

This repository contains the implementation and reproducibility materials for the course paper:

> 基于 CKKS 的低通信联邦学习安全聚合优化研究

The project focuses on low-communication secure aggregation for federated learning with CKKS-style packed model updates. It implements a federated learning pipeline and compares plaintext FedAvg, pack-level sparse updates, Balanced Layer-aware Pack Selection, and Stable Error Feedback.

## Main Contributions Implemented

- Packed model-update representation for CKKS-style secure aggregation
- Pack-level Global Top-k sparsification
- Balanced Layer-aware Pack Selection
- Stable Error Feedback with residual decay and clipping
- Non-IID federated learning experiments on MNIST and Fashion-MNIST
- CKKS communication-cost estimation based on encrypted pack counts
- Result summaries and paper figures

## Repository Structure

```text
CKKS-Sparse-FL-Secure-Aggregation/
├── README.md
├── requirements.txt
├── configs/
│   ├── mnist_partial.yaml
│   └── fmnist_partial.yaml
├── data/
│   ├── datasets.py
│   └── noniid.py
├── models/
│   └── mlp.py
├── fl/
│   ├── client.py
│   ├── metrics.py
│   └── trainer.py
├── crypto/
│   └── ckks_aggregation.py
├── sparsification/
│   ├── pack_topk.py
│   ├── layer_aware.py
│   └── error_feedback.py
├── experiments/
│   ├── run_sparse_fedavg.py
│   ├── test_pack_sparsification.py
│   └── test_ckks_aggregation.py
├── analysis/
│   ├── summarize_results.py
│   └── plot_final_results.py
├── figures/
└── results/
```

## Environment

Python 3.9+ is recommended.

```bash
pip install -r requirements.txt
```

The core experiments use PyTorch, torchvision, NumPy, pandas, matplotlib, and PyYAML.
TenSEAL is optional. The main experiment code is written so that it can still run without TenSEAL by using the same pack-aligned aggregation semantics and estimating CKKS communication from encrypted pack counts.

## Quick Tests

```bash
python experiments/test_pack_sparsification.py
python experiments/test_ckks_aggregation.py
```

## Representative Experiment Commands

FedAvg baseline:

```bash
python experiments/run_sparse_fedavg.py --config configs/mnist_partial.yaml --method fedavg --rounds 50
```

Global Top-k 10%:

```bash
python experiments/run_sparse_fedavg.py --config configs/mnist_partial.yaml --method global_topk --keep-ratio 0.1 --rounds 50
```

Stable-BEF 10%:

```bash
python experiments/run_sparse_fedavg.py --config configs/mnist_partial.yaml --method balanced_ef --keep-ratio 0.1 --rounds 50 --residual-decay 0.5 --residual-clip-factor 1.0
```

Stable-BEF 25%:

```bash
python experiments/run_sparse_fedavg.py --config configs/mnist_partial.yaml --method balanced_ef --keep-ratio 0.25 --rounds 50 --residual-decay 0.5 --residual-clip-factor 1.0
```

Sparse CKKS communication experiment:

```bash
python experiments/run_sparse_fedavg.py --config configs/mnist_partial.yaml --method balanced_ef --keep-ratio 0.1 --rounds 5 --use-ckks --residual-decay 0.5 --residual-clip-factor 1.0
```

Fashion-MNIST can be reproduced by replacing `configs/mnist_partial.yaml` with `configs/fmnist_partial.yaml`.

## Results Used in the Paper

Key paper values are included under `results/` and `figures/`:

- MNIST FedAvg: 97.92%
- MNIST Global Top-k 10%: 96.11%
- MNIST Stable-BEF 10%: 96.82%
- MNIST Stable-BEF 25%: 97.51%
- Fashion-MNIST FedAvg: 87.50%
- Fashion-MNIST Stable-BEF 25%: 86.66%
- Full CKKS FedAvg communication: 92.45 MB/round
- Sparse CKKS Stable-BEF 10% communication: 9.56 MB/round
- Communication reduction: 89.66%

The summary file is:

```text
results/final_formal_summary.csv
```

## Generate Summary and Figures

After running experiments, summarize round logs:

```bash
python analysis/summarize_results.py --results-dir results --output results/summary.csv
```

Generate the CKKS communication figure:

```bash
python analysis/plot_final_results.py
```

## Notes

- This repository does not include downloaded raw datasets. They are downloaded automatically by torchvision into `datasets/` when the experiments are first run.
- Do not upload virtual environments, cache files, or raw dataset folders to GitHub.
- The code is organized for course-paper reproducibility and method verification rather than industrial-scale FL deployment.
