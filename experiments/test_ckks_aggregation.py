from pathlib import Path
import sys
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from crypto import PackedCKKSAggregator


def main():
    vectors = [torch.ones(32), torch.ones(32) * 3]
    weights = [0.25, 0.75]
    selected = [[0, 1, 2, 3], [0, 1, 2, 3]]
    agg = PackedCKKSAggregator(pack_size=8).aggregate_sparse_vectors(vectors, weights, selected)
    print("Aggregated vector first elements:", agg["aggregated"][:5])
    print("Estimated communication MB:", agg["mean_comm_MB"])


if __name__ == "__main__":
    main()
