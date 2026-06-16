from typing import Dict, List
import numpy as np


def dirichlet_partition(labels, num_clients: int, alpha: float, seed: int = 42, min_size: int = 10) -> Dict[int, List[int]]:
    """Class-wise Dirichlet non-IID partition.

    Smaller alpha means stronger statistical heterogeneity across clients.
    """
    rng = np.random.default_rng(seed)
    labels = np.asarray(labels)
    num_classes = int(labels.max()) + 1
    all_indices = np.arange(len(labels))

    while True:
        client_indices = [[] for _ in range(num_clients)]
        for cls in range(num_classes):
            cls_indices = all_indices[labels == cls]
            rng.shuffle(cls_indices)
            proportions = rng.dirichlet(np.repeat(alpha, num_clients))
            split_points = (np.cumsum(proportions)[:-1] * len(cls_indices)).astype(int)
            for cid, split in enumerate(np.split(cls_indices, split_points)):
                client_indices[cid].extend(split.tolist())
        if min(len(v) for v in client_indices) >= min_size:
            break

    for v in client_indices:
        rng.shuffle(v)
    return {cid: idxs for cid, idxs in enumerate(client_indices)}
