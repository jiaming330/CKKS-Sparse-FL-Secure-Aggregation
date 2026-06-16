from typing import Tuple
import torch
from torch.utils.data import Dataset, Subset
from torchvision import datasets, transforms


def load_dataset(name: str, data_dir: str) -> Tuple[Dataset, Dataset, int]:
    """Load MNIST or Fashion-MNIST with standard normalization."""
    key = name.upper().replace("_", "-")
    if key == "MNIST":
        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.1307,), (0.3081,)),
        ])
        train_set = datasets.MNIST(data_dir, train=True, download=True, transform=transform)
        test_set = datasets.MNIST(data_dir, train=False, download=True, transform=transform)
        return train_set, test_set, 10

    if key in {"FASHION-MNIST", "FASHIONMNIST", "FMNIST"}:
        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.2860,), (0.3530,)),
        ])
        train_set = datasets.FashionMNIST(data_dir, train=True, download=True, transform=transform)
        test_set = datasets.FashionMNIST(data_dir, train=False, download=True, transform=transform)
        return train_set, test_set, 10

    raise ValueError(f"Unsupported dataset: {name}")


def get_targets(dataset: Dataset) -> torch.Tensor:
    if hasattr(dataset, "targets"):
        return torch.as_tensor(dataset.targets, dtype=torch.long)
    raise ValueError("Dataset does not expose targets.")


def make_subset(dataset: Dataset, indices):
    return Subset(dataset, list(map(int, indices)))
