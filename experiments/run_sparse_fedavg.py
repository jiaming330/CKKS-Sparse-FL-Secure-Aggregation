import argparse
from pathlib import Path
import sys
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fl import run_experiment


def main():
    parser = argparse.ArgumentParser(description="Run CKKS-based sparse federated learning experiments.")
    parser.add_argument("--config", type=str, default="configs/mnist_partial.yaml")
    parser.add_argument("--method", type=str, default="fedavg", choices=["fedavg", "global_topk", "balanced", "balanced_ef"])
    parser.add_argument("--keep-ratio", type=float, default=None)
    parser.add_argument("--rounds", type=int, default=None)
    parser.add_argument("--use-ckks", action="store_true")
    parser.add_argument("--residual-decay", type=float, default=None)
    parser.add_argument("--residual-clip-factor", type=float, default=None)
    args = parser.parse_args()

    config_path = ROOT / args.config
    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    run_experiment(
        config=config,
        method=args.method,
        keep_ratio=args.keep_ratio,
        rounds=args.rounds,
        use_ckks=args.use_ckks,
        residual_decay=args.residual_decay,
        residual_clip_factor=args.residual_clip_factor,
    )


if __name__ == "__main__":
    main()
