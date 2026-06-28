"""
Dense gamma sensitivity sweep for CKKS sparse FL residual decay.

This script runs:
- datasets: MNIST, Fashion-MNIST
- keep_ratio: 0.10, 0.25
- residual_decay gamma: 0, 0.25, 0.5, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 1.0
- seeds: 42, 43, 44, 45, 46
- rounds: 50

Total runs: 12 * 2 * 2 * 5 = 240 runs.
Total FL communication rounds: 240 * 50 = 12,000 rounds.

Run from project root:
    python -u experiments/run_gamma_sweep_5seeds_dense.py

Recommended on PowerShell:
    python -u experiments/run_gamma_sweep_5seeds_dense.py *>&1 | Tee-Object gamma_sweep_dense_console.log
"""

from pathlib import Path
import sys
import traceback
import yaml
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fl import run_experiment


# ===================== sweep settings =====================
GAMMAS = [0.0, 0.25, 0.5, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 1.0]
KEEP_RATIOS = [0.10, 0.25]
SEEDS = [42, 43, 44, 45, 46]
ROUNDS = 50

DATASETS = {
    "MNIST": "configs/mnist_partial.yaml",
    "Fashion-MNIST": "configs/fmnist_partial.yaml",
}

METHOD = "balanced_ef"
USE_CKKS = True
RESIDUAL_CLIP_FACTOR = 1.0

OUT_ROOT = ROOT / "results" / "gamma_sweep_dense_5seeds"
RAW_DIR = OUT_ROOT / "raw"
OUT_ROOT.mkdir(parents=True, exist_ok=True)
RAW_DIR.mkdir(parents=True, exist_ok=True)

RUNS_CSV = OUT_ROOT / "gamma_sweep_dense_runs.csv"
AGG_CSV = OUT_ROOT / "gamma_sweep_dense_aggregate.csv"
BEST_CSV = OUT_ROOT / "gamma_sweep_dense_best_by_dataset_keep_ratio.csv"
ERROR_LOG = OUT_ROOT / "errors.log"


def gamma_tag(gamma: float) -> str:
    return f"g{str(gamma).replace('.', 'p')}"


def load_config(config_rel_path: str) -> dict:
    config_path = ROOT / config_rel_path
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def already_done(dataset: str, keep_ratio: float, gamma: float, seed: int) -> bool:
    if not RUNS_CSV.exists():
        return False
    try:
        df = pd.read_csv(RUNS_CSV)
        cond = (
            (df["dataset"] == dataset)
            & (df["keep_ratio"].round(4) == round(keep_ratio, 4))
            & (df["residual_decay"].round(4) == round(gamma, 4))
            & (df["seed"] == seed)
        )
        return bool(cond.any())
    except Exception:
        return False


def append_run(row: dict) -> None:
    row_df = pd.DataFrame([row])
    if RUNS_CSV.exists():
        row_df.to_csv(RUNS_CSV, mode="a", header=False, index=False, encoding="utf-8-sig")
    else:
        row_df.to_csv(RUNS_CSV, index=False, encoding="utf-8-sig")


def save_aggregate() -> None:
    if not RUNS_CSV.exists():
        return

    df = pd.read_csv(RUNS_CSV)
    if df.empty:
        return

    group_cols = ["dataset", "keep_ratio", "residual_decay", "method"]
    agg = (
        df.groupby(group_cols)
        .agg(
            n_runs=("seed", "count"),
            final_acc_mean=("final_acc", "mean"),
            final_acc_std=("final_acc", "std"),
            best_acc_mean=("best_acc", "mean"),
            mean_acc_last5_mean=("mean_acc_last5", "mean"),
            mean_comm_MB=("mean_comm_MB", "mean"),
            comm_reduction=("comm_reduction", "mean"),
            mean_upload_ratio=("mean_upload_ratio", "mean"),
            mean_residual_norm_last5=("mean_residual_norm_last5", "mean"),
            max_residual_norm_last5=("max_residual_norm_last5", "mean"),
        )
        .reset_index()
        .sort_values(["dataset", "keep_ratio", "residual_decay"])
    )

    agg.to_csv(AGG_CSV, index=False, encoding="utf-8-sig")

    # Best gamma under each dataset/keep-ratio by final_acc_mean; use last5 and std as helpful context.
    finished = agg[agg["n_runs"] == len(SEEDS)].copy()
    if not finished.empty:
        best_rows = []
        for (dataset, keep_ratio), part in finished.groupby(["dataset", "keep_ratio"]):
            part = part.sort_values(
                ["final_acc_mean", "mean_acc_last5_mean", "final_acc_std"],
                ascending=[False, False, True],
            )
            best_rows.append(part.iloc[0])
        best = pd.DataFrame(best_rows)
        best.to_csv(BEST_CSV, index=False, encoding="utf-8-sig")

    print("\n" + "=" * 120)
    print("Current aggregate results:")
    print(agg.to_string(index=False))
    if BEST_CSV.exists():
        print(f"\nBest-by-setting CSV: {BEST_CSV}")
    print(f"Aggregate CSV      : {AGG_CSV}")
    print("=" * 120 + "\n")


def main() -> None:
    total_runs = len(GAMMAS) * len(KEEP_RATIOS) * len(SEEDS) * len(DATASETS)
    total_rounds = total_runs * ROUNDS

    print("=" * 120)
    print("Dense gamma sensitivity sweep started.")
    print(f"GAMMAS        = {GAMMAS}")
    print(f"KEEP_RATIOS   = {KEEP_RATIOS}")
    print(f"SEEDS         = {SEEDS}")
    print(f"ROUNDS/run    = {ROUNDS}")
    print(f"Total runs    = {total_runs}")
    print(f"Total rounds  = {total_rounds}")
    print(f"OUT_ROOT      = {OUT_ROOT}")
    print("=" * 120)

    current = 0
    for dataset_name, config_path in DATASETS.items():
        for keep_ratio in KEEP_RATIOS:
            for gamma in GAMMAS:
                for seed in SEEDS:
                    current += 1
                    if already_done(dataset_name, keep_ratio, gamma, seed):
                        print(f"[SKIP {current}/{total_runs}] dataset={dataset_name} kr={keep_ratio} gamma={gamma} seed={seed}")
                        continue

                    print("\n" + "-" * 120)
                    print(f"[RUN {current}/{total_runs}] dataset={dataset_name} keep_ratio={keep_ratio} gamma={gamma} seed={seed}")
                    print("-" * 120)

                    try:
                        config = load_config(config_path)
                        config["seed"] = int(seed)
                        config["dataset"]["data_dir"] = str(ROOT / "datasets")
                        config["logging"]["result_dir"] = str(RAW_DIR)
                        config["logging"]["experiment_name"] = (
                            f"{dataset_name.replace('-', '').lower()}_"
                            f"kr{str(keep_ratio).replace('.', 'p')}_"
                            f"{gamma_tag(gamma)}_"
                            f"seed{seed}"
                        )

                        df = run_experiment(
                            config=config,
                            method=METHOD,
                            keep_ratio=keep_ratio,
                            rounds=ROUNDS,
                            use_ckks=USE_CKKS,
                            residual_decay=gamma,
                            residual_clip_factor=RESIDUAL_CLIP_FACTOR,
                        )

                        full_comm_mb = float(config.get("ckks", {}).get("measured_full_update_mb", 92.45))
                        mean_comm_mb = float(df["mean_comm_MB"].mean())
                        comm_reduction = 1.0 - mean_comm_mb / full_comm_mb if full_comm_mb > 0 else 0.0

                        row = {
                            "dataset": dataset_name,
                            "keep_ratio": keep_ratio,
                            "residual_decay": gamma,
                            "seed": seed,
                            "method": METHOD,
                            "rounds": ROUNDS,
                            "final_acc": float(df["test_accuracy"].iloc[-1]),
                            "best_acc": float(df["test_accuracy"].max()),
                            "mean_acc_last5": float(df["test_accuracy"].tail(5).mean()),
                            "mean_comm_MB": mean_comm_mb,
                            "comm_reduction": comm_reduction,
                            "mean_upload_ratio": float(df["mean_upload_ratio"].mean()),
                            "mean_residual_norm_last5": float(df["mean_residual_norm"].tail(5).mean()),
                            "max_residual_norm_last5": float(df["max_residual_norm"].tail(5).mean()),
                        }

                        append_run(row)
                        print(
                            "[DONE] "
                            f"final_acc={row['final_acc']:.5f}, "
                            f"best_acc={row['best_acc']:.5f}, "
                            f"last5={row['mean_acc_last5']:.5f}, "
                            f"mean_residual_norm_last5={row['mean_residual_norm_last5']:.2f}"
                        )
                        save_aggregate()

                    except Exception as exc:
                        msg = (
                            f"\n[ERROR] dataset={dataset_name}, keep_ratio={keep_ratio}, "
                            f"gamma={gamma}, seed={seed}\n{repr(exc)}\n"
                            f"{traceback.format_exc()}\n"
                        )
                        print(msg)
                        with open(ERROR_LOG, "a", encoding="utf-8") as f:
                            f.write(msg)

    print("\n" + "=" * 120)
    print("Dense gamma sensitivity sweep finished.")
    print(f"Runs CSV      : {RUNS_CSV}")
    print(f"Aggregate CSV : {AGG_CSV}")
    print(f"Best CSV      : {BEST_CSV}")
    print(f"Error log     : {ERROR_LOG}")
    print("=" * 120)


if __name__ == "__main__":
    main()
