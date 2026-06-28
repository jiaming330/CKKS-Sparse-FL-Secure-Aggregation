from pathlib import Path
import sys
import traceback
import yaml
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fl import run_experiment

# ============================================================
# Adaptive EF V5 refined pack-wise experiment
# ============================================================
# Goal:
#   Continue from V4 results. Test whether refined pack-wise adaptive EF can
#   further improve over fixed gamma=0.8 and V4 packwise_softboost_08_095.
#
# Scope:
#   MNIST, keep_ratio in {0.10, 0.25}, 5 seeds.
#   5 methods x 2 keep-ratios x 5 seeds = 50 runs.
#
# Notes:
#   - packwise_softboost_08_0925: softer upper bound than 0.95.
#   - packwise_softboost_085_095: stronger lower bound, tests whether more
#     residual replay is beneficial.
#   - late_packwise_softboost_08_095: first 10 rounds use fixed08, then
#     enable pack-wise softboost; tests stage-aware residual replay.
# ============================================================

METHOD_SPECS = [
    {"tag": "fixed08", "method": "balanced_ef", "residual_decay": 0.8, "residual_tau": 1.0},
    {"tag": "packwise_softboost_08_095", "method": "balanced_ef_packwise_softboost_08_095", "residual_decay": 0.0, "residual_tau": 1.0},
    {"tag": "packwise_softboost_08_0925", "method": "balanced_ef_packwise_softboost_08_0925", "residual_decay": 0.0, "residual_tau": 1.0},
    {"tag": "packwise_softboost_085_095", "method": "balanced_ef_packwise_softboost_085_095", "residual_decay": 0.0, "residual_tau": 1.0},
    {"tag": "late_packwise_softboost_08_095", "method": "balanced_ef_late_packwise_softboost_08_095", "residual_decay": 0.0, "residual_tau": 1.0},
]

KEEP_RATIOS = [0.10, 0.25]
SEEDS = [42, 43, 44, 45, 46]
ROUNDS = 50
DATASETS = {"MNIST": "configs/mnist_partial.yaml"}
USE_CKKS = True
RESIDUAL_CLIP_FACTOR = 1.0

OUT_ROOT = ROOT / "results" / "adaptive_ef_v5_packwise_refined"
RAW_DIR = OUT_ROOT / "raw"
OUT_ROOT.mkdir(parents=True, exist_ok=True)
RAW_DIR.mkdir(parents=True, exist_ok=True)

RUNS_CSV = OUT_ROOT / "adaptive_ef_v5_packwise_refined_runs.csv"
AGG_CSV = OUT_ROOT / "adaptive_ef_v5_packwise_refined_aggregate.csv"
BEST_CSV = OUT_ROOT / "adaptive_ef_v5_packwise_refined_best_by_dataset_keep_ratio.csv"
ERROR_LOG = OUT_ROOT / "errors.log"


def load_config(config_rel_path: str) -> dict:
    with open(ROOT / config_rel_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def already_done(dataset: str, keep_ratio: float, tag: str, seed: int) -> bool:
    if not RUNS_CSV.exists():
        return False
    try:
        df = pd.read_csv(RUNS_CSV)
        cond = (
            (df["dataset"] == dataset)
            & (df["keep_ratio"].round(4) == round(keep_ratio, 4))
            & (df["method_tag"] == tag)
            & (df["seed"] == seed)
        )
        return bool(cond.any())
    except Exception:
        return False


def append_run(row: dict):
    row_df = pd.DataFrame([row])
    if RUNS_CSV.exists():
        row_df.to_csv(RUNS_CSV, mode="a", header=False, index=False, encoding="utf-8-sig")
    else:
        row_df.to_csv(RUNS_CSV, index=False, encoding="utf-8-sig")


def save_aggregate():
    if not RUNS_CSV.exists():
        return
    df = pd.read_csv(RUNS_CSV)
    if df.empty:
        return

    group_cols = ["dataset", "keep_ratio", "method_tag", "method", "residual_decay", "residual_tau"]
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
            mean_residual_norm_last5=("mean_residual_norm_last5", "mean"),
            max_residual_norm_last5=("max_residual_norm_last5", "mean"),
            mean_adaptive_gamma_last5=("mean_adaptive_gamma_last5", "mean"),
            mean_gamma_min_last5=("mean_gamma_min_last5", "mean"),
            mean_gamma_max_last5=("mean_gamma_max_last5", "mean"),
            mean_gamma_std_last5=("mean_gamma_std_last5", "mean"),
            mean_pack_active_ratio_last5=("mean_pack_active_ratio_last5", "mean"),
            mean_local_score_last5=("mean_local_score_last5", "mean"),
        )
        .reset_index()
        .sort_values(["dataset", "keep_ratio", "final_acc_mean"], ascending=[True, True, False])
    )
    agg.to_csv(AGG_CSV, index=False, encoding="utf-8-sig")

    best = (
        agg.sort_values(["dataset", "keep_ratio", "final_acc_mean"], ascending=[True, True, False])
        .groupby(["dataset", "keep_ratio"], as_index=False)
        .head(1)
    )
    best.to_csv(BEST_CSV, index=False, encoding="utf-8-sig")

    print("\n" + "=" * 120)
    print("Current aggregate results:")
    cols = [
        "dataset", "keep_ratio", "method_tag", "n_runs", "final_acc_mean", "final_acc_std",
        "best_acc_mean", "mean_acc_last5_mean", "mean_adaptive_gamma_last5",
        "mean_gamma_min_last5", "mean_gamma_max_last5", "mean_gamma_std_last5", "mean_pack_active_ratio_last5"
    ]
    print(agg[cols].to_string(index=False))
    print(f"\nAggregate CSV: {AGG_CSV}")
    print(f"Best CSV     : {BEST_CSV}")
    print("=" * 120 + "\n")


def main():
    total = len(METHOD_SPECS) * len(KEEP_RATIOS) * len(SEEDS) * len(DATASETS)
    current = 0
    print("=" * 120)
    print("Adaptive EF V5 refined pack-wise experiment started.")
    print(f"METHODS      = {[m['tag'] for m in METHOD_SPECS]}")
    print(f"DATASETS     = {list(DATASETS.keys())}")
    print(f"KEEP_RATIOS  = {KEEP_RATIOS}")
    print(f"SEEDS        = {SEEDS}")
    print(f"ROUNDS/run   = {ROUNDS}")
    print(f"Total runs   = {total}")
    print(f"Total rounds = {total * ROUNDS}")
    print(f"OUT_ROOT     = {OUT_ROOT}")
    print("=" * 120)

    for dataset_name, config_path in DATASETS.items():
        for keep_ratio in KEEP_RATIOS:
            for spec in METHOD_SPECS:
                for seed in SEEDS:
                    current += 1
                    tag = spec["tag"]
                    method = spec["method"]
                    residual_decay = float(spec["residual_decay"])
                    residual_tau = float(spec["residual_tau"])
                    if already_done(dataset_name, keep_ratio, tag, seed):
                        print(f"[SKIP {current}/{total}] {dataset_name} kr={keep_ratio} method={tag} seed={seed}")
                        continue
                    print("\n" + "-" * 120)
                    print(f"[RUN {current}/{total}] dataset={dataset_name} keep_ratio={keep_ratio} method={tag} seed={seed}")
                    print("-" * 120)
                    try:
                        config = load_config(config_path)
                        config["seed"] = int(seed)
                        config["dataset"]["data_dir"] = str(ROOT / "datasets")
                        config["logging"]["result_dir"] = str(RAW_DIR)
                        config["logging"]["experiment_name"] = (
                            f"{dataset_name.replace('-', '').lower()}_"
                            f"kr{str(keep_ratio).replace('.', '')}_"
                            f"{tag}_seed{seed}"
                        )
                        df = run_experiment(
                            config=config,
                            method=method,
                            keep_ratio=keep_ratio,
                            rounds=ROUNDS,
                            use_ckks=USE_CKKS,
                            residual_decay=residual_decay,
                            residual_clip_factor=RESIDUAL_CLIP_FACTOR,
                            residual_tau=residual_tau,
                        )
                        full_comm_mb = float(config.get("ckks", {}).get("measured_full_update_mb", 92.45))
                        mean_comm_mb = float(df["mean_comm_MB"].mean())
                        comm_reduction = 1.0 - mean_comm_mb / full_comm_mb if full_comm_mb > 0 else 0.0
                        row = {
                            "dataset": dataset_name,
                            "keep_ratio": keep_ratio,
                            "method_tag": tag,
                            "method": method,
                            "residual_decay": residual_decay,
                            "residual_tau": residual_tau,
                            "seed": seed,
                            "rounds": ROUNDS,
                            "final_acc": float(df["test_accuracy"].iloc[-1]),
                            "best_acc": float(df["test_accuracy"].max()),
                            "mean_acc_last5": float(df["test_accuracy"].tail(5).mean()),
                            "mean_comm_MB": mean_comm_mb,
                            "comm_reduction": comm_reduction,
                            "mean_upload_ratio": float(df["mean_upload_ratio"].mean()),
                            "mean_residual_norm_last5": float(df["mean_residual_norm"].tail(5).mean()),
                            "max_residual_norm_last5": float(df["max_residual_norm"].tail(5).mean()),
                            "mean_adaptive_gamma_last5": float(df["mean_adaptive_gamma"].tail(5).mean()),
                            "mean_gamma_min_last5": float(df["mean_gamma_min"].tail(5).mean()),
                            "mean_gamma_max_last5": float(df["mean_gamma_max"].tail(5).mean()),
                            "mean_gamma_std_last5": float(df["mean_gamma_std"].tail(5).mean()),
                            "mean_pack_active_ratio_last5": float(df["mean_pack_active_ratio"].tail(5).mean()),
                            "mean_local_score_last5": float(df["mean_local_score"].tail(5).mean()),
                        }
                        append_run(row)
                        print(
                            f"[DONE] final_acc={row['final_acc']:.5f}, best_acc={row['best_acc']:.5f}, "
                            f"last5={row['mean_acc_last5']:.5f}, gamma_last5={row['mean_adaptive_gamma_last5']:.3f}"
                        )
                        save_aggregate()
                    except Exception as e:
                        msg = f"\n[ERROR] dataset={dataset_name}, keep_ratio={keep_ratio}, method={tag}, seed={seed}\n{repr(e)}\n{traceback.format_exc()}\n"
                        print(msg)
                        with open(ERROR_LOG, "a", encoding="utf-8") as f:
                            f.write(msg)
    print("\n" + "=" * 120)
    print("Adaptive EF V5 refined pack-wise experiment finished.")
    print(f"Runs CSV      : {RUNS_CSV}")
    print(f"Aggregate CSV : {AGG_CSV}")
    print(f"Best CSV      : {BEST_CSV}")
    print(f"Error log     : {ERROR_LOG}")
    print("=" * 120)


if __name__ == "__main__":
    main()
