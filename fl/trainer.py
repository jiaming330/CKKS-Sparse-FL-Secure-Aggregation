from pathlib import Path
from typing import Dict, List, Optional, Tuple
import json
import numpy as np
import pandas as pd
import torch

from data import load_dataset, get_targets, make_subset, dirichlet_partition
from models import build_model
from utils.seed import set_seed
from utils.flatten import clone_state_dict, add_vector_delta_to_state, layer_slices, weighted_average_vectors, state_dict_to_vector
from sparsification import select_global_topk_packs, select_balanced_layer_aware_packs, apply_pack_mask, StableErrorFeedback, num_packs
from sparsification.pack_topk import sparsification_error
from crypto import PackedCKKSAggregator
from .client import FLClient
from .metrics import evaluate


ADAPTIVE_EF_METHODS = {
    "balanced_ef_localcos",
    "balanced_ef_globalcos",
    "balanced_ef_hybrid",
    "balanced_ef_anchor_local_05_10",
    "balanced_ef_anchor_local_06_10",
    "balanced_ef_calib_local08",
    "balanced_ef_anchor_lhybrid_06_10",
    "balanced_ef_calib_lhybrid08",
    "balanced_ef_boost_local_08_10",
    "balanced_ef_softboost_local_08_095",
    "balanced_ef_veto_local_08_06",
    "balanced_ef_boost_veto_local_08_10",
    "balanced_ef_packwise_softboost_08_09",
    "balanced_ef_packwise_softboost_08_095",
    "balanced_ef_packwise_softboost_08_0925",
    "balanced_ef_packwise_softboost_085_095",
    "balanced_ef_late_packwise_softboost_08_095",
    "balanced_ef_packwise_magboost_08_09",
    "balanced_ef_packwise_veto_softboost_08_09",
    "balanced_ef_packwise_selective_boost_08_09",
}
EF_METHODS = {"balanced_ef"} | ADAPTIVE_EF_METHODS


def resolve_device(name: str) -> str:
    if name == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return name


def _select_clients(num_clients: int, fraction: float, rng: np.random.Generator) -> List[int]:
    k = max(1, int(round(num_clients * fraction)))
    return sorted(rng.choice(np.arange(num_clients), size=k, replace=False).tolist())


def _safe_cosine(a: Optional[torch.Tensor], b: Optional[torch.Tensor], eps: float = 1e-12) -> float:
    if a is None or b is None:
        return 0.0
    a = a.detach().cpu().float()
    b = b.detach().cpu().float()
    if a.numel() != b.numel():
        return 0.0
    denom = torch.linalg.vector_norm(a, ord=2) * torch.linalg.vector_norm(b, ord=2) + eps
    if float(denom.item()) <= eps:
        return 0.0
    return float((torch.dot(a.reshape(-1), b.reshape(-1)) / denom).item())


def _method_to_ef_mode(method: str) -> str:
    if method == "balanced_ef":
        return "fixed"
    if method == "balanced_ef_localcos":
        return "localcos"
    if method == "balanced_ef_globalcos":
        return "globalcos"
    if method == "balanced_ef_hybrid":
        return "hybrid"
    if method == "balanced_ef_anchor_local_05_10":
        return "anchored_local_05_10"
    if method == "balanced_ef_anchor_local_06_10":
        return "anchored_local_06_10"
    if method == "balanced_ef_calib_local08":
        return "calibrated_local08"
    if method == "balanced_ef_anchor_lhybrid_06_10":
        return "anchored_lhybrid_06_10"
    if method == "balanced_ef_calib_lhybrid08":
        return "calibrated_lhybrid08"
    if method == "balanced_ef_boost_local_08_10":
        return "boost_local_08_10"
    if method == "balanced_ef_softboost_local_08_095":
        return "softboost_local_08_095"
    if method == "balanced_ef_veto_local_08_06":
        return "veto_local_08_06"
    if method == "balanced_ef_boost_veto_local_08_10":
        return "boost_veto_local_08_10"
    if method == "balanced_ef_packwise_softboost_08_09":
        return "packwise_softboost_08_09"
    if method == "balanced_ef_packwise_softboost_08_095":
        return "packwise_softboost_08_095"
    if method == "balanced_ef_packwise_softboost_08_0925":
        return "packwise_softboost_08_0925"
    if method == "balanced_ef_packwise_softboost_085_095":
        return "packwise_softboost_085_095"
    if method == "balanced_ef_late_packwise_softboost_08_095":
        return "late_packwise_softboost_08_095"
    if method == "balanced_ef_packwise_magboost_08_09":
        return "packwise_magboost_08_09"
    if method == "balanced_ef_packwise_veto_softboost_08_09":
        return "packwise_veto_softboost_08_09"
    if method == "balanced_ef_packwise_selective_boost_08_09":
        return "packwise_selective_boost_08_09"
    raise ValueError(f"Method does not use error feedback: {method}")


def _select_sparse_update(
    method: str,
    update_vec: torch.Tensor,
    reference_state,
    layer_ranges,
    pack_size: int,
    keep_ratio: float,
    ef: StableErrorFeedback = None,
    client_id: int = 0,
    previous_global_update: Optional[torch.Tensor] = None,
    global_stability: float = 0.0,
    round_idx: int = 0,
) -> Tuple[List[int], torch.Tensor, float, float, Dict[str, float]]:
    raw_vec = update_vec.detach().cpu().float()
    working_vec = raw_vec
    residual_norm = 0.0
    ef_stats: Dict[str, float] = {}

    if method in EF_METHODS:
        if ef is None:
            raise ValueError(f"{method} requires a StableErrorFeedback instance.")
        working_vec = ef.compensate(
            client_id,
            raw_vec,
            mode=_method_to_ef_mode(method),
            previous_global_update=previous_global_update,
            global_stability=global_stability,
            pack_size=pack_size,
            round_idx=round_idx,
        )

    if method == "fedavg":
        selected = list(range(num_packs(raw_vec.numel(), pack_size)))
        sparse_vec = raw_vec
    elif method == "global_topk":
        selected = select_global_topk_packs(working_vec, pack_size, keep_ratio)
        sparse_vec = apply_pack_mask(working_vec, selected, pack_size)
    elif method in {"balanced"} | EF_METHODS:
        selected = select_balanced_layer_aware_packs(working_vec, layer_ranges, pack_size, keep_ratio)
        sparse_vec = apply_pack_mask(working_vec, selected, pack_size)
    else:
        raise ValueError(f"Unsupported method: {method}")

    if method in EF_METHODS:
        residual = ef.update(client_id, raw_vec, working_vec, sparse_vec)
        residual_norm = float(torch.linalg.vector_norm(residual, ord=2).item())
        ef_stats = ef.last_stats(client_id)

    return selected, sparse_vec, sparsification_error(working_vec, sparse_vec), residual_norm, ef_stats


def run_experiment(
    config: Dict,
    method: str = "fedavg",
    keep_ratio: float = None,
    rounds: int = None,
    use_ckks: bool = False,
    residual_decay: float = None,
    residual_clip_factor: float = None,
    residual_tau: float = None,
) -> pd.DataFrame:
    seed = int(config.get("seed", 42))
    set_seed(seed)
    rng = np.random.default_rng(seed)
    device = resolve_device(config["training"].get("device", "auto"))

    train_set, test_set, num_classes = load_dataset(config["dataset"]["name"], config["dataset"]["data_dir"])
    labels = get_targets(train_set).numpy()
    partitions = dirichlet_partition(labels, int(config["dataset"]["num_clients"]), float(config["dataset"].get("noniid_alpha", 0.5)), seed=seed)

    clients = [
        FLClient(
            cid,
            make_subset(train_set, partitions[cid]),
            config["model"]["name"],
            num_classes,
            device,
            int(config["training"]["batch_size"]),
            float(config["training"]["lr"]),
            int(config["training"]["local_epochs"]),
        )
        for cid in range(int(config["dataset"]["num_clients"]))
    ]

    model = build_model(config["model"]["name"], num_classes=num_classes).to(device)
    global_state = clone_state_dict(model.cpu().state_dict())
    ranges = layer_slices(global_state)
    pack_size = int(config["sparsification"].get("pack_size", 4096))
    keep_ratio = float(keep_ratio if keep_ratio is not None else config["sparsification"].get("keep_ratio", 0.1))
    rounds = int(rounds if rounds is not None else config["training"].get("rounds", 50))
    residual_decay = float(residual_decay if residual_decay is not None else config["sparsification"].get("residual_decay", 0.5))
    residual_clip_factor = float(residual_clip_factor if residual_clip_factor is not None else config["sparsification"].get("residual_clip_factor", 1.0))
    residual_tau = float(residual_tau if residual_tau is not None else config["sparsification"].get("residual_tau", 1.0))
    ef = StableErrorFeedback(residual_decay, residual_clip_factor, tau=residual_tau)

    aggregator = PackedCKKSAggregator(
        pack_size=pack_size,
        measured_full_update_mb=float(config.get("ckks", {}).get("measured_full_update_mb", 92.45)),
        use_real_tenseal=False,
        poly_modulus_degree=int(config.get("ckks", {}).get("poly_modulus_degree", 8192)),
        global_scale=float(config.get("ckks", {}).get("global_scale", 2 ** 40)),
        coeff_mod_bit_sizes=config.get("ckks", {}).get("coeff_mod_bit_sizes", [60, 40, 40, 60]),
    )

    previous_global_update: Optional[torch.Tensor] = None
    previous_previous_global_update: Optional[torch.Tensor] = None

    logs = []
    for rnd in range(1, rounds + 1):
        global_stability = max(0.0, _safe_cosine(previous_global_update, previous_previous_global_update))

        selected_clients = _select_clients(len(clients), float(config["training"].get("client_fraction", 0.5)), rng)
        updates = [clients[cid].local_train(global_state) for cid in selected_clients]
        total_samples = sum(u.num_samples for u in updates)
        weights = [u.num_samples / total_samples for u in updates]

        selected_pack_sets, sparse_vectors, sparse_errs, residual_norms = [], [], [], []
        gammas, local_scores, global_scores, mag_gates = [], [], [], []
        gamma_mins, gamma_maxs, gamma_stds, pack_active_ratios = [], [], [], []
        for update in updates:
            selected, sparse_vec, err, res_norm, ef_stats = _select_sparse_update(
                method,
                update.vector,
                global_state,
                ranges,
                pack_size,
                keep_ratio,
                ef,
                update.client_id,
                previous_global_update=previous_global_update,
                global_stability=global_stability,
                round_idx=rnd,
            )
            selected_pack_sets.append(selected)
            sparse_vectors.append(sparse_vec)
            sparse_errs.append(err)
            residual_norms.append(res_norm)
            if ef_stats:
                gammas.append(float(ef_stats.get("gamma", 0.0)))
                local_scores.append(float(ef_stats.get("local_score", 0.0)))
                global_scores.append(float(ef_stats.get("global_score", 0.0)))
                mag_gates.append(float(ef_stats.get("magnitude_gate", 0.0)))
                gamma_mins.append(float(ef_stats.get("gamma_min", ef_stats.get("gamma", 0.0))))
                gamma_maxs.append(float(ef_stats.get("gamma_max", ef_stats.get("gamma", 0.0))))
                gamma_stds.append(float(ef_stats.get("gamma_std", 0.0)))
                pack_active_ratios.append(float(ef_stats.get("pack_active_ratio", 0.0)))

        if use_ckks:
            agg_info = aggregator.aggregate_sparse_vectors([u.vector for u in updates], weights, selected_pack_sets)
            agg_vec = weighted_average_vectors(sparse_vectors, weights)  # same semantics, deterministic and fast
            mean_comm = float(agg_info["mean_comm_MB"])
            mean_upload_ratio = float(agg_info["mean_upload_ratio"])
            ckks_err = 0.0
        else:
            agg_vec = weighted_average_vectors(sparse_vectors, weights)
            mean_upload_ratio = float(np.mean([len(s) for s in selected_pack_sets])) / max(num_packs(agg_vec.numel(), pack_size), 1)
            mean_comm = 0.0
            ckks_err = 0.0

        previous_previous_global_update = previous_global_update
        previous_global_update = agg_vec.detach().cpu().float().clone()

        global_state = add_vector_delta_to_state(global_state, agg_vec)
        model.load_state_dict(global_state, strict=True)
        model.to(device)
        metrics = evaluate(model, test_set, int(config["training"]["batch_size"]), device)
        model.cpu()

        row = {
            "round": rnd,
            "method": method,
            "use_ckks": int(use_ckks),
            "keep_ratio": keep_ratio,
            "selected_clients": ",".join(map(str, selected_clients)),
            "test_accuracy": metrics["test_accuracy"],
            "test_loss": metrics["test_loss"],
            "mean_train_loss": float(np.mean([u.train_loss for u in updates])),
            "mean_upload_ratio": mean_upload_ratio,
            "mean_comm_MB": mean_comm,
            "mean_sparse_err": float(np.mean(sparse_errs)),
            "mean_ckks_err": ckks_err,
            "mean_residual_norm": float(np.mean(residual_norms)) if residual_norms else 0.0,
            "max_residual_norm": float(np.max(residual_norms)) if residual_norms else 0.0,
            "mean_adaptive_gamma": float(np.mean(gammas)) if gammas else (residual_decay if method in EF_METHODS else 0.0),
            "mean_local_score": float(np.mean(local_scores)) if local_scores else 0.0,
            "mean_global_score": float(np.mean(global_scores)) if global_scores else 0.0,
            "mean_magnitude_gate": float(np.mean(mag_gates)) if mag_gates else 0.0,
            "global_stability": float(global_stability),
            "mean_gamma_min": float(np.mean(gamma_mins)) if gamma_mins else 0.0,
            "mean_gamma_max": float(np.mean(gamma_maxs)) if gamma_maxs else 0.0,
            "mean_gamma_std": float(np.mean(gamma_stds)) if gamma_stds else 0.0,
            "mean_pack_active_ratio": float(np.mean(pack_active_ratios)) if pack_active_ratios else 0.0,
        }
        logs.append(row)
        gamma_text = f" | gamma={row['mean_adaptive_gamma']:.3f}" if method in EF_METHODS else ""
        print(f"Round {rnd:03d} | method={method} | acc={metrics['test_accuracy']:.4f} | upload={mean_upload_ratio:.4f} | comm={mean_comm:.2f} MB{gamma_text}")

    df = pd.DataFrame(logs)
    out_dir = Path(config["logging"].get("result_dir", "./results"))
    out_dir.mkdir(parents=True, exist_ok=True)
    exp_name = config["logging"].get("experiment_name", "experiment")
    tag = f"{exp_name}_{method}_kr{keep_ratio}_decay{residual_decay}_clip{residual_clip_factor}_tau{residual_tau}_{'ckks' if use_ckks else 'plain'}"
    df.to_csv(out_dir / f"{tag}_round_logs.csv", index=False, encoding="utf-8-sig")
    summary = {
        "method": method,
        "use_ckks": bool(use_ckks),
        "keep_ratio": keep_ratio,
        "rounds": rounds,
        "final_acc": float(df["test_accuracy"].iloc[-1]),
        "best_acc": float(df["test_accuracy"].max()),
        "mean_comm_MB": float(df["mean_comm_MB"].mean()),
        "mean_upload_ratio": float(df["mean_upload_ratio"].mean()),
        "mean_adaptive_gamma_last5": float(df["mean_adaptive_gamma"].tail(5).mean()),
        "mean_global_stability_last5": float(df["global_stability"].tail(5).mean()),
    }
    with open(out_dir / f"{tag}_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    return df
