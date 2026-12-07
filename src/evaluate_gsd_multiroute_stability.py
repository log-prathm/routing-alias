"""Split-aware stability of all Top-M routes in Gaussian-splat dictionaries."""
import argparse
import json
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import torch
from scipy import sparse
from sklearn.metrics import adjusted_mutual_info_score, adjusted_rand_score

from evaluate_sae_stability import (
    best_match_diagnostics,
    directed_support_metrics,
    feature_occupancy,
)


DEFAULT_IMPL = Path(__file__).resolve().parent / "gsd_historical"


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoints", type=Path, nargs="+", required=True)
    parser.add_argument("--val_path", type=str, required=True)
    parser.add_argument("--impl_dir", type=Path, default=DEFAULT_IMPL)
    parser.add_argument("--max_tokens", type=int, default=100_000)
    parser.add_argument("--batch_size", type=int, default=2048)
    parser.add_argument("--min_feature_support", type=int, default=20)
    parser.add_argument("--family_size", type=int, default=4)
    parser.add_argument("--family_candidates", type=int, default=12)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--json_out", type=Path)
    return parser.parse_args()


@torch.no_grad()
def route_checkpoint(path, val, n, batch_size, impl_dir, device):
    sys.path.insert(0, str(impl_dir))
    from model_io import load_model

    model, checkpoint = load_model(path, device)
    if checkpoint["model_type"] != "gsd":
        raise ValueError(f"Expected GSD checkpoint, got {checkpoint['model_type']}: {path}")
    top_m = checkpoint["top_m"]
    all_indices = np.empty((n, top_m), dtype=np.int32)
    all_weights = np.empty((n, top_m), dtype=np.float32)
    squared_error = squared_norm = 0.0
    vector_sum = torch.zeros(checkpoint["d_model"], dtype=torch.float64, device=device)
    for start in range(0, n, batch_size):
        stop = min(n, start + batch_size)
        x = torch.from_numpy(val[start:stop].astype(np.float32)).to(device)
        x = x * checkpoint["scale"]
        reconstruction, encoding = model(x)
        all_indices[start:stop] = encoding["idx"].cpu().numpy()
        all_weights[start:stop] = encoding["w"].cpu().numpy()
        squared_error += (reconstruction - x).pow(2).sum().item()
        squared_norm += x.pow(2).sum().item()
        vector_sum += x.double().sum(0)

    rows = np.repeat(np.arange(n, dtype=np.int32), top_m)
    codes = sparse.csr_matrix(
        (all_weights.reshape(-1), (rows, all_indices.reshape(-1))),
        shape=(n, checkpoint["n_splats"]),
        dtype=np.float32,
    )
    codes.eliminate_zeros()
    binary, supports, occupancy = feature_occupancy(codes)
    result = {
        "path": str(path),
        "fvu": squared_error / squared_norm,
        "reconstruction_nmse": squared_error / squared_norm,
        "centered_fvu": squared_error / (squared_norm - vector_sum.square().sum().item() / n),
        "n_tokens": n,
        "scale": float(checkpoint["scale"]),
        "init_seed": checkpoint.get("init_seed"),
        "data_seed": checkpoint.get("data_seed"),
        "best_step": checkpoint.get("best_step"),
        "zero_weight_route_fraction": float(np.mean(all_weights == 0)),
        **occupancy,
    }
    top1 = all_indices[:, 0].copy()
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return {
        "codes": codes,
        "binary": binary,
        "supports": supports,
        "top1": top1,
        "result": result,
    }


def compare(left, right, args):
    intersections = (left["binary"].T @ right["binary"]).tocsr()
    left_support, left_matches = directed_support_metrics(
        left, right, intersections, args.min_feature_support,
        args.family_size, args.family_candidates,
    )
    right_support, right_matches = directed_support_metrics(
        right, left, intersections.T, args.min_feature_support,
        args.family_size, args.family_candidates,
    )
    return {
        "top1_ari": float(adjusted_rand_score(left["top1"], right["top1"])),
        "top1_ami": float(adjusted_mutual_info_score(left["top1"], right["top1"])),
        "left_to_right": left_support,
        "right_to_left": right_support,
        "symmetric_atomic_support_iou": (
            left_support["atomic_support_iou"]["support_weighted_mean"]
            + right_support["atomic_support_iou"]["support_weighted_mean"]
        ) / 2,
        "symmetric_family_support_iou": (
            left_support["family_support_iou"]["support_weighted_mean"]
            + right_support["family_support_iou"]["support_weighted_mean"]
        ) / 2,
        "symmetric_matched_activation_correlation": (
            left_support["matched_activation_correlation"]["support_weighted_mean"]
            + right_support["matched_activation_correlation"]["support_weighted_mean"]
        ) / 2,
        "support_best_match_diagnostics": best_match_diagnostics(
            left_matches, right_matches
        ),
    }


def main():
    args = parse_args()
    val = np.load(args.val_path, mmap_mode="r")
    n = min(len(val), args.max_tokens)
    runs = []
    for checkpoint in args.checkpoints:
        run = route_checkpoint(
            checkpoint, val, n, args.batch_size, args.impl_dir, args.device
        )
        runs.append(run)
        print("RUN", json.dumps(run["result"], sort_keys=True), flush=True)

    pairwise = []
    for i, j in combinations(range(len(runs)), 2):
        result = {
            "left": str(args.checkpoints[i]),
            "right": str(args.checkpoints[j]),
            **compare(runs[i], runs[j], args),
        }
        pairwise.append(result)
        print("PAIR", json.dumps(result, sort_keys=True), flush=True)

    keys = [
        "top1_ari", "top1_ami", "symmetric_atomic_support_iou",
        "symmetric_family_support_iou", "symmetric_matched_activation_correlation",
    ]
    summary = {
        "n_tokens": n,
        "min_feature_support": args.min_feature_support,
        "family_size": args.family_size,
        "runs": [run["result"] for run in runs],
        "pairwise": pairwise,
        **{f"mean_{key}": float(np.mean([pair[key] for pair in pairwise])) for key in keys},
    }
    print("SUMMARY", json.dumps(summary, sort_keys=True), flush=True)
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
