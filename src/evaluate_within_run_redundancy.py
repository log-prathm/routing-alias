"""Measure whether learned units have interchangeable siblings in one run.

Cross-seed nearest-neighbor scores can look strong when dictionaries contain
redundant units. This audit removes the trivial self match and asks how closely
each unit's held-out firing support is reproduced by another unit in the same
checkpoint.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from scipy import sparse
from scipy.sparse.csgraph import connected_components

from evaluate_gsd_multiroute_stability import route_checkpoint as route_gsd
from evaluate_sae_stability import (
    activation_correlation,
    encode_checkpoint as route_sae,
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
    parser.add_argument("--graph_thresholds", type=float, nargs="+",
                        default=[0.5, 0.8, 0.9, 0.95])
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--json_out", type=Path)
    return parser.parse_args()


def route(path, val, n, args):
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    if checkpoint["model_type"] == "gsd":
        return route_gsd(
            path, val, n, args.batch_size, args.impl_dir, args.device
        ), "gsd", checkpoint
    if checkpoint["model_type"] == "sae":
        return route_sae(
            path, val, n, args.batch_size, args.impl_dir, args.device
        ), "sae", checkpoint
    raise ValueError(f"Unknown model type in {path}: {checkpoint['model_type']}")


def collision_graphs(table, supports, eligible, thresholds):
    coo = table.tocoo()
    keep = (
        (coo.row < coo.col)
        & eligible[coo.row]
        & eligible[coo.col]
    )
    rows, cols = coo.row[keep], coo.col[keep]
    intersections = coo.data[keep].astype(np.float64)
    ious = intersections / (supports[rows] + supports[cols] - intersections)
    n_features = len(supports)
    results = {}
    for threshold in thresholds:
        selected = ious >= threshold
        edge_rows, edge_cols = rows[selected], cols[selected]
        involved = np.unique(np.concatenate([edge_rows, edge_cols]))
        if len(edge_rows):
            adjacency = sparse.coo_matrix(
                (np.ones(2 * len(edge_rows), dtype=np.int8),
                 (np.concatenate([edge_rows, edge_cols]),
                  np.concatenate([edge_cols, edge_rows]))),
                shape=(n_features, n_features),
            ).tocsr()
            _, labels = connected_components(adjacency, directed=False)
            component_sizes = np.bincount(labels[involved])
            component_sizes = component_sizes[component_sizes > 0]
            largest = int(component_sizes.max())
            n_groups = int(len(component_sizes))
            size_histogram = {
                str(int(size)): int(count)
                for size, count in zip(*np.unique(component_sizes, return_counts=True))
            }
        else:
            largest, n_groups, size_histogram = 0, 0, {}
        results[str(threshold)] = {
            "edges": int(len(edge_rows)),
            "features_involved": int(len(involved)),
            "eligible_feature_fraction_involved": float(
                len(involved) / max(int(eligible.sum()), 1)
            ),
            "connected_groups": n_groups,
            "largest_group": largest,
            "group_size_histogram": size_histogram,
        }
    return results


def audit(run, min_support, thresholds):
    supports = run["supports"].astype(np.float64)
    eligible = supports >= min_support
    table = (run["binary"].T @ run["binary"]).tocsr()
    matches = np.full(len(supports), -1, dtype=np.int32)
    best_ious, correlations, weights, correlation_weights = [], [], [], []
    no_positive_overlap = 0
    for feature in np.flatnonzero(eligible):
        start, stop = table.indptr[feature], table.indptr[feature + 1]
        candidates = table.indices[start:stop]
        intersections = table.data[start:stop].astype(np.float64)
        valid = (candidates != feature) & eligible[candidates]
        candidates, intersections = candidates[valid], intersections[valid]
        if not len(candidates):
            # With exclusive routing (top_m=1), distinct firing supports are
            # disjoint by construction. Their best sibling IoU is exactly
            # zero, but no particular zero-IoU target is identifiable.
            best_ious.append(0.0)
            weights.append(float(supports[feature]))
            no_positive_overlap += 1
            continue
        ious = intersections / (
            supports[feature] + supports[candidates] - intersections
        )
        best_position = int(np.argmax(ious))
        target = int(candidates[best_position])
        matches[feature] = target
        best_ious.append(float(ious[best_position]))
        weights.append(float(supports[feature]))
        correlation_weights.append(float(supports[feature]))
        correlations.append(activation_correlation(
            run["codes"], run["codes"], feature, target,
            run["binary"].shape[0],
        ))

    matched_sources = np.flatnonzero(matches >= 0)
    matched_targets = matches[matched_sources]
    reciprocal = matches[matched_targets] == matched_sources
    correlation_summary = {
        "median": float(np.median(correlations)) if correlations else None,
        "support_weighted_mean": (
            float(np.average(correlations, weights=correlation_weights))
            if correlations else None
        ),
    }
    return {
        "eligible_features": int(eligible.sum()),
        "eligible_firing_mass_fraction": float(supports[eligible].sum() / supports.sum()),
        "nearest_sibling_support_iou": {
            "median": float(np.median(best_ious)),
            "support_weighted_mean": float(np.average(best_ious, weights=weights)),
            "p90": float(np.quantile(best_ious, 0.9)),
            "p99": float(np.quantile(best_ious, 0.99)),
        },
        "no_positive_overlap_fraction": float(
            no_positive_overlap / max(int(eligible.sum()), 1)
        ),
        "nearest_sibling_activation_correlation": correlation_summary,
        "unique_target_fraction": (
            float(len(np.unique(matched_targets)) / len(matched_targets))
            if len(matched_targets) else None
        ),
        "reciprocal_fraction": float(reciprocal.mean()) if len(reciprocal) else None,
        "collision_graphs": collision_graphs(table, supports, eligible, thresholds),
    }


def main():
    args = parse_args()
    val = np.load(args.val_path, mmap_mode="r")
    n = min(len(val), args.max_tokens)
    results = []
    for path in args.checkpoints:
        run, model_type, checkpoint = route(path, val, n, args)
        result = {
            "path": str(path),
            "model_type": model_type,
            "init_seed": run["result"].get("init_seed"),
            "top_m": checkpoint.get("top_m"),
            "center_update": checkpoint.get("center_update", "all"),
            "n_units": checkpoint.get("n_splats", checkpoint.get("d_hidden")),
            "best_step": checkpoint.get("best_step"),
            "heldout_fvu": checkpoint.get("best_fvu"),
            **audit(run, args.min_feature_support, args.graph_thresholds),
        }
        results.append(result)
        print("RUN", json.dumps(result, sort_keys=True), flush=True)

    summary = {
        "n_tokens": n,
        "min_feature_support": args.min_feature_support,
        "runs": results,
    }
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
