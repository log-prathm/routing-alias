"""Cross-fitted support stability for Gaussian-splat dictionaries.

Matches are learned on one held-out activation split and scored on a disjoint
split.  This avoids the optimistic bias from selecting and evaluating a
nearest neighbour on the same tokens.  Both directed nearest-neighbour and
one-to-one Hungarian matches are reported, together with the corresponding
within-checkpoint sibling baseline.
"""
import argparse
import json
from itertools import combinations
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import adjusted_mutual_info_score, adjusted_rand_score

from evaluate_gsd_multiroute_stability import route_checkpoint
from evaluate_sae_stability import best_match_diagnostics


DEFAULT_IMPL = Path(__file__).resolve().parent / "gsd_historical"


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoints", type=Path, nargs="+", required=True)
    parser.add_argument("--val_path", type=str, required=True)
    parser.add_argument("--impl_dir", type=Path, default=DEFAULT_IMPL)
    # Historical selection accidentally consumed 114688 rows; round beyond it.
    parser.add_argument("--match_start", type=int, default=120_000)
    parser.add_argument("--match_tokens", type=int, default=80_000)
    parser.add_argument("--score_start", type=int, default=200_000)
    parser.add_argument("--score_tokens", type=int, default=100_000)
    parser.add_argument("--batch_size", type=int, default=2048)
    parser.add_argument("--min_feature_support", type=int, default=20)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--json_out", type=Path)
    parser.add_argument("--selection_stop", type=int, default=114_688,
                        help="Exclusive end of the selection prefix; historical default")
    parser.add_argument("--pair_within_center_update", action="store_true")
    return parser.parse_args()


def directed_best_matches(source, target, intersections, min_support, exclude_self=False):
    source_support = source["supports"]
    target_support = target["supports"]
    source_eligible = source_support >= min_support
    target_eligible = target_support >= min_support
    table = intersections.tocsr()
    matches = np.full(len(source_support), -1, dtype=np.int32)
    for feature in np.flatnonzero(source_eligible):
        start, stop = table.indptr[feature], table.indptr[feature + 1]
        candidates = table.indices[start:stop]
        overlap = table.data[start:stop].astype(np.float64)
        valid = target_eligible[candidates]
        if exclude_self:
            valid &= candidates != feature
        candidates, overlap = candidates[valid], overlap[valid]
        if not len(candidates):
            continue
        iou = overlap / (
            source_support[feature] + target_support[candidates] - overlap
        )
        matches[feature] = int(candidates[int(np.argmax(iou))])
    return matches, source_eligible


def score_mapping(source, target, intersections, matches, source_eligible):
    table = intersections.tocsr()
    values, weights = [], []
    for feature in np.flatnonzero(source_eligible & (matches >= 0)):
        target_feature = int(matches[feature])
        source_size = float(source["supports"][feature])
        target_size = float(target["supports"][target_feature])
        if source_size <= 0:
            continue
        overlap = float(table[feature, target_feature])
        union = source_size + target_size - overlap
        values.append(overlap / union if union else 0.0)
        weights.append(source_size)
    numerator = float(np.dot(values, weights))
    total_mass = float(source["supports"].sum())
    eligible_mass = float(source["supports"][source_eligible].sum())
    return {
        "n_eligible": int(source_eligible.sum()),
        "n_unmatched_eligible": int(np.sum(source_eligible & (matches < 0))),
        "eligible_firing_mass_fraction": eligible_mass / max(total_mass, 1.0),
        "all_source_mass_weighted_iou": numerator / total_mass if total_mass else 0.0,
        "eligible_source_mass_weighted_iou": numerator / eligible_mass if eligible_mass else 0.0,
        "n_scored": len(values),
        "source_firing_mass_fraction": float(
            np.sum(weights) / max(float(source["supports"].sum()), 1.0)
        ),
        "median_iou": float(np.median(values)) if values else None,
        "support_weighted_iou": (
            float(np.average(values, weights=weights)) if values else None
        ),
    }


def nearest_crossfit(left_match, right_match, left_score, right_score, min_support,
                     exclude_self=False):
    match_intersections = (left_match["binary"].T @ right_match["binary"]).tocsr()
    score_intersections = (left_score["binary"].T @ right_score["binary"]).tocsr()
    left_map, left_eligible = directed_best_matches(
        left_match, right_match, match_intersections, min_support, exclude_self
    )
    right_map, right_eligible = directed_best_matches(
        right_match, left_match, match_intersections.T, min_support, exclude_self
    )
    left_discovery = score_mapping(
        left_match, right_match, match_intersections, left_map, left_eligible
    )
    right_discovery = score_mapping(
        right_match, left_match, match_intersections.T, right_map, right_eligible
    )
    left_heldout = score_mapping(
        left_score, right_score, score_intersections, left_map, left_eligible
    )
    right_heldout = score_mapping(
        right_score, left_score, score_intersections.T, right_map, right_eligible
    )

    def symmetric(left, right, key):
        values = [left[key], right[key]]
        return float(np.mean(values)) if all(v is not None for v in values) else None

    return {
        "match_diagnostics": best_match_diagnostics(left_map, right_map),
        "discovery_symmetric_weighted_iou": symmetric(
            left_discovery, right_discovery, "support_weighted_iou"
        ),
        "heldout_symmetric_weighted_iou": symmetric(
            left_heldout, right_heldout, "support_weighted_iou"
        ),
        "heldout_symmetric_all_source_mass_iou": symmetric(
            left_heldout, right_heldout, "all_source_mass_weighted_iou"
        ),
        "heldout_symmetric_eligible_source_mass_iou": symmetric(
            left_heldout, right_heldout, "eligible_source_mass_weighted_iou"
        ),
        "left_to_right_discovery": left_discovery,
        "right_to_left_discovery": right_discovery,
        "left_to_right_heldout": left_heldout,
        "right_to_left_heldout": right_heldout,
    }


def hungarian_maps(left, right, intersections, min_support, exclude_self=False):
    left_ids = np.flatnonzero(left["supports"] >= min_support)
    right_ids = np.flatnonzero(right["supports"] >= min_support)
    overlap = intersections[left_ids][:, right_ids].toarray().astype(np.float64)
    union = (
        left["supports"][left_ids, None]
        + right["supports"][None, right_ids]
        - overlap
    )
    iou = np.divide(overlap, union, out=np.zeros_like(overlap), where=union > 0)
    if exclude_self:
        positions = {int(feature): position for position, feature in enumerate(right_ids)}
        for row, feature in enumerate(left_ids):
            column = positions.get(int(feature))
            if column is not None:
                iou[row, column] = -1.0
    rows, columns = linear_sum_assignment(iou, maximize=True)
    left_map = np.full(len(left["supports"]), -1, dtype=np.int32)
    right_map = np.full(len(right["supports"]), -1, dtype=np.int32)
    # Zero/negative-overlap pairs have no evidence for a correspondence.
    positive = iou[rows, columns] > 0
    rows, columns = rows[positive], columns[positive]
    left_map[left_ids[rows]] = right_ids[columns]
    right_map[right_ids[columns]] = left_ids[rows]
    left_eligible = left["supports"] >= min_support
    right_eligible = right["supports"] >= min_support
    return left_map, right_map, left_eligible, right_eligible


def hungarian_crossfit(left_match, right_match, left_score, right_score, min_support,
                       exclude_self=False):
    match_intersections = (left_match["binary"].T @ right_match["binary"]).tocsr()
    score_intersections = (left_score["binary"].T @ right_score["binary"]).tocsr()
    left_map, right_map, left_eligible, right_eligible = hungarian_maps(
        left_match, right_match, match_intersections, min_support, exclude_self
    )
    left_discovery = score_mapping(
        left_match, right_match, match_intersections, left_map, left_eligible
    )
    right_discovery = score_mapping(
        right_match, left_match, match_intersections.T, right_map, right_eligible
    )
    left_heldout = score_mapping(
        left_score, right_score, score_intersections, left_map, left_eligible
    )
    right_heldout = score_mapping(
        right_score, left_score, score_intersections.T, right_map, right_eligible
    )
    return {
        "assignment_objective": "unweighted_sum_discovery_iou",
        "n_pairs": int(np.sum(left_map >= 0)),
        "discovery_symmetric_weighted_iou": safe_mean([
            left_discovery["support_weighted_iou"],
            right_discovery["support_weighted_iou"],
        ]),
        "heldout_symmetric_weighted_iou": safe_mean([
            left_heldout["support_weighted_iou"],
            right_heldout["support_weighted_iou"],
        ]),
        "heldout_symmetric_all_source_mass_iou": safe_mean([
            left_heldout["all_source_mass_weighted_iou"],
            right_heldout["all_source_mass_weighted_iou"],
        ]),
        "heldout_symmetric_eligible_source_mass_iou": safe_mean([
            left_heldout["eligible_source_mass_weighted_iou"],
            right_heldout["eligible_source_mass_weighted_iou"],
        ]),
        "left_to_right_heldout": left_heldout,
        "right_to_left_heldout": right_heldout,
    }


def safe_mean(values):
    return float(np.mean(values)) if all(v is not None for v in values) else None


def validate_splits(selection_stop, match_start, match_tokens, score_start, score_tokens, total):
    intervals = [(0, selection_stop), (match_start, match_start + match_tokens),
                 (score_start, score_start + score_tokens)]
    if any(start < 0 or stop <= start or stop > total for start, stop in intervals):
        raise ValueError(f"Invalid evaluation slices: {intervals} for {total} rows")
    for (a, b), (c, d) in combinations(intervals, 2):
        if max(a, c) < min(b, d):
            raise ValueError(f"Overlapping selection/discovery/scoring slices: {intervals}")


def load_split(path, val, start, n, args):
    stop = start + n
    if start < 0 or stop > len(val):
        raise ValueError(f"Requested activation slice [{start}:{stop}] from {len(val)} rows")
    return route_checkpoint(
        path, val[start:stop], n, args.batch_size, args.impl_dir, args.device
    )


def main():
    args = parse_args()
    val = np.load(args.val_path, mmap_mode="r")
    validate_splits(args.selection_stop, args.match_start, args.match_tokens,
                    args.score_start, args.score_tokens, len(val))
    match_runs, score_runs, metadata = [], [], []
    for path in args.checkpoints:
        match_runs.append(load_split(path, val, args.match_start, args.match_tokens, args))
        score_runs.append(load_split(path, val, args.score_start, args.score_tokens, args))
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        metadata.append({
            "path": str(path),
            "init_seed": checkpoint.get("init_seed"),
            "center_update": checkpoint.get("center_update", "all"),
            "top_m": checkpoint.get("top_m"),
            "best_step": checkpoint.get("best_step"),
            "discovery_reconstruction": match_runs[-1]["result"],
            "score_reconstruction": score_runs[-1]["result"],
        })

    within = []
    for index, meta in enumerate(metadata):
        result = {
            **meta,
            "nearest_sibling": nearest_crossfit(
                match_runs[index], match_runs[index],
                score_runs[index], score_runs[index],
                args.min_feature_support, exclude_self=True,
            ),
        }
        within.append(result)
        print("WITHIN", json.dumps(result, sort_keys=True), flush=True)

    pairwise = []
    for left, right in combinations(range(len(args.checkpoints)), 2):
        if (args.pair_within_center_update and
                metadata[left]["center_update"] != metadata[right]["center_update"]):
            continue
        result = {
            "left": metadata[left],
            "right": metadata[right],
            "score_top1_ari": float(adjusted_rand_score(
                score_runs[left]["top1"], score_runs[right]["top1"]
            )),
            "score_top1_ami": float(adjusted_mutual_info_score(
                score_runs[left]["top1"], score_runs[right]["top1"]
            )),
            "nearest": nearest_crossfit(
                match_runs[left], match_runs[right],
                score_runs[left], score_runs[right],
                args.min_feature_support,
            ),
            "hungarian": hungarian_crossfit(
                match_runs[left], match_runs[right],
                score_runs[left], score_runs[right],
                args.min_feature_support,
            ),
        }
        pairwise.append(result)
        print("PAIR", json.dumps(result, sort_keys=True), flush=True)

    summary = {
        "schema_version": 2,
        "selection_slice": [0, args.selection_stop],
        "match_slice": [args.match_start, args.match_start + args.match_tokens],
        "score_slice": [args.score_start, args.score_start + args.score_tokens],
        "min_feature_support_on_match_split": args.min_feature_support,
        "runs": metadata,
        "within": within,
        "pairwise": pairwise,
    }
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
