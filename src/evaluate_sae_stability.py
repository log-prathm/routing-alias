"""Permutation-invariant, split-aware stability metrics for TopK SAEs."""
import argparse
import json
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import torch
from scipy import sparse
from sklearn.metrics import adjusted_mutual_info_score, adjusted_rand_score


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


def load_sae(path, impl_dir, device):
    sys.path.insert(0, str(impl_dir))
    from sae import SAE

    checkpoint = torch.load(path, map_location=device, weights_only=False)
    if checkpoint["model_type"] != "sae":
        raise ValueError(f"Expected SAE checkpoint, got {checkpoint['model_type']}: {path}")
    model = SAE(checkpoint["d_model"], checkpoint["d_hidden"], checkpoint["topk"])
    model.load_state_dict(checkpoint["state_dict"])
    model.to(device).eval()
    return model, checkpoint


def feature_occupancy(codes):
    binary = codes.copy()
    binary.data = np.ones_like(binary.data, dtype=np.float32)
    counts = np.asarray(binary.sum(axis=0)).ravel()
    occupied_counts = counts[counts > 0]
    probabilities = occupied_counts / occupied_counts.sum()
    entropy = -(probabilities * np.log(probabilities)).sum()
    return binary, counts, {
        "occupied": int(len(occupied_counts)),
        "dead": int(len(counts) - len(occupied_counts)),
        "effective_features": float(np.exp(entropy)),
        "median_feature_support": float(np.median(occupied_counts)),
        "largest_feature_support_fraction": float(occupied_counts.max() / codes.shape[0]),
        "mean_l0": float(binary.nnz / codes.shape[0]),
    }


@torch.no_grad()
def encode_checkpoint(path, val, n, batch_size, impl_dir, device):
    model, checkpoint = load_sae(path, impl_dir, device)
    topk = checkpoint["topk"]
    all_indices = np.empty((n, topk), dtype=np.int32)
    all_values = np.empty((n, topk), dtype=np.float32)
    top1 = np.empty(n, dtype=np.int32)
    squared_error = squared_norm = 0.0

    for start in range(0, n, batch_size):
        stop = min(n, start + batch_size)
        x = torch.from_numpy(val[start:stop].astype(np.float32)).to(device)
        x = x * checkpoint["scale"]
        reconstruction, activations = model(x)
        values, indices = activations.topk(topk, dim=-1)
        all_indices[start:stop] = indices.cpu().numpy()
        all_values[start:stop] = values.cpu().numpy()
        top1[start:stop] = indices[:, 0].cpu().numpy()
        squared_error += (reconstruction - x).pow(2).sum().item()
        squared_norm += x.pow(2).sum().item()

    rows = np.repeat(np.arange(n, dtype=np.int32), topk)
    cols = all_indices.reshape(-1)
    values = all_values.reshape(-1)
    nonzero = values > 0
    codes = sparse.csr_matrix(
        (values[nonzero], (rows[nonzero], cols[nonzero])),
        shape=(n, checkpoint["d_hidden"]),
        dtype=np.float32,
    )
    binary, supports, occupancy = feature_occupancy(codes)
    result = {
        "path": str(path),
        "fvu": squared_error / squared_norm,
        "scale": float(checkpoint["scale"]),
        "init_seed": checkpoint.get("init_seed"),
        "data_seed": checkpoint.get("data_seed"),
        "best_step": checkpoint.get("best_step"),
        **occupancy,
    }
    decoder = model.W_dec.detach().cpu().numpy().astype(np.float32)
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return {
        "codes": codes,
        "binary": binary,
        "supports": supports,
        "top1": top1,
        "decoder": decoder,
        "result": result,
    }


def column_rows(csc, column):
    start, stop = csc.indptr[column], csc.indptr[column + 1]
    return csc.indices[start:stop]


def set_iou(left, right):
    intersection = np.intersect1d(left, right, assume_unique=True).size
    union = left.size + right.size - intersection
    return intersection / union if union else 0.0


def activation_correlation(left_codes, right_codes, left_feature, right_feature, n):
    left = left_codes.getcol(left_feature).tocoo()
    right = right_codes.getcol(right_feature).tocoo()
    _, left_positions, right_positions = np.intersect1d(
        left.row, right.row, assume_unique=True, return_indices=True
    )
    left_values = left.data.astype(np.float64)
    right_values = right.data.astype(np.float64)
    dot = float(np.dot(left_values[left_positions], right_values[right_positions]))
    left_sum, right_sum = float(left_values.sum()), float(right_values.sum())
    left_ss = float(np.dot(left_values, left_values))
    right_ss = float(np.dot(right_values, right_values))
    covariance = dot - left_sum * right_sum / n
    left_var = left_ss - left_sum * left_sum / n
    right_var = right_ss - right_sum * right_sum / n
    denominator = np.sqrt(max(left_var, 0.0) * max(right_var, 0.0))
    return covariance / denominator if denominator > 0 else 0.0


def directed_support_metrics(source, target, intersections, min_support,
                             family_size, family_candidates):
    source_binary, target_binary = source["binary"], target["binary"]
    source_csc, target_csc = source_binary.tocsc(), target_binary.tocsc()
    source_sizes, target_sizes = source["supports"], target["supports"]
    table = intersections.tocsr()
    atomic_ious, family_ious, correlations, weights = [], [], [], []
    matches = np.full(len(source_sizes), -1, dtype=np.int32)

    for feature in np.flatnonzero(source_sizes >= min_support):
        start, stop = table.indptr[feature], table.indptr[feature + 1]
        candidates = table.indices[start:stop]
        overlap = table.data[start:stop].astype(np.float64)
        if not len(candidates):
            continue
        ious = overlap / (source_sizes[feature] + target_sizes[candidates] - overlap)
        best_position = int(np.argmax(ious))
        best_target = int(candidates[best_position])
        matches[feature] = best_target
        atomic_ious.append(float(ious[best_position]))
        weights.append(float(source_sizes[feature]))
        correlations.append(activation_correlation(
            source["codes"], target["codes"], feature, best_target,
            source_binary.shape[0],
        ))

        # Greedily match one source feature to a union of up to L target
        # features. Candidate screening by intersection keeps this exact set
        # calculation tractable without privileging decoder similarity.
        order = np.argsort(overlap)[::-1][:family_candidates]
        remaining = [int(candidates[position]) for position in order]
        source_tokens = column_rows(source_csc, feature)
        union_tokens = np.empty(0, dtype=np.int32)
        family_score = 0.0
        for _ in range(family_size):
            best_addition, best_union, best_score = None, None, family_score
            for candidate in remaining:
                candidate_union = np.union1d(union_tokens, column_rows(target_csc, candidate))
                score = set_iou(source_tokens, candidate_union)
                if score > best_score:
                    best_addition, best_union, best_score = candidate, candidate_union, score
            if best_addition is None:
                break
            remaining.remove(best_addition)
            union_tokens, family_score = best_union, best_score
        family_ious.append(float(family_score))

    def summarize(values):
        return {
            "median": float(np.median(values)) if values else float("nan"),
            "support_weighted_mean": float(np.average(values, weights=weights))
            if values else float("nan"),
        }

    eligible = source_sizes >= min_support
    return {
        "n_eligible": int(eligible.sum()),
        "eligible_firing_mass_fraction": float(source_sizes[eligible].sum() / source_sizes.sum()),
        "atomic_support_iou": summarize(atomic_ious),
        "family_support_iou": summarize(family_ious),
        "matched_activation_correlation": summarize(correlations),
    }, matches


@torch.no_grad()
def directed_decoder_cosines(source_decoder, target_decoder, device, block_size=512):
    target = torch.from_numpy(target_decoder).to(device)
    target = torch.nn.functional.normalize(target, dim=1)
    maxima, indices = [], []
    for start in range(0, len(source_decoder), block_size):
        source = torch.from_numpy(source_decoder[start:start + block_size]).to(device)
        source = torch.nn.functional.normalize(source, dim=1)
        values, matches = (source @ target.T).max(dim=1)
        maxima.append(values.cpu().numpy())
        indices.append(matches.cpu().numpy())
    maxima = np.concatenate(maxima)
    indices = np.concatenate(indices)
    return {
        "mean": float(maxima.mean()),
        "median": float(np.median(maxima)),
        "p10": float(np.quantile(maxima, 0.1)),
        "p90": float(np.quantile(maxima, 0.9)),
    }, indices


def best_match_diagnostics(left_matches, right_matches):
    left_valid = left_matches >= 0
    right_valid = right_matches >= 0
    left_targets = left_matches[left_valid]
    right_targets = right_matches[right_valid]
    left_reciprocal = (
        right_matches[left_targets] == np.arange(len(left_matches))[left_valid]
    )
    right_reciprocal = (
        left_matches[right_targets] == np.arange(len(right_matches))[right_valid]
    )
    return {
        "symmetric_unique_target_fraction": float(np.mean([
            len(np.unique(left_targets)) / max(len(left_targets), 1),
            len(np.unique(right_targets)) / max(len(right_targets), 1),
        ])),
        "symmetric_reciprocal_fraction": (float(np.mean([
            left_reciprocal.mean(), right_reciprocal.mean(),
        ])) if len(left_reciprocal) and len(right_reciprocal) else None),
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
    left_cosine, left_cosine_matches = directed_decoder_cosines(
        left["decoder"], right["decoder"], args.device
    )
    right_cosine, right_cosine_matches = directed_decoder_cosines(
        right["decoder"], left["decoder"], args.device
    )
    mutual = np.arange(len(left_cosine_matches)) == right_cosine_matches[left_cosine_matches]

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
        "decoder_cosine_left_to_right": left_cosine,
        "decoder_cosine_right_to_left": right_cosine,
        "decoder_mutual_nearest_fraction": float(mutual.mean()),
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
        run = encode_checkpoint(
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
        "decoder_mutual_nearest_fraction",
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
