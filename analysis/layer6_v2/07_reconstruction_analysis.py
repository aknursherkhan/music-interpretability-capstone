#!/usr/bin/env python3
"""Validation-only Layer-6 SAE reconstruction analysis from cached sufficient statistics."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import platform
import shutil
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / "data/validation-cache/l6-4x-k32-definitive-validation-cache"
OUT = ROOT / "outputs/layer6_v2/07_reconstruction_analysis"
STEP_OUTPUTS = [
    ROOT / f"outputs/layer6_v2/{name}"
    for name in [
        "01_cache_validation",
        "02_temporal_analysis",
        "03_track_genre_analysis",
        "04_artist_aware_genre_analysis",
        "05_feature_coactivation",
        "06_pretopk_competition",
    ]
]
STEP_SCRIPTS = [
    ROOT / f"analysis/layer6_v2/{i:02d}_{name}.py"
    for i, name in [
        (1, "cache_validation"),
        (2, "temporal_analysis"),
        (3, "track_genre_analysis"),
        (4, "artist_aware_genre_analysis"),
        (5, "feature_coactivation"),
        (6, "pretopk_competition"),
    ]
]

N_TRACKS = 2504
N_POSITIONS = 1497
N_FEATURES = 4096
N_DIMS = 1024
TOPK = 32
N_VECTORS = N_TRACKS * N_POSITIONS
EXPECTED_EVENTS = 119_951_616
IDENTITY_RTOL = 1e-4
NORM_EPSILON_SQ = 1e-12
CHUNK_TRACKS = 8
BLUE = "#245a8d"
TEAL = "#168c8c"
ORANGE = "#d9822b"
PURPLE = "#79589f"
GOLD = "#c39b32"
GRAY = "#737373"
NAMED_FEATURES = [
    467, 2794, 684, 1715, 3998, 2051, 2334,
    3411, 2646, 3370, 1858, 4086, 3563, 442, 1751,
]
BOUNDARY_FEATURES = {467, 2794, 684, 1715, 3998, 2051, 2334}
GENRE_ACTIVITY_THRESHOLD = 50

ARRAY_SCHEMA: dict[str, tuple[tuple[int, ...], str]] = {
    "input_squared_norm.npy": ((N_TRACKS, N_POSITIONS), "float32"),
    "reconstruction_squared_norm.npy": ((N_TRACKS, N_POSITIONS), "float32"),
    "residual_squared_norm.npy": ((N_TRACKS, N_POSITIONS), "float32"),
    "input_reconstruction_dot.npy": ((N_TRACKS, N_POSITIONS), "float32"),
    "topk_cutoff.npy": ((N_TRACKS, N_POSITIONS), "float32"),
    "positive_preactivation_count.npy": ((N_TRACKS, N_POSITIONS), "uint16"),
    "preactivation_mean.npy": ((N_TRACKS, N_POSITIONS), "float32"),
    "preactivation_std.npy": ((N_TRACKS, N_POSITIONS), "float32"),
    "preactivation_max.npy": ((N_TRACKS, N_POSITIONS), "float32"),
    "track_feature_count.npy": ((N_TRACKS, N_FEATURES), "uint16"),
    "track_feature_sum.npy": ((N_TRACKS, N_FEATURES), "float32"),
    "track_feature_max.npy": ((N_TRACKS, N_FEATURES), "float32"),
    "track_feature_preact_positive_count.npy": ((N_TRACKS, N_FEATURES), "uint16"),
    "track_feature_preact_positive_sum.npy": ((N_TRACKS, N_FEATURES), "float32"),
    "track_feature_preact_max.npy": ((N_TRACKS, N_FEATURES), "float32"),
    "track_input_mean.npy": ((N_TRACKS, N_DIMS), "float32"),
    "track_input_variance.npy": ((N_TRACKS, N_DIMS), "float32"),
    "track_residual_mean.npy": ((N_TRACKS, N_DIMS), "float32"),
    "position_input_mean.npy": ((N_POSITIONS, N_DIMS), "float32"),
    "position_input_variance.npy": ((N_POSITIONS, N_DIMS), "float32"),
    "position_residual_mean.npy": ((N_POSITIONS, N_DIMS), "float32"),
    "sparse_feature_ids.npy": ((N_TRACKS, N_POSITIONS, TOPK), "uint16"),
    "sparse_feature_values.npy": ((N_TRACKS, N_POSITIONS, TOPK), "float32"),
    "raw_activation_sample.npy": ((N_TRACKS, 32, N_DIMS), "float32"),
    "raw_sample_positions.npy": ((32,), "int32"),
}
HASHED_SOURCE_FILES = [
    *ARRAY_SCHEMA,
    "track_metadata.csv",
    "position_metadata.csv",
    "run.json",
    "SHA256.json",
    "provenance/build_definitive_validation_cache.py",
]
RECONSTRUCTION_INPUTS = [
    "input_squared_norm.npy",
    "reconstruction_squared_norm.npy",
    "residual_squared_norm.npy",
    "input_reconstruction_dot.npy",
]
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "svg.hashsalt": "layer6-v2-step7-reconstruction",
    }
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def snapshot_previous_files() -> dict[str, str]:
    snapshot: dict[str, str] = {}
    for directory in STEP_OUTPUTS:
        if not directory.is_dir():
            raise FileNotFoundError(f"Missing prior-step output directory: {directory}")
        for path in sorted(p for p in directory.rglob("*") if p.is_file()):
            snapshot[str(path.relative_to(ROOT))] = sha256(path)
    for path in STEP_SCRIPTS:
        if not path.is_file():
            raise FileNotFoundError(f"Missing prior-step analysis script: {path}")
        snapshot[str(path.relative_to(ROOT))] = sha256(path)
    return snapshot


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict], fields: list[str] | None = None) -> None:
    if fields is None:
        if not rows:
            raise ValueError(f"Cannot infer CSV columns for empty rows: {path}")
        fields = list(rows[0])
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def audit_csv_finite(path: Path) -> None:
    invalid = {"nan", "+nan", "-nan", "inf", "+inf", "-inf", "infinity", "+infinity", "-infinity"}
    with path.open(newline="", encoding="utf-8") as handle:
        for row_number, row in enumerate(csv.reader(handle), start=1):
            for value in row:
                if value.strip().lower() in invalid:
                    raise RuntimeError(f"Non-finite CSV value in {path.name}, row {row_number}.")


def finite_json(value):
    if isinstance(value, dict):
        return {str(k): finite_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [finite_json(v) for v in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, (np.bool_,)):
        return bool(value)
    return value


def write_json(path: Path, value: dict) -> None:
    path.write_text(
        json.dumps(finite_json(value), indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def array_stats(values: np.ndarray) -> dict[str, float]:
    data = np.asarray(values, dtype=np.float64).ravel()
    data = data[np.isfinite(data)]
    if not data.size:
        raise ValueError("No finite values available for summary statistics.")
    qs = np.quantile(data, [0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99])
    return {
        "mean": float(np.mean(data, dtype=np.float64)),
        "p01": float(qs[0]),
        "p05": float(qs[1]),
        "p25": float(qs[2]),
        "median": float(qs[3]),
        "p75": float(qs[4]),
        "p95": float(qs[5]),
        "p99": float(qs[6]),
        "max": float(np.max(data)),
    }


def mean_or_none(values: np.ndarray) -> float | None:
    data = np.asarray(values, dtype=np.float64)
    data = data[np.isfinite(data)]
    return float(np.mean(data, dtype=np.float64)) if data.size else None


def median_or_none(values: np.ndarray) -> float | None:
    data = np.asarray(values, dtype=np.float64)
    data = data[np.isfinite(data)]
    return float(np.median(data)) if data.size else None


def rank_average(values: np.ndarray) -> np.ndarray:
    """Return exact one-based average ranks, matching Spearman's tie convention."""
    flat = np.asarray(values, dtype=np.float64).ravel()
    order = np.argsort(flat, kind="mergesort")
    sorted_values = flat[order]
    starts = np.r_[0, np.flatnonzero(sorted_values[1:] != sorted_values[:-1]) + 1]
    ends = np.r_[starts[1:], flat.size]
    ranks_sorted = np.repeat((starts + ends - 1) / 2.0 + 1.0, ends - starts)
    ranks = np.empty(flat.size, dtype=np.float64)
    ranks[order] = ranks_sorted
    return ranks


def spearman_full(x: np.ndarray, y: np.ndarray) -> float | None:
    x = np.asarray(x, dtype=np.float64).ravel()
    y = np.asarray(y, dtype=np.float64).ravel()
    valid = np.isfinite(x) & np.isfinite(y)
    if valid.sum() < 2:
        return None
    rx = rank_average(x[valid])
    ry = rank_average(y[valid])
    sx = float(rx.std())
    sy = float(ry.std())
    if sx == 0.0 or sy == 0.0:
        return None
    return float(np.corrcoef(rx, ry)[0, 1])


def pearson_full(x: np.ndarray, y: np.ndarray) -> float | None:
    x = np.asarray(x, dtype=np.float64).ravel()
    y = np.asarray(y, dtype=np.float64).ravel()
    valid = np.isfinite(x) & np.isfinite(y)
    if valid.sum() < 2 or np.std(x[valid]) == 0 or np.std(y[valid]) == 0:
        return None
    return float(np.corrcoef(x[valid], y[valid])[0, 1])


def save_figure(fig, output: Path, stem: str) -> list[str]:
    fig.tight_layout()
    paths = []
    for extension in ("png", "pdf", "svg"):
        path = output / f"{stem}.{extension}"
        if extension == "svg":
            fig.savefig(path, dpi=180, bbox_inches="tight", metadata={"Date": None})
        elif extension == "pdf":
            fig.savefig(
                path,
                dpi=180,
                bbox_inches="tight",
                metadata={"CreationDate": None, "ModDate": None},
            )
        else:
            fig.savefig(path, dpi=180, bbox_inches="tight")
        paths.append(path.name)
    plt.close(fig)
    return paths


def snapshot_source_hashes() -> dict[str, str]:
    manifest = json.loads((CACHE / "SHA256.json").read_text(encoding="utf-8"))
    result = {}
    for relative in HASHED_SOURCE_FILES:
        path = CACHE / relative
        actual = sha256(path)
        expected = manifest.get(relative)
        if expected is not None and actual != expected:
            raise RuntimeError(f"Cache manifest mismatch for {relative}")
        result[relative] = actual
    return result


def load_and_validate_inputs():
    step1 = json.loads((STEP_OUTPUTS[0] / "verification.json").read_text(encoding="utf-8"))
    if not step1.get("all_checks_passed"):
        raise RuntimeError("Step 1 validation did not pass.")
    step1_postrun = json.loads((CACHE / "POSTRUN_VERIFY.json").read_text(encoding="utf-8"))
    if step1_postrun.get("status") != "passed" or step1_postrun.get("test_accessed") is not False:
        raise RuntimeError("Cache post-run validation is not a validation-only passing record.")
    step_statuses = {"01_cache_validation": "PASSED"}
    for directory in STEP_OUTPUTS[1:3]:
        provenance = json.loads((directory / "provenance.json").read_text(encoding="utf-8"))
        if provenance.get("test_data_accessed") is not False:
            raise RuntimeError(f"Prior step has no validation-only declaration: {directory.name}")
        report = (directory / "README.md").read_text(encoding="utf-8")
        if "passed" not in report.lower():
            raise RuntimeError(f"Prior step report does not indicate successful validation: {directory.name}")
        step_statuses[directory.name] = "PASSED (report and provenance)"
    for directory in STEP_OUTPUTS[3:]:
        validation = json.loads((directory / "validation.json").read_text(encoding="utf-8"))
        if validation.get("status") != "PASSED" or validation.get("test_data_accessed") is not False:
            raise RuntimeError(f"Prior-step validation failed or is incomplete: {directory.name}")
        step_statuses[directory.name] = validation["status"]

    run = json.loads((CACHE / "run.json").read_text(encoding="utf-8"))
    if run.get("split") != "validation" or run.get("test_accessed") is not False:
        raise RuntimeError("Cache run metadata does not certify validation-only scope.")
    corpus = run.get("activation_corpus", {})
    if (
        corpus.get("tracks") != N_TRACKS
        or corpus.get("positions_per_track") != N_POSITIONS
        or corpus.get("vectors") != N_VECTORS
    ):
        raise RuntimeError("Cache run metadata dimensions do not match the frozen validation corpus.")

    metadata = read_csv(CACHE / "track_metadata.csv")
    required_metadata = {"row", "track_id", "genre_top", "artist_id", "group"}
    if not metadata or not required_metadata.issubset(metadata[0]):
        raise RuntimeError("Track metadata is missing required fields.")
    if (
        len(metadata) != N_TRACKS
        or [int(row["row"]) for row in metadata] != list(range(N_TRACKS))
        or len({row["track_id"] for row in metadata}) != N_TRACKS
        or any(not row["group"].startswith("validation/") for row in metadata)
    ):
        raise RuntimeError("Track metadata row order, uniqueness, or split invariants failed.")
    positions = read_csv(CACHE / "position_metadata.csv")
    times = np.asarray(
        [float(row["earliest_codebook_frame_seconds"]) for row in positions],
        dtype=np.float64,
    )
    if len(positions) != N_POSITIONS or not np.array_equal(
        times, (np.arange(N_POSITIONS, dtype=np.float64) + 3) / 50
    ):
        raise RuntimeError("Position metadata does not match the validated Step 2 time mapping.")

    arrays = {}
    for name, (shape, dtype) in ARRAY_SCHEMA.items():
        array = np.load(CACHE / name, mmap_mode="r", allow_pickle=False)
        if array.shape != shape or str(array.dtype) != dtype or array.flags.writeable:
            raise RuntimeError(
                f"Array invariant failed for {name}: shape={array.shape}, dtype={array.dtype}, "
                f"writeable={array.flags.writeable}"
            )
        for start in range(0, array.shape[0], 32):
            block = np.asarray(array[start : start + 32])
            if np.issubdtype(block.dtype, np.floating) and not np.isfinite(block).all():
                raise RuntimeError(f"Non-finite value found in {name} at first-axis row {start}.")
        arrays[name.removesuffix(".npy")] = array

    for name in (
        "input_squared_norm",
        "reconstruction_squared_norm",
        "residual_squared_norm",
        "track_input_variance",
        "position_input_variance",
    ):
        if np.min(arrays[name]) < 0:
            raise RuntimeError(f"Negative value found in nonnegative array {name}.")
    if np.any(arrays["sparse_feature_ids"] >= N_FEATURES):
        raise RuntimeError("Sparse feature ID falls outside the 4,096-feature dictionary.")
    if np.min(arrays["sparse_feature_values"]) <= 0:
        raise RuntimeError("Cached selected SAE activations must be strictly positive.")
    if np.any(arrays["positive_preactivation_count"] < TOPK):
        raise RuntimeError("A position has fewer positive preactivations than selected TopK events.")

    baseline = read_csv(STEP_OUTPUTS[0] / "feature_regression_baseline.csv")
    if len(baseline) != N_FEATURES:
        raise RuntimeError("Step 1 baseline feature table has the wrong number of rows.")
    baseline_counts = np.asarray([int(row["activation_count"]) for row in baseline], dtype=np.int64)
    feature_counts = arrays["track_feature_count"].sum(axis=0, dtype=np.int64)
    if not np.array_equal(feature_counts, baseline_counts):
        raise RuntimeError("Track selected counts do not match Step 1 featurewise totals.")
    if int(feature_counts.sum()) != EXPECTED_EVENTS or int(np.count_nonzero(feature_counts)) != 362:
        raise RuntimeError("Selected-event totals or observed-feature count do not match Step 1.")
    if int(arrays["track_feature_count"].sum(dtype=np.int64)) != EXPECTED_EVENTS:
        raise RuntimeError("Track selected-event grand total does not match the frozen invariant.")
    source_hashes = snapshot_source_hashes()
    return arrays, metadata, times, feature_counts, source_hashes, step_statuses, step1_postrun


def make_position_metrics(arrays):
    x2 = np.asarray(arrays["input_squared_norm"], dtype=np.float64)
    h2 = np.asarray(arrays["reconstruction_squared_norm"], dtype=np.float64)
    e2 = np.asarray(arrays["residual_squared_norm"], dtype=np.float64)
    dot = np.asarray(arrays["input_reconstruction_dot"], dtype=np.float64)
    identity = x2 + h2 - 2.0 * dot
    identity_abs = np.abs(identity - e2)
    identity_rel = identity_abs / np.maximum(e2, 1e-12)
    if float(np.max(identity_rel)) >= IDENTITY_RTOL:
        raise RuntimeError(
            f"Reconstruction identity mismatch: max relative error {np.max(identity_rel):.8g}"
        )
    if float(np.min(identity)) < -1e-5:
        raise RuntimeError("Reconstructed residual squared norm is negative beyond tolerance.")
    if not np.allclose(identity, e2, rtol=IDENTITY_RTOL, atol=1e-7):
        raise RuntimeError("Stored and independently reconstructed residual norms disagree.")

    valid_input = x2 > NORM_EPSILON_SQ
    nre = np.full(x2.shape, np.nan, dtype=np.float64)
    np.divide(e2, x2, out=nre, where=valid_input)
    cos_denominator = np.sqrt(x2 * h2)
    valid_cos = cos_denominator > 0
    cosine = np.full(x2.shape, np.nan, dtype=np.float64)
    np.divide(dot, cos_denominator, out=cosine, where=valid_cos)
    cosine_valid = cosine[valid_cos]
    if cosine_valid.size and (
        np.min(cosine_valid) < -1.0001 or np.max(cosine_valid) > 1.0001
    ):
        raise RuntimeError("Reconstruction cosine lies outside [-1, 1] beyond tolerance.")
    cosine[valid_cos] = np.clip(cosine[valid_cos], -1.0, 1.0)
    norm_ratio = np.full(x2.shape, np.nan, dtype=np.float64)
    np.divide(np.sqrt(h2), np.sqrt(x2), out=norm_ratio, where=valid_input)
    mse = e2 / N_DIMS
    for name, value in (("coordinate MSE", mse), ("normalized error", nre)):
        finite = value[np.isfinite(value)]
        if not finite.size or not np.isfinite(finite).all():
            raise RuntimeError(f"No finite values or non-finite values in {name}.")
    return {
        "input_squared_norm": x2,
        "reconstruction_squared_norm": h2,
        "residual_squared_norm": e2,
        "dot": dot,
        "identity": identity,
        "identity_abs": identity_abs,
        "identity_rel": identity_rel,
        "coordinate_mse": mse,
        "normalized_error": nre,
        "cosine": cosine,
        "norm_ratio": norm_ratio,
        "valid_input": valid_input,
        "valid_cosine": valid_cos,
    }


def build_competition_arrays(arrays):
    values = np.asarray(arrays["sparse_feature_values"], dtype=np.float32)
    selected_sum = np.empty((N_TRACKS, N_POSITIONS), dtype=np.float64)
    selected_max = np.empty((N_TRACKS, N_POSITIONS), dtype=np.float32)
    for start in range(0, N_TRACKS, CHUNK_TRACKS):
        end = min(start + CHUNK_TRACKS, N_TRACKS)
        block = np.asarray(values[start:end])
        selected_sum[start:end] = block.sum(axis=2, dtype=np.float64)
        selected_max[start:end] = block.max(axis=2)
    positive = np.asarray(arrays["positive_preactivation_count"], dtype=np.float64)
    result = {
        "positive_preactivation_count": positive,
        "excess_positive_above_32": positive - TOPK,
        "topk_cutoff": np.asarray(arrays["topk_cutoff"], dtype=np.float64),
        "preactivation_mean_across_features": np.asarray(
            arrays["preactivation_mean"], dtype=np.float64
        ),
        "preactivation_std_across_features": np.asarray(
            arrays["preactivation_std"], dtype=np.float64
        ),
        "preactivation_max_across_features": np.asarray(
            arrays["preactivation_max"], dtype=np.float64
        ),
        "selected_activation_sum": selected_sum,
        "selected_activation_mean": selected_sum / TOPK,
        "selected_activation_max": selected_max.astype(np.float64),
    }
    if not np.isfinite(selected_sum).all() or not np.isfinite(selected_max).all():
        raise RuntimeError("Selected activation magnitude summaries contain non-finite values.")
    return result


def global_summary(position, arrays, previous):
    x2 = position["input_squared_norm"]
    h2 = position["reconstruction_squared_norm"]
    e2 = position["residual_squared_norm"]
    mse = position["coordinate_mse"]
    nre = position["normalized_error"]
    cosine = position["cosine"]
    ratio = position["norm_ratio"]
    coordinate_mse = float(np.sum(e2, dtype=np.float64) / (N_VECTORS * N_DIMS))
    previous_mse = float(previous["full_validation_coordinate_mse"])
    if not np.isclose(coordinate_mse, previous_mse, rtol=1e-12, atol=0):
        raise RuntimeError(
            f"Full-validation coordinate MSE {coordinate_mse:.16g} differs from "
            f"Step 1 value {previous_mse:.16g}."
        )
    total_input_energy = float(np.sum(x2, dtype=np.float64))
    total_reconstruction_energy = float(np.sum(h2, dtype=np.float64))
    total_residual_energy = float(np.sum(e2, dtype=np.float64))
    track_means = np.asarray(arrays["track_input_mean"], dtype=np.float64)
    corpus_mean = track_means.mean(axis=0, dtype=np.float64)
    within_track_tss = float(
        np.sum(arrays["track_input_variance"], dtype=np.float64) * N_POSITIONS
    )
    between_track_ss = float(
        np.sum((track_means - corpus_mean[None, :]) ** 2, dtype=np.float64) * N_POSITIONS
    )
    centered_tss = within_track_tss + between_track_ss
    if centered_tss <= 0:
        raise RuntimeError("Centered input sum of squares is not positive.")
    r_squared_centered = 1.0 - total_residual_energy / centered_tss
    energy_preserved_uncentered = 1.0 - total_residual_energy / total_input_energy
    per_position_stats = {
        "coordinate_mse": array_stats(mse),
        "normalized_error": array_stats(nre),
        "cosine_similarity": array_stats(cosine),
        "reconstruction_input_norm_ratio": array_stats(ratio),
    }
    metric_rows = [
        ("coordinate_mse_global", coordinate_mse, "squared activation units / coordinate",
         "sum(residual_squared_norm) / (positions * 1024)"),
        ("coordinate_mse_mean_position", per_position_stats["coordinate_mse"]["mean"],
         "squared activation units / coordinate", "mean(residual_squared_norm / 1024)"),
        ("coordinate_mse_median_position", per_position_stats["coordinate_mse"]["median"],
         "squared activation units / coordinate", "median(residual_squared_norm / 1024)"),
        ("coordinate_mse_p01", per_position_stats["coordinate_mse"]["p01"],
         "squared activation units / coordinate", "1st percentile across positions"),
        ("coordinate_mse_p05", per_position_stats["coordinate_mse"]["p05"],
         "squared activation units / coordinate", "5th percentile across positions"),
        ("coordinate_mse_p25", per_position_stats["coordinate_mse"]["p25"],
         "squared activation units / coordinate", "25th percentile across positions"),
        ("coordinate_mse_median", per_position_stats["coordinate_mse"]["median"],
         "squared activation units / coordinate", "median across positions"),
        ("coordinate_mse_p75", per_position_stats["coordinate_mse"]["p75"],
         "squared activation units / coordinate", "75th percentile across positions"),
        ("coordinate_mse_p95", per_position_stats["coordinate_mse"]["p95"],
         "squared activation units / coordinate", "95th percentile across positions"),
        ("coordinate_mse_p99", per_position_stats["coordinate_mse"]["p99"],
         "squared activation units / coordinate", "99th percentile across positions"),
        ("coordinate_mse_max", per_position_stats["coordinate_mse"]["max"],
         "squared activation units / coordinate", "maximum across positions"),
        ("normalized_error_mean", per_position_stats["normalized_error"]["mean"], "ratio",
         "mean(residual_squared_norm / input_squared_norm); excludes tiny input norms"),
        ("normalized_error_median", per_position_stats["normalized_error"]["median"], "ratio",
         "median per-position normalized squared error"),
        ("normalized_error_p95", per_position_stats["normalized_error"]["p95"], "ratio",
         "95th percentile per-position normalized squared error"),
        ("cosine_similarity_mean", per_position_stats["cosine_similarity"]["mean"], "cosine",
         "mean(dot / (input norm * reconstruction norm)); excludes zero denominators"),
        ("cosine_similarity_median", per_position_stats["cosine_similarity"]["median"], "cosine",
         "median valid per-position cosine similarity"),
        ("cosine_similarity_p05", per_position_stats["cosine_similarity"]["p05"], "cosine",
         "5th percentile valid per-position cosine similarity"),
        ("cosine_similarity_p95", per_position_stats["cosine_similarity"]["p95"], "cosine",
         "95th percentile valid per-position cosine similarity"),
        ("reconstruction_input_norm_ratio_mean", per_position_stats["reconstruction_input_norm_ratio"]["mean"],
         "ratio", "mean(||reconstruction|| / ||input||); excludes tiny input norms"),
        ("reconstruction_input_norm_ratio_median",
         per_position_stats["reconstruction_input_norm_ratio"]["median"], "ratio",
         "median valid per-position reconstruction/input norm ratio"),
        ("reconstruction_input_norm_ratio_below_one_fraction",
         float(np.mean(ratio[position["valid_input"]] < 1.0)), "fraction",
         "fraction of valid positions where reconstruction norm is below input norm"),
        ("uncentered_input_energy", total_input_energy, "squared activation units",
         "sum of cached input squared norms"),
        ("uncentered_reconstruction_energy", total_reconstruction_energy, "squared activation units",
         "sum of cached reconstruction squared norms"),
        ("uncentered_residual_energy", total_residual_energy, "squared activation units",
         "sum of cached residual squared norms"),
        ("uncentered_energy_preserved_fraction", energy_preserved_uncentered, "fraction",
         "1 - residual energy / uncentered input energy; not R-squared"),
        ("centered_input_total_sum_squares", centered_tss, "squared activation units",
         "within-track variance sum plus between-track mean sum of squares"),
        ("centered_r_squared", r_squared_centered, "R-squared",
         "1 - residual SSE / globally centered input total sum of squares"),
        ("identity_max_absolute_error", float(np.max(position["identity_abs"])),
         "squared activation units", "max(abs(input norm² + reconstruction norm² - 2 dot - residual norm²))"),
        ("identity_max_relative_error", float(np.max(position["identity_rel"])), "ratio",
         "max(abs(identity discrepancy) / max(stored residual norm², 1e-12))"),
        ("identity_median_relative_error", float(np.median(position["identity_rel"])), "ratio",
         "median per-position identity relative error"),
        ("n_positions", N_VECTORS, "positions", "2,504 tracks * 1,497 positions"),
        ("n_tiny_input_norm_positions_excluded_from_nre", int(np.count_nonzero(~position["valid_input"])),
         "positions", f"input_squared_norm <= {NORM_EPSILON_SQ:g}"),
        ("n_zero_cosine_denominators_excluded", int(np.count_nonzero(~position["valid_cosine"])),
         "positions", "input or reconstruction norm is zero"),
    ]
    rows = [
        {"metric": name, "value": value, "units": units, "definition": definition}
        for name, value, units, definition in metric_rows
    ]
    return {
        "coordinate_mse": coordinate_mse,
        "previous_coordinate_mse": previous_mse,
        "position_stats": per_position_stats,
        "total_input_energy": total_input_energy,
        "total_reconstruction_energy": total_reconstruction_energy,
        "total_residual_energy": total_residual_energy,
        "uncentered_energy_preserved_fraction": energy_preserved_uncentered,
        "centered_input_total_sum_squares": centered_tss,
        "centered_r_squared": r_squared_centered,
        "identity_max_absolute_error": float(np.max(position["identity_abs"])),
        "identity_max_relative_error": float(np.max(position["identity_rel"])),
        "identity_median_relative_error": float(np.median(position["identity_rel"])),
        "excluded_tiny_input_norm_positions": int(np.count_nonzero(~position["valid_input"])),
        "excluded_zero_cosine_positions": int(np.count_nonzero(~position["valid_cosine"])),
        "rows": rows,
    }


def concentration_summary(errors: np.ndarray):
    flat = np.asarray(errors, dtype=np.float64).ravel()
    n = flat.size
    total = float(flat.sum(dtype=np.float64))
    order = np.argsort(flat, kind="stable")
    ranked = flat[order[::-1]]
    curve_x = np.linspace(0, 1, 1001)
    curve_y = np.zeros_like(curve_x)
    cumulative = np.cumsum(ranked, dtype=np.float64)
    for idx, fraction in enumerate(curve_x[1:], start=1):
        count = min(n, int(math.ceil(fraction * n)))
        curve_y[idx] = cumulative[count - 1] / total
    rows = []
    shares = {}
    for pct in (1, 5, 10):
        count = int(math.ceil(n * pct / 100))
        share = float(ranked[:count].sum(dtype=np.float64) / total)
        shares[str(pct)] = share
        rows.append(
            {
                "worst_position_percent": pct,
                "n_positions": count,
                "fraction_of_total_residual_sse": share,
                "mean_position_sse_in_group": float(ranked[:count].mean(dtype=np.float64)),
                "mean_position_sse_overall": float(flat.mean(dtype=np.float64)),
                "relative_mean_error": float(ranked[:count].mean() / flat.mean()),
            }
        )
    return rows, shares, curve_x, curve_y


def track_summaries(arrays, metadata, position, competition, global_p95):
    mse = position["coordinate_mse"]
    nre = position["normalized_error"]
    cosine = position["cosine"]
    ratio = position["norm_ratio"]
    xnorm = np.sqrt(position["input_squared_norm"])
    recon_norm = np.sqrt(position["reconstruction_squared_norm"])
    selected_count = np.asarray(arrays["track_feature_count"], dtype=np.int64)
    track_input_mean = np.asarray(arrays["track_input_mean"], dtype=np.float64)
    track_input_variance = np.asarray(arrays["track_input_variance"], dtype=np.float64)
    track_residual_mean = np.asarray(arrays["track_residual_mean"], dtype=np.float64)
    rows = []
    for i in range(N_TRACKS):
        track_nre = nre[i]
        track_cosine = cosine[i]
        track_ratio = ratio[i]
        rows.append(
            {
                "track_row": i,
                "track_id": metadata[i]["track_id"],
                "artist_id": metadata[i]["artist_id"],
                "genre_top": metadata[i]["genre_top"],
                "mean_coordinate_mse": float(mse[i].mean(dtype=np.float64)),
                "median_position_coordinate_mse": float(np.median(mse[i])),
                "p95_position_coordinate_mse": float(np.quantile(mse[i], 0.95)),
                "p99_position_coordinate_mse": float(np.quantile(mse[i], 0.99)),
                "mean_normalized_error": mean_or_none(track_nre),
                "mean_cosine_similarity": mean_or_none(track_cosine),
                "mean_reconstruction_input_norm_ratio": mean_or_none(track_ratio),
                "mean_input_norm": float(xnorm[i].mean(dtype=np.float64)),
                "rms_input_norm": float(np.sqrt(position["input_squared_norm"][i].mean())),
                "mean_reconstruction_norm": float(recon_norm[i].mean(dtype=np.float64)),
                "mean_topk_cutoff": float(competition["topk_cutoff"][i].mean(dtype=np.float64)),
                "mean_positive_preactivation_count": float(
                    competition["positive_preactivation_count"][i].mean(dtype=np.float64)
                ),
                "mean_excess_positives_above_32": float(
                    competition["excess_positive_above_32"][i].mean(dtype=np.float64)
                ),
                "mean_selected_activation_sum": float(
                    competition["selected_activation_sum"][i].mean(dtype=np.float64)
                ),
                "mean_selected_activation_max": float(
                    competition["selected_activation_max"][i].mean(dtype=np.float64)
                ),
                "mean_selected_features_used_per_track": int(np.count_nonzero(selected_count[i])),
                "mean_input_coordinate_variance_within_track": float(
                    track_input_variance[i].mean(dtype=np.float64)
                ),
                "input_track_mean_vector_norm": float(np.linalg.norm(track_input_mean[i])),
                "mean_residual_vector_norm": float(np.linalg.norm(track_residual_mean[i])),
                "fraction_positions_above_global_p95_mse": float(
                    np.mean(mse[i] > global_p95)
                ),
            }
        )
    ordered = sorted(rows, key=lambda row: row["mean_coordinate_mse"], reverse=True)
    for rank, row in enumerate(ordered, start=1):
        row["worst_error_rank"] = rank
    return ordered, ordered


def temporal_profile(times, position, competition):
    mse = position["coordinate_mse"]
    nre = position["normalized_error"]
    cosine = position["cosine"]
    xnorm = np.sqrt(position["input_squared_norm"])
    recon_norm = np.sqrt(position["reconstruction_squared_norm"])
    rows = []
    for p in range(N_POSITIONS):
        rows.append(
            {
                "position": p,
                "timestamp_seconds": float(times[p]),
                "mean_coordinate_mse": float(mse[:, p].mean(dtype=np.float64)),
                "median_coordinate_mse": float(np.median(mse[:, p])),
                "p05_coordinate_mse": float(np.quantile(mse[:, p], 0.05)),
                "p95_coordinate_mse": float(np.quantile(mse[:, p], 0.95)),
                "mean_normalized_error": mean_or_none(nre[:, p]),
                "mean_cosine_similarity": mean_or_none(cosine[:, p]),
                "mean_input_norm": float(xnorm[:, p].mean(dtype=np.float64)),
                "mean_reconstruction_norm": float(recon_norm[:, p].mean(dtype=np.float64)),
                "mean_topk_cutoff": float(competition["topk_cutoff"][:, p].mean(dtype=np.float64)),
                "mean_positive_preactivation_count": float(
                    competition["positive_preactivation_count"][:, p].mean(dtype=np.float64)
                ),
            }
        )
    return rows


def competition_correlations(position, competition):
    x = position["coordinate_mse"]
    output = []
    for label, values in competition.items():
        output.append(
            {
                "competition_or_activation_metric": label,
                "spearman_rho_with_coordinate_mse": spearman_full(x, values),
                "pearson_r_with_coordinate_mse": pearson_full(x, values),
                "n_positions": N_VECTORS,
                "interpretation": "descriptive association only; positions are dependent",
            }
        )
    return output


def competition_error_bins(position, competition):
    mse = position["coordinate_mse"].ravel()
    positive = competition["positive_preactivation_count"].ravel().astype(np.int32)
    cutoff = competition["topk_cutoff"].ravel()
    rows = []
    for value in np.unique(positive):
        mask = positive == value
        rows.append(
            {
                "metric": "positive_preactivation_count",
                "bin": int(value),
                "lower": int(value),
                "upper": int(value),
                "n_positions": int(mask.sum()),
                "mean_coordinate_mse": float(mse[mask].mean(dtype=np.float64)),
                "median_coordinate_mse": float(np.median(mse[mask])),
                "p95_coordinate_mse": float(np.quantile(mse[mask], 0.95)),
                "mean_competition_value": float(value),
            }
        )
    edges = np.unique(np.quantile(cutoff, np.linspace(0, 1, 21)))
    if len(edges) < 3:
        raise RuntimeError("TopK cutoff does not vary enough to construct descriptive bins.")
    bin_ids = np.digitize(cutoff, edges[1:-1], right=True)
    for idx in range(len(edges) - 1):
        mask = bin_ids == idx
        if not np.any(mask):
            continue
        rows.append(
            {
                "metric": "topk_cutoff_quantile_bin",
                "bin": idx + 1,
                "lower": float(edges[idx]),
                "upper": float(edges[idx + 1]),
                "n_positions": int(mask.sum()),
                "mean_coordinate_mse": float(mse[mask].mean(dtype=np.float64)),
                "median_coordinate_mse": float(np.median(mse[mask])),
                "p95_coordinate_mse": float(np.quantile(mse[mask], 0.95)),
                "mean_competition_value": float(cutoff[mask].mean(dtype=np.float64)),
            }
        )
    return rows


def feature_context(arrays, position, output):
    counts = np.asarray(arrays["track_feature_count"]).sum(axis=0, dtype=np.int64)
    observed = np.flatnonzero(counts)
    if len(observed) != 362:
        raise RuntimeError(f"Expected 362 observed features, found {len(observed)}.")
    feature_error_sum = np.zeros(N_FEATURES, dtype=np.float64)
    feature_nre_sum = np.zeros(N_FEATURES, dtype=np.float64)
    feature_nre_count = np.zeros(N_FEATURES, dtype=np.int64)
    errors = position["coordinate_mse"].astype(np.float32, copy=False)
    nre = position["normalized_error"].astype(np.float32, copy=False)
    valid_nre = np.isfinite(nre)
    values = np.asarray(arrays["sparse_feature_ids"])
    total_events = int(counts.sum())
    offsets = np.zeros(N_FEATURES + 1, dtype=np.int64)
    offsets[1:] = np.cumsum(counts, dtype=np.int64)
    cursor = np.zeros(N_FEATURES, dtype=np.int64)
    scratch_path = output / ".feature_position_error_scratch.bin"
    scratch = np.memmap(scratch_path, mode="w+", dtype=np.float32, shape=(total_events,))
    try:
        for start in range(0, N_TRACKS, CHUNK_TRACKS):
            end = min(start + CHUNK_TRACKS, N_TRACKS)
            id_block = np.asarray(values[start:end])
            id_flat = id_block.reshape(-1).astype(np.int64, copy=False)
            mse_block = errors[start:end].reshape(-1)
            mse_repeat = np.repeat(mse_block, TOPK)
            nre_block = nre[start:end].reshape(-1)
            nre_repeat = np.repeat(nre_block, TOPK)
            nre_valid_repeat = np.repeat(valid_nre[start:end].reshape(-1), TOPK)
            feature_error_sum += np.bincount(
                id_flat, weights=mse_repeat, minlength=N_FEATURES
            )
            feature_nre_sum += np.bincount(
                id_flat[nre_valid_repeat],
                weights=nre_repeat[nre_valid_repeat],
                minlength=N_FEATURES,
            )
            feature_nre_count += np.bincount(
                id_flat[nre_valid_repeat], minlength=N_FEATURES
            )

            order = np.argsort(id_flat, kind="stable")
            sorted_ids = id_flat[order]
            sorted_errors = mse_repeat[order]
            group_starts = np.r_[0, np.flatnonzero(sorted_ids[1:] != sorted_ids[:-1]) + 1]
            group_ends = np.r_[group_starts[1:], sorted_ids.size]
            for group_start, group_end in zip(group_starts, group_ends):
                feature = int(sorted_ids[group_start])
                size = int(group_end - group_start)
                write_at = int(offsets[feature] + cursor[feature])
                scratch[write_at : write_at + size] = sorted_errors[group_start:group_end]
                cursor[feature] += size
        scratch.flush()
        if not np.array_equal(cursor, counts):
            raise RuntimeError("Sparse event grouping did not reproduce feature support counts.")
        global_error_sum = float(position["coordinate_mse"].sum(dtype=np.float64))
        global_nre_valid = position["normalized_error"][np.isfinite(position["normalized_error"])]
        global_nre_sum = float(global_nre_valid.sum(dtype=np.float64))
        global_nre_count = int(global_nre_valid.size)
        rows = []
        for feature in observed:
            n_selected = int(counts[feature])
            n_absent = N_VECTORS - n_selected
            selected_mean = float(feature_error_sum[feature] / n_selected)
            absent_mean = float((global_error_sum - feature_error_sum[feature]) / n_absent)
            selected_nre_n = int(feature_nre_count[feature])
            absent_nre_n = global_nre_count - selected_nre_n
            selected_median = float(np.median(scratch[offsets[feature] : offsets[feature + 1]]))
            rows.append(
                {
                    "feature_id": int(feature),
                    "selected_positions": n_selected,
                    "selected_position_fraction": n_selected / N_VECTORS,
                    "mean_coordinate_mse_when_selected": selected_mean,
                    "median_coordinate_mse_when_selected": selected_median,
                    "mean_coordinate_mse_when_not_selected": absent_mean,
                    "selected_minus_not_selected_mean_coordinate_mse": selected_mean - absent_mean,
                    "mean_normalized_error_when_selected": (
                        float(feature_nre_sum[feature] / selected_nre_n)
                        if selected_nre_n
                        else None
                    ),
                    "mean_normalized_error_when_not_selected": (
                        float((global_nre_sum - feature_nre_sum[feature]) / absent_nre_n)
                        if absent_nre_n
                        else None
                    ),
                    "n_selected_positions_with_valid_normalized_error": selected_nre_n,
                    "mean_global_coordinate_mse": global_error_sum / N_VECTORS,
                    "interpretation": "descriptive context association, not a causal feature effect",
                }
            )
        scratch.flush()
        return rows
    finally:
        del scratch
        scratch_path.unlink(missing_ok=True)


def named_feature_rows(feature_rows):
    by_id = {row["feature_id"]: row for row in feature_rows}
    rows = []
    for feature in NAMED_FEATURES:
        if feature not in by_id:
            rows.append(
                {
                    "feature_id": feature,
                    "feature_group": "boundary" if feature in BOUNDARY_FEATURES else "genre/candidate",
                    "selected_positions": 0,
                    "status": "not observed on validation",
                }
            )
            continue
        rows.append(
            {
                **by_id[feature],
                "feature_group": "boundary" if feature in BOUNDARY_FEATURES else "genre/candidate",
                "status": "observed",
            }
        )
    return rows


def extreme_position_rows(arrays, position, competition, metadata, times, count, worst=True):
    mse = position["coordinate_mse"].ravel()
    if worst:
        indices = np.argpartition(mse, -count)[-count:]
        indices = indices[np.argsort(mse[indices], kind="stable")[::-1]]
    else:
        indices = np.argpartition(mse, count - 1)[:count]
        indices = indices[np.argsort(mse[indices], kind="stable")]
    ids = arrays["sparse_feature_ids"]
    vals = arrays["sparse_feature_values"]
    rows = []
    for rank, flat_index in enumerate(indices, start=1):
        track = int(flat_index // N_POSITIONS)
        pos = int(flat_index % N_POSITIONS)
        feature_ids = np.asarray(ids[track, pos], dtype=np.int64)
        activations = np.asarray(vals[track, pos], dtype=np.float64)
        order = np.argsort(activations, kind="stable")[::-1][:5]
        rows.append(
            {
                "rank": rank,
                "track_row": track,
                "track_id": metadata[track]["track_id"],
                "artist_id": metadata[track]["artist_id"],
                "genre_top": metadata[track]["genre_top"],
                "position": pos,
                "timestamp_seconds": float(times[pos]),
                "coordinate_mse": float(position["coordinate_mse"][track, pos]),
                "residual_squared_error": float(position["residual_squared_norm"][track, pos]),
                "normalized_error": (
                    float(position["normalized_error"][track, pos])
                    if np.isfinite(position["normalized_error"][track, pos])
                    else None
                ),
                "cosine_similarity": (
                    float(position["cosine"][track, pos])
                    if np.isfinite(position["cosine"][track, pos])
                    else None
                ),
                "input_norm": float(np.sqrt(position["input_squared_norm"][track, pos])),
                "reconstruction_norm": float(
                    np.sqrt(position["reconstruction_squared_norm"][track, pos])
                ),
                "reconstruction_input_norm_ratio": (
                    float(position["norm_ratio"][track, pos])
                    if np.isfinite(position["norm_ratio"][track, pos])
                    else None
                ),
                "topk_cutoff": float(competition["topk_cutoff"][track, pos]),
                "positive_preactivation_count": int(
                    competition["positive_preactivation_count"][track, pos]
                ),
                "preactivation_mean": float(
                    competition["preactivation_mean_across_features"][track, pos]
                ),
                "preactivation_std": float(
                    competition["preactivation_std_across_features"][track, pos]
                ),
                "preactivation_max": float(
                    competition["preactivation_max_across_features"][track, pos]
                ),
                "selected_activation_sum": float(
                    competition["selected_activation_sum"][track, pos]
                ),
                "selected_activation_max": float(
                    competition["selected_activation_max"][track, pos]
                ),
                "top_five_selected_features": ";".join(
                    f"{int(feature_ids[j])}:{activations[j]:.6g}" for j in order
                ),
            }
        )
    return rows


def grouped_summaries(track_rows):
    genre_groups = defaultdict(list)
    artist_groups = defaultdict(list)
    artist_genres = defaultdict(set)
    for row in track_rows:
        genre_groups[row["genre_top"]].append(row)
        artist_groups[row["artist_id"]].append(row)
        artist_genres[row["artist_id"]].add(row["genre_top"])
    genre_rows = []
    for genre, rows in sorted(genre_groups.items()):
        artists = {row["artist_id"] for row in rows}
        genre_rows.append(
            {
                "genre": genre,
                "tracks": len(rows),
                "unique_artists": len(artists),
                "supported_at_50_tracks": len(rows) >= GENRE_ACTIVITY_THRESHOLD,
                "mean_track_coordinate_mse": float(
                    np.mean([row["mean_coordinate_mse"] for row in rows], dtype=np.float64)
                ),
                "median_track_coordinate_mse": float(
                    np.median([row["mean_coordinate_mse"] for row in rows])
                ),
                "p95_track_coordinate_mse": float(
                    np.quantile([row["mean_coordinate_mse"] for row in rows], 0.95)
                ),
                "mean_track_normalized_error": mean_or_none(
                    np.asarray([row["mean_normalized_error"] for row in rows], dtype=object)
                ),
                "median_track_normalized_error": median_or_none(
                    np.asarray([row["mean_normalized_error"] for row in rows], dtype=object)
                ),
                "mean_track_cosine_similarity": mean_or_none(
                    np.asarray([row["mean_cosine_similarity"] for row in rows], dtype=object)
                ),
                "median_track_cosine_similarity": median_or_none(
                    np.asarray([row["mean_cosine_similarity"] for row in rows], dtype=object)
                ),
                "descriptive_only": True,
            }
        )
    artist_rows = []
    for artist, rows in sorted(artist_groups.items()):
        artist_rows.append(
            {
                "artist_id": artist,
                "tracks": len(rows),
                "genres_present": ";".join(sorted(artist_genres[artist])),
                "mean_track_coordinate_mse": float(
                    np.mean([row["mean_coordinate_mse"] for row in rows], dtype=np.float64)
                ),
                "median_track_coordinate_mse": float(
                    np.median([row["mean_coordinate_mse"] for row in rows])
                ),
                "mean_track_normalized_error": mean_or_none(
                    np.asarray([row["mean_normalized_error"] for row in rows], dtype=object)
                ),
                "mean_track_cosine_similarity": mean_or_none(
                    np.asarray([row["mean_cosine_similarity"] for row in rows], dtype=object)
                ),
            }
        )
    return genre_rows, artist_rows


def make_figures(output, position, concentration, temporal, competition, track_rows, genre_rows):
    figures = []
    mse = position["coordinate_mse"].ravel()
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.1))
    axes[0].hist(mse, bins=70, color=BLUE, alpha=0.86, edgecolor="white", linewidth=0.25)
    axes[0].axvline(np.median(mse), color=ORANGE, linewidth=1.4, label="Median")
    axes[0].set_xlabel("Per-position coordinate MSE")
    axes[0].set_ylabel("Validation positions")
    axes[0].set_title("Position-wise reconstruction error")
    axes[0].legend(frameon=False)
    axes[1].plot(concentration[2] * 100, concentration[3] * 100, color=TEAL, linewidth=2)
    axes[1].plot([0, 100], [0, 100], linestyle="--", color=GRAY, linewidth=1, label="Uniform SSE share")
    axes[1].set_xlim(0, 100)
    axes[1].set_ylim(0, 100)
    axes[1].set_xlabel("Worst-ranked positions included (%)")
    axes[1].set_ylabel("Cumulative residual SSE (%)")
    axes[1].set_title("Residual-error concentration")
    axes[1].legend(frameon=False)
    figures.extend(save_figure(fig, output, "figure_A_reconstruction_distribution"))

    fig, ax = plt.subplots(figsize=(8.6, 4.4))
    x = np.asarray([row["timestamp_seconds"] for row in temporal])
    mean = np.asarray([row["mean_coordinate_mse"] for row in temporal])
    median = np.asarray([row["median_coordinate_mse"] for row in temporal])
    p05 = np.asarray([row["p05_coordinate_mse"] for row in temporal])
    p95 = np.asarray([row["p95_coordinate_mse"] for row in temporal])
    ax.axvspan(0, 1, color=GRAY, alpha=0.08, linewidth=0)
    ax.axvspan(29, 30, color=GRAY, alpha=0.08, linewidth=0)
    ax.fill_between(x, p05, p95, color=BLUE, alpha=0.13, label="Position-level 5th–95th percentile")
    ax.plot(x, mean, color=BLUE, linewidth=1.7, label="Mean")
    ax.plot(x, median, color=ORANGE, linewidth=1.2, label="Median")
    ax.set_xlabel("Time (seconds; cache metadata mapping)")
    ax.set_ylabel("Per-position coordinate MSE")
    ax.set_title("Reconstruction error across relative track position")
    ax.set_xlim(0, 30)
    ax.legend(frameon=False, ncol=1)
    figures.extend(save_figure(fig, output, "figure_B_temporal_reconstruction_profile"))

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))
    positives = competition["positive_preactivation_count"].ravel().astype(np.int32)
    for value in np.unique(positives):
        mask = positives == value
        axes[0].plot(
            value,
            mse[mask].mean(dtype=np.float64),
            marker="o",
            markersize=2.7,
            color=BLUE,
            alpha=0.78,
        )
    axes[0].set_xlabel("Positive preactivation features per position")
    axes[0].set_ylabel("Mean coordinate MSE")
    axes[0].set_title("Error by positive-feature count")
    cut = competition["topk_cutoff"].ravel()
    edges = np.unique(np.quantile(cut, np.linspace(0, 1, 21)))
    bin_ids = np.digitize(cut, edges[1:-1], right=True)
    centers, means, lows, highs = [], [], [], []
    for idx in range(len(edges) - 1):
        mask = bin_ids == idx
        if not np.any(mask):
            continue
        centers.append(float(cut[mask].mean(dtype=np.float64)))
        means.append(float(mse[mask].mean(dtype=np.float64)))
        lows.append(float(np.quantile(mse[mask], 0.1)))
        highs.append(float(np.quantile(mse[mask], 0.9)))
    axes[1].fill_between(centers, lows, highs, color=TEAL, alpha=0.16, label="10th–90th percentile")
    axes[1].plot(centers, means, color=TEAL, marker="o", markersize=3, linewidth=1.6, label="Mean")
    axes[1].set_xlabel("TopK cutoff (20 quantile bins)")
    axes[1].set_ylabel("Per-position coordinate MSE")
    axes[1].set_title("Error by TopK cutoff")
    axes[1].legend(frameon=False)
    figures.extend(save_figure(fig, output, "figure_C_reconstruction_vs_topk_pressure"))

    supported = [row for row in genre_rows if row["supported_at_50_tracks"]]
    supported.sort(key=lambda row: row["median_track_coordinate_mse"])
    genre_order = [row["genre"] for row in supported]
    by_genre = defaultdict(list)
    for row in track_rows:
        by_genre[row["genre_top"]].append(row["mean_coordinate_mse"])
    fig, ax = plt.subplots(figsize=(10.4, 4.9))
    box = ax.boxplot(
        [by_genre[genre] for genre in genre_order],
        labels=[f"{genre}\n(n={len(by_genre[genre])})" for genre in genre_order],
        patch_artist=True,
        showfliers=False,
        medianprops={"color": ORANGE, "linewidth": 1.5},
        whiskerprops={"color": GRAY},
        capprops={"color": GRAY},
    )
    for idx, patch in enumerate(box["boxes"]):
        patch.set_facecolor(TEAL if idx % 2 else BLUE)
        patch.set_alpha(0.68)
    ax.set_ylabel("Track mean coordinate MSE")
    ax.set_title("Track-level reconstruction variation by supported genre")
    ax.tick_params(axis="x", labelrotation=25)
    figures.extend(save_figure(fig, output, "figure_D_track_reconstruction_by_genre"))
    return figures


def top_rows(rows, key, n=3, reverse=True):
    return sorted(rows, key=lambda row: row[key], reverse=reverse)[:n]


def make_readme(summary, tracks_sorted, temporal, correlations, feature_rows, named_rows, genres, artists, conc_rows):
    p = summary["position_stats"]
    temporal_means = np.asarray([row["mean_coordinate_mse"] for row in temporal])
    times = np.asarray([row["timestamp_seconds"] for row in temporal])
    first = temporal_means[times < 1]
    last = temporal_means[times >= 29]
    middle = temporal_means[(times >= 1) & (times < 29)]
    first_mean = float(first.mean())
    last_mean = float(last.mean())
    middle_mean = float(middle.mean())
    peak_idx = int(np.argmax(temporal_means))
    low_idx = int(np.argmin(temporal_means))
    track_values = np.asarray([row["mean_coordinate_mse"] for row in tracks_sorted])
    track_stats = array_stats(track_values)
    worst_tracks = tracks_sorted[:5]
    best_tracks = list(reversed(tracks_sorted[-5:]))
    high_fraction_median = float(
        np.median([row["fraction_positions_above_global_p95_mse"] for row in tracks_sorted])
    )
    high_fraction_worst = float(
        np.mean([row["fraction_positions_above_global_p95_mse"] for row in worst_tracks])
    )
    correlations_by_name = {row["competition_or_activation_metric"]: row for row in correlations}
    key_corr_names = [
        "positive_preactivation_count",
        "topk_cutoff",
        "selected_activation_sum",
        "selected_activation_max",
        "preactivation_std_across_features",
        "preactivation_max_across_features",
    ]
    corr_md = "\n".join(
        f"| {name} | {correlations_by_name[name]['spearman_rho_with_coordinate_mse']:+.4f} | "
        f"{correlations_by_name[name]['pearson_r_with_coordinate_mse']:+.4f} |"
        for name in key_corr_names
    )
    named_lines = []
    for row in named_rows:
        if row["status"] != "observed":
            named_lines.append(f"| {row['feature_id']} | : | not observed | : | : | : |")
        else:
            named_lines.append(
                f"| {row['feature_id']} | {row['selected_positions']:,} | observed | "
                f"{row['mean_coordinate_mse_when_selected']:.6g} | "
                f"{row['mean_coordinate_mse_when_not_selected']:.6g} | "
                f"{row['selected_minus_not_selected_mean_coordinate_mse']:+.6g} |"
            )
    feature_top = top_rows(feature_rows, "selected_minus_not_selected_mean_coordinate_mse", 5)
    feature_bottom = sorted(
        feature_rows, key=lambda row: row["selected_minus_not_selected_mean_coordinate_mse"]
    )[:5]
    feature_context_lines = [
        *[
            f"| {r['feature_id']} | {r['selected_positions']:,} | "
            f"{r['selected_minus_not_selected_mean_coordinate_mse']:+.6g} |"
            for r in feature_top
        ],
        *[
            f"| {r['feature_id']} | {r['selected_positions']:,} | "
            f"{r['selected_minus_not_selected_mean_coordinate_mse']:+.6g} |"
            for r in feature_bottom
        ],
    ]
    genre_supported = sorted(
        [row for row in genres if row["supported_at_50_tracks"]],
        key=lambda row: row["mean_track_coordinate_mse"],
        reverse=True,
    )
    genre_lines = "\n".join(
        f"| {r['genre']} | {r['tracks']} | {r['unique_artists']} | "
        f"{r['mean_track_coordinate_mse']:.6g} | {r['median_track_coordinate_mse']:.6g} | "
        f"{r['mean_track_normalized_error']:.6g} | {r['mean_track_cosine_similarity']:.6g} |"
        for r in genre_supported
    )
    worst_artist = top_rows(artists, "mean_track_coordinate_mse", 3)
    best_artist = sorted(artists, key=lambda row: row["mean_track_coordinate_mse"])[:3]
    artist_lines = "\n".join(
        f"| {r['artist_id']} | {r['tracks']} | {r['mean_track_coordinate_mse']:.6g} |"
        for r in (worst_artist + best_artist)
    )
    concentration = {str(row["worst_position_percent"]): row for row in conc_rows}
    track_ratio = track_stats["p95"] / max(track_stats["p05"], 1e-15)
    low_cos = p["cosine_similarity"]["p05"]
    strong_corr = max(
        [abs(row["spearman_rho_with_coordinate_mse"] or 0.0) for row in correlations]
    )
    top_corr = max(
        correlations,
        key=lambda row: abs(row["spearman_rho_with_coordinate_mse"] or 0.0),
    )
    named_max = max(
        [row for row in named_rows if row["status"] == "observed"],
        key=lambda row: row["selected_minus_not_selected_mean_coordinate_mse"],
    )
    named_min = min(
        [row for row in named_rows if row["status"] == "observed"],
        key=lambda row: row["selected_minus_not_selected_mean_coordinate_mse"],
    )
    norm_mean = summary["position_stats"]["reconstruction_input_norm_ratio"]["mean"]
    norm_below = summary["norm_ratio_below_one_fraction"]
    return f"""# Step 7 : Layer-6 SAE reconstruction analysis

## 1. Motivation and scope

This validation-only analysis asks how well the frozen MusicGen-small Layer-6 SAE (1,024-dimensional input, 4,096-feature dictionary, TopK 32) reconstructs cached validation representations, and how error varies across positions, tracks, competition pressure, selected-feature contexts, and metadata groups. It is descriptive; it makes no semantic or causal claims. No audio was read or played. No test split, model rerun, SAE rerun, or cache rebuild was used.

## 2. Cache semantics

The definitive cache builder documents `input_squared_norm`, `reconstruction_squared_norm`, `residual_squared_norm`, and `input_reconstruction_dot` as per-track × per-position statistics, each shape `(2504, 1497)`, float32; each is a sum over the 1,024 representation coordinates. Track input means and population variances have shape `(2504, 1024)` and summarize positions within each track. Position input means and population variances have shape `(1497, 1024)` and summarize tracks at each relative position. `track_residual_mean` and `position_residual_mean` are corresponding means of residual coordinates. `topk_cutoff`, positive preactivation counts, and preactivation mean/std/max are per position; the preactivation mean/std/max are across the 4,096 encoder features, not featurewise temporal means. Sparse IDs/values have shape `(2504,1497,32)`. All source arrays were memory-mapped read-only. The deterministic raw input sample is `(2504,32,1024)` at the 32 positions in `raw_sample_positions.npy`; it contains inputs only, not matching reconstructed vectors, so it was inspected but not used as a substitute for full reconstruction vectors.

The exact position timestamp is `earliest_codebook_frame_seconds = (position + 3)/50`, verified against `position_metadata.csv`: 0.06–29.98 seconds. The cache and all metadata paths/groups are validation-only.

## 3. Validation and reconstruction identity

Stage A verified 2,504 unique, row-aligned validation tracks, 1,497 positions per track, 3,748,488 total positions, 1,024 dimensions, expected shapes/dtypes, read-only mappings, finite numeric arrays, nonnegative squared norms/variances, 119,951,616 selected events, and featurewise counts equal to Step 1. Steps 1–6 reports/validation/provenance were checked before analysis. Their output files and analysis scripts were SHA256-snapshotted before and after; the cache source arrays used here were also hashed against the cache manifest and checked unchanged.

For each position the identity was independently recomputed as `input_squared_norm + reconstruction_squared_norm - 2 * input_reconstruction_dot` and compared with stored residual squared norm. The maximum absolute discrepancy was {summary['identity_max_absolute_error']:.8g}; maximum / median relative discrepancy were {summary['identity_max_relative_error']:.8g} / {summary['identity_median_relative_error']:.8g}, using `abs(discrepancy)/max(stored_residual_squared_norm, 1e-12)`. The maximum is below the fixed `1e-4` Step 1 tolerance and is compared in validation.json with Step 1's {summary['previous_identity_relative_error']:.8g}. Full-validation coordinate MSE reproduces the Step 1 value to `rtol=1e-12`.

## 4. Metric definitions

- Per-position squared error is the cached `residual_squared_norm`; coordinate MSE is this value divided by 1,024. The global coordinate MSE is the float64 sum of residual squared norms divided by `3,748,488 × 1,024`; it is not SAE Lens's sum-over-dimensions training diagnostic.
- Normalized reconstruction error (NRE) is residual squared norm / input squared norm. Positions with input squared norm `<= 1e-12` are excluded and counted explicitly; there were {summary['excluded_tiny_input_norm_positions']:,}. Cosine is dot / sqrt(input squared norm × reconstruction squared norm); zero denominators are excluded ({summary['excluded_zero_cosine_positions']:,}) and valid results are range-checked before numerical clipping to [-1,1].
- Norm ratio is `||reconstruction||/||input||` per position. Values below 1 indicate shrinkage of vector norm at that position, not coordinatewise shrinkage.
- Uncentered energy preservation is `1 - residual SSE / sum(input squared norm)` and is not called R². Centered R² uses global centered input total sum of squares computed from per-track coordinate means and population variances: `T × sum(track_variance + (track_mean - global_mean)^2)`, where `T=1497`.
- Track/genre/artist results aggregate per-position metrics descriptively. No position-wise or track-wise p-values are reported.

## 5. Global reconstruction quality

The exact full-validation coordinate MSE is **{summary['coordinate_mse']:.16g}**; Step 1's independent value is {summary['previous_coordinate_mse']:.16g}. Per-position coordinate MSE has mean {p['coordinate_mse']['mean']:.6g}, median {p['coordinate_mse']['median']:.6g}, p05 {p['coordinate_mse']['p05']:.6g}, p95 {p['coordinate_mse']['p95']:.6g}, p99 {p['coordinate_mse']['p99']:.6g}, and maximum {p['coordinate_mse']['max']:.6g}. Mean/median NRE are {p['normalized_error']['mean']:.6g}/{p['normalized_error']['median']:.6g}; mean/median cosine are {p['cosine_similarity']['mean']:.6g}/{p['cosine_similarity']['median']:.6g}, with p05 cosine {low_cos:.6g}. Centered R² is {summary['centered_r_squared']:.6g}; uncentered input energy preserved is {summary['uncentered_energy_preserved_fraction']:.6g}. These metrics characterize different aspects and should be read together.

## 6. Error concentration

| Worst-ranked positions | Positions | Fraction of total residual SSE | Mean error relative to corpus mean |
|---:|---:|---:|---:|
{chr(10).join(f"| {pct}% | {concentration[pct]['n_positions']:,} | {concentration[pct]['fraction_of_total_residual_sse']:.2%} | {concentration[pct]['relative_mean_error']:.2f}× |" for pct in ("1", "5", "10"))}

The Lorenz-style curve ranks positions from highest to lowest error. These values determine whether a small tail dominates the global error; they are not evidence about why those positions are difficult.

## 7. Track-level variation

Track mean coordinate MSE has p05/median/p95 {track_stats['p05']:.6g}/{track_stats['median']:.6g}/{track_stats['p95']:.6g}; the p95-to-p05 ratio is {track_ratio:.3g}. Worst tracks (mean MSE) are:

| Track ID | Genre | Artist | Mean MSE | Median position MSE | Track p95 position MSE | Fraction positions above global p95 |
|---|---|---|---:|---:|---:|---:|
{chr(10).join(f"| {r['track_id']} | {r['genre_top']} | {r['artist_id']} | {r['mean_coordinate_mse']:.6g} | {r['median_position_coordinate_mse']:.6g} | {r['p95_position_coordinate_mse']:.6g} | {r['fraction_positions_above_global_p95_mse']:.2%} |" for r in worst_tracks)}

Best tracks (mean MSE) are:

| Track ID | Genre | Artist | Mean MSE | Median position MSE | Track p95 position MSE |
|---|---|---|---:|---:|---:|
{chr(10).join(f"| {r['track_id']} | {r['genre_top']} | {r['artist_id']} | {r['mean_coordinate_mse']:.6g} | {r['median_position_coordinate_mse']:.6g} | {r['p95_position_coordinate_mse']:.6g} |" for r in best_tracks)}

The median track has {high_fraction_median:.2%} of positions above the corpus-wide position p95; the five highest-error tracks average {high_fraction_worst:.2%}. Comparing track means, medians, p95s and tail fractions indicates whether high track error is broad within those tracks or driven by isolated positions. `artist_reconstruction_summary.csv` provides descriptive means by artist; these are summaries, not independent-population inference.

## 8. Temporal reconstruction profile

Across relative positions, mean coordinate MSE is {first_mean:.6g} during the first second, {middle_mean:.6g} during seconds 1–29, and {last_mean:.6g} during the last second. The first/last relative to middle differences are {(first_mean-middle_mean)/middle_mean:+.2%}/{(last_mean-middle_mean)/middle_mean:+.2%}. The highest/lowest relative-position mean errors occur at {times[peak_idx]:.2f}s ({temporal_means[peak_idx]:.6g}) / {times[low_idx]:.2f}s ({temporal_means[low_idx]:.6g}). Inspect the complete per-position profile before interpreting these summary windows as a trend.

Named boundary candidates from Step 2 are checked in feature contexts below; this is a comparison of selected versus unselected positions, not evidence that a boundary-associated feature causes reconstruction error.

## 9. Reconstruction versus TopK competition

Full-corpus Spearman correlations use exact average ranks with ties on all 3,748,488 positions. No naive significance tests are reported.

| Position metric | Spearman ρ with coordinate MSE | Pearson r |
|---|---:|---:|
{corr_md}

For the required question on activation magnitude, selected activation sum has Spearman ρ={correlations_by_name['selected_activation_sum']['spearman_rho_with_coordinate_mse']:+.4f} and selected activation maximum has ρ={correlations_by_name['selected_activation_max']['spearman_rho_with_coordinate_mse']:+.4f}. The largest absolute correlation among the examined pressure/activation summaries is `{top_corr['competition_or_activation_metric']}` (ρ={top_corr['spearman_rho_with_coordinate_mse']:+.4f}); the correlation magnitude is {strong_corr:.4f}. These are descriptive associations with dependent positions. Binned summaries and full correlation rows are in `competition_error_bins.csv` and `reconstruction_competition_correlations.csv`; they do not identify TopK as a cause.

## 10. Reconstruction and SAE feature context

For each of 362 observed selected features, the feature table reports selected-position support, mean/median error when selected, mean NRE when selected, and mean error in positions where it was not selected. Median selected error is exact, computed from a temporary grouped scratch file that is removed after use. The global comparison is frequency-confounded and is not a feature effect.

| Feature | Selected positions | Selected-minus-not-selected mean coordinate MSE |
|---:|---:|---:|
{chr(10).join(feature_context_lines)}

The named Step 2 boundary and Step 3/4 genre candidates are:

| Feature | Selected positions | Status | Mean MSE when selected | Mean MSE when not selected | Difference |
|---:|---:|---|---:|---:|---:|
{chr(10).join(named_lines)}

Among these named features, feature {named_max['feature_id']} has the largest positive selected-minus-not-selected mean MSE ({named_max['selected_minus_not_selected_mean_coordinate_mse']:+.6g}); feature {named_min['feature_id']} has the most negative difference ({named_min['selected_minus_not_selected_mean_coordinate_mse']:+.6g}). Differences do not establish causality and can reflect feature frequency, track mix, temporal position, or input magnitude.

## 11. Genre/metadata descriptive results

Genres with at least {GENRE_ACTIVITY_THRESHOLD} tracks are shown below; all genres remain in `genre_reconstruction_summary.csv` with support flags. Comparisons are descriptive and tracks share artists.

| Genre | Tracks | Artists | Mean track MSE | Median track MSE | Mean track NRE | Mean track cosine |
|---|---:|---:|---:|---:|---:|---:|
{genre_lines}

The highest-mean supported group is {genre_supported[0]['genre']} ({genre_supported[0]['mean_track_coordinate_mse']:.6g}); the lowest is {genre_supported[-1]['genre']} ({genre_supported[-1]['mean_track_coordinate_mse']:.6g}). Artist summaries show the three highest and lowest artist means:

| Artist | Tracks | Mean track MSE |
|---:|---:|---:|
{artist_lines}

These metadata summaries cannot isolate genre effects from artist composition, amplitude, production, or other correlated track properties. In particular, Classical support and artist imbalance remain limitations inherited from earlier steps.

## 12. Answers to the 12 requested questions

1. **Exact full-validation coordinate MSE:** {summary['coordinate_mse']:.16g}.
2. **Typical per-position error:** median coordinate MSE {p['coordinate_mse']['median']:.6g}; mean {p['coordinate_mse']['mean']:.6g}.
3. **Position variability:** p05–p95 is {p['coordinate_mse']['p05']:.6g}–{p['coordinate_mse']['p95']:.6g}, with p99 {p['coordinate_mse']['p99']:.6g}.
4. **Concentration:** the worst 1%, 5%, and 10% account for {concentration['1']['fraction_of_total_residual_sse']:.2%}, {concentration['5']['fraction_of_total_residual_sse']:.2%}, and {concentration['10']['fraction_of_total_residual_sse']:.2%} of residual SSE, respectively.
5. **Time:** first-, middle-, and last-window mean errors are {first_mean:.6g}, {middle_mean:.6g}, and {last_mean:.6g}; the profile's relative-position maximum is {times[peak_idx]:.2f}s. This is a descriptive profile, not causal evidence.
6. **Tracks:** track mean MSE p05/median/p95 is {track_stats['p05']:.6g}/{track_stats['median']:.6g}/{track_stats['p95']:.6g}, a p95/p05 ratio of {track_ratio:.3g}; named extremes are tabulated above.
7. **TopK pressure:** the largest absolute full-position Spearman association is {top_corr['competition_or_activation_metric']} (ρ={top_corr['spearman_rho_with_coordinate_mse']:+.4f}); this is not a TopK causal effect.
8. **Selected magnitude:** selected activation sum/max correlations are ρ={correlations_by_name['selected_activation_sum']['spearman_rho_with_coordinate_mse']:+.4f}/ {correlations_by_name['selected_activation_max']['spearman_rho_with_coordinate_mse']:+.4f}.
9. **Named features:** feature {named_max['feature_id']} has the largest named-feature error increase and feature {named_min['feature_id']} the largest decrease; all named features and supports are listed in `named_feature_reconstruction_summary.csv`.
10. **Genres/artists:** supported genre mean track MSE spans {genre_supported[-1]['mean_track_coordinate_mse']:.6g}–{genre_supported[0]['mean_track_coordinate_mse']:.6g}; differences remain confounded and descriptive.
11. **Norm scale:** mean reconstruction/input norm ratio is {norm_mean:.6g}, and {norm_below:.2%} of valid positions have a ratio below one; this indicates average norm shrinkage if ratio <1, not coordinatewise shrinkage.
12. **Faithfulness:** the SAE provides an approximation with global coordinate MSE {summary['coordinate_mse']:.6g}, mean NRE {p['normalized_error']['mean']:.6g}, mean cosine {p['cosine_similarity']['mean']:.6g}, and centered R² {summary['centered_r_squared']:.6g}. Whether it is sufficiently faithful depends on the downstream interpretability question; error heterogeneity, low-tail cosine, track/temporal variation, and feature-context associations should be considered. This analysis does not establish semantic preservation.

## 13. Limitations

The cache contains per-position norms and dot products, but not full reconstruction vectors. Thus this analysis cannot inspect coordinatewise reconstruction errors or exact per-coordinate reconstruction variance. Input means/variances and residual means can describe centering and aggregate variation, but do not recover residual covariance or reconstructed variance. No audio interpretation, semantic feature labels, interventions, cross-layer comparison, test evaluation, p-values, or causal conclusions are included. Positions are dependent within tracks and artists contribute multiple tracks. Genre and artist summaries are susceptible to composition, scale, and other confounding. Float32 cached sufficient statistics impose rounding limits; the identity check is compared with Step 1's fixed tolerance.

## 14. Reproduction and output inventory

From the project root, run:

```sh
python3 analysis/layer6_v2/07_reconstruction_analysis.py
```

The default invocation performs two complete analyses into distinct output directories, compares all deterministic products byte-for-byte (excluding timestamped provenance), removes the temporary rerun directory, and records the result in `validation.json`. Large arrays are memory-mapped read-only. No model inference or cache regeneration is performed.

Outputs: `global_reconstruction_summary.csv`, `reconstruction_error_concentration.csv`, `track_reconstruction_summary.csv`, `temporal_reconstruction_profile.csv`, `reconstruction_competition_correlations.csv`, `competition_error_bins.csv`, `feature_reconstruction_context.csv`, `named_feature_reconstruction_summary.csv`, `high_error_positions.csv`, `low_error_positions.csv`, `genre_reconstruction_summary.csv`, `artist_reconstruction_summary.csv`, `summary.json`, `validation.json`, `provenance.json`, and Figures A–D in PNG/PDF/SVG.
"""


def run_analysis(output: Path, *, write_readme: bool = True) -> dict:
    output.mkdir(parents=True, exist_ok=True)
    if output.resolve() == CACHE.resolve() or any(
        output.resolve() == prior.resolve() or output.resolve().is_relative_to(prior.resolve())
        for prior in STEP_OUTPUTS
    ):
        raise ValueError(f"Refusing to write into cache or Steps 1–6: {output}")
    print("Stage A: validating read-only cache inputs and prior-step records.", flush=True)
    previous_hashes = snapshot_previous_files()
    arrays, metadata, times, _, source_hashes, step_statuses, step1_postrun = (
        load_and_validate_inputs()
    )
    print("Stage B: validating reconstruction identity and deriving position metrics.", flush=True)
    position = make_position_metrics(arrays)
    competition = build_competition_arrays(arrays)
    summary = global_summary(position, arrays, step1_postrun)
    summary["norm_ratio_below_one_fraction"] = float(
        np.mean(position["norm_ratio"][position["valid_input"]] < 1.0)
    )
    summary["previous_identity_relative_error"] = float(
        step1_postrun["reconstruction_identity_max_relative_error"]
    )
    summary["valid_position_mse_reproduction"] = abs(
        summary["coordinate_mse"] - summary["previous_coordinate_mse"]
    )
    concentration_rows, concentration_shares, curve_x, curve_y = concentration_summary(
        position["residual_squared_norm"]
    )

    print("Stage C: aggregating tracks, temporal profiles, and competition diagnostics.", flush=True)
    global_p95 = summary["position_stats"]["coordinate_mse"]["p95"]
    track_rows, tracks_sorted = track_summaries(
        arrays, metadata, position, competition, global_p95
    )
    temporal = temporal_profile(times, position, competition)
    correlations = competition_correlations(position, competition)
    competition_bins = competition_error_bins(position, competition)
    genre_rows, artist_rows = grouped_summaries(track_rows)
    print("Stage D: aggregating feature contexts and diagnostic extremes.", flush=True)
    feature_rows = feature_context(arrays, position, output)
    named_rows = named_feature_rows(feature_rows)
    high_rows = extreme_position_rows(
        arrays, position, competition, metadata, times, 100, worst=True
    )
    low_rows = extreme_position_rows(
        arrays, position, competition, metadata, times, 50, worst=False
    )

    # Global means must agree with both equal-length track and temporal aggregations.
    track_weighted_mean = float(
        np.mean([row["mean_coordinate_mse"] for row in track_rows], dtype=np.float64)
    )
    temporal_mean = float(np.mean([row["mean_coordinate_mse"] for row in temporal], dtype=np.float64))
    if not np.isclose(track_weighted_mean, summary["coordinate_mse"], rtol=1e-12):
        raise RuntimeError("Track-level coordinate MSE means do not reproduce the global value.")
    if not np.isclose(temporal_mean, summary["coordinate_mse"], rtol=1e-12):
        raise RuntimeError("Temporal coordinate MSE means do not reproduce the global value.")
    if len(track_rows) != N_TRACKS or len(temporal) != N_POSITIONS:
        raise RuntimeError("Track or temporal aggregation row count invariant failed.")
    if len(feature_rows) != 362 or int(sum(row["selected_positions"] for row in feature_rows)) != EXPECTED_EVENTS:
        raise RuntimeError("Feature-context support does not reproduce selected event totals.")
    if len(genre_rows) != len({row["genre_top"] for row in metadata}):
        raise RuntimeError("Genre summary does not retain all metadata genres.")
    if any(row["tracks"] < GENRE_ACTIVITY_THRESHOLD for row in genre_rows if row["supported_at_50_tracks"]):
        raise RuntimeError("A genre marked supported violates the fixed support threshold.")

    write_csv(output / "global_reconstruction_summary.csv", summary["rows"])
    write_csv(output / "reconstruction_error_concentration.csv", concentration_rows)
    write_csv(output / "track_reconstruction_summary.csv", track_rows)
    write_csv(output / "temporal_reconstruction_profile.csv", temporal)
    write_csv(output / "reconstruction_competition_correlations.csv", correlations)
    write_csv(output / "competition_error_bins.csv", competition_bins)
    write_csv(output / "feature_reconstruction_context.csv", feature_rows)
    write_csv(output / "named_feature_reconstruction_summary.csv", named_rows)
    write_csv(output / "high_error_positions.csv", high_rows)
    write_csv(output / "low_error_positions.csv", low_rows)
    write_csv(output / "genre_reconstruction_summary.csv", genre_rows)
    write_csv(output / "artist_reconstruction_summary.csv", artist_rows)
    csv_outputs = [
        "global_reconstruction_summary.csv",
        "reconstruction_error_concentration.csv",
        "track_reconstruction_summary.csv",
        "temporal_reconstruction_profile.csv",
        "reconstruction_competition_correlations.csv",
        "competition_error_bins.csv",
        "feature_reconstruction_context.csv",
        "named_feature_reconstruction_summary.csv",
        "high_error_positions.csv",
        "low_error_positions.csv",
        "genre_reconstruction_summary.csv",
        "artist_reconstruction_summary.csv",
    ]
    for filename in csv_outputs:
        audit_csv_finite(output / filename)

    temporal_means = np.asarray([row["mean_coordinate_mse"] for row in temporal])
    temporal_times = np.asarray([row["timestamp_seconds"] for row in temporal])
    summary_json = {
        "scope": "validation-only Layer-6 reconstruction analysis",
        "tracks": N_TRACKS,
        "positions_per_track": N_POSITIONS,
        "positions": N_VECTORS,
        "representation_dimensions": N_DIMS,
        "selected_events": EXPECTED_EVENTS,
        "observed_selected_features": len(feature_rows),
        "coordinate_mse": summary["coordinate_mse"],
        "previous_coordinate_mse": summary["previous_coordinate_mse"],
        "position_stats": summary["position_stats"],
        "identity_max_absolute_error": summary["identity_max_absolute_error"],
        "identity_max_relative_error": summary["identity_max_relative_error"],
        "identity_median_relative_error": summary["identity_median_relative_error"],
        "previous_identity_relative_error": summary["previous_identity_relative_error"],
        "excluded_tiny_input_norm_positions": summary["excluded_tiny_input_norm_positions"],
        "excluded_zero_cosine_positions": summary["excluded_zero_cosine_positions"],
        "uncentered_energy_preserved_fraction": summary["uncentered_energy_preserved_fraction"],
        "centered_input_total_sum_squares": summary["centered_input_total_sum_squares"],
        "centered_r_squared": summary["centered_r_squared"],
        "norm_ratio_below_one_fraction": summary["norm_ratio_below_one_fraction"],
        "error_concentration_shares": concentration_shares,
        "track_mean_coordinate_mse_stats": array_stats(
            np.asarray([row["mean_coordinate_mse"] for row in track_rows])
        ),
        "temporal_mean_coordinate_mse": {
            "first_second": float(temporal_means[temporal_times < 1].mean()),
            "middle_seconds_1_to_29": float(
                temporal_means[(temporal_times >= 1) & (temporal_times < 29)].mean()
            ),
            "last_second": float(temporal_means[temporal_times >= 29].mean()),
            "peak_time_seconds": float(temporal_times[int(np.argmax(temporal_means))]),
            "peak_mean_mse": float(np.max(temporal_means)),
            "minimum_time_seconds": float(temporal_times[int(np.argmin(temporal_means))]),
            "minimum_mean_mse": float(np.min(temporal_means)),
        },
        "competition_correlations": correlations,
        "genre_support_threshold_tracks": GENRE_ACTIVITY_THRESHOLD,
        "genre_summary_supported": sum(row["supported_at_50_tracks"] for row in genre_rows),
        "artist_count": len(artist_rows),
        "raw_activation_sample_used_for_metrics": False,
        "test_data_accessed": False,
    }
    write_json(output / "summary.json", summary_json)

    figures = make_figures(
        output,
        position,
        (concentration_rows, concentration_shares, curve_x, curve_y),
        temporal,
        competition,
        track_rows,
        genre_rows,
    )

    # Rerun checks are attached by main() after the independent complete run.
    validation = {
        "status": "PENDING_DETERMINISM_RERUN",
        "tracks": N_TRACKS,
        "positions_per_track": N_POSITIONS,
        "positions": N_VECTORS,
        "dimensions": N_DIMS,
        "selected_events": EXPECTED_EVENTS,
        "observed_selected_features": len(feature_rows),
        "input_shapes_dtypes_readonly_finite": True,
        "metadata_aligned_validation_only": True,
        "step_1_to_6_statuses": step_statuses,
        "reconstruction_identity": {
            "max_absolute_error": summary["identity_max_absolute_error"],
            "max_relative_error": summary["identity_max_relative_error"],
            "median_relative_error": summary["identity_median_relative_error"],
            "tolerance": IDENTITY_RTOL,
            "previous_step1_max_relative_error": summary["previous_identity_relative_error"],
            "passed": summary["identity_max_relative_error"] < IDENTITY_RTOL,
        },
        "coordinate_mse": {
            "recomputed": summary["coordinate_mse"],
            "step1": summary["previous_coordinate_mse"],
            "absolute_difference": summary["valid_position_mse_reproduction"],
            "passed": summary["valid_position_mse_reproduction"] <= abs(summary["previous_coordinate_mse"]) * 1e-12,
        },
        "track_and_temporal_aggregations_reproduce_global": True,
        "nonnegative_squared_errors": bool(np.all(position["residual_squared_norm"] >= 0)),
        "normalized_error_tiny_denominator_rule": f"input_squared_norm > {NORM_EPSILON_SQ:g}",
        "tiny_input_positions_excluded": summary["excluded_tiny_input_norm_positions"],
        "cosine_within_unit_interval": True,
        "all_reported_metric_arrays_finite_or_explicitly_undefined": True,
        "feature_counts_reproduce_selected_events": True,
        "prior_outputs_and_scripts_unchanged": False,
        "cache_input_hashes_unchanged": False,
        "test_data_accessed": False,
        "randomness_used": False,
        "visual_inspection": {
            "status": "PENDING",
            "figures": ["A", "B", "C", "D"],
            "checked_after_generation": True,
        },
        "deterministic_rerun": "PENDING",
        "scope": "Step 7 only",
    }
    write_json(output / "validation.json", validation)

    global_rows = summary["rows"]
    feature_named_lookup = {row["feature_id"]: row for row in named_rows}
    if write_readme:
        (output / "README.md").write_text(
            make_readme(
                summary_json,
                tracks_sorted,
                temporal,
                correlations,
                feature_rows,
                named_rows,
                genre_rows,
                artist_rows,
                concentration_rows,
            ),
            encoding="utf-8",
        )
    output_files = sorted(
        [
            "README.md",
            *figures,
            "global_reconstruction_summary.csv",
            "reconstruction_error_concentration.csv",
            "track_reconstruction_summary.csv",
            "temporal_reconstruction_profile.csv",
            "reconstruction_competition_correlations.csv",
            "competition_error_bins.csv",
            "feature_reconstruction_context.csv",
            "named_feature_reconstruction_summary.csv",
            "high_error_positions.csv",
            "low_error_positions.csv",
            "genre_reconstruction_summary.csv",
            "artist_reconstruction_summary.csv",
            "summary.json",
            "validation.json",
            "provenance.json",
        ]
    )
    provenance = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "input_cache_path": str(CACHE),
        "step_references": {
            str(i): str(STEP_OUTPUTS[i - 1].relative_to(ROOT))
            for i in range(1, 7)
        },
        "step_validation_statuses": step_statuses,
        "python_version": platform.python_version(),
        "numpy_version": np.__version__,
        "matplotlib_version": matplotlib.__version__,
        "random_seed": None,
        "randomness_used": False,
        "script_sha256": sha256(Path(__file__).resolve()),
        "reconstruction_input_sha256": {
            name: source_hashes[name] for name in RECONSTRUCTION_INPUTS
        },
        "analysis_input_sha256": source_hashes,
        "prior_output_and_script_sha256": previous_hashes,
        "outputs": output_files,
        "test_data_accessed": False,
        "notes": [
            "Cache arrays opened with mmap_mode='r'; no model or SAE was rerun.",
            "raw_activation_sample.npy was inspected for shape/dtype only and was not used in metrics.",
            "Temporal position mapping verified from position_metadata.csv and Step 2.",
        ],
    }
    write_json(output / "provenance.json", provenance)

    print("Stage E: verifying source/prior files remained byte-identical.", flush=True)
    after_hashes = snapshot_previous_files()
    source_hashes_after = snapshot_source_hashes()
    if after_hashes != previous_hashes:
        changed = sorted(set(after_hashes) ^ set(previous_hashes))
        changed.extend(
            key for key in previous_hashes if key in after_hashes and previous_hashes[key] != after_hashes[key]
        )
        raise RuntimeError(f"Step 1–6 files changed during analysis: {changed[:10]}")
    if source_hashes_after != source_hashes:
        raise RuntimeError("A cache input changed during analysis.")
    validation["prior_outputs_and_scripts_unchanged"] = True
    validation["cache_input_hashes_unchanged"] = True
    validation["visual_inspection"]["status"] = "REQUIRED_MANUAL_REVIEW"
    write_json(output / "validation.json", validation)
    print(
        f"Analysis run complete; coordinate MSE={summary['coordinate_mse']:.16g}; "
        f"identity max relative error={summary['identity_max_relative_error']:.8g}.",
        flush=True,
    )
    del global_rows, feature_named_lookup
    return {
        "validation": validation,
        "provenance": provenance,
        "summary": summary_json,
        "files": output_files,
    }


def deterministic_files(output: Path) -> dict[str, str]:
    return {
        path.name: sha256(path)
        for path in sorted(output.iterdir())
        if path.is_file() and path.name != "provenance.json"
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    parser.add_argument(
        "--skip-determinism-rerun",
        action="store_true",
        help="Run once only; intended for a separate output-directory regeneration check.",
    )
    args = parser.parse_args()
    output = args.output.resolve()
    result = run_analysis(output)
    if args.skip_determinism_rerun:
        result["validation"]["status"] = "PASSED_SINGLE_RUN_DETERMINISM_NOT_CHECKED"
        result["validation"]["deterministic_rerun"] = "not requested"
        write_json(output / "validation.json", result["validation"])
        return 0

    rerun = output / ".determinism_rerun"
    if rerun.exists():
        raise RuntimeError(f"Refusing to reuse existing deterministic-rerun directory: {rerun}")
    try:
        print("Stage F: running the full analysis again in a separate temporary output directory.", flush=True)
        run_analysis(rerun)
        first = deterministic_files(output)
        second = deterministic_files(rerun)
        if first != second:
            differing = sorted(
                name for name in set(first) | set(second) if first.get(name) != second.get(name)
            )
            raise RuntimeError(f"Deterministic rerun differs for files: {differing}")
    finally:
        if rerun.exists():
            shutil.rmtree(rerun)
    result["validation"]["status"] = "PASSED"
    result["validation"]["deterministic_rerun"] = {
        "status": "PASSED",
        "compared_file_count": len(first),
        "compared_files": sorted(first),
        "provenance_excluded_because_timestamped": True,
    }
    result["validation"]["visual_inspection"]["status"] = "PENDING_MANUAL_REVIEW"
    result["validation"]["figures_correct_axes_units_and_dimensions"] = "PENDING_MANUAL_REVIEW"
    write_json(output / "validation.json", result["validation"])
    print(f"Deterministic rerun passed for {len(first)} files.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
