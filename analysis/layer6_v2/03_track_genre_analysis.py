#!/usr/bin/env python3
"""Descriptive track-level genre comparisons from the definitive validation cache."""

import csv
import hashlib
import json
import platform
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / "data/validation-cache/l6-4x-k32-definitive-validation-cache"
STEP1 = ROOT / "outputs/layer6_v2/01_cache_validation"
STEP2 = ROOT / "outputs/layer6_v2/02_temporal_analysis"
OLD_EDA = ROOT / "outputs/layer6_eda/tables"
OUT = ROOT / "outputs/layer6_v2/03_track_genre_analysis"

TRACKS = 2504
POSITIONS = 1497
FEATURES = 4096
EXPECTED_EVENTS = 119_951_616
MIN_GENRE_TRACKS = 50
MIN_FEATURE_EVENTS = 1000
SATURATED_PRESENCE_THRESHOLD = 0.90
SATURATED_RATE_DIFFERENCE_THRESHOLD = 0.05
OLD_FEATURES = [3411, 835, 860, 2646, 3370, 442, 2747, 1472, 4074, 2097, 2612, 2410, 1547, 2058]
OLD_RELEVANT_GENRES = {
    3411: "Rock",
    835: "Electronic",
    860: "Electronic",
    2646: "Classical",
    3370: "Classical",
    442: "Classical",
    2747: "Classical",
    1472: "Classical",
    4074: "Classical",
    2097: "Classical",
    2612: "Classical",
    2410: "Old-Time / Historic",
    1547: "Classical",
    2058: "Classical",
}

BLUE = "#245a8d"
TEAL = "#168c8c"
ORANGE = "#d9822b"
PURPLE = "#79589f"
GOLD = "#c39b32"
GRAY = "#737373"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict], fieldnames: list[str]) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def save_figure(fig, stem: str) -> list[str]:
    files = []
    for extension in ("png", "pdf", "svg"):
        path = OUT / f"{stem}.{extension}"
        fig.savefig(path, dpi=220, bbox_inches="tight")
        files.append(path.name)
    plt.close(fig)
    return files


def axis_stats(values: np.ndarray) -> tuple[np.ndarray, ...]:
    """Column-wise valid counts, means, medians, and sample standard deviations."""
    finite = np.isfinite(values)
    valid_count = finite.sum(axis=0)
    if finite.all():
        means = values.mean(axis=0)
        medians = np.median(values, axis=0)
        stds = values.std(axis=0, ddof=1)
    else:
        safe_values = np.where(finite, values, 0.0)
        means = safe_values.sum(axis=0) / np.maximum(valid_count, 1)
        centered = np.where(finite, values - means[None, :], 0.0)
        stds = np.sqrt(
            np.square(centered).sum(axis=0) / np.maximum(valid_count - 1, 1)
        )
        ordered = np.sort(values, axis=0)
        columns = np.arange(values.shape[1])
        lower = np.maximum((valid_count - 1) // 2, 0)
        upper = np.maximum(valid_count // 2, 0)
        medians = (ordered[lower, columns] + ordered[upper, columns]) / 2
    means[valid_count == 0] = np.nan
    medians[valid_count == 0] = np.nan
    stds[valid_count < 2] = np.nan
    return valid_count, means, medians, stds


def cohen_d(
    n_in: int,
    n_out: int,
    mean_in: float,
    mean_out: float,
    std_in: float,
    std_out: float,
) -> float:
    if n_in < 2 or n_out < 2:
        return float("nan")
    pooled_variance = (
        (n_in - 1) * std_in**2 + (n_out - 1) * std_out**2
    ) / (n_in + n_out - 2)
    if not np.isfinite(pooled_variance) or pooled_variance <= 0:
        return float("nan")
    return float((mean_in - mean_out) / np.sqrt(pooled_variance))


def finite_float(value: float):
    return float(value) if np.isfinite(value) else "NaN"


def numeric_sign(value) -> int:
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return 0
    return int(np.sign(numeric)) if np.isfinite(numeric) else 0


def format_number(value, digits: int = 3, signed: bool = False) -> str:
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return "n/a"
    if not np.isfinite(numeric):
        return "n/a"
    return f"{numeric:+.{digits}f}" if signed else f"{numeric:.{digits}f}"


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    verification_path = STEP1 / "verification.json"
    baseline_path = STEP1 / "feature_regression_baseline.csv"
    metadata_path = CACHE / "track_metadata.csv"
    for path in (verification_path, baseline_path, metadata_path):
        if not path.is_file():
            raise FileNotFoundError(f"Required validation input is missing: {path}")

    verification = json.loads(verification_path.read_text())
    record = verification["recorded_postrun"]
    if (
        record.get("status") != "passed"
        or record.get("split") != "validation"
        or record.get("test_accessed") is not False
        or record.get("tracks") != TRACKS
        or record.get("positions_per_track") != POSITIONS
        or record.get("selected_events") != EXPECTED_EVENTS
    ):
        raise ValueError("Step 1 audit does not confirm the expected validation-only baseline.")

    metadata = read_csv(metadata_path)
    expected_columns = {"row", "track_id", "artist_id", "genre_top", "group"}
    if len(metadata) != TRACKS:
        raise ValueError(f"Expected {TRACKS} track metadata rows; found {len(metadata)}.")
    if not expected_columns.issubset(metadata[0]):
        raise ValueError(f"Track metadata lacks expected fields: {expected_columns - set(metadata[0])}.")
    if [int(row["row"]) for row in metadata] != list(range(TRACKS)):
        raise ValueError("Track metadata row order does not match the track-array row indices.")
    if len({row["track_id"] for row in metadata}) != TRACKS:
        raise ValueError("Track metadata contains duplicate track IDs.")
    if any(not row["artist_id"] or not row["genre_top"] for row in metadata):
        raise ValueError("Track metadata contains an empty artist_id or genre_top.")
    if any(not row["group"].startswith("validation/") for row in metadata):
        raise ValueError("Non-validation row found in track metadata; refusing to continue.")

    names = ("track_feature_count", "track_feature_sum", "track_feature_max")
    arrays = {
        name: np.load(CACHE / f"{name}.npy", mmap_mode="r", allow_pickle=False)
        for name in names
    }
    for name, array in arrays.items():
        if array.shape != (TRACKS, FEATURES) or array.flags.writeable:
            raise ValueError(f"Unexpected {name} shape/writeability: {array.shape}.")
        if not np.isfinite(array).all():
            raise ValueError(f"Nonfinite values found in {name}.")
    counts = arrays["track_feature_count"]
    sums = arrays["track_feature_sum"]
    maxima = arrays["track_feature_max"]
    if np.any(counts > POSITIONS):
        raise ValueError("Track-feature count exceeds the 1,497-position track length.")
    if np.any(sums < 0) or np.any(maxima < 0):
        raise ValueError("Selected activation sums/maxima must be nonnegative.")
    if not np.array_equal(counts == 0, sums == 0):
        raise ValueError("Zero event counts and activation sums do not correspond exactly.")
    if not np.array_equal(counts == 0, maxima == 0):
        raise ValueError("Zero event counts and maximum activations do not correspond exactly.")

    feature_counts = counts.sum(axis=0, dtype=np.uint64)
    total_events = int(feature_counts.sum(dtype=np.uint64))
    if total_events != EXPECTED_EVENTS:
        raise ValueError(
            f"Selected-event invariant failed: expected {EXPECTED_EVENTS}, got {total_events}."
        )
    baseline = read_csv(baseline_path)
    if len(baseline) != FEATURES:
        raise ValueError(f"Expected {FEATURES} baseline rows, got {len(baseline)}.")
    baseline_counts = np.zeros(FEATURES, dtype=np.uint64)
    for row in baseline:
        feature = int(row["feature_id"])
        if not 0 <= feature < FEATURES:
            raise ValueError(f"Invalid feature ID in Step 1 baseline: {feature}.")
        baseline_counts[feature] = int(float(row["activation_count"]))
    if not np.array_equal(feature_counts, baseline_counts):
        bad = np.flatnonzero(feature_counts != baseline_counts)
        raise ValueError(f"Featurewise totals differ from Step 1 at IDs {bad[:10]}.")

    genres = [row["genre_top"] for row in metadata]
    artists = [row["artist_id"] for row in metadata]
    genre_counts = Counter(genres)
    genre_names = sorted(genre_counts)
    support_rows = []
    for genre in genre_names:
        indices = [i for i, value in enumerate(genres) if value == genre]
        support_rows.append(
            {
                "genre": genre,
                "number_of_tracks": len(indices),
                "number_of_unique_artists": len({artists[i] for i in indices}),
                "validation_corpus_proportion": len(indices) / TRACKS,
                "meets_main_support_threshold": len(indices) >= MIN_GENRE_TRACKS,
                "main_support_threshold_tracks": MIN_GENRE_TRACKS,
            }
        )
    write_csv(
        OUT / "genre_support.csv",
        support_rows,
        list(support_rows[0]),
    )
    supported_genres = {
        row["genre"] for row in support_rows if row["meets_main_support_threshold"]
    }
    if not supported_genres or any(
        genre_counts[genre] < MIN_GENRE_TRACKS for genre in supported_genres
    ):
        raise ValueError("Genre support threshold was not correctly applied.")

    firing_rate = counts.astype(np.float64) / POSITIONS
    mean_positive_activation = np.divide(
        sums,
        counts,
        out=np.full((TRACKS, FEATURES), np.nan, dtype=np.float64),
        where=counts > 0,
    )
    maximum_activation = np.asarray(maxima, dtype=np.float64)
    total_activation = np.asarray(sums, dtype=np.float64)
    if np.any((firing_rate < 0) | (firing_rate > 1)):
        raise ValueError("Firing rates are outside [0, 1].")
    if not np.all(np.isnan(mean_positive_activation[counts == 0])):
        raise ValueError("Undefined mean positive activations were not retained as NaN.")
    if not np.all(np.isfinite(mean_positive_activation[counts > 0])):
        raise ValueError("Active-track mean positive activations contain nonfinite values.")

    metric_matrices = {
        "firing_rate": firing_rate,
        "mean_positive_activation": mean_positive_activation,
        "maximum_activation": maximum_activation,
        "total_activation": total_activation,
    }
    all_rows = []
    genre_masks = {genre: np.asarray([value == genre for value in genres]) for genre in genre_names}
    for genre in genre_names:
        in_mask = genre_masks[genre]
        out_mask = ~in_mask
        n_in_tracks = int(in_mask.sum())
        n_out_tracks = int(out_mask.sum())
        feature_prevalence_in = (counts[in_mask] > 0).mean(axis=0)
        feature_prevalence_out = (counts[out_mask] > 0).mean(axis=0)
        stat_groups = {}
        for metric, values in metric_matrices.items():
            stat_groups[metric] = (
                axis_stats(values[in_mask]),
                axis_stats(values[out_mask]),
            )

        for feature in range(FEATURES):
            row = {
                "feature_id": feature,
                "genre": genre,
                "genre_tracks": n_in_tracks,
                "outside_genre_tracks": n_out_tracks,
                "genre_unique_artists": support_rows[genre_names.index(genre)][
                    "number_of_unique_artists"
                ],
                "genre_corpus_proportion": n_in_tracks / TRACKS,
                "meets_genre_support_threshold": genre in supported_genres,
                "global_selected_events": int(feature_counts[feature]),
                "observed_selected": bool(feature_counts[feature] > 0),
                "meets_minimum_feature_activity": bool(
                    feature_counts[feature] >= MIN_FEATURE_EVENTS
                ),
                "binary_prevalence_in": float(feature_prevalence_in[feature]),
                "binary_prevalence_out": float(feature_prevalence_out[feature]),
                "binary_prevalence_difference": float(
                    feature_prevalence_in[feature] - feature_prevalence_out[feature]
                ),
            }
            for metric, (in_stats, out_stats) in stat_groups.items():
                n_in, mean_in, median_in, sd_in = (
                    item[feature] for item in in_stats
                )
                n_out, mean_out, median_out, sd_out = (
                    item[feature] for item in out_stats
                )
                prefix = metric
                row[f"{prefix}_n_in_defined"] = int(n_in)
                row[f"{prefix}_n_out_defined"] = int(n_out)
                row[f"{prefix}_mean_in"] = finite_float(mean_in)
                row[f"{prefix}_mean_out"] = finite_float(mean_out)
                row[f"{prefix}_median_in"] = finite_float(median_in)
                row[f"{prefix}_median_out"] = finite_float(median_out)
                row[f"{prefix}_difference_in_minus_out"] = (
                    finite_float(mean_in - mean_out)
                    if np.isfinite(mean_in) and np.isfinite(mean_out)
                    else ""
                )
                row[f"{prefix}_median_difference_in_minus_out"] = (
                    finite_float(median_in - median_out)
                    if np.isfinite(median_in) and np.isfinite(median_out)
                    else ""
                )
                row[f"{prefix}_cohens_d"] = finite_float(
                    cohen_d(int(n_in), int(n_out), mean_in, mean_out, sd_in, sd_out)
                )
                row[f"{prefix}_std_in"] = finite_float(sd_in)
                row[f"{prefix}_std_out"] = finite_float(sd_out)
            rate_mean_in = row["firing_rate_mean_in"]
            rate_mean_out = row["firing_rate_mean_out"]
            row["firing_rate_mean_ratio_in_over_out"] = (
                rate_mean_in / rate_mean_out
                if rate_mean_out not in ("", 0)
                else ""
            )
            all_rows.append(row)

    all_fields = list(all_rows[0])
    write_csv(OUT / "genre_track_metric_statistics_all.csv", all_rows, all_fields)
    supported_rows = [row for row in all_rows if row["meets_genre_support_threshold"]]
    write_csv(
        OUT / "genre_track_metric_statistics_supported.csv",
        supported_rows,
        all_fields,
    )

    ranking_rows = [
        row
        for row in supported_rows
        if row["observed_selected"] and row["meets_minimum_feature_activity"]
    ]
    firing_positive = sorted(
        (row for row in ranking_rows if row["firing_rate_difference_in_minus_out"] > 0),
        key=lambda row: row["firing_rate_difference_in_minus_out"],
        reverse=True,
    )[:8]
    firing_negative = sorted(
        (row for row in ranking_rows if row["firing_rate_difference_in_minus_out"] < 0),
        key=lambda row: row["firing_rate_difference_in_minus_out"],
    )[:8]
    firing_top = [
        {**row, "absolute_difference_rank": rank}
        for rank, row in enumerate(firing_positive + firing_negative, start=1)
    ]
    write_csv(
        OUT / "top_firing_rate_genre_effects.csv",
        firing_top,
        list(firing_top[0]) if firing_top else all_fields,
    )
    magnitude_ranked = [
        row
        for row in ranking_rows
        if row["mean_positive_activation_n_in_defined"] >= 30
        and row["mean_positive_activation_n_out_defined"] >= 30
    ]
    magnitude_ranked.sort(
        key=lambda row: abs(row["mean_positive_activation_difference_in_minus_out"]),
        reverse=True,
    )
    magnitude_top = [
        {**row, "absolute_difference_rank": rank}
        for rank, row in enumerate(magnitude_ranked[:16], start=1)
    ]
    write_csv(
        OUT / "top_activation_magnitude_genre_effects.csv",
        magnitude_top,
        list(magnitude_top[0]) if magnitude_top else all_fields,
    )

    # Presence saturation screen: both group prevalences >90%; output all such
    # observed features and rank descriptively by firing-rate mean difference.
    saturated_candidates = [
        row
        for row in ranking_rows
        if row["binary_prevalence_in"] > SATURATED_PRESENCE_THRESHOLD
        and row["binary_prevalence_out"] > SATURATED_PRESENCE_THRESHOLD
        and abs(row["firing_rate_difference_in_minus_out"])
        >= SATURATED_RATE_DIFFERENCE_THRESHOLD
    ]
    saturated_candidates.sort(
        key=lambda row: abs(row["firing_rate_difference_in_minus_out"]),
        reverse=True,
    )
    saturated_rows = saturated_candidates[:10]
    saturated_fields = [
        "feature_id",
        "genre",
        "genre_tracks",
        "outside_genre_tracks",
        "binary_prevalence_in",
        "binary_prevalence_out",
        "firing_rate_mean_in",
        "firing_rate_mean_out",
        "firing_rate_difference_in_minus_out",
        "firing_rate_cohens_d",
        "global_selected_events",
        "mean_positive_activation_difference_in_minus_out",
        "maximum_activation_difference_in_minus_out",
        "total_activation_difference_in_minus_out",
    ]
    write_csv(
        OUT / "saturated_presence_but_rate_difference.csv",
        saturated_rows,
        saturated_fields,
    )

    old_eda_path = OLD_EDA / "genre_statistics_supported.csv"
    old_eda_rows = read_csv(old_eda_path) if old_eda_path.is_file() else []
    old_lookup = {
        (int(row["feature_id"]), row["genre_top"]): row for row in old_eda_rows
    }
    current_lookup = {(row["feature_id"], row["genre"]): row for row in all_rows}
    old_feature_rows = []
    for feature in OLD_FEATURES:
        genre = OLD_RELEVANT_GENRES[feature]
        old = old_lookup.get((feature, genre))
        current = current_lookup.get((feature, genre))
        if current is None:
            raise ValueError(f"Could not locate current comparison for feature {feature}/{genre}.")
        if old is None:
            old_prevalence_difference = ""
            status = "not supported / materially changed"
            rationale = "No matching supported-genre binary-presence row was available in the old EDA."
        else:
            old_prevalence_difference = float(old["risk_difference"])
            sign = int(np.sign(old_prevalence_difference))
            effect_metrics = [
                current["mean_positive_activation_difference_in_minus_out"],
                current["maximum_activation_difference_in_minus_out"],
                current["total_activation_difference_in_minus_out"],
            ]
            matching_magnitudes = sum(
                1
                for value in effect_metrics
                if numeric_sign(value) == sign and numeric_sign(value) != 0
            )
            rate_diff = current["firing_rate_difference_in_minus_out"]
            if (
                sign != 0
                and numeric_sign(rate_diff) == sign
                and abs(current["firing_rate_cohens_d"]) >= 0.5
                and matching_magnitudes >= 2
            ):
                status = "broadly supported by richer metrics"
                rationale = (
                    "Firing-rate direction is retained with |Cohen's d| >= 0.5, and at least "
                    "two of conditional mean, maximum, and total activation also agree."
                )
            elif sign != 0 and int(np.sign(rate_diff)) == sign:
                status = "partially supported"
                rationale = (
                    "Firing-rate direction is retained, but the standardized firing-rate "
                    "difference is modest or magnitude metrics are mixed."
                )
            else:
                status = "not supported / materially changed"
                rationale = (
                    "Track-level firing-rate direction does not retain the old binary "
                    "prevalence direction."
                )
        if old is None and feature_counts[feature] > 0:
            magnitude_effects = [
                current["mean_positive_activation_cohens_d"],
                current["maximum_activation_cohens_d"],
                current["total_activation_cohens_d"],
            ]
            if max(
                (abs(value) for value in magnitude_effects if np.isfinite(value)),
                default=0,
            ) >= 0.5:
                status = "partially supported"
                rationale = (
                    "The earlier binary-presence table had no supported genre association, "
                    "but current track-level activation magnitudes show a descriptive contrast."
                )
        old_feature_rows.append(
            {
                "feature_id": feature,
                "observed_selected": bool(feature_counts[feature] > 0),
                "global_selected_events": int(feature_counts[feature]),
                "genre": genre,
                "genre_tracks": current["genre_tracks"],
                "old_binary_prevalence_difference": old_prevalence_difference,
                "binary_prevalence_in": current["binary_prevalence_in"],
                "binary_prevalence_out": current["binary_prevalence_out"],
                "binary_prevalence_difference": current["binary_prevalence_difference"],
                "firing_rate_mean_in": current["firing_rate_mean_in"],
                "firing_rate_mean_out": current["firing_rate_mean_out"],
                "firing_rate_difference_in_minus_out": current[
                    "firing_rate_difference_in_minus_out"
                ],
                "firing_rate_cohens_d": current["firing_rate_cohens_d"],
                "mean_positive_activation_mean_in": current[
                    "mean_positive_activation_mean_in"
                ],
                "mean_positive_activation_mean_out": current[
                    "mean_positive_activation_mean_out"
                ],
                "mean_positive_activation_difference_in_minus_out": current[
                    "mean_positive_activation_difference_in_minus_out"
                ],
                "mean_positive_activation_cohens_d": current[
                    "mean_positive_activation_cohens_d"
                ],
                "maximum_activation_mean_in": current["maximum_activation_mean_in"],
                "maximum_activation_mean_out": current["maximum_activation_mean_out"],
                "maximum_activation_difference_in_minus_out": current[
                    "maximum_activation_difference_in_minus_out"
                ],
                "maximum_activation_cohens_d": current["maximum_activation_cohens_d"],
                "total_activation_mean_in": current["total_activation_mean_in"],
                "total_activation_mean_out": current["total_activation_mean_out"],
                "total_activation_difference_in_minus_out": current[
                    "total_activation_difference_in_minus_out"
                ],
                "total_activation_cohens_d": current["total_activation_cohens_d"],
                "old_presence_impression_status": status,
                "status_rationale": rationale,
            }
        )
    write_csv(
        OUT / "old_candidate_feature_metric_comparison.csv",
        old_feature_rows,
        list(old_feature_rows[0]),
    )

    figures = []
    effect_plot_rows = firing_positive[:8] + firing_negative[:8]
    effect_plot_rows.sort(key=lambda row: row["firing_rate_difference_in_minus_out"])
    if effect_plot_rows:
        fig, axis = plt.subplots(figsize=(11, max(5.2, 0.38 * len(effect_plot_rows))))
        differences = [row["firing_rate_difference_in_minus_out"] for row in effect_plot_rows]
        labels = [
            f"{row['feature_id']} · {row['genre']} (n={row['genre_tracks']}/{row['outside_genre_tracks']})"
            for row in effect_plot_rows
        ]
        colors = [ORANGE if value > 0 else BLUE for value in differences]
        axis.barh(np.arange(len(effect_plot_rows)), differences, color=colors, height=0.72)
        axis.set_yticks(np.arange(len(effect_plot_rows)), labels, fontsize=8)
        axis.axvline(0, color=GRAY, lw=0.8)
        axis.set_xlabel("Difference in mean track firing rate (genre − outside)")
        axis.set_title(
            "Largest supported firing-rate differences\n"
            f"Observed features with ≥{MIN_FEATURE_EVENTS:,} selected events; genres with ≥{MIN_GENRE_TRACKS} tracks"
        )
        axis.grid(axis="x", color="#dddddd", lw=0.6)
        axis.set_axisbelow(True)
        axis.spines[["top", "right", "left"]].set_visible(False)
        axis.tick_params(axis="y", length=0)
        fig.tight_layout()
        figures.extend(save_figure(fig, "figure_A_strongest_firing_rate_effects"))

    # The candidate rule is prespecified: saturation >90% in both groups,
    # at least 1,000 global events, and an absolute rate gap >=5 percentage points.
    saturation_examples = saturated_rows[:4]
    if saturation_examples:
        fig, axes = plt.subplots(
            1,
            len(saturation_examples),
            figsize=(3.5 * len(saturation_examples), 4.8),
            squeeze=False,
        )
        for axis, row in zip(axes[0], saturation_examples):
            feature = int(row["feature_id"])
            genre = row["genre"]
            in_values = firing_rate[genre_masks[genre], feature]
            out_values = firing_rate[~genre_masks[genre], feature]
            box = axis.boxplot(
                [in_values, out_values],
                tick_labels=[genre, "Outside"],
                showfliers=False,
                patch_artist=True,
                medianprops={"color": "#222222", "linewidth": 1.2},
                whiskerprops={"color": GRAY},
                capprops={"color": GRAY},
            )
            box["boxes"][0].set_facecolor(ORANGE)
            box["boxes"][1].set_facecolor(TEAL)
            for patch in box["boxes"]:
                patch.set_alpha(0.72)
            axis.set_title(
                f"Feature {feature}\n"
                f"presence {row['binary_prevalence_in']:.0%} vs {row['binary_prevalence_out']:.0%}\n"
                f"rate gap {row['firing_rate_difference_in_minus_out']:+.3f}; "
                f"n={len(in_values)}/{len(out_values)}",
                fontsize=9,
            )
            axis.set_ylabel("Track firing rate")
            axis.set_ylim(bottom=0)
            axis.grid(axis="y", color="#dddddd", lw=0.6)
            axis.spines[["top", "right"]].set_visible(False)
        fig.suptitle(
            "Track presence saturated in both groups, but firing rate differs",
            y=1.03,
            fontsize=12,
        )
        fig.tight_layout()
        figures.extend(save_figure(fig, "figure_B_saturated_presence_rate_examples"))

    # Figure C is conditional on a clean effect: strong mean-activation Cohen's
    # d, at least 30 active tracks in each group, and a small rate difference.
    magnitude_examples = [
        row
        for row in magnitude_ranked
        if abs(row["mean_positive_activation_cohens_d"]) >= 0.8
        and abs(row["firing_rate_difference_in_minus_out"]) <= 0.02
    ][:4]
    if magnitude_examples:
        fig, axes = plt.subplots(
            1,
            len(magnitude_examples),
            figsize=(3.5 * len(magnitude_examples), 4.8),
            squeeze=False,
        )
        for axis, row in zip(axes[0], magnitude_examples):
            feature = int(row["feature_id"])
            genre = row["genre"]
            mask = genre_masks[genre]
            in_values = mean_positive_activation[mask, feature]
            out_values = mean_positive_activation[~mask, feature]
            in_values = in_values[np.isfinite(in_values)]
            out_values = out_values[np.isfinite(out_values)]
            box = axis.boxplot(
                [in_values, out_values],
                tick_labels=[f"In-genre\nn={len(in_values)}", f"Outside\nn={len(out_values)}"],
                showfliers=False,
                patch_artist=True,
            )
            box["boxes"][0].set_facecolor(ORANGE)
            box["boxes"][1].set_facecolor(TEAL)
            for patch in box["boxes"]:
                patch.set_alpha(0.72)
            axis.set_title(
                f"Feature {feature} · {genre}\n"
                f"rate Δ={row['firing_rate_difference_in_minus_out']:+.3f}; "
                f"mean-active d={row['mean_positive_activation_cohens_d']:+.2f}",
                fontsize=8,
            )
            axis.set_ylabel("Mean positive activation when active")
            axis.grid(axis="y", color="#dddddd", lw=0.6)
            axis.spines[["top", "right"]].set_visible(False)
        fig.suptitle(
            "Conditional activation magnitude differences with similar firing rates",
            y=1.03,
            fontsize=12,
        )
        fig.tight_layout()
        figures.extend(save_figure(fig, "figure_C_conditional_activation_magnitude_examples"))

    # Human-readable compact results for the report.
    top_positive = sorted(
        (row for row in ranking_rows if row["firing_rate_difference_in_minus_out"] > 0),
        key=lambda row: row["firing_rate_difference_in_minus_out"],
        reverse=True,
    )[:5]
    top_negative = sorted(
        (row for row in ranking_rows if row["firing_rate_difference_in_minus_out"] < 0),
        key=lambda row: row["firing_rate_difference_in_minus_out"],
    )[:5]
    top_magnitude = magnitude_ranked[:5]
    report = [
        "# Layer-6 track-level genre analysis",
        "",
        f"Analysis timestamp (UTC): {datetime.now(timezone.utc).isoformat(timespec='seconds')}",
        "",
        "## Why track presence is insufficient",
        "",
        "Binary presence records only whether a feature fires at least once in a track. With many observed features appearing in nearly every track, that outcome can saturate and hide substantial differences in the fraction of positions firing or in activation strength.",
        "",
        "## Data and methods",
        "",
        f"Source: `{CACHE.relative_to(ROOT)}`; {TRACKS:,} validation tracks × {POSITIONS:,} positions × {FEATURES:,} features, from {len(set(artists)):,} unique artists. Track metadata row indices align exactly with the arrays. The test split was not opened.",
        "",
        "- Firing rate = selected count / 1,497 positions.",
        "- Mean positive activation = selected activation sum / selected count; undefined for inactive tracks and retained as NaN.",
        "- Maximum activation = per-track maximum selected coefficient.",
        "- Total activation = per-track sum of selected coefficients; this is activation mass, not explained variance or model importance.",
        f"- Genre support screen: include genres with at least {MIN_GENRE_TRACKS} validation tracks in main comparisons/rankings; all smaller genres remain in the complete table and support CSV.",
        f"- Main ranking activity screen: observed features with at least {MIN_FEATURE_EVENTS:,} selected events globally. Mean-active magnitude rankings additionally require at least 30 active tracks in each comparison group.",
        "- Comparisons are genre vs all other validation tracks. Reported effects are mean and median differences; Cohen's d uses pooled sample standard deviation. No p-values are computed. Cohen's d is descriptive and can be sensitive to skew and artist composition.",
        "",
        f"## Validation",
        "",
        f"Passed: metadata rows={len(metadata)}, array shapes=(2504, 4096), featurewise selected totals match Step 1, total selected events={total_events:,}, and all firing rates are in [0,1]. Zero-count conditional means remain undefined. Supported genres={len(supported_genres)}; all meet the ≥{MIN_GENRE_TRACKS}-track rule.",
        "",
        "## Strongest firing-rate differences",
        "",
        "| Direction | Feature | Genre | n genre/outside | Mean rate genre/outside | Difference | Cohen's d |",
        "|---|---:|---|---:|---:|---:|---:|",
    ]
    for direction, rows in (("Higher in genre", top_positive), ("Lower in genre", top_negative)):
        for row in rows:
            report.append(
                f"| {direction} | {row['feature_id']} | {row['genre']} | "
                f"{row['genre_tracks']}/{row['outside_genre_tracks']} | "
                f"{row['firing_rate_mean_in']:.3f}/{row['firing_rate_mean_out']:.3f} | "
                f"{row['firing_rate_difference_in_minus_out']:+.3f} | "
                f"{row['firing_rate_cohens_d']:+.2f} |"
            )
    report.extend(
        [
            "",
            "## Conditional activation magnitude",
            "",
            "| Feature | Genre | Mean active activation genre/outside | Difference | Cohen's d |",
            "|---:|---|---:|---:|---:|",
        ]
    )
    for row in top_magnitude:
        report.append(
            f"| {row['feature_id']} | {row['genre']} | "
            f"{row['mean_positive_activation_mean_in']:.3f}/"
            f"{row['mean_positive_activation_mean_out']:.3f} | "
            f"{row['mean_positive_activation_difference_in_minus_out']:+.3f} | "
            f"{row['mean_positive_activation_cohens_d']:+.2f} |"
        )
    report.extend(
        [
            "",
            "## Saturated presence with firing-rate separation",
            "",
            f"Presence is called saturated when it exceeds {SATURATED_PRESENCE_THRESHOLD:.0%} in both groups. The CSV contains the top 10 pairs meeting the prespecified rule of ≥{MIN_FEATURE_EVENTS:,} global events and an absolute mean firing-rate gap ≥{SATURATED_RATE_DIFFERENCE_THRESHOLD:.0%}; the figure shows the top four.",
            "",
            "| Feature | Genre | Presence in/out | Mean rate in/out | Rate gap | Cohen's d |",
            "|---:|---|---:|---:|---:|---:|",
        ]
    )
    for row in saturation_examples:
        report.append(
            f"| {row['feature_id']} | {row['genre']} | "
            f"{row['binary_prevalence_in']:.1%}/{row['binary_prevalence_out']:.1%} | "
            f"{row['firing_rate_mean_in']:.3f}/{row['firing_rate_mean_out']:.3f} | "
            f"{row['firing_rate_difference_in_minus_out']:+.3f} | "
            f"{row['firing_rate_cohens_d']:+.2f} |"
        )
    if not saturation_examples:
        report.append("No feature–genre pair met the prespecified focused-figure/example rule.")
    report.extend(
        [
            "",
            "## Previously noted genre-associated features",
            "",
            "For each old candidate, the comparison uses the specifically noted sufficiently supported genre. Broadly supported requires the firing-rate direction to match the old binary prevalence direction, |firing-rate Cohen's d| ≥0.5, and at least two of mean-active magnitude, maximum, and total activation to agree. Partially supported means the firing direction matches but the effect is modest/mixed; where the old binary screen had no association but current activation magnitudes differ, the earlier example-level magnitude observation is only partially supported. Otherwise the old impression is not supported/materially changed. No inferential claims are implied.",
            "",
            "| Feature | Genre | Old binary Δ prevalence | Firing-rate Δ | Mean-active Δ | Max Δ | Total activation Δ | Status |",
            "|---:|---|---:|---:|---:|---:|---:|---|",
        ]
    )
    for row in old_feature_rows:
        old_delta = (
            f"{row['old_binary_prevalence_difference']:+.3f}"
            if row["old_binary_prevalence_difference"] != ""
            else "n/a"
        )
        report.append(
            f"| {row['feature_id']} | {row['genre']} | {old_delta} | "
            f"{format_number(row['firing_rate_difference_in_minus_out'], signed=True)} | "
            f"{format_number(row['mean_positive_activation_difference_in_minus_out'], signed=True)} | "
            f"{format_number(row['maximum_activation_difference_in_minus_out'], signed=True)} | "
            f"{format_number(row['total_activation_difference_in_minus_out'], signed=True)} | "
            f"{row['old_presence_impression_status']} |"
        )
    report.extend(
        [
            "",
            "## Limitations",
            "",
            "These are exploratory validation-set descriptions, not inferential claims. Multiple tracks share artists (the cache contains 530 unique artists for 2,504 tracks); for example, the 62 Classical tracks come from only six artists. Track-level differences may therefore partly reflect artist composition. Genre labels are coarse and may covary with instrumentation, production, recording conditions, and other factors. No artist-cluster bootstrap, mixed-effects model, or causal analysis was performed. Features are not genre detectors.",
            "",
            "## Generated files",
            "",
            "- `genre_support.csv` : all genres, track and unique-artist support.",
            "- `genre_track_metric_statistics_all.csv` : complete feature × genre comparisons, including low-support genres and unobserved features.",
            "- `genre_track_metric_statistics_supported.csv` : all features for genres meeting the ≥50-track threshold.",
            "- `top_firing_rate_genre_effects.csv` and `top_activation_magnitude_genre_effects.csv` : descriptive rankings under stated activity/support rules.",
            "- `saturated_presence_but_rate_difference.csv` : top 10 qualifying saturated-presence examples.",
            "- `old_candidate_feature_metric_comparison.csv` : track-level recheck of prior genre candidates.",
            "- Figure A/B (and C if a clean conditional-magnitude subset exists), each in PNG/PDF/SVG.",
            "- `provenance.json` : environment, input references, script hash, and output inventory.",
            "",
        ]
    )
    report_path = OUT / "README.md"
    report_path.write_text("\n".join(report))

    output_files = sorted(
        path.name for path in OUT.iterdir() if path.is_file() and path.name != "provenance.json"
    )
    provenance = {
        "analysis_timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "input_cache_path": str(CACHE),
        "step1_verification_reference": str(verification_path.relative_to(ROOT)),
        "step2_reference": str((STEP2 / "README.md").relative_to(ROOT)),
        "step1_manifest_sha256_reference": verification["manifest_sha256"],
        "python_version": platform.python_version(),
        "numpy_version": np.__version__,
        "matplotlib_version": matplotlib.__version__,
        "script_sha256": sha256(Path(__file__)),
        "output_files": output_files + ["provenance.json"],
        "test_data_accessed": False,
    }
    (OUT / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")

    print(f"Track and feature invariants passed: events={total_events:,}, observed={int((feature_counts > 0).sum())}")
    print(f"Supported genres (n >= {MIN_GENRE_TRACKS}): {', '.join(sorted(supported_genres))}")
    print("Top positive firing-rate differences:")
    for row in top_positive:
        print(
            f"  {row['feature_id']} / {row['genre']}: "
            f"{row['firing_rate_difference_in_minus_out']:+.4f}, "
            f"d={row['firing_rate_cohens_d']:+.3f}"
        )
    print("Top negative firing-rate differences:")
    for row in top_negative:
        print(
            f"  {row['feature_id']} / {row['genre']}: "
            f"{row['firing_rate_difference_in_minus_out']:+.4f}, "
            f"d={row['firing_rate_cohens_d']:+.3f}"
        )
    print(
        f"Saturated presence examples: {len(saturation_examples)} plotted; "
        f"{len(saturated_candidates)} meet rule, top {len(saturated_rows)} in table"
    )
    print(f"Conditional magnitude examples: {len(magnitude_examples)}")
    print(f"Output: {OUT}")


if __name__ == "__main__":
    main()
