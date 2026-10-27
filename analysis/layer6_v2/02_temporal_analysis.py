#!/usr/bin/env python3
"""Full-corpus temporal diagnostics from the read-only Layer-6 validation cache."""

import csv
import hashlib
import json
import platform
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / "data/validation-cache/l6-4x-k32-definitive-validation-cache"
STEP1 = ROOT / "outputs/layer6_v2/01_cache_validation"
OUT = ROOT / "outputs/layer6_v2/02_temporal_analysis"
TRACKS = 2504
POSITIONS = 1497
FEATURES = 4096
EXPECTED_EVENTS = 119_951_616
NAMED_FEATURES = [467, 2794, 684, 3998, 2051, 1715, 2334]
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


def json_number(value):
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        return float(value) if np.isfinite(value) else "NaN"
    return value


def classify_candidate(feature: int, row: dict, windows: dict) -> tuple[str, str]:
    if not row["observed_selected"]:
        return "OVERTURNED", "The feature has no selected events in the full validation corpus."
    direction = {
        467: "end",
        2794: "early",
        684: "early",
        3998: "boundary",
        2051: "boundary",
        1715: "early",
        2334: "boundary",
    }[feature]
    if direction == "early":
        fraction = row["first_1s_fraction"]
        expected = windows["first_1s"].mean()
        peak_is_target = row["peak_position"] < np.count_nonzero(windows["first_1s"])
        target = "first 1 s"
        strong_cutoff = max(0.12, 3 * expected)
    elif direction == "end":
        fraction = row["last_1s_fraction"]
        expected = windows["last_1s"].mean()
        peak_is_target = row["peak_position"] >= POSITIONS - np.count_nonzero(windows["last_1s"])
        target = "last 1 s"
        strong_cutoff = max(0.12, 3 * expected)
    else:
        fraction = row["boundary_1s_fraction"]
        expected = windows["boundary_1s"].mean()
        peak_is_target = bool(
            row["peak_position"] < np.count_nonzero(windows["first_1s"])
            or row["peak_position"] >= POSITIONS - np.count_nonzero(windows["last_1s"])
        )
        target = "combined first/last 1 s"
        strong_cutoff = max(0.15, 2 * expected)

    if fraction >= strong_cutoff and peak_is_target:
        status = "SUPPORTED"
        rationale = (
            f"{target} contains {fraction:.1%} of selected events and the selected-probability "
            f"peak lies in that window (uniform-position reference {expected:.1%})."
        )
    elif fraction >= 1.25 * expected or peak_is_target:
        status = "WEAKENED"
        rationale = (
            f"{target} contains {fraction:.1%} of selected events versus a "
            f"{expected:.1%} uniform-position reference; the full profile does not meet "
            "the stronger localization rule."
        )
    else:
        status = "OVERTURNED"
        rationale = (
            f"{target} contains {fraction:.1%} of selected events versus a "
            f"{expected:.1%} uniform-position reference, with no selected-probability peak "
            "in the target window."
        )
    return status, rationale


def save_figure(fig, stem: str) -> list[str]:
    paths = []
    for extension in ("png", "pdf", "svg"):
        path = OUT / f"{stem}.{extension}"
        fig.savefig(path, dpi=220, bbox_inches="tight")
        paths.append(path.name)
    plt.close(fig)
    return paths


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    verification_path = STEP1 / "verification.json"
    baseline_path = STEP1 / "feature_regression_baseline.csv"
    readme_step1 = STEP1 / "README.md"
    for path in (CACHE / "position_metadata.csv", verification_path, baseline_path, readme_step1):
        if not path.is_file():
            raise FileNotFoundError(f"Required validation input is missing: {path}")

    verification = json.loads(verification_path.read_text())
    recorded = verification["recorded_postrun"]
    if (
        recorded["status"] != "passed"
        or recorded["split"] != "validation"
        or recorded["test_accessed"] is not False
    ):
        raise ValueError("Step 1 record does not confirm a passed validation-only cache audit.")
    if (
        recorded["tracks"] != TRACKS
        or recorded["positions_per_track"] != POSITIONS
        or recorded["selected_events"] != EXPECTED_EVENTS
    ):
        raise ValueError("Step 1 dimensions or selected-event total differ from the expected baseline.")

    metadata = read_csv(CACHE / "position_metadata.csv")
    if len(metadata) != POSITIONS:
        raise ValueError(f"Expected {POSITIONS} metadata rows; found {len(metadata)}.")
    times = np.asarray(
        [float(row["earliest_codebook_frame_seconds"]) for row in metadata], dtype=np.float64
    )
    positions = np.asarray([int(row["position"]) for row in metadata])
    decoder_indices = np.asarray([int(row["decoder_token_index"]) for row in metadata])
    expected_times = (np.arange(POSITIONS, dtype=np.float64) + 3) / 50
    if (
        not np.array_equal(positions, np.arange(POSITIONS))
        or not np.array_equal(decoder_indices, np.arange(POSITIONS) + 4)
        or not np.allclose(times, expected_times, rtol=0, atol=1e-12)
    ):
        raise ValueError("Position metadata does not match the verified timestamp mapping.")
    timestep = float(np.median(np.diff(times)))
    duration_seconds = float(times[-1] + timestep)
    if not np.allclose(np.diff(times), timestep, rtol=0, atol=1e-12):
        raise ValueError("Position metadata timestamps are not uniformly spaced.")
    if not np.isclose(duration_seconds, 30.0, rtol=0, atol=1e-12):
        raise ValueError(f"Expected 30-second metadata coverage; got {duration_seconds:.12g} s.")

    array_names = {
        "selected_count": "position_feature_count",
        "selected_sum": "position_feature_sum",
        "selected_max": "position_feature_max",
        "pre_count": "position_feature_preact_positive_count",
        "pre_sum": "position_feature_preact_positive_sum",
        "pre_max": "position_feature_preact_max",
    }
    arrays = {
        key: np.load(CACHE / f"{filename}.npy", mmap_mode="r", allow_pickle=False)
        for key, filename in array_names.items()
    }
    for key, array in arrays.items():
        if array.shape != (POSITIONS, FEATURES) or array.flags.writeable:
            raise ValueError(f"Unexpected {key} array schema or writeability: {array.shape}.")
        if not np.isfinite(array).all():
            raise ValueError(f"Nonfinite value found in {array_names[key]}.npy.")

    counts = arrays["selected_count"]
    count_by_feature = counts.sum(axis=0, dtype=np.uint64)
    total_events = int(count_by_feature.sum(dtype=np.uint64))
    if total_events != EXPECTED_EVENTS:
        raise ValueError(
            f"Selected-event invariant failed: expected {EXPECTED_EVENTS}, got {total_events}."
        )
    baseline_rows = read_csv(baseline_path)
    if len(baseline_rows) != FEATURES:
        raise ValueError(f"Expected {FEATURES} Step 1 feature rows; found {len(baseline_rows)}.")
    baseline_counts = np.zeros(FEATURES, dtype=np.uint64)
    for row in baseline_rows:
        feature = int(row["feature_id"])
        if feature < 0 or feature >= FEATURES:
            raise ValueError(f"Invalid feature ID in Step 1 baseline: {feature}.")
        baseline_counts[feature] = int(float(row["activation_count"]))
    if not np.array_equal(count_by_feature, baseline_counts):
        mismatch = np.flatnonzero(count_by_feature != baseline_counts)
        raise ValueError(f"Featurewise selected totals disagree with Step 1 at IDs {mismatch[:10]}.")

    selected_sum = np.asarray(arrays["selected_sum"], dtype=np.float64)
    selected_max = arrays["selected_max"]
    pre_count = arrays["pre_count"]
    pre_sum = np.asarray(arrays["pre_sum"], dtype=np.float64)
    pre_max = arrays["pre_max"]
    selected_probability = counts.astype(np.float64) / TRACKS
    positive_probability = pre_count.astype(np.float64) / TRACKS
    mean_selected = np.divide(
        selected_sum,
        counts,
        out=np.full((POSITIONS, FEATURES), np.nan, dtype=np.float64),
        where=counts > 0,
    )
    mean_positive = np.divide(
        pre_sum,
        pre_count,
        out=np.full((POSITIONS, FEATURES), np.nan, dtype=np.float64),
        where=pre_count > 0,
    )
    survival = np.divide(
        counts,
        pre_count,
        out=np.full((POSITIONS, FEATURES), np.nan, dtype=np.float64),
        where=pre_count > 0,
    )
    if np.any(np.isfinite(survival) & ((survival < 0) | (survival > 1))):
        raise ValueError("Selection survival ratio falls outside [0, 1].")

    windows = {}
    for width in (0.5, 1.0, 2.0):
        windows[f"first_{width:g}s"] = times < width
        windows[f"last_{width:g}s"] = times >= duration_seconds - width
        windows[f"boundary_{width:g}s"] = (
            windows[f"first_{width:g}s"] | windows[f"last_{width:g}s"]
        )
        if np.any(windows[f"first_{width:g}s"] & windows[f"last_{width:g}s"]):
            raise ValueError(f"Boundary windows overlap at width {width:g} seconds.")

    total_float = count_by_feature.astype(np.float64)
    observed = count_by_feature > 0
    active_positions = (counts > 0).sum(axis=0)
    peak_position = np.argmax(counts, axis=0)
    peak_probability = selected_probability[peak_position, np.arange(FEATURES)]
    entropy = np.full(FEATURES, np.nan, dtype=np.float64)
    probabilities = np.divide(
        counts,
        total_float[None, :],
        out=np.zeros((POSITIONS, FEATURES), dtype=np.float64),
        where=total_float[None, :] > 0,
    )
    entropy_terms = np.zeros_like(probabilities)
    positive_entries = probabilities > 0
    entropy_terms[positive_entries] = (
        probabilities[positive_entries] * np.log(probabilities[positive_entries])
    )
    entropy[observed] = -entropy_terms.sum(axis=0)[observed] / np.log(POSITIONS)
    concentration = 1 - entropy
    pre_total = pre_count.sum(axis=0, dtype=np.uint64)
    pre_observed = pre_total > 0
    overall_pre_probability = pre_total.astype(np.float64) / (TRACKS * POSITIONS)
    overall_survival = np.divide(
        total_float,
        pre_total,
        out=np.full(FEATURES, np.nan, dtype=np.float64),
        where=pre_total > 0,
    )
    pre_active_positions = (pre_count > 0).sum(axis=0)
    pre_peak_position = np.argmax(pre_count, axis=0)
    pre_peak_probability = positive_probability[pre_peak_position, np.arange(FEATURES)]
    pre_distribution = np.divide(
        pre_count,
        pre_total[None, :],
        out=np.zeros((POSITIONS, FEATURES), dtype=np.float64),
        where=pre_total[None, :] > 0,
    )
    pre_entropy_terms = np.zeros_like(pre_distribution)
    pre_positive_entries = pre_distribution > 0
    pre_entropy_terms[pre_positive_entries] = (
        pre_distribution[pre_positive_entries] * np.log(pre_distribution[pre_positive_entries])
    )
    pre_entropy = np.full(FEATURES, np.nan, dtype=np.float64)
    pre_entropy[pre_observed] = (
        -pre_entropy_terms.sum(axis=0)[pre_observed] / np.log(POSITIONS)
    )
    pre_concentration = 1 - pre_entropy

    metric_rows = []
    for feature in range(FEATURES):
        row = {
            "feature_id": feature,
            "observed_selected": bool(observed[feature]),
            "total_selected_count": int(count_by_feature[feature]),
            "overall_firing_fraction": float(
                count_by_feature[feature] / (TRACKS * POSITIONS)
            ),
            "active_positions_count": int(active_positions[feature]),
            "peak_position": int(peak_position[feature]) if observed[feature] else "",
            "peak_time_seconds": float(times[peak_position[feature]]) if observed[feature] else "",
            "peak_selected_probability": float(peak_probability[feature]) if observed[feature] else "",
            "first_0_5s_fraction": "",
            "first_1s_fraction": "",
            "first_2s_fraction": "",
            "last_0_5s_fraction": "",
            "last_1s_fraction": "",
            "last_2s_fraction": "",
            "boundary_0_5s_fraction": "",
            "boundary_1s_fraction": "",
            "boundary_2s_fraction": "",
            "normalized_temporal_entropy": float(entropy[feature]) if observed[feature] else "",
            "temporal_concentration": float(concentration[feature]) if observed[feature] else "",
            "overall_positive_preactivation_count": int(pre_total[feature]),
            "overall_positive_preactivation_fraction": float(overall_pre_probability[feature]),
            "overall_selection_survival": (
                float(overall_survival[feature]) if pre_total[feature] > 0 else ""
            ),
            "positive_preactivation_active_positions_count": int(pre_active_positions[feature]),
            "positive_preactivation_peak_position": (
                int(pre_peak_position[feature]) if pre_observed[feature] else ""
            ),
            "positive_preactivation_peak_time_seconds": (
                float(times[pre_peak_position[feature]]) if pre_observed[feature] else ""
            ),
            "positive_preactivation_peak_probability": (
                float(pre_peak_probability[feature]) if pre_observed[feature] else ""
            ),
            "positive_preactivation_normalized_temporal_entropy": (
                float(pre_entropy[feature]) if pre_observed[feature] else ""
            ),
            "positive_preactivation_temporal_concentration": (
                float(pre_concentration[feature]) if pre_observed[feature] else ""
            ),
        }
        for width in (0.5, 1.0, 2.0):
            for side in ("first", "last", "boundary"):
                name = f"{side}_{width:g}s"
                fraction = (
                    float(counts[windows[name], feature].sum(dtype=np.uint64))
                    / count_by_feature[feature]
                    if observed[feature]
                    else ""
                )
                width_tag = "0_5" if width == 0.5 else str(int(width))
                column = f"{side}_{width_tag}s_fraction"
                row[column] = fraction
                pre_fraction = (
                    float(pre_count[windows[name], feature].sum(dtype=np.uint64))
                    / pre_total[feature]
                    if pre_observed[feature]
                    else ""
                )
                row[f"positive_preactivation_{column}"] = pre_fraction
        metric_rows.append(row)
    metric_fields = list(metric_rows[0])
    write_csv(OUT / "temporal_feature_metrics.csv", metric_rows, metric_fields)

    candidate_descriptions = {
        467: "Old top-20 examples suggested strong ending concentration.",
        2794: "Old top-20 examples suggested very early concentration.",
        684: "Old top-20 examples suggested very early concentration.",
        3998: "Old top-20 examples looked boundary-biased; a smaller event check suggested broad activity with an end boost.",
        2051: "Previously flagged from strongest-example temporal evidence.",
        1715: "Old top examples suggested strong first-second concentration.",
        2334: "Previously flagged from strongest-example temporal evidence.",
    }
    named_rows = []
    for feature in NAMED_FEATURES:
        row = metric_rows[feature].copy()
        status, rationale = classify_candidate(feature, row, windows)
        row["old_top20_impression"] = candidate_descriptions[feature]
        row["full_corpus_classification"] = status
        row["classification_rationale"] = rationale
        named_rows.append(row)
    named_fields = list(named_rows[0])
    write_csv(OUT / "named_feature_temporal_summary.csv", named_rows, named_fields)

    profile_rows = []
    for feature in NAMED_FEATURES:
        for position, timestamp in enumerate(times):
            profile_rows.append(
                {
                    "feature_id": feature,
                    "position": position,
                    "time_seconds": float(timestamp),
                    "selected_probability": float(selected_probability[position, feature]),
                    "mean_selected_activation_when_active": json_number(mean_selected[position, feature]),
                    "maximum_selected_activation": float(selected_max[position, feature]),
                    "positive_preactivation_probability": float(positive_probability[position, feature]),
                    "mean_positive_preactivation_when_positive": json_number(mean_positive[position, feature]),
                    "signed_maximum_preactivation": float(pre_max[position, feature]),
                    "positive_only_maximum_preactivation": float(max(float(pre_max[position, feature]), 0)),
                    "selection_survival_ratio": json_number(survival[position, feature]),
                }
            )
    profile_fields = list(profile_rows[0])
    write_csv(OUT / "named_feature_temporal_profiles.csv", profile_rows, profile_fields)

    # Figure A is split so the seven profiles remain legible.
    groups = [
        ("figure_A1_named_boundary_profiles", [467, 3998, 2051, 2334]),
        ("figure_A2_named_early_profiles", [2794, 684, 1715]),
    ]
    figure_files = []
    for stem, features in groups:
        fig, axes = plt.subplots(
            len(features), 1, figsize=(9.0, 2.35 * len(features)), sharex=True, squeeze=False
        )
        for axis, feature in zip(axes[:, 0], features):
            axis.plot(times, selected_probability[:, feature], color=BLUE, lw=1.5, label="Selected")
            axis.plot(
                times,
                positive_probability[:, feature],
                color=TEAL,
                lw=1.25,
                ls="--",
                label="Positive pre-TopK",
            )
            axis.set_ylim(0, min(1.0, max(0.02, float(positive_probability[:, feature].max()) * 1.08)))
            axis.set_ylabel("Track probability")
            axis.set_title(f"Feature {feature}", loc="left", fontsize=10)
            axis.grid(axis="y", color="#dddddd", lw=0.6)
            axis.spines[["top", "right"]].set_visible(False)
        axes[0, 0].legend(frameon=False, ncol=2, loc="upper right")
        axes[-1, 0].set_xlabel("Time (seconds; position_metadata.csv)")
        fig.suptitle(
            "Full-corpus temporal profiles: selected vs positive pre-TopK",
            y=1.003,
            fontsize=12,
        )
        fig.tight_layout()
        figure_files.extend(save_figure(fig, stem))

    # The criterion is fixed before plotting: at least 1,000 selected events,
    # and at least 20% of events in the combined first/last second.
    candidate_mask = (count_by_feature >= 1000) & (
        np.asarray([row["boundary_1s_fraction"] or 0 for row in metric_rows], dtype=float) >= 0.20
    )
    boundary_candidates = np.flatnonzero(candidate_mask)
    boundary_candidates = sorted(
        boundary_candidates,
        key=lambda f: metric_rows[int(f)]["boundary_1s_fraction"],
        reverse=True,
    )[:6]
    if boundary_candidates:
        fig, axes = plt.subplots(
            int(np.ceil(len(boundary_candidates) / 2)),
            2,
            figsize=(11, 3.2 * int(np.ceil(len(boundary_candidates) / 2))),
            sharex=True,
            squeeze=False,
        )
        for axis, feature in zip(axes.ravel(), boundary_candidates):
            axis.plot(times, selected_probability[:, feature], color=BLUE, lw=1.5, label="Selected")
            axis.plot(
                times,
                positive_probability[:, feature],
                color=TEAL,
                lw=1.2,
                ls="--",
                label="Positive pre-TopK",
            )
            axis.plot(
                times,
                survival[:, feature],
                color=ORANGE,
                lw=1.0,
                ls=":",
                label="Selection survival",
            )
            axis.set_title(
                f"Feature {feature} | boundary-1s fraction "
                f"{metric_rows[int(feature)]['boundary_1s_fraction']:.1%}",
                loc="left",
                fontsize=9,
            )
            axis.set_ylim(0, 1)
            axis.grid(axis="y", color="#dddddd", lw=0.6)
            axis.spines[["top", "right"]].set_visible(False)
        for axis in axes[-1, :]:
            axis.set_xlabel("Time (seconds)")
        for axis in axes[:, 0]:
            axis.set_ylabel("Probability / ratio")
        axes[0, 0].legend(frameon=False, fontsize=8, ncol=3, loc="upper right")
        for axis in axes.ravel()[len(boundary_candidates) :]:
            axis.set_visible(False)
        fig.suptitle(
            "Strong boundary-associated features (≥1,000 events; ≥20% in combined boundary 1 s)",
            y=1.003,
            fontsize=11,
        )
        fig.tight_layout()
        figure_files.extend(save_figure(fig, "figure_B_selected_vs_pretopk_boundary_features"))

    observed_ids = np.flatnonzero(observed)
    fig, axis = plt.subplots(figsize=(9.2, 5.8))
    axis.scatter(
        np.maximum(
            count_by_feature[observed_ids] / (TRACKS * POSITIONS),
            1 / (TRACKS * POSITIONS),
        ),
        np.asarray([metric_rows[int(f)]["boundary_1s_fraction"] for f in observed_ids]),
        s=20,
        alpha=0.65,
        color=BLUE,
        edgecolors="none",
    )
    axis.set_xscale("log")
    axis.set_xlabel("Overall selected-event fraction (log scale)")
    axis.set_ylabel("Selected events in combined first/last 1 s")
    axis.set_title("Temporal boundary localization among observed selected features")
    axis.grid(color="#dddddd", lw=0.6, alpha=0.7)
    axis.spines[["top", "right"]].set_visible(False)
    label_offsets = {
        467: (5, 4),
        2794: (5, 4),
        684: (5, 4),
        3998: (8, -12),
        2051: (5, 5),
        1715: (5, 5),
        2334: (8, 8),
    }
    for feature in NAMED_FEATURES:
        if observed[feature]:
            x = max(count_by_feature[feature] / (TRACKS * POSITIONS), 1 / (TRACKS * POSITIONS))
            y = metric_rows[feature]["boundary_1s_fraction"]
            axis.scatter([x], [y], s=37, color=ORANGE, edgecolors="white", linewidths=0.4, zorder=3)
            axis.annotate(
                str(feature),
                (x, y),
                xytext=label_offsets[feature],
                textcoords="offset points",
                fontsize=8,
            )
    figure_files.extend(save_figure(fig, "figure_C_all_observed_temporal_localization"))

    named_by_id = {row["feature_id"]: row for row in named_rows}
    report_lines = [
        "# Layer-6 full-corpus temporal analysis",
        "",
        f"Analysis timestamp (UTC): {datetime.now(timezone.utc).isoformat(timespec='seconds')}",
        "",
        "## Question and data",
        "",
        "This descriptive analysis tests whether selected SAE activity is temporally localized across the complete validation corpus, and compares selected activity with positive encoder preactivations before TopK competition.",
        "",
        f"Source: `{CACHE.relative_to(ROOT)}`; {TRACKS:,} validation tracks, {POSITIONS:,} positions per track, {FEATURES:,} SAE features. Position time uses `position_metadata.csv: earliest_codebook_frame_seconds` (0.06–29.98 s at 0.02 s increments; coverage to 30.00 s). All six selected/pre-TopK positional arrays were loaded read-only with NumPy memory mapping.",
        "",
        "No test data were opened. No `top_examples.csv` or strongest-example subsets were used for new metrics.",
        "",
        "## Formulas and validation",
        "",
        "- Selected and positive-preactivation probability: per-position track count / 2,504.",
        "- Conditional means: per-position sum / count, undefined when count is zero (stored as `NaN` in profile CSVs).",
        "- Selection survival: selected count / positive-preactivation count, undefined when the denominator is zero; descriptive, not causal.",
        "- Boundary fractions: all selected events in metadata-time windows `[0,w)` and `[30-w,30)` divided by all selected events for that feature; combined windows use their union. Windows are constructed from metadata timestamps.",
        "- Temporal entropy: `-sum(p_t log p_t) / log(1497)`, where `p_t` is that feature's selected-event share at position `t`; concentration is `1 - normalized entropy`.",
        f"- Invariants passed: {POSITIONS} timestamp rows match `(position + 3)/50`; all positional arrays have shape `(1497, 4096)` and are finite/read-only; featurewise counts match Step 1; total selected events = {total_events:,}; observed selected features = {int(observed.sum())}.",
        "",
        "## Previous boundary candidates",
        "",
        "| Feature | Old top-20 impression | Full-corpus result | Status |",
        "|---:|---|---|---|",
    ]
    for feature in NAMED_FEATURES:
        item = named_by_id[feature]
        report_lines.append(
            f"| {feature} | {candidate_descriptions[feature]} | "
            f"first/last 1 s = {item['first_1s_fraction']:.2%}/{item['last_1s_fraction']:.2%}; "
            f"combined = {item['boundary_1s_fraction']:.2%}; peak {item['peak_time_seconds']:.2f} s; "
            f"entropy {item['normalized_temporal_entropy']:.3f} | "
            f"**{item['full_corpus_classification']}** |"
        )
    report_lines.extend(
        [
            "",
            "Classification is a transparent descriptive comparison: strong support requires at least 12% in a specified first/last 1 s (or 15% combined for boundary candidates), at least 3× (or 2× combined) the uniform-position reference, and a peak in the target window; a ≥1.25× reference or target-window peak without the strong rule is weakened; otherwise overturned. This is a heuristic status summary, not an inferential test.",
            "",
            "## Selected versus pre-TopK",
            "",
            f"Features meeting the Figure B rule (≥1,000 selected events and ≥20% of events in the combined first/last 1 s): {', '.join(map(str, boundary_candidates)) if boundary_candidates else 'none'}. In the named profiles, compare selected and positive-preactivation probabilities; survival ratios show the descriptive fraction of positive activations retained by TopK. This cannot establish that TopK caused a temporal pattern.",
            "",
            "| Feature | Selected boundary-1s fraction | Positive-preactivation boundary-1s fraction | Overall survival |",
            "|---:|---:|---:|---:|",
        ]
    )
    for feature in NAMED_FEATURES:
        item = named_by_id[feature]
        report_lines.append(
            f"| {feature} | {item['boundary_1s_fraction']:.2%} | "
            f"{item['positive_preactivation_boundary_1s_fraction']:.2%} | "
            f"{item['overall_selection_survival']:.2%} |"
        )
    report_lines.extend(
        [
            "",
            "The row-wise selected and pre-TopK temporal profiles are also provided for each named feature. Boundary mass can be amplified or attenuated after TopK; these descriptive differences are not causal.",
            "",
            "## Caveats",
            "",
            "All results are descriptive, with tracks as the empirical corpus and within-track positions dependent. No position-wise independence tests or p-values are used. Concentration describes temporal distribution only, not semantic interpretability. Signed preactivation maxima are retained in the profile CSV; any positive-only maximum is explicitly labeled.",
            "",
            "## Generated files",
            "",
            "- `temporal_feature_metrics.csv` : one row per dictionary feature, including unobserved features.",
            "- `named_feature_temporal_summary.csv` : metrics and classifications for the seven pre-flagged features.",
            "- `named_feature_temporal_profiles.csv` : all 1,497 timestamped selected/pre-TopK observations for each named feature.",
            "- Figure A1/A2 : named temporal profiles; Figure B : quantitatively selected boundary candidates; Figure C : all observed features in context. Each figure is saved as PNG, PDF, and SVG.",
            "- `provenance.json` : runtime, hashes, output inventory, and split-scope declaration.",
            "",
        ]
    )
    (OUT / "README.md").write_text("\n".join(report_lines))

    generated = sorted(path.name for path in OUT.iterdir() if path.is_file() and path.name != "provenance.json")
    provenance = {
        "analysis_timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "input_cache_path": str(CACHE),
        "step1_verification_reference": str(verification_path.relative_to(ROOT)),
        "step1_manifest_sha256": verification["manifest_sha256"],
        "input_sha256": {
            "position_metadata.csv": sha256(CACHE / "position_metadata.csv"),
            "step1_verification.json": sha256(verification_path),
            "step1_feature_regression_baseline.csv": sha256(baseline_path),
        },
        "python_version": platform.python_version(),
        "numpy_version": np.__version__,
        "matplotlib_version": matplotlib.__version__,
        "script_sha256": sha256(Path(__file__)),
        "outputs": generated + ["provenance.json"],
        "test_data_accessed": False,
    }
    (OUT / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")

    print(f"Timestamp mapping: {times[0]:.2f}–{times[-1]:.2f} s; coverage {duration_seconds:.2f} s")
    print(f"Selected events: {total_events:,}; observed features: {int(observed.sum())}")
    print("Named-feature results:")
    for row in named_rows:
        print(
            f"  {row['feature_id']}: n={row['total_selected_count']:,}, "
            f"first1={row['first_1s_fraction']:.2%}, last1={row['last_1s_fraction']:.2%}, "
            f"boundary1={row['boundary_1s_fraction']:.2%}, "
            f"peak={row['peak_time_seconds']:.2f}s, "
            f"Hnorm={row['normalized_temporal_entropy']:.3f}, "
            f"{row['full_corpus_classification']}"
        )
    print(f"Figure B features: {boundary_candidates}")
    print(f"Output: {OUT}")


if __name__ == "__main__":
    main()
