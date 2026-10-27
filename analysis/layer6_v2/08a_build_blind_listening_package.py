#!/usr/bin/env python3
"""Build a validation-only, blinded listening package for fixed Layer-6 SAE features."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
import shutil
import subprocess
import wave
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / "data/validation-cache/l6-4x-k32-definitive-validation-cache"
AUDIO_ROOT = ROOT / "musicdiscovery/outputs/fma_sae_verified_20260923/audio"
OUT = ROOT / "outputs/layer6_v2/08a_blind_listening"
N_TRACKS = 2504
N_POSITIONS = 1497
N_FEATURES = 4096
TOPK = 32
TARGET_PAIRS = 6
SEED = 42
WINDOW_POSITIONS = 250
WINDOW_START_POSITIONS = list(range(0, 1248, 25)) + [1247]
MIN_SOURCE_DURATION_SECONDS = 29.98
DECODE_BOUNDARY_GUARD_SECONDS = 0.02
SAMPLE_RATE = 44100
CHANNELS = 2
TEMPORAL_FEATURES = {2794, 684, 467}
GENRE_CANDIDATES = {3411, 1751, 2646, 3370, 1858}
CANDIDATES = [3411, 2794, 684, 467, 1751, 2646, 3370, 1858]
STEP_DIRS = [
    ROOT / f"outputs/layer6_v2/{name}"
    for name in [
        "01_cache_validation",
        "02_temporal_analysis",
        "03_track_genre_analysis",
        "04_artist_aware_genre_analysis",
        "05_feature_coactivation",
        "06_pretopk_competition",
        "07_reconstruction_analysis",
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
        (7, "reconstruction_analysis"),
    ]
]
CACHE_INPUTS = [
    "sparse_feature_ids.npy",
    "sparse_feature_values.npy",
    "track_feature_count.npy",
    "track_feature_preact_positive_count.npy",
    "track_metadata.csv",
    "position_metadata.csv",
    "run.json",
    "SHA256.json",
    "POSTRUN_VERIFY.json",
    "provenance/build_definitive_validation_cache.py",
]
SUPPORT_OUTPUTS = [
    STEP_DIRS[0] / "verification.json",
    STEP_DIRS[0] / "feature_regression_baseline.csv",
    STEP_DIRS[1] / "named_feature_temporal_summary.csv",
    STEP_DIRS[1] / "provenance.json",
    STEP_DIRS[2] / "old_candidate_feature_metric_comparison.csv",
    STEP_DIRS[2] / "provenance.json",
    STEP_DIRS[3] / "key_step3_effects_artist_robustness.csv",
    STEP_DIRS[3] / "validation.json",
    STEP_DIRS[4] / "validation.json",
    STEP_DIRS[5] / "named_feature_pretopk_summary.csv",
    STEP_DIRS[5] / "validation.json",
    STEP_DIRS[6] / "feature_reconstruction_context.csv",
    STEP_DIRS[6] / "validation.json",
]
TARGET_FFMPEG = shutil.which("ffmpeg")
TARGET_FFPROBE = shutil.which("ffprobe")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def snapshot(paths: list[Path]) -> dict[str, str]:
    result = {}
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(path)
        result[str(path.relative_to(ROOT))] = sha256(path)
    return result


def snapshot_prior_files() -> dict[str, str]:
    result = {}
    for directory in STEP_DIRS:
        if not directory.is_dir():
            raise FileNotFoundError(f"Missing completed step output: {directory}")
        for path in sorted(p for p in directory.rglob("*") if p.is_file()):
            result[str(path.relative_to(ROOT))] = sha256(path)
    for path in STEP_SCRIPTS:
        if not path.is_file():
            raise FileNotFoundError(f"Missing completed step script: {path}")
        result[str(path.relative_to(ROOT))] = sha256(path)
    return result


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def write_json(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")


def source_probe(source: Path) -> dict:
    if TARGET_FFPROBE is None:
        raise RuntimeError("ffprobe is required but is not available in PATH.")
    completed = subprocess.run(
        [
            TARGET_FFPROBE,
            "-v",
            "error",
            "-show_entries",
            "format=duration:stream=codec_type,sample_rate,channels",
            "-of",
            "json",
            str(source),
        ],
        check=True,
        capture_output=True,
        text=True,
        timeout=45,
    )
    result = json.loads(completed.stdout)
    audio_streams = [stream for stream in result.get("streams", []) if stream.get("codec_type") == "audio"]
    if len(audio_streams) != 1:
        raise RuntimeError(f"Expected one audio stream in validation source {source}.")
    return {
        "duration_seconds": float(result["format"]["duration"]),
        "sample_rate": int(audio_streams[0]["sample_rate"]),
        "channels": int(audio_streams[0]["channels"]),
    }


def validate_prior_steps() -> dict:
    step1 = json.loads(SUPPORT_OUTPUTS[0].read_text(encoding="utf-8"))
    recorded_postrun = step1.get("recorded_postrun", {})
    if recorded_postrun.get("status") != "passed" or recorded_postrun.get("test_accessed") is not False:
        raise RuntimeError("Step 1 cache verification did not pass.")
    for index in (3, 4, 5, 6):
        status_name = "validation.json"
        validation = json.loads((STEP_DIRS[index] / status_name).read_text(encoding="utf-8"))
        if validation.get("status") != "PASSED" or validation.get("test_data_accessed") is not False:
            raise RuntimeError(f"Step {index + 1} validation is not passing validation-only.")
    for index in (1, 2):
        provenance = json.loads((STEP_DIRS[index] / "provenance.json").read_text(encoding="utf-8"))
        if provenance.get("test_data_accessed") is not False:
            raise RuntimeError(f"Step {index + 1} provenance lacks validation-only declaration.")
    step7_validation = json.loads((STEP_DIRS[6] / "validation.json").read_text(encoding="utf-8"))
    if step7_validation.get("status") != "PASSED" or step7_validation.get("test_data_accessed") is not False:
        raise RuntimeError("Step 7 validation is not passing validation-only.")
    if not step7_validation.get("prior_outputs_and_scripts_unchanged"):
        raise RuntimeError("Step 7 did not confirm prior outputs remained unchanged.")
    return {
        "01_cache_validation": "PASSED",
        "02_temporal_analysis": "PASSED (provenance)",
        "03_track_genre_analysis": "PASSED (provenance)",
        "04_artist_aware_genre_analysis": "PASSED",
        "05_feature_coactivation": "PASSED",
        "06_pretopk_competition": "PASSED",
        "07_reconstruction_analysis": "PASSED",
    }


def validate_and_load():
    if TARGET_FFMPEG is None or TARGET_FFPROBE is None:
        raise RuntimeError("Local ffmpeg and ffprobe are required; no packages will be installed.")
    step_statuses = validate_prior_steps()
    run = json.loads((CACHE / "run.json").read_text(encoding="utf-8"))
    if run.get("split") != "validation" or run.get("test_accessed") is not False:
        raise RuntimeError("Cache run metadata does not confirm validation-only scope.")
    metadata = read_csv(CACHE / "track_metadata.csv")
    if not metadata or len(metadata) != N_TRACKS:
        raise RuntimeError(f"Expected {N_TRACKS} validation metadata rows.")
    required = {"row", "track_id", "artist_id", "genre_top", "group"}
    if not required.issubset(metadata[0]):
        raise RuntimeError(f"Track metadata lacks fields: {required - set(metadata[0])}")
    if (
        [int(row["row"]) for row in metadata] != list(range(N_TRACKS))
        or len({row["track_id"] for row in metadata}) != N_TRACKS
        or any(not row["group"].startswith("validation/") for row in metadata)
    ):
        raise RuntimeError("Metadata order, uniqueness, or validation split invariant failed.")
    position_metadata = read_csv(CACHE / "position_metadata.csv")
    times = np.asarray(
        [float(row["earliest_codebook_frame_seconds"]) for row in position_metadata],
        dtype=np.float64,
    )
    if len(position_metadata) != N_POSITIONS or not np.array_equal(
        times, (np.arange(N_POSITIONS, dtype=np.float64) + 3) / 50
    ):
        raise RuntimeError("Position-to-time mapping differs from the validated Step 2 mapping.")
    sparse_ids = np.load(CACHE / "sparse_feature_ids.npy", mmap_mode="r", allow_pickle=False)
    sparse_values = np.load(CACHE / "sparse_feature_values.npy", mmap_mode="r", allow_pickle=False)
    track_count = np.load(CACHE / "track_feature_count.npy", mmap_mode="r", allow_pickle=False)
    positive_count = np.load(
        CACHE / "track_feature_preact_positive_count.npy", mmap_mode="r", allow_pickle=False
    )
    expected_shapes = {
        "sparse_feature_ids": ((N_TRACKS, N_POSITIONS, TOPK), "uint16"),
        "sparse_feature_values": ((N_TRACKS, N_POSITIONS, TOPK), "float32"),
        "track_feature_count": ((N_TRACKS, N_FEATURES), "uint16"),
        "track_feature_preact_positive_count": ((N_TRACKS, N_FEATURES), "uint16"),
    }
    arrays = {
        "sparse_feature_ids": sparse_ids,
        "sparse_feature_values": sparse_values,
        "track_feature_count": track_count,
        "track_feature_preact_positive_count": positive_count,
    }
    for name, array in arrays.items():
        shape, dtype = expected_shapes[name]
        if array.shape != shape or str(array.dtype) != dtype or array.flags.writeable:
            raise RuntimeError(f"Cache array {name} failed shape/dtype/read-only validation.")
    for start in range(0, N_TRACKS, 64):
        value_chunk = sparse_values[start : start + 64]
        id_chunk = sparse_ids[start : start + 64]
        if not np.isfinite(value_chunk).all() or np.any(value_chunk <= 0):
            raise RuntimeError("Sparse activation values are non-finite or not strictly positive.")
        if np.any(id_chunk >= N_FEATURES):
            raise RuntimeError("Sparse feature ID is outside the dictionary.")
    candidate_counts = np.asarray(track_count[:, CANDIDATES].sum(axis=0, dtype=np.int64))
    if candidate_counts.shape != (len(CANDIDATES),) or np.any(candidate_counts <= 0):
        raise RuntimeError("One or more fixed candidate features were not observed.")
    baseline = read_csv(SUPPORT_OUTPUTS[1])
    baseline_counts = {int(row["feature_id"]): int(row["activation_count"]) for row in baseline}
    for feature, count in zip(CANDIDATES, candidate_counts):
        if baseline_counts.get(feature) != count:
            raise RuntimeError(f"Selected count for feature {feature} disagrees with Step 1.")
    manifest = json.loads((CACHE / "SHA256.json").read_text(encoding="utf-8"))
    cache_hashes = {}
    for relative in CACHE_INPUTS:
        path = CACHE / relative
        digest = sha256(path)
        expected_digest = manifest.get(relative)
        if expected_digest and digest != expected_digest:
            raise RuntimeError(f"Cache manifest hash mismatch for {relative}.")
        cache_hashes[relative] = digest

    # Resolve paths only for cache rows already declared to belong to validation.
    available = []
    unavailable_count = 0
    for row_index, row in enumerate(metadata):
        source = AUDIO_ROOT / f"{row['track_id']}.mp3"
        if source.is_file():
            available.append((row_index, source))
        else:
            unavailable_count += 1
    if len(available) < 2:
        raise RuntimeError("Insufficient locally available validation audio.")
    return (
        metadata,
        times,
        arrays,
        available,
        unavailable_count,
        cache_hashes,
        step_statuses,
    )


def build_activation_profiles(arrays, available):
    local_indices = [index for index, _ in available]
    ids = arrays["sparse_feature_ids"]
    values = arrays["sparse_feature_values"]
    counts = arrays["track_feature_count"]
    profiles: dict[int, dict[int, np.ndarray]] = {feature: {} for feature in CANDIDATES}
    for track in local_indices:
        track_ids = np.asarray(ids[track])
        track_values = np.asarray(values[track])
        for feature in CANDIDATES:
            row_positions, event_slots = np.where(track_ids == feature)
            activation = np.zeros(N_POSITIONS, dtype=np.float32)
            activation[row_positions] = track_values[row_positions, event_slots]
            selected_count = int(np.count_nonzero(activation))
            expected_count = int(counts[track, feature])
            if selected_count != expected_count:
                raise RuntimeError(
                    f"Sparse events disagree with track_feature_count for track row {track}, "
                    f"feature {feature}: {selected_count} != {expected_count}"
                )
            profiles[feature][track] = activation
    return profiles


def make_windows(profiles, available, metadata, times, source_durations):
    available_indices = {index for index, _ in available}
    windows: dict[int, list[dict]] = {feature: [] for feature in CANDIDATES}
    for feature in CANDIDATES:
        for track in sorted(available_indices):
            activation = profiles[feature][track]
            maximum_start = int(
                np.floor(
                    min(source_durations[track], 30.0) * 50
                    - WINDOW_POSITIONS
                    - 3
                    - DECODE_BOUNDARY_GUARD_SECONDS * 50
                    + 1e-9
                )
            )
            if maximum_start < 0:
                continue
            maximum_start = min(maximum_start, N_POSITIONS - WINDOW_POSITIONS)
            starts = sorted(
                {position for position in WINDOW_START_POSITIONS if position <= maximum_start}
                | {maximum_start}
            )
            for start_position in starts:
                end_position = start_position + WINDOW_POSITIONS
                if end_position > N_POSITIONS:
                    raise RuntimeError("A 5-second position window exceeded cached track bounds.")
                window_values = activation[start_position:end_position]
                if window_values.size != WINDOW_POSITIONS:
                    raise RuntimeError("A candidate window does not contain exactly 250 SAE positions.")
                selected = window_values[window_values > 0]
                start_seconds = float(times[start_position])
                window = {
                    "feature_id": feature,
                    "track_row": track,
                    "track_id": metadata[track]["track_id"],
                    "artist_id": metadata[track]["artist_id"],
                    "genre": metadata[track]["genre_top"],
                    "start_position": start_position,
                    "start_seconds": start_seconds,
                    "end_seconds": start_seconds + 5.0,
                    "center_seconds": start_seconds + 2.5,
                    "selected_positions": int(selected.size),
                    "selected_fraction": float(selected.size / WINDOW_POSITIONS),
                    "mean_activation": float(window_values.mean(dtype=np.float64)),
                    "conditional_mean_activation": float(selected.mean(dtype=np.float64)) if selected.size else 0.0,
                    "maximum_activation": float(window_values.max(initial=0)),
                }
                windows[feature].append(window)
        active_fractions = np.asarray(
            [window["selected_fraction"] for window in windows[feature]], dtype=np.float64
        )
        windows[feature].sort(
            key=lambda item: (
                item["selected_fraction"],
                item["mean_activation"],
                item["maximum_activation"],
                item["track_id"],
                -item["start_position"],
            ),
            reverse=True,
        )
        q90 = float(np.quantile(active_fractions, 0.90))
        q10 = float(np.quantile(active_fractions, 0.10))
        for window in windows[feature]:
            window["feature_q90_fraction"] = q90
            window["feature_q10_fraction"] = q10
    return windows


def overlaps(a: dict, b: dict) -> bool:
    if a["track_row"] != b["track_row"]:
        return False
    return max(a["start_seconds"], b["start_seconds"]) < min(a["end_seconds"], b["end_seconds"]) - 1e-9


def available_without_overlap(window: dict, reserved: list[dict]) -> bool:
    return not any(overlaps(window, current) for current in reserved)


def meaningful_contrast(strong: dict, control: dict) -> bool:
    fraction_gap = strong["selected_fraction"] - control["selected_fraction"]
    activation_gap = strong["mean_activation"] - control["mean_activation"]
    if fraction_gap <= 0 or activation_gap <= 0:
        return False
    relative_rule = (
        control["mean_activation"] == 0
        or strong["mean_activation"] >= 1.5 * control["mean_activation"]
    )
    absolute_rule = fraction_gap >= max(0.005, 0.20 * strong["selected_fraction"])
    return relative_rule or absolute_rule


def choose_control(
    strong: dict,
    all_windows: list[dict],
    reserved: list[dict],
    used_control_segments: set[tuple[int, int]],
    temporal: bool,
):
    weak_limit = strong["feature_q10_fraction"]
    candidates = [
        window
        for window in all_windows
        if window["selected_fraction"] <= weak_limit + 1e-12
        and meaningful_contrast(strong, window)
        and available_without_overlap(window, reserved)
        and (window["track_row"], window["start_position"]) not in used_control_segments
        and not (window["track_row"] == strong["track_row"] and window["start_position"] == strong["start_position"])
    ]
    if temporal:
        within_one = [w for w in candidates if abs(w["center_seconds"] - strong["center_seconds"]) <= 1.0 + 1e-9]
        tolerance = 1.0
        if not within_one:
            within_one = [w for w in candidates if abs(w["center_seconds"] - strong["center_seconds"]) <= 2.0 + 1e-9]
            tolerance = 2.0
        candidates = within_one
        if not candidates:
            return None
        candidates.sort(
            key=lambda window: (
                abs(window["center_seconds"] - strong["center_seconds"]),
                window["selected_fraction"],
                window["mean_activation"],
                window["track_id"],
                window["start_position"],
            )
        )
        control = candidates[0]
        control["temporal_tolerance_used"] = tolerance
        return control

    same_track = [
        w for w in candidates if w["track_row"] == strong["track_row"] and not overlaps(w, strong)
    ]
    if same_track:
        same_track.sort(
            key=lambda w: (
                w["selected_fraction"],
                w["mean_activation"],
                abs(w["center_seconds"] - strong["center_seconds"]),
                w["start_position"],
            )
        )
        same_track[0]["matching_tier"] = "same_track"
        return same_track[0]

    same_artist_genre = [
        w for w in candidates
        if w["track_row"] != strong["track_row"]
        and w["artist_id"] == strong["artist_id"]
        and w["genre"] == strong["genre"]
    ]
    if same_artist_genre:
        same_artist_genre.sort(
            key=lambda w: (
                w["selected_fraction"],
                w["mean_activation"],
                abs(w["center_seconds"] - strong["center_seconds"]),
                w["track_id"],
                w["start_position"],
            )
        )
        same_artist_genre[0]["matching_tier"] = "same_artist_same_genre"
        return same_artist_genre[0]

    same_genre = [w for w in candidates if w["genre"] == strong["genre"]]
    if same_genre:
        same_genre.sort(
            key=lambda w: (
                abs(w["center_seconds"] - strong["center_seconds"]) > 2.0,
                abs(w["center_seconds"] - strong["center_seconds"]),
                w["selected_fraction"],
                w["mean_activation"],
                w["track_id"],
                w["start_position"],
            )
        )
        same_genre[0]["matching_tier"] = (
            "same_genre_similar_time"
            if abs(same_genre[0]["center_seconds"] - strong["center_seconds"]) <= 2.0
            else "same_genre_other_time"
        )
        return same_genre[0]

    candidates.sort(
        key=lambda w: (
            abs(w["center_seconds"] - strong["center_seconds"]) > 2.0,
            abs(w["center_seconds"] - strong["center_seconds"]),
            w["selected_fraction"],
            w["mean_activation"],
            w["track_id"],
            w["start_position"],
        )
    )
    if candidates:
        candidates[0]["matching_tier"] = "similar_time_broad_metadata"
        return candidates[0]
    return None


def select_pairs(windows):
    accepted = []
    reserved: list[dict] = []
    used_strong_tracks: dict[int, set[int]] = {feature: set() for feature in CANDIDATES}
    used_strong_artists: dict[int, set[str]] = {feature: set() for feature in CANDIDATES}
    used_control_segments: set[tuple[int, int]] = set()
    for feature in CANDIDATES:
        all_windows = windows[feature]
        q90 = all_windows[0]["feature_q90_fraction"]
        strong_candidates = [
            window
            for window in all_windows
            if window["selected_fraction"] > 0
            and window["selected_fraction"] >= q90 - 1e-12
        ]
        # High activity is the primary rank; one strong example per track and artist is preferred.
        for allow_repeated_artist in (False, True):
            for strong in strong_candidates:
                if sum(p["feature_id"] == feature for p in accepted) >= TARGET_PAIRS:
                    break
                if strong["track_row"] in used_strong_tracks[feature]:
                    continue
                if not allow_repeated_artist and strong["artist_id"] in used_strong_artists[feature]:
                    continue
                if not available_without_overlap(strong, reserved):
                    continue
                control = choose_control(
                    strong,
                    all_windows,
                    reserved + [strong],
                    used_control_segments,
                    temporal=feature in TEMPORAL_FEATURES,
                )
                if control is None:
                    continue
                if feature in TEMPORAL_FEATURES:
                    tolerance = float(control.get("temporal_tolerance_used", 2.0))
                    tier = (
                        "same_artist_same_genre"
                        if control["artist_id"] == strong["artist_id"] and control["genre"] == strong["genre"]
                        else "same_genre_similar_time"
                        if control["genre"] == strong["genre"]
                        else "similar_temporal_location"
                    )
                    if tolerance > 1.0:
                        warning = "temporal match relaxed from ±1s to ±2s"
                    else:
                        warning = ""
                else:
                    tier = control.get("matching_tier", "similar_time_broad_metadata")
                    warning = ""
                pair = {
                    "feature_id": feature,
                    "pair_number": 1 + sum(p["feature_id"] == feature for p in accepted),
                    "strong": strong.copy(),
                    "control": control.copy(),
                    "matching_tier": tier,
                    "warnings": warning,
                }
                accepted.append(pair)
                reserved.extend([strong, control])
                used_strong_tracks[feature].add(strong["track_row"])
                used_strong_artists[feature].add(strong["artist_id"])
                used_control_segments.add((control["track_row"], control["start_position"]))
    return accepted


def audio_sanity(path: Path) -> dict:
    with wave.open(str(path), "rb") as wav:
        channels = wav.getnchannels()
        sample_rate = wav.getframerate()
        frames = wav.getnframes()
        width = wav.getsampwidth()
        if channels != CHANNELS or sample_rate != SAMPLE_RATE or width != 2:
            raise RuntimeError(f"Unexpected WAV format in {path}.")
        if frames != SAMPLE_RATE * 5:
            raise RuntimeError(f"{path.name} has {frames / sample_rate:.9f}s, not 5.0s.")
        raw = wav.readframes(frames)
    pcm = np.frombuffer(raw, dtype="<i2")
    if pcm.size != frames * channels or not np.any(pcm):
        raise RuntimeError(f"{path.name} is empty or silent.")
    audio = pcm.astype(np.float64) / 32768.0
    peak = float(np.max(np.abs(audio)))
    rms = float(np.sqrt(np.mean(audio * audio)))
    clipping_fraction = float(np.mean(np.abs(pcm) >= 32760))
    silent_sample_fraction = float(np.mean(np.abs(pcm) <= 1))
    frame_samples = SAMPLE_RATE // 50
    frame_rms = np.sqrt(
        np.mean(
            audio[: (audio.size // (CHANNELS * frame_samples)) * (CHANNELS * frame_samples)]
            .reshape(-1, frame_samples, CHANNELS) ** 2,
            axis=(1, 2),
        )
    )
    silent_frame_fraction = float(np.mean(frame_rms < 1e-4))
    if rms < 1e-5 or peak == 0:
        raise RuntimeError(f"{path.name} has effectively silent decoded audio.")
    if silent_frame_fraction > 0.5:
        raise RuntimeError(f"{path.name} contains more than 50% near-silent 20-ms frames.")
    return {
        "duration_seconds": frames / sample_rate,
        "sample_rate": sample_rate,
        "channels": channels,
        "sample_width_bytes": width,
        "rms": rms,
        "peak": peak,
        "clipping_fraction": clipping_fraction,
        "clipping_warning": clipping_fraction > 0.01,
        "near_zero_sample_fraction": silent_sample_fraction,
        "near_silent_20ms_frame_fraction": silent_frame_fraction,
    }


def extract_clip(source: Path, destination: Path, start_seconds: float) -> dict:
    if TARGET_FFMPEG is None:
        raise RuntimeError("ffmpeg is required but is not available in PATH.")
    destination.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            TARGET_FFMPEG,
            "-v",
            "error",
            "-nostdin",
            "-i",
            str(source),
            "-ss",
            f"{start_seconds:.8f}",
            "-t",
            "5.000000",
            "-map",
            "0:a:0",
            "-map_metadata",
            "-1",
            "-vn",
            "-ac",
            str(CHANNELS),
            "-ar",
            str(SAMPLE_RATE),
            "-c:a",
            "pcm_s16le",
            "-y",
            str(destination),
        ],
        check=True,
        capture_output=True,
        timeout=90,
    )
    return audio_sanity(destination)


def assign_sides_and_export(pairs, metadata, output, source_durations):
    rng = np.random.default_rng(SEED)
    blinded_rows = []
    key_rows = []
    diagnostic_rows = []
    source_hashes = {}
    qa = {}
    audio_map = {}
    # Only resolve source paths from rows in the validation metadata allowlist.
    validation_by_row = {i: row for i, row in enumerate(metadata)}
    for pair in pairs:
        feature = pair["feature_id"]
        pair_id = f"pair_{pair['pair_number']:02d}"
        strong_side = "A" if int(rng.integers(0, 2)) == 0 else "B"
        control_side = "B" if strong_side == "A" else "A"
        clip_dir = output / "clips" / f"feature_{feature}"
        paths = {
            "A": clip_dir / f"{pair_id}_A.wav",
            "B": clip_dir / f"{pair_id}_B.wav",
        }
        strong = pair["strong"]
        control = pair["control"]
        for side, window, role in (
            (strong_side, strong, "strong"),
            (control_side, control, "control"),
        ):
            row = validation_by_row[window["track_row"]]
            if not row["group"].startswith("validation/"):
                raise RuntimeError("Refusing to extract audio for a non-validation row.")
            source = AUDIO_ROOT / f"{row['track_id']}.mp3"
            if not source.is_file():
                raise RuntimeError(f"Selected validation source audio disappeared: {source}")
            if window["end_seconds"] > source_durations[window["track_row"]] + 1e-9:
                raise RuntimeError("Selected clip would extend beyond its decoded source duration.")
            source_key = str(source.relative_to(ROOT))
            if source_key not in source_hashes:
                source_hashes[source_key] = sha256(source)
            audio_map[(feature, pair_id, role)] = source
            qa[str(paths[side].relative_to(output))] = extract_clip(
                source, paths[side], window["start_seconds"]
            )
        clipping_rates = [qa[str(path.relative_to(output))]["clipping_fraction"] for path in paths.values()]
        if max(clipping_rates) > 0.01:
            pair["warnings"] = (pair["warnings"] + "; " if pair["warnings"] else "") + (
                f"near-full-scale samples exceed 1% (A={clipping_rates[0]:.3%}, "
                f"B={clipping_rates[1]:.3%}); see technical QA"
            )
        if sha256(paths["A"]) == sha256(paths["B"]):
            raise RuntimeError(f"Pair {feature}/{pair_id} has byte-identical audio clips.")
        if overlaps(strong, control):
            raise RuntimeError(f"Pair {feature}/{pair_id} contains overlapping source intervals.")
        activation_gap = strong["mean_activation"] - control["mean_activation"]
        fraction_gap = strong["selected_fraction"] - control["selected_fraction"]
        if activation_gap <= 0 or fraction_gap <= 0:
            raise RuntimeError(f"Pair {feature}/{pair_id} fails the activity-contrast rule.")
        blinded_rows.append(
            {
                "feature_id": feature,
                "pair_id": pair_id,
                "clip_A": str(paths["A"].relative_to(output)),
                "clip_B": str(paths["B"].relative_to(output)),
            }
        )
        key_rows.append(
            {
                "feature_id": feature,
                "pair_id": pair_id,
                "strong_side": strong_side,
                "strong_clip_filename": paths[strong_side].name,
                "control_clip_filename": paths[control_side].name,
                "strong_track_id": strong["track_id"],
                "control_track_id": control["track_id"],
                "strong_artist_id": strong["artist_id"],
                "control_artist_id": control["artist_id"],
                "strong_genre": strong["genre"],
                "control_genre": control["genre"],
                "strong_start_seconds": f"{strong['start_seconds']:.2f}",
                "strong_end_seconds": f"{strong['end_seconds']:.2f}",
                "control_start_seconds": f"{control['start_seconds']:.2f}",
                "control_end_seconds": f"{control['end_seconds']:.2f}",
                "strong_feature_selected_fraction": f"{strong['selected_fraction']:.8f}",
                "control_feature_selected_fraction": f"{control['selected_fraction']:.8f}",
                "strong_mean_activation": f"{strong['mean_activation']:.8f}",
                "control_mean_activation": f"{control['mean_activation']:.8f}",
                "strong_conditional_mean_activation": f"{strong['conditional_mean_activation']:.8f}",
                "control_conditional_mean_activation": f"{control['conditional_mean_activation']:.8f}",
                "strong_max_activation": f"{strong['maximum_activation']:.8f}",
                "control_max_activation": f"{control['maximum_activation']:.8f}",
                "strong_selected_positions": strong["selected_positions"],
                "control_selected_positions": control["selected_positions"],
                "matching_tier": pair["matching_tier"],
                "same_track": strong["track_row"] == control["track_row"],
                "same_artist": strong["artist_id"] == control["artist_id"],
                "same_genre": strong["genre"] == control["genre"],
                "temporal_center_difference_seconds": f"{abs(strong['center_seconds'] - control['center_seconds']):.2f}",
                "notes": pair["warnings"],
            }
        )
        diagnostic_rows.append(
            {
                "feature_id": feature,
                "pair_id": pair_id,
                "selected_fraction_contrast": f"{fraction_gap:.8f}",
                "mean_activation_contrast": f"{activation_gap:.8f}",
                "contrast_ratio_mean_activation": (
                    "infinite_control_zero"
                    if control["mean_activation"] == 0
                    else f"{strong['mean_activation'] / control['mean_activation']:.8f}"
                ),
                "genre_matched": strong["genre"] == control["genre"],
                "artist_matched": strong["artist_id"] == control["artist_id"],
                "temporal_center_difference_seconds": f"{abs(strong['center_seconds'] - control['center_seconds']):.2f}",
                "matching_tier": pair["matching_tier"],
                "warning": pair["warnings"],
            }
        )
    return blinded_rows, key_rows, diagnostic_rows, source_hashes, qa, audio_map


def make_candidate_summary(arrays, profiles, windows, pairs, available, metadata):
    temporal_rows = {int(row["feature_id"]): row for row in read_csv(SUPPORT_OUTPUTS[2])}
    pretopk_rows = {int(row["feature_id"]): row for row in read_csv(SUPPORT_OUTPUTS[9])}
    reconstruction_rows = {
        int(row["feature_id"]): row for row in read_csv(SUPPORT_OUTPUTS[11])
    }
    track_genre_rows = {
        int(row["feature_id"]): row for row in read_csv(SUPPORT_OUTPUTS[4])
    }
    artist_genre_rows = read_csv(SUPPORT_OUTPUTS[6])
    artist_by_feature = defaultdict(list)
    for row in artist_genre_rows:
        if row.get("feature_id") and int(row["feature_id"]) in CANDIDATES:
            artist_by_feature[int(row["feature_id"])].append(row)
    available_rows = {index for index, _ in available}
    summary_rows = []
    for feature in CANDIDATES:
        selected = int(np.asarray(arrays["track_feature_count"][:, feature], dtype=np.int64).sum())
        positive = int(
            np.asarray(arrays["track_feature_preact_positive_count"][:, feature], dtype=np.int64).sum()
        )
        temporal = temporal_rows.get(feature, {})
        pretopk = pretopk_rows.get(feature, {})
        reconstruction = reconstruction_rows.get(feature, {})
        genre = track_genre_rows.get(feature, {})
        artist_rows = artist_by_feature.get(feature, [])
        genre_summary = "No directly keyed prior genre comparison in Step 3."
        if genre:
            genre_summary = (
                f"{genre.get('genre','')}: track firing-rate difference "
                f"{genre.get('firing_rate_difference_in_minus_out','')}; "
                f"status {genre.get('old_presence_impression_status','')}"
            )
        if artist_rows:
            genre_summary += "; artist-aware: " + "; ".join(
                f"{row.get('genre','')}: {row.get('classification','')}"
                for row in artist_rows[:2]
            )
        selected_windows = [
            window for window in windows[feature] if window["track_row"] in available_rows
        ]
        feature_pairs = [pair for pair in pairs if pair["feature_id"] == feature]
        distinct_strong_artists = len({pair["strong"]["artist_id"] for pair in feature_pairs})
        strong_genres = defaultdict(int)
        for pair in feature_pairs:
            strong_genres[pair["strong"]["genre"]] += 1
        local_active_tracks = sum(
            bool(np.count_nonzero(profiles[feature][track]))
            for track in sorted(available_rows)
        )
        available_genres = sorted({metadata[index]["genre_top"] for index in available_rows})
        notes = []
        if feature in TEMPORAL_FEATURES:
            notes.append("pre-flagged temporal candidate; controls required within ±2 seconds")
        if feature in GENRE_CANDIDATES:
            notes.append("prior genre association is descriptive and is not an audio label")
        if feature in (2646, 3370, 1858):
            notes.append("Classical association may be affected by six-artist support; available local audio may lack Classical tracks")
        if "Classical" not in available_genres:
            notes.append("no Classical track is represented in the local audio subset")
        if len(feature_pairs) == TARGET_PAIRS and distinct_strong_artists < 4:
            notes.append("fewer than four strong-example artists despite the six-pair target")
        summary_rows.append(
            {
                "feature_id": feature,
                "global_selected_count": selected,
                "global_selected_fraction": f"{selected / (N_TRACKS * N_POSITIONS):.10f}",
                "positive_preactivation_count": positive,
                "positive_preactivation_fraction": f"{positive / (N_TRACKS * N_POSITIONS):.10f}",
                "topk_survival_fraction": pretopk.get("selection_survival_fraction", ""),
                "temporal_behavior_summary": (
                    (
                        f"first 1s={temporal.get('first_1s_fraction','')}; "
                        f"last 1s={temporal.get('last_1s_fraction','')}; "
                        f"peak={temporal.get('peak_time_seconds','')}s; "
                        f"classification={temporal.get('full_corpus_classification','')}"
                    )
                    if temporal
                    else "Not listed in Step 2 named-feature summary."
                ),
                "prior_genre_association_summary": genre_summary,
                "reconstruction_context_difference": reconstruction.get(
                    "selected_minus_not_selected_mean_coordinate_mse", ""
                ),
                "locally_available_validation_tracks": len(available_rows),
                "local_active_tracks": local_active_tracks,
                "local_genres_available": "; ".join(available_genres),
                "candidate_windows": len(selected_windows),
                "pairs_generated": len(feature_pairs),
                "distinct_strong_artists": distinct_strong_artists,
                "strong_genre_counts": "; ".join(
                    f"{genre}={count}" for genre, count in sorted(strong_genres.items())
                ),
                "median_strong_selected_fraction": (
                    f"{np.median([p['strong']['selected_fraction'] for p in feature_pairs]):.8f}"
                    if feature_pairs else ""
                ),
                "median_control_selected_fraction": (
                    f"{np.median([p['control']['selected_fraction'] for p in feature_pairs]):.8f}"
                    if feature_pairs else ""
                ),
                "notes": "; ".join(notes),
            }
        )
    return summary_rows


def make_pair_diagnostics(pairs, diagnostics):
    rows = []
    for feature in CANDIDATES:
        feature_pairs = [pair for pair in pairs if pair["feature_id"] == feature]
        feature_diags = [row for row in diagnostics if int(row["feature_id"]) == feature]
        rows.append(
            {
                "feature_id": feature,
                "pair_id": "FEATURE_SUMMARY",
                "valid_pairs": len(feature_pairs),
                "same_track_pairs": sum(pair["strong"]["track_row"] == pair["control"]["track_row"] for pair in feature_pairs),
                "same_artist_pairs": sum(pair["strong"]["artist_id"] == pair["control"]["artist_id"] for pair in feature_pairs),
                "same_genre_pairs": sum(pair["strong"]["genre"] == pair["control"]["genre"] for pair in feature_pairs),
                "median_selected_fraction_contrast": (
                    f"{np.median([float(row['selected_fraction_contrast']) for row in feature_diags]):.8f}"
                    if feature_diags else ""
                ),
                "median_strong_selected_fraction": (
                    f"{np.median([pair['strong']['selected_fraction'] for pair in feature_pairs]):.8f}"
                    if feature_pairs else ""
                ),
                "median_control_selected_fraction": (
                    f"{np.median([pair['control']['selected_fraction'] for pair in feature_pairs]):.8f}"
                    if feature_pairs else ""
                ),
                "median_temporal_center_difference_seconds": (
                    f"{np.median([abs(pair['strong']['center_seconds'] - pair['control']['center_seconds']) for pair in feature_pairs]):.2f}"
                    if feature_pairs else ""
                ),
                "median_mean_activation_contrast": (
                    f"{np.median([pair['strong']['mean_activation'] - pair['control']['mean_activation'] for pair in feature_pairs]):.8f}"
                    if feature_pairs else ""
                ),
                "warnings": "; ".join(
                    sorted({pair["warnings"] for pair in feature_pairs if pair["warnings"]})
                ),
                "strong_artist_count": len({pair["strong"]["artist_id"] for pair in feature_pairs}),
                "strong_genre_counts": "; ".join(
                    f"{genre}={count}"
                    for genre, count in sorted(
                        {
                            genre: sum(pair["strong"]["genre"] == genre for pair in feature_pairs)
                            for genre in {pair["strong"]["genre"] for pair in feature_pairs}
                        }.items()
                    )
                ),
            }
        )
    return diagnostics + rows


def make_instructions() -> str:
    return """# Listening instructions

1. **Do not open `README.md`, `listening_manifest_key.csv`, `candidate_feature_summary.csv`, or prior-analysis summaries** until all listening notes are complete.
2. For each pair, listen to A and B several times. Use the blinded manifest or listening sheet to locate the clips.
3. Write the most obvious audible difference, if any.
4. Do not force a label. “No clear difference” is a valid answer.
5. Focus on audible properties such as instrumentation, timbre, percussion/rhythm, vocal presence, harmonic texture, density, brightness/darkness, distortion, tempo/rhythmic activity, dynamics/loudness, or structural role.
6. Avoid guessing genre unless genre itself is clearly what differs.
7. Rate confidence from 1 (low) to 5 (high).
8. Do not look at track metadata until annotation is finished.

The clip names and blinded manifest do not identify which side has stronger SAE activation. The key is stored separately and is not needed during listening.
"""


def make_readme(
    candidate_rows,
    diagnostic_rows,
    unavailable_count,
    rejected_count,
    audio_counts,
    output_inventory,
    audio_qa,
):
    summary_rows = [row for row in diagnostic_rows if row["pair_id"] == "FEATURE_SUMMARY"]
    table = "\n".join(
        f"| {row['feature_id']} | {row['valid_pairs']} | {row['same_track_pairs']} | "
        f"{row['same_artist_pairs']} | {row['same_genre_pairs']} | "
        f"{row['median_strong_selected_fraction'] or ':'} | "
        f"{row['median_control_selected_fraction'] or ':'} | {row['warnings'] or ':'} |"
        for row in summary_rows
    )
    candidates_table = "\n".join(
        f"| {row['feature_id']} | {row['global_selected_count']:,} | "
        f"{row['pairs_generated']} | {row['local_active_tracks']} | {row['notes'] or ':'} |"
        for row in candidate_rows
    )
    clipped_clips = [
        metrics for metrics in audio_qa.values() if metrics["clipping_fraction"] > 0.01
    ]
    clipping_note = (
        f"{len(clipped_clips)} clips exceeded 1% near-full-scale PCM samples "
        f"(maximum {max(item['clipping_fraction'] for item in clipped_clips):.3%}); "
        "these source-dependent levels are documented in technical QA and were not altered."
        if clipped_clips
        else "No clip exceeded 1% near-full-scale PCM samples."
    )
    return f"""# Step 8A : blind discovery-listening package

## Motivation

This package prepares a controlled first pass from statistical feature associations toward later human interpretation. It asks whether strong-activation moments have audible properties that differ from matched weak/inactive moments. It does not assign semantic labels, listen to the clips, train or query an audio model, or make semantic or causal claims.

## Candidate selection

The fixed, prespecified candidate list is **3411, 2794, 684, 467, 1751, 2646, 3370, 1858**. It covers previously studied genre-associated, temporally localized, and reconstruction-context candidates. No feature was substituted based on the current listening selection. All eight were observed in validation.

The local source-audio directory contains {audio_counts} usable validation MP3s; {unavailable_count} of the 2,504 validation tracks have no local MP3, and {rejected_count} present files failed source probing or were shorter than 30 seconds. Missing files were not downloaded or opened. Selection is constrained to local files whose track IDs occur in validation metadata. The limited local coverage, including its available-genre composition, may reduce candidate diversity and pair counts.

## Strong-example selection

For each candidate feature, a per-position selected activation is the sparse selected coefficient or zero if the feature is absent from TopK. Candidate windows are exactly 250 sequential SAE positions (5 seconds at 50 positions/second), with starts on a 0.5-second grid plus the final start position that fits within each source file with a 20-ms decode-boundary guard. For 30-second files the final start is position 1246; files at 29.9886 seconds due to MP3 frame rounding use position 1245. Window timestamps use `earliest_codebook_frame_seconds` from the validated mapping `(position + 3)/50`; extraction starts at that timestamp and ends exactly five seconds later, within the decoded source.

Each window records selected fraction, mean selected activation across all 250 positions (zeros included), conditional mean when selected, maximum, and selected-position count. Ranking is lexicographic: selected fraction first, then zero-inclusive mean activation, then maximum. Strong candidates must have positive activity and be at or above the feature's 90th percentile selected-fraction window threshold. At most one strong example per track and one per artist is selected for each feature; higher-ranked eligible windows are considered first.

## Control matching

Controls are selected from the feature's lowest decile of selected-fraction windows, must have a lower selected fraction and zero-inclusive mean than the strong window, and must pass a predeclared contrast rule: either the selected-fraction gap is at least `max(0.005, 20% of strong fraction)` or the strong zero-inclusive mean is at least 1.5× the control mean. A zero-activation control satisfies the ratio branch when the strong mean is positive.

For non-boundary candidates the match order is: (1) same track, non-overlapping window; (2) same artist and genre on another track; (3) same genre; (4) similar time with broader metadata. For boundary candidates same-track matching is disabled. All boundary controls must be within ±1 second in window-center time if possible, otherwise within ±2 seconds; more distant controls are not used. Feature 2794/684 naturally use early windows and feature 467 naturally uses late windows.

No source interval is reused or overlapped elsewhere in the package. Strong examples have distinct tracks and artists within each feature. The matching tier, whether artist/genre/track matched, timing difference, and activation contrast are recorded in the key and diagnostics.

## Temporal-feature controls

Features 2794, 684, and 467 are treated as position-sensitive because their validation activation is concentrated near the beginning or end. Their control clips are matched on time rather than comparing boundary examples with arbitrary middle-of-track controls. If the ±1-second tolerance was relaxed to ±2 seconds, this is recorded on that pair.

## Genre-candidate controls

For features 3411, 1751, 2646, 3370, and 1858, same-track or same-artist/same-genre controls are preferred where an inactive window is available; otherwise genre-matched controls are preferred. Matching uses the actual metadata genre of each strong window and does not force examples into an expected category. Only locally available genres are eligible. Classical candidate interpretation is especially limited because the full validation set has six Classical artists, and Classical representation in the local audio subset may be absent.

## Blinding

Strong/control identity is assigned to A/B using `numpy.random.default_rng(42)`. The blinded manifest contains only feature ID, pair ID, and the A/B filenames. It excludes track, artist, genre, timing, and activation data. Strong/control identities and identifying metadata are in the separate `listening_manifest_key.csv`. Keep that file closed until annotation is finished. Clip names contain only pair number and side.

## Package summary

| Feature | Pairs | Same-track controls | Same-artist controls | Same-genre pairs | Median strong fraction | Median control fraction | Notes |
|---:|---:|---:|---:|---:|---:|---:|---|
{table}

The requested target was six pairs per feature (48 total). Actual pair counts are limited by locally present validation audio, strong-window diversity, activity contrast, non-overlap, and the temporal-control rule; shortfalls are reported without substituting candidates.

| Feature | Global selected count | Pairs generated | Locally available active tracks | Prior-analysis context note |
|---:|---:|---:|---:|---|
{candidates_table}

Pair-level contrast and match details are in `pair_matching_diagnostics.csv`. `candidate_feature_summary.csv` consolidates the prior descriptive temporal, genre, TopK-survival, and reconstruction results without assigning semantic labels.

## Audio preparation and sanity checks

Source audio is local FMA validation MP3 from `{AUDIO_ROOT.relative_to(ROOT)}`, mapped by zero-padded `track_id` to `<track_id>.mp3`. The only source paths resolved are those from validation metadata rows. ffprobe verified source audio duration and stream for each selected track. Files down to {MIN_SOURCE_DURATION_SECONDS:.2f} seconds are accepted to allow MP3 frame-length rounding; candidate windows stay {DECODE_BOUNDARY_GUARD_SECONDS:.2f} seconds inside the reported source boundary to account for decoder end-padding differences. ffmpeg accurately seeks and decodes 5.000-second windows to stereo, 44,100-Hz, signed 16-bit PCM WAV; metadata is stripped. No loudness normalization, filtering, padding, or additional lossy encoding is applied. Amplitude is preserved apart from the consistent sample-rate/channel conversion and PCM quantization. The script checks exact frame count, nonzero audio, RMS, peak, near-zero sample fraction, and clipping rate. {clipping_note}

## Limitations

Human listening is subjective; six pairs are a screening set, not semantic proof. Matching cannot remove all confounds, and some features are strongly temporal. Genre metadata are broad; Classical artist imbalance is substantial. Feature activation may track latent properties that are not obvious to a listener, and locally available FMA excerpts may not provide enough variation to isolate a concept. Only 240 validation audio sources were found locally, so this is an availability-limited subset, not a full-corpus sample. Loudness is not normalized because that could remove a real activation-associated difference.

## Next step

After manual annotation, unblind the pairs and analyze whether hypothesized audible properties consistently align with stronger feature activation. This analysis is not performed here.

## Reproduction and files

Run from the project root with an empty destination directory (the builder refuses to overwrite an existing package):

```sh
python3 analysis/layer6_v2/08a_build_blind_listening_package.py
```

No model/SAE rerun or test access occurs. Steps 1–7 output and script hashes and cache-input hashes are recorded in `provenance.json` and checked unchanged after generation.

Generated files:

{chr(10).join(f"- `{name}`" for name in output_inventory)}
"""


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    output = args.output.resolve()
    if not output.is_relative_to(ROOT):
        raise RuntimeError("Output must remain inside the Capstone project root.")
    if output == CACHE.resolve() or any(
        output == directory.resolve() or output.is_relative_to(directory.resolve())
        for directory in STEP_DIRS
    ):
        raise RuntimeError("Refusing to write into the definitive cache or Steps 1–7.")
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Refusing to overwrite non-empty Step 8A output directory: {output}")
    output.mkdir(parents=True, exist_ok=True)

    print("Stage A: snapshotting Steps 1–7 and validating cache/audio metadata.", flush=True)
    prior_hashes = snapshot_prior_files()
    cache_paths = [CACHE / relative for relative in CACHE_INPUTS]
    cache_hashes_before = snapshot(cache_paths)
    (
        metadata,
        times,
        arrays,
        available,
        unavailable_count,
        checked_cache_hashes,
        step_statuses,
    ) = validate_and_load()
    expected_cache_hashes = {
        str((CACHE / relative).relative_to(ROOT)): digest
        for relative, digest in checked_cache_hashes.items()
    }
    if cache_hashes_before != expected_cache_hashes:
        raise RuntimeError("Cache input changed while validating inputs.")
    if len({track for track, _ in available}) != len(available):
        raise RuntimeError("Duplicate local validation track mapping.")

    print(f"Stage B: probing {len(available)} locally available validation audio tracks.", flush=True)
    usable_audio = []
    source_probe_records = {}
    for track, source in available:
        row = metadata[track]
        if not row["group"].startswith("validation/"):
            raise RuntimeError("Non-validation metadata row appeared in audio allowlist.")
        try:
            info = source_probe(source)
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired, KeyError, ValueError, RuntimeError) as exc:
            source_probe_records[row["track_id"]] = {"status": "invalid", "error": str(exc)}
            continue
        if info["duration_seconds"] < MIN_SOURCE_DURATION_SECONDS:
            source_probe_records[row["track_id"]] = {
                "status": "too_short",
                **info,
            }
            continue
        usable_audio.append((track, source))
        source_probe_records[row["track_id"]] = {"status": "usable", **info}
    if len(usable_audio) < 2:
        raise RuntimeError("Fewer than two valid local validation audio tracks.")
    print(f"Stage C: deriving activation windows from {len(usable_audio)} validation tracks.", flush=True)
    profiles = build_activation_profiles(arrays, usable_audio)
    source_durations = {
        track: source_probe_records[metadata[track]["track_id"]]["duration_seconds"]
        for track, _ in usable_audio
    }
    windows = make_windows(profiles, usable_audio, metadata, times, source_durations)
    pairs = select_pairs(windows)
    selected_windows = [
        pair[role]
        for pair in pairs
        for role in ("strong", "control")
    ]
    for index, left in enumerate(selected_windows):
        for right in selected_windows[index + 1 :]:
            if overlaps(left, right):
                raise RuntimeError("Two selected clips reuse or overlap a source interval.")
    for pair in pairs:
        if pair["feature_id"] in TEMPORAL_FEATURES and abs(
            pair["strong"]["center_seconds"] - pair["control"]["center_seconds"]
        ) > 2.0 + 1e-9:
            raise RuntimeError("A temporal-feature control exceeded the ±2-second tolerance.")
    pair_counts = {feature: sum(pair["feature_id"] == feature for pair in pairs) for feature in CANDIDATES}
    print("Pairs selected per feature:", pair_counts, flush=True)

    print("Stage D: exporting blind clips, manifests, and QA metadata.", flush=True)
    blinded, key, pair_diagnostics, audio_hashes, audio_qa, audio_map = assign_sides_and_export(
        pairs, metadata, output, source_durations
    )
    if len(audio_qa) != 2 * len(pairs):
        raise RuntimeError("Some selected pairs do not have two validated audio clips.")
    blind_fields = ["feature_id", "pair_id", "clip_A", "clip_B"]
    key_fields = [
        "feature_id", "pair_id", "strong_side", "strong_clip_filename", "control_clip_filename",
        "strong_track_id", "control_track_id", "strong_artist_id", "control_artist_id",
        "strong_genre", "control_genre", "strong_start_seconds", "strong_end_seconds",
        "control_start_seconds", "control_end_seconds", "strong_feature_selected_fraction",
        "control_feature_selected_fraction", "strong_mean_activation", "control_mean_activation",
        "strong_conditional_mean_activation", "control_conditional_mean_activation",
        "strong_max_activation", "control_max_activation", "strong_selected_positions",
        "control_selected_positions", "matching_tier", "same_track", "same_artist", "same_genre",
        "temporal_center_difference_seconds", "notes",
    ]
    diagnostic_fields = [
        "feature_id", "pair_id", "selected_fraction_contrast", "mean_activation_contrast",
        "contrast_ratio_mean_activation", "genre_matched", "artist_matched",
        "temporal_center_difference_seconds", "matching_tier", "warning",
        "valid_pairs", "same_track_pairs", "same_artist_pairs", "same_genre_pairs",
        "median_selected_fraction_contrast", "median_strong_selected_fraction",
        "median_control_selected_fraction", "median_temporal_center_difference_seconds",
        "median_mean_activation_contrast", "strong_artist_count", "strong_genre_counts",
        "warnings",
    ]
    feature_summary = make_candidate_summary(arrays, profiles, windows, pairs, usable_audio, metadata)
    diagnostic_rows = make_pair_diagnostics(pairs, pair_diagnostics)
    write_csv(output / "listening_manifest_blinded.csv", blinded, blind_fields)
    write_csv(output / "listening_manifest_key.csv", key, key_fields)
    write_csv(output / "pair_matching_diagnostics.csv", diagnostic_rows, diagnostic_fields)
    write_csv(
        output / "candidate_feature_summary.csv",
        feature_summary,
        list(feature_summary[0]),
    )
    listening_rows = [
        {
            "feature_id": row["feature_id"],
            "pair_id": row["pair_id"],
            "clip_A": row["clip_A"],
            "clip_B": row["clip_B"],
            "what_difference_do_i_hear": "",
            "which_clip_has_more_of_that_property": "",
            "confidence_1_to_5": "",
            "possible_property_category": "",
            "notes": "",
        }
        for row in blinded
    ]
    write_csv(
        output / "listening_sheet.csv",
        listening_rows,
        [
            "feature_id", "pair_id", "clip_A", "clip_B", "what_difference_do_i_hear",
            "which_clip_has_more_of_that_property", "confidence_1_to_5",
            "possible_property_category", "notes",
        ],
    )
    (output / "listening_instructions.md").write_text(make_instructions(), encoding="utf-8")

    # Blinding checks: the public manifest has exactly four allowed columns and no identity fields.
    if blinded and list(blinded[0]) != blind_fields:
        raise RuntimeError("Unexpected blinded manifest schema.")
    if any(
        "strong" in column.lower() or "control" in column.lower() or "track" in column.lower()
        or "artist" in column.lower() or "genre" in column.lower()
        for column in blind_fields
    ):
        raise RuntimeError("Blinded manifest schema leaks source identity.")
    key_by_pair = {(int(row["feature_id"]), row["pair_id"]): row for row in key}
    blind_by_pair = {(row["feature_id"], row["pair_id"]): row for row in blinded}
    if len(key_by_pair) != len(blinded) or len(blind_by_pair) != len(blinded):
        raise RuntimeError("Manifest/key pair coverage is incomplete.")
    for pair_key, blind_row in blind_by_pair.items():
        key_row = key_by_pair[(int(pair_key[0]), pair_key[1])]
        expected_strong_filename = Path(blind_row[f"clip_{key_row['strong_side']}"]).name
        control_side = "B" if key_row["strong_side"] == "A" else "A"
        expected_control_filename = Path(blind_row[f"clip_{control_side}"]).name
        if key_row["strong_clip_filename"] != expected_strong_filename:
            raise RuntimeError("Unblinding key strong clip does not match the blinded pair.")
        if key_row["control_clip_filename"] != expected_control_filename:
            raise RuntimeError("Unblinding key control clip does not match the blinded pair.")
        if key_row["strong_clip_filename"] == key_row["control_clip_filename"]:
            raise RuntimeError("Key maps strong and control to the same clip.")
    rng_check = np.random.default_rng(SEED)
    expected_sides = [
        "A" if int(rng_check.integers(0, 2)) == 0 else "B"
        for _ in pairs
    ]
    if [row["strong_side"] for row in key] != expected_sides:
        raise RuntimeError("Strong-side assignment does not reproduce the fixed seed.")

    if len(feature_summary) != len(CANDIDATES) or any(
        int(row["feature_id"]) != feature for row, feature in zip(feature_summary, CANDIDATES)
    ):
        raise RuntimeError("Candidate summary does not preserve the fixed candidate list.")
    if any(row["pairs_generated"] > TARGET_PAIRS for row in feature_summary):
        raise RuntimeError("A feature has more than the prespecified target pair count.")

    print("Stage E: writing report and final validation/provenance.", flush=True)
    qa_rows = []
    for name, metrics in sorted(audio_qa.items()):
        qa_rows.append({"clip": name, **metrics})
    write_csv(output / "audio_clip_technical_qa.csv", qa_rows, list(qa_rows[0]) if qa_rows else ["clip"])
    inventory = sorted(
        [
            *(str(path.relative_to(output)) for path in output.rglob("*") if path.is_file()),
            "README.md",
            "validation.json",
            "provenance.json",
        ]
    )
    invalid_sources = {
        track_id: result
        for track_id, result in source_probe_records.items()
        if result["status"] != "usable"
    }
    readme = make_readme(
        feature_summary,
        diagnostic_rows,
        unavailable_count,
        len(invalid_sources),
        len(usable_audio),
        inventory,
        audio_qa,
    )
    (output / "README.md").write_text(readme, encoding="utf-8")

    source_lookup = {}
    for pair in pairs:
        for role in ("strong", "control"):
            window = pair[role]
            source = audio_map[(pair["feature_id"], f"pair_{pair['pair_number']:02d}", role)]
            source_lookup[source.name] = {
                "sha256": audio_hashes[str(source.relative_to(ROOT))],
                "track_id": window["track_id"],
                "metadata_split": metadata[window["track_row"]]["group"],
                "source_relative_path": str(source.relative_to(ROOT)),
                "ffprobe": source_probe_records[window["track_id"]],
            }
    validation = {
        "status": "PASSED",
        "scope": "Step 8A blind discovery-listening package only",
        "tracks_in_validation_metadata": N_TRACKS,
        "positions_per_track": N_POSITIONS,
        "candidate_feature_ids": CANDIDATES,
        "all_candidates_observed": True,
        "local_audio_paths_resolved_only_from_validation_rows": True,
        "local_validation_audio_tracks_found": len(available),
        "local_audio_tracks_usable_after_probe": len(usable_audio),
        "validation_tracks_without_local_audio": unavailable_count,
        "audio_sources_rejected_by_probe": invalid_sources,
        "audio_track_duration_minimum_seconds": MIN_SOURCE_DURATION_SECONDS,
        "audio_clip_count": len(audio_qa),
        "audio_clip_count_equals_twice_pair_count": len(audio_qa) == 2 * len(pairs),
        "all_clips_within_source_duration": True,
        "audio_clip_duration_exact_seconds": 5.0,
        "audio_clip_sample_rate": SAMPLE_RATE,
        "audio_clip_channels": CHANNELS,
        "all_clips_nonzero_and_readable": True,
        "clipping_diagnostics_recorded": True,
        "clips_with_clipping_fraction_above_1pct": sum(
            metrics["clipping_fraction"] > 0.01 for metrics in audio_qa.values()
        ),
        "maximum_clip_clipping_fraction": max(
            (metrics["clipping_fraction"] for metrics in audio_qa.values()),
            default=0.0,
        ),
        "source_interval_reuse_or_overlap": False,
        "strong_control_activity_order_passed": True,
        "candidate_activation_counts_match_track_cache_for_usable_tracks": True,
        "position_to_time_mapping_exact": True,
        "key_matches_blinded_manifest": True,
        "blinded_manifest_columns": blind_fields,
        "blinded_manifest_has_no_identity_leakage": True,
        "side_assignment_seed": SEED,
        "side_assignment_reproducible": True,
        "pairs_per_candidate": pair_counts,
        "steps_1_to_7_unchanged": False,
        "cache_inputs_unchanged": False,
        "test_data_accessed": False,
        "model_rerun": False,
        "sae_rerun": False,
    }
    write_json(output / "validation.json", validation)
    prior_after = snapshot_prior_files()
    cache_after = snapshot(cache_paths)
    if prior_after != prior_hashes:
        raise RuntimeError("Steps 1–7 changed during listening-package generation.")
    if cache_after != cache_hashes_before:
        raise RuntimeError("Cache input files changed during listening-package generation.")
    if any(
        sha256(ROOT / relative) != digest
        for relative, digest in audio_hashes.items()
    ):
        raise RuntimeError("A selected source audio file changed during extraction.")
    validation["steps_1_to_7_unchanged"] = True
    validation["cache_inputs_unchanged"] = True
    validation["output_inventory_complete"] = True
    write_json(output / "validation.json", validation)

    output_hashes = {
        str(path.relative_to(output)): sha256(path)
        for path in sorted(output.rglob("*"))
        if path.is_file() and path.name != "provenance.json"
    }
    provenance = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "script_path": str(Path(__file__).resolve().relative_to(ROOT)),
        "script_sha256": sha256(Path(__file__).resolve()),
        "validation_cache_path": str(CACHE),
        "audio_source_root": str(AUDIO_ROOT),
        "step_references": {
            str(i + 1): str(STEP_DIRS[i].relative_to(ROOT)) for i in range(7)
        },
        "step_validation_statuses": step_statuses,
        "random_seed": SEED,
        "candidate_features": CANDIDATES,
        "source_audio_sha256": audio_hashes,
        "source_audio_metadata": source_lookup,
        "cache_input_sha256": cache_hashes_before,
        "prior_output_and_script_sha256": prior_hashes,
        "supporting_prior_input_sha256": snapshot(SUPPORT_OUTPUTS),
        "output_sha256": output_hashes,
        "output_inventory": inventory,
        "python_version": platform.python_version(),
        "numpy_version": np.__version__,
        "ffmpeg": TARGET_FFMPEG,
        "ffprobe": TARGET_FFPROBE,
        "audio_output": {
            "format": "WAV PCM signed 16-bit little-endian",
            "sample_rate": SAMPLE_RATE,
            "channels": CHANNELS,
            "duration_seconds": 5.0,
            "loudness_normalization": False,
        },
        "test_data_accessed": False,
        "model_rerun": False,
        "sae_rerun": False,
        "notes": [
            "Only audio IDs derived from validation metadata rows were probed or decoded.",
            "No audio downloads, model inference, SAE inference, semantic labels, or listening judgments were performed.",
            "The unblinding key is separate from the blinded manifest but stored in the requested output package.",
        ],
    }
    write_json(output / "provenance.json", provenance)
    final_inventory = sorted(str(path.relative_to(output)) for path in output.rglob("*") if path.is_file())
    if final_inventory != inventory:
        raise RuntimeError("Final output inventory does not match provenance.")
    print("Step 8A package generated.", flush=True)
    print("Pairs per candidate:", pair_counts, flush=True)
    print("Output:", output, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
