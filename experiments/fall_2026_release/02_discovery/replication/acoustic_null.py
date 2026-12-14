"""Sample genre/time-matched acoustic references from discovery-only audio."""
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess

import numpy as np

from shared import (
    DIAG, GROUPS, METRICS, MP3, RETRO, band, comparison_scopes, csv_rows, describe,
    plan, read, resident, save, save_csv, sha, source_pair_rows, start_pos,
)

from acoustic_descriptors import decode_discovery, measurements


def decode_track(path):
    p = subprocess.run(
        ["ffmpeg", "-v", "error", "-xerror", "-threads", "1", "-i", str(path),
         "-t", "30.1", "-ac", "1", "-ar", "32000", "-f", "f32le", "-"],
        capture_output=True,
    )
    return p.stdout if p.returncode == 0 else None


def slice_measures(audio, start):
    if audio is None:
        return {"audio_qc": "full_decode_failed"}
    begin = round(float(start) * 32000) * 4
    return measurements(audio[begin:begin + 5 * 32000 * 4])


def is_close(a, b):
    return a["audio_qc"] == "measured" and all(
        np.isclose(float(a[k]), float(b[k]), atol=1e-10, rtol=1e-10) for k in METRICS)


def measure_grid(pool, times, workers, observed):
    # Verify an optimized read against every historical slot before using it.
    # No audio or descriptor is imported from outside the frozen discovery pool.
    historical_hashes = read(DIAG / "discovery_acoustic_sources.json")
    by_track = {r["track_id"]: r for r in pool}
    old = defaultdict(list)
    for r in observed:
        assert r["track_id"] in by_track
        old[r["track_id"]].append(r)

    def try_track(row):
        track, genre = row["track_id"], row["genre_top"]
        path = MP3 / f"{int(track):06d}.mp3"
        requested = sorted(times[genre], key=float)
        if not resident(path):
            return track, {"file_status": "absent_or_nonresident"}, {
                start: {"audio_qc": "absent_or_nonresident"} for start in requested}, 0, len(old[track])
        h = sha(path)
        assert h == historical_hashes.get(str(path), h)
        audio = decode_track(path)
        data = {t: slice_measures(audio, t) for t in requested}
        passed = sum(is_close(data[f'{float(r["start_s"]):.2f}'], r) for r in old[track])
        return track, {"path": str(path), "sha256": h, "file_status": "resident"}, data, passed, len(old[track])

    with ThreadPoolExecutor(max_workers=workers) as executor:
        reads = list(executor.map(try_track, pool))
    sources = {tid: meta for tid, meta, _, _, _ in reads}
    passed, total = sum(r[-2] for r in reads), sum(r[-1] for r in reads)
    assert total == 160
    print(f"Fast decode reproduced {passed}/{total} historical slots.", flush=True)
    if passed == total:
        data = {(tid, start): item for tid, _, windows, _, _ in reads for start, item in windows.items()}
        return data, sources, {"historical_slots_checked": total, "fast_decode_matches": passed,
                               "strategy": "verified full-track decoding and slicing"}

    # The original path is also validated before computing the null sample.
    def exact(key):
        track, start = key
        path = MP3 / f"{int(track):06d}.mp3"
        return key, (decode_discovery(path, float(start)) if resident(path)
                     else {"audio_qc": "absent_or_nonresident"})

    keys = [(r["track_id"], start) for r in pool for start in sorted(times[r["genre_top"]], key=float)]
    with ThreadPoolExecutor(max_workers=workers) as executor:
        data = dict(executor.map(exact, keys))
    exact_passed = sum(is_close(data[r["track_id"], f'{float(r["start_s"]):.2f}'], r) for r in observed)
    if exact_passed != total:
        raise ValueError(f"Exact decode reproduces only {exact_passed}/{total} historical slots")
    return data, sources, {"historical_slots_checked": total, "fast_decode_matches": passed,
                           "exact_decode_matches": exact_passed, "strategy": "original per-window FFmpeg path"}


def draw_features(templates, tracks, grid, count, attempts, seed):
    rng = np.random.default_rng(seed)
    codes = sorted(templates)
    metadata = {r["track_id"]: r for r in tracks}
    results = np.full((count, len(codes), len(METRICS)), np.nan)
    signs = np.full_like(results, np.nan)
    assignments = []
    failures = Counter()
    options = {}
    for code in codes:
        options[code] = [
            [r["track_id"] for r in tracks if r["genre_top"] == genre
             and grid[r["track_id"], start]["audio_qc"] == "measured"]
            for genre, start in templates[code]
        ]
    for rep in range(count):
        for i, code in enumerate(codes):
            options_for_code = options[code]
            row = dict(draw=rep + 1, feature=code)
            if not all(options_for_code):
                assignments.append(dict(row, status="empty_slot", attempts=0))
                failures["empty_slot"] += 1
                continue
            for trial in range(1, attempts + 1):
                selected = [opts[rng.integers(len(opts))] for opts in options_for_code]
                if len({metadata[tid]["artist_id"] for tid in selected}) == 4:
                    break
                failures["tuples_rejected_for_artist_reuse"] += 1
            else:
                assignments.append(dict(row, status="artist_attempt_limit", attempts=attempts))
                failures["artist_attempt_limit"] += 1
                continue
            slots = [grid[track, start] for track, (_, start) in zip(selected, templates[code], strict=True)]
            contrasts = np.array([[slots[a][k] - slots[b][k] for k in METRICS] for a, b in ((0, 1), (2, 3))])
            results[rep, i] = np.mean(abs(contrasts), axis=0)
            signs[rep, i] = (contrasts[0] * contrasts[1] > 0)
            assignments.append(dict(row, status="matched", attempts=trial,
                                    pair1_pseudo_high_track=selected[0], pair1_pseudo_low_track=selected[1],
                                    pair2_pseudo_high_track=selected[2], pair2_pseudo_low_track=selected[3]))
    return codes, results, signs, assignments, failures, options


def comparison(codes, magnitudes, consistency, pair_rows):
    data = csv_rows(RETRO / "acoustic_feature_contrasts.csv")
    observed = {(r["feature_code"], r["descriptor"]): r for r in data}
    groups = {r["feature_code"]: r["group"] for r in pair_rows}
    matches = {r["feature_code"]: r["matched_purposive_code"] for r in pair_rows if r["group"] == GROUPS[1]}
    scope, temporal = comparison_scopes(pair_rows)
    by_code = {c: i for i, c in enumerate(codes)}
    summaries, replicates = [], []

    def reference_row(name, scope_name, metric, in_units, measure, obs, values, n_features):
        clean = values[np.isfinite(values)]
        row = dict(scope=scope_name, population=name, descriptor=metric, unit=in_units,
                   statistic=measure, n_features=n_features, observed=obs,
                   lower_quantile=.025, upper_quantile=.975,
                   empirical_fraction_at_or_below_observed=float(np.mean(clean <= obs)) if clean.size else None,
                   **describe(values, (.025, .975)))
        summaries.append(row)
        for i, v in enumerate(values, 1):
            if np.isfinite(v):
                replicates.append(dict(scope=scope_name, population=name, descriptor=metric,
                                       statistic=measure, draw=i, value=float(v)))

    def is_consistent(row):
        return row["direction"] in ("both_positive", "both_negative")

    def complete(data, indices, j, reducer):
        arr = data[:, indices, j]
        good = np.isfinite(arr).all(axis=1)
        out = np.full(len(data), np.nan)
        out[good] = reducer(arr[good], axis=1)
        return out

    for scope_name, subset in scope.items():
        if scope_name == "historical_references":
            continue
        p = sorted(c for c in subset if groups[c] == GROUPS[0])
        q = sorted(c for c in subset if groups[c] == GROUPS[1])
        linked_q = [c for c in q if matches[c] in subset]
        for j, (metric, unit) in enumerate(METRICS.items()):
            for name, members in zip(GROUPS, (p, q), strict=True):
                if not members:
                    continue
                idxs = [by_code[c] for c in members]
                om = np.median([float(observed[c, metric]["mean_absolute_difference"]) for c in members])
                co = sum(is_consistent(observed[c, metric]) for c in members)
                reference_row(name, scope_name, metric, unit, "median_magnitude", float(om),
                              complete(magnitudes, idxs, j, np.median), len(members))
                reference_row(name, scope_name, metric, "features", "consistent_count", co,
                              complete(consistency, idxs, j, np.sum), len(members))
            if linked_q:
                ix_q = [by_code[c] for c in linked_q]
                ix_p = [by_code[matches[c]] for c in linked_q]
                vector = magnitudes[:, ix_p, j] - magnitudes[:, ix_q, j]
                dif = np.median([float(observed[matches[c], metric]["mean_absolute_difference"]) -
                                 float(observed[c, metric]["mean_absolute_difference"]) for c in linked_q])
                dcon = sum(int(is_consistent(observed[matches[c], metric])) -
                           int(is_consistent(observed[c, metric])) for c in linked_q)
                reference_row("purposive_minus_random", scope_name, metric, unit,
                              "median_matched_magnitude_difference", float(dif), np.median(vector, axis=1),
                              len(linked_q))
                reference_row("purposive_minus_random", scope_name, metric, "features",
                              "matched_consistency_count_difference", dcon,
                              np.sum(consistency[:, ix_p, j] - consistency[:, ix_q, j], axis=1), len(linked_q))
    feature_rows = []
    for i, code in enumerate(codes):
        for j, (metric, unit) in enumerate(METRICS.items()):
            actual = observed[code, metric]
            vals = magnitudes[:, i, j]
            signs = consistency[:, i, j]
            om = float(actual["mean_absolute_difference"])
            clean = vals[np.isfinite(vals)]
            valid = signs[np.isfinite(signs)]
            feature_rows.append(dict(
                feature=code, group=groups[code], descriptor=metric, unit=unit,
                observed_magnitude=om, observed_consistency=int(is_consistent(actual)),
                fraction_null_magnitude_at_or_below_observed=float(np.mean(clean <= om)) if clean.size else None,
                null_consistency_fraction=float(valid.mean()) if valid.size else None,
                **describe(vals, (.025, .975)),
            ))
    save_csv("acoustic_null_group_summary.csv", summaries)
    save_csv("acoustic_null_group_draws.csv", replicates)
    save_csv("acoustic_null_feature_summary.csv", feature_rows)
    return scope, temporal


def reuse_by_draw(assignments, templates, groups, pool, observed):
    artists = {r["track_id"]: r["artist_id"] for r in pool}
    observed_keys = {(r["track_id"], f'{float(r["start_s"]):.2f}') for r in observed}
    grouped = defaultdict(list)
    for row in assignments:
        if row["status"] == "matched":
            tid = [row[f"pair{p}_pseudo_{s}_track"] for p in (1, 2) for s in ("high", "low")]
            starts = [start for _, start in templates[row["feature"]]]
            slots = list(zip(tid, starts, strict=True))
            group = groups[row["feature"]]
            grouped[row["draw"], group].extend(slots)
            if group in GROUPS:
                grouped[row["draw"], "pooled_comparison"].extend(slots)
    output = []
    for (draw, name), slots in sorted(grouped.items()):
        output.append(dict(draw=draw, group=name, clip_slots=len(slots),
                           unique_track_time_windows=len(set(slots)), unique_tracks=len({t for t, _ in slots}),
                           unique_artists=len({artists[t] for t, _ in slots}),
                           observed_window_slots=sum(w in observed_keys for w in slots)))
    save_csv("acoustic_null_reuse_by_draw.csv", output)


def main():
    params = plan()["acoustic"]
    pairs = source_pair_rows()
    observed = csv_rows(DIAG / "discovery_acoustics.csv")
    pool = sorted(csv_rows(DIAG / "discovery_audio_pool.csv"), key=lambda r: int(r["track_id"]))
    assert len({r["track_id"] for r in pool}) == len(pool)
    templates = defaultdict(list)
    times = defaultdict(set)
    for r in sorted(pairs, key=lambda x: (x["feature_code"], int(x["pair"]))):
        starts = [f'{float(r[f"{side}_start_s"]):.2f}' for side in ("high", "low")]
        a, b = map(start_pos, starts)
        assert abs(a - b) <= 25 and band(a) == band(b)
        assert all(0 <= p <= 1245 for p in (a, b))
        templates[r["feature_code"]].extend((r["genre"], start) for start in starts)
        times[r["genre"]].update(starts)
    assert len(templates) == 40 and all(len(values) == 4 for values in templates.values())
    grid, sources, decode = measure_grid(pool, times, params["workers"], observed)
    codes, magnitude, direction, assigned, failures, options = draw_features(
        templates, pool, grid, params["replicates_per_template"], params["max_attempts_per_feature_draw"], params["seed"])
    write_grid = [dict(track_id=tid, start_s=start, **result) for (tid, start), result in grid.items()]
    save_csv("acoustic_null_window_descriptors.csv", write_grid)
    save_csv("acoustic_null_assignments.csv", assigned)
    groups = {r["feature_code"]: r["group"] for r in pairs}
    scope, temporal = comparison(codes, magnitude, direction, pairs)
    reuse_by_draw(assigned, templates, groups, pool, observed)
    save("acoustic_null_provenance.json", {
        "decode": decode, "pool_tracks": len(pool), "window_grid_rows": len(grid),
        "grid_audio_qc": dict(Counter(r["audio_qc"] for r in grid.values())),
        "assignment_status": dict(Counter(r["status"] for r in assigned)),
        "failures": dict(failures), "sources": sources, "temporal_routes": sorted(temporal),
        "scopes": {name: sorted(values) for name, values in scope.items()},
        "templates": {code: [{"genre": g, "start_s": t, "eligible_tracks": len(opts)}
                             for (g, t), opts in zip(templates[code], options[code], strict=True)]
                      for code in codes},
        "descriptor_source_sha256": sha(Path(__file__).with_name("acoustic_descriptors.py")),
    })
    print("Acoustic null complete.", flush=True)


if __name__ == "__main__":
    main()
