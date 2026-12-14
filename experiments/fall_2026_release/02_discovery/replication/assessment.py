"""Reproduce the retrospective tables from saved evidence. No audio or cache reads."""
from collections import Counter, defaultdict
import csv
import hashlib
import json
import math
import os
from pathlib import Path
from statistics import median, quantiles
import subprocess

REPO = Path(__file__).resolve().parents[4]
OUT = Path(os.environ["CAPSTONE_DISCOVERY_RUN"]) / "assessment"
DIAG = Path(os.environ["CAPSTONE_DISCOVERY_INPUTS"])
SOURCES = {
    "evidence": DIAG / "feature_evidence.json",
    "freeze": DIAG / "random_feature_freeze.json",
    "clips": DIAG / "human_moss_clip_join.json",
    "notes": DIAG / "human_original_evidence.json",
    "acoustics": DIAG / "discovery_acoustics.csv",
    "bounds": DIAG / "listening_window_preactivation_bounds.csv",
    "selection": DIAG / "research_shortlist_24.csv",
    "master": DIAG / "master_features_794.csv",
    "l6_survival": REPO / "results/layer6_v2/06_pretopk_competition/feature_selection_survival.csv",
    "l22_survival": REPO / "results/layer22/competition/feature_status.csv",
    "cj_caption_comparison": DIAG / "comparison_full.json",
}
RUBRIC_HASHES = {
    "RUBRIC.md": "57eafad3d62268539ab1a1e13b715bab3045aac4116274a3472483d33bd590a5",
    "evidence_plan.json": "fcd155784d35243a0f695b267c7063723a7582ee0624696559cea29239466a50",
}
METRICS = {
    "rms_dbfs": "dB", "crest_db": "dB", "centroid_hz": "Hz", "bandwidth_95_hz": "Hz",
    "spectral_flatness": "ratio", "peak": "linear amplitude",
    "energy_above_8khz_fraction": "fraction", "clipping_fraction": "fraction",
}
PRIMARY = tuple(METRICS)[:5]
GROUPS = ("purposive", "matched_random")
REF = "historical_random_reference"


def resident(path):
    stat = path.stat()
    if not stat.st_blocks or getattr(stat, "st_flags", 0) & 0x40000000:
        raise FileNotFoundError(f"Missing resident bytes: {path}")
    return path


def digest(path):
    with resident(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(resident(path).read_text())


def read_csv(path):
    with resident(path).open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def write_json(name, data):
    (OUT / name).write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def write_csv(name, data):
    keys = list(dict.fromkeys(k for row in data for k in row))
    with (OUT / name).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=keys)
        writer.writeheader()
        writer.writerows(data)


def fid(row):
    return int(row["layer"]), int(row["feature_id"])


def number(value):
    if value in ("", None):
        return None
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"Nonfinite measurement {value}")
    return result


def avg(values):
    values = list(values)
    return sum(values) / len(values) if values else None


def safe_path():
    subprocess.run(["git", "check-ignore", "-q", str(OUT / "feature_assessment.csv")],
                   cwd=REPO, check=True)
    assert OUT.stat().st_mode & 0o077 == 0
    assert not subprocess.check_output(["git", "ls-files", str(OUT)], cwd=REPO).strip()
    return {name: digest(OUT / name) for name in RUBRIC_HASHES}


def acoustic_tables(features, freeze):
    pair_rows = defaultdict(dict)
    for r in read_csv(SOURCES["acoustics"]):
        if r["purpose"] == "discovery":
            key = r["code"], int(r["pair"])
            assert r["side"] in ("low", "high") and r["side"] not in pair_rows[key]
            pair_rows[key][r["side"]] = r
    assert set(pair_rows) == {(code, i) for code in features for i in (1, 2)}
    by_random = {r["feature_code"]: r["matched_reference"] for r in freeze["draw"]}
    assert set(by_random.values()) == {c for c, f in features.items() if f["group"] == GROUPS[0]}
    assert all(features[c]["layer"] == features[r]["layer"] for r, c in by_random.items())
    pairs, feature_metrics, matched, historic = [], [], [], []
    detail = {}
    for (code, pair), sides in sorted(pair_rows.items()):
        assert set(sides) == {"high", "low"}
        hi, lo = sides["high"], sides["low"]
        assert hi["artist_id"] != lo["artist_id"] and hi["genre"] == lo["genre"]
        assert abs(float(hi["start_s"]) - float(lo["start_s"])) <= .500001
        h_qc, l_qc = hi["audio_qc"], lo["audio_qc"]
        detail[code, pair] = {}
        pair_content = dict(feature_code=code, group=features[code]["group"],
                            matched_purposive_code=by_random.get(code, code if features[code]["group"] == GROUPS[0] else None),
                            layer=features[code]["layer"], feature_id=features[code]["feature_id"],
                            pair=pair, genre=hi["genre"],
                            high_track_id=hi["track_id"], low_track_id=lo["track_id"],
                            high_artist_id=hi["artist_id"], low_artist_id=lo["artist_id"],
                            high_start_s=hi["start_s"], low_start_s=lo["start_s"],
                            high_selected_positions=hi["selected_positions"],
                            low_selected_positions=lo["selected_positions"],
                            high_audio_qc=h_qc, low_audio_qc=l_qc)
        for metric, unit in METRICS.items():
            h = number(hi.get(metric)) if h_qc == "measured" else None
            l = number(lo.get(metric)) if l_qc == "measured" else None
            delta = h - l if h is not None and l is not None else None
            pairs.append(dict(pair_content, descriptor=metric, unit=unit,
                              high_value=h, low_value=l, high_minus_low=delta,
                              absolute_difference=None if delta is None else abs(delta)))
            detail[code, pair][metric] = delta
    for code, f in features.items():
        for metric, unit in METRICS.items():
            a, b = [detail[code, i][metric] for i in (1, 2)]
            if a is None or b is None:
                status = "missing_pair_measurement"
            elif a == 0 or b == 0:
                status = "tie_in_one_or_both"
            elif a > 0 and b > 0:
                status = "both_positive"
            elif a < 0 and b < 0:
                status = "both_negative"
            else:
                status = "opposite_signs"
            feature_metrics.append(dict(
                feature_code=code, group=f["group"], layer=f["layer"], feature_id=f["feature_id"],
                descriptor=metric, unit=unit, pair1_high_minus_low=a, pair2_high_minus_low=b,
                measured_pairs=int(a is not None) + int(b is not None),
                mean_absolute_difference=avg((abs(a), abs(b))) if a is not None and b is not None else None,
                direction=status,
            ))
    index = {(r["feature_code"], r["descriptor"]): r for r in feature_metrics}
    for rand, purp in sorted(by_random.items()):
        for metric, unit in METRICS.items():
            r, p = [index[c, metric] for c in (rand, purp)]
            x, y = p["mean_absolute_difference"], r["mean_absolute_difference"]
            matched.append(dict(
                purposive_code=purp, random_code=rand, layer=p["layer"], descriptor=metric, unit=unit,
                purposive_magnitude=x, random_magnitude=y,
                matched_difference=None if x is None or y is None else x - y,
                purposive_direction=p["direction"], random_direction=r["direction"],
            ))
    summary = []
    for metric, unit in METRICS.items():
        delta = [r["matched_difference"] for r in matched if r["descriptor"] == metric
                 and r["matched_difference"] is not None]
        for group in GROUPS:
            fs = [r for r in feature_metrics if r["group"] == group and r["descriptor"] == metric]
            ds = Counter(r["direction"] for r in fs)
            mags = [r["mean_absolute_difference"] for r in fs if r["mean_absolute_difference"] is not None]
            qs = quantiles(mags, n=4, method="inclusive") if len(mags) > 1 else [None] * 3
            summary.append(dict(
                descriptor=metric, unit=unit, group=group, n_features=len(fs),
                n_with_two_pairs=len(mags), median_mean_abs=median(mags) if mags else None,
                q1_mean_abs=qs[0], q3_mean_abs=qs[2], both_positive=ds["both_positive"],
                both_negative=ds["both_negative"], opposite_signs=ds["opposite_signs"],
                tie_in_one_or_both=ds["tie_in_one_or_both"], missing=ds["missing_pair_measurement"],
                consistent=ds["both_positive"] + ds["both_negative"], matched_n=len(delta),
                median_purposive_minus_random=median(delta) if delta else None,
                matches_purposive_larger=sum(v > 0 for v in delta),
                matches_random_larger=sum(v < 0 for v in delta), matches_tied=sum(v == 0 for v in delta),
            ))
    historic = [r for r in feature_metrics if r["group"] == REF]
    write_csv("acoustic_pair_contrasts.csv", pairs)
    write_csv("acoustic_feature_contrasts.csv", feature_metrics)
    write_csv("acoustic_matched_differences.csv", matched)
    write_csv("acoustic_group_summary.csv", summary)
    write_csv("acoustic_historical_references.csv", historic)
    distinct = {}
    for key in (*GROUPS, REF, "pooled_comparison"):
        slots = [r for (code, _), bundle in pair_rows.items() for r in bundle.values()
                 if features[code]["group"] == key or
                 (key == "pooled_comparison" and features[code]["group"] in GROUPS)]
        distinct[key] = dict(
            clip_slots=len(slots), unique_track_time_windows=len({(r["track_id"], r["start_s"]) for r in slots}),
            unique_tracks=len({r["track_id"] for r in slots}),
            unique_artists=len({r["artist_id"] for r in slots}),
            acoustic_qc=dict(Counter(r["audio_qc"] for r in slots)),
        )
    intersection = {}
    for field in ("track_id", "artist_id"):
        idsets = [{r[field] for (code, _), bundle in pair_rows.items() for r in bundle.values()
                   if features[code]["group"] == group} for group in GROUPS]
        intersection[field] = len(idsets[0] & idsets[1])
    write_json("acoustic_reuse.json", {"groups": distinct, "cross_group_shared_ids": intersection})
    return feature_metrics


def source_counts(slots, term, source):
    notes_key = "human_clip_notes" if source == "human" else "caption_parse_quality"
    term_key = f"{source}_terms"
    out = {}
    for side in ("high", "low"):
        cohort = [r for r in slots if r["strength"] == side]
        available = [r for r in cohort if (bool(r[notes_key]) if source == "human"
                                         else r[notes_key]["parsed"])]
        found = [r["slot"] for r in available if r[term_key][term]]
        out[side] = dict(total=len(cohort), assessable=len(available),
                         hits=len(found), hit_slots=found)
    hi, lo = out["high"], out["low"]
    if hi["assessable"] and lo["assessable"]:
        delta = hi["hits"] * lo["assessable"] - lo["hits"] * hi["assessable"]
        out["direction"] = "high" if delta > 0 else "low" if delta < 0 else "flat"
    else:
        out["direction"] = "missing"
    return out


def compact(evidence, side):
    return f"{evidence[side]['hits']}/{evidence[side]['assessable']}"


def agreement(human, caption):
    direction = human["direction"], caption["direction"]
    if direction == ("high", "high"):
        return "shared_high_direction"
    if direction in (("low", "low"), ("high", "low"), ("low", "high")):
        return "discordant_with_high_hypothesis"
    return "unresolved"


def bound_class(b):
    if b["track_has_no_positive_preactivations"] == "True":
        return "certified_nonpositive"
    if int(b["positive_unselected_window_lower_bound"]) > 0:
        return "certified_positive_loser"
    if b["positive_track_max_below_every_window_cutoff"] == "True":
        return "track_positive_max_below_window_cutoffs"
    if b["evidence_source"] == "post_topk_only_trivial_bounds":
        return "post_topk_only"
    return "window_sign_and_suppression_unresolved"


def assess(features, metrics, plan):
    joined = read(SOURCES["clips"])
    snapshots = read(SOURCES["notes"])["originals"]
    snapshot_by_feature = {
        feature: {k: row[k] for k in ("filename", "saved", "sha256")}
        for row in snapshots for feature in row["feature_scope"]
    }
    authored = {fid(r): r for r in read_csv(SOURCES["selection"])}
    master = {fid(r): r for r in read_csv(SOURCES["master"])}
    survival = {}
    for layer in (6, 22):
        for r in read_csv(SOURCES[f"l{layer}_survival"]):
            fieldnames = (("positive_preactivation_count", "selected_count", "selection_survival_fraction")
                          if layer == 6 else ("positive_events", "selected_events", "positive_event_survival"))
            a, b, c = [r[k] for k in fieldnames]
            if int(a) > 0:
                assert math.isclose(int(b) / int(a), float(c), rel_tol=1e-8)
                survival[layer, int(r["feature_id"])] = (int(a), int(b), float(c))
    bounds = {(r["feature_code"], int(r["pair"]), r["side"]): r for r in read_csv(SOURCES["bounds"])
              if r["scope"] == "original"}
    assert len(bounds) == len(joined) == 168
    cases = read(SOURCES["cj_caption_comparison"])
    case_slots = {r["pair_side"]: r for r in cases["rows"]}
    assess_rows, clip_detail, full = [], [], []
    for code, settings in plan.items():
        f = features[code]
        key = fid(f)
        s = master[key]
        pos, selected, surv = survival[key]
        assert selected == int(f["selected_events"])
        slots = [r for r in joined if r["feature_code"] == code]
        main = [r for r in slots if r["role"] == "main"]
        assert len(slots) == 8 and len(main) == 6 and all(fid(r) == key for r in slots)
        assert len({r["slot"] for r in slots}) == 8
        primary = settings["primary"]
        markers = {}
        for term in ([primary] if primary else []) + settings["secondary"]:
            markers[term] = {}
            for scope, sample in (("all", slots), ("main", main)):
                h = source_counts(sample, term, "human")
                m = source_counts(sample, term, "caption")
                markers[term][scope] = dict(human=h, caption=m, agreement=agreement(h, m))
        matches = markers[primary]["all"] if primary else None
        match = matches["agreement"] if matches else "unresolved"
        category = f["category"]
        if category.startswith("temporal_") or category.endswith("_temporal"):
            status = "structural association with content unresolved"
        elif category == "coactivation":
            status = "coactivation with individual interpretation unresolved"
        elif match == "shared_high_direction":
            status = "provisional component signal"
        elif match == "discordant_with_high_hypothesis":
            status = "mixed component evidence"
        else:
            status = "unresolved"
        rms = f["historical_rms_high_minus_low_db"]
        imbalance = ("high louder" if sum(x >= 3 for x in rms) >= 3 else
                     "low louder" if sum(x <= -3 for x in rms) >= 3 else "screen not met")
        flags = [label for label, field in (("early", "first_1s_fraction"), ("late", "last_1s_fraction"))
                 if float(f[field]) > 2/30]
        low_bounds = Counter()
        prior_candidate = settings.get("archived_caption_candidate")
        finer = [r for r in cases["support"] if r["feature"] == code and
                 r["candidate_id"] == prior_candidate]
        for r in slots:
            b = bounds[code, int(r["pair"]), r["strength"]]
            assert fid(b) == key and int(b["track_id"]) == int(r["track_id"])
            assert int(b["start_position_inclusive"]) == int(r["start_position"])
            assert int(b["selected_positions_in_window"]) == int(r["selected_positions"])
            cls = bound_class(b)
            if r["strength"] == "low":
                low_bounds[cls] += 1
            clip_detail.append({
                **{name: r[name] for name in (
                    "slot", "pair", "side", "strength", "role", "track_id", "artist_id", "genre",
                    "start_seconds", "selected_positions", "mean_activation", "pcm_sha256",
                    "human_clip_status", "human_clip_notes", "human_pair_notes", "human_feature_notes",
                    "caption_id", "caption_raw", "caption_parse_quality")},
                "snapshot": snapshot_by_feature[code], "reveal_timing": "unverified",
                "caption_marker_hits": {m: r["caption_terms"][m] if r["caption_parse_quality"]["parsed"] else None
                                        for m in markers},
                "human_marker_hits": {m: r["human_terms"][m] if r["human_clip_notes"] else None for m in markers},
                "archived_caption_candidates_supported": case_slots[r["slot"]]["frozen_candidates_supported"]
                    if r["slot"] in case_slots else None,
                "preactivation_class": cls, "preactivation_bounds": b,
            })
        authored_reason = authored[key]["selection_reason"]
        source = snapshot_by_feature[code]
        row = dict(
            feature=code, layer=key[0], feature_id=key[1], group=f["group"],
            selection_route=category, selection_reason=authored_reason,
            track_prevalence=float(f["track_prevalence"]), firing_rate=float(f["firing_rate"]),
            historical_window_count_q10=f["global_q10_count"], historical_window_count_q90=f["global_q90_count"],
            validation_positive_events=pos, validation_selected_events=selected, selection_survival=surv,
            best_artist_genre=f["best_genre"], artist_difference=f["best_artist_difference"],
            artist_ci_lower=s["best_ci_lower"], artist_ci_upper=s["best_ci_upper"],
            historical_high_genres=" / ".join(sorted({r["genre"] for r in slots if r["strength"] == "high"})),
            first_1s_fraction=f["first_1s_fraction"], last_1s_fraction=f["last_1s_fraction"],
            interior_jump_abs=f["interior_jump_abs"],
            position_flag=", ".join(flags), coactivation_partner=f["top_coactivation_partner"],
            coactivation_lift=f["top_coactivation_lift"], coactivation_overlap=f["top_coactivation_overlap"],
            human_proposed_observation="\n".join(f["human_proposed_label"]) or None,
            human_annotated_clip_slots=sum(bool(r["human_clip_notes"]) for r in slots),
            snapshot=source["filename"], snapshot_saved=source["saved"], reveal_timing="unverified",
            primary_marker=primary, human_high_hits=None, human_low_hits=None,
            moss_high_hits=None, moss_low_hits=None,
            moss_low_marker_slots=None, evidence_agreement=match, main_pair_agreement=None,
            moss_parseable_high=sum(r["strength"] == "high" and r["caption_parse_quality"]["parsed"] for r in slots),
            moss_parseable_low=sum(r["strength"] == "low" and r["caption_parse_quality"]["parsed"] for r in slots),
            old_high_minus_low_rms_db=", ".join(f"{x:.2f}" for x in rms), level_imbalance=imbalance,
            low_certified_nonpositive=low_bounds["certified_nonpositive"],
            low_certified_positive_loser=low_bounds["certified_positive_loser"],
            low_max_below_cutoffs=low_bounds["track_positive_max_below_window_cutoffs"],
            low_post_topk_only=low_bounds["post_topk_only"],
            low_remaining_unresolved=low_bounds["window_sign_and_suppression_unresolved"],
            candidate_hypothesis=f["candidate_hypothesis"], competing_explanations=f["competing_explanations"],
            counterexample=f["counterexample"], confounds=f["confounds"], provisional_status=status,
        )
        if matches:
            row.update(human_high_hits=compact(matches["human"], "high"),
                       human_low_hits=compact(matches["human"], "low"),
                       moss_high_hits=compact(matches["caption"], "high"),
                       moss_low_hits=compact(matches["caption"], "low"),
                       moss_low_marker_slots=" / ".join(matches["caption"]["low"]["hit_slots"]),
                       main_pair_agreement=markers[primary]["main"]["agreement"])
        assert sum(low_bounds.values()) == 4
        assess_rows.append(row)
        full.append(dict(row, human_feature_notes=slots[0]["human_feature_notes"],
                         vocabulary_evidence=markers, archived_cj_caption_rules=finer,
                         archived_discovery_partner_discordance=[
                             item for item in f["discordant_coactivation"] if item["pool"] == "discovery"],
                         newer_discovery_acoustic_evidence=[r for r in metrics if r["feature_code"] == code],
                         counterexample_slots=[r["slot"] for r in slots if r["strength"] == "low"
                                               and primary and r["caption_parse_quality"]["parsed"]
                                               and r["caption_terms"][primary]],
                         archived_predicted_discriminating_contrast=f["predicted_discriminating_contrast"],
                         clip_slots=[r["slot"] for r in slots]))
    assert len(clip_detail) == 168 and len(assess_rows) == 21
    write_csv("feature_assessment.csv", assess_rows)
    write_json("feature_evidence_detail.json", full)
    write_json("original_clip_evidence.json", clip_detail)
    write_json("assessment_summary.json", {
        "features": len(assess_rows), "clip_slots": len(clip_detail),
        "evidence_agreement": dict(Counter(r["evidence_agreement"] for r in assess_rows)),
        "provisional_status": dict(Counter(r["provisional_status"] for r in assess_rows)),
        "recurrent_original_level_imbalance": [r["feature"] for r in assess_rows if r["level_imbalance"] != "screen not met"],
        "layer_validation_survival_ranges": {str(l): [
            min(r["selection_survival"] for r in assess_rows if r["layer"] == l),
            max(r["selection_survival"] for r in assess_rows if r["layer"] == l)] for l in (6, 22)},
        "low_preactivation_classes": dict(Counter(r["preactivation_class"] for r in clip_detail if r["strength"] == "low")),
    })


def main():
    assert safe_path() == RUBRIC_HASHES
    features = {r["feature_code"]: r for r in read(SOURCES["evidence"])}
    assert Counter(f["group"] for f in features.values()) == {GROUPS[0]: 19, GROUPS[1]: 19, REF: 2}
    freeze = read(SOURCES["freeze"])
    plan = read(OUT / "evidence_plan.json")["features"]
    assert set(plan) == {c for c, f in features.items() if f["group"] != GROUPS[1]}
    metrics = acoustic_tables(features, freeze)
    assess(features, metrics, plan)


if __name__ == "__main__":
    os.umask(0o077)
    main()
