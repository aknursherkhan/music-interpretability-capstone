"""Reapply the archived lexical rubric under joint within-pair swaps."""
from collections import Counter, defaultdict
from itertools import product

import numpy as np

from shared import DIAG, RETRO, csv_rows, describe, plan, read, save, save_csv

from assessment import agreement, source_counts

CATEGORIES = ("shared_high_direction", "discordant_with_high_hypothesis", "unresolved",
              "shared_low_direction_subset", "opposing_sources_subset")


def pairs_from_slots(slots):
    pair_rows = defaultdict(dict)
    for r in slots:
        key = r["feature_code"], int(r["pair"])
        assert r["strength"] not in pair_rows[key]
        pair_rows[key][r["strength"]] = r
    assert len(pair_rows) == 84 and all(set(pair) == {"high", "low"} for pair in pair_rows.values())
    return dict(sorted(pair_rows.items(), key=lambda item: (item[0][1], item[0][0])))


def keys(pair, cols):
    return {(field, r[field]) for r in pair.values() for field in cols if r[field]}


def reuse_components(pairs, cols):
    parent = list(range(len(pairs)))

    def find(i):
        while parent[i] != i:
            i = parent[i]
        return i

    seen = {}
    for i, pair in enumerate(pairs.values()):
        for identity in sorted(keys(pair, cols)):
            if identity in seen:
                parent[find(i)] = find(seen[identity])
            else:
                seen[identity] = i
    roots = [find(i) for i in range(len(pairs))]
    root_to_index = {root: idx for idx, root in enumerate(dict.fromkeys(roots))}
    return np.array([root_to_index[root] for root in roots])


def nonreused(pairs):
    occupied = set()
    chosen = {}
    for key, pair in pairs.items():
        ids = keys(pair, ("pcm_sha256", "track_id", "artist_id"))
        if ids.isdisjoint(occupied):
            chosen[key] = pair
            occupied |= ids
    return chosen


def direction(all_swaps, pairs, indices, term, source):
    """Return +1 or -1 for a rate contrast, 0 for a tie, and 2 for missing."""
    hit_key = source + "_terms"
    sides = []
    for s in ("high", "low"):
        avail, hits = [], []
        for pair in pairs:
            r = pair[s]
            measured = (bool(r["human_clip_notes"]) if source == "human"
                        else r["caption_parse_quality"]["parsed"])
            avail.append(int(measured))
            hits.append(int(measured and r[hit_key][term]))
        sides.append((np.array(avail), np.array(hits)))
    hi_avail, hi_hits = sides[0]
    lo_avail, lo_hits = sides[1]
    swap = all_swaps[:, indices]
    n_hi = hi_avail.sum() + swap @ (lo_avail - hi_avail)
    n_lo = lo_avail.sum() + swap @ (hi_avail - lo_avail)
    h_hi = hi_hits.sum() + swap @ (lo_hits - hi_hits)
    h_lo = lo_hits.sum() + swap @ (hi_hits - lo_hits)
    sign = np.sign(h_hi * n_lo - h_lo * n_hi)
    return np.where((n_hi > 0) & (n_lo > 0), sign, 2)


def categories(human, moss):
    high = (human == 1) & (moss == 1)
    reversed = (human == -1) & (moss == -1)
    opposing = ((human == 1) & (moss == -1)) | ((human == -1) & (moss == 1))
    return dict(zip(CATEGORIES, (high, reversed | opposing, ~(high | reversed | opposing),
                                 reversed, opposing), strict=True))


def rubrics(all_swaps, pairs, term, checked_codes):
    idx = {key: i for i, key in enumerate(pairs)}
    grouped = defaultdict(list)
    for key, pair in pairs.items():
        grouped[key[0]].append((idx[key], pair))
    by_feature = []
    for feature, marker in term:
        rows = grouped[feature]
        if marker is not None and rows:
            indices, source_pairs = zip(*rows, strict=True)
            human = direction(all_swaps, source_pairs, list(indices), marker, "human")
            moss = direction(all_swaps, source_pairs, list(indices), marker, "caption")
            result = categories(human, moss)
            if feature in checked_codes:
                # Row zero contains the original assignment. Match the frozen implementation.
                slots = [r for pair in source_pairs for r in pair.values()]
                expected = agreement(source_counts(slots, marker, "human"),
                                     source_counts(slots, marker, "caption"))
                assert result[expected][0]
        else:
            absent = np.full(len(all_swaps), 2)
            result = categories(absent, absent)
        by_feature.append((feature, marker, len(rows), result))
    return by_feature


def main():
    params = plan()["permutation"]
    rng = np.random.default_rng(params["seed"])
    pairs = pairs_from_slots(read(DIAG / "human_moss_clip_join.json"))
    markers = read(RETRO / "evidence_plan.json")["features"]
    saved_assessment = {r["feature"]: r for r in csv_rows(RETRO / "feature_assessment.csv")}
    terms = {
        "primary": [(code, r["primary"]) for code, r in sorted(markers.items())],
        "secondary": [(code, term) for code, r in sorted(markers.items()) for term in r["secondary"]],
    }
    main_pairs = {key: pair for key, pair in pairs.items() if pair["high"]["role"] == "main"}
    assert len(main_pairs) == 63
    subsets = {"all_four_pairs": pairs, "main_three_pairs": main_pairs}
    summary, hist, by_term, blocks = [], [], [], []
    modes = [
        ("independent_pairs", ()),
        ("shared_pcm_or_track_blocks", ("pcm_sha256", "track_id")),
        ("shared_pcm_track_or_artist_blocks", ("pcm_sha256", "track_id", "artist_id")),
    ]
    for view, rows in subsets.items():
        specifications = [(name, rows, cols) for name, cols in modes]
        if view == "main_three_pairs":
            specifications.append(("nonreused_main_pairs", nonreused(rows), ()))
        for mode, cohort, cols in specifications:
            component = reuse_components(cohort, cols)
            k = int(component.max()) + 1
            sizes = np.bincount(component)
            exact = k <= params["exact_max_components"]
            random = (np.array(list(product((0, 1), repeat=k)), dtype=np.int8) if exact
                      else rng.integers(0, 2, (params["monte_carlo_draws"], k), dtype=np.int8))
            flips = np.vstack([np.zeros((1, len(cohort)), dtype=np.int8), random[:, component]])
            for (feature, pair), idx in zip(cohort, component, strict=True):
                blocks.append(dict(view=view, mode=mode, feature=feature, pair=pair,
                                   block_id=int(idx) + 1, block_size=int(sizes[idx])))
            for marker_class, registered in terms.items():
                series = rubrics(flips, cohort, registered, saved_assessment)
                if marker_class == "primary" and mode != "nonreused_main_pairs":
                    field = "evidence_agreement" if view == "all_four_pairs" else "main_pair_agreement"
                    for feat, _, _, result in series:
                        expected = saved_assessment[feat][field] or "unresolved"
                        assert result[expected][0], (feat, view, expected)
                for category in CATEGORIES:
                    cts = np.sum([r[3][category] for r in series], axis=0)
                    d = cts[1:]
                    summary.append(dict(
                        view=view, mode=mode, marker_class=marker_class, outcome=category,
                        pairs=len(cohort), components=k, largest_component=int(sizes.max()),
                        count_units=len(series), units_with_pairs_and_marker=sum(bool(r[1]) and r[2] > 0 for r in series),
                        sampling="exact" if exact else "monte_carlo",
                        observed=int(cts[0]), fraction_null_at_or_below_observed=float(np.mean(d <= cts[0])),
                        **describe(d, (.025, .975)),
                    ))
                    for count, frequency in sorted(Counter(d.tolist()).items()):
                        hist.append(dict(view=view, mode=mode, marker_class=marker_class, outcome=category,
                                         count=count, frequency=frequency, draws=len(d)))
                for feature, marker, available, result in series:
                    by_term.append(dict(
                        view=view, mode=mode, marker_class=marker_class, feature=feature, term=marker,
                        pairs=available, observed=next(cat for cat in CATEGORIES[:3] if result[cat][0]),
                        **{f"fraction_{cat}": float(result[cat][1:].mean()) for cat in CATEGORIES},
                    ))
    save_csv("lexical_permutation_summary.csv", summary)
    save_csv("lexical_permutation_histograms.csv", hist)
    save_csv("lexical_permutation_feature_markers.csv", by_term)
    save_csv("lexical_pair_dependence_blocks.csv", blocks)
    save("lexical_permutation_accounting.json", {
        "seed": params["seed"], "primary_outcome_units": len(terms["primary"]),
        "primary_units_with_marker": sum(bool(r[1]) for r in terms["primary"]),
        "secondary_outcome_units": len(terms["secondary"]), "original_pairs": len(pairs),
        "main_pairs": len(main_pairs), "nonreused_main_pairs": len(nonreused(main_pairs)),
        "historical_scope": "W and X are included in the original 21-feature rubric, with their rows explicit.",
        "interpretation": "Reversed-high agreement and opposing sources are subdivisions of the conflicting outcome.",
    })


if __name__ == "__main__":
    main()
