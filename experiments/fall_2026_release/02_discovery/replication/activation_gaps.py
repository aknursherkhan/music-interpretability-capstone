"""Compare existing firing-rate contrasts with zero audio or model operations."""
from collections import defaultdict
from statistics import mean

from shared import GROUPS, REF, describe, plan, save_csv, source_pair_rows


def main():
    plan()
    pairs, slots = [], defaultdict(list)
    for r in source_pair_rows():
        hi, lo = (int(r[f"{side}_selected_positions"]) for side in ("high", "low"))
        assert 0 <= lo < hi <= 250
        out = dict(feature=r["feature_code"], matched_purposive=r["matched_purposive_code"],
                   layer=r["layer"], group=r["group"], pair=int(r["pair"]),
                   high_count=hi, low_count=lo, high_firing_rate=hi / 250, low_firing_rate=lo / 250,
                   gap_pp=(hi - lo) * 100 / 250)
        pairs.append(out)
        slots[out["feature"]].append(out)
    features = []
    for code, rows in sorted(slots.items()):
        assert len(rows) == 2
        a, b = sorted(rows, key=lambda x: x["pair"])
        features.append(dict(feature=code, matched_purposive=a["matched_purposive"], layer=a["layer"],
                             group=a["group"], pair_1_gap_pp=a["gap_pp"], pair_2_gap_pp=b["gap_pp"],
                             mean_gap_pp=mean(r["gap_pp"] for r in rows),
                             mean_high_firing_rate=mean(r["high_firing_rate"] for r in rows),
                             mean_low_firing_rate=mean(r["low_firing_rate"] for r in rows)))
    index = {r["feature"]: r for r in features}
    matches = [
        dict(purposive=r["matched_purposive"], matched_random=r["feature"], layer=r["layer"],
             purposive_gap_pp=index[r["matched_purposive"]]["mean_gap_pp"],
             random_gap_pp=r["mean_gap_pp"],
             purposive_minus_random_gap_pp=round(index[r["matched_purposive"]]["mean_gap_pp"] - r["mean_gap_pp"], 10))
        for r in features if r["group"] == GROUPS[1]
    ]
    assert len(matches) == len({r["purposive"] for r in matches}) == 19
    summary = []
    for scope in ("all", "6", "22"):
        for scale, records, column in (("pair", pairs, "gap_pp"), ("feature", features, "mean_gap_pp")):
            for group in GROUPS:
                data = [r[column] for r in records if r["group"] == group and scope in ("all", r["layer"])]
                summary.append(dict(scope=scope, level=scale, group=group, **describe(data)))
        data = [r["purposive_minus_random_gap_pp"] for r in matches if scope in ("all", r["layer"])]
        summary.append(dict(scope=scope, level="matched_feature_difference", group="purposive_minus_random",
                            **describe(data), purposive_larger=sum(x > 0 for x in data),
                            random_larger=sum(x < 0 for x in data), ties=sum(x == 0 for x in data)))
    save_csv("activation_gap_pairs.csv", pairs)
    save_csv("activation_gap_features.csv", features)
    save_csv("activation_gap_matches.csv", matches)
    save_csv("activation_gap_summary.csv", summary)
    save_csv("activation_gap_historical_references.csv", [r for r in features if r["group"] == REF])


if __name__ == "__main__":
    main()
