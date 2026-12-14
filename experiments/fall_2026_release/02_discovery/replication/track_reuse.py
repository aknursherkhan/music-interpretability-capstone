"""Reproduce the post hoc removal of complete affected matches from replay tables."""
import argparse
import csv
from pathlib import Path
import statistics


def rows(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("assessment", type=Path)
    parser.add_argument("--track", type=int, required=True)
    args = parser.parse_args()
    affected = {
        row["feature_code"]
        for row in rows(args.assessment / "acoustic_pair_contrasts.csv")
        if row["group"] == "matched_random"
        and args.track in {int(row["high_track_id"]), int(row["low_track_id"])}
    }
    matched = [
        row for row in rows(args.assessment / "acoustic_matched_differences.csv")
        if row["descriptor"] == "spectral_flatness"
    ]
    assert len(matched) == len({row["random_code"] for row in matched}) == 19
    print("sample,matches,purposive_median,matched_random_median,median_within_match_difference")
    for label, sample in (
        ("all", matched),
        ("post_hoc", [row for row in matched if row["random_code"] not in affected]),
    ):
        stats = [
            statistics.median(float(row[key]) for row in sample)
            for key in ("purposive_magnitude", "random_magnitude", "matched_difference")
        ]
        print(f"{label},{len(sample)}," + ",".join(f"{value:.6f}" for value in stats))


if __name__ == "__main__":
    main()
