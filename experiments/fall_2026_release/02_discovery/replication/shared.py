"""Inputs and descriptive helpers for the frozen December 11 checks."""
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess

import numpy as np

REPO = Path(__file__).resolve().parents[4]
RUN = Path(os.environ["CAPSTONE_DISCOVERY_RUN"])
OUT = RUN / "sanity"
DIAG = Path(os.environ["CAPSTONE_DISCOVERY_INPUTS"])
RETRO = RUN / "assessment"
MP3 = DIAG / "audio"
PLAN_HASH = "d83aaf391dc96873950ac942d88fe940098676eb06d3778653c98599f11d4571"
GROUPS = ("purposive", "matched_random")
REF = "historical_random_reference"
METRICS = {
    "rms_dbfs": "dB", "crest_db": "dB", "centroid_hz": "Hz", "bandwidth_95_hz": "Hz",
    "spectral_flatness": "ratio", "peak": "linear amplitude",
    "energy_above_8khz_fraction": "fraction", "clipping_fraction": "fraction",
}
PRIMARY = tuple(METRICS)[:5]
TITLES = {
    "rms_dbfs": "RMS level", "crest_db": "Crest factor", "centroid_hz": "Spectral centroid",
    "bandwidth_95_hz": "95% energy bandwidth", "spectral_flatness": "Spectral flatness",
}


def resident(path):
    try:
        info = path.stat()
    except FileNotFoundError:
        return False
    return path.is_file() and info.st_blocks > 0 and not getattr(info, "st_flags", 0) & 0x40000000


def require(path):
    if not resident(path):
        raise FileNotFoundError(f"Missing resident bytes: {path}")
    return path


def sha(path):
    with require(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(require(path).read_text())


def csv_rows(path):
    with require(path).open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def save(name, value):
    (OUT / name).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def save_csv(name, rows):
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with (OUT / name).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def start_pos(seconds):
    return round(50 * float(seconds)) - 3


def band(position):
    return "early" if position < 100 else "interior" if position <= 1100 else "late"


def plan():
    os.umask(0o077)
    assert OUT.stat().st_mode & 0o077 == 0
    subprocess.run(["git", "check-ignore", "-q", str(OUT / "REPORT.md")], cwd=REPO, check=True)
    assert not subprocess.check_output(["git", "ls-files", str(OUT)], cwd=REPO).strip()
    assert sha(OUT / "PLAN.json") == PLAN_HASH
    return read(OUT / "PLAN.json")


def source_pair_rows():
    data = csv_rows(RETRO / "acoustic_pair_contrasts.csv")
    rows = [r for r in data if r["descriptor"] == "rms_dbfs"]
    assert len(rows) == 80
    assert len({(r["feature_code"], r["pair"]) for r in rows}) == 80
    return rows


def comparison_scopes(pairs):
    assessments = csv_rows(RETRO / "feature_assessment.csv")
    temporal = {r["feature"] for r in assessments if "temporal" in r["selection_route"]}
    assert len(temporal) == 5
    by_feature = {}
    for r in pairs:
        by_feature.setdefault(r["feature_code"], []).append(r)
    paired_codes = {r["feature_code"] for r in pairs if r["group"] in GROUPS}
    interior = {
        c for c in paired_codes if all(band(start_pos(r[f"{side}_start_s"])) == "interior"
                                       for r in by_feature[c] for side in ("high", "low"))}
    return {
        "all": paired_codes,
        "without_temporal_routes": {
            r["feature_code"] for r in pairs
            if r["feature_code"] in paired_codes and r["matched_purposive_code"] not in temporal},
        "interior_templates_only": interior,
        "historical_references": set(by_feature) - paired_codes,
    }, temporal


def describe(values, quantile_levels=(.25, .75)):
    clean = np.asarray(values, dtype=float)
    clean = clean[np.isfinite(clean)]
    if not clean.size:
        return dict(n=0, median=None, q_lo=None, q_hi=None, minimum=None, maximum=None)
    low, high = map(float, np.quantile(clean, quantile_levels))
    return dict(n=int(clean.size), median=float(np.median(clean)), q_lo=low, q_hi=high,
                minimum=float(clean.min()), maximum=float(clean.max()))
