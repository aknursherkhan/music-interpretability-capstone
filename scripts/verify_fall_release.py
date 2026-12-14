#!/usr/bin/env python3
"""Check historical and current publication receipts and scientific table identities."""
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
from urllib.parse import unquote

ROOT = Path(__file__).resolve().parents[1]
FALL = ROOT / "experiments/fall_2026_release"
IMPORT = "966cd1316e7491c6d68664171fda25942685cb34"
CANONICAL = {
    "01_representation/feature_selection_survival(1).csv":
        "results/layer6_v2/06_pretopk_competition/feature_selection_survival.csv",
    "01_representation/layer22_config.json": "results/layer22/layer22_config.json",
    "01_representation/layer22_vs_layer6_config_diff(3).json":
        "results/layer22/layer22_vs_layer6_config_diff.json",
}
REVISED_IMPORT_FILES = {
    "07_cross_cultural/preparation/kazakh_music_prep_v1/README.md",
    "08_integrated_results/README.md",
    "08_integrated_results/build_fall_quantitative_packet.py",
}
TEXT = {".md", ".py", ".ipynb", ".json", ".csv", ".txt", ".yaml", ".yml", ".sh", ".toml"}
CONFIDENTIAL = re.compile(
    r"/Users/[A-Za-z0-9._-]+/|https?://(?:app\.)?notion\.(?:com|so)/"
)
SECRET = re.compile(
    r"(?:gh[pousr]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{40,}|"
    r"hf_[A-Za-z0-9]{30,}|AKIA[A-Z0-9]{16}|"
    r"-----BEGIN (?:OPENSSH |RSA |EC )?PRIVATE KEY-----|"
    r"[?&]sig=[A-Za-z0-9%/+]{15,}|AIza[A-Za-z0-9_-]{35})"
)


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT)


def rows(path):
    with path.open(newline="", encoding="utf-8-sig") as file:
        return list(csv.DictReader(file))


def read(path):
    return json.loads(path.read_text())


def sha(data):
    return hashlib.sha256(data).hexdigest()


def compile_cell(code, name):
    """Compile Python cells, allowing line magics and shell lines in legacy notebooks."""
    try:
        compile(code, name, "exec")
    except SyntaxError:
        parts = code.splitlines()
        if parts and parts[0].lstrip().startswith("%%"):
            if parts[0].strip().split()[0] in {"%%bash", "%%sh", "%%writefile"}:
                return
            parts[0] = ""
        code = "\n".join(re.sub(r"^(\s*)[%!].*$", r"\1pass", line) for line in parts)
        compile(code, name, "exec")


def public_tree(check):
    paths = [ROOT / p for p in git("ls-files", "-z").decode().split("\0") if p]
    counts = Counter()
    for path in paths:
        check(path.is_file(), f"tracked file missing: {path.relative_to(ROOT)}")
        if not path.is_file():
            continue
        name = path.relative_to(ROOT).as_posix()
        check(path.suffix.lower() not in {".wav", ".mp3", ".flac", ".safetensors", ".pt", ".npy",
                                         ".npz", ".zip", ".docx", ".pptx"}, f"restricted artifact: {name}")
        if path.suffix not in TEXT:
            continue
        text = path.read_text(encoding="utf-8-sig")
        check(not SECRET.search(text), f"credential-pattern candidate: {name}")
        check(not CONFIDENTIAL.search(text), f"private path or URL: {name}")
        if path.suffix == ".py":
            counts["python"] += 1
            compile(text, name, "exec")
        elif path.suffix == ".ipynb":
            counts["notebooks"] += 1
            notebook = json.loads(text)
            check(notebook.get("nbformat") == 4 and isinstance(notebook.get("cells"), list), f"notebook schema: {name}")
            for i, cell in enumerate(notebook["cells"]):
                if cell["cell_type"] == "code":
                    check(not cell.get("outputs"), f"notebook outputs: {name} cell {i}")
                    compile_cell("".join(cell["source"]), f"{name}, cell {i}")
        elif path.suffix == ".json":
            json.loads(text)
        elif path.suffix == ".md":
            for match in re.finditer(r"\]\((<[^>]+>|(?:[^()\s]|\([^)]*\))+)\)", text):
                target = match[1].strip("<>")
                if re.match(r"https?://|mailto:|#", target):
                    continue
                counts["relative_links"] += 1
                local = (path.parent / unquote(target.split("#", 1)[0])).resolve()
                check(local.is_relative_to(ROOT) and local.exists(), f"broken local link: {name} -> {target}")
    return dict(counts)


def scientific_checks(check):
    prevalence = rows(FALL / "01_representation/prevalence_8192_features.csv")
    layers = Counter(row["layer"] for row in prevalence)
    check(layers == {"6": 4096, "22": 4096}, "prevalence dictionary sizes")
    check(Counter(row["layer"] for row in prevalence if int(row["full_30s_active_tracks"])) ==
          {"6": 362, "22": 432}, "validation-selected features")
    check(not any(.01 <= float(row["full_30s_prevalence"]) <= .25 for row in prevalence),
          "full-clip prevalence filter")
    l22 = rows(ROOT / "results/layer22/competition/feature_status.csv")
    check(len(l22) == 4096 and sum(int(row["selected_events"]) > 0 for row in l22) == 432,
          "L22 pre-TopK source reconciliation")
    evidence = rows(FALL / "02_discovery/coded_feature_assessment.csv")
    check(len(evidence) == 21 and sum(int(r["human_annotated_clip_slots"]) for r in evidence) == 130 and
          Counter(r["evidence_agreement"] for r in evidence) ==
          {"unresolved": 19, "shared_high_direction": 1, "discordant_with_high_hypothesis": 1},
          "human and MOSS assessment counts")
    reuse = rows(FALL / "02_discovery/track_reuse_sensitivity.csv")
    check([(r["matches"], r["median_within_match_difference"]) for r in reuse] ==
          [("19", "-0.027300"), ("12", "-0.005985")], "post hoc track-reuse sensitivity")

    steering = rows(FALL / "05_steering/results/recordings.csv")
    check(len(steering) == len({(r["block"], r["direction"]) for r in steering}) == 144,
          "unique steering block and direction cells")
    check(Counter(r["kind"] for r in steering if r["flags"]) == {"purposive": 19, "matched_random": 6},
          "steering quality flags")
    activation = rows(FALL / "05_steering/results/all_activation_effects.csv")
    target = [r for r in activation if r["direction"] == r["target"]
              and r["kind"] in {"purposive", "matched_random"}]
    check(len(target) == 192 and all(float(r["target_post_delta"]) > 0 and
                                     float(r["target_rank_abs"]) == 1 for r in target),
          "own latent post-hook response")

    clap = FALL / "06_clap/corrected_analysis"
    quality = {(r["block"], r["direction"]): r["flags"] for r in steering}
    scores = rows(clap / "all_text_scores.csv")
    index = rows(clap / "recording_index.csv")
    check(len(index) == len({r["clip_id"] for r in index}) == 150 and len(scores) == 15000,
          "CLAP recordings and scores")
    check(all(r["flags"] == ("" if r["direction"] == "baseline" else quality.get((r["block"], r["direction"])))
              for r in [*index, *scores]), "corrected CLAP flags agree with the source run")
    inventory = read(FALL / "07_cross_cultural/inventory_summary/inventory_receipt.json")
    proposal = read(FALL / "07_cross_cultural/inventory_summary/pilot_v1_2_summary.json")
    check(inventory["metadata_rows"] == 1500 and inventory["eligibility_counts"]["eligible_for_review"] == 1399
          and inventory["audio_downloaded"] == proposal["audio_acquired"] == 0
          and sorted(proposal["candidate_counts"].values()) == [12] * 5, "metadata-only Kazakh preparation")


def main():
    failures = []

    def check(condition, label):
        if not condition:
            failures.append(label)

    import_rows = rows(FALL / "FILE_MANIFEST.csv")
    check(len(import_rows) == 128, "historical import manifest count")
    for record in import_rows:
        name = record["destination"]
        if name in CANONICAL:
            data = (ROOT / CANONICAL[name]).read_bytes()
        elif name in REVISED_IMPORT_FILES:
            data = git("show", f"{IMPORT}:{FALL.relative_to(ROOT).as_posix()}/{name}")
        else:
            data = (FALL / name).read_bytes()
        check(len(data) == int(record["bytes"]) and sha(data) == record["sha256"], f"import identity: {name}")
    current = read(ROOT / "docs/fall_publication_manifest.json")
    for name, expected in current["files"].items():
        check(sha((ROOT / name).read_bytes()) == expected, f"current identity: {name}")
    counts = public_tree(check)
    scientific_checks(check)
    print(json.dumps(dict(status="FAIL" if failures else "PASS", import_payloads=len(import_rows),
                          current_hashes=len(current["files"]), **counts, failures=failures), indent=2))
    return bool(failures)


if __name__ == "__main__":
    sys.exit(main())
