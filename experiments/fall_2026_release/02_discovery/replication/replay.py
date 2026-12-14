"""Reproduce the observed discovery and sensitivity summaries from authorized inputs."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

CODE = Path(__file__).resolve().parent
REPO = CODE.parents[3]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    inputs, output = args.inputs.resolve(), args.output.resolve()
    receipt = json.loads((CODE / "input_receipt.json").read_text())
    for name, expected in receipt["input_sha256"].items():
        path = inputs / name
        info = path.stat()
        if not path.is_file() or not info.st_blocks or getattr(info, "st_flags", 0) & 0x40000000:
            raise ValueError(f"Authorized input must be resident: {name}")
        with path.open("rb") as stream:
            observed = hashlib.file_digest(stream, "sha256").hexdigest()
        if observed != expected:
            raise ValueError(f"Authorized input digest mismatch: {name}")
    if not output.is_relative_to(REPO) or subprocess.run(
        ["git", "-C", str(REPO), "check-ignore", "-q", str(output / "probe.csv")],
        check=False).returncode:
        raise ValueError("Use a new Git-ignored output directory in this checkout.")
    os.umask(0o077)
    output.mkdir()
    assessment, sanity = output / "assessment", output / "sanity"
    assessment.mkdir()
    sanity.mkdir()
    for name in ("RUBRIC.md", "evidence_plan.json"):
        shutil.copyfile(CODE.parent / name, assessment / name)
    shutil.copyfile(CODE / "PLAN.json", sanity / "PLAN.json")
    env = dict(os.environ, CAPSTONE_DISCOVERY_RUN=str(output), CAPSTONE_DISCOVERY_INPUTS=str(inputs))
    for name in ("assessment.py", "activation_gaps.py", "permutation.py", "acoustic_null.py", "figures.py"):
        subprocess.run([sys.executable, "-B", str(CODE / name)], env=env, check=True)


if __name__ == "__main__":
    main()
