#!/usr/bin/env python3
"""Run the production Experiment V1 AudioCraft activation extractor."""

from pathlib import Path
import sys

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from capstone.activation_extractor import main


if __name__ == "__main__":
    raise SystemExit(main())
