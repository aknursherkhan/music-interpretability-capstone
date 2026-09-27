"""Wait for a completed activation cache, then run the remaining core stages."""

import json, subprocess, sys, time
from pathlib import Path

out = Path("outputs/hf_sae_pilot/20260923_core")
deadline = time.monotonic() + 3600
while True:
    cfg = out / "extraction_config.json"
    try:
        if cfg.exists() and "actual_tracks" in json.loads(cfg.read_text()):
            break
    except json.JSONDecodeError:
        pass
    if time.monotonic() > deadline:
        raise TimeoutError("Activation extraction did not finish within watcher budget")
    time.sleep(5)
for name in ["train", "analyze", "report"]:
    print(f"Starting {name}", flush=True)
    subprocess.run(
        [sys.executable, "-u", f"experiments/hf_sae_pilot/{name}.py", "--out", str(out)], check=True
    )
print("CORE ANALYSIS AND REPORTS SAVED; visual/artifact audit still required", flush=True)
