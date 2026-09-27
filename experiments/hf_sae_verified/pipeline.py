"""Continue the bounded run after extraction, then train and evaluate."""

import fcntl, json, subprocess, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "run"
run_lock = (OUT / ".pipeline.lock").open("a")
try:
    fcntl.flock(run_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
except BlockingIOError:
    raise SystemExit("The continuation pipeline is already running; no second run was started.")
while True:
    try:
        config = json.loads((OUT / "extraction_config.json").read_text())
        if config.get("finished"):
            break
    except (FileNotFoundError, json.JSONDecodeError):
        pass
    time.sleep(15)
stages = [
    ("train.py", "training_complete.json"),
    ("analyze.py", "analysis_complete.json"),
    ("examples.py", "LISTENING_GUIDE.html"),
    ("validate.py", "final_audit.json"),
    ("report.py", "EXPERIMENT_REPORT.md"),
]
for name, marker in stages:
    if (OUT / marker).exists():
        print(f"Preserving completed stage: {name}", flush=True)
        continue
    subprocess.run([sys.executable, str(ROOT / name)], check=True)
print("PIPELINE COMPLETE", flush=True)
