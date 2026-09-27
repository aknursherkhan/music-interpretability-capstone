import json, time
from pathlib import Path
import numpy as np
import soundfile as sf
import torch
from extraction_core import load_model, encode, hidden, sync

ROOT = Path(__file__).resolve().parent
OLD = Path(
    "/Users/aknurserhan/Documents/Capstone/musicdiscovery/outputs/hf_sae_pilot/20260923_core"
)
model = load_model()
track = json.loads((OLD / "tracks.json").read_text())[0]["track_id"]
y, sr = sf.read(OLD / "clips" / f"{track}.wav", dtype="float32")
assert sr == 32000
pattern, keep = encode(model, y)
t = time.perf_counter()
full = hidden(model, pattern, keep, "cpu")
cpu_full = time.perf_counter() - t
model.decoder.model.decoder.layers = torch.nn.ModuleList(
    list(model.decoder.model.decoder.layers)[:12]
)
t = time.perf_counter()
short = hidden(model, pattern, keep, "cpu")
cpu_short = time.perf_counter() - t
checks = {l: float(np.max(np.abs(full[l] - short[l]))) for l in full}
assert max(checks.values()) == 0
results = dict(
    cpu_full_decoder_s=cpu_full,
    cpu_12_block_s=cpu_short,
    truncation_max_abs_error=checks,
    mps_available=torch.backends.mps.is_available(),
    note="CPU EnCodec; timings synchronized; first call separated from warmed timings",
)
if torch.backends.mps.is_available():
    try:
        model.decoder.model.decoder.to("mps")
        timings = []
        for i in range(4):
            sync("mps")
            t = time.perf_counter()
            h = hidden(model, pattern, keep, "mps")
            sync("mps")
            timings.append(time.perf_counter() - t)
        results["mps_4s_decoder_seconds"] = timings
        results["mps_cpu_relative_rmse"] = {
            l: float(np.sqrt(np.mean((h[l] - short[l]) ** 2) / np.mean(short[l] ** 2))) for l in h
        }
        assert max(results["mps_cpu_relative_rmse"].values()) < 0.001
        y10 = np.tile(y, 3)[:320000]
        t = time.perf_counter()
        p, k = encode(model, y10)
        results["cpu_encode_10s_s"] = time.perf_counter() - t
        timings = []
        for _ in range(3):
            sync("mps")
            t = time.perf_counter()
            h = hidden(model, p, k, "mps")
            sync("mps")
            timings.append(time.perf_counter() - t)
        results["mps_10s_decoder_seconds"] = timings
    except Exception as e:
        results["mps_error"] = repr(e)
(ROOT / "benchmark.json").write_text(json.dumps(results, indent=2))
print(json.dumps(results, indent=2), flush=True)
