"""Resume-safe extraction of ten-second official FMA excerpts."""

import fcntl, hashlib, json, math, time, traceback
from pathlib import Path
import numpy as np
import soundfile as sf
from scipy.signal import resample_poly
import torch
from transformers.modeling_outputs import BaseModelOutput
from extraction_core import load_model, encode, hidden

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "run"
CACHE = OUT / "per_track"
CACHE.mkdir(exist_ok=True)
run_lock = (OUT / ".extraction.lock").open("a")
try:
    fcntl.flock(run_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
except BlockingIOError:
    raise SystemExit("Extraction is already running; completed caches were not touched.")
status_path = OUT / "extraction_config.json"
if status_path.exists() and json.loads(status_path.read_text()).get("finished"):
    print("Extraction is already complete; preserving all caches and recorded exclusions.")
    raise SystemExit(0)
rows = json.loads((OUT / "planned_tracks.json").read_text())
model = load_model()
device = "mps" if torch.backends.mps.is_available() else "cpu"
# Verify the optimized path against the complete conditional-generation wrapper.
old = Path(
    "/Users/aknurserhan/Documents/Capstone/musicdiscovery/outputs/hf_sae_pilot/20260923_core"
)
sample = next((old / "clips").glob("*.wav"))
y, sr = sf.read(sample, dtype="float32")
p, k = encode(model, y)
with torch.inference_mode():
    reference = model(
        encoder_outputs=BaseModelOutput(
            last_hidden_state=torch.zeros(1, 1, model.text_encoder.config.hidden_size)
        ),
        attention_mask=torch.zeros(1, 1, dtype=torch.long),
        decoder_input_ids=p,
        output_hidden_states=True,
        use_cache=False,
    )
    ref = {f"layer{l}": reference.decoder_hidden_states[l][0, k].numpy().copy() for l in [6, 12]}
    del reference
model.decoder.model.decoder.layers = torch.nn.ModuleList(
    list(model.decoder.model.decoder.layers)[:12]
)
model.decoder.model.decoder.to(device)
got = hidden(model, p, k, device)
equivalence = {
    l: float(np.sqrt(np.mean((ref[l] - got[l]) ** 2) / np.mean(ref[l] ** 2))) for l in ref
}
assert max(equivalence.values()) < 1e-3
# Release unused text encoder and vocabulary heads on this 8-GB Mac.
del model.text_encoder
del model.decoder.lm_heads
config = dict(
    model="facebook/musicgen-small",
    model_commit=getattr(model.config, "_commit_hash", None),
    layers=[6, 12],
    hook_indices=[5, 11],
    decoder_device=device,
    encodec_device="cpu",
    inference_dtype="float32",
    cache_dtype="float16",
    seconds=10,
    excerpt_start_s=5,
    sample_rate=32000,
    conditioning="zero text states and attention mask",
    delay="BOS plus four-codebook HF delay; retain all-codebook-real positions",
    expected_tokens=497,
    complete_wrapper_relative_rmse=equivalence,
    seed=20260923,
    cache_precision_note="float16 storage only; statistics and SAE arithmetic in float32; error measured per track",
    timeout_note="Stop extraction at 12:15 Berlin (10:15 UTC) to reserve training and reporting time",
)
(OUT / "extraction_config.json").write_text(json.dumps(config, indent=2))
start = time.perf_counter()
results = []
failures = []
for i, row in enumerate(rows):
    tid = row["track_id"]
    dest = CACHE / f"{tid}.npz"
    meta = CACHE / f"{tid}.json"
    if meta.exists() and dest.exists():
        results.append(json.loads(meta.read_text()))
        continue
    if time.time() > 1790158500:  # 2026-09-23 10:15 UTC; bounded extraction budget
        # Continue collecting already-cached records later in the plan. Breaking
        # here would incorrectly truncate the saved index on a late resume.
        failures.append(dict(track_id=tid, error="Extraction time budget reached"))
        continue
    src = OUT / "audio" / f"{tid}.mp3"
    waiting = time.perf_counter()
    while not src.exists() and time.perf_counter() - waiting < 180:
        time.sleep(1)
    if not src.exists():
        failures.append(dict(track_id=tid, error="audio unavailable"))
        continue
    try:
        tick = time.perf_counter()
        with sf.SoundFile(src) as f:
            sr = f.samplerate
            f.seek(5 * sr)
            y = f.read(10 * sr, dtype="float32", always_2d=True).mean(1)
        assert len(y) == 10 * sr and np.isfinite(y).all()
        divisor = math.gcd(sr, 32000)
        y = resample_poly(y, 32000 // divisor, sr // divisor).astype("float32")
        assert np.sqrt(np.mean(y * y)) > 1e-7
        p, k = encode(model, y)
        h = hidden(model, p, k, device)
        assert all(v.shape == (497, 1024) and np.isfinite(v).all() for v in h.values())
        half = {l: v.astype("float16") for l, v in h.items()}
        error = {
            l: float(np.sqrt(np.mean((v - half[l].astype("float32")) ** 2) / np.mean(v * v)))
            for l, v in h.items()
        }
        assert max(error.values()) < 0.001
        np.savez(dest, **half, times_s=5 + (torch.where(k)[0].numpy() - 1) / 50)
        record = dict(
            **row,
            tokens=497,
            rms=float(np.sqrt(np.mean(y * y))),
            source_audio_sha256=hashlib.sha256(src.read_bytes()).hexdigest(),
            extraction_s=time.perf_counter() - tick,
            cache_relative_rmse=error,
        )
        meta.write_text(json.dumps(record, indent=2))
        results.append(record)
        if len(results) % 20 == 0:
            (OUT / "tracks.json").write_text(json.dumps(results, indent=2))
            print(
                f'{len(results)}/{len(rows)} extracted; {time.perf_counter()-start:.1f}s elapsed; recent {record["extraction_s"]:.2f}s',
                flush=True,
            )
    except Exception as e:
        failures.append(dict(track_id=tid, error=repr(e)))
        traceback.print_exc()
(OUT / "tracks.json").write_text(json.dumps(results, indent=2))
config.update(
    completed_tracks=len(results),
    failures=failures,
    runtime_s=time.perf_counter() - start,
    tokens=len(results) * 497,
    finished=True,
)
(OUT / "extraction_config.json").write_text(json.dumps(config, indent=2))
print("COMPLETE", len(results), "tracks", len(failures), "failures", flush=True)
