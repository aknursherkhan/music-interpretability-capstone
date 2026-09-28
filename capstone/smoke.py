"""Ten-track checks only. No training, downloads, or legacy script imports."""
import argparse
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import platform
import subprocess
from datetime import datetime, timezone
import uuid

REPO = Path(__file__).resolve().parents[1]
MODEL = "facebook/musicgen-small"
REVISION = "4c8334b02c6ec4e8664a91979669a501ec497792"


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def load_manifest(path):
    rows = json.loads(path.read_text())["tracks"]
    if len(rows) != 10 or len({r["track_id"] for r in rows}) != 10:
        raise ValueError("Smoke manifest must contain exactly ten distinct tracks")
    for row in rows:
        tid = row["track_id"]
        if not isinstance(tid, str) or len(tid) != 6 or not tid.isascii() or not tid.isdigit():
            raise ValueError("Track IDs must be six ASCII digits")
        if row["split"] != "train":
            raise ValueError("Smoke checks only use previously exposed training tracks")
        h = row["source_audio_sha256"]
        if len(h) != 64 or any(c not in "0123456789abcdef" for c in h):
            raise ValueError("Missing or invalid audio SHA-256")
    return rows


def safe_output(root, inputs):
    root = root.expanduser().resolve()
    # Includes legacy outputs and any symlink resolving into them.
    if root == REPO or REPO in root.parents:
        raise ValueError("New runs must be outside the code repository")
    for source in inputs:
        source = source.resolve()
        if root == source or source in root.parents or root in source.parents:
            raise ValueError("Run storage must be separate from input data/cache paths")
    return root


def audio_path(root, tid):
    candidates = [root / f"{tid}.mp3", root / tid[:3] / f"{tid}.mp3"]
    for path in candidates:
        if path.is_file():
            return path
    raise FileNotFoundError(f"Missing {tid}.mp3 under {root}; no automatic download")


def waveform(path, *, start_s=5, seconds=10):
    import numpy as np
    import soundfile as sf
    from scipy.signal import resample_poly
    with sf.SoundFile(path) as f:
        sr = f.samplerate
        if start_s < 0 or seconds <= 0:
            raise ValueError("Invalid audio window")
        if len(f) < (start_s + seconds) * sr:
            raise ValueError(f"{path.name}: shorter than requested window")
        f.seek(round(start_s * sr))
        y = f.read(round(seconds * sr), dtype="float32", always_2d=True).mean(axis=1)
    divisor = math.gcd(sr, 32000)
    y = resample_poly(y, 32000 // divisor, sr // divisor).astype(np.float32)
    if y.shape != (round(seconds * 32000),) or not np.isfinite(y).all():
        raise ValueError(f"{path.name}: invalid waveform")
    rms = float(np.sqrt(np.mean(y ** 2)))
    if rms <= 1e-7:
        raise ValueError(f"{path.name}: silent excerpt")
    return y, rms


def validate_cache(path):
    import numpy as np
    with np.load(path, allow_pickle=False) as arrays:
        for layer in (6, 12):
            a = arrays[f"layer{layer}"]
            if a.shape != (497, 1024) or a.dtype != np.float16 or not np.isfinite(a).all():
                raise ValueError(f"Invalid layer {layer} in {path}")
    return sha256(path)


def load_model(device):
    import torch
    from transformers import MusicgenForConditionalGeneration
    if device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA requested but unavailable")
    if device == "mps" and not torch.backends.mps.is_available():
        raise ValueError("MPS requested but unavailable")
    torch.set_num_threads(4)
    torch.manual_seed(42)
    model = MusicgenForConditionalGeneration.from_pretrained(
        MODEL, revision=REVISION, local_files_only=True
    ).eval()
    # Keep the full decoder for this small correctness check; no prefix optimization.
    # EnCodec remains on CPU, matching the verified preprocessing path.
    model.decoder.model.decoder.to(device)
    return model


def extract(model, y, device):
    import numpy as np
    import torch
    cfg = model.config.decoder
    with torch.inference_mode():
        codes = model.audio_encoder.encode(torch.from_numpy(y).reshape(1, 1, -1)).audio_codes[0]
        prompt = torch.cat([torch.full_like(codes[:, :, :1], cfg.bos_token_id), codes], -1).reshape(4, -1)
        _, pattern = model.decoder.build_delay_pattern_mask(prompt, cfg.pad_token_id, max_length=codes.shape[-1] + 4)
        if not (pattern >= 0).all():
            raise ValueError("Invalid delayed codebook pattern")
        for q in range(4):
            if not torch.equal(pattern[q, q + 1:q + 1 + codes.shape[-1]], codes[0, q]):
                raise ValueError("Codebook delay alignment failed")
        keep = (pattern < cfg.vocab_size).all(0).to(device)
        if int(keep.sum()) != 497:
            raise ValueError("Expected 497 retained positions")
        result = model.decoder.model.decoder(
            input_ids=pattern.to(device),
            encoder_hidden_states=torch.zeros(1, 1, cfg.hidden_size, device=device),
            encoder_attention_mask=torch.zeros(1, 1, dtype=torch.long, device=device),
            output_hidden_states=True, use_cache=False, return_dict=True,
        )
        arrays, errors = {}, {}
        for layer in (6, 12):
            a = result.hidden_states[layer][0, keep].float().cpu().numpy()
            cached = a.astype(np.float16)
            error = float(np.sqrt(np.mean((a - cached.astype(np.float32)) ** 2) / max(float(np.mean(a ** 2)), 1e-30)))
            if a.shape != (497, 1024) or not np.isfinite(cached).all() or error >= 1e-3:
                raise ValueError("Activation shape/precision check failed")
            arrays[f"layer{layer}"] = cached
            errors[f"layer{layer}"] = error
        return arrays, errors


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=REPO / "configs/smoke_tracks.json")
    parser.add_argument("--audio-root", type=Path, default=os.environ.get("MUSIC_AUDIO_ROOT"))
    parser.add_argument("--cache-root", type=Path, default=os.environ.get("MUSIC_CACHE_ROOT"))
    parser.add_argument("--run-root", type=Path, default=os.environ.get("MUSIC_RUN_ROOT"))
    parser.add_argument("--mode", choices=["check", "extract"], default="check")
    parser.add_argument("--device", choices=["cpu", "mps", "cuda"], default="cpu")
    args = parser.parse_args(argv)
    if args.audio_root is None or args.run_root is None:
        parser.error("Set --audio-root and --run-root, or MUSIC_AUDIO_ROOT and MUSIC_RUN_ROOT")
    rows = load_manifest(args.manifest)
    inputs = [args.audio_root] + ([args.cache_root] if args.cache_root else [])
    root = safe_output(args.run_root, inputs)
    # Verify every file before creating a run or loading a model.
    paths = [audio_path(args.audio_root, r["track_id"]) for r in rows]
    for row, path in zip(rows, paths):
        if sha256(path) != row["source_audio_sha256"]:
            raise ValueError(f"Audio checksum mismatch: {row['track_id']}")
    run = root / ("smoke-" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ-") + uuid.uuid4().hex[:8])
    run.mkdir(parents=True, exist_ok=False)
    def git(*args):
        p = subprocess.run(["git", "-C", str(REPO), *args], capture_output=True, text=True, timeout=30)
        return p.stdout.strip() if p.returncode == 0 else None
    report = {
        "status": "running", "mode": args.mode, "device": args.device,
        "protocol": {"start_s": 5, "seconds": 10, "sample_rate": 32000, "layers": [6, 12], "model": MODEL, "revision": REVISION},
        "manifest_sha256": sha256(args.manifest), "python": platform.python_version(),
        "packages": {d.metadata["Name"]: d.version for d in importlib.metadata.distributions()},
        "git_commit": git("rev-parse", "HEAD"), "git_status": git("status", "--short", "--untracked-files=normal"),
        "source_sha256": {str(p.relative_to(REPO)): sha256(p) for p in sorted((REPO / "capstone").glob("*.py"))},
        "tracks": [], "training_performed": False,
    }
    # Persist the small source/config bytes, including uncommitted edits, for provenance.
    (run / "source").mkdir()
    for p in sorted((REPO / "capstone").glob("*.py")):
        (run / "source" / p.name).write_bytes(p.read_bytes())
    (run / "manifest.json").write_bytes(args.manifest.read_bytes())
    for name in ("pyproject.toml", "uv.lock", ".python-version"):
        p = REPO / name
        if p.exists():
            (run / "source" / name).write_bytes(p.read_bytes())
    try:
        model = load_model(args.device) if args.mode == "extract" else None
        for row, path in zip(rows, paths):
            y, rms = waveform(path)
            entry = dict(row, samples=len(y), rms=rms)
            if args.cache_root:
                entry["legacy_cache_sha256"] = validate_cache(args.cache_root / (row["track_id"] + ".npz"))
            if model is not None:
                import numpy as np
                arrays, errors = extract(model, y, args.device)
                dest = run / (row["track_id"] + ".npz")
                with dest.with_suffix(".partial").open("xb") as f:
                    np.savez(f, **arrays)
                dest.with_suffix(".partial").replace(dest)
                entry.update(cache_sha256=validate_cache(dest), quantization_relative_rmse=errors)
            report["tracks"].append(entry)
            print(f"{len(report['tracks'])}/10 checked {row['track_id']}", flush=True)
        report["status"] = "passed"
    except Exception as error:
        report.update(status="failed", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        tmp = run / "report.partial"
        tmp.write_text(json.dumps(report, indent=2) + "\n")
        tmp.replace(run / "report.json")
        print(f"Report: {run / 'report.json'}", flush=True)


if __name__ == "__main__":
    main()
