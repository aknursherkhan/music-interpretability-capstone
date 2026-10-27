"""Full 30-second HF MusicGen benchmark on the fixed ten-track smoke cohort."""
import argparse
from datetime import datetime, timezone
import importlib.metadata
import json
import math
import os
from pathlib import Path
import platform
import shutil
import subprocess
import statistics
import time
import uuid

from capstone.smoke import (
    MODEL, REVISION, REPO, audio_path, load_manifest, load_model,
    safe_output, sha256,
)

TARGET_SAMPLES = 960000
MAX_PAD_SAMPLES = 1600
SAMPLE_RATE = 32000

LAYERS = (2, 6, 12, 18, 22)
PROTOCOL = {
    "model": MODEL, "revision": REVISION, "start_s": 0.0, "seconds": 30.0,
    "target_samples": TARGET_SAMPLES, "max_pad_samples": MAX_PAD_SAMPLES,
    "padding": "right zero-pad after mono conversion and resampling; fail beyond 50 ms",
    "sample_rate": SAMPLE_RATE, "channels": 1, "batch_size": 1,
    "layers": list(LAYERS), "block_indices": [l - 1 for l in LAYERS],
    "decoder_blocks": 24, "encodec_device": "cpu", "model_dtype": "torch.float32",
    "conditioning": "zero text states and zero attention mask",
    "activation_site": "block output residual, before final decoder layer norm",
    "retention": "positions with real tokens in all four delayed codebooks",
}


class AudioQualityError(ValueError):
    """Source audio cannot produce a valid protocol waveform."""

    def __init__(self, reason, decoder_attempts):
        super().__init__(reason)
        self.decoder_attempts = decoder_attempts
        self.reason = reason


def _failure_summary(message, path):
    summary = " ".join(str(message).replace(str(path), "<audio>").split())
    return summary[:1000] or "decoder failed without diagnostic"


def _ffmpeg_decode(path):
    executable = shutil.which("ffmpeg")
    if executable is None:
        return None, "ffmpeg executable not found"
    try:
        result = subprocess.run(
            [executable, "-v", "error", "-xerror", "-nostdin", "-i", str(path),
             "-map", "0:a:0", "-vn", "-sn", "-dn", "-ac", "1", "-ar",
             str(SAMPLE_RATE), "-f", "f32le", "-acodec", "pcm_f32le", "pipe:1"],
            check=False, capture_output=True, timeout=120,
        )
    except subprocess.TimeoutExpired:
        return None, "ffmpeg decode timed out after 120 seconds"
    except OSError as error:
        return None, _failure_summary(error, path)
    if result.returncode:
        detail = _failure_summary(result.stderr.decode("utf-8", "replace"), path)
        return None, f"ffmpeg exited {result.returncode}: {detail}"
    import numpy as np
    if not result.stdout or len(result.stdout) % np.dtype("<f4").itemsize:
        return None, "ffmpeg produced empty or misaligned PCM output"
    decoded = np.frombuffer(result.stdout, dtype="<f4").copy()
    if not decoded.size or not np.isfinite(decoded).all():
        return None, "ffmpeg produced empty or nonfinite PCM output"
    return decoded, None


def benchmark_waveform(path):
    """Decode fully, mix to mono, resample, then trim/pad at 32 kHz.

    original_decoded_samples counts native-rate frames (samples per channel).
    original_resampled_samples counts mono samples before trim/pad at 32 kHz.
    """
    import numpy as np
    import soundfile as sf
    from scipy.signal import resample_poly
    attempts = []
    try:
        decoded, sr = sf.read(path, dtype="float32", always_2d=True)
    except (sf.LibsndfileError, OSError, RuntimeError) as error:
        reason = ("libsndfile decode error" if isinstance(error, sf.LibsndfileError)
                  else _failure_summary(error, path))
        attempts.append({
            "decoder": "soundfile", "status": "failed",
            "reason": reason,
        })
        y, ffmpeg_error = _ffmpeg_decode(path)
        if ffmpeg_error is not None:
            attempts.append({
                "decoder": "ffmpeg", "status": "failed", "reason": ffmpeg_error,
            })
            raise AudioQualityError("SoundFile and ffmpeg could not decode source audio",
                                    attempts) from error
        attempts.append({"decoder": "ffmpeg", "status": "succeeded"})
        decoder = "ffmpeg_fallback"
        sr = SAMPLE_RATE
        decoder_output_samples = len(y)
        original_samples = None
        original_sample_rate = None
        original_channels = None
    else:
        attempts.append({"decoder": "soundfile", "status": "succeeded"})
        decoder = "soundfile"
        original_samples = len(decoded)
        decoder_output_samples = len(decoded)
        original_sample_rate = sr
        original_channels = decoded.shape[1]
        if not original_samples or not np.isfinite(decoded).all():
            raise AudioQualityError("SoundFile decoded empty or nonfinite audio", attempts)
        y = decoded.mean(axis=1)
    if not len(y):
        raise AudioQualityError("Decoded audio is empty", attempts)
    if sr != SAMPLE_RATE:
        divisor = math.gcd(sr, SAMPLE_RATE)
        y = resample_poly(y, SAMPLE_RATE // divisor, sr // divisor).astype(np.float32)
    else:
        y = np.asarray(y, dtype=np.float32)
    resampled_samples = len(y)
    pad_samples = max(0, TARGET_SAMPLES - resampled_samples)
    if pad_samples > MAX_PAD_SAMPLES:
        raise AudioQualityError(
            f"requires {pad_samples} padding samples; limit is {MAX_PAD_SAMPLES}", attempts)
    y = np.pad(y[:TARGET_SAMPLES], (0, pad_samples))
    if y.shape != (TARGET_SAMPLES,) or not np.isfinite(y).all():
        raise AudioQualityError("decoded waveform is invalid or nonfinite", attempts)
    rms = float(np.sqrt(np.mean(y ** 2)))
    if rms <= 1e-7:
        raise AudioQualityError("decoded audio is silent", attempts)
    return y, rms, {
        "decoder": decoder, "decoder_attempts": attempts,
        "original_decoded_samples": original_samples,
        "original_sample_rate": original_sample_rate,
        "original_channels": original_channels,
        "decoder_output_sample_rate": SAMPLE_RATE,
        "decoder_output_samples": decoder_output_samples,
        "original_resampled_samples": resampled_samples,
        "trim_samples": max(0, resampled_samples - TARGET_SAMPLES),
        "pad_samples": pad_samples, "pad_duration_ms": pad_samples / SAMPLE_RATE * 1000,
    }


def select_device(requested):
    import torch
    available = torch.backends.mps.is_available()
    if requested == "mps" and not available:
        raise ValueError("MPS requested but unavailable")
    return ("mps" if available else "cpu") if requested == "auto" else requested


def validate_model(model):
    cfg = model.config.decoder
    if (len(model.decoder.model.decoder.layers), cfg.num_hidden_layers,
            cfg.hidden_size, cfg.num_codebooks) != (24, 24, 1024, 4):
        raise ValueError("Expected full MusicGen-small: 24 blocks, width 1024, four codebooks")


def activation_metadata(arrays):
    import numpy as np
    if set(arrays) != {f"layer{l}" for l in LAYERS}:
        raise ValueError("Missing or unexpected activation layers")
    metadata = {}
    lengths = set()
    for name, a in arrays.items():
        if a.ndim != 2 or a.shape[0] <= 0 or a.shape[1] != 1024 or not np.isfinite(a).all():
            raise ValueError(f"Invalid activations: {name}")
        stored = a.astype(np.float16)
        error = float(np.sqrt(np.mean((a - stored.astype(np.float32)) ** 2)
                              / max(float(np.mean(a ** 2)), 1e-30)))
        if not np.isfinite(stored).all() or error >= 1e-3:
            raise ValueError(f"Float16 precision check failed: {name}")
        metadata[name] = {"shape": list(a.shape), "dtype": str(a.dtype),
                          "storage_dtype": "float16", "float16_bytes": int(a.size * 2),
                          "quantization_relative_rmse": error}
        lengths.add(a.shape[0])
    if len(lengths) != 1:
        raise ValueError("Layer sequence lengths differ")
    return metadata


def storage_estimates(tracks):
    per_layer = {f"layer{l}": sum(t["activations"][f"layer{l}"]["float16_bytes"]
                                 for t in tracks) / len(tracks) for l in LAYERS}
    def size(n):
        return {"bytes": n, "GB": n / 1e9, "GiB": n / 2**30}
    return {
        name: {"tracks": count,
               "per_layer": {l: size(n * count) for l, n in per_layer.items()},
               "all_five_layers": size(sum(per_layer.values()) * count)}
        for name, count in (("FMA-medium", 25000), ("FMA-large", 106574))
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=REPO / "configs/smoke_tracks.json")
    parser.add_argument("--audio-root", type=Path, default=os.environ.get("MUSIC_AUDIO_ROOT"))
    parser.add_argument("--run-root", type=Path, default=os.environ.get("MUSIC_RUN_ROOT"))
    parser.add_argument("--device", choices=("auto", "mps", "cpu"), default="auto")
    args = parser.parse_args(argv)
    if args.audio_root is None or args.run_root is None:
        parser.error("Set --audio-root and --run-root or MUSIC_AUDIO_ROOT and MUSIC_RUN_ROOT")
    rows = load_manifest(args.manifest)
    paths = [audio_path(args.audio_root, r["track_id"]) for r in rows]
    root = safe_output(args.run_root, [args.audio_root, args.manifest])
    for row, path in zip(rows, paths):
        if sha256(path) != row["source_audio_sha256"]:
            raise ValueError(f"Audio checksum mismatch: {row['track_id']}")
    device = select_device(args.device)
    run = root / ("hf-30s-" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ-") + uuid.uuid4().hex[:8])
    run.mkdir(parents=True, exist_ok=False)
    def git(*arguments):
        return subprocess.check_output(["git", "-C", str(REPO), *arguments], text=True).strip()
    sources = [REPO / p for p in (
        "capstone/hf_benchmark.py", "capstone/smoke.py",
        "experiments/hf_sae_verified/extraction_core.py", "pyproject.toml", "uv.lock")]
    for source in sources:
        dest = run / "source" / source.relative_to(REPO)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(source.read_bytes())
    (run / "manifest.json").write_bytes(args.manifest.read_bytes())
    report = {
        "status": "running", "device": device,
        "purpose": "performance benchmark" if device == "mps" else "CPU code-path validation only",
        "protocol": PROTOCOL, "manifest_sha256": sha256(args.manifest),
        "git_commit": git("rev-parse", "HEAD"), "git_status": git("status", "--short"),
        "source_sha256": {str(p.relative_to(REPO)): sha256(p) for p in sources},
        "python": platform.python_version(), "platform": platform.platform(),
        "packages": {name: importlib.metadata.version(name) for name in
                     {d.metadata["Name"] for d in importlib.metadata.distributions()}},
        "mapping_checks": {}, "tracks": [], "training_performed": False,
        "storage_estimate_basis": "mean observed retained shape; raw float16, no file overhead; no activations saved",
    }
    started = time.perf_counter()
    try:
        from experiments.hf_sae_verified.extraction_core import encode, hidden, sync
        import numpy
        import torch
        import transformers
        report["runtime_modules"] = {
            module.__name__: {"version": module.__version__, "file": module.__file__}
            for module in (numpy, torch, transformers)
        }
        model = load_model(device)
        validate_model(model)
        sync(device)
        report["model_load_s"] = time.perf_counter() - started
        # The first real 30-second input checks all positions against HF's own
        # hidden-state tuple and warms the full decoder before measured passes.
        warm_started = time.perf_counter()
        y, _, _ = benchmark_waveform(paths[0])
        pattern, keep = encode(model, y)
        hidden(model, pattern, keep, device, LAYERS, report["mapping_checks"])
        sync(device)
        report["mapping_validation_and_warmup_s"] = time.perf_counter() - warm_started
        for row, path in zip(rows, paths):
            sync(device)
            track_started = time.perf_counter()
            y, rms, preprocessing = benchmark_waveform(path)
            preprocessed = time.perf_counter()
            pattern, keep = encode(model, y)
            encoded = time.perf_counter()
            arrays = hidden(model, pattern, keep, device, LAYERS)
            sync(device)
            extracted = time.perf_counter()
            metadata = activation_metadata(arrays)
            entry = dict(row, **preprocessing, samples=len(y), rms=rms,
                         decoder_sequence_length=int(pattern.shape[-1]),
                         retained_sequence_length=int(keep.sum()), activations=metadata,
                         preprocessing_s=preprocessed - track_started,
                         encodec_s=encoded - preprocessed,
                         decoder_and_cpu_transfer_s=extracted - encoded,
                         extraction_s=extracted - track_started,
                         total_s=time.perf_counter() - track_started)
            report["tracks"].append(entry)
            del arrays
            print(f"{len(report['tracks'])}/10 {row['track_id']}: {entry['total_s']:.3f}s, "
                  f"{entry['retained_sequence_length']} retained positions", flush=True)
        report["status"] = "passed"
    except Exception as error:
        report.update(status="failed", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        report["completed_tracks"] = len(report["tracks"])
        report["cohort_total_s"] = sum(t["total_s"] for t in report["tracks"])
        if report["tracks"]:
            runtimes = [t["total_s"] for t in report["tracks"]]
            report["mean_track_runtime_s"] = statistics.mean(runtimes)
            report["median_track_runtime_s"] = statistics.median(runtimes)
            report["padded_tracks"] = sum(t["pad_samples"] > 0 for t in report["tracks"])
            report["total_pad_samples"] = sum(t["pad_samples"] for t in report["tracks"])
            report["estimated_float16_storage"] = storage_estimates(report["tracks"])
        report["total_runtime_s"] = time.perf_counter() - started
        temporary = run / "report.partial"
        temporary.write_text(json.dumps(report, indent=2) + "\n")
        temporary.replace(run / "report.json")
        print(f"Report: {run / 'report.json'}", flush=True)


if __name__ == "__main__":
    main()
