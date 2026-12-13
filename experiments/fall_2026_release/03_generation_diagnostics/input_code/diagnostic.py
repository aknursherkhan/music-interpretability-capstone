"""One pinned seed-42 generation and two same-token EnCodec device comparisons."""
import argparse
import csv
import hashlib
import inspect
import json
import math
import os
import platform
import random
import subprocess
import time
from pathlib import Path
from unittest.mock import patch

import numpy as np
import soundfile as sf
from check_spectral_measurement import main as spectral_self_test, psd

MODEL = "facebook/musicgen-small"
REVISION = "4c8334b02c6ec4e8664a91979669a501ec497792"
WEIGHT_SHA = "1bdc99d43eb6c775967df24b65b0a9f847c0907e95664698d93b5a1c35f5090d"
FILES = ("config.json", "generation_config.json", "model.safetensors",
         "preprocessor_config.json", "special_tokens_map.json", "spiece.model",
         "tokenizer.json", "tokenizer_config.json")
SAMPLE_RATE, HOP, STEPS, PAD = 32000, 640, 403, 2048
PROMPT, SEED, DEVICE = "Simple melody", 42, "cuda:0"
SETTINGS = dict(do_sample=True, guidance_scale=3.0, max_new_tokens=STEPS, top_k=250,
                top_p=1.0, temperature=1.0, use_cache=True, num_beams=1,
                return_dict_in_generate=False)
HISTORICAL_WAV_SHA = "c495ca05b15c83927f8722bb0148533beabd79f22f0260548804445bd07546eb"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, data):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def git_blob_sha(path):
    data = path.read_bytes()
    return hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()


def check_snapshot(root, metadata):
    missing = [name for name in FILES if not (root / name).is_file()]
    require(not missing, f"Incomplete model snapshot {root}: {missing}")
    for name, info in metadata.items():
        path = root / name
        require(path.stat().st_size == info["bytes"], f"Wrong size for {path}")
        if len(info["etag"]) == 40:
            computed = git_blob_sha(path)
        else:
            require(len(info["etag"]) == 64, f"Unexpected Hugging Face digest for {name}")
            computed = sha(path)
        require(computed == info["etag"], f"Snapshot digest mismatch for {path}")
    require(metadata["model.safetensors"]["etag"] == WEIGHT_SHA,
            "Pinned weight digest differs from the original run")
    return {name: (WEIGHT_SHA if name == "model.safetensors" else sha(root / name))
            for name in FILES}


def resolve_model(explicit, allow_download, metadata_cache):
    from huggingface_hub import get_hf_file_metadata, hf_hub_url, snapshot_download
    from huggingface_hub.utils import LocalEntryNotFoundError

    # Metadata requests are HEAD-only. A verified cached receipt permits offline reuse.
    if metadata_cache.is_file():
        receipt = read_json(metadata_cache)
        require(receipt["revision"] == REVISION and receipt["repo"] == MODEL, "Wrong model metadata receipt")
        metadata = receipt["files"]
        require(set(metadata) == set(FILES), "Model metadata receipt is incomplete")
    else:
        metadata = {}
        for name in FILES:
            item = get_hf_file_metadata(hf_hub_url(MODEL, name, revision=REVISION), token=False)
            require(item.commit_hash == REVISION and item.etag and item.size, f"Incomplete pinned metadata for {name}")
            metadata[name] = dict(etag=item.etag, bytes=item.size)
        require(metadata["model.safetensors"]["etag"] == WEIGHT_SHA, "Hugging Face model digest changed")
        write_json(metadata_cache, dict(repo=MODEL, revision=REVISION, files=metadata))

    if explicit:
        root = Path(explicit).resolve()
        return root, "explicit_snapshot", check_snapshot(root, metadata), metadata

    for weights in sorted(Path("/kaggle/input").rglob("model.safetensors")):
        root = weights.parent
        if not (root / "config.json").is_file() or weights.stat().st_size != metadata["model.safetensors"]["bytes"]:
            continue
        try:
            digest = check_snapshot(root, metadata)
        except ValueError as exc:
            print(f"Skipping mount: {exc}", flush=True)
        else:
            return root, "verified_kaggle_mount", digest, metadata
    # The original December notebook used this first cache path.
    relative = Path("models--facebook--musicgen-small") / "snapshots" / REVISION
    for hub in (Path("/tmp/steering_CJ_v2/hf/hub"), Path.home() / ".cache/huggingface/hub"):
        existing = hub / relative
        if not existing.is_dir():
            continue
        try:
            digest = check_snapshot(existing, metadata)
        except ValueError as exc:
            print(f"Skipping cache: {exc}", flush=True)
        else:
            return existing, "verified_existing_kaggle_cache", digest, metadata
    try:
        cached = Path(snapshot_download(MODEL, revision=REVISION, local_files_only=True, token=False))
        digest = check_snapshot(cached, metadata)
    except (LocalEntryNotFoundError, ValueError):
        pass
    else:
        return cached, "verified_hub_cache", digest, metadata

    require(allow_download, "No verified Kaggle mount/cache. Attach the pinned snapshot or enable Kaggle download.")
    print(f"Downloading eight pinned files for {MODEL}@{REVISION} to Kaggle scratch only.", flush=True)
    root = Path(snapshot_download(MODEL, revision=REVISION, allow_patterns=list(FILES), token=False))
    return root, "kaggle_hub_download", check_snapshot(root, metadata), metadata


def inspect_alignment(delayed, delay_mask, applied, captured):
    columns = np.arange(STEPS + 1)[None, :]
    start = np.arange(4)[:, None] + 1
    expected = (columns >= start) & (columns < start + 400)
    result = dict(delayed_shape=list(delayed.shape), mask_shape=list(delay_mask.shape),
                  applied_shape=list(applied.shape), codec_shape=list(captured.shape),
                  expected_codec_shape=[1, 1, 4, 400])
    if delayed.shape != (4, STEPS + 1) or delay_mask.shape != delayed.shape or applied.shape != delayed.shape:
        return dict(result, passed=False, error="unexpected delayed grid or mask dimensions")
    if not all(np.issubdtype(a.dtype, np.integer) for a in (delayed, delay_mask, applied, captured)):
        return dict(result, passed=False, error="expected integer grids")
    valid = delay_mask == -1
    row_counts = valid.sum(axis=1).tolist()
    valid_ids = applied[valid]
    checks = dict(mask_matches_expected_rows=bool(np.array_equal(valid, expected)),
                  all_nonactive_mask_positions_are_pad=bool(np.all(delay_mask[~valid] == PAD)),
                  applied_equals_independent_mask_application=bool(
                      np.array_equal(applied, np.where(valid, delayed, delay_mask))),
                  no_special_or_out_of_range_ids_in_active_slots=bool(
                      np.all((valid_ids >= 0) & (valid_ids < PAD))),
                  captured_codes_in_range=bool(np.all((captured >= 0) & (captured < PAD))),
                  exact_codec_shape=captured.shape == (1, 1, 4, 400),
                  per_row_unmask_matches_codec=bool(
                      row_counts == [400] * 4 and np.array_equal(valid_ids.reshape(1, 1, 4, 400), captured)),
                  native_pad_filter_matches_codec=bool(np.array_equal(applied[applied != PAD], captured.ravel())))
    return dict(result, native_active_slots_per_row=row_counts, checks=checks, passed=all(checks.values()))


def token_stats(codes, sample):
    rows = []
    for codebook, tokens in enumerate(codes[0, 0]):
        ids, counts = np.unique(tokens, return_counts=True)
        p = counts / tokens.size
        cuts = np.flatnonzero(tokens[1:] != tokens[:-1]) + 1
        runs = np.diff(np.r_[0, cuts, tokens.size])
        leader = counts.argmax()
        rows.append(dict(sample=sample, codebook=codebook, frames=int(tokens.size),
                         min_id=int(ids[0]), max_id=int(ids[-1]), unique_ids=int(ids.size),
                         out_of_range=int(((tokens < 0) | (tokens >= PAD)).sum()),
                         entropy_bits=float(-np.sum(p * np.log2(p))), most_frequent_id=int(ids[leader]),
                         top_token_fraction=float(p[leader]), adjacent_repeat_fraction=float(
                             np.mean(tokens[1:] == tokens[:-1])), n_runs=int(runs.size),
                         run_median_frames=float(np.median(runs)), run_p95_frames=float(np.quantile(runs, 0.95)),
                         run_max_frames=int(runs.max())))
    return rows


def tensor_cpu(value):
    return None if value is None else value.detach().cpu().contiguous().clone()


def write_wav(path, y):
    require(y.ndim == 1 and np.isfinite(y).all(), f"Invalid mono waveform at {path.name}")
    sf.write(path, y, SAMPLE_RATE, subtype="FLOAT")
    reread, sr = sf.read(path, dtype="float32")
    require(sr == SAMPLE_RATE and np.array_equal(y, reread), f"Raw FLOAT round-trip failed for {path.name}")


def load_wav(path, samples):
    audio, sr = sf.read(path, dtype="float32")
    info = sf.info(path)
    require(sr == SAMPLE_RATE and audio.shape == (samples,) and info.subtype == "FLOAT"
            and np.isfinite(audio).all(), f"Unexpected prepared audio format: {path.name}")
    return audio


def power_stats(f, p):
    total = p.sum()
    if total == 0:
        return dict.fromkeys(("peak_hz", "centroid_hz", "power_below_60_pct", "power_below_500_pct",
                              "power_49p5_to_50p5_pct", "power_below_60_excluding_line_pct"))
    line = (f >= 49.5) & (f <= 50.5)
    low = f < 60
    remainder = p[~line].sum()
    return dict(peak_hz=float(f[np.argmax(p)]), centroid_hz=float(f @ p / total),
                power_below_60_pct=float(100 * p[low].sum() / total),
                power_below_500_pct=float(100 * p[f < 500].sum() / total),
                power_49p5_to_50p5_pct=float(100 * p[line].sum() / total),
                power_below_60_excluding_line_pct=float(100 * p[low & ~line].sum() / remainder)
                if remainder else None)


def measure(y):
    raw = y.astype(np.float64)
    mean = raw.mean()
    d = raw - mean
    f, p = psd(d, SAMPLE_RATE)
    n = len(raw)
    fold = d[:n // HOP * HOP].reshape(-1, HOP).mean(axis=0)
    fold_lookup = np.exp(-2j * np.pi * np.arange(HOP) / HOP)
    fold_c = fold @ fold_lookup / HOP
    ms = np.mean(raw ** 2)
    stats = dict(samples=n, sample_rate_hz=SAMPLE_RATE, seconds=n / SAMPLE_RATE, dc_mean=float(mean),
                 dc_pct=float(100 * mean ** 2 / ms) if ms else None, rms=float(np.sqrt(ms)), peak_abs=float(np.max(np.abs(raw))),
                 above_unity_fraction=float(np.mean(np.abs(raw) > 1)), exact_rail_samples=int(np.sum(np.abs(raw) == 1)),
                 folded_rms=float(np.sqrt(np.mean(fold ** 2))), folded_50hz_amplitude=float(2 * abs(fold_c)),
                 folded_50hz_phase_rad=float(np.angle(fold_c)), **power_stats(f, p))
    return stats, fold


def spectral_views(y):
    native, fold = measure(y)
    d = y.astype(np.float64) - np.mean(y, dtype=np.float64)
    f, p = psd(d, SAMPLE_RATE, np.hanning(len(d)))
    interior = d[SAMPLE_RATE:-SAMPLE_RATE]
    fi, pi = psd(interior - interior.mean(), SAMPLE_RATE, np.hanning(len(interior)))
    windows = []
    samples = np.arange(SAMPLE_RATE)
    oscillator = np.exp(-2j * np.pi * 50 * samples / SAMPLE_RATE)
    for i, block in enumerate(d.reshape(-1, SAMPLE_RATE)):
        block = block - block.mean()
        f1, p1 = psd(block, SAMPLE_RATE, np.hanning(SAMPLE_RATE))
        coefficient = block @ oscillator / SAMPLE_RATE
        windows.append(dict(start_s=i, amplitude_50hz=float(2 * abs(coefficient)),
                            phase_50hz_rad=float(np.angle(coefficient)), **power_stats(f1, p1)))
    banks = [psd(x - x.mean(), SAMPLE_RATE, np.hanning(SAMPLE_RATE))[1]
             for i in range(0, d.size - SAMPLE_RATE + 1, SAMPLE_RATE // 2)
             for x in (d[i:i + SAMPLE_RATE],)]
    welch = power_stats(f1, np.mean(banks, axis=0))
    return dict(native_rect=native, full_hann=power_stats(f, p), interior_hann=power_stats(fi, pi),
                welch_1s=welch, first_5s_rect=measure(y[:5 * SAMPLE_RATE])[0], blocks_1s=windows), fold


def correlation(a, b):
    return float(np.corrcoef(a, b)[0, 1]) if np.std(a) and np.std(b) else None


def comparison(a, b, fa, fb, stats_a, stats_b):
    require(a.shape == b.shape, "Comparison signals are different lengths")
    delta = a.astype(float) - b.astype(float)
    names = ("power_below_60_pct", "power_below_500_pct", "power_49p5_to_50p5_pct",
             "power_below_60_excluding_line_pct")
    record = dict(sample_equal=bool(np.array_equal(a, b)), max_abs_difference=float(np.max(np.abs(delta))),
                  rms_difference=float(np.sqrt(np.mean(delta ** 2))), waveform_correlation=correlation(a, b),
                  folded_correlation=correlation(fa, fb))
    for name in ("peak_hz", "centroid_hz"):
        va, vb = stats_a[name], stats_b[name]
        record[name + "_shift"] = va - vb if va is not None and vb is not None else None
    for name in names:
        va, vb = stats_a[name], stats_b[name]
        record[name + "_delta_pp"] = va - vb if va is not None and vb is not None else None
    return record


def write_table(path, rows):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def capture_generation(model, inputs, out, torch):
    original_apply = model.decoder.apply_delay_pattern_mask
    original_decode = model.audio_encoder.decode
    decode_signature = inspect.signature(original_decode)
    delayed_calls, codec_calls, decoder_steps = [], [], []

    def observe_mask(input_ids, decoder_pad_token_mask):
        applied = original_apply(input_ids, decoder_pad_token_mask)
        if input_ids.shape[-1] == STEPS + 1:
            delayed_calls.append(tuple(t.detach().clone() for t in (input_ids, decoder_pad_token_mask, applied)))
        return applied

    def observe_decode(*args, **kwargs):
        bound = decode_signature.bind(*args, **kwargs)
        bound.apply_defaults()
        audio_codes = bound.arguments["audio_codes"].detach().clone()
        audio_scales = [None if s is None else s.detach().clone() for s in bound.arguments["audio_scales"]]
        mask = bound.arguments.get("padding_mask")
        codec_calls.append((audio_codes, audio_scales, None if mask is None else mask.detach().clone()))
        return original_decode(*args, **kwargs)

    handle = model.decoder.register_forward_hook(lambda m, args, output: decoder_steps.append(1))
    try:
        # Keep the exact native generate call. These observers copy tensors and never consume RNG.
        with patch.object(model.decoder, "apply_delay_pattern_mask", observe_mask), \
                patch.object(model.audio_encoder, "decode", observe_decode):
            native = model.generate(**inputs, **SETTINGS)
    finally:
        handle.remove()
        arrays = {}
        for i, captured in enumerate(delayed_calls):
            for name, value in zip(("delayed_ids", "delay_mask", "masked_ids"), captured, strict=True):
                arrays[f"{i}_{name}"] = tensor_cpu(value).numpy()
        for i, (codes, scales, mask) in enumerate(codec_calls):
            arrays[f"{i}_undelayed_codec_ids"] = tensor_cpu(codes).numpy()
            arrays.update({f"{i}_scale_{j}": tensor_cpu(s).numpy() for j, s in enumerate(scales) if s is not None})
            if mask is not None:
                arrays[f"{i}_codec_padding_mask"] = tensor_cpu(mask).numpy()
        if arrays:
            np.savez_compressed(out / "generated_tokens.npz", **arrays)
        write_json(out / "generation_observers.json",
                   dict(decoder_calls=len(decoder_steps), final_mask_calls=len(delayed_calls),
                        codec_decode_calls=len(codec_calls),
                        codec_scales=[[None if s is None else list(s.shape) for s in row[1]] for row in codec_calls],
                        codec_padding_mask=[None if row[2] is None else list(row[2].shape) for row in codec_calls]))
    require(tuple(native.shape) == (1, 1, 256000), f"Unexpected native waveform shape {tuple(native.shape)}")
    y = tensor_cpu(native.float())[0, 0].numpy()
    write_wav(out / "seed42_native_cuda.wav", y)
    require(len(decoder_steps) == STEPS and len(delayed_calls) == len(codec_calls) == 1,
            "Unexpected native observer call count. Inspect the captured arrays before decoding.")
    codes, scales, mask = codec_calls[0]
    codes, scales, mask = tensor_cpu(codes), [tensor_cpu(s) for s in scales], tensor_cpu(mask)
    alignment = inspect_alignment(*(tensor_cpu(t).numpy() for t in delayed_calls[0]), codes.numpy())
    write_json(out / "alignment.json", alignment)
    if codes.ndim == 4 and codes.shape[:3] == (1, 1, 4) and codes.shape[-1] > 1:
        write_table(out / "token_statistics.csv", token_stats(codes.numpy(), "generated"))
    require(alignment["passed"], "Native delay or token alignment did not pass. Inspect alignment.json.")
    return y, (codes, scales, mask)


def decode(codec, captured, device):
    codes, scales, mask = captured
    # Match the native codec API. The embedded mono checkpoint normally uses [None] for scales.
    audio = codec.decode(codes.to(device), audio_scales=[s.to(device) if s is not None else None for s in scales],
                         padding_mask=None if mask is None else mask.to(device)).audio_values
    require(audio.ndim == 3 and tuple(audio.shape[:2]) == (1, 1), f"Bad codec output shape {tuple(audio.shape)}")
    return tensor_cpu(audio.float())[0, 0].numpy()


def encode_real(codec, prepared, out, torch):
    values = torch.from_numpy(prepared.copy()).to(DEVICE)[None, None, :]
    mask = torch.ones_like(values, dtype=torch.bool)
    encoded = codec.encode(values, padding_mask=mask, bandwidth=2.2, return_dict=True)
    codes = tensor_cpu(encoded.audio_codes)
    scales = [tensor_cpu(s) for s in encoded.audio_scales]
    require(tuple(codes.shape) == (1, 1, 4, 250) and
            bool(torch.all((codes >= 0) & (codes < PAD))), "Invalid real-reference audio codes")
    mask = tensor_cpu(mask)
    np.savez_compressed(out / "real_reference_tokens.npz", codes=codes.numpy(), padding_mask=mask.numpy(),
                        **{f"scale_{i}": s.numpy() for i, s in enumerate(scales) if s is not None})
    write_json(out / "real_reference_codec.json", dict(
        bandwidth_kbps=2.2, shape=list(codes.shape), encoded_device=DEVICE, padding_mask=list(mask.shape),
        scale_shapes=[None if s is None else list(s.shape) for s in scales]))
    return codes, scales, mask


def cuda_preflight(torch):
    from importlib.metadata import version

    expected = {"torch": "2.3.0+cu121", "transformers": "4.38.1", "numpy": "1.26.4",
                "soundfile": "0.12.1", "sentencepiece": "0.2.0", "tokenizers": "0.15.2",
                "huggingface-hub": "0.23.5", "safetensors": "0.4.3"}
    versions = {name: version(name) for name in expected}
    require(versions == expected and platform.python_version() == "3.10.19",
            f"Wrong pinned environment: {platform.python_version()}, {versions}")
    require(platform.system() == "Linux" and torch.cuda.is_available() and torch.version.cuda == "12.1",
            "The pinned diagnostic requires a Linux CUDA session")
    require("T4" in torch.cuda.get_device_name(0), "Select a Kaggle T4 to match the December execution")
    require(torch.backends.cudnn.version() == 8902, f"Unexpected cuDNN: {torch.backends.cudnn.version()}")
    require(os.environ.get("CUBLAS_WORKSPACE_CONFIG") == ":4096:8", "Missing original cuBLAS setting")
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    props = torch.cuda.get_device_properties(0)
    return dict(python=platform.python_version(), platform=platform.platform(), packages=versions,
                cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version(), gpu=props.name,
                visible_gpu_count=torch.cuda.device_count(), vram_bytes=props.total_memory,
                device=DEVICE, device_capability=list(torch.cuda.get_device_capability(0)),
                nvidia_smi=subprocess.getoutput("nvidia-smi --query-gpu=name,driver_version --format=csv,noheader"),
                cudnn_enabled=torch.backends.cudnn.enabled, cpu_threads=torch.get_num_threads(),
                reproducibility=dict(deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),
                                     cudnn_deterministic=torch.backends.cudnn.deterministic,
                                     cudnn_benchmark=torch.backends.cudnn.benchmark,
                                     cuda_matmul_tf32=torch.backends.cuda.matmul.allow_tf32,
                                     cudnn_tf32=torch.backends.cudnn.allow_tf32,
                                     cublas_workspace=os.environ["CUBLAS_WORKSPACE_CONFIG"]))


def loading_checks(model):
    generation = model.generation_config
    decoder = model.config.decoder
    codec = model.audio_encoder.config
    require((generation.bos_token_id, generation.pad_token_id, generation.decoder_start_token_id)
            == (PAD, PAD, PAD), "Unexpected native generation special IDs")
    require(generation.eos_token_id is None and (decoder.vocab_size, decoder.num_codebooks,
            decoder.num_hidden_layers, decoder.hidden_size, decoder.audio_channels) == (2048, 4, 24, 1024, 1),
            "Unexpected model decoder")
    require(type(model.audio_encoder).__name__ == "EncodecModel" and codec.sampling_rate == SAMPLE_RATE
            and codec.audio_channels == 1 and codec.frame_rate == 50 and codec.codebook_size == 2048
            and math.prod(codec.upsampling_ratios) == HOP and not codec.normalize and codec.chunk_length is None
            and 2.2 in codec.target_bandwidths, "Unexpected embedded codec configuration")


def report_audio(out, audio):
    views, folds = {}, {}
    for key, waveform in audio.items():
        views[key], folds[key] = spectral_views(waveform)
    names = (("native_vs_historical", "seed42_native_cuda", "december_seed42"),
             ("native_vs_cuda_redecode", "seed42_native_cuda", "seed42_redecode_cuda"),
             ("generated_cuda_vs_cpu", "seed42_redecode_cuda", "seed42_redecode_cpu"),
             ("real_cuda_vs_cpu", "real_roundtrip_cuda", "real_roundtrip_cpu"),
             ("real_cuda_vs_input", "real_roundtrip_cuda", "real_reference_input"),
             ("real_cpu_vs_input", "real_roundtrip_cpu", "real_reference_input"))
    differences = []
    for name, a, b in names:
        stats_a, stats_b = views[a]["native_rect"], views[b]["native_rect"]
        differences.append(dict(comparison=name, a=a, b=b,
                                **comparison(audio[a], audio[b], folds[a], folds[b], stats_a, stats_b)))
    write_json(out / "spectra.json", dict(views=views, comparisons=differences))
    write_table(out / "waveform_spectra.csv", [dict(clip=key, **views[key]["native_rect"]) for key in audio])
    write_table(out / "waveform_comparisons.csv", differences)
    np.savez_compressed(out / "frame_folds.npz", **folds)
    print("Waveform, spectral, and sample-by-sample comparisons saved.", flush=True)


def run(args):
    import torch
    from transformers import AutoProcessor, MusicgenForConditionalGeneration

    out = args.out
    inputs = Path(__file__).resolve().parent
    environment = cuda_preflight(torch)
    historical = read_json(inputs / "december_seed42.record.json")
    require(historical["settings"] == SETTINGS and historical["seed"] == SEED and historical["condition"] == "baseline"
            and historical["model_revision"] == REVISION and historical["audio_sha256"] == HISTORICAL_WAV_SHA
            and sha(inputs / "december_seed42.wav") == HISTORICAL_WAV_SHA, "Original baseline receipt check failed")
    spectral_self_test()
    audio = dict(december_seed42=load_wav(inputs / "december_seed42.wav", 256000),
                 real_reference_input=load_wav(inputs / "real_reference_32k.wav", 160000))
    model_root, source, model_hashes, metadata = resolve_model(
        args.model_path, args.allow_kaggle_download, args.metadata_cache)
    provenance = dict(
        environment=environment, model=MODEL, revision=REVISION, snapshot_source=source,
        snapshot_path=str(model_root), snapshot_files_sha256=model_hashes, pinned_hub_metadata=metadata,
        input_manifest_sha256=sha(inputs / "input_manifest.json"), diagnostic_source_sha256=sha(Path(__file__)),
        original_wav_sha256=HISTORICAL_WAV_SHA, prompt=PROMPT, seed=SEED, dtype="float32",
        attn_implementation="eager", settings=SETTINGS)
    write_json(out / "provenance.json", provenance)

    model = MusicgenForConditionalGeneration.from_pretrained(
        str(model_root), local_files_only=True, use_safetensors=True,
        torch_dtype=torch.float32, attn_implementation="eager").eval().to(DEVICE)
    model.requires_grad_(False)
    processor = AutoProcessor.from_pretrained(str(model_root), local_files_only=True)
    batch = processor(text=[PROMPT], padding=True, return_tensors="pt").to(DEVICE)
    loading_checks(model)
    require(all(p.dtype == torch.float32 and str(p.device) == DEVICE for p in model.parameters()),
            "Model parameters are on an unexpected dtype or device")
    provenance["snapshot_generation_config"] = read_json(model_root / "generation_config.json")
    provenance["loaded_generation_config"] = model.generation_config.to_dict()
    provenance["processor_output"] = {name: tensor_cpu(values).tolist() for name, values in batch.items()}
    write_json(out / "provenance.json", provenance)

    with torch.inference_mode():
        random.seed(SEED)
        np.random.seed(SEED)
        torch.manual_seed(SEED)
        torch.cuda.manual_seed_all(SEED)
        torch.cuda.reset_peak_memory_stats(0)
        started = time.monotonic()
        write_json(out / "status.json", dict(state="generating", generation_attempts=1))
        audio["seed42_native_cuda"], generated = capture_generation(model, batch, out, torch)
        write_json(out / "generation_receipt.json",
                   dict(elapsed_seconds=time.monotonic() - started, peak_cuda_bytes=torch.cuda.max_memory_allocated(0),
                        generated_wav_sha256=sha(out / "seed42_native_cuda.wav"), original_wav_sha256=HISTORICAL_WAV_SHA,
                        wav_file_matches_original=sha(out / "seed42_native_cuda.wav") == HISTORICAL_WAV_SHA))
        codec = model.audio_encoder
        del model
        real = encode_real(codec, audio["real_reference_input"], out, torch)
        write_table(out / "token_statistics.csv", token_stats(generated[0].numpy(), "generated")
                    + token_stats(real[0].numpy(), "real_reference"))
        for device, label in ((DEVICE, "cuda"), ("cpu", "cpu")):
            codec.to(device)
            for name, token_data, n in (("seed42_redecode", generated, 256000), ("real_roundtrip", real, 160000)):
                key = f"{name}_{label}"
                audio[key] = decode(codec, token_data, device)
                require(len(audio[key]) == n, f"Unexpected number of samples in {key}")
                write_wav(out / (key + ".wav"), audio[key])
    write_wav(out / "real_reference_input.wav", audio["real_reference_input"])
    report_audio(out, audio)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="Preflight-created empty run directory")
    parser.add_argument("--metadata-cache", type=Path, required=True)
    parser.add_argument("--model-path", default="")
    parser.add_argument("--allow-kaggle-download", action="store_true")
    args = parser.parse_args()
    require(args.out.is_dir() and not (args.out / "status.json").exists(), "Use a fresh run directory")
    write_json(args.out / "status.json", dict(state="preflight", generation_attempts=0))
    try:
        run(args)
    except Exception as exc:
        previous = read_json(args.out / "status.json")
        write_json(args.out / "status.json", dict(state="failed", last_stage=previous["state"],
                                                 generation_attempts=previous["generation_attempts"], error=repr(exc)))
        raise
    else:
        write_json(args.out / "status.json", dict(state="complete", generation_attempts=1))


if __name__ == "__main__":
    main()
