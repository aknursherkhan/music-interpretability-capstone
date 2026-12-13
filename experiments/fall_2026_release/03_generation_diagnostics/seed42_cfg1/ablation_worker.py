
import random
import sys
import time
from pathlib import Path
from unittest.mock import patch

baseline, run, inputs, metadata_path = map(Path, sys.argv[1:])
sys.path.insert(0, str(inputs))
import diagnostic as d
import numpy as np
import torch
from transformers import AutoProcessor, MusicgenForConditionalGeneration


def verified_baseline():
    index = d.read_json(baseline / "bundle_manifest.json")
    d.require(index["input_manifest_sha256"] == d.sha(inputs / "input_manifest.json"),
              "CFG=3 run used a different input manifest")
    names = ("status.json", "provenance.json", "generation_receipt.json",
             "seed42_native_cuda.wav", "generated_tokens.npz", "alignment.json")
    result = baseline / "results"
    hashes = {}
    for name in names:
        file = result / name
        receipt = index["files"][f"results/{name}"]
        hashes[name] = d.sha(file)
        d.require(file.stat().st_size == receipt["bytes"] and hashes[name] == receipt["sha256"],
                  f"CFG=3 result does not match its saved manifest: {name}")
    d.require(d.read_json(result / "status.json") == {"state": "complete", "generation_attempts": 1},
              "Expected the completed, single-attempt CFG=3 baseline")
    provenance = d.read_json(result / "provenance.json")
    d.require(provenance["settings"] == d.SETTINGS and d.SETTINGS["guidance_scale"] == 3.0
              and provenance["seed"] == d.SEED == 42 and provenance["prompt"] == d.PROMPT == "Simple melody"
              and provenance["model"] == d.MODEL and provenance["revision"] == d.REVISION
              and provenance["dtype"] == "float32" and provenance["attn_implementation"] == "eager"
              and provenance["input_manifest_sha256"] == index["input_manifest_sha256"]
              and provenance["diagnostic_source_sha256"] == d.sha(inputs / "diagnostic.py"),
              "CFG=3 provenance differs from the frozen baseline configuration")
    receipt = d.read_json(result / "generation_receipt.json")
    d.require(receipt["generated_wav_sha256"] == hashes["seed42_native_cuda.wav"]
              and provenance["original_wav_sha256"] == receipt["original_wav_sha256"] == d.HISTORICAL_WAV_SHA,
              "CFG=3 waveform receipt does not agree")
    wave = d.load_wav(result / "seed42_native_cuda.wav", 256000)
    history = d.load_wav(inputs / "december_seed42.wav", 256000)
    d.require(np.array_equal(wave, history), "CFG=3 waveform does not match historical samples")
    with np.load(result / "generated_tokens.npz", allow_pickle=False) as archive:
        codes = archive["0_undelayed_codec_ids"]
        alignment = d.inspect_alignment(archive["0_delayed_ids"], archive["0_delay_mask"],
                                        archive["0_masked_ids"], codes)
    d.require(alignment["passed"] and alignment == d.read_json(result / "alignment.json"),
              "Saved CFG=3 token alignment did not verify")
    return provenance, wave, codes, hashes


def compare_outputs(cfg3_wave, cfg3_codes, cfg1_wave, cfg1_codes):
    views, folds = {}, {}
    waves = {"cfg3_baseline": cfg3_wave, "cfg1_ablation": cfg1_wave}
    for label, waveform in waves.items():
        views[label], folds[label] = d.spectral_views(waveform)
    old = views["cfg3_baseline"]["native_rect"]
    new = views["cfg1_ablation"]["native_rect"]
    delta = d.comparison(cfg1_wave, cfg3_wave, folds["cfg1_ablation"], folds["cfg3_baseline"], new, old)
    d.write_json(run / "spectra.json", dict(views=views, cfg1_minus_cfg3=delta))
    d.write_table(run / "waveform_spectra.csv", [dict(clip=label, **view["native_rect"]) for label, view in views.items()])
    d.write_table(run / "waveform_comparisons.csv", [dict(comparison="cfg1_minus_cfg3", **delta)])
    np.savez_compressed(run / "frame_folds.npz", **folds)

    cfg3 = d.token_stats(cfg3_codes, "cfg3_baseline")
    cfg1 = d.token_stats(cfg1_codes, "cfg1_ablation")
    d.write_table(run / "token_statistics.csv", cfg3 + cfg1)
    comparisons = []
    for codebook, (a, b) in enumerate(zip(cfg3, cfg1, strict=True)):
        row = dict(codebook=codebook, frames=a["frames"],
                   identical_token_fraction=float(np.mean(cfg1_codes[0, 0, codebook] == cfg3_codes[0, 0, codebook])))
        for field in ("entropy_bits", "unique_ids", "top_token_fraction", "adjacent_repeat_fraction",
                      "run_median_frames", "run_p95_frames", "run_max_frames"):
            row.update({f"cfg3_{field}": a[field], f"cfg1_{field}": b[field],
                        f"cfg1_minus_cfg3_{field}": b[field] - a[field]})
        comparisons.append(row)
    d.write_table(run / "token_comparisons.csv", comparisons)
    for label, stats in (("CFG=3", old), ("CFG=1", new)):
        print(f"{label} peak: {stats['peak_hz']} Hz; power below 60 Hz: {stats['power_below_60_pct']}%", flush=True)


def main():
    previous, cfg3_wave, cfg3_codes, hashes = verified_baseline()
    env = d.cuda_preflight(torch)
    d.require(env == previous["environment"], "Current measured runtime differs from the verified CFG=3 run")
    d.spectral_self_test()

    # Directly verify the same local snapshot against the saved pinned metadata. No Hub resolution.
    cached = d.read_json(metadata_path)
    d.require(cached == dict(repo=d.MODEL, revision=d.REVISION, files=previous["pinned_hub_metadata"])
              and set(cached["files"]) == set(d.FILES), "Verified snapshot metadata is missing or inconsistent")
    root = Path(previous["snapshot_path"])
    snapshot_hashes = d.check_snapshot(root, cached["files"])
    d.require(snapshot_hashes == previous["snapshot_files_sha256"]
              and snapshot_hashes["model.safetensors"] == d.WEIGHT_SHA,
              "The current snapshot does not match the verified CFG=3 snapshot")
    model = MusicgenForConditionalGeneration.from_pretrained(
        str(root), local_files_only=True, use_safetensors=True,
        torch_dtype=torch.float32, attn_implementation="eager").eval().to(d.DEVICE)
    model.requires_grad_(False)
    processor = AutoProcessor.from_pretrained(str(root), local_files_only=True)
    batch = processor(text=[d.PROMPT], padding=True, return_tensors="pt").to(d.DEVICE)
    d.loading_checks(model)
    d.require(all(p.dtype == torch.float32 and str(p.device) == d.DEVICE for p in model.parameters()),
              "Model parameters are on an unexpected dtype or device")
    config = model.generation_config.to_dict()
    processor_output = {name: d.tensor_cpu(values).tolist() for name, values in batch.items()}
    d.require(config == previous["loaded_generation_config"] and processor_output == previous["processor_output"],
              "Loaded model defaults or prompt tokenization differ from the CFG=3 run")

    settings = dict(d.SETTINGS, guidance_scale=1.0)
    d.require({k for k, v in settings.items() if v != previous["settings"][k]} == {"guidance_scale"},
              "CFG ablation would change more than guidance_scale")
    d.write_json(run / "provenance.json", dict(
        run_id=run.name, condition="unsteered_cfg1", baseline_run=str(baseline),
        baseline_bundle_manifest_sha256=d.sha(baseline / "bundle_manifest.json"),
        baseline_result_sha256=hashes, baseline_matches_historical_samples=True,
        environment=env, model=d.MODEL, revision=d.REVISION, snapshot_path=str(root),
        snapshot_files_sha256=snapshot_hashes, pinned_hub_metadata=cached["files"],
        loaded_generation_config=config, seed=d.SEED, prompt=d.PROMPT, dtype="float32",
        attn_implementation="eager", processor_output=processor_output, settings=settings,
        baseline_settings=previous["settings"], changed_parameters={"guidance_scale": [3.0, 1.0]},
        input_manifest_sha256=d.sha(inputs / "input_manifest.json"),
        diagnostic_sha256=d.sha(inputs / "diagnostic.py"),
        ablation_worker_sha256=d.sha(Path(__file__))))

    with torch.inference_mode(), patch.dict(d.SETTINGS, {"guidance_scale": 1.0}):
        random.seed(d.SEED)
        np.random.seed(d.SEED)
        torch.manual_seed(d.SEED)
        torch.cuda.manual_seed_all(d.SEED)
        torch.cuda.reset_peak_memory_stats(0)
        started = time.monotonic()
        d.write_json(run / "status.json", dict(state="generating", generation_attempts=1))
        cfg1_wave, captured = d.capture_generation(model, batch, run, torch)
        d.write_json(run / "generation_receipt.json", dict(
            elapsed_seconds=time.monotonic() - started, peak_cuda_bytes=torch.cuda.max_memory_allocated(0),
            generated_wav_sha256=d.sha(run / "seed42_native_cuda.wav"), guidance_scale=1.0))
    compare_outputs(cfg3_wave, cfg3_codes, cfg1_wave, captured[0].numpy())


status = run / "status.json"
d.write_json(status, dict(state="preflight", generation_attempts=0))
try:
    main()
except BaseException as exc:
    previous = d.read_json(status)
    d.write_json(status, dict(state="failed", last_stage=previous["state"],
                             generation_attempts=previous["generation_attempts"], error=repr(exc)))
    raise
else:
    d.write_json(status, dict(state="complete", generation_attempts=1))
