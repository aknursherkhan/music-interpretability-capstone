"""Extract delayed, unconditional MusicGen residual streams from real FMA audio."""

from __future__ import annotations
import argparse, hashlib, io, json, logging, math, time
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
import torch
from scipy.signal import resample_poly
from transformers import MusicgenForConditionalGeneration
from transformers.modeling_outputs import BaseModelOutput


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("outputs/hf_sae_pilot/20260923_core"))
    ap.add_argument("--max-tracks", type=int, default=80)
    ap.add_argument("--seconds", type=float, default=4)
    ap.add_argument("--budget-seconds", type=float, default=3300)
    args = ap.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    (out / "clips").mkdir(exist_ok=True)
    (out / "per_track").mkdir(exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(message)s",
        handlers=[logging.StreamHandler(), logging.FileHandler(out / "extraction.log")],
    )
    log = logging.getLogger(__name__)
    torch.set_num_threads(4)
    torch.manual_seed(42)
    rng = np.random.default_rng(42)
    shard = out / "fma_shard0.parquet"
    pf = pq.ParquetFile(shard)
    schema = json.loads(pf.schema_arrow.metadata[b"huggingface"])
    features = schema["info"]["features"]
    genre_names = features["genres"]["feature"]["names"]
    (out / "dataset_schema.json").write_text(json.dumps(schema, indent=2))
    rows = pf.read().to_pylist()
    # Randomized one-track-per-artist first pass prevents a few albums dominating a small pilot.
    order = rng.permutation(len(rows))
    seen = set()
    candidates = []
    for i in order:
        artist = rows[i]["artist_url"] or rows[i]["artist"]
        if artist not in seen:
            candidates.append(int(i))
            seen.add(artist)
    candidates += [int(i) for i in order if int(i) not in set(candidates)]
    log.info("Loaded %d rows; %d distinct artists; loading MusicGen", len(rows), len(seen))
    t0 = time.perf_counter()
    model = MusicgenForConditionalGeneration.from_pretrained(
        "facebook/musicgen-small", local_files_only=True
    ).eval()
    cfg = model.config.decoder
    assert cfg.hidden_size == 1024 and cfg.num_codebooks == 4
    empty = BaseModelOutput(
        last_hidden_state=torch.zeros(1, 1, model.text_encoder.config.hidden_size)
    )
    config = {
        "seed": 42,
        "model": "facebook/musicgen-small",
        "model_commit": getattr(model.config, "_commit_hash", None),
        "layers": [6, 12],
        "decoder_layers": cfg.num_hidden_layers,
        "d_in": cfg.hidden_size,
        "device": "cpu",
        "dtype": "float32",
        "torch_threads": 4,
        "seconds": args.seconds,
        "excerpt_start_s": 5.0,
        "sample_rate": 32000,
        "conditioning": "unconditional: zero encoder states and zero text attention mask",
        "pattern": "BOS prepended; HF build_delay_pattern_mask; only all-codebook-real positions retained",
        "layer_semantics": "hidden_states[L] after L blocks for L<24; block L-1 zero-based",
        "source": "benjamin-paine/free-music-archive-small",
        "source_shard": shard.name,
        "sampling": "seeded random order, one per artist first, within shard0 only; convenience subset, not representative FMA sample",
        "max_tracks": args.max_tracks,
        "extraction_budget_s": args.budget_seconds,
        "genre_semantics": "multilabel class indices decoded using embedded Hugging Face schema; NOT original FMA genre IDs or eight-way genre_top",
        "audio_time_semantics": "relative to distributed 30-s FMA excerpt; codebook0 latest observed codec-frame start, approximate; other codebooks lag by up to 60ms; EnCodec receptive field is nonlocal",
    }
    (out / "extraction_config.json").write_text(json.dumps(config, indent=2))
    a6 = []
    a12 = []
    metadata = []
    timings = []
    target = 3
    offset = 0
    extraction_start = time.perf_counter()
    for candidate in candidates:
        if len(metadata) >= target:
            break
        if len(metadata) >= 3 and time.perf_counter() - extraction_start > args.budget_seconds:
            break
        row = rows[candidate]
        track = Path(row["audio"]["path"]).stem
        tick = time.perf_counter()
        try:
            with sf.SoundFile(io.BytesIO(row["audio"]["bytes"])) as audio:
                sr = audio.samplerate
                audio.seek(int(5 * sr))
                y = audio.read(int(args.seconds * sr), dtype="float32", always_2d=True).mean(axis=1)
            if len(y) != int(args.seconds * sr):
                raise ValueError("Excerpt too short")
            divisor = math.gcd(sr, 32000)
            y = resample_poly(y, 32000 // divisor, sr // divisor).astype("float32")
            assert np.isfinite(y).all()
            with torch.inference_mode():
                codes = model.audio_encoder.encode(
                    torch.from_numpy(y).reshape(1, 1, -1)
                ).audio_codes[0]
                prompt = torch.cat(
                    [torch.full_like(codes[:, :, :1], cfg.bos_token_id), codes], dim=-1
                ).reshape(4, -1)
                _, pattern = model.decoder.build_delay_pattern_mask(
                    prompt, cfg.pad_token_id, max_length=codes.shape[-1] + 4
                )
                assert (pattern >= 0).all()
                keep = (pattern < cfg.vocab_size).all(dim=0)
                positions = torch.where(keep)[0]
                outputs = model(
                    encoder_outputs=empty,
                    attention_mask=torch.zeros(1, 1, dtype=torch.long),
                    decoder_input_ids=pattern,
                    output_hidden_states=True,
                    use_cache=False,
                    return_dict=True,
                )
                h6 = outputs.decoder_hidden_states[6][0, keep].float().numpy().copy()
                h12 = outputs.decoder_hidden_states[12][0, keep].float().numpy().copy()
                assert h6.shape == (int(codes.shape[-1]) - 3, 1024)
                assert np.isfinite(h6).all() and np.isfinite(h12).all()
                times = 5 + (positions.numpy() - 1) / float(model.audio_encoder.config.frame_rate)
                del outputs
            sf.write(out / "clips" / f"{track}.wav", y, 32000, subtype="PCM_16")
            np.savez(
                out / "per_track" / f"{track}.npz",
                layer6=h6,
                layer12=h12,
                times_s=times,
                delayed_positions=positions.numpy(),
            )
            meta = {
                "track_id": track,
                "source_row": candidate,
                "artist": row["artist"],
                "artist_url": row["artist_url"],
                "title": row["title"],
                "url": row["url"],
                "genre_indices": row["genres"],
                "genre_labels": [genre_names[j] for j in row["genres"]],
                "license_index": row["license"],
                "license_label": features["license"]["names"][row["license"]],
                "token_start": offset,
                "token_end": offset + len(h6),
                "token_count": len(h6),
                "excerpt_start_s": 5,
                "excerpt_duration_s": len(y) / 32000,
                "rms": float(np.sqrt(np.mean(y * y))),
                "source_audio_sha256": hashlib.sha256(row["audio"]["bytes"]).hexdigest(),
                "extraction_s": time.perf_counter() - tick,
            }
            a6.append(h6)
            a12.append(h12)
            metadata.append(meta)
            offset += len(h6)
            timings.append(meta["extraction_s"])
            (out / "tracks.json").write_text(json.dumps(metadata, indent=2))
            log.info(
                "Track %d/%d %s shape=%s time=%.2fs",
                len(metadata),
                target,
                track,
                h6.shape,
                timings[-1],
            )
            if len(metadata) == 3:
                conservative = max(timings) * 1.25
                target = min(args.max_tracks, max(3, int(args.budget_seconds / conservative)))
                benchmark = {
                    "three_track_seconds": timings.copy(),
                    "conservative_seconds_per_track": conservative,
                    "chosen_tracks": target,
                    "budget_s": args.budget_seconds,
                }
                (out / "benchmark.json").write_text(json.dumps(benchmark, indent=2))
                log.info("Benchmark %s", benchmark)
        except Exception:
            log.exception("Skipping failed track %s", track)
    if len(metadata) < 3:
        raise RuntimeError("Fewer than three usable tracks")
    np.savez(
        out / "activations.npz",
        layer6=np.concatenate(a6),
        layer12=np.concatenate(a12),
        track_ids=np.repeat(
            [m["track_id"] for m in metadata], [m["token_count"] for m in metadata]
        ),
        boundaries=np.array([[m["token_start"], m["token_end"]] for m in metadata]),
        clip_mean_layer6=np.stack([a.mean(0) for a in a6]),
        clip_mean_layer12=np.stack([a.mean(0) for a in a12]),
    )
    config.update(
        actual_tracks=len(metadata),
        activation_vectors=offset,
        total_runtime_s=time.perf_counter() - t0,
        extraction_runtime_s=time.perf_counter() - extraction_start,
    )
    (out / "extraction_config.json").write_text(json.dumps(config, indent=2))
    log.info("COMPLETE: %d tracks, %d vectors", len(metadata), offset)


if __name__ == "__main__":
    main()
