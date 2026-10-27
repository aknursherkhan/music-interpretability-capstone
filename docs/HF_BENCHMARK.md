# HF 30-second benchmark

Historical protocol or engineering report. Current completion status and subsequent decisions are documented in [RESEARCH_STATUS.md](RESEARCH_STATUS.md).

Run from the repository using the existing model environment and locally cached
pinned `facebook/musicgen-small` checkpoint:

```sh
.venv-capstone/bin/python -m capstone.hf_benchmark \
  --audio-root /path/to/existing/smoke/audio \
  --run-root /path/to/new/runs
```

`MUSIC_AUDIO_ROOT` and `MUSIC_RUN_ROOT` can supply the paths. The command checks
all ten source hashes from `configs/smoke_tracks.json` before loading the model.
No downloads or training occur. Outputs must be outside the repository and
separate from inputs. Each run gets a new directory; earlier results stay intact.
The original `capstone.smoke` command retains its ten-second defaults.

## Protocol

- Decode the complete audio, average stereo to mono, and resample to 32 kHz
  float32. Keep the first 960,000 samples if longer. Right-pad with zeros if
  shorter by at most 1,600 samples (50 ms), including exactly 1,600. Greater
  shortfalls, silent excerpts, empty or nonfinite inputs fail. Never replace a
  failed track. Final input is exactly 960,000 samples (30.000 s), starting at t=0.
- Per-track provenance records `original_decoded_samples` as native-rate frames
  (samples per channel), `original_sample_rate`, `original_channels`,
  `original_resampled_samples` before trimming/padding, `trim_samples`,
  `pad_samples`, and `pad_duration_ms` at 32 kHz.
- Batch size one; float32 full 24-block decoder; CPU EnCodec.
- `--device auto` chooses MPS when available, otherwise CPU. Explicit `mps`
  fails if unavailable. CPU runs are labeled code-path validation only.
- Layers 2, 6, 12, 18, 22 hook outputs of blocks 1, 5, 11, 17, 21.
  The first full-length track validates every hooked position by exact comparison
  with the corresponding Hugging Face `hidden_states` entry in the same forward
  pass. This also warms the model. Timed passes use selective hooks only.
- Reuses the verified core's codebook delays, zero text conditioning, and keeps
  only positions containing real tokens in every codebook. No activation
  normalization is applied. Neither 497 nor any other sequence length is assumed.

## Report

`report.json` includes the mapping evidence, actual decoder and retained sequence
lengths, per-layer shape and float32 dtype, float16 quantization error, per-track
preprocessing/EnCodec/decoder-with-CPU-transfer timings, mean/median per-track
runtime, padded-track count, total padding samples, cohort total, and total
runtime including loading and mapping/warm-up. MPS is synchronized at timing
boundaries. Per-track totals also include activation validation; disk/provenance
setup and final report writing are outside total runtime.

Storage estimates use the mean observed retained element count × two bytes,
separately for each layer and all five, scaled to 25,000 and 106,574 tracks.
They report bytes, decimal GB, and binary GiB. These are raw float16 estimates,
excluding container/filesystem overhead. Activations are validated then discarded;
this benchmark does not create a dataset cache. CPU timings should not be used
as MPS performance estimates.

The report and copied source/config files record the exact uncommitted code,
Git state, manifest, model revision, and package versions. A failed run writes a
partial report with its error and any completed tracks.

## CPU tests

```sh
.venv-capstone/bin/python -m unittest discover -s tests -v
```

The mapping test uses a tiny randomly initialized 24-block HF decoder on CPU;
it needs no checkpoint or network. Real-checkpoint mapping is independently
required at the start of every benchmark run.

## Initial local validation (2026-09-28)

The real checkpoint on MPS passed all five mapping checks with zero absolute
error. Track 000005 produced decoder length 1504 and retained shape
`(1497, 1024)` in float32 at every selected layer; its measured pass took 5.38 s.
The run then failed the strict duration check on track 000141. Seven cohort
files decode to 29.976575964 s; only 000005, 001082, and 001102 reach 30.0 s.
This initial run used strict rejection. The approved 50 ms right-padding rule
above supersedes it; track substitution remains prohibited.

Local validation used installed PyTorch 2.3.0 and Transformers 4.38.1 from the
`musicdiscovery` Conda environment, with the project's NumPy 1.26.4 exposed
through a temporary import path. Some files in `.venv-capstone` were offloaded
by macOS and stalled imports. No environments or dependencies were modified.

## Completed padded-cohort validation (2026-09-28)

Run `hf-30s-20260928T161410Z-02beafe1` passed all ten tracks on MPS.
All five mapping checks matched exactly. Every track produced decoder length
1504 and retained `(1497, 1024)` float32 arrays at all five layers. Sequence
length remains measured at runtime rather than hard-coded.

Seven tracks received 749 zero samples each (23.40625 ms); the other three
were trimmed by 87 samples after resampling. All final inputs had 960,000
samples. All original track identities and source hashes were preserved.

Mean per-track runtime was 8.056 s; median 6.795 s; measured cohort total
80.559 s. Total including model loading and mapping/warm-up was 109.916 s.
Individual runtimes ranged from 5.579 to 11.987 s. The JSON report contains
per-track timing breakdowns and all preprocessing provenance.

Raw float16 storage estimates: FMA-medium 76.646 GB per layer / 383.232 GB
for five; FMA-large 326.741 GB per layer / 1,633.703 GB for five.
All 21 CPU tests and diff checks passed. No commit was made.
