# Official FMA subset manifests

## Inspection and provenance

The authoritative local input is `experiments/hf_sae_verified/tracks.csv`, a
248 MiB copy of `tracks.csv` from the official `fma_metadata.zip`. The old
`prepare_official.py` records that archive URL and parses the two-level header.
The local file contains 106,574 metadata rows. Selecting only `('set', 'subset')
== 'small'` gives **8,000 tracks: 6,400 training, 800 validation, 800 test**.
All three artist-ID intersections are empty; each of eight top genres has 1,000
tracks. These are measured metadata properties, not counts inferred from audio.

The reviewed local `tracks.csv` SHA-256 is:

```text
f73260fd112b8cd42bcd4f7c8918fc66b19d9d4c7b97f4faedce524b59e95d6b
```

Both `tracks.csv` and `genres.csv` are **ignored local files, not Git-tracked
assets**. Fresh clones must supply metadata explicitly. `genres.csv` provides
the genre hierarchy; membership, `genre_top`, artist IDs, and splits come directly
from `tracks.csv`. The tracked `original_verified_genres.csv` covers the pilot
and is not a population definition. No old experimental module is imported.

The [official FMA release](https://github.com/mdeff/fma#data) documents the
[metadata archive](https://os.unil.cloud.switch.ch/fma/fma_metadata.zip) and
[audio archive](https://os.unil.cloud.switch.ch/fma/fma_small.zip).
The release publishes SHA-1 archive checksums (metadata:
`f0df49ffe5f2a6008d7dc83c6915b31835dfe733`; small audio:
`ade154f733639d52e35e32f5593efe5be76c6d70`). Verify downloaded archives against
the release before unpacking. The reviewed CSV fingerprint identifies the local
copy; its archive transfer was not independently reverified in this task.
The builder records the input fingerprint and whether it matches that copy.
A different CSV must still satisfy strict population/schema checks; review its
provenance before treating it as the same dataset release.

### FMA-medium metadata audit (2026-09-29)

The same local CSV above was read in full and its SHA-256 matched the reviewed
fingerprint. Its 106,574 rows have exclusive subset labels: 8,000 `small`,
17,000 `medium`, and 81,574 `large`. Following the
[official nested-subset selection](https://github.com/mdeff/fma/blob/master/usage.ipynb),
medium membership is **`set.subset` in `{small, medium}`**, giving the nominal
**25,000 tracks**. Selecting only rows labeled `medium` would omit 8,000 tracks.
Membership and split labels come from each metadata row; expected counts are
release validation invariants, never instructions to sample or reassign tracks.

| Official split | Tracks | Unique artist IDs |
| --- | ---: | ---: |
| training | 19,922 | 4,499 |
| validation | 2,505 | 531 |
| test | 2,573 | 515 |
| Total | 25,000 | 5,545 |

Pairwise artist-ID intersections: training/validation **0**, training/test **0**,
validation/test **0**. Every selected row has an artist ID and top genre.
Artist separation is measured by catalog ID; it does not establish that aliases
or collaborations cannot link artists across splits.

Expected audio identity is `fma_medium.zip`, member
`fma_medium/NNN/NNNNNN.mp3`. The official release lists its archive SHA-1 as
`c67b69ea232021025fca9231fc1c7c1a063ab50b`. This audit did not download or inspect
that archive, check audio paths, or decode audio. **Audio-present, missing,
corrupt, and decode-success counts are unknown**, not zero. All 25,000 manifest
rows remain `download_status=not_checked`, `decode_status=not_attempted`, and
`validation_status=not_checked`, with null audio hashes and measured properties.
Metadata durations do not prove the duration of distributed clips. CSV and
builder SHA-256 hashes identify the inputs/code; snapshot filenames hash the
serialized output. Archive URLs/member paths express expected provenance, not
verified local audio availability or archive authenticity.

The minimal input is the official `fma_metadata/tracks.csv` (this copy is
260,414,445 bytes, approximately 248 MiB). If absent, supply that file from the
[official metadata archive](https://os.unil.cloud.switch.ch/fma/fma_metadata.zip)
(342 MiB compressed according to the release); no audio archive, features table,
or genre table is needed for this audit. The tool never downloads inputs.

### Reuse decisions

- Retain the official two-level header interpretation, numeric track IDs,
  archive member naming, official split labels, and the principles of hashing
  and atomic publication. Implement these independently with standard-library
  CSV parsing; no pandas, HF, Torch, or model dependency is needed for inventory.
- `experiments/hf_sae_verified/prepare_official.py` samples 140/30/30 per genre,
  excludes all 75 pilot IDs, randomizes artists and track order, renames training
  to train, and writes successful downloads to a reduced list. Do not reuse it
  as the dataset definition. Its range downloader has assert-based response/CRC
  checks and fixed ZIP-header assumptions; this builder does not download.
- `sae_components/fma_dataset_from_hf.py` loads the HF dataset, shuffles it,
  makes an 80/20 split, and filters decode failures. `conf/dataset/fma-small.yaml`
  specifies 7,926 samples. Neither describes the official 8,000-row population.
  The activation store, cache entry point, and sample collection script also
  use HF loading; they are not dependencies of this builder.
- The pilot uses a single HF parquet shard and convenience sampling. Verified
  extraction and `capstone/smoke.py` retain a 5–15s crop, silence/length checks,
  HF delayed-codebook behavior, two-layer/497-token assumptions, and legacy
  paths or deadlines. These do not carry forward to Experiment V1.
- The frozen Experiment V1 files agree with the inspected metadata. They remain
  unchanged. This manifest does not establish a successfully extracted cohort.

## Run locally

From the repository root (Python 3.10; existing locked environment):

```sh
.venv-capstone/bin/python -m capstone.fma_manifest \
  --subset medium \
  --metadata experiments/hf_sae_verified/tracks.csv \
  --output-dir /absolute/path/outside-repo/manifests
```

Use `--subset small` for the original small inventory. Omitting `--subset`
also retains small behavior. The Python functions `load_population`,
`validate_rows`, and `build_manifest` accept the same keyword (`subset="small"`
by default). Supported selections are `small` and `medium`; `large` is not
exposed because its metadata requirements need separate validation.

Inventory an already unpacked archive by passing its **`fma_medium` directory**:

```sh
.venv-capstone/bin/python -m capstone.fma_manifest \
  --subset medium \
  --metadata /absolute/path/fma_metadata/tracks.csv \
  --audio-root /absolute/path/fma_medium \
  --decode \
  --output-dir /absolute/path/manifests
```

Default layout is `AUDIO_ROOT/000/000002.mp3`. Use `--layout flat` only for a
preexisting flat directory (`AUDIO_ROOT/000002.mp3`). There is no fallback search
that could silently choose a different copy. Paths are explicit and expanded.
Metadata-only mode needs only the Python standard library. `--decode` requires
NumPy and SoundFile (already in `pyproject.toml`); libsndfile must support MP3.
Missing decoder dependencies abort the run instead of marking every track bad.

## Colab

Check out the updated `hf-capstone-v1`, make the official metadata and optionally unpacked
audio available under `/content`, and run from the checkout:

```python
!pip install numpy==1.26.4 soundfile==0.13.1
!python -m capstone.fma_manifest --subset medium --metadata /content/fma_metadata/tracks.csv --audio-root /content/fma_medium --decode --output-dir /content/fma-manifests
```

Use local `/content` storage for atomic snapshot creation, then copy completed
JSON files to durable storage. Drive/FUSE mounts may not support the hard links
and directory fsync used for publication. No full archive download is required
for tests or metadata-only operation.

## Schema (JSON, version 1)

The JSON envelope records metadata path/hash/archive/member, reviewed-copy
match, builder source SHA-256, audio root/layout, decoder versions (when used),
the selected `dataset` (`fma-small` or `fma-medium`), split counts, and a `tracks` table sorted by six-digit `track_id`.
JSON `null` means unavailable or not measured; it never means zero.

| Row field | Meaning |
| --- | --- |
| `track_id` | Six ASCII digits, stable join key |
| `official_split` | Exact `training`, `validation`, or `test` value |
| `artist_id`, `genre_top` | Official metadata values; required |
| `metadata_duration_seconds` | Catalog duration from `track.duration`, which can describe the full song; nullable |
| `source_archive`, `archive_member` | Expected official archive URL and `fma_<subset>/NNN/NNNNNN.mp3` member (including small-labeled tracks in a medium inventory) |
| `local_audio_path` | Absolute path to an observed file; null when absent/uninspected |
| `download_status` | `not_checked`, `missing`, `present`, or `read_error`; presence is observed, not a claim this tool downloaded it |
| `audio_sha256` | SHA-256 of the complete local source bytes, including corrupt audio when readable |
| `decode_status` | `not_attempted`, `passed`, or `failed` |
| `original_duration_seconds` | Native decoded clip duration before any preprocessing; null if not decoded successfully |
| `sample_rate_hz`, `channels` | Native decoded properties; nullable |
| `validation_status` | `not_checked`, `passed`, or `failed` for source audio only |
| `failure_reason` | Stable failure category, with exception class for decode errors; null otherwise |

Hashing alone leaves validation `not_checked`. Decode validation streams every
frame in bounded blocks and requires finite, nonempty audio with the declared
frame count. Short and silent audio remain valid. No 30-second shape is enforced
here: padding, cropping, mono conversion, and resampling belong to extraction.
Passing libsndfile validation is not proof of archive authenticity or a promise
that another decoder will behave identically. The expected archive identity is
provenance, not a remotely verified per-track checksum.

## Determinism, restart behavior, and failures

Population validation happens before audio inspection. Duplicate IDs, malformed
headers/rows, unknown subset labels, missing required labels/artist IDs, unexpected
split counts for the selected subset, or
artist overlap abort publication. Audio failures retain their original row and
split. Output contains no randomized order or timestamps. Identical inputs,
paths, builder, and decoder versions produce identical bytes and filenames.

Completed files are named `fma-<subset>-<manifest SHA-256>.json`. The builder writes
and fsyncs a unique temporary file, atomically hard-links it to its final name,
and fsyncs the directory. It does not overwrite existing snapshots. Concurrent
identical publications reuse the same validated bytes; an existing corrupt
snapshot is an error. Inputs and repository storage cannot be output locations.

Re-run the same command after interruption. Every track is rehashed/rechecked;
there is no trusted completion marker or stale decode cache. An interruption
before publication leaves no completed new snapshot (a hard kill may leave a
hidden temporary file, which is ignored). Prior completed snapshots remain
intact. Changed failure/success observations produce a new snapshot, so earlier
failure states survive. Identical repeat attempts collapse to one snapshot;
this is not a chronological attempt log or an extraction retry ledger. Choose
the printed snapshot path explicitly for downstream work. Keep inputs stable
while running; detected file changes are recorded as read failures.

Join extraction status/artifact/shape/hash/timestamp records separately by
`track_id` **and manifest snapshot hash**, with protocol/model provenance. This
builder does not download, shuffle, sample, rebalance, replace failures, exclude
pilot tracks, train models, extract activations, or select an analysis cohort.

## Tests

```sh
.venv-capstone/bin/python -m unittest discover -s tests -p test_fma_manifest.py -v
```

Synthetic tests run offline. The integration test reads the ignored official CSV
when present (or `FMA_TRACKS_CSV`), checks its reviewed fingerprint, exact IDs and
labels for both subsets, their exact split counts, small genre counts, medium
artist counts, and artist separation. Synthetic tests cover nested membership,
subset/archive consistency, default/explicit CLI selection, count guards,
deterministic snapshots, and retention of medium-only missing/corrupt tracks.
Only this integration test skips on fresh clones without metadata; an explicitly
configured missing file fails. Audio tests use tiny generated files and corrupt
bytes; no archive download or model inference is performed.
