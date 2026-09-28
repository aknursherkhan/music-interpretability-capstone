# Experiment V1 AudioCraft extraction

The production extractor is `scripts/extract_activations.py`; its reusable,
CPU-testable persistence and resume logic lives in `capstone/activation_extractor.py`.
It reads only the canonical FMA-small snapshot and uses the official FMA audio
layout (`NNN/NNNNNN.mp3`). It does not import or use the archived Hugging Face
dataset wrapper or any experiment under `experiments/`.

## Colab invocation

Run this from the checked-out `audiocraft-v1` repository in a Colab runtime with
the project's AudioCraft dependencies installed and a CUDA GPU available.
Keep the FMA snapshot, audio, and output root in separate Drive paths. Replace
the manifest filename with the content-addressed snapshot produced by
`capstone.fma_manifest.write_snapshot`.

```sh
python scripts/extract_activations.py \
  --manifest /content/drive/MyDrive/Capstone/manifests/fma-small-<sha256>.json \
  --audio-root /content/drive/MyDrive/Capstone/fma_small \
  --output-root /content/drive/MyDrive/Capstone/experiment_v1_activations \
  --config configs/experiment_v1.yaml
```

The CLI requires all four paths. It validates the complete 8,000-row canonical
manifest and frozen config before extraction, refuses output roots that overlap
the source repository or inputs, and requires CUDA. It never falls back to CPU
or silently downloads audio. The model and exact loaded state-dict fingerprint
are initialized once for the run. Run again with the same arguments to resume.
The CLI prints per-split requested, newly processed, completed, failed, and
resumed counts; `completed` includes valid tracks resumed from an earlier run.

## Output layout and ledger

Each track has one uncompressed NPZ containing `layer2`, `layer6`, `layer12`,
`layer18`, and `layer22`:

```text
experiment_v1_activations/
  extraction_ledger.sqlite3
  training/000/000001.npz
  validation/006/006001.npz
  test/007/007001.npz
```

The official split and original six-digit track ID are preserved in both the
path and ledger. The SQLite ledger is separate from the immutable manifest. It
stores append-only attempt records, including failures and retries, with the
source path and SHA-256, preprocessing, model/state fingerprint, wrapper and
capstone commits, compute mode, layer-hook map, observed and stored dtypes,
array shapes, activation path and hash, timings, status, failure stage/reason,
timestamp, and config/protocol identity. SQLite transactions and full
synchronous commits leave an interrupted attempt recoverable.

## Resume and completion

A file's existence is never sufficient to skip a track. Resume skips only when
the latest ledger record is `COMPLETE`, the config/protocol, model weights,
wrapper source, extractor source, and source-audio hash are compatible, the
recorded artifact path and SHA-256 match, and the NPZ opens with exactly the five
expected arrays. Every array must be finite float16 with shape `(1501, 1024)`;
the ledger must also report float32 hook output and all five expected shapes.

`COMPLETE` is written only after all five hooks have been captured and validated,
the arrays have been written to a same-directory temporary NPZ, that temporary
file has been reopened and validated, its SHA-256 computed, the file atomically
renamed into place, and the final file validated against that hash. A process
interruption before the final ledger transaction leaves no `COMPLETE` record;
even if the renamed file exists, the next run retries that track. Missing,
corrupt, hash-mismatched, incompatible, wrong-shape/dtype, or non-finite caches
are recorded as failed resume validations and re-extracted rather than trusted.
Per-track decode, preprocessing, inference, save, and validation failures are
recorded and do not silently remove or replace the manifest row.

## Precision semantics

The extractor calls the authors' pinned `HookedMusicGen` implementation and
does not disable, replace, or wrap around its internal CUDA autocast / mixed
precision behavior. Each hook is checked during that one forward pass for shape
`(1, 1501, 1024)`, finite values, and float32 dtype. The batch dimension is
removed and persistent arrays are converted to finite float16 shape
`(1501, 1024)`. Internal model computation therefore uses CUDA autocast/mixed
precision, validated hook outputs are float32, and stored activations are
float16.

Local validation for this implementation is intentionally limited to CPU-safe
logic tests and syntax checks. It does not claim a local AudioCraft/CUDA
integration run or a full-dataset extraction.
