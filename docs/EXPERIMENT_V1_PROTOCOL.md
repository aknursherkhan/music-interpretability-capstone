# Experiment V1 extraction protocol

## Research question and freeze

How do MusicGen layer depth and SAE sparsity affect reconstruction quality, feature selectivity, and semantic coherence of sparse features learned from MusicGen?

This extraction protocol was frozen before full FMA extraction and the main SAE comparisons. `configs/experiment_v1.yaml` records its machine-readable settings. The freeze fixes the dataset, preprocessing, model implementation, layers, precision, validation, and persistence requirements. It does not claim that full extraction or SAE comparisons have already been completed. SAE training settings and evaluation definitions must be specified before the main comparisons; they are outside this extraction protocol.

Any subsequent change to these settings must be documented and versioned explicitly, with its rationale and affected artifacts, rather than silently changing Experiment V1.

## Dataset, splits, and exclusions

Use FMA-small, with an expected 8,000 metadata tracks. Preserve the official FMA `training`, `validation`, and `test` assignments. Do not reshuffle tracks, move tracks between splits, or create a replacement split. Preserve each track's ID and original split in the extraction manifest.

Fit SAEs using the training split, use validation for model selection, and reserve test for final evaluation. Extraction may cover all three splits, but fitting any learned preprocessing or selecting SAE settings must respect these boundaries.

The 8,000-track count is a metadata expectation, not a promise of 8,000 valid artifacts. Reconcile the manifest against this expectation before extraction. Record missing audio, decode errors, non-finite values, unexpected shapes, extraction errors, and persistence failures with track ID, original split, processing stage, and reason. A track is complete only when all five layers pass validation and its artifact is safely persisted. Exclude unresolved failed tracks from primary analysis and never substitute other tracks to restore the target count. Short but valid audio is zero-padded under the rule below; short duration alone is not an exclusion.

Retain the failure and retry history. Retrying the same track after a transient failure is allowed under the same protocol. Report attempted, successful, and excluded counts by split, with exclusion reasons. Use the same successfully extracted cohort across layer comparisons so missing artifacts do not change the comparison population.

## Audio protocol and feasibility rationale

For each track, start at 0.0 seconds and use a single 30.0-second context. Convert to mono and resample to 32,000 Hz. The model input must contain exactly 960,000 samples. Crop longer audio at 30.0 seconds and append zeros to shorter decoded audio until it reaches 30.0 seconds. Validate finiteness and the final mono shape before inference.

The supplied feasibility results support this choice:

| Quantity | Approximate result |
| --- | --- |
| Median inference time after warm-up | 0.40 seconds per track |
| Peak GPU allocation | 2.4 GiB |
| Peak process RAM | 2.6 GiB |
| Float16 activation payload per track, five layers | 14.66 MiB |
| Projected activation payload for 8,000 tracks | 114.5 GiB |

These are feasibility measurements supplied for the freeze, not full-dataset results or guaranteed runtime bounds. Inference timing does not establish end-to-end throughput including decoding, transfers, validation, and storage. The storage projection follows `1501 × 1024 × 5 × 2` bytes per track; NPZ headers, manifests, temporary files, audio, and later SAE artifacts require additional space.

A single 30-second context preserves musical context and temporal continuity across the full excerpt. Three independent 10-second windows would reset model context twice and introduce artificial boundaries; concatenating their activations would not recover the same representations as a continuous 30-second input. The feasibility results make the longer context practical for the extraction protocol, so Experiment V1 uses 30 seconds rather than 3 × 10 seconds. This rationale does not claim that longer context has already been shown to improve SAE results.

## Model, implementation, and layers

Use AudioCraft `facebook/musicgen-small` with the authors' `HookedMusicGen` wrapper from `PapayaResearch/musicdiscovery`, upstream commit `a378cbb264f409c5b79413e78e7f2f10f19a45dc`. Use unconditional conditioning, with no text prompt. The implementation and wrapper are part of the protocol, not interchangeable with another implementation of the same model name.

| Paper layer (one-based) | Hook name |
| --- | --- |
| 2 | `hook_layers.1` |
| 6 | `hook_layers.5` |
| 12 | `hook_layers.11` |
| 18 | `hook_layers.17` |
| 22 | `hook_layers.21` |

The expected hidden width is 1,024 and the expected sequence length is 1,501. Each stored per-track, per-layer array must therefore have shape `(1501, 1024)`, with no batch dimension. Treat a mismatch as a validation failure to investigate; do not silently trim or pad activations to force compliance.

## Precision and validation

Model computation follows the pinned authors’ `HookedMusicGen` with CUDA autocast / mixed precision enabled. This does not assign a single dtype to every internal operation. Hook outputs observed under the validated setup are float32; validate this dtype and shape `(1, 1501, 1024)` before removing the batch dimension and converting to float16 for persistent storage. Check that audio and computed activations are finite, that all requested layers are present, and that each activation array has the expected shape. After conversion to float16, check finiteness again to catch overflow and verify the stored dtype. Reject artifacts that fail these checks and record the failure.

### Protocol amendment — compute precision

Before any full-dataset extraction, inspection of the pinned wrapper showed that `torch.amp.autocast("cuda")` is enabled. This amendment replaces the earlier, overly broad `compute_dtype: float32` claim with separate compute-mode, observed hook-output dtype, and storage-dtype fields. Keep the authors’ autocast behavior unchanged; do not force full float32 computation. The earlier one-track and 10-track feasibility benchmarks already used this wrapper behavior, so their timing and memory results remain representative and do not need to be discarded. The finished production extractor still requires a 10-track integration smoke run. Every other frozen choice is unchanged.

## Persistence and resumability

Persist each track's five validated layer arrays in an uncompressed NPZ artifact. Use a temporary file on the same filesystem as the final destination, complete and validate the write, then atomically rename it into place. Record success only after the complete artifact is committed. An interrupted or partial write must never count as success.

Keep durable artifacts and the extraction manifest outside the source repository. Record track IDs, official splits, preprocessing settings, layer mapping, shapes, dtypes, protocol identity, the extraction-code commit, model checkpoint identity, wrapper upstream commit, runtime dependency versions, and validation status. The wrapper's upstream commit identifies source code; it is not a model-weight revision. Record the actual checkpoint identity used by the extraction run.

On resumption, skip a track only after checking that its existing artifact is complete, readable, finite, correctly shaped and typed, and associated with matching protocol and model provenance. File existence or a completion marker alone is insufficient. Record invalid or incompatible artifacts and retry the same track under the frozen protocol as appropriate; never reuse them as valid results or replace the track with another ID. Preserve failure and retry records across restarts.

## Relationship to earlier work

Earlier Hugging Face experiments are preliminary work and are not part of the primary Experiment V1 results. Their source, outputs, and reports remain historical process documentation, archived at `hf-preliminary`. Existing Hugging Face activation caches must not be presented as AudioCraft Experiment V1 extractions or mixed into its primary SAE comparisons.

The freeze adds only the new configuration and this protocol document on `audiocraft-v1`. It does not alter the archived experiments or `main`.

Production extraction CLI usage, output layout, ledger contents, resume checks,
and the operational definition of a `COMPLETE` artifact are documented in
[`EXPERIMENT_V1_EXTRACTION.md`](./EXPERIMENT_V1_EXTRACTION.md).
