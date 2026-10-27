# Reproducibility and provenance

The repository combines historical production source with curated outputs from completed research runs. [RESEARCH_STATUS.md](RESEARCH_STATUS.md) identifies the previous branch cutoff and the chronology. [ARTIFACTS.md](ARTIFACTS.md) records input locations, checksums, publication coverage and external-access limitations.

## Scientific scope

Training used Python 3.10.21, PyTorch 2.3.0/CUDA 12.1, SAE Lens 5.3.2 and the audited upstream recipe based on commit `a378cbb264f409c5b79413e78e7f2f10f19a45dc`. Both completed conditions use 19,901 training tracks, seed 42, width 4,096 and TopK-32. Evaluation covers 2,504 validation tracks. Test evaluation, causal steering, independent musical labeling and cross-cultural experiments remain pending.

Raw-recovery weights and decoder-normalized derivatives have different reconstruction semantics. Cache reports use raw-recovery semantics. Probe MSE, full-validation coordinate MSE and coordinate-summed training loss have distinct scopes or reductions and are reported separately.

## Source preservation

The September extraction branch is integrated with its existing tests and protocol. Six previously published Layer 6 training-source files retain their original hashes in `experiments/l6_sentinel/source_sha256.json`. The cache builder is an additional source record. Layer 22 includes selected audited controller/cache code; the original deployment package remains required for its sibling imports and integrity inventories.

Layer 6 Steps 4–8A replace a workstation-specific root with the repository root derived from `__file__`. Numerical procedures are unchanged. Original script hashes remain in the run receipts and import manifest. Public reports are edited summaries; their hashes differ from the generated historical READMEs. Original provenance files preserve the historical inventories, including externally retained artifacts.

## Execution

The [Layer 6 analysis guide](../analysis/layer6_v2/README.md) describes input restoration and execution order. The [production extraction protocol](PRODUCTION_EXTRACTION.md) describes the earlier extraction implementation. [Layer 6](../experiments/l6_sentinel/README.md) and [Layer 22](../experiments/l22_sentinel/README.md) document training and recovery requirements.

A fresh clone supports source inspection and publication verification. Full research regeneration requires external cache arrays, weights, metadata, original deployment inventories and, for listening, the validation audio subset. Original result provenance records the actual per-step analysis environments; exact byte-level figure reproduction depends on those versions.

## Verification for this update

[publication_validation.json](publication_validation.json) records the repository checks. [archive_verification.json](../results/layer22/archive_verification.json) records direct verification of the Layer 22 download, cache members and weight exports. Saved per-step `validation.json` or `verification.json` files describe the historical scientific checks, including deterministic reruns where performed. Those historical checks are distinguished from the current publication audit.

No GPU training, model inference, held-out evaluation or remote checkpoint restoration was performed for this update. Credentials, signed storage URLs, checkpoint binaries and audio are excluded from the publication subset.

Publication source also normalizes em-dash punctuation in comments and generated prose. Numerical expressions remain unchanged.
