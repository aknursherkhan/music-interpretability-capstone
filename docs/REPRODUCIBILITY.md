# Reproducibility and provenance

The repository combines historical production source with curated outputs from completed research runs. [RESEARCH_STATUS.md](RESEARCH_STATUS.md) identifies the previous branch cutoff and the chronology. [ARTIFACTS.md](ARTIFACTS.md) records input locations, checksums, publication coverage and external-access limitations.

## Scientific scope

Training used Python 3.10.21, PyTorch 2.3.0/CUDA 12.1, SAE Lens 5.3.2 and the audited upstream recipe based on commit `a378cbb264f409c5b79413e78e7f2f10f19a45dc`. Both completed conditions use 19,901 training tracks, seed 42, width 4,096 and TopK-32. Evaluation covers 2,504 validation tracks. This section describes the October cutoff. The later [Fall release](../experiments/fall_2026_release/README.md) contains the executed exploratory intervention work. Independent musical labeling, official test evaluation and cross-cultural transfer evaluation remain pending.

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

## Fall release reproduction map

| Experiment | Status and entry point | Required evidence beyond tracked files |
| --- | --- | --- |
| Early SAE comparisons and genre probes | Executed as preliminary studies. [Pilot](../experiments/hf_sae_pilot/README.md) and [verified follow-up](../experiments/hf_sae_verified/README.md). | Saved pilot corpus and run directory under ignored `outputs/hf_sae_pilot/20260923_core`; original audio licenses and checkpoint. |
| FMA preparation, extraction and frozen SAE training | Executed on artist-disjoint partitions. [FMA preparation](FMA_MANIFEST.md), [extraction](PRODUCTION_EXTRACTION.md), [L6](../experiments/l6_sentinel/README.md), [L22](../experiments/l22_sentinel/README.md). | Official FMA audio and metadata, model snapshot, CUDA environment, durable shards and complete historical deployment archives. |
| Validation metrics and clip discovery | Executed. [Frozen analyses](../analysis/layer6_v2/README.md), [prevalence and competition](../experiments/fall_2026_release/01_representation/README.md), [retrospective replay](../experiments/fall_2026_release/02_discovery/README.md). | Authorized complete caches for activation analysis, or saved restricted clip-level tables and reviewed audio to replay aggregate statistics. |
| MOSS exploratory listening comparison | Batch executed. Public runner adapts how upstream source is supplied. [Batch provenance and replay](../experiments/fall_2026_release/02_discovery/README.md). | Approved input ZIP, exact model/source files and lock for inference; authorized joined observations for exact lexical replay. |
| Generation anomaly and single-factor diagnosis | Colab baseline, CFG variant and prompt grid executed. Kaggle preparation had offline verification. [Generation guides](../experiments/fall_2026_release/03_generation_diagnostics/README.md). | Archived source float WAV, prepared reference, diagnostic input ZIP and verified weight snapshot. September generating configuration was unavailable. |
| Gate 0 and functional steering | Executed. [Gate 0](../experiments/fall_2026_release/04_gate0/README.md) and [controlled experiment](../experiments/fall_2026_release/05_steering/README.md). | Authorized Gate 0 capture, original calibration, raw-recovery SAEs and exact generation environment. |
| CLAP and flag correction | Executed. [Inference and CPU correction](../experiments/fall_2026_release/06_clap/README.md). | Original result ZIPs for the correction; generated audio and pinned CLAP model for fresh scores. |
| Kazakh source preparation | v1.1 metadata inventory executed. v1.2 list is a proposal. [Metadata inventory](../experiments/fall_2026_release/07_cross_cultural/README.md). | Original metadata at the pinned revision, plus the saved v1.2 queue if auditing the later proposal. Audio acquisition and transfer remain pending. |

This audit verified saved source artifacts and reran bounded CPU analysis where feasible. Training, inference, data acquisition and evaluation of held-out materials were outside the audit.
