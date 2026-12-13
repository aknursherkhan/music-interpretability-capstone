# Music interpretability capstone

This study investigates sparse autoencoder (SAE) representations of MusicGen-small using FMA-medium audio. Current research status: 12 December 2026. Layer 6 and Layer 22 use 1,024 input coordinates, 4,096 dictionary features, TopK k=32 and seed 42. The repository preserves the earlier extraction, training and validation record alongside a curated Fall 2026 experimental snapshot.

## FMA extraction and SAE validation (through 27 October 2026)

Production extraction retained 24,976 of 25,000 tracks after 24 documented source-audio exclusions. Five layers were extracted: 2, 6, 12, 18 and 22. Each track contributes 1,497 positions from a 30-second excerpt. Both completed SAEs use 19,901 training tracks, a requested horizon of 29,791,797 vectors and actual exposure of 29,791,808 vectors across 930,994 optimizer updates. Buffer mixing and recycling mean exposure is not unique corpus coverage.

| Stage | Completed evidence |
| --- | --- |
| Production extraction and audit | [Accounting, protocol and code](results/production_extraction/README.md) |
| Mac-to-Kaggle transition and Layer 6 training | [Training and recovery record](experiments/l6_sentinel/README.md) |
| Earlier Layer 6 summary EDA | [Historical validation results](results/layer6_validation/README.md) |
| Layer 6 Step 1 | [Definitive cache and verification](results/layer6_v2/01_cache_validation/README.md) |
| Layer 6 Step 2 | [Temporal boundary analysis](results/layer6_v2/02_temporal_analysis/README.md) |
| Layer 6 Step 3 | [Genre and firing rates](results/layer6_v2/03_track_genre_analysis/README.md) |
| Layer 6 Step 4 | [Artist-aware genre sensitivity](results/layer6_v2/04_artist_aware_genre_analysis/README.md) |
| Layer 6 Step 5 | [Feature coactivation](results/layer6_v2/05_feature_coactivation/README.md) |
| Layer 6 Step 6 | [Pre-TopK dictionary use](results/layer6_v2/06_pretopk_competition/README.md) |
| Layer 6 Step 7 | [Reconstruction](results/layer6_v2/07_reconstruction_analysis/README.md) |
| Layer 6 Step 8A | [Blinded listening package prepared; annotation pending](results/layer6_v2/08a_blind_listening/README.md) |
| Layer 22 | [Training, recovery, export, cache and finalization](experiments/l22_sentinel/README.md) |

The two validation caches cover 2,504 tracks and 3,748,488 positions. Layer 6 selects 362 of 4,096 features at least once; 2,322 remain nonpositive throughout validation and 1,412 become positive without selection. Its full-validation coordinate MSE is 0.00282366798. The Layer 22 cache selects 432 features and has coordinate MSE 0.00348163294. Raw cross-layer MSE comparisons require care because representation scales differ.

Layer 6 features 2794 and 684 concentrate near excerpt beginnings, while 467 concentrates near endings. Feature 3411's Rock firing-rate difference remains approximately +0.430 after equal artist weighting. Classical associations are constrained by six-artist support and substantial track imbalance. These are interpretation candidates, not validated semantic concepts.

![Layer 6 dictionary use](results/layer6_v2/06_pretopk_competition/figure_A_dictionary_status.png)

## Fall 2026 experimental snapshot (through 12 December 2026)

[The additive release](experiments/fall_2026_release/README.md) preserves the curated analyses, code, figures and aggregate evidence. It does not replace or overwrite historical research. See its [file manifest](experiments/fall_2026_release/FILE_MANIFEST.csv) for the 128 SHA-256-verified files and [discovery notes](experiments/fall_2026_release/02_discovery/README.md) for retrospective/MOSS provenance.

Principal findings and status:

- **Representation and retrospective discovery:** the main FMA study uses 19,901 training tracks and 2,504 validation tracks; the 2,571-track held-out test split was not used. Validation observed 362 Layer 6 and 432 Layer 22 features; no feature met the 1–25% full-clip prevalence criterion. Candidate labels remain unvalidated. Matched random and acoustic-null comparisons do not show a clear advantage over the five coarse descriptors.
- **Generation diagnostics and Gate 0:** prompt-dependent behavior appeared in tested cases, but its mechanism is unresolved. Guitar and piano passed the exploratory screening in 3/3 contexts each; thresholds are heuristic, not semantic validation.
- **Controlled steering:** 24 directions across six contexts produced 144 nonzero runs, alongside six baselines and two zero-dose checks. At the fixed positive layer-calibrated dose, the intended SAE target increased in 192/192 branch comparisons. This demonstrates local mechanical controllability, not verified musical or perceptual control. Quality flags and direction-level consistency summaries are descriptive and selection-sensitive.
- **CLAP:** exploratory evaluation covered 150 analytical clips under two amplitude conditions. The corrected analysis repairs a flag-metadata bug; original evidence is preserved. CLAP is amplitude-sensitive and is not a validated semantic oracle.
- **Cross-cultural preparation:** a metadata-only inventory of the Kazakh Traditional Audio Archive reports 1,500 rows, 1,399 eligible for review and a proposed pilot queue. No audio was acquired, no model evaluation was run, and no cross-cultural conclusion is available.
- **Human/MOSS comparison:** exploratory aggregate term contrasts only; no individual listening annotations or keys are in the release. The exact MOSS model provenance is documented in the discovery notes.

## Limitations and reproduction

The December findings are exploratory. Candidate feature interpretations are not independently validated; generation diagnostics do not identify a causal mechanism; steering metrics do not establish perceptual effects; CLAP comparisons are sensitive to amplitude and use dependent comparisons. Held-out FMA test evaluation remains pending. The Kazakh archive's source-level CC BY-NC 4.0 label is not an item-level rights review.

- [Fall snapshot README](experiments/fall_2026_release/README.md): experiment scope, findings, omissions, provenance and limitations.
- [Analysis execution guide](analysis/layer6_v2/README.md): existing Layer 6 analysis scripts, environment and input layout.
- [Quantitative packet builder](experiments/fall_2026_release/08_integrated_results/README.md): reproduction command, required authorized source archives and dependencies (`pandas`, `numpy`, `matplotlib`). No model training or inference is needed to rebuild this derived packet.
- [Artifact register](docs/ARTIFACTS.md): external package paths, checksums and publication coverage.
- [Reproducibility record](docs/REPRODUCIBILITY.md): source identity, verification and historical limitations.
- [Frozen-model analysis pipeline](capstone/feature_analysis/README.md): export, sparse inference and synthetic tests.

The public snapshot contains no model weights, raw audio, activation caches, private listening notes or keys, reserved test data, or unpublished manuscripts. Its public source index retains archive-level verification while omitting private member inventories. Full reproduction may require separately authorized source archives; their contents are not included here.

## Attribution and licensing

The original SAE concept-discovery method and inherited implementation are due to Nikhil Singh, Manuel Cherep and Pattie Maes; see [their paper](https://arxiv.org/abs/2505.18186), the upstream [PapayaResearch/musicdiscovery repository](https://github.com/PapayaResearch/musicdiscovery), and the [preserved upstream workflow](docs/UPSTREAM_WORKFLOW.md). Capstone contributions are the FMA-medium extraction and audit, Layer 6/22 training and validation work, and the clearly marked subsequent analyses and exploratory diagnostics; inherited code and prior results are not presented as new contributions.

Relevant sources: [MusicGen](https://arxiv.org/abs/2306.05284) and its [small model card](https://huggingface.co/facebook/musicgen-small); [FMA](https://arxiv.org/abs/1612.01840) and its [official release](https://github.com/mdeff/fma); [SAE Lens 5.3.2](https://github.com/jbloomAus/SAELens); [CLAP](https://arxiv.org/abs/2206.04769) and the pinned [`laion/clap-htsat-unfused` model](https://huggingface.co/laion/clap-htsat-unfused); [MOSS-Music](https://github.com/OpenMOSS/MOSS-Music) and its [8B Instruct model card](https://huggingface.co/OpenMOSS-Team/MOSS-Music-8B-Instruct); and the [Kazakh Traditional Audio Archive](https://huggingface.co/datasets/rtrk/kazakh-traditional-audio).

The repository's MIT license applies to project code; it does not grant rights to third-party models, datasets or recordings. MusicGen model weights, FMA audio, Kazakh audio and private evidence are not redistributed. The Kazakh dataset's reported CC BY-NC 4.0 license and attribution are recorded in its preparation documentation; no audio redistribution or evaluation is claimed. [Mac/Colab setup](docs/CAPSTONE_SETUP.md), [pilot experiments](experiments/hf_sae_pilot/README.md) and [verified preliminary experiments](experiments/hf_sae_verified/README.md) preserve earlier project stages.
