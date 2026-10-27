# Music interpretability capstone

This study investigates sparse autoencoder representations of MusicGen-small using FMA-medium audio. The completed production conditions are Layer 6 and Layer 22, each with 1,024 input coordinates, 4,096 dictionary features, TopK k=32 and seed 42. Validation analyses characterize dictionary use, temporal localization, genre associations, artist sensitivity, coactivation and reconstruction. Blinded audio comparisons support subsequent human interpretation. Causal steering and cross-cultural experiments remain planned.

## Study status: 27 October 2026

Production extraction retained 24,976 of 25,000 tracks after 24 documented source-audio exclusions. Five layers were extracted: 2, 6, 12, 18 and 22. Each track contributes 1,497 positions from a 30-second excerpt. Both completed SAEs use 19,901 training tracks, a requested horizon of 29,791,797 vectors and actual exposure of 29,791,808 vectors across 930,994 optimizer updates. Buffer mixing and recycling make exposure distinct from unique corpus coverage.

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

## Principal validation results

Both caches cover 2,504 tracks and 3,748,488 positions. Layer 6 selects 362 of 4,096 features at least once; 2,322 remain nonpositive throughout validation and 1,412 become positive without selection. Its full-validation coordinate MSE is 0.00282366798. The completed Layer 22 cache selects 432 features and has coordinate MSE 0.00348163294. Layer-specific representation scales require care in interpreting raw cross-layer MSE differences.

Layer 6 features 2794 and 684 concentrate near excerpt beginnings, while 467 concentrates near endings. Feature 3411's Rock firing-rate difference remains approximately +0.430 after equal artist weighting. Classical associations are constrained by six-artist support and substantial track imbalance. These observations identify interpretation candidates. Human labels and controlled generation effects remain open research questions.

![Layer 6 dictionary use](results/layer6_v2/06_pretopk_competition/figure_A_dictionary_status.png)

## Reproducibility and evidence

- [Analysis execution guide](analysis/layer6_v2/README.md): scripts, environments and input layout.
- [Artifact register](docs/ARTIFACTS.md): exact external package paths, checksums and publication coverage.
- [Repository audit and chronology](docs/RESEARCH_STATUS.md): prior documentation cutoff, branch reconciliation and dated evidence.
- [Reproducibility record](docs/REPRODUCIBILITY.md): source identity, verification and limitations.
- [Frozen-model analysis pipeline](capstone/feature_analysis/README.md): export, sparse inference and synthetic tests.

Audio, activation arrays, checkpoints, credentials and the listening key remain external to Git. Held-out test activations were extracted as part of corpus preparation; downstream SAE training, validation analysis and listening selection use the training and validation splits. Held-out test evaluation remains pending.

## Research basis

The project builds on [musicdiscovery](https://github.com/PapayaResearch/musicdiscovery), accompanying [Discovering and Steering Interpretable Concepts in Large Generative Music Models](https://arxiv.org/abs/2505.18186), and SAE Lens 5.3.2. The inherited [upstream workflow](docs/UPSTREAM_WORKFLOW.md), code and license remain available. [Mac/Colab setup](docs/CAPSTONE_SETUP.md), [pilot experiments](experiments/hf_sae_pilot/README.md) and [verified preliminary experiments](experiments/hf_sae_verified/README.md) preserve earlier project stages.
