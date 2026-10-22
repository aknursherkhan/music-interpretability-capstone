# Music interpretability capstone

Aknur Sherkhan · CS / Social Sciences capstone · Machine Learning track

This project studies whether sparse autoencoders (SAEs) provide useful, interpretable descriptions of MusicGen's internal representations. The current work focuses on one **MusicGen-small Layer 6 SAE**, trained on FMA activations with **4× expansion (1,024 → 4,096 dimensions) and TopK-32**. Feature interpretation and causal steering are research goals; neither has been established by the current results.

## Status — 22 October 2026

| Work | Status |
| --- | --- |
| CUDA training and checkpoint recovery | Implemented; completed sentinel uses the RNG-isolated recovery workflow |
| Layer 6 / 4× / k=32 sentinel, seed 42 | Complete: 29,791,808 vectors, 930,994 optimizer steps |
| Frozen-model validation scan | Complete: 2,504 tracks, 3,748,488 vectors |
| EDA of full-validation summaries | Complete: dictionary use, genre associations, selected-example and boundary diagnostics |
| Expanded definitive validation cache | In progress at the latest recorded update; completion and integrity have not been verified |
| Acoustic interpretation, controlled interventions, other SAE conditions | Not established by this run |
| Held-out test evaluation | Untouched |

The frozen training horizon was **29,791,797 requested vectors**. Completing the last batch of 32 produced an 11-vector overshoot. This is one seed and one condition, not a completed layer/configuration sweep.

## Current findings

- **362 of 4,096 features (8.84%)** activate positively somewhere in the full validation set. The other 3,734 are **unobserved on this corpus**, not proven permanently inactive.
- Among observed features, firing frequency and mean positive coefficient have Spearman **ρ = −0.720**. This is a descriptive dictionary-level relationship, not evidence of semantic specialization.
- Median observed-feature track prevalence is **99.64%**. Binary track presence obscures variation in firing rate and magnitude.
- Five features have all their saved top-20 examples within the first or last second of a clip. These selected extrema motivate boundary checks; they do not describe all activation positions.

![Validation dictionary activity](results/layer6_validation/figures/01_activity_distributions.png)

Only observed features enter the frequency and coefficient histograms. Coefficients are not reconstruction contributions. See the [validation findings and limitations](results/layer6_validation/README.md).

## Code and reproduction

- [`capstone/feature_analysis/`](capstone/feature_analysis/README.md): frozen-weight export, sparse inference, validation aggregation and tests. The source used by the completed scan is preserved with portability changes documented below.
- [`analysis/layer6_validation/`](analysis/layer6_validation/README.md): the completed EDA and candidate-ranking sensitivity calculations, runnable from the original summary package without model inference.
- [`experiments/l6_sentinel/`](experiments/l6_sentinel/README.md): selected, byte-identical training and recovery source from the executed sentinel package, plus configuration notes and source hashes. This is a source record, not a standalone training distribution.
- [`docs/RESEARCH_STATUS.md`](docs/RESEARCH_STATUS.md): work since the September repository update and the pending cache protocol.
- [`docs/REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md): provenance, environments, external inputs and verification limits.

Audio, activation shards, checkpoints, private deployment metadata and generated caches are external to Git. A fresh clone supports the synthetic validation tests; reproducing the research results also requires the recorded external inputs.

## Interpretation limits

Genre labels are coarse metadata. Enrichment or depletion does not identify a musical concept. Top-20 examples contain repeated positions and tracks, and artist dependence prevents treating the reported track-level intervals or multiple-testing results as confirmatory. PCA/t-SNE in the EDA describe **genre-association profiles**, not acoustic embeddings or decoder geometry. Validation is used for exploration and method development; test remains untouched.

## Upstream work

This repository builds on [musicdiscovery](https://github.com/PapayaResearch/musicdiscovery), accompanying [Discovering and Steering Interpretable Concepts in Large Generative Music Models](https://arxiv.org/abs/2505.18186), and uses SAE Lens 5.3.2. Upstream paper results and published checkpoints are not capstone results. The inherited [upstream workflow](docs/UPSTREAM_WORKFLOW.md), code and license remain available. The September [Mac/Colab setup](docs/CAPSTONE_SETUP.md) and [`experiments/hf_sae_verified/`](experiments/hf_sae_verified/) are historical stages, not the current sentinel protocol.
