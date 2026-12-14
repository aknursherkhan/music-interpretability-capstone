# Sparse autoencoders for MusicGen interpretability

This capstone studies what sparse autoencoder (SAE) features capture in MusicGen-Small and what happens when those features are edited. It extends Singh, Cherep and Maes's concept-discovery method with audited FMA-medium extraction, two frozen layer-specific SAEs, artist-aware discovery controls, and paired generation interventions. The research asks whether feature activation tracks stable musical properties and whether editing a feature changes those properties consistently. [Original paper](https://arxiv.org/abs/2505.18186) · [Upstream implementation](https://github.com/PapayaResearch/musicdiscovery) · [Attribution and licenses](docs/LICENSING.md)

## Main findings

- **Representation.** The artist-disjoint production split retains 24,976 tracks: 19,901 training, 2,504 validation and 2,571 held-out test tracks. Of 4,096 latents per layer, 362 in Layer 6 and 432 in Layer 22 were selected at least once on validation. Neither layer yielded a feature meeting the 1–25% full-clip prevalence filter. TopK competition and recording conditions limit interpretation of both activation and inactivity. [Extraction protocol](docs/PRODUCTION_EXTRACTION.md) · [Representation diagnostics](experiments/fall_2026_release/01_representation/README.md)
- **Discovery.** Strong/weak clips, one listener's annotations and MOSS captions yielded exploratory hypotheses. Matched random and acoustic-null comparisons do not show a clear general advantage across five coarse descriptors. A post hoc flatness sensitivity implicated reuse of one near-silent track. Nineteen of 21 primary human/MOSS feature outcomes remained unresolved. [Discovery records and replay](experiments/fall_2026_release/02_discovery/README.md)
- **Generation and steering.** Early C/J pilot baselines had an extreme low-frequency artifact. Token alignment and same-token decoder checks passed, and the later prompt grid showed sensitivity to generation conditions. Gate 0 screened candidate contexts. The controlled experiment generated 144 nonzero clips using purposive SAE, matched random SAE and random residual directions, alongside six baselines and two zero-dose verification runs. SAE targets increased in all 192 within-hook branch comparisons. Off-target activation changes were common, quality flags were uneven across groups, and unflagged consistency analyses retained fewer directions. [Generation diagnostics](experiments/fall_2026_release/03_generation_diagnostics/README.md) · [Gate 0](experiments/fall_2026_release/04_gate0/README.md) · [Controlled steering](experiments/fall_2026_release/05_steering/README.md)
- **Semantic comparison.** Exploratory CLAP evaluation of the 150 analytical clips used frozen text contrasts under RMS-matched and native-amplitude conditions. Outcomes varied by contrast and amplitude treatment. A reproducible metadata correction repairs quality flags without changing the saved scores. [CLAP methods and corrected evidence](experiments/fall_2026_release/06_clap/README.md)

![Observed SAE features in each frozen validation dictionary](experiments/fall_2026_release/08_integrated_results/figure_validation_utilization.png)

![Direction-level acoustic consistency and unflagged sensitivity](experiments/fall_2026_release/08_integrated_results/figure_steering_consistency.png)

## Research status

Candidate interpretations have no independent semantic validation. The December steering and CLAP analyses are exploratory. Numerically unflagged output can still contain audible artifacts. The final condition-masked human listening analysis, official FMA test evaluation and Kazakh frozen-SAE transfer remain pending. The Kazakh source work completed a metadata inventory and proposed pilot; no audio was acquired or evaluated. [Kazakh inventory](experiments/fall_2026_release/07_cross_cultural/README.md)

## Navigate and reproduce

| Goal | Start here |
| --- | --- |
| Review experiment coverage and the publication audit | [Fall evidence index](experiments/fall_2026_release/README.md) · [Coverage matrix](docs/PUBLICATION_AUDIT.md) |
| Inspect extraction, training and validation | [FMA split construction](docs/FMA_MANIFEST.md) · [Layer 6 recovery](experiments/l6_sentinel/README.md) · [Layer 22 recovery](experiments/l22_sentinel/README.md) · [Layer 6 analyses](analysis/layer6_v2/README.md) · [Layer 22 analyses](results/layer22/validation_analysis/README.md) |
| Reproduce tables and figures from saved evidence | [Reproduction map](docs/REPRODUCIBILITY.md) · [Quantitative packet builder](experiments/fall_2026_release/08_integrated_results/README.md) |
| Locate authorized archives and their checksums | [Artifact register](docs/ARTIFACTS.md) · [Fall archive identities](experiments/fall_2026_release/source_archive_index.json) |
| Verify the public release without inference | Run `python3 scripts/verify_fall_release.py` from the repository root. |

The repository includes executable code, compact numeric results, figures and run receipts. Raw recordings, checkpoints, activation arrays, annotated clip keys and reserve identities are distributed separately where access is authorized.
