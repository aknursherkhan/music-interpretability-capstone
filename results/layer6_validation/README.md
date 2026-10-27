# Layer 6 validation findings

MusicGen-small, 4× expansion, TopK-32, seed 42. Analysis date: 22 October 2026. Results describe one fitted dictionary on one validation corpus.

| Quantity | Result |
| --- | ---: |
| Validation tracks | 2,504 |
| Vectors per track | 1,497 |
| Total vectors | 3,748,488 |
| Positive feature events | 119,951,616 (= 32 × vectors) |
| Observed dictionary features | 362 / 4,096 |
| Unobserved on validation | 3,734 |
| Frequency vs mean-positive-coefficient Spearman ρ | −0.720 |
| Median observed-feature track prevalence | 99.64% |
| Features accounting for 50% / 90% of positive events | 89 / 245 |

All observed features appear within the first nine tracks in manifest order. The coverage curve depends on manifest order. Unobserved features are not established to be permanently inactive. Coefficient mass and frequency are not explained variance or causal importance.

The completed definitive-cache analyses are documented in [Steps 1–8A](../../README.md). This report preserves the earlier summary-based scope.

## Track presence and selected examples

![Track presence](figures/04_track_prevalence.png)

Feature 467 appears in every validation track but has only 10,461 positive positions overall (4.18 per track). Presence therefore loses useful temporal information. The completed [Step 3 analysis](../layer6_v2/03_track_genre_analysis/README.md) adds per-track rates and magnitudes.

Features 467, 2794, 684, 3998 and 2051 each have all 20 saved strongest examples within one second of a clip boundary. These selected extrema motivated the [full-corpus temporal analysis](../layer6_v2/02_temporal_analysis/README.md), which revised the interpretations of features 3998 and 2051. The median top-20 list spans 16 artists, but some genre-associated examples span only two or three. Multiple positions from one track are dependent evidence.

Timestamps use `(decoder_token_index − 1) / 50`, a codebook-0 reference. Retained decoder positions are 4–1500; other codebooks lag by up to 0.06 seconds. This does not establish causal waveform localization.

## Genre associations

![Genre enrichment and depletion](figures/10_genre_enrichment_depletion.png)

The comparison is prevalence within a genre minus prevalence outside that genre. The figure selects the ten largest positive and negative supported differences. Support requires at least 50 tracks inside/outside the genre and at least 50 feature-active/inactive tracks overall. Bars are unadjusted 95% Newcombe–Wilson intervals assuming independent tracks; artist dependence and selection prevent confirmatory interpretation.

For example, feature 2646 appears in 62/62 Classical tracks and 1,255/2,442 other tracks (+48.6 percentage points). Feature 2612 appears in 6/62 Classical tracks and 2,175/2,442 other tracks (−79.4 points). Neither result identifies a genre detector or musical concept.

The complete EDA applies Fisher tests and BH adjustment over 4,096 × 16 pairs, but artist clustering is unavailable in the aggregate tables. The 423 screened pairs with nominal BH < .05 serve as exploratory flags whose interpretation is limited by dependence and candidate selection. Candidate rankings are revisable listening heuristics. PCA/t-SNE describe genre-association profiles only.

## Included evidence

`metrics.json`, `spearman_correlations.csv` and `genre_support.csv` are compact aggregate EDA outputs. `provenance.json` retains the original input hashes and analysis library versions, with the local source path removed. `sentinel_probe.csv` contains the earlier training milestone probe metrics; its MSE describes the fixed 4,096-row diagnostic cohort. The three PNGs are unchanged research figures from the completed EDA.

The input summary package and other derived tables/figures are external. See [reproduction instructions](../../analysis/layer6_validation/README.md). No audio was evaluated in this analysis. The held-out test split was not used.
