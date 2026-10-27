# Layer 6 Step 03: Genre and firing-rate analysis

Track-level firing rate is selected count divided by 1,497 positions. Conditional positive activation is selected coefficient sum divided by selected count, with undefined values retained for inactive tracks. Main genre comparisons require at least 50 tracks; ranked firing-rate effects additionally require at least 1,000 global selected events.

Feature 3411 has mean firing rates of 0.500 in Rock and 0.043 elsewhere, a difference of approximately 0.457. Classical differences are approximately 0.827 for feature 2646 and 0.778 for feature 3370. Binary presence can approach saturation while rates remain distinct: feature 1858 occurs in every Classical track and 99.4% of other tracks, with a firing-rate difference of approximately 0.452.

[top_firing_rate_genre_effects.csv](top_firing_rate_genre_effects.csv), [top_activation_magnitude_genre_effects.csv](top_activation_magnitude_genre_effects.csv) and [saturated_presence_but_rate_difference.csv](saturated_presence_but_rate_difference.csv) contain the compact results. [genre_support.csv](genre_support.csv) records track and artist support. The complete large comparison tables remain external and can be regenerated.

The 2,504 tracks represent 530 artists. Classical contains 62 tracks from six artists, motivating the subsequent artist-aware analysis. Effect sizes describe associations with coarse metadata and provide candidates for listening. Independent musical interpretation remains pending.

## Reproduction and provenance

Analysis source: [`03_track_genre_analysis.py`](../../../analysis/layer6_v2/03_track_genre_analysis.py). Run from the repository root after restoring the external inputs and prior-step outputs described in the [reproduction guide](../../../analysis/layer6_v2/README.md). The committed files are a curated publication subset. Original run receipts retain historical hashes; the [import manifest](../../../docs/imported_artifacts.json) records the source bytes, and the [publication manifest](../../../docs/publication_manifest.json) identifies the repository copies. Editorial and path-portability changes are separate from the completed numerical runs.

## Figure

![Genre and firing-rate analysis](figure_A_strongest_firing_rate_effects.png)

## Published files

- [figure_A_strongest_firing_rate_effects.png](figure_A_strongest_firing_rate_effects.png)
- [figure_B_saturated_presence_rate_examples.png](figure_B_saturated_presence_rate_examples.png)
- [figure_C_conditional_activation_magnitude_examples.png](figure_C_conditional_activation_magnitude_examples.png)
- [genre_support.csv](genre_support.csv)
- [old_candidate_feature_metric_comparison.csv](old_candidate_feature_metric_comparison.csv)
- [provenance.json](provenance.json)
- [saturated_presence_but_rate_difference.csv](saturated_presence_but_rate_difference.csv)
- [top_activation_magnitude_genre_effects.csv](top_activation_magnitude_genre_effects.csv)
- [top_firing_rate_genre_effects.csv](top_firing_rate_genre_effects.csv)
