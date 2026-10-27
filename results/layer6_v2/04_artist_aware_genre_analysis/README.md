# Layer 6 Step 04: Artist-aware genre sensitivity

Each artist contributes an equally weighted mean within the focal genre. Outside-genre controls exclude every artist represented in the focal group, including their outside-genre tracks. Main comparisons require at least 50 tracks and five focal artists. The analysis uses 5,000 artist-cluster bootstrap replicates with seed 42 and leave-one-focal-artist-out sensitivity checks. Intervals are exploratory robustness summaries.

The Rock association of feature 3411 remains similar after aggregation: track-level difference +0.4567; artist-level difference +0.4300; bootstrap interval [0.3756, 0.4839]. Classical differences attenuate from +0.8270 to +0.4332 for feature 2646 and from +0.7778 to +0.5286 for feature 3370. One artist contributes 54 of the 62 Classical tracks, and only six Classical artists are represented.

[key_step3_effects_artist_robustness.csv](key_step3_effects_artist_robustness.csv) summarizes the principal comparisons. [artist_cluster_bootstrap_firing_rate.csv](artist_cluster_bootstrap_firing_rate.csv), [leave_one_artist_out_sensitivity.csv](leave_one_artist_out_sensitivity.csv) and [artist_genre_support.csv](artist_genre_support.csv) provide uncertainty and support. [validation.json](validation.json) records alignment, disjoint groups, prior-file preservation and historical regeneration checks.

Equal weighting changes both track weights and, for overlapping artists, the comparison population. Generalization remains limited by artist coverage and observational confounding.

## Reproduction and provenance

Analysis source: [`04_artist_aware_genre_analysis.py`](../../../analysis/layer6_v2/04_artist_aware_genre_analysis.py). Run from the repository root after restoring the external inputs and prior-step outputs described in the [reproduction guide](../../../analysis/layer6_v2/README.md). The committed files are a curated publication subset. Original run receipts retain historical hashes; the [import manifest](../../../docs/imported_artifacts.json) records the source bytes, and the [publication manifest](../../../docs/publication_manifest.json) identifies the repository copies. Editorial and path-portability changes are separate from the completed numerical runs.

## Figure

![Artist-aware genre sensitivity](figure_A_track_vs_artist_effects.png)

## Published files

- [artist_cluster_bootstrap_firing_rate.csv](artist_cluster_bootstrap_firing_rate.csv)
- [artist_genre_support.csv](artist_genre_support.csv)
- [artist_genre_track_counts.csv](artist_genre_track_counts.csv)
- [figure_A_track_vs_artist_effects.png](figure_A_track_vs_artist_effects.png)
- [figure_B_artist_distributions.png](figure_B_artist_distributions.png)
- [figure_C_classical_leave_one_artist_out.png](figure_C_classical_leave_one_artist_out.png)
- [key_step3_effects_artist_robustness.csv](key_step3_effects_artist_robustness.csv)
- [leave_one_artist_out_details.csv](leave_one_artist_out_details.csv)
- [leave_one_artist_out_sensitivity.csv](leave_one_artist_out_sensitivity.csv)
- [provenance.json](provenance.json)
- [step3_effects_artist_robustness.csv](step3_effects_artist_robustness.csv)
- [top_artist_firing_rate_effects.csv](top_artist_firing_rate_effects.csv)
- [validation.json](validation.json)
