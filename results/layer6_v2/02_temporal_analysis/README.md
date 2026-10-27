# Layer 6 Step 02: Temporal boundary analysis

This analysis measures the temporal distribution of selected activity over every validation position. Timestamp mapping is `(position + 3) / 50`, spanning 0.06–29.98 seconds. Selected and positive-preactivation counts are divided by 2,504 tracks at each position; boundary mass is the fraction of a feature's selected events inside the specified time window.

Feature 2794 has 98.36% of events in the first second; feature 684 has 77.59%. Feature 467 has 94.63% in the last second. Full-corpus evidence revises the earlier top-example interpretation of feature 3998: its combined first/last-second mass is 6.14%, and its peak occurs at 5.96 seconds. Features 2051 and 2334 also have substantially broader activity than their strongest saved examples suggested.

[named_feature_temporal_summary.csv](named_feature_temporal_summary.csv) reports the candidate comparisons. [temporal_feature_metrics.csv](temporal_feature_metrics.csv) includes all 4,096 features; [named_feature_temporal_profiles.csv](named_feature_temporal_profiles.csv) contains the position-level profiles. Temporal concentration and selection survival are descriptive. Shared positions and repeated tracks create dependence, and these patterns alone cannot establish musical meaning.

## Reproduction and provenance

Analysis source: [`02_temporal_analysis.py`](../../../analysis/layer6_v2/02_temporal_analysis.py). Run from the repository root after restoring the external inputs and prior-step outputs described in the [reproduction guide](../../../analysis/layer6_v2/README.md). The committed files are a curated publication subset. Original run receipts retain historical hashes; the [import manifest](../../../docs/imported_artifacts.json) records the source bytes, and the [publication manifest](../../../docs/publication_manifest.json) identifies the repository copies. Editorial and path-portability changes are separate from the completed numerical runs.

## Figure

![Temporal boundary analysis](figure_A1_named_boundary_profiles.png)

## Published files

- [figure_A1_named_boundary_profiles.png](figure_A1_named_boundary_profiles.png)
- [figure_A2_named_early_profiles.png](figure_A2_named_early_profiles.png)
- [figure_B_selected_vs_pretopk_boundary_features.png](figure_B_selected_vs_pretopk_boundary_features.png)
- [figure_C_all_observed_temporal_localization.png](figure_C_all_observed_temporal_localization.png)
- [named_feature_temporal_profiles.csv](named_feature_temporal_profiles.csv)
- [named_feature_temporal_summary.csv](named_feature_temporal_summary.csv)
- [provenance.json](provenance.json)
- [temporal_feature_metrics.csv](temporal_feature_metrics.csv)
