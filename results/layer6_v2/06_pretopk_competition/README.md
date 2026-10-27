# Layer 6 Step 06: Pre-TopK dictionary use

The encoder preactivation is `(x − b_dec) @ W_enc + b_enc`. TopK selects signed scores and ReLU follows selection. Strict positivity supplies the operational response threshold. The definitive validation cache gives the following dictionary partition:

| Status | Features |
| --- | ---: |
| Never positive on validation | 2,322 |
| Positive at least once, never selected | 1,412 |
| Selected at least once | 362 |

These values supersede earlier notes reporting approximately 3,575 never-positive and 159 positive-but-unselected features. Counts agree across track and position aggregates. The earlier counts' origin remains unresolved.

Every position has more than 32 positive scores; the median is 127. Median selection survival among observed features is 23.90%. The positive-but-never-selected group contributes only 72,210 positive events, and its median feature responds seven times. Conservative bounds certify that at least 71,255 of those events are more than 10% below their corresponding cutoff. Exact losing margins and ranks require dense per-position scores that the cache does not retain.

[summary.json](summary.json), [feature_pretopk_status.csv](feature_pretopk_status.csv) and [unselected_positive_cutoff_bounds.csv](unselected_positive_cutoff_bounds.csv) contain the numerical results. [validation.json](validation.json) records input-hash checks and historical deterministic regeneration. Validation inactivity describes this corpus and frozen model; alternative sparsity settings and training changes remain unevaluated.

## Reproduction and provenance

Analysis source: [`06_pretopk_competition.py`](../../../analysis/layer6_v2/06_pretopk_competition.py). Run from the repository root after restoring the external inputs and prior-step outputs described in the [reproduction guide](../../../analysis/layer6_v2/README.md). The committed files are a curated publication subset. Original run receipts retain historical hashes; the [import manifest](../../../docs/imported_artifacts.json) records the source bytes, and the [publication manifest](../../../docs/publication_manifest.json) identifies the repository copies. Editorial and path-portability changes are separate from the completed numerical runs.

## Figure

![Pre-TopK dictionary use](figure_A_dictionary_status.png)

## Published files

- [competition_correlations.csv](competition_correlations.csv)
- [feature_pretopk_status.csv](feature_pretopk_status.csv)
- [feature_selection_survival.csv](feature_selection_survival.csv)
- [figure_A_dictionary_status.png](figure_A_dictionary_status.png)
- [figure_B_frequency_vs_survival.png](figure_B_frequency_vs_survival.png)
- [figure_C_position_pressure.png](figure_C_position_pressure.png)
- [figure_D_unselected_positive.png](figure_D_unselected_positive.png)
- [named_feature_pretopk_summary.csv](named_feature_pretopk_summary.csv)
- [per_token_preactivation_summary.csv](per_token_preactivation_summary.csv)
- [position_competition_summary.csv](position_competition_summary.csv)
- [position_positive_count_distribution.csv](position_positive_count_distribution.csv)
- [provenance.json](provenance.json)
- [summary.json](summary.json)
- [temporal_position_competition_summary.csv](temporal_position_competition_summary.csv)
- [track_competition_summary.csv](track_competition_summary.csv)
- [unobserved_feature_status.csv](unobserved_feature_status.csv)
- [unselected_positive_cutoff_bounds.csv](unselected_positive_cutoff_bounds.csv)
- [unselected_positive_features.csv](unselected_positive_features.csv)
- [validation.json](validation.json)
