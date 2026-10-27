# Layer 6 Step 07: Reconstruction

Reconstruction is evaluated over all 3,748,488 validation positions using cached input, reconstruction and residual squared norms and input–reconstruction dot products. The identity `||x − x_hat||² = ||x||² + ||x_hat||² − 2 x·x_hat` passes the fixed relative tolerance 10⁻⁴, with maximum relative discrepancy 4.1524965 × 10⁻⁵.

| Metric | Value |
| --- | ---: |
| Coordinate MSE | 0.0028236679757829416 |
| Mean reconstruction cosine | 0.9814798331 |
| Mean per-position relative squared error | 0.0367173329 |
| Centered R² | 0.7380644885 |
| Uncentered energy preservation | 0.9676361448 |
| Mean reconstruction/input norm ratio | 0.9811950060 |

Coordinate MSE divides total residual squared error by positions × 1,024. Centered R² uses the centered input sum of squares. Uncentered energy preservation uses total input energy. The fixed 4,096-row training diagnostic reports a separate MSE of 0.00284519535. Reconstruction norms are smaller than input norms at 99.18% of positions.

[summary.json](summary.json), [global_reconstruction_summary.csv](global_reconstruction_summary.csv), [track_reconstruction_summary.csv](track_reconstruction_summary.csv) and [temporal_reconstruction_profile.csv](temporal_reconstruction_profile.csv) provide global and stratified results. [validation.json](validation.json) records exact agreement with Step 1 and historical two-run checks of 27 products. These representation-level diagnostics establish reconstruction behavior; causal effects on generated audio remain to be measured.

## Reproduction and provenance

Analysis source: [`07_reconstruction_analysis.py`](../../../analysis/layer6_v2/07_reconstruction_analysis.py). Run from the repository root after restoring the external inputs and prior-step outputs described in the [reproduction guide](../../../analysis/layer6_v2/README.md). The committed files are a curated publication subset. Original run receipts retain historical hashes; the [import manifest](../../../docs/imported_artifacts.json) records the source bytes, and the [publication manifest](../../../docs/publication_manifest.json) identifies the repository copies. Editorial and path-portability changes are separate from the completed numerical runs.

## Figure

![Reconstruction](figure_A_reconstruction_distribution.png)

## Published files

- [artist_reconstruction_summary.csv](artist_reconstruction_summary.csv)
- [competition_error_bins.csv](competition_error_bins.csv)
- [feature_reconstruction_context.csv](feature_reconstruction_context.csv)
- [figure_A_reconstruction_distribution.png](figure_A_reconstruction_distribution.png)
- [figure_B_temporal_reconstruction_profile.png](figure_B_temporal_reconstruction_profile.png)
- [figure_C_reconstruction_vs_topk_pressure.png](figure_C_reconstruction_vs_topk_pressure.png)
- [figure_D_track_reconstruction_by_genre.png](figure_D_track_reconstruction_by_genre.png)
- [genre_reconstruction_summary.csv](genre_reconstruction_summary.csv)
- [global_reconstruction_summary.csv](global_reconstruction_summary.csv)
- [high_error_positions.csv](high_error_positions.csv)
- [low_error_positions.csv](low_error_positions.csv)
- [named_feature_reconstruction_summary.csv](named_feature_reconstruction_summary.csv)
- [provenance.json](provenance.json)
- [reconstruction_competition_correlations.csv](reconstruction_competition_correlations.csv)
- [reconstruction_error_concentration.csv](reconstruction_error_concentration.csv)
- [summary.json](summary.json)
- [temporal_reconstruction_profile.csv](temporal_reconstruction_profile.csv)
- [track_reconstruction_summary.csv](track_reconstruction_summary.csv)
- [validation.json](validation.json)
