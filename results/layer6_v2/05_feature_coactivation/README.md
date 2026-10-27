# Layer 6 Step 05: Feature coactivation

Same-position coactivation and track-level firing-rate correlation measure different forms of association. The analysis covers all 65,341 unordered pairs of 362 observed features. Pair counts sum to 1,859,250,048, as required by 3,748,488 positions containing 32 distinct selected features each. The main token-level support threshold is 500 coactivations.

Lift divides observed coactivation by the product-of-marginals expectation. PMI is log lift; track-level Spearman correlation uses average ranks with ties. Fixed TopK selection induces dependence, so the marginal-product expectation serves as a descriptive reference. Connected components use lift thresholds 2, 4 and 8, with 4 designated as primary.

Beginning-localized features 684 and 2794 coactivate 49,741 times, with lift 24.37 and track-level correlation −0.163. Feature 467 shares one position with 2794 and none with 684. Feature 3411 has no edge at the primary lift threshold; its strongest track partner is 1751, with correlation approximately 0.687.

[named_feature_coactivation_summary.csv](named_feature_coactivation_summary.csv), [feature_components.csv](feature_components.csv), [feature_component_edges.csv](feature_component_edges.csv) and [observed_feature_index.csv](observed_feature_index.csv) retain the compact evidence. Large all-pair tables and matrices remain external. [validation.json](validation.json) records count identities, 443 independent Boolean pair checks and historical deterministic reruns. Shared timing, genre and artist composition can contribute to the observed associations.

## Reproduction and provenance

Analysis source: [`05_feature_coactivation.py`](../../../analysis/layer6_v2/05_feature_coactivation.py). Run from the repository root after restoring the external inputs and prior-step outputs described in the [reproduction guide](../../../analysis/layer6_v2/README.md). The committed files are a curated publication subset. Original run receipts retain historical hashes; the [import manifest](../../../docs/imported_artifacts.json) records the source bytes, and the [publication manifest](../../../docs/publication_manifest.json) identifies the repository copies. Editorial and path-portability changes are separate from the completed numerical runs.

## Figure

![Feature coactivation](figure_A_token_association_matrix.png)

## Published files

- [feature_component_edges.csv](feature_component_edges.csv)
- [feature_components.csv](feature_components.csv)
- [figure_A_token_association_matrix.png](figure_A_token_association_matrix.png)
- [figure_B_token_vs_track.png](figure_B_token_vs_track.png)
- [figure_C_component_sizes.png](figure_C_component_sizes.png)
- [named_feature_coactivation_summary.csv](named_feature_coactivation_summary.csv)
- [observed_feature_index.csv](observed_feature_index.csv)
- [provenance.json](provenance.json)
- [validation.json](validation.json)
