# Layer 22 definitive validation analysis

The November 3 analysis used the verified final recovery archive and the same 2,504 validation rows as Layer 6. Layer 22 selected 432 latents, with 2,707 never positive and 957 positive but never selected. It had a full-validation coordinate MSE of 0.003481633, centered R² of 0.718343 and mean cosine of 0.957188. The [cross-layer comparison](layer_comparison.csv) preserves these numbers alongside Layer 6. Raw MSE depends on the layer's representation scale.

- [Validation feature counts](feature_summary.csv) and [temporal metrics](temporal_feature_metrics.csv)
- [Genre support](genre_support.csv), [strongest track-level genre effects](top_track_genre_associations.csv) and [artist-robustness estimates](artist_robustness.csv)
- [Coactivation comparison](coactivation_layer_comparison.csv), [supported pairs](top_supported_pairs.csv) and [components](component_membership.csv)
- [Competition per position](../competition/position_competition.csv), [error correlations](competition_error_correlations.csv) and [genre reconstruction](genre_reconstruction.csv)

The [receipt](source_receipt.json) identifies the original selected tables and the historical script hashes. The original feature-summary hash was unavailable and the receipt labels its newly verified resident bytes. [Replay instructions](../../../analysis/layer22_v2/README.md) require authorized arrays and weights. The rendered listening subset was incomplete and supported exploratory discovery only.
