# Representation diagnostics

The L6 and L22 dictionaries have 4,096 latents each, a 1,024-coordinate input and TopK-32. The frozen validation comparison uses 2,504 FMA-medium tracks and 3,748,488 retained positions. [Per-latent prevalence](prevalence_8192_features.csv), [window counts](prevalence_window_summary.csv) and [the measurement receipt](prevalence_summary.json) distinguish event firing rates from clip prevalence. The 10-second analyses slice existing residual-token sequences with their left context intact. Independent encoding of new 10-second clips was outside this check.

The [L6 competition table](../../../results/layer6_v2/06_pretopk_competition/feature_selection_survival.csv) and [L22 competition table](../../../results/layer22/competition/feature_status.csv) distinguish nonpositive latents, positive responses excluded by TopK, and selected responses. Validation inactivity alone cannot establish that a latent was dead during training. The original 4×/k=32 training configurations are documented in the [Layer 6 guide](../../l6_sentinel/README.md), [Layer 22 executed config](../../../results/layer22/layer22_config.json) and [exact config comparison](../../../results/layer22/layer22_vs_layer6_config_diff.json).

The browser-numbered survival table in the original import was a byte-identical copy of the L6 table. The other two copied config files also match the canonical files above. The original import manifest and commit preserve the copied paths and hashes.

The [Layer 22 validation analysis](../../../results/layer22/validation_analysis/README.md) supplies the completed temporal, genre, artist, coactivation and reconstruction comparison tables, with a portable version of the original analysis scripts.
