# Layer 22 SAE training, recovery and validation

Layer 22 completed the same fixed sentinel recipe as Layer 6 on October 26–27, 2026. The scientific configuration differs only in `hook_layer` (5 to 21) and `hook_name` (`hook_layers.5` to `hook_layers.21`). [Configuration comparison](../../results/layer22/layer22_vs_layer6_config_diff.json) and [final summary](../../results/layer22/FINAL_SUMMARY.json) record the executed condition.

## Training and recovery

The model uses 1,024 inputs, 4,096 features, signed TopK-32 followed by ReLU, float32 and seed 42. Training retained the original initialization, geometric-median decoder bias, Adam settings, L1 schedule and buffer mixing. The requested horizon was 29,791,797 vectors; completion reached 29,791,808 vectors and 930,994 optimizer updates. The runtime used Python 3.10.21, PyTorch 2.3.0/CUDA 12.1, SAE Lens 5.3.2 and Tesla T4 hardware.

Run identifier: `8595f80382f94bbbaaf09b0a3a598038`. The research log records recovery from an Azure checkpoint at approximately step 818,800, followed by completion on October 26. The final checkpoint generation is `bc105f896adb4ca9a33a6c9f5da851e6`; its recorded SHA-256 is `0ff27fd539a369badbc3dd4adcef5fbacd64a1a91a5128dba1711782fdee4791`. The ZIP contains exported weights and final checkpoint metadata. Remote checkpoint bytes were not downloaded during this audit.

## Export, cache and finalization

The raw-recovery export has weight SHA-256 `65202b7f670c4801c44e095b25d41f0a0dd342ab6d40058e465a350198f51dda`. A separate decoder-normalized export preserves distinct reconstruction semantics. The saved final report records a passing export gate and cache verification.

An earlier cache attempt stopped at 2,025 of 2,504 tracks when the Kaggle session ended. The [October 27 log](https://app.notion.com/p/406623f498498156a092d17a5c0252a2) records restarting export/cache/verification/finalization from the completed model and rebuilding the cache from the beginning.

The completed cache contains 2,504 tracks, 1,497 positions per track, 3,748,488 vectors and 119,951,616 positive selected events. It observes 432 features, leaving 3,664 unobserved after selection. Full-validation coordinate MSE is **0.0034816329355558365**. The fixed diagnostic cohort's final MSE is **0.0036203493364155293**; its sampling scope is separate.

[archive_verification.json](../../results/layer22/archive_verification.json) independently checks the local ZIP and 369 cache/weight entries. The imported builder and validator matched the archive byte for byte before publication punctuation edits; the controller is retained from the audited local deployment package. [verification.json](../../results/layer22/cache-validation/verification.json) preserves the historical cache audit. Detailed Layer 22 temporal, genre, coactivation, interpretation and steering analyses remain pending.

## Source and reproduction

[source/workflow.py](source/workflow.py) records the audited stage controller; [source/build_cache.py](source/build_cache.py) and [source/validate_cache.py](source/validate_cache.py) record cache construction and validation. These selected files require the original complete `capstone-layer22-production` deployment package, including `sentinel/`, `cuda_recovery_rngfix/`, `cuda_migration_v2/`, `capstone/`, anchors and inventories. Source identity and package locations are listed in the [artifact register](../../docs/ARTIFACTS.md).

The original notebook uses private Kaggle inputs and secret-managed Azure authentication. Its stages verify the environment and corpus, prepare or recover the frozen run, train to the fixed horizon, export, gate, cache, verify and finalize. Recovery requires matching runtime/GPU identity and valid durable state. A paused run resumes training before export. A completed run can proceed directly through downstream stages using its verified checkpoint. Full deployment reproduction requires the archived package and credentials provisioned outside Git.
