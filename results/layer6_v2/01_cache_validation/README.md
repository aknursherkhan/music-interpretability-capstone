# Layer 6 Step 01: Validation cache and verification

The definitive cache covers 2,504 validation tracks, 1,497 positions per track and 3,748,488 vectors. Step 1 independently reconstructs the sparse counts and aggregate statistics and checks the recorded file manifest, shapes, dtypes, split metadata and reconstruction identity. The saved audit passed 549 checks with zero failures, covering 399 manifest entries and 31 arrays.

There are 119,951,616 positive selected events and 362 observed features. Among observed features, firing frequency and conditional positive coefficient have Spearman correlation −0.7202945868. The reconstruction-identity maximum relative discrepancy is 4.1524965 × 10⁻⁵, within the fixed 10⁻⁴ tolerance. Float32 accumulation differences are recorded individually.

[verification.json](verification.json) contains every check, tolerance and discrepancy. [feature_regression_baseline.csv](feature_regression_baseline.csv) provides all-feature counts, firing rates and coefficient summaries. The cache was opened read-only. Split metadata and saved declarations support validation-only scope; retrospective file-access history cannot be independently reconstructed.

## Reproduction and provenance

Analysis source: [`01_cache_validation.py`](../../../analysis/layer6_v2/01_cache_validation.py). Run from the repository root after restoring the external inputs and prior-step outputs described in the [reproduction guide](../../../analysis/layer6_v2/README.md). The committed files are a curated publication subset. Original run receipts retain historical hashes; the [import manifest](../../../docs/imported_artifacts.json) records the source bytes, and the [publication manifest](../../../docs/publication_manifest.json) identifies the repository copies. Editorial and path-portability changes are separate from the completed numerical runs.

## Published files

- [feature_regression_baseline.csv](feature_regression_baseline.csv)
- [verification.json](verification.json)
