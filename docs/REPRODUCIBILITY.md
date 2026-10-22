# Reproducibility and provenance

## Evidence used for this update

- The public repository at `6b1fbe3` (27 September 2026).
- Completed `sentinel-results.json` and its frozen plan: requested horizon 29,791,797, actual exposure 29,791,808, 930,994 steps, status `complete`.
- The completed `feature-full-val-l6-4x-k32-final` summary package: validation split, Layer 6, 2,504 tracks, 3,748,488 vectors, raw-recovery export, status `complete`, scope `full-validation-cuda`.
- The 22 October full-validation EDA, its input hashes, analysis source and derived results.
- The latest recorded definitive-cache update: running on Kaggle, without a verified completion artifact.

The reviewed full-validation archive SHA-256 is `1bf7547725aa11e7edd57bd3516dbe8a8089bea30a9ce20fbd15f6a9faf5058f`. Original output hashes and EDA versions are retained in [`results/layer6_validation/provenance.json`](../results/layer6_validation/provenance.json). This checks the exported package; it does not independently verify absent model weights, upstream activation shards or all extraction metadata.

The frozen plan's packaged JSON had different whitespace from its canonical representation. The parsed content matched the recorded canonical hash. Preserve the original serialized plan when checking strict byte identity; do not substitute a reformatted public summary for the original anchor.

## Environments and source identity

Training used Python 3.10.21, PyTorch 2.3.0/CUDA 12.1, SAE Lens 5.3.2 and the audited upstream recipe based on commit `a378cbb264f409c5b79413e78e7f2f10f19a45dc`. The selected training files are unchanged and have per-file hashes. Exact training replay requires the original package and full pinned environment, not just the small source record here.

EDA used Python 3.12.2, NumPy 1.26.4, pandas 2.2.2, SciPy 1.13.1, Matplotlib 3.8.4 and scikit-learn 1.4.2. The EDA requirements are separate from training. The input/output arguments replace a local absolute path; the statistics are unchanged. The report-finishing script was reduced to its numerical ranking-sensitivity calculations.

The public validation pipeline replaces deployment account/prefix constants with environment variables and makes the external plan/reference directory explicit. Synthetic test fixtures replace deployment metadata. Its new source hashes must not be substituted for the historical run's hashes. The inference and aggregation logic is unchanged, but local CPU tests are not a fresh CUDA parity or full-validation run.

## External artifacts

Research reproduction requires the original summary CSV package for EDA, and frozen weights plus audited metadata/activation shards for inference. Training additionally needs the full audited deployment package and its environment. These are not published here. No audio, raw activations, weights, Azure credentials, account-specific receipts or cache binaries are committed by this update.

Keep generated results in `outputs/`, private inputs in `inputs/`, and environment settings outside Git. Only the explicitly selected aggregate results and three research figures under `results/layer6_validation/` are versioned. The definitive cache remains external and in progress until its completion, shapes, hashes and agreement with the prior summaries are verified.

## Checks on this repository update

The portable validation suite passed 12 tests; one metadata integration test skipped because the external audit was not supplied. The EDA rerun matched all saved metrics exactly, and both ranking-sensitivity tables matched the original outputs. All six selected training source hashes matched the executed package. Python/JSON parsing, relative documentation links, the staged diff and excluded-file/credential-pattern checks passed. No GPU inference, training or test-set evaluation was performed for this update.
