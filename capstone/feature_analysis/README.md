# Frozen Layer 6 validation pipeline

This package exports a completed sentinel's model tensors and computes bounded-memory validation summaries. It does not train, restore training state, upload to storage or evaluate the test split. The full-validation scan completed on CUDA; the original code and output hashes are recorded in the external run package.

Public-copy changes: cloud account/prefix are environment settings, the frozen plan and reference source directory are explicit inputs, and tests use synthetic metadata plus a licensed SAE Lens 5.3.2 TopK excerpt. Encoding and aggregation are unchanged. These changes produce new source hashes and are not a claim of a new CUDA equivalence run.

## Local checks

Install PyTorch, NumPy, Matplotlib and pytest in an appropriate environment, then run from the repository root:

```sh
python -m pytest capstone/feature_analysis/tests -q
```

The optional metadata check uses `CAPSTONE_AUDIT_DIR` (default `inputs/metadata/audit`) and skips when the external audit is unavailable. The tests use synthetic tensors and verify TopK equivalence, dense-reference statistics, provenance, decoder normalization, immutable exports and corruption/incomplete-checkpoint rejection. They do not need cloud access or trained weights.

## Research inputs

Inference requires the frozen `weights.pt` and `artifact.json`, the audited extraction metadata directory and access to the corresponding activation shards. Export also requires the original frozen sentinel plan and authorized access to its completed recovery checkpoint. These inputs are intentionally external; a fabricated plan or other corpus will fail validation.

For cloud reads set `CAPSTONE_AZURE_ACCOUNT` and `CAPSTONE_SENTINEL_PREFIX` in the environment. Authenticate through Azure CLI, or use `--auth environment` with Azure Identity environment credentials. Credentials must stay outside source control. Export uses the original container names and exact completed counters.

```sh
python -m capstone.feature_analysis.export \
  --expected-plan inputs/sentinel-plan.json --output outputs/frozen-sae --auth cli
python -m capstone.feature_analysis.run \
  --artifact inputs/raw-recovery --audit inputs/metadata/audit \
  --device cpu --limit-tracks 2 --output outputs/validation-smoke
```

Each output directory must be fresh. For a full scan use `--device cuda --full-validation` and a new output directory. `--local-blobs inputs/blobs` allows verified local shards instead of cloud reads. The CUDA gate additionally requires `--reference-root` pointing to the original audited training package, `--expected-plan`, `--exports`, `--audit` and `--output`; inspect `python -m capstone.feature_analysis.gate --help` for the interface.

Exporting the original recovery checkpoint uses Python deserialization and is intended only for the trusted, checksum-verified project checkpoint. Portable inference loads only validated tensors with `weights_only=True`.

## Definitions

`feature_summary.csv` records positive counts/fractions, active-track counts and positive-only mean/max coefficients. `top_examples.csv` stores top positions, not independent tracks. `genre_selectivity.csv` describes track-presence lift, not activation intensity or semantics. `coverage.csv` is manifest-order cumulative coverage. `activation_traces.csv` contains only configured diagnostic features/tracks (defaults: features 0–3 in two tracks).

Raw-recovery and decoder-normalized exports have identical encoding but potentially different reconstruction. Use raw-recovery weights when comparing with the sentinel probe. Do not infer full-validation reconstruction quality from the earlier probe MSE.
