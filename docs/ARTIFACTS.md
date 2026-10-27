# Artifact register

The repository versions compact research outputs, figures, validation receipts and analysis source. The [import manifest](imported_artifacts.json) records original bytes and source paths; `$CAPSTONE` denotes the author's `~/Documents/Capstone`, and `$WORKSPACE` denotes the local project workspace. The [publication manifest](publication_manifest.json) records hashes after editorial and portability changes.

| Artifact | Original location | Repository coverage |
| --- | --- | --- |
| Production extraction | `~/MusicCapstone/activation-production-v2/` | Final state and derived split accounting; full metadata and activations external |
| Layer 6 training | `$CAPSTONE/kaggle-packages/capstone-sentinel-l6-4x-k32.tar.gz` | Selected recipe, observer, recovery and RNG source; prior source hashes retained |
| Layer 6 summary EDA | `$CAPSTONE/outputs/layer6_eda/` | Earlier selected results under `results/layer6_validation/` |
| Layer 6 definitive cache | `$CAPSTONE/data/validation-cache/l6-4x-k32-definitive-validation-cache/` | Step 1 verification and baseline; builder source; arrays and weights external |
| Layer 6 Steps 1–8A | `$CAPSTONE/outputs/layer6_v2/` and `$CAPSTONE/analysis/layer6_v2/` | Eight scripts, standalone reports, PNG figures and selected CSV/JSON evidence |
| Layer 22 deployment | `$CAPSTONE/kaggle-packages/capstone-layer22-production.tar.gz`; audited workspace copy `layer22_recovery_audit/layer22-production/` | Stage controller, cache builder, validator and pinned runtime requirements |
| Layer 22 final results | `~/Downloads/Layer22_Final_Results.zip` and `.zip.sha` | Final summary, scientific config, environment, preflight, smoke, historical verification, cache manifest and independent archive audit |

Layer 6 cache-manifest SHA-256: `b8f9bbab16a4238251b1c3365fe916504c6cf3d0554850a27d34ab9e2f3b12a1`.

Layer 22 archive SHA-256: `fb5a6b561766d64f285bb094d6950a5bda6e931591ff8a158a8310836d5d3ce4`. Archive size: 1,243,879,090 bytes. Run members reside under `l22-runs/8595f80382f94bbbaaf09b0a3a598038/`. Cache-manifest SHA-256: `a6c0d8509b878eae157e1368731c317a6f56f3ba228317ef5fe03d1467a2b925`.

## External access and omitted products

Public download links for the complete caches, deployment packages, checkpoints and audio have not been established. Azure durable references identify private storage objects; access requires separately provisioned authorization. No signed Azure URLs or credentials are included.

The Layer 6 publication subset retains CSV files smaller than 4 MB, JSON receipts and PNG figures. Large full-comparison tables, numerical matrices, duplicate PDF/SVG renderings and audio remain in the original packages. Step 8A's unblinding key remains external to preserve the listener workflow. Run provenance inventories describe the complete historical package and can include files absent from this curated subset.

The original training checkpoint bytes were not independently fetched from Azure. Layer 22 exported weights and every cache-manifest member were checked directly inside the downloaded ZIP. Layer 6 historical receipts document prior full-cache verification; this update checks the imported evidence and selected numerical summaries without repeating model inference or all dense-array analyses.

## Integrity

For the original Layer 22 download:

```sh
shasum -a 256 -c Layer22_Final_Results.zip.sha
```

For the publication subset, run `python scripts/verify_research_publication.py` from the repository root. Historical source/output hashes apply to original files. Current repository hashes are recorded separately because README editing and path portability change file bytes.
