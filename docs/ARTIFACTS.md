# Artifact register

The repository versions compact research outputs, figures, validation receipts and analysis source. The [import manifest](imported_artifacts.json) records original bytes and source labels. Labels identify archive or workstation artifacts for authorized restoration. The [publication manifest](publication_manifest.json) records hashes after editorial and portability changes.

| Artifact | Original artifact | Repository coverage |
| --- | --- | --- |
| Production extraction | `activation-production-v2/` | Final state and derived split accounting; full metadata and activations external |
| Layer 6 training | `$CAPSTONE/kaggle-packages/capstone-sentinel-l6-4x-k32.tar.gz` | Selected recipe, observer, recovery and RNG source; prior source hashes retained |
| Layer 6 summary EDA | `$CAPSTONE/outputs/layer6_eda/` | Earlier selected results under `results/layer6_validation/` |
| Layer 6 definitive cache | `$CAPSTONE/data/validation-cache/l6-4x-k32-definitive-validation-cache/` | Step 1 verification and baseline; builder source; arrays and weights external |
| Layer 6 Steps 1–8A | `$CAPSTONE/outputs/layer6_v2/` and `$CAPSTONE/analysis/layer6_v2/` | Eight scripts, standalone reports, PNG figures and selected CSV/JSON evidence |
| Layer 22 deployment | `$CAPSTONE/kaggle-packages/capstone-layer22-production.tar.gz`; audited workspace copy `layer22_recovery_audit/layer22-production/` | Stage controller, cache builder, validator and pinned runtime requirements |
| Layer 22 final results | `Layer22_Final_Results.zip` and `.zip.sha` | Final summary, scientific config, environment, preflight, smoke, historical verification, cache manifest and independent archive audit |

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

## Fall external evidence

The [Fall archive index](../experiments/fall_2026_release/source_archive_index.json) supplies known ZIP identities. Ask the repository maintainer for authorization and exact copies. The names and hashes identify artifacts. They are separate from a public download entitlement.

| Authorized artifact | Used for |
| --- | --- |
| `steering_CJ_v2_inputs.zip`, `cj_v2_run01_export.zip` | Historical C/J pilot configuration, interventions, raw waveforms and anomaly evidence. The input archive contains frozen SAEs. |
| `musicgen_seed42_diagnostic_inputs.zip`, original CFG3 and CFG1 Colab ZIPs, `musicgen_historical_grid_v1_results.zip` | Exact December baseline samples, prepared reference, token alignment, offline controls and prompt diagnostics. |
| `moss_blinded_input_141.zip`, `moss_caption_batch_v2_export.zip` and authorized discovery-analysis tables | Caption replay, human-derived coding and exact discovery reanalysis. The [replay receipt](../experiments/fall_2026_release/02_discovery/replication/input_receipt.json) lists required input filenames and hashes. |
| `gate0_intermediate_v1_capture.zip`, `gate0_intermediate_v1_results.zip` | Gate 0 calibration, original cached states and teacher-forced inputs. |
| `functional_steering_v1_results.zip`, `functional_clap_eval_v1_results.zip` | Original functional waveforms and scores for the CPU flag correction. See the [correction receipt](../experiments/fall_2026_release/06_clap/corrected_analysis/correction_receipt.json) for exact hashes. |
| `kazakh_music_inventory_v1_1.zip`, `kazakh_music_pilot_v1_2_proposed.csv` | Saved metadata inventory, candidate queue and separately proposed pilot. |

The CUDA recovery archive is referenced by the October deployment receipts. Its offloaded members were not needed for this audit. Exact reruns of training require the complete authorized deployment packages and data manifests. Numerical public checks can run independently. Published result ZIP manifests describe the original full archives, including members excluded from Git.
