# MusicGen SAE research: Fall 2026 experimental snapshot

Status as of 12 December 2026. Additive release; earlier repository code and data remain authoritative. Source archives remain separately held and hashed. This snapshot preserves selected historical results and current exploratory analyses; it does not supersede earlier experiment records.

## Findings and scope
- FMA main study: 19,901 training tracks, 2,504 validation tracks, 2,571 held-out test tracks (not used). L6/L22, 4,096 latents each, top-32. 362/432 observed on validation; no full-clip features passed the 1–25% prevalence criterion. Non-observed is not proof of dead training latents.
- Retrospective interpretation: candidate labels remain unvalidated. Matched random and acoustic null comparisons do not support a clear advantage in the five coarse descriptors. Human/MOSS work is exploratory; individual annotation records are not included. See [discovery provenance](02_discovery/README.md).
- Generation diagnosis: prompt-dependent behavior in tested cases, mechanism unresolved. Gate 0 selected guitar and piano (3/3 pass each). Screening thresholds are heuristic.
- Controlled steering: 24 directions × 6 contexts = 144 nonzero runs, six baselines and two zero-dose verification runs. At a fixed positive layer-calibrated dose, intended SAE targets rise in 192/192 branch comparisons; this is local mechanical controllability, not verified musical control. Flags: 19/48 purposive, 6/48 matched SAE, 0/48 random residual. Consistency is descriptive; filtered comparisons change evaluated directions.
- CLAP: exploratory, 150 analytical clips under two amplitude conditions. Use the corrected analysis; original export has a flag metadata bug, and is preserved privately unchanged. No completed new listening assessment.
- Kazakh archive: metadata inventoried, proposed pilot only; no audio acquisition or transfer evaluation.

## Layout
| Folder | Contents |
|---|---|
| `01_representation` | Validation prevalence, utilization and config evidence |
| `02_discovery` | Retrospective aggregate comparisons and null results |
| `03_generation_diagnostics` | Historical diagnostic code, notebooks, grid and summary outputs |
| `04_gate0` | Recovery, exact worker, frozen plan and calibration/teacher-forced tables |
| `05_steering` | Frozen functional protocol, Colab runner, source code and full numeric outcome tables; historical intervention code kept separate |
| `06_clap` | Evaluator notebook, original receipts, corrected numeric outputs and correction script |
| `07_cross_cultural` | Metadata-only preparation and source inventory receipts |
| `08_integrated_results` | Derived manuscript figures, tables and reproducible analysis script |

## Reproduction and privacy
The archived notebooks and scripts are preserved as executed; they may reference Colab-specific paths or private input ZIPs. Do not silently rewrite historical code or run expensive experiments. `FILE_MANIFEST.csv` verifies the 128 manifest-listed artifacts. `source_archive_index.json` retains archive-level verification but omits private member-level records for restricted listening materials, source audio and unpublished deliverables. The input copy in `import_inbox_2026-12-12/` remains unchanged and is not part of this release.

This snapshot contains no model weights, raw recordings, activation arrays, listener notes, blind keys, reserved test data, full FMA/Kazakh inventories, or unpublished manuscripts. Individual human notes are not included; the published human/MOSS evidence is aggregate and exploratory. Full replication requires authorized access to private archives; some historical training/extraction code remains in the authoritative repository. See the existing [`docs/ARCHIVE_INDEX.md`](../../docs/ARCHIVE_INDEX.md) before concluding any historical artifact is missing.

The MOSS-assisted comparison's provenance and limits are in [`02_discovery/README.md`](02_discovery/README.md). MusicGen and CLAP checkpoints are externally licensed assets and are not redistributed. The Kazakh archive is metadata-only here; its source-level CC BY-NC 4.0 label is not item-level permission to download or redistribute recordings. See the [attribution and licensing notes](../../README.md#attribution-and-licensing).

The `FILE_MANIFEST.csv` links each copied file to its exact source and hash; archived ZIP manifests refer to full original archives, not this extracted subset. Do not interpret omissions as missing original evidence.
