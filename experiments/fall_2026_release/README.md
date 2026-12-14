# MusicGen SAE research: Fall 2026 experimental snapshot

Status as of 12 December 2026. Additive release; earlier repository code and data remain authoritative. Source archives remain separately held and hashed. This snapshot preserves selected historical results and current exploratory analyses; it does not supersede earlier experiment records.

## Findings and scope
- FMA main study: 19,901 training tracks, 2,504 validation tracks, 2,571 held-out test tracks (not used). L6/L22, 4,096 latents each, top-32. 362/432 observed on validation; no full-clip features passed the 1–25% prevalence criterion. Non-observed is not proof of dead training latents.
- Retrospective interpretation: candidate labels remain unvalidated. Matched random and acoustic null comparisons do not support a clear advantage in the five coarse descriptors. Human/MOSS work is exploratory; individual annotation records are not included. See [discovery provenance](02_discovery/README.md).
- Generation diagnosis: prompt-dependent behavior in tested cases, mechanism unresolved. Gate 0 selected guitar and piano (3/3 pass each). Screening thresholds are heuristic.
- Controlled steering: 24 directions × 6 contexts = 144 nonzero runs, six baselines and two zero-dose verification runs. At a fixed positive layer-calibrated dose, intended SAE targets rise in 192/192 branch comparisons; this is local mechanical controllability, not verified musical control. Flags: 19/48 purposive, 6/48 matched SAE, 0/48 random residual. Consistency is descriptive; filtered comparisons change evaluated directions.
- CLAP: exploratory, 150 analytical clips under two amplitude conditions. Use the corrected analysis; original export has a flag metadata bug, and is preserved privately unchanged. No completed new listening assessment.
- Kazakh archive: metadata inventoried, proposed pilot only; no audio acquisition or transfer evaluation.

## Experiment guides

- [Representation and competition](01_representation/README.md)
- [Feature discovery, one-listener evidence, MOSS and retrospective controls](02_discovery/README.md)
- [Generation anomaly and prompt-dependent diagnostics](03_generation_diagnostics/README.md)
- [Gate 0 and teacher-forced intervention](04_gate0/README.md)
- [Controlled steering and the historical C/J pilot](05_steering/README.md)
- [Exploratory CLAP, amplitude sensitivity and correction](06_clap/README.md)
- [Kazakh metadata inventory and proposed pilot](07_cross_cultural/README.md)
- [Integrated numerical results and plotting code](08_integrated_results/README.md)

The [import manifest](FILE_MANIFEST.csv) documents the 128 original imported payloads at the December publication commit. It includes three aliases now represented by canonical files and documentation revised in this audit. [The current verifier](../../scripts/verify_fall_release.py) reads historical bytes at the recorded Git commit and checks the compact publication results separately. The [archive source index](source_archive_index.json) verifies whole archives and the [artifact register](../../docs/ARTIFACTS.md) describes the choice of authorized inputs. Original run manifests can list omitted members.

Research outputs described here exclude source audio, weights, activation caches, raw listening notes and keys, reserve identities, unpublished drafts and internal academic records. The public reproduction paths preserve numerical methods and isolate authorized evidence from the Git checkout's tracked files. [Publication coverage and gaps](../../docs/PUBLICATION_AUDIT.md)
