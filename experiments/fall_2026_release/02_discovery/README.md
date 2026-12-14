# Retrospective discovery and MOSS comparison

This folder contains aggregate retrospective feature analyses, acoustic and random controls, lexical-permutation summaries, and paired-term contrasts. Interpret them as hypothesis-generating. Candidate labels remain unvalidated; matched random and acoustic-null comparisons do not establish a clear advantage over the five coarse acoustic descriptors. Repeated tracks and dependence across comparisons limit inferential claims.

## MOSS provenance

The main 141-excerpt batch used [MOSS-Music-8B-Instruct](https://huggingface.co/OpenMOSS-Team/MOSS-Music-8B-Instruct), developed by the OpenMOSS Team, MOSI.AI and Shanghai Innovation Institute. The audit configuration was:

- Model revision: `bf0bacb6ef934296b3cea5d0dd36b2dfbf719c3a`
- Source revision: `fb6f00169c3b6d469c8c22720df949e047aad1e5`
- Quantization: 4-bit NF4, double quantization enabled, FP16 computation
- Decoding: greedy (`do_sample=False`), maximum 256 new tokens

The initial 16-excerpt pilot used the same named model and inference settings, but its exact model revision was not recorded. The imported aggregate table [`moss_paired_term_contrasts.csv`](moss_paired_term_contrasts.csv) contains paired term counts and feature-swap null summaries, not individual listener notes. The human/MOSS comparison is exploratory and is not independent validation of feature meaning.

Citation: OpenMOSS Team (2026), [MOSS-Music Technical Report](https://github.com/OpenMOSS/MOSS-Music), [MOSS-Music-8B-Instruct model card](https://huggingface.co/OpenMOSS-Team/MOSS-Music-8B-Instruct).

## Provenance and boundaries

The paired-term data are summaries from the documented experiment; no listening key or individual annotations are published in this snapshot. No new model inference was run for this import. For the complete set of limitations and interpretation cautions, see the [snapshot overview](../README.md) and [integrated-results notes](../08_integrated_results/README.md).

## Discovery, interpretation and comparison

The original 24-feature shortlist used frozen selection strata. Three candidates lacked admissible listening pairs. The retained set had 19 purposive features and two historical random references, W and X. The retrospective acoustic comparison added 19 matched random SAEs, drawn at seed 20261210 outside the historical shortlist within layer and firing-rate strata. Strong and weak windows use selected TopK firing over 250 positions, with genre, time and artist matching. The four-pair historical listening packet and the two-pair matched acoustic packet have different roles and are kept separate.

The [frozen rubric](RUBRIC.md), [marker plan](evidence_plan.json) and [coded assessment](coded_feature_assessment.csv) separate association, human/MOSS agreement, activation bounds and competing explanations. The single listener contributed 130 annotated clip slots across two complementary exports. Reveal timing could not be established. For 21 primary feature outcomes, one shared the hypothesized high direction, one conflicted and 19 were unresolved. Marker selection was retrospective. The published table contains consented, coded research evidence at feature level. Free text, session timestamps, recording membership and the key are held in the authorized source bundle. No independently validated label is available.

The [frozen analysis plan](replication/PLAN.json) describes exact acoustic matching and 50,000 lexical swaps, including reuse blocks by waveform, track and artist. The acoustic reference uses 512 draws per template from a discovery-only pool, with duration, time and genre preserved. Realized activation gaps differed across groups. The flatness comparison was sensitive to a near-silent track reused in seven matched random features. The post hoc check dropped those features and their matched counterparts. The matched median flatness gap fell in magnitude from −0.027300 to −0.005985. The original empirical null applies to the original sample. [Matched activation gaps](activation_gap_summary.csv) · [Acoustic reference](acoustic_null_group_summary.csv) · [Lexical swaps](lexical_permutation_summary.csv) · [Track-reuse sensitivity](track_reuse_sensitivity.csv)

## Independent validation boundary

The discovery reserve is a subset of the FMA validation domain after artist exclusions for earlier listening and presentation exposure. Its deterministic eligibility checks used surviving artists, resident valid audio and exact source/decoded PCM deduplication, without consulting target-feature scores for eligibility. Exact hashes cannot identify all alternate encodes or different edits. A prospective protocol would freeze hypotheses and rivals, counterbalance sides, record responses before reveal, and account for artist, clip and rater dependence. Previously scheduled final listening and independent semantic confirmation remain pending. The separate official FMA test partition was not used for these analyses. Reserve membership, clips and mappings are held separately.

## Reproduction without inference

The archived [CPU replay](replication/replay.py) uses the original assessment, null and permutation logic with portable input paths. Request the saved discovery-analysis input bundle, including the authorized same-source MP3s under `audio/`, with the exact filenames in [the input receipt](replication/input_receipt.json). It includes clip-level evidence and must stay outside Git. The original model and caches are unnecessary for this replay. Python 3.11+ with NumPy, matplotlib and FFmpeg is required. The receipt gives the original versions.

```sh
python experiments/fall_2026_release/02_discovery/replication/replay.py --inputs /path/to/authorized-discovery --output outputs/discovery-replay
python experiments/fall_2026_release/02_discovery/replication/track_reuse.py outputs/discovery-replay/assessment --track 25028
```

The [MOSS runner](moss_batch/moss_caption_batch_v2.ipynb) is a source-separated adaptation of the archived notebook. Attach the authorized blinded 141-excerpt pack and the pinned upstream source at the path in the first code cell. The [frozen config](moss_batch/run_config.json) contains the original caption prompt, per-file revisions and hashes. The local [postprocessor](moss_batch/postprocess.py) can use saved captions without rerunning MOSS. GPU captioning is separate from the CPU replay.
