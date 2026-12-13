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
