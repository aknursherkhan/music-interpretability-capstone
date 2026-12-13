# Fall capstone quantitative evidence packet — pre-listening

**Do not inspect until the condition-masked listening notes are complete.** This is a derived analysis, not new inference or a replacement for source archives.

## Scope
- Validation representation utilization from cached FMA validation statistics; non-observed is not proof of dead training latents.
- Retrospective observations are hypothesis-generating, not validation. Read REPORT(2).md, REPORT(3).md and ADDENDUM.md together; reused track 025028 affects the flatness comparison, so do not claim a robust null separation.
- Gate 0 fidelity table uses eligible six guitar/piano contexts and primary positions only; distinguish generated contexts from historical validation.
- Steering: two layers, four directions/group/layer, two prompts and three seeds, same baseline within each block, fixed positive dose (5% of calibrated median layer norm). Report 144 nonzero outputs plus six baselines and two zero verification generations separately. No independent clip-level tests or confirmatory p-values.
- Target activation measures compare the residual immediately before and after the same hook, not independently sampled unsteered runs. Random residual directions do not have a designated SAE target.
- Consistency is a direction-level median of pairwise acoustic-change cosines; descriptive and dependent. The unflagged analysis is selection-sensitive. The finite-cosine denominator in acoustic_group_summary.csv is explicit (the original group summary n_with_results can count directions with a shape summary but no cosine).
- Quality flags are heuristic screens, not perceptual labels. The CLAP correction replaces erroneous flag metadata only; original archive preserved. Compare paired differences, not differences of medians. CLAP is exploratory, sensitive to amplitude, not a validated semantic oracle.
- Listening status is pending. Do not equate any semantic contrast with validated concept control. No listening key or individual anonymous identities included.

## Manuscript figure candidates
1. Validation utilization (not a training death-rate figure).
2. Acoustic consistency at the direction level, showing all and unflagged estimates with surviving denominators.
3. Quality screening counts per layer/group (24 recordings per bar).
4. CLAP all-direction/all-contrast heatmap, including competing descriptions and controls.

Each plot has editable SVG and 300-dpi PNG. Captions need final review with the listening results.

## Cross-cultural preparation
The RTRK inventory has 1,500 metadata rows; 1,399 eligible for review, excluding 100 fairy tales and one short clip. Metadata lacks performer/composer fields. A proposed 60-file engineering pilot uses a size limit and permits generic lullaby title repeats; not the final inferential sample. No audio acquired or cross-cultural inference conducted. Full eligibility, composition/performer deduplication and licensing review remain pending.

## Reproduce
Run `python build_fall_quantitative_packet.py --inputs PATH_TO_SAVED_ARTIFACTS --output PATH_TO_DERIVED_OUTPUTS` with pandas, numpy and matplotlib. See source_receipt.json for exact input hashes and verified archive member counts. Historical CSVs are hashed as received, not regenerated from historical raw datasets. No changes to the authoritative Mac repository.
