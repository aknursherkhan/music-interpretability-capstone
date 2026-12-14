# Repository audit and research chronology

Audit date: 27 October 2026. The remote default branch was `main` at `5ee4f896fa88fd8af8c6176fc7e9c84e4e1bd5e9`. Other remote heads were `hf-capstone-v1` at `1bb08746cb1220b98e620c23af4a6ebd9fcb19a8` and `audiocraft-v1` at `a3c20b6990aa2033ac399ba9e5cda4600db13725`.

## Exact previous coverage

The last substantive results update was `c242467` on October 22: completed Layer 6 sentinel training, frozen full-validation summary scan, summary-based EDA, selected figures and training/recovery source. Commits `73fdc3a` and `5ee4f89` subsequently edited the top-level README. At that point the definitive cache was explicitly in progress. None of the eight `layer6_v2` analysis scripts, corresponding step reports, or Layer 22 completion artifacts existed on `main`.

Production extraction had separate coverage: `hf-capstone-v1` contained the implementation, exclusion policy and tests through September 30 commit `1bb0874`. Its seven commits after the shared preliminary baseline were absent from `main`. This update integrates that branch while preserving the October results. `audiocraft-v1` remains a historical alternative implementation.

## Chronological evidence

| Date | Work | Evidence and qualification |
| --- | --- | --- |
| September 28–30 | FMA manifest, MPS feasibility, extraction implementation and source exclusions | Integrated branch commits and production protocol |
| October 3 | Production extraction completed | Research-log date; local final state and 1,564 group commit records confirm accounting |
| October transition | Mac storage/memory limitation; Kaggle compute with Azure storage and recovery | Retrospective log; exact local-failure date unresolved |
| By October 22 | Layer 6 training, frozen summary scan and earlier EDA complete | Previously committed source, counters and result provenance |
| October 23, 13:23 UTC | Step 1 definitive-cache verification | `results/layer6_v2/01_cache_validation/verification.json:created_utc` |
| October 23, 14:14 UTC | Step 2 temporal analysis | Step 2 `provenance.json:analysis_timestamp_utc` |
| October 23, 16:00 UTC | Step 3 genre/firing-rate analysis | Step 3 `provenance.json:analysis_timestamp_utc` |
| October 24, 20:20 UTC | Step 4 artist-aware verification | Step 4 `provenance.json:validation_timestamp_utc` |
| October 25, 01:34 UTC | Step 5 coactivation verification | Step 5 `validation.json:validation_timestamp_utc` |
| October 25, 13:20 UTC | Step 6 pre-TopK verification | Step 6 `validation.json:validation_timestamp_utc` |
| October 25, 14:30 UTC | Step 7 reconstruction | Step 7 `provenance.json:timestamp_utc` |
| October 25, 16:17 UTC | Step 8A listening package | Step 8A `provenance.json:timestamp_utc`; annotation pending |
| October 26 | Layer 22 recovery and training completion | Final Layer 22 counters |
| October 27 | Layer 22 export/cache verification and finalization | Final results ZIP, checksum sidecar, cache audit and final summary |

The [reproducibility record](REPRODUCIBILITY.md) describes the October scientific scope and [the Fall snapshot](../experiments/fall_2026_release/README.md) documents the subsequent validation, exploratory listening, generation, steering and evaluation work.
