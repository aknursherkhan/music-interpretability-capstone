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
| October 26 | Peer presentation and advisor check-in; Layer 22 recovery and training completion | Research-log entries and final Layer 22 counters |
| October 27 | Layer 22 export/cache verification and finalization | Final results ZIP, checksum sidecar, cache audit and final summary |

Run timestamps refine broad retrospective date ranges in Notion. The available “Run extraction audit” chat view exposes the recent Step 7 review and Step 8A preparation request; it returns no older-page cursor. Several “Checkpoint Recovery Safety” assistant responses appear only as content-reference placeholders. Local scripts, output receipts and the current research log therefore supply the primary numerical evidence.

## Corrections and research boundaries

- The definitive Layer 6 cache and Steps 1–7 are complete. Step 8A package generation is complete; listener results remain pending.
- Full-corpus temporal profiles revise the strongest-example boundary impressions for features 3998, 2051 and 2334.
- Step 6 gives 2,322 never-positive and 1,412 positive-but-unselected features, superseding the older approximate 3,575/159 partition.
- Layer 6 full-validation coordinate MSE is 0.0028236679757829416; the previously documented 0.00284519535 is the fixed-probe diagnostic. Layer 22 likewise separates full-validation 0.0034816329355558365 from probe 0.0036203493364155293.
- Both completed SAEs use one seed and the same 4×/k=32 condition. The broader configuration grid remains planned.
- Held-out test activations were prepared during production extraction. Subsequent model evaluation and interpretation reported here remain validation-only.

The October 26 [advisor notes](https://app.notion.com/p/406623f49849816aaa50fc44614348ec) recommend expert musical labeling and both frozen-SAE transfer to Kazakh/Central Asian music and a separately trained SAE comparison. Dataset selection, matching, embedding-based comparison and steering protocols remain to be specified. These meeting notes are retrospective recollections.

## Sources

[Current research log](https://app.notion.com/p/1a2b759387b64187b4bb4c6fc301104c), [production completion](https://app.notion.com/p/406623f4984981509685d8b0046e0d76), [compute transition](https://app.notion.com/p/406623f498498136bdc6c34f70078237), [Layer 22 recovery](https://app.notion.com/p/406623f4984981ddba86d3a847915003), [Layer 22 finalization](https://app.notion.com/p/406623f498498156a092d17a5c0252a2), and local artifact paths enumerated in [ARTIFACTS.md](ARTIFACTS.md). Notion access depends on workspace permissions. Private links are cited as provenance and carry no authentication tokens.
