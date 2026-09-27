# Process record — 23 September 2026

## Work and assistance

The user requested an audit and improved rerun of the completed MusicGen SAE
pilot, with a 14:30–15:00 Berlin deadline. Codex reviewed the local code and
artifacts, checked the reference methodology, wrote the upgraded experiment
scripts, executed the runs, and prepared figures and draft reporting from saved
metrics. The user supplied the research context, project direction, environment,
deadline, and priorities. Human listening/semantic validation has not been
performed by this workflow and is not reported as completed.

The original 75-track run remains preserved. Synced Capstone project references
under `sources/` were read without alteration. This record can support the
handbook's process documentation and its discussion of generative-AI use.

## Evidence-driven decisions

- Independently reproduced the pilot's validation error and verified no artist
  overlap using original FMA metadata. The scientific limitations were small
  sample size, genre imbalance, lack of an untouched test set, and missing
  comparison baselines—not evidence of a fabricated run.
- MPS was unavailable inside the restricted tool sandbox but available to an
  approved local execution. Compared GPU activations with CPU and the complete
  model wrapper before relying on faster extraction.
- Removed unnecessary decoder work after block 12 and omitted vocabulary logits.
  This preserves the hooked block-6/block-12 states; equivalence was measured.
- Benchmarked SAE training separately. CPU was faster than MPS for the tested
  Top-K optimization workload, so extraction and training use different devices.
- The Hugging Face metadata API returned HTTP 429 after partial inspection.
  Switched to the official FMA audio and metadata archives rather than inferring
  genres from incomplete mirror information.
- The official audio ZIP uses BZIP2 compression. The initial selective downloader
  rejected these entries; support was corrected, and all final selected downloads
  passed archive CRC32 and size checks. Failed transfers never entered training.
- Selected 1,600 balanced tracks with official artist-disjoint partitions. Used
  training-only preprocessing and an untouched test set. Excluded the 75 pilot
  tracks and trained new models from scratch.
- Fixed primary comparisons before test evaluation: three initialization seeds,
  k=100, a second layer, PCA reconstruction, and genre-information probes.
- Stored activations in float16 to respect the 8-GB machine's resources, measured
  storage error, and performed SAE/statistical calculations in float32 or higher.
- Kept the distinction between genre association, reconstruction, candidate
  feature selectivity, and validated musical concepts explicit throughout.

## Connection to course work

The provided CS156 syllabus lists `#cs156-MLCode` (working/readable/performant
implementations), `#cs156-MLExplaination` (clear mathematical and visual accounts),
and `#cs156-MLFlexibility` (adapting methods to new contexts). The code, comparison
design, figures and methodological discussion provide material for the user's
own reflection on those outcomes. They do not by themselves establish mastery
or replace the user's explanation of decisions and results.

The Capstone handbook's quality, navigation, curation and outcome-analysis themes
are reflected in retained provenance, explicit limitations, measured budget
decisions and reproducible artifacts. Broader SS/Economics applications and later
generator comparisons remain outside this deadline experiment.
