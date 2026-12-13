# Kazakh music transfer — preparation v1 (2026-12-12)

Status: source reconnaissance and metadata inventory implementation. No Kazakh audio acquired, decoded, heard or passed through MusicGen. Not a completed dataset or cross-cultural result. This is separate from the existing frozen FMA validation reserve and test partitions.

## Source and intended use
Primary source: Republican Television and Radio Corporation Kazakhstan, `rtrk/kazakh-traditional-audio`, https://huggingface.co/datasets/rtrk/kazakh-traditional-audio . The public card reports 1,500 rows, 96 GB repository size, mono PCM WAV 44.1 kHz, and CC BY-NC 4.0. Repository tree lists a small `metadata.jsonl`. The card describes küy, zhyr/terme, folk/composed songs, lullabies, retro music and spoken fairy tales. Source-level license is not an item-level rights audit; review before acquisition, redistribution or publication of audio. Preserve attribution and original metadata.

Secondary leads: see `source_registry.csv`. No modern commercial audio has been authorized, and no vocal-isolated ASR data is suitable as a proxy for original full-mix music without a separately defined task. Contemporary pop, Q-pop, rock and hip-hop can be added as separate strata if appropriate rights-cleared original mixes and provenance are obtained.

## Run metadata inventory
Either use the companion Colab CPU notebook or save `inventory.py` into a new approved subfolder of the authoritative repository and run:

```
cd ~/Developer/Capstone
python3 /path/to/inventory.py --output outputs/kazakh_music_prep_v1_inventory
```

The script uses only the Python standard library, reads a pinned revision, metadata JSONL, README, and paginated repository tree. It does not retrieve any audio or model files. It refuses to overwrite an existing output directory. Review the report for metadata completeness, category counts, unresolved paths, actual aggregate candidate source bytes and missing performers. The candidate queue is capped at 12 per source category (60 maximum), using SHA256 rank with a recorded seed and heuristic title grouping. Categories are source labels, not musicological ground truth. If category counts are low or paths cannot be verified, do not silently substitute tracks. No candidate is approved by default. Missing artist names must be resolved from reliable sources; do not infer performer from composer or title.

## Proposed small pilot (not an approved frozen split)
- Five source strata: küy, zhyr/terme, folk/composed songs, lullabies, retro. Exclude spoken fairy tales; flag spoken introductions and nonmusical passages for review.
- 12 recordings per stratum maximum for feasibility; choose final numbers after catalog and rights audit. Include both dombra and qobyz only when instrumentation is verified, not assumed from the form. Distinguish language, performer geography, cultural tradition, and style. Contemporary music is a later separately sourced stratum, not represented by retro alone.
- One 30 s excerpt per approved recording, same excerpt rule and preprocessing as original FMA extraction after inspecting preserved code and receipts. Do not select by SAE activation, CLAP or perceived feature alignment. Keep original duration, excerpt start/end, original SHA256, processed PCM SHA256, original format and sample rate, resampling method and version. Keep track/performer/composition identifiers. Do not silently pad, trim speech, or normalize differently between domains.
- 60 x 30 s x 32,000 samples/s x 2 bytes = 115,200,000 bytes (~110 MiB) for mono int16 WAV excerpts, excluding headers; float32 doubles this. Raw full-length source cost must be calculated from actual tree sizes before approval. Do not download the full dataset or hydrate archived FMA files.
- Compare frozen MusicGen-small and L6/L22 FMA SAEs on held-out Kazakh and matched FMA clips under identical teacher-forced token extraction, layer hook, context length, SAE weights and metrics. Use FMA development data for pilot design, not reserved test or unopened reserve audio. No new SAE training today. No claims about training-data absence or a purely cultural effect.
- Track-level reconstruction (centered R², MSE), firing and utilization, activation distributions and feature label transfer; report per-stratum sample sizes and uncertainty clustered by performer when available. Compare within broad instrumental/vocal and recording-era/quality categories, accounting for loudness, bandwidth, timbre, instrumentation, duration, codec and source differences. If a credible matched comparison is impossible, describe dataset shift rather than a culture effect. Do not claim that a 60-track convenience pilot represents all Kazakh music.
- A separate Kazakh-trained dictionary is an advisor-discussed prospective study requiring sample-size planning and compute, not part of this pilot. Keep this dataset separate from existing training and discovery data until protocol is frozen.

## Output files
`source_metadata.jsonl`, `source_README.md`, `source_tree.json`, `inventory.csv`, `candidate_review.csv`, `inventory_receipt.json`, `manifest.sha256.json`. The `public_preview_examples.csv` in this preparation bundle contains 12 illustrative titles from the public viewer, not a random sample, not the actual candidate queue, and not a performer-verified track manifest.

## Verification and limitations
Offline syntax and synthetic inventory checks passed. Live HTTP from the ChatGPT execution environment failed DNS resolution, and the web reader could not retrieve the actual metadata JSONL. The source schema, current pinned commit, file sizes, complete category counts and candidate queue have therefore not been verified against live data. The notebook must be run on an internet-connected CPU session to produce those outputs. No authoritative Mac repository changes were made.
