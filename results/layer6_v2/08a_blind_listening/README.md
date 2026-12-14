# Layer 6 Step 08a: Blinded strong-versus-weak listening preparation

The completed package contains 48 blinded pairs, six for each feature 3411, 2794, 684, 467, 1751, 2646, 3370 and 1858. Each pair contains two five-second clips, giving 96 excerpts. A/B assignment uses seed 42. This is the historical Step 08a packet. See the [later exploratory listening and MOSS assessment](../../../experiments/fall_2026_release/02_discovery/README.md) for a separate packet and coded outcomes. Independent labeling remains pending.

Only 240 of the 2,504 validation audio sources were locally available. No Classical track occurs in that audio subset, which limits interpretation of Classical-associated candidates. Strong windows are ranked by firing fraction, mean activation and maximum activation. Controls prioritize same-track, same-artist or same-genre matches, with close temporal matching for boundary-localized features. The generator checks activity order, source-window reuse, durations and split identity.

Clips use stereo 44.1-kHz signed 16-bit PCM without independent loudness normalization. Two clips exceed 1% near-full-scale samples; the maximum is 1.994%. [validation.json](validation.json) and [audio_clip_technical_qa.csv](audio_clip_technical_qa.csv) record these checks. [candidate_feature_summary.csv](candidate_feature_summary.csv) records candidate support; [listening_manifest_blinded.csv](listening_manifest_blinded.csv) and [listening_sheet.csv](listening_sheet.csv) provide the blinded study materials.

Audio and the unblinding key remain external. The blinded manifest's clip paths refer to the complete local listening package. Diagnostic tables and provenance can reveal selection information and should remain outside the listener-facing packet until annotation is complete. Matching and limited audio coverage constrain the hypotheses supported by this screening set.

## Reproduction and provenance

Analysis source: [`08a_build_blind_listening_package.py`](../../../analysis/layer6_v2/08a_build_blind_listening_package.py). Run from the repository root after restoring the external inputs and prior-step outputs described in the [reproduction guide](../../../analysis/layer6_v2/README.md). The committed files are a curated publication subset. Original run receipts retain historical hashes; the [import manifest](../../../docs/imported_artifacts.json) records the source bytes, and the [publication manifest](../../../docs/publication_manifest.json) identifies the repository copies. Editorial and path-portability changes are separate from the completed numerical runs.

## Published files

- [audio_clip_technical_qa.csv](audio_clip_technical_qa.csv)
- [candidate_feature_summary.csv](candidate_feature_summary.csv)
- [listening_manifest_blinded.csv](listening_manifest_blinded.csv)
- [listening_sheet.csv](listening_sheet.csv)
- [pair_matching_diagnostics.csv](pair_matching_diagnostics.csv)
- [provenance.json](provenance.json)
- [validation.json](validation.json)
