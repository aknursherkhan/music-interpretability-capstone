# Hugging Face MusicGen Top-K SAE pilot

Run from repository root using `/opt/anaconda3/envs/musicdiscovery/bin/python`.
This experiment deliberately does not import AudioCraft or change the environment.

```sh
PY=/opt/anaconda3/envs/musicdiscovery/bin/python
$PY experiments/hf_sae_pilot/smoke.py
$PY experiments/hf_sae_pilot/extract.py
$PY experiments/hf_sae_pilot/train.py
$PY experiments/hf_sae_pilot/analyze.py
```

The extraction expects `outputs/hf_sae_pilot/20260923_core/fma_shard0.parquet`, retrieved from:
https://huggingface.co/datasets/benjamin-paine/free-music-archive-small/resolve/main/data/train-00000-of-00015.parquet

The cached `facebook/musicgen-small` model is loaded with `local_files_only=True`.
The dataset shard has 528 rows; sampling is random within this shard, preferring one track per artist. This is a convenience subset, not a representative sample of all FMA-small.
The first three successful extractions determine the target, capped at 80 tracks and 55 minutes.
All scripts default to the same output directory. `--out` selects a different run directory (containing its own dataset shard for extraction).

## Important implementation details

Real audio is downmixed, resampled to 32 kHz, encoded by MusicGen's EnCodec, then arranged using Hugging Face's trained codebook delay pattern. Hidden states are extracted with `output_hidden_states=True`. Index 6 means after six blocks (zero-based block index 5), and index 12 means after twelve. Final state index 24 additionally has final layer normalization. Only delayed positions containing real tokens in all codebooks are retained. The positions are approximate timestamps, not exact sound-event localization.

The existing WAV smoke input is generated audio and is excluded from the FMA experiment.
The SAE is nonnegative ReLU + Top-K, trained with MSE, 4× expansion, k=32. Scaling statistics come only from training tracks; the single scalar scale preserves the relative geometry of activation dimensions. Validation selects the checkpoint and therefore is not an untouched test set.

After the run, regenerate reports with `report.py`, run `audit.py` to verify saved artifacts, and use `contact_sheet.py` for a visual overview. Exact package versions are saved in `environment_versions.json`. A completed activation run can be followed automatically with `finish_core.py`; it waits for the completion field in `extraction_config.json`, then runs training, analysis and reporting in order. It does not replace the final visual/artifact audit.

The primary core figures intentionally use train/validation membership, with no genre encoding. Feature tables retain schema-verified multilabel genre names, without treating them as learned semantic labels. WAV feature examples provide listening context around approximate token positions; they are not causally isolated audio events.

## Saved result

The completed pilot is in `outputs/hf_sae_pilot/20260923_core/`; start with its `README.md`, `EXPERIMENT_REPORT.md`, or `PRESENTATION_NOTES.md`.

Only after the core audit exists, run the single optional extension with:

```sh
/opt/anaconda3/envs/musicdiscovery/bin/python experiments/hf_sae_pilot/compare_layers.py
/opt/anaconda3/envs/musicdiscovery/bin/python experiments/hf_sae_pilot/report.py
```

This compares raw layer-6/layer-12 clip geometry (CKA, paired distances, nearest-neighbor overlap), not a second SAE.
