# Exploratory CLAP evaluation

The executed analysis scored **150 analytical recordings** (144 steered and six baselines), 300 audio-variant embeddings and 50 text embeddings, yielding 15,000 individual scores. Each treated recording was compared with the shared baseline from its prompt/seed block. The [frozen plan](functional_clap_eval_plan.json) contains the exact positive and negative texts for 12 contrasts, prompt texts, model revision and case mapping. The run used `laion/clap-htsat-unfused` at revision `8fa0f1c6d0433df6e97c127f64b2a1d6c0dcda8a` with Transformers 4.57.2. Audio was resampled to 48 kHz. The primary condition applies scalar RMS matching to 0.07. The sensitivity retains native amplitude after resampling. Both preserve waveform shape without clipping or limiting. [Run receipt](original_export/status.json) · [Pinned environment](original_export/provenance.json)

All directions were evaluated on all contrasts. The paired statistic is the treated-minus-baseline change in the positive-versus-negative CLAP score margin. Compare matched SAE controls and random residual directions within common blocks. C's distortion contrast remained positive across both amplitude variants, while J's matched synth advantage changed from +0.0403 to −0.0013. Several directions shifted off-hypothesis scores. These results motivate hypotheses about specificity and amplitude sensitivity. CLAP is an exploratory evidence source, and the comparisons share recordings, baselines and text embeddings. No final listening result is available. [Matched comparisons](corrected_analysis/matched_control_comparisons.csv) · [Random residual comparisons](corrected_analysis/random_direction_comparisons.csv) · [Integrated contrast figure](../08_integrated_results/figure_clap_contrast_heatmap.png)

## Corrected flags and replay

The original evaluator accessed a pandas `Series.flags` attribute in place of its `flags` column. The correction restores flags keyed by block and direction from the verified steering receipt and recomputes filtered summaries while preserving the original scores. There are 25 flagged and 119 unflagged steered recordings. Both the original inference export and the corrected data retain provenance. [Correction receipt](corrected_analysis/correction_receipt.json)

- Original inference requires an authorized copy of the archived steering WAV export and the [pinned evaluator notebook](functional_clap_eval_colab.ipynb). The inference was completed historically.
- To regenerate the correction without inference, use the two original result ZIPs listed in [the source archive index](../source_archive_index.json), pandas and NumPy, and give the correction a new output directory.

```sh
python corrected_analysis/correct_clap_flags.py STEERING.zip ORIGINAL_CLAP.zip NEW_OUTPUT
```
