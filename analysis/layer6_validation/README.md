# Full-validation summary EDA

This is the analysis used for the 22 October EDA, with input/output directories exposed as arguments. The statistical calculations are unchanged. `rank_sensitivity.py` retains the numerical sensitivity calculations from the original report-finishing script; report/gallery/ZIP generation is omitted.

Use Python 3.12.2 and the recorded analysis dependencies in a separate environment from CUDA training:

```sh
python -m pip install -r analysis/layer6_validation/requirements.txt
python analysis/layer6_validation/analyze.py \
  --input inputs/feature-full-val-l6-4x-k32-final \
  --output outputs/layer6-eda
python analysis/layer6_validation/rank_sensitivity.py --output outputs/layer6-eda
```

The output directory must not already exist. The input is the original completed summary package: `run.json`, `SHA256.json`, the five CSVs (`feature_summary`, `genre_selectivity`, `top_examples`, `coverage`, `activation_traces`) and the five original PNGs covered by that checksum file. The script verifies all 11 hashes. These external inputs are not included in Git; their hashes are recorded in `results/layer6_validation/provenance.json`. No GPU, audio download or model inference is needed once they are available.

The first script generates 15 figures (PNG/PDF/SVG), aggregate tables, candidate rankings, metrics and provenance. The second adds ranking sensitivity across 0.5/1/2-second boundary windows, artist weighting and a separate enrichment-only ranking. Outputs stay in the ignored `outputs/` directory.

The analysis deliberately keeps top-20 extrema separate from full-corpus summaries. Genre uncertainty assumes independent tracks and cannot adjust for artist dependence using these inputs. The embeddings summarize genre-association profiles. The current rankings are exploratory and should not be frozen as a validated interpretability measure.

The later [definitive-cache analyses](../layer6_v2/README.md) extend this historical EDA with all-position and artist-aware evidence.
