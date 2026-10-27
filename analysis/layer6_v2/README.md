# Layer 6 definitive-cache analyses

Eight scripts reproduce the completed validation analyses in chronological order. Their numerical procedures are preserved. Steps 4–8A now derive the project root from the script location, replacing the original workstation-specific root. Historical source hashes remain in the imported run receipts.

## Inputs and environment

Python 3.10 or later, NumPy and Matplotlib are required. Step 8A additionally requires `ffmpeg` and `ffprobe` on PATH. Individual provenance files record the actual historical Python, NumPy and Matplotlib versions; those environments differ across steps. Exact figure-byte reproduction requires the corresponding environment.

Restore the complete external packages under these paths:

- `data/validation-cache/l6-4x-k32-definitive-validation-cache/`: all cache arrays, weights, provenance, `run.json`, `SHA256.json`, `POSTRUN_VERIFY.json` and recomputed feature summaries.
- `outputs/layer6_eda/`: original EDA baseline and tables, including the full feature table used by Step 1 and earlier candidate comparisons used by Step 3.
- `outputs/layer6_v2/`: complete generated outputs from preceding steps, including large tables and matrices omitted from the publication subset.
- `musicdiscovery/outputs/fma_sae_verified_20260923/audio/`: validation MP3 subset for Step 8A.

These inputs currently require the author's archived research packages; public download URLs have not been established. The committed `results/` subset supports inspection of the reported findings. Copying it alone into `outputs/` does not restore every downstream dependency.

## Execution

From the repository root, run the scripts in order:

```sh
python analysis/layer6_v2/01_cache_validation.py
python analysis/layer6_v2/02_temporal_analysis.py
python analysis/layer6_v2/03_track_genre_analysis.py
python analysis/layer6_v2/04_artist_aware_genre_analysis.py
python analysis/layer6_v2/05_feature_coactivation.py
python analysis/layer6_v2/06_pretopk_competition.py
python analysis/layer6_v2/07_reconstruction_analysis.py
python analysis/layer6_v2/08a_build_blind_listening_package.py
```

Use a separate workspace for regeneration. Step 8A requires an empty output destination and refuses to overwrite an existing package. Several later scripts accept `--output`; Step 1 also accepts `--cache` and `--v1`. Prior outputs and cache files are read as scientific inputs. Generated reports retain the original analysis templates; the publication READMEs are independently edited research summaries.

See the [study overview](../../README.md) for individual step reports and the [artifact register](../../docs/ARTIFACTS.md) for included and external files.

Publication source also normalizes em-dash punctuation in comments and generated prose. Numerical expressions remain unchanged.
