# Recreate the historical Layer 22 validation report

The November analysis ran from the verified Layer 22 final ZIP, with ordered metadata checked against the Layer 6 validation cache. The scripts here preserve the executed estimators and replace workstation-specific paths with arguments. The authored originals remain in the research archive. See the [published summaries and source identities](../../results/layer22/validation_analysis/README.md).

The recorded analysis versions were Python 3.12.2, NumPy 1.26.4 and matplotlib 3.8.4. The sampled frozen-encoder check used CPU Torch 2.11.0. The source also uses SciPy for statistical summaries and FFmpeg for clip rendering. Their exact versions were not in the final provenance receipt. A CPU check of 80,128 cached raw vectors had one selected-set disagreement and maximum sorted coefficient error about 1.0e-5. The original CUDA validation cache remains the numerical reference.

Use a new Git-ignored output directory, the authorized ZIP identified in the [artifact register](../../docs/ARTIFACTS.md), the verified L6 cache and resident validation audio if recreating the historical listening candidate packet. The `reference` argument is this checkout's root. The full pipeline reads large arrays and requires substantially more memory and storage than the publication audit.

```sh
python analysis/layer22_v2/run_analysis.py --output outputs/l22-replay --reference . --archive /path/to/Layer22_Final_Results.zip --l6-cache /path/to/l6-cache --audio-root /path/to/approved-validation-mp3s
python analysis/layer22_v2/finish_analysis.py --output outputs/l22-replay --reference . --archive /path/to/Layer22_Final_Results.zip
python analysis/layer22_v2/supplement.py --output outputs/l22-replay --archive /path/to/Layer22_Final_Results.zip
```

The final two historical scripts refine the quantitative tables and listening audit using the preceding outputs and matching authorized sources. Keep render logs, track-level tables and keys in the ignored run folder. This publication audit checked source syntax and the saved table checksums. The full Layer 22 analysis and listening render were not rerun.
