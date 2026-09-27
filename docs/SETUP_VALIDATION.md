# Setup validation — 27 September 2026

## Completed before installation

- Resolved a 42-package cross-platform lock, including optional model dependencies.
- Installed only five packages for the default environment: NumPy 1.26.4, SciPy 1.15.3, SoundFile 0.13.1, cffi 2.1.1 and pycparser 3.0.
- Four unit tests passed: cohort limits and split restrictions; output/symlink protection; excerpt preprocessing and malformed cache rejection; staged-file guards.
- The real ten-track check passed on IDs `000005`, `000141`, `000197`, `000368`, `000667`, `000695`, `000716`, `001082`, `001083`, `001102`.
- All ten audio SHA-256 values matched the preserved verified-study registry. Ten excerpts decoded/resampled successfully; both saved layers in each cache passed shape/dtype/finiteness checks.
- Notebook code cells parsed without syntax errors; notebook outputs and execution counts are empty.

## Not executed

No new MusicGen inference, full FMA download/extraction, SAE training, model download, Drive upload, Git commit or GitHub push. The optional model dependencies are locked but not installed or tested as a new environment. CPU/MPS/CUDA extraction in the new runner has not been numerically validated. Your personal GitHub URL is configured. A live Colab run awaits a commit containing these setup files, a push, and the ten Drive input files.

## Preservation method

The task recorded SHA-256 hashes of all 23 existing experiment Python source files, plus size and modification time for all 5,268 existing output files before making changes. The final task verification compares those records again. This is a source-content check and output metadata check, not a fresh six-GB rehash or scientific recertification of all historical outputs.

## Final installed-checkout verification

The isolated environment was installed in the real repository. All four tests and the real ten-track check passed again there. Actual staged-index tests accepted source and rejected a local environment file. The push hook blocked both HTTPS and SSH forms of the authors’ URL and accepted your personal URL. All 23 historical Python source hashes and all 5,268 output file paths/sizes match the baseline. Fourteen read files have timestamp shifts of 11–119 ns, consistent with cloud hydration timestamp rounding; no timestamps were reset. The ten checked audio hashes match the historical registry, and the ten cache hashes match between the two smoke passes. Other output bytes were not rehashed. No project files were staged or committed.

Personal GitHub remote read access: not verified; authentication or network access is still needed.
