# Research status — 22 October 2026

The previous repository update, `6b1fbe3` (27 September), archived preliminary Hugging Face SAE experiments and documented a ten-track setup. The subsequent work moved to a frozen FMA activation corpus, CUDA training with recoverable state, and validation analysis of one completed model.

## Completed work

1. **Training feasibility and CUDA workflow.** CPU/MPS feasibility work informed the move to a pinned Kaggle CUDA environment. The training adapter retains the released SAE Lens recipe and upstream buffer semantics. Recovery work addressed Python RNG changes during storage operations; the source record includes the finally-based RNG guard and checkpoint state handling.
2. **One completed sentinel.** MusicGen-small Layer 6 (zero-based block 5), 1,024 input dimensions, 4,096 SAE features, TopK followed by ReLU, float32, seed 42, minibatch 32. The fixed horizon was 29,791,797 vectors; completion counters are 29,791,808 vectors and 930,994 updates. The training corpus contains 19,901 retained tracks × 1,497 vectors. Buffer mixing/recycling means requested exposure is not an exact unique epoch.
3. **Frozen export and equivalence work.** The export distinguishes raw recovery weights from an upstream-style decoder-normalized derivative. Encoder weights and biases are unchanged by that transformation, so encoding is unchanged; reconstruction must be compared using the same decoder semantics. The completed summary scan uses raw-recovery semantics.
4. **Full-validation scan.** All 2,504 retained validation tracks were processed, yielding 3,748,488 vectors. The saved package contains five summary/example/trace CSVs, plots, runtime provenance and checksums. All 11 listed output hashes matched during the local review; all 13 recorded analysis Python-source hashes matched the then-current local implementation. The package does not contain the weights or original activation shards, so this verifies exported results, not those absent inputs.
5. **Full-validation EDA.** Fifteen research figures and statistical/sensitivity tables were generated locally. This repository retains three useful figures, compact aggregate results, provenance and the analysis source; the rest can be regenerated. The EDA exposed near-saturated track presence, unequal dictionary usage, boundary-concentrated extrema and artist concentration in selected examples.

The final diagnostic reconstruction MSE, **0.00284519535 per coordinate**, is measured on a fixed **4,096-row validation probe**. It is not a full-validation reconstruction score. Training reconstruction loss has a different reduction (sum over coordinates, then average over vectors) and should not be compared directly with it. The milestone values are in [`sentinel_probe.csv`](../results/layer6_validation/sentinel_probe.csv).

## Definitive validation cache — in progress

The latest recorded update reports the Kaggle pass running. No completed cache, final manifest or verified completion receipt was available for this repository update. The already completed CSV scan and EDA are separate from this expanded pass.

The planned cache records, for the same frozen model and validation split:

- Sparse feature IDs and values at every position, plus track/position count, sum and maximum summaries.
- Pre-TopK positive counts, sums and maxima, the TopK cutoff and number of positive preactivations.
- Input, reconstruction and residual squared norms, and input–reconstruction dot products.
- Track/position summaries of raw MusicGen representations and residuals, plus a deterministic raw-activation sample.
- Track/token mapping, frozen-model identity, configuration, source and output checksums.

These outputs would support coactivation, magnitude-based genre analysis, boundary checks and reconstruction diagnostics without another full scan. Their availability and integrity must be verified before reporting results from them. Large arrays and weights stay outside Git.

## Next research decisions

First verify the definitive cache and reconcile it against the existing 2,504-track summaries. Then distinguish encoder inactivity from TopK competition, quantify boundary effects over all positions, and compare artist-aware track-level rates/magnitudes. Listening candidates need diverse examples and weak/absent controls before assigning acoustic hypotheses. Causal steering and held-out confirmation follow those checks. The test split remains untouched; no semantic concepts or successful control have been demonstrated by this EDA.
