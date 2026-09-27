"""Generate the scientific report and presentation notes from saved results."""

from __future__ import annotations
import argparse, json
from pathlib import Path
import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("outputs/hf_sae_pilot/20260923_core"))
    a = ap.parse_args()
    out = a.out

    def load(name):
        return json.loads((out / name).read_text())

    m = load("metrics.json")
    ex = load("extraction_config.json")
    sc = load("sae_config.json")
    emb = load("embedding_config.json")
    analysis = load("analysis_summary.json")
    split = load("split.json")
    obs = load("feature_observations.json")
    bench = load("benchmark.json")
    tracks = load("tracks.json")
    table = pd.read_csv(out / "top_activating_features.csv")
    tr = m["train"]
    va = m["validation"]
    rows = "\n".join(
        f"| {label} | {tr[key]:.6f} | {va[key]:.6f} |"
        for label, key in [
            ("MSE, normalized", "mse"),
            ("MSE, original activation units", "mse_raw"),
            ("R² using split-centered denominator", "r2_centered_on_evaluated_split"),
            (
                "Fraction unexplained vs. training mean",
                "fraction_variance_unexplained_vs_train_mean",
            ),
            ("Mean nonzeros per token (L0)", "average_l0"),
            ("Dead-feature fraction on split", "dead_feature_fraction"),
        ]
    )
    feature_rows = "\n".join(
        f"| {o['feature']} | {o['active_tracks']} | {o['active_validation_tracks']} | {o['mean_activation_rms_spearman_r']:.3f} |"
        for o in obs
    )
    ci = m["validation_track_bootstrap_mse_95ci"]
    pca = emb["pca_explained_variance_ratio"]
    report = f"""# MusicGen-small Top-K SAE: completed pilot

Run: `20260923_core` · 23 September 2026 · primary layer: after decoder block 6.

## Research question and outcome

Can a small nonnegative sparse dictionary reconstruct internal MusicGen representations of real music, generalize to held-out tracks, and supply traceable examples for subsequent interpretation?

This run completes real FMA audio → EnCodec tokens → unconditional MusicGen residual states → trained Top-K SAE → track-level evaluation → PCA/t-SNE → feature examples. It uses **{m['tracks']} real tracks**, **{m['activation_vectors']:,} vectors**, and a **1024 → 4096 → 1024** SAE with **k=32**. The selected checkpoint is epoch **{m['best_epoch']}**. Validation MSE is **{va['mse']:.6f}** in normalized units, and validation reconstruction R² is **{va['r2_centered_on_evaluated_split']:.4f}**. These are reconstruction results; they do not establish that latent features are musically interpretable concepts.

## Relationship to the reference paper

Singh, Cherep, and Maes (ICLR 2026) extract unconditional MusicGen-Small/Large residual states from approximately 160,000 MusicSet samples. They study several layers, expansion factors 4/32 and k=32/100, using nonnegative Top-K SAEs and MSE. They filter features by validation-track prevalence, characterize top examples, and evaluate automated labels using Gemini, Essentia, CLAP and human judgments. They also test generation steering. Their Table 1 reports zero retained Small-model features for expansion 4/k=32 under their prevalence filter; this is not a claim that every latent is inactive.

This pilot implements the extraction–sparse-reconstruction–example-retrieval foundation. It does not reproduce the paper's scale, full layer/hyperparameter sweep, automated labeling, human validation or steering. A non-dead feature here is not equivalent to a validated concept in that work. The paper also studies MusicGen-small, so using Small alone is not the sole departure; implementation, corpus, sampling, scale and validation are major differences.

Reference: [paper, version 3](https://arxiv.org/html/2505.18186v3), [project](https://musicdiscovery.media.mit.edu/), [code](https://github.com/PapayaResearch/musicdiscovery).

## Data and sampling

- Source: Hugging Face `benjamin-paine/free-music-archive-small`, first parquet shard (528 rows, 178 artist identities in inspected metadata). The mirror's card reports 7,916 rows, versus 8,000 in the original FMA-small release.
- Selection: fixed-seed randomized order within this shard, preferring one track per artist. This is a convenience sample and is not balanced or representative of FMA-small.
- Actual sample: {m['tracks']} tracks, {len(set(t['artist_url'] for t in tracks))} distinct artist URLs, {m['tracks']*ex['seconds']:.0f} seconds of audio. Every analyzed excerpt starts at second 5 of its distributed FMA clip and lasts {ex['seconds']:.0f} seconds.
- Mono downmix, polyphase resampling to 32 kHz, no loudness normalization. RMS is saved to make loudness confounding inspectable.
- Benchmark: first three extraction times were {', '.join(f'{x:.2f}' for x in bench['three_track_seconds'])} s. The slowest time ×1.25 selected {bench['chosen_tracks']} tracks within a {bench['budget_s']/60:.0f}-minute extraction budget, capped at 80. Actual extraction runtime: {ex['extraction_runtime_s']/60:.2f} minutes.
- Split: {m['train_tracks']} training tracks / {m['validation_tracks']} validation tracks, with {m['train_vectors']:,} / {m['validation_vectors']:,} vectors. Track identities are disjoint. Shared artist names: {len(split['shared_artist_names'])}. No activation-vector random split is used.
- Existing `musicgen_test.wav` was used only for the technical smoke test and is excluded from the real-music dataset.

Genre integers are decoded using the parquet's embedded Hugging Face `ClassLabel` names. They are multilabel tags, not original FMA taxonomy IDs and not `genre_top`. The saved schema/card and each selected row preserve the mapping. Figures are colored by train/validation membership, not invented genre classes. Titles, artists, source URLs, audio hashes and licenses are retained.

Sources: [mirror dataset card](https://huggingface.co/datasets/benjamin-paine/free-music-archive-small), [original FMA documentation](https://github.com/mdeff/fma).

## Representation extraction

The installed `facebook/musicgen-small` configuration and modules confirm **24 decoder blocks**, **1024 hidden units**, **4 codebooks**, and a 25-entry hidden-state tuple. `decoder_hidden_states[0]` is the embedding/position state; index 6 is after six blocks (zero-based block 5), and index 12 after twelve. Index 24 additionally applies final layer normalization. The smoke test compares index 6 to a hook on block 5 and verifies exact equality. The installed decoder forward source is archived.

Audio is encoded by the model's EnCodec. A BOS token is prepended and `build_delay_pattern_mask` applies MusicGen's codebook delay schedule. Passing raw, simultaneous codebooks directly into the generic audio forward path would skip that schedule in installed Transformers 4.38.1; this pilot explicitly avoids that shortcut. The forward pass uses `output_hidden_states=True`, `use_cache=False`, eval mode and inference mode. Zero text encoder states with zero text mask implement unconditional conditioning.

Only positions with real tokens in all four codebooks are retained. Each four-second excerpt has 200 EnCodec frames; 197 delayed positions remain after boundary exclusion. The activation cache preserves both layers 6 and 12, per-token track IDs, per-track start/end offsets, and raw clip means. Layer 12 costs no additional forward pass and is an auxiliary cache, not an additional core SAE.

A stored time points approximately to the latest observed codebook-0 frame (20 ms stride). Other codebooks lag by up to 60 ms and EnCodec has a receptive field, so these are approximate positions in the distributed FMA excerpt—not causal sound-event boundaries or timestamps in the original full recording.

Execution used the requested Python environment, PyTorch {sc['torch']} and CPU with four threads because MPS reported unavailable. No CUDA, NVIDIA packages, xFormers or AudioCraft repair was performed.

## SAE and optimization

`z = TopK(ReLU(W_enc (x - b) + b_enc), 32)` and `x_hat = W_dec z + b`.

The SAE has 4096 nonnegative latent units (expansion 4). Decoder columns have unit L2 norm, gradients are projected tangent to that constraint, and columns are renormalized after each update. The encoder starts as the decoder transpose. Loss is MSE across tokens and dimensions, with no auxiliary dead-feature loss or feature resampling. Top-K permits at most 32 positive activations; zeros are not counted as active.

Input normalization subtracts the **training-only** per-dimension mean and divides by a single training RMS scale ({m['global_rms_scale']:.6f}); this preserves relative geometry and makes the training-mean baseline MSE 1. Adam uses learning rate {sc['learning_rate']}, betas (0.9, 0.999), batches of 256 and seed 42. Checkpoint selection uses minimum validation MSE, patience 8 and a 40-minute training budget. {m['epochs_completed']} epochs completed; epoch {m['best_epoch']} was selected. Training/evaluation runtime was {m['runtime_s']/60:.2f} minutes. Epoch 0 is untrained initialization.

Validation is used for early stopping/checkpoint selection. It is not an untouched test set; results should be presented as pilot validation performance. Temporally adjacent vectors are correlated, so track count is the meaningful independent sample scale.

## Quantitative results

| Metric | Train | Validation |
|---|---:|---:|
{rows}

All-data dead-feature fraction: **{m['dead_feature_fraction_all']:.4f}** ({analysis['dead_features_all']} of 4096 never active on the cached sample). A feature absent in validation is not necessarily permanently dead. Deadness is always relative to the evaluated data.

Applying the paper-style 1%–25% validation-track prevalence interval yields **{analysis['paper_style_prevalence_filter_count']}** candidate features. With only {m['validation_tracks']} validation tracks, the prevalence resolution is {100/m['validation_tracks']:.2f} percentage points; this is a coarse descriptive diagnostic, not a reliable reproduction of large-corpus filtering or semantic validation. The eight inspected high-activity features below use a separate, explicitly exploratory selection rule.

R² is `1 - SSE / sum((x - mean_of_evaluated_split)^2)`, pooling all dimensions and tokens. The fraction unexplained relative to the training mean uses a distinct, deployable constant predictor. Raw MSE equals normalized MSE × scale². These metrics measure reconstruction, not interpretability.

A track bootstrap (2,000 resamples, seed 42) gives a conditional 95% interval for mean validation-track MSE of **[{ci[0]:.6f}, {ci[1]:.6f}]**. This reflects variability across the small validation sample, not uncertainty from retraining or checkpoint selection.

## Figures and visual interpretation

Seven figure sets are saved as 300-dpi PNG plus vector PDF in `figures/`:

1. Training/validation reconstruction MSE, including initialization and selected epoch.
2. PCA of raw layer-6 clip means.
3. t-SNE of raw layer-6 clip means.
4. PCA of SAE clip means (mean of per-token sparse codes).
5. t-SNE of SAE clip means.
6. Per-token L0 and ranked feature firing frequencies.
7. Time profiles for the strongest track of each inspected feature.

PCA is centered without per-dimension standardization. Raw PC1/PC2 explain {pca['raw_musicgen'][0]:.1%}/{pca['raw_musicgen'][1]:.1%}; SAE PC1/PC2 explain {pca['sae'][0]:.1%}/{pca['sae'][1]:.1%}. These are variance fractions within different representations and not a direct reconstruction comparison.

The SAE PCA has several extreme clip scores that compress the central cloud. All clips remain visible in the full-range plot; a clearly labeled 5th–95th percentile zoom exposes the central points. This is an outlier-sensitive projection, not evidence for a single dominant semantic cluster.

t-SNE uses PCA preprocessing to min(30, N−1, D), no whitening, Euclidean distance, perplexity {emb['perplexity']:.3f}, PCA initialization, automatic learning rate, 1,500 iterations and seed 42. All clips enter these descriptive projections; this does not alter the SAE split. Axes and distances are not comparable between separate t-SNE fits. Apparent clusters do not prove semantic concepts, and color separation is not a genre evaluation.

## Learned-feature inspection

Eight active features are selected by mean activity, preferring presence in at least three and fewer than 90% of tracks; active-feature fallback is documented in the analysis script. This is exploratory selection on the full sample. For each, the table saves the maximum position in each of its five strongest distinct tracks, with value, track mean, artist/title, verified genre tags, split and approximate time. Forty two-second WAV examples support human listening.

| Feature index | Active tracks | Active validation tracks | Spearman correlation: clip mean vs. audio RMS |
|---:|---:|---:|---:|
{feature_rows}

These are **feature indices**, not semantic names. RMS correlations are descriptive checks for a possible loudness confound, without multiple-testing correction or causal interpretation. Metadata co-occurrences in `feature_observations.json` are not validated labels. No human listening study or semantic-label validation was performed in this run.

The supported observations are the measured reconstruction performance, exact sparsity, feature-activity distribution, clip-projection geometry and traceable strongest examples. Recurring musical meaning must be assessed by listening to several examples and low-activation controls, then confirmed on unseen tracks.

## Limitations and defensible next experiments

- One-shard, short-excerpt convenience sample; small independent sample count and limited style coverage.
- One SAE seed/configuration and one primary layer; features can vary across seeds.
- Validation guides selection, and the feature inspection uses all clips. Neither is an untouched semantic test.
- Four-second clips omit longer musical structure. Clip averaging discards temporal organization.
- Reconstruction and sparsity alone do not certify disentanglement, monosemanticity, musical coherence or steering ability.
- No quantitative downstream semantic task, listening validation, CLAP scoring or causal steering test.
- MPS was unavailable to this execution; runtime is specific to the CPU environment.

Next: obtain a larger artist-disjoint sample spanning all shards, reserve an untouched test set, repeat seeds, add dense/PCA reconstruction baselines with clear capacity comparisons, and conduct blinded listening with high- and low-activation examples. The optional cached layer-6/layer-12 geometry comparison, if completed, is reported separately below. A future k=100 experiment should separately report reconstruction–sparsity and feature-prevalence tradeoffs.

## Reproduction and artifact map

Run commands are in `experiments/hf_sae_pilot/README.md`. Source files: `extract.py`, `sae.py`, `train.py`, `analyze.py`, `report.py`, `smoke.py`. The environment is unchanged.

- `activations.npz`, `per_track/`: token states, identity, boundaries, timing, clip means.
- `tracks.json`, `dataset_schema.json`, `FMA_DATASET_CARD.md`: provenance and metadata semantics.
- `extraction_config.json`, `sae_config.json`, `embedding_config.json`, `split.json`: exact settings.
- `sae_best.pt`, `normalization.npz`: learned weights and training normalization.
- `metrics.json`, `metrics.csv`, `history.csv`, `per_track_metrics.csv`: actual quantitative results.
- `sae_clip_means.npy`, `sae_token_topk.npz`, `embeddings.npz`: derived representations.
- `feature_activity.csv`, `top_activating_features.csv`, `feature_observations.json`, `feature_examples/`: feature analysis and listening examples.
- `figures/`: academic figures; `smoke.json` and logs: execution evidence.

## What to say, and what not to claim

Say: “I completed a small adaptation of the paper's representation-extraction and Top-K SAE pipeline, evaluated on held-out tracks, and prepared auditable feature examples.”

Do not claim: “I reproduced the full paper,” “these are proven musical concepts,” “t-SNE proves genres,” or “the SAE can steer generation.” None follows from this pilot.
"""
    extension_path = out / "layer_comparison" / "metrics.json"
    extension = json.loads(extension_path.read_text()) if extension_path.exists() else None
    if extension:
        report += f"""\n## Completed optional extension: layer 6 versus layer 12

Started only after the core artifacts were saved and audited. On the same {extension['tracks']} clips, centered linear CKA is **{extension['linear_cka']:.4f}** (shuffled-correspondence mean {extension['shuffled_cka_mean']:.4f}); pairwise-distance Spearman correlation is **{extension['pairwise_distance_spearman']:.4f}**; mean five-neighbor overlap is **{extension['mean_neighbor_overlap']:.1%}**, versus {extension['random_neighbor_overlap_expectation']:.1%} under random neighborhoods. These measurements show strongly preserved clip geometry across the two layers. They do not establish which layer contains more interpretable concepts.

The comparison uses all tracks descriptively; dependent distance pairs are not treated as independent observations. The finite-sample CKA estimator is accompanied by 1,000 whole-track pairing permutations. See [full method and results](layer_comparison/LAYER_COMPARISON.md) and [figure](layer_comparison/layer_comparison.png). No layer-12 SAE or additional generation was run.
"""
    (out / "EXPERIMENT_REPORT.md").write_text(report)
    notes = f"""# Presentation notes: SAE pilot

## One-minute explanation

“I passed {m['tracks']} real FMA music excerpts through the pretrained MusicGen-small audio tokenizer and decoder. I extracted the 1024-dimensional residual stream after decoder block 6, then trained a sparse autoencoder with 4096 latent features and at most 32 nonzeros per token. The split is by track, with {m['train_tracks']} training and {m['validation_tracks']} validation tracks. The selected SAE achieves validation MSE {va['mse']:.4f} in normalized units and reconstruction R² {va['r2_centered_on_evaluated_split']:.3f}. I visualized clip representations and retrieved the strongest audio examples for eight features. This demonstrates a working sparse-reconstruction pipeline; it does not yet validate semantic concepts.”

## Suggested five-minute sequence

1. **Question:** What structure can we recover from a music generator's internal states without supplying semantic labels?
2. **Pipeline:** Real audio → EnCodec → delayed MusicGen tokens → layer-6 residual states → Top-K SAE → evaluation and examples.
3. **Method:** 1024 input, 4096 latents, k=32, ReLU, MSE, train-only normalization, track-disjoint split.
4. **Evidence:** Show `01_reconstruction_loss.png`, then `06_sparsity_activity.png`. State train/validation MSE {tr['mse']:.4f}/{va['mse']:.4f}, mean validation L0 {va['average_l0']:.2f}, and validation dead-feature fraction {va['dead_feature_fraction']:.1%}.
5. **Inspection:** Show raw/SAE PCA or t-SNE, then feature time profiles and listen to several examples from one feature. Refer to the feature by its index.
6. **Conclusion:** The technical pipeline works. Semantic validity and causal steering remain future experiments.

## Likely professor questions

**What is one data point?** A 1024-dimensional residual vector at one delayed codec position. There are {m['activation_vectors']:,} vectors but only {m['tracks']} tracks; tokens within a track are correlated.

**Why a generative model for real audio?** Teacher forcing lets us inspect the internal states that the generator forms while processing actual audio tokens; no new audio needs to be generated for extraction.

**What exactly is “layer 6”?** After six decoder blocks, zero-based block 5. A forward hook exactly matches `decoder_hidden_states[6]`. There are 24 blocks and 25 returned states.

**Why handle delays?** MusicGen's four codebooks are staggered. The installed generic audio forward path does not build that schedule automatically. We explicitly use the Hugging Face delay-pattern method and discard special-token boundaries.

**How is text handled?** Unconditional zero text encoder states with a zero attention mask. There are no genre prompts or labels in training.

**Why is k=32 sparse?** At most 32 of 4096 latent values are positive: 0.78125% of the dictionary per token. Top-K is a selection constraint, not a semantic guarantee.

**Could normalization leak information?** Mean and scalar RMS come only from training tracks. Descriptive PCA/t-SNE uses all clip means after SAE training; it is not a validation metric.

**Why track splitting?** Random token splitting would place highly correlated neighboring positions from the same music in both sets and inflate apparent generalization. Shared artist names across this split: {len(split['shared_artist_names'])}.

**Is validation an unbiased final test?** No. It selects the checkpoint; an untouched test set and multiple seeds are needed for stronger claims.

**What is the MSE scale?** Training data is centered and divided by a single training RMS; the constant training-mean predictor has training MSE 1. We also save raw-unit errors. Validation R² uses its own split-centered denominator and is explicitly defined in the report.

**What does a dead feature mean?** It never has a positive activation on the specified evaluated split. The all-sample fraction is {m['dead_feature_fraction_all']:.1%}; this need not imply it is inactive on all possible music.

**Have you discovered interpretable concepts?** Not yet established. We have learned sparse features and inspectable strongest examples. Multiple examples, low-activation controls and blinded listening are needed before naming them.

**Does a t-SNE cluster prove a genre or concept?** No. It is exploratory, depends on preprocessing/perplexity, and distorts global distances. Here perplexity is {emb['perplexity']:.3f}, seed 42, with PCA preprocessing.

**What differs from the paper?** This is a small Hugging Face/FMA adaptation. The reference includes MusicSet, Small/Large models, broader settings, label validation and steering. We reproduce the foundational pipeline, not those claims.

**What next?** Broader artist-disjoint data, untouched test tracks, repeated seeds, meaningful reconstruction baselines, and blinded listening before any semantic or causal claim.

## Files to open

- `EXPERIMENT_REPORT.md` for full methods, definitions and limitations.
- `figures/01_reconstruction_loss.png`, `figures/06_sparsity_activity.png`, and `figures/07_feature_time_profiles.png`.
- `top_activating_features.csv` to locate audio examples and track metadata.
- `feature_examples/` for the 2-second listening excerpts.
"""
    if extension:
        notes += f"""\n## Optional extra: 20-second layer comparison

“After finishing the core pilot, I compared layer-6 and layer-12 clip geometry. Linear CKA was {extension['linear_cka']:.3f}, and {extension['mean_neighbor_overlap']:.0%} of five nearest neighbors were shared on average. These layers preserve much of the same clip structure; this does not show that one has more semantic concepts.” The figure and numerical details are in `layer_comparison/`.
"""
    (out / "PRESENTATION_NOTES.md").write_text(notes)
    print("Saved experiment report and presentation notes")


if __name__ == "__main__":
    main()
