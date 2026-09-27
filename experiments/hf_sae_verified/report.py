"""Generate an evidence-based report and concise presentation notes from saved results."""

import json, hashlib, html
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "run"
rows = json.loads((OUT / "tracks.json").read_text())
res = json.loads((OUT / "results.json").read_text())
audit = json.loads((ROOT / "original_audit.json").read_text())
extraction = json.loads((OUT / "extraction_config.json").read_text())
design = json.loads((OUT / "study_design.json").read_text())
data = json.loads((OUT / "data_provenance.json").read_text())
primary = next(x for x in res["sae"] if x["name"] == "layer6_k32_seed42")
probe = next(x for x in res["genre_probes"] if x["representation"] == "SAE (k=32)")
rawprobe = next(x for x in res["genre_probes"] if x["representation"] == "MusicGen layer 6")
artists = {
    s: len({r["artist_id"] for r in rows if r["split"] == s})
    for s in ["train", "validation", "test"]
}
counts = {s: sum(r["split"] == s for r in rows) for s in artists}
timings = np.array([r["extraction_s"] for r in rows])
full_hours = 8000 * np.median(timings) / 3600
seed_results = [x["test"]["r2"] for x in res["sae"] if x["layer"] == 6 and x["k"] == 32]
fmt = lambda x: f"{x:.3f}"
table = "\n".join(
    f'| {x["name"]} | {x["epoch"]} | {x["train"]["r2"]:.3f} | {x["validation"]["r2"]:.3f} | {x["test"]["r2"]:.3f} | {x["test"]["l0"]:.1f} | {x["paper_filter_retained"]} |'
    for x in res["sae"]
)
pt = "\n".join(
    f'| {x["representation"]} | {x["chosen_C"]} | {x["validation_balanced_accuracy"]:.1%} | {x["test_accuracy"]:.1%} | {x["test_accuracy_artist_bootstrap_95ci"][0]:.1%}–{x["test_accuracy_artist_bootstrap_95ci"][1]:.1%} |'
    for x in res["genre_probes"]
)
bt = "\n".join(
    f'| {x["name"]} | {x["test_mse"]:.4f} | {x["test_fvu"]:.4f} |' for x in res["pca_baselines"]
)
report = f"""# MusicGen representations and sparse features: audited FMA study

23 September 2026 · Apple Silicon, 8 GB unified memory · original pilot preserved

## Main finding

The upgraded study uses **{len(rows):,} ten-second excerpts** ({len(rows)*10/3600:.2f} hours of audio), with verified original FMA genre labels and official artist-disjoint train/validation/test partitions. The primary layer-6 Top-K SAE reconstructs unseen-artist activations with **test R² {primary['test']['r2']:.3f}**, using **{primary['test']['l0']:.1f} active features per token**. A separate linear genre probe achieves **{probe['test_accuracy']:.1%} test accuracy** from its clip-averaged codes, versus **{rawprobe['test_accuracy']:.1%}** from raw layer-6 representations and 12.5% balanced chance.

These are measured reconstruction and genre-information results. They do not establish monosemantic features, new musical categories, or causal steering. The genre probe is supervised; the SAE is trained without genre labels.

## Independent audit of the previous experiment

The pilot actually ran 75 four-second real FMA excerpts (five minutes total), yielding 14,775 residual vectors. It trained a 1024 → 4096 → 1024 ReLU/Top-K SAE, k=32, on 60 tracks and selected epoch 60 using 15 validation tracks. Official artist IDs confirm no train/validation artist overlap. The stored validation MSE 0.616362 is reproduced independently within 0.00001; training-only normalization was also verified. Reported train/validation R² was 0.799/0.384.

The extraction code correctly applies MusicGen's delayed codebooks and identifies post-block states. The original SAE formulation is reasonable. There is no evidence that the run was fabricated or that its quick runtime invalidates it.

Weak points are its one-shard convenience sample, four-second excerpts, only 15 validation tracks, no untouched test set, no genre probe, no PCA reconstruction baseline, one initialization, and exploratory feature selection using all clips. The official labels reveal 20 Folk, 15 Rock, 14 Experimental, 12 International, 8 Hip-Hop, 4 Pop, 2 Electronic and **zero Instrumental** tracks. The primary plots showed split membership rather than genre. CPU-only availability was a tool-sandbox limitation: Apple MPS works outside that sandbox.

## Data, provenance and sampling

Audio and metadata come directly from the [original FMA release](https://github.com/mdeff/fma), using the official `fma_small.zip`, `tracks.csv` and `genres.csv`. The selected MP3 archive entries passed CRC32 and size checks; SHA256 hashes are stored. Labels are joined by original numeric track ID, not inferred from sound or guessed from Hugging Face class indices. `genre_top` contains Electronic, Experimental, Folk, Hip-Hop, Instrumental, International, Pop and Rock. These are track-level curator metadata, not independently listened-to ground truth for each ten-second excerpt.

The design samples 200 tracks per genre: 140 training, 30 validation and 30 test. Within each genre/split, fixed-seed round-robin selection across randomized artists reduces album dominance. All 75 previously analyzed track IDs are excluded. Models are initialized from scratch; the original checkpoint is never reused. The official split supplies the artist separation. 'Unseen artists' refers to SAE/probe training; MusicGen's pretraining exposure was not independently audited. Actual counts:

| Partition | Tracks | Distinct artists |
|---|---:|---:|
| Train | {counts['train']} | {artists['train']} |
| Validation | {counts['validation']} | {artists['validation']} |
| Test | {counts['test']} | {artists['test']} |

Each excerpt spans seconds 5–15 of the distributed 30-second FMA clip. Audio is downmixed and polyphase-resampled to 32 kHz. No loudness normalization is applied; RMS is saved and a loudness-only genre probe is included. The fixed excerpt can miss characteristic content, and FMA's single top-level genre is a simplification of a multilabel musical reality. This is an artist-diverse, balanced subset, not a simple random sample of all music.

The mirror was inspected but its metadata API throttled requests. No mirror audio or guessed crosswalk is used in the upgraded dataset.

## Extraction correctness and efficiency

Cached `facebook/musicgen-small` revision `{extraction['model_commit']}` is used in eval/inference mode. CPU EnCodec produces four 50-Hz codebooks. BOS and the Hugging Face codebook delay pattern are applied explicitly; each codebook's recovered real sequence and offset are asserted. Boundary positions with non-audio symbols in any codebook are excluded, leaving 497 positions per excerpt. Total cached vectors per layer: **{len(rows)*497:,}**.

The model uses zero text states and a zero attention mask for unconditional activations. Hooks after decoder blocks 6 and 12 (zero-based indices 5 and 11) collect residual-stream outputs before final normalization. Later decoder blocks and vocabulary logits are not required for these states. A direct comparison against the complete conditional-generation wrapper gave relative RMSE {max(extraction['complete_wrapper_relative_rmse'].values()):.2e}; the CPU full-versus-truncated decoder check was exact. Apple MPS is used only for the decoder. No CUDA, xFormers or AudioCraft installation was attempted.

Inference is float32. To fit this 8-GB machine and available disk space, cached states use float16 storage; all SAE computations are float32. Each track's storage error is measured and required below 0.001 relative RMSE. Approximate timestamps track the latest observed codebook-0 frame; codec receptive fields and delayed codebooks prevent interpreting them as exact causal event boundaries.

Median sustained extraction time: **{np.median(timings):.2f} s/track**; 90th percentile {np.quantile(timings,.9):.2f} s. Extrapolating the median to all 8,000 tracks gives **{full_hours:.2f} hours for extraction alone**, excluding downloads, startup, thermal changes, training, analysis and QA. This is why the deadline study uses 1,600 tracks instead of blindly processing all FMA-small. It contains {len(rows)/75:.1f}× as many tracks and {len(rows)*10/300:.1f}× as much audio as the pilot.

## SAE design and controls

`z = TopK(ReLU(W_enc (x - b_dec) + b_enc), k)`; `x_hat = W_dec z + b_dec`. The dictionary has 4,096 unit-norm decoder atoms (4× expansion); decoder gradients are projected onto the unit-sphere tangent and atoms renormalized after updates. Encoder initialization is the decoder transpose. MSE is optimized with Adam, learning rate 0.0003, betas (0.9, 0.999), batch size 512 and gradient norm clipping at 1. There is no auxiliary dead-feature loss or resampling.

Normalization uses only training-token means and a single training RMS scale per layer. For compute efficiency, training and validation checkpoint selection use every fifth retained token (100 per track). Final reported reconstruction and feature summaries use **all 497 tokens per track**. The training-token sample has {counts['train']*100:,} vectors. Temporal vectors are correlated; they are not treated as independent musical examples.

The predeclared comparisons are layer 6/k=32 at seeds 42,43,44; layer 6/k=100 at seed 42; and layer 12/k=32 at seed 42. Each has at most 30 epochs, patience 6 and a 1,000-second training budget. The primary result is fixed as layer 6/k=32/seed 42. Validation selects epochs; the test set is evaluated only after fitting and is not used for scaling, early stopping, probe regularization selection or feature selection. These are bounded-budget runs, not guaranteed converged optimizers.

## Held-out reconstruction

| Model | Selected epoch | Train R² | Validation R² | Test R² | Test L0 | Filtered features |
|---|---:|---:|---:|---:|---:|---:|
{table}

The three primary-configuration seeds give test R² mean {np.mean(seed_results):.3f}, standard deviation {np.std(seed_results,ddof=1):.3f}. This measures initialization sensitivity for one data split, not full uncertainty. Feature IDs are not aligned across seeds.

R² uses variance centered on the evaluated split; FVU uses the training-mean predictor as its denominator. Normalized MSE and raw-unit MSE are both saved. The primary test MSE is {primary['test']['mse']:.4f}, with conditional 95% artist-cluster bootstrap interval [{primary['test']['mse_artist_bootstrap_95ci'][0]:.4f}, {primary['test']['mse_artist_bootstrap_95ci'][1]:.4f}]. Two thousand fixed-seed resamples of artist clusters account for multiple tracks per artist. These intervals condition on the fitted model and sampled dataset; they omit model-selection/retraining uncertainty and corpus shift.

PCA is fit on the same layer-6 training-token sample:

| Baseline | Test normalized MSE | Test FVU |
|---|---:|---:|
{bt}

PCA uses a fixed linear subspace and dense signed coefficients. A Top-K SAE chooses a different subset of an overcomplete dictionary per token. Matching PCA rank to k compares the number of active coefficients, not parameter count or function class. Neither reconstruction metric measures semantic interpretability.

## Verified genre evaluation

Linear one-versus-rest logistic probes are fit on training clip means. StandardScaler uses training data only. C ∈ {{0.01,0.1,1}} is selected by validation balanced accuracy; the final test set remains separate. The loudness-only control uses log RMS.

| Representation | C | Validation balanced accuracy | Test accuracy | Test 95% artist-bootstrap CI |
|---|---:|---:|---:|---:|
{pt}

The paired difference SAE minus raw-layer-6 test accuracy is {res['probe_comparison']['sae_minus_raw6_accuracy']:+.1%}; its conditional paired artist-bootstrap interval is [{res['probe_comparison']['paired_artist_bootstrap_95ci'][0]:+.1%}, {res['probe_comparison']['paired_artist_bootstrap_95ci'][1]:+.1%}]. An interval spanning zero does not support a clear difference on this sample. Genre retention is useful evidence about representations but does not prove individual features are genre concepts.

PCA and t-SNE plots use all clips descriptively, with colors from verified metadata. They are separate from held-out probe evaluation. t-SNE uses 50-dimensional PCA preprocessing, perplexity 30, PCA initialization, auto learning rate, 1,500 iterations and seed 42. All-point projections expose test representations after the fitting decisions are fixed; they are not out-of-sample embedding evaluations. Separate t-SNE axes and global distances are not comparable, and visible clusters alone are not a statistical result.

## Feature filtering and listening evidence

The primary SAE has **{primary['paper_filter_retained']}** features active in 1%–25% of validation tracks, using any positive activation as in the paper. This count depends on clip duration, sample size and training; it is not a count of verified concepts. A zero count is a scientifically meaningful result and does not mean the entire SAE is inactive.

For each genre, the feature with the largest training one-versus-rest AUROC among prevalence-filtered candidates is selected; if none survives, the exploratory fallback searches all features and is marked. Test AUROC evaluates these fixed selections. This label-informed extension differs from the paper's unsupervised semantic discovery. Genre names in the feature table denote associations, not established semantic feature names. The table also records RMS correlations to expose possible loudness confounding. No uncorrected feature-wide significance claims are made.

The [listening guide](LISTENING_GUIDE.html) provides up to ten high-activation validation examples from distinct artists and three low-activation controls per selected feature. Complete identities, licenses, scores and paths are in `feature_examples.csv`. Controls are descriptive and not genre/loudness matched. Listening has not been validated by a human study; no automatic semantic labels are fabricated.

## Comparison with the ICLR 2026 methodology

The [paper](https://arxiv.org/html/2505.18186v3) and [authors' code](https://github.com/PapayaResearch/musicdiscovery) use MusicSet at roughly 160,000 clips, unconditional MusicGen residual streams, Top-K/MSE SAEs, expansion 4/32 and k=32/100, multiple layers, validation prevalence filtering, and top-ten examples. They further use Gemini/Essentia labeling, CLAP alignment and coherence, human evaluation, and generation steering. Those semantic/causal stages are not reproduced here. The original MusicSet is unavailable according to the repository; FMA is a supported alternative.

This study follows extraction → SAE → held-out reconstruction → prevalence filtering → example retrieval, and adds independently verified genres, supervised probes, a PCA baseline, repeated initializations and a layer comparison. It differs in corpus/scale, Hugging Face implementation, excerpt selection, boundary exclusion, token subsampling, optimization and normalization. The repository's default Adam beta1 is 0 rather than this study's 0.9; it uses geometric-median decoder-bias initialization and no activation normalization, whereas this study centers/scales and uses zero bias in normalized coordinates. Thus this is a transparent **adaptation and extension**, not an exact paper replication.

The paper's Table 1 reports zero retained MusicGen-small features for expansion 4/k=32 across its layers. Its strongest discovery and steering examples often use larger models and/or larger dictionaries. Increasing FMA sample size alone does not reproduce that regime. Reconstruction, genre organization and validated concept discovery must be distinguished.

## Presentation framing and next steps

Present the completed pipeline, verified larger sample, unseen-artist results, genre plots, and the difference between reconstruction and interpretability. Acknowledge that the pilot and new study change sampling, clip duration and evaluation protocol simultaneously; their metric difference is not a controlled estimate of sample-size benefit.

Next priorities are blinded listening with matched controls, independently evaluated semantic labels, broader expansion/layer comparisons, and causal steering once features are validated. Later compare real versus generated audio and alternative generators as discussed with the advisor. Do not claim a full ICLR replication, novel musical concepts or demonstrated steering.

## Reproduction and artifact map

Python: `/opt/anaconda3/envs/musicdiscovery/bin/python`; existing environment unchanged. Run the scripts in order: `prepare_official.py`, `extract.py`, `train.py`, `analyze.py`, `examples.py`, `report.py`. `pipeline.py` waits for extraction and executes the later stages. Cached files support resuming extraction and completed training runs. `study_design.json`, `extraction_config.json`, `data_provenance.json`, `planned_tracks.json` and `tracks.json` specify the actual run. `models/*/history.csv`, `best.pt`, `metrics.json`, and `per_track_metrics.csv` retain training and evaluation evidence. `results.json`, `test_genre_predictions.csv`, `representations.npz`, `embeddings.npz`, `genre_associated_features.csv` and the figure files support every numerical claim. Figures are exported as 300-dpi PNG and editable vector SVG. The original pilot remains unchanged.
"""
(OUT / "EXPERIMENT_REPORT.md").write_text(report)
notes = f"""# Presentation notes: MusicGen SAE study

**One-sentence result:** I built and audited a real-audio → MusicGen → sparse autoencoder pipeline on {len(rows):,} genre-labeled FMA excerpts, and tested both reconstruction and genre information on unseen artists.

1. **Question:** Can a sparse dictionary reconstruct MusicGen representations, and what musical information does it preserve?
2. **Data:** {len(rows):,} ten-second excerpts; eight verified genres; {counts['train']}/{counts['validation']}/{counts['test']} train/validation/test tracks; no artist overlap. Show `01_data_coverage.png`.
3. **Method:** Unconditional MusicGen-small layers 6/12; 4,096 SAE features; k=32/100; repeated seeds. Genre labels never train the SAE.
4. **Reconstruction:** Primary test R² **{primary['test']['r2']:.3f}** with **{primary['test']['l0']:.0f} active features/token**. Show `03_test_reconstruction.png`, including PCA baselines.
5. **Genres:** SAE linear-probe test accuracy **{probe['test_accuracy']:.1%}**, raw layer 6 **{rawprobe['test_accuracy']:.1%}**, balanced chance **12.5%**. Show `04_genre_evaluation.png`, then `06_genre_tsne.png`. The probe supplies quantitative evidence; t-SNE is descriptive.
6. **Features:** **{primary['paper_filter_retained']}** pass the paper's validation prevalence filter. Show `07_feature_selectivity.png` and play a high-activation/low-control pair from the listening guide. Call them candidate features or genre associations, not validated concepts.
7. **Limits:** This adapts the paper's foundation. It does not reproduce automated semantic labeling, CLAP evaluation, human validation or steering. A larger sample improves the evidence base but does not establish interpretability by itself.

**If asked why the first run was quick:** It used just 75 four-second tracks. Its artifacts are genuine, but it was a technical pilot. The expanded study has {len(rows)/75:.1f}× more tracks, longer clips, an untouched test set and explicit controls.

**If asked about full FMA-small:** Measured median extraction implies approximately {full_hours:.1f} hours for all 8,000 tracks before training/evaluation. The balanced subset reserves time for scientifically useful controls and finished results.

**If asked about originality:** The current contribution is a controlled FMA adaptation with genre-information and reconstruction comparisons. New semantic discoveries and steering remain research questions.
"""
(OUT / "PRESENTATION_NOTES.md").write_text(notes)
figures = [
    ("01_data_coverage", "Data and splits"),
    ("03_test_reconstruction", "Unseen-artist reconstruction"),
    ("04_genre_evaluation", "Genre information"),
    ("06_genre_tsne", "Descriptive genre map"),
    ("07_feature_selectivity", "Candidate features"),
    ("08_feature_spectrograms", "Listening evidence"),
    ("02_learning_curves", "Training evidence"),
    ("05_genre_pca", "Linear projections"),
]
body = "".join(
    f'<section><h2>{title}</h2><a href="figures/{name}.svg"><img src="figures/{name}.png" alt="{title}"></a></section>'
    for name, title in figures
)
page = f"""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>MusicGen SAE — verified results</title><style>body{{max-width:1120px;margin:45px auto;padding:0 25px;font:17px/1.6 system-ui;color:#17242c;background:#fafafa}}h1{{font-size:36px;line-height:1.2}}h2{{font-size:24px}}section{{border-top:1px solid #ddd;padding-top:25px;margin-top:35px}}img{{width:100%;height:auto}}.metrics{{display:flex;gap:35px;flex-wrap:wrap;margin:30px 0}}.metrics strong{{display:block;font-size:30px;color:#0072B2}}a{{color:#0072B2}}p{{max-width:950px}}</style><h1>What does a sparse dictionary preserve about music?</h1><p>Audited MusicGen-small study · 23 September 2026 · FMA-small · artist-disjoint evaluation</p><div class="metrics"><div><strong>{len(rows):,}</strong>ten-second excerpts</div><div><strong>{primary['test']['r2']:.3f}</strong>test reconstruction R²</div><div><strong>{probe['test_accuracy']:.1%}</strong>SAE genre-probe accuracy</div><div><strong>{primary['paper_filter_retained']}</strong>prevalence-filtered features</div></div><p>The SAE is unsupervised; a separate supervised probe measures genre information. Reconstruction and genre association do not establish semantic concepts or steering. Test results are conditional on this sample and evaluation protocol.</p><p><a href="EXPERIMENT_REPORT.md">Full methods and audit</a> · <a href="PRESENTATION_NOTES.md">Presentation notes</a> · <a href="LISTENING_GUIDE.html">Listen to feature examples</a> · <a href="results.json">Exact metrics</a></p>{body}</html>"""
(OUT / "RESULTS.html").write_text(page)
manifest = {}
for pattern in [
    "*.json",
    "*.csv",
    "*.md",
    "*.html",
    "models/*/*.json",
    "models/*/*.csv",
    "figures/*.png",
    "figures/*.svg",
]:
    for p in OUT.glob(pattern):
        if p.name == "manifest.json":
            continue
        manifest[str(p.relative_to(OUT))] = dict(
            bytes=p.stat().st_size, sha256=hashlib.sha256(p.read_bytes()).hexdigest()
        )
(OUT / "manifest.json").write_text(json.dumps(manifest, indent=2))
print("REPORT COMPLETE", flush=True)
