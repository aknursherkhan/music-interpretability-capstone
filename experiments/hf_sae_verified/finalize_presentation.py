"""Add final presentation revisions without altering completed experiment artifacts."""

import html
import json
import shutil
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
import numpy as np
import pandas as pd
import soundfile as sf
from scipy.signal import spectrogram
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "run"
FIG = OUT / "presentation_figures"
FIG.mkdir(exist_ok=True)
for source in (OUT / "figures").iterdir():
    if source.suffix in [".png", ".svg"]:
        shutil.copy2(source, FIG / source.name)
rows = json.loads((OUT / "tracks.json").read_text())
results = json.loads((OUT / "results.json").read_text())
classes = results["classes"]
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "svg.fonttype": "none",
    }
)


def save(fig, name):
    for suffix in ["png", "svg"]:
        fig.savefig(FIG / f"{name}.{suffix}", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


fig, ax = plt.subplots(figsize=(8.4, 4.1), layout="constrained")
bottom = np.zeros(8)
for split, color in [("train", "#0072B2"), ("validation", "#E69F00"), ("test", "#009E73")]:
    counts = np.array(
        [sum(r["split"] == split and r["genre_top"] == g for r in rows) for g in classes]
    )
    ax.bar(
        np.arange(8),
        counts,
        bottom=bottom,
        color=color,
        label=f"{split.capitalize()} (n={counts.sum():,})",
    )
    bottom += counts
ax.set(
    xticks=np.arange(8),
    xticklabels=classes,
    ylabel="Ten-second excerpts",
    ylim=(0, 245),
    title="Verified FMA-small genres; official artist-disjoint partitions",
)
ax.tick_params(axis="x", rotation=25)
ax.legend(loc="upper center", frameon=False, ncol=3, fontsize=9)
save(fig, "01_data_coverage")

examples = pd.read_csv(OUT / "feature_examples.csv", dtype={"track_id": str})
features = pd.read_csv(OUT / "genre_associated_features.csv")
fig, axes = plt.subplots(2, 3, figsize=(11.8, 6.2), layout="constrained")
for row_index, genre in enumerate(["Electronic", "Rock"]):
    feature = int(features.loc[features.genre == genre, "feature"].iloc[0])
    items = examples[(examples.selection_genre == genre) & (examples.category == "high")].head(3)
    for j, (_, e) in enumerate(items.iterrows()):
        ax = axes[row_index, j]
        y, sr = sf.read(OUT / e["path"])
        freq, times, power = spectrogram(y, fs=sr, nperseg=1024, noverlap=704)
        keep = (freq >= 62.5) & (freq <= 8000)
        db = 10 * np.log10(np.maximum(power, 1e-12))
        db -= db.max()
        mesh = ax.pcolormesh(
            times,
            freq[keep] / 1000,
            db[keep],
            cmap="magma",
            vmin=-70,
            vmax=0,
            shading="auto",
            rasterized=True,
        )
        ax.set(
            yscale="log",
            yticks=[0.125, 0.5, 2, 8],
            yticklabels=["0.125", "0.5", "2", "8"],
            xlabel="Time within excerpt (s)",
            ylabel="Frequency (kHz)" if j == 0 else "",
            title=f'Feature {feature} · {e["genre_top"]}\n{e["artist"][:30]} · {e["track_id"]}',
        )
        ax.tick_params(labelsize=8)
fig.colorbar(
    mesh,
    ax=axes.ravel().tolist(),
    fraction=0.025,
    pad=0.015,
    label="Power (dB relative to each panel's peak)",
)
fig.suptitle(
    "High-activation validation examples from distinct artists\nGenre names are FMA metadata, not established feature labels",
    fontsize=12,
)
save(fig, "08_feature_spectrograms")

primary = next(m for m in results["sae"] if m["name"] == "layer6_k32_seed42")
times = np.array([r["extraction_s"] for r in rows])
summary = f"""# Final verified results — MusicGen SAE study

The original extraction, caches, checkpoints and generated artifacts are preserved. The background pipeline finished its first report at **13:05 Berlin on 23 September 2026**, before the 14:30–15:00 deadline. Final verification and presentation-layout review were completed after the user's resume request.

## What actually ran

- **1,599 ten-second excerpts**, spanning all eight original FMA-small genres; 4.44 hours of audio.
- **1,119 training / 240 validation / 240 test tracks**, with artist-disjoint partitions. Validation and test each have 30 tracks per genre.
- **794,703 residual vectors per layer**, after MusicGen-small blocks 6 and 12. Training used every fifth vector; final evaluation used all vectors.
- Five trained SAEs: layer 6/k=32 at three seeds, layer 6/k=100, and layer 12/k=32.
- Eight figure sets, **104 listening examples**, verified genre probes, PCA baselines and presentation notes.

The last successful extraction was **071372, Black Bones, Rock**. Of 1,600 planned files, **099134 (Pontic Firebird, “Halay”, Electronic, training)** passed archive transfer checks but could not be decoded by libsndfile, including on the resume attempt. It was excluded before training. Therefore Electronic has 199 clips overall and 139 training clips; every other genre has 200/140. No missing audio, activation or result was fabricated, and no completed cache was overwritten to fill this gap.

## Findings to present

| Comparison | Held-out result |
|---|---:|
| Primary layer-6 SAE, k=32 | R² **0.759**, MSE **0.2413** |
| Same configuration, three initializations | R² **0.7584–0.7596** |
| Layer-6 SAE, k=100 | R² **0.839**, MSE **0.1610** |
| Layer-12 SAE, k=32 | R² **0.665** |
| Rank-32 PCA, layer 6 | MSE **0.5352** |
| Rank-100 PCA, layer 6 | MSE **0.4096** |
| Genre probe: SAE / raw layer 6 / raw layer 12 | **45.0% / 48.8% / 50.8%** accuracy |
| Loudness-only genre probe / balanced chance | **11.7% / 12.5%** |

The SAE reconstructs activations well while retaining useful genre information. It does **not** improve genre accuracy over the raw representation in this experiment. The SAE-minus-raw-layer-6 difference is −3.75 percentage points, with a conditional artist-bootstrap 95% interval of **−9.01 to +0.84 points**, so this sample does not establish a clear difference. PCA rank matches active coefficient count, not total model capacity.

There is a useful reconstruction–selectivity trade-off: the main k=32 run has **265** features within the paper's validation prevalence interval, while k=100 reconstructs better but has **zero** features in that interval. This is specific to the current model, sample, training and filtering rule; it is not a universal conclusion about k. Filtered-feature count is not the number of validated musical concepts.

Feature **107**, selected using training association with Rock, has validation/test AUROC **0.867/0.827**. Its top validation examples provide a concrete listening candidate. The Pop-associated selection fails to generalize (test AUROC **0.414**), illustrating why training associations alone are insufficient. These are exploratory, fixed-feature held-out evaluations, not new semantic labels or a human validation study.

## Audit and limits

Independent checks passed for original genre identities, artist separation, unique audio hashes, complete finite caches, training-only normalization, best-checkpoint selection, decoder norms, reproduced metrics, converged probes, PCA components and validation-only listening examples. Eight original figures were inspected. Separate presentation copies move the data legend off the bars and add a spectrogram color scale; originals remain in `figures/`.

The initial 75-track pilot was genuine but small and skewed: only two Electronic tracks and no Instrumental tracks, with no untouched test set. Its 0.384 validation R² and the new test score use different samples, clip durations and protocols; their difference is not a controlled estimate of sample-size benefit.

This is an adaptation of the ICLR pipeline, not a full replication. Automated semantic labeling, CLAP validation, human listening validation and causal steering remain unperformed. Genre tags were verified against FMA metadata, not newly adjudicated by listening.

Median observed extraction time was **{np.median(times):.2f} seconds per track**. Full 8,000-track FMA-small would require about **{8000*np.median(times)/3600:.2f} hours of extraction alone** on this verified path, before additional training and analysis. Sampling was appropriate for the deadline.

## Open the deliverables

- [Visual results](FINAL_RESULTS.html)
- [Presentation notes](PRESENTATION_NOTES.md)
- [Listening guide](LISTENING_GUIDE.html)
- [Detailed original experiment report](EXPERIMENT_REPORT.md)
- [Exact metrics](results.json)
- [Independent validation](final_audit.json)
- [Presentation figures](presentation_figures/)

The extraction configuration's short `runtime_s` records the final resume pass, which skipped completed caches. It is not the full original extraction time. The original `extract.log`, per-track timings and completion timestamps retain the fuller execution evidence.
"""
(OUT / "FINAL_SUMMARY.md").write_text(summary)
page = (
    (OUT / "RESULTS.html")
    .read_text()
    .replace('src="figures/', 'src="presentation_figures/')
    .replace('href="figures/', 'href="presentation_figures/')
)
page = page.replace(
    "<h1>",
    '<p><a href="FINAL_SUMMARY.md">Final verification, actual sample size and findings</a></p><h1>',
    1,
)
page = page.replace(
    "artist-disjoint evaluation</p>",
    "artist-disjoint evaluation</p><p>1,119 training / 240 validation / 240 test tracks. One undecodable training MP3 was excluded. Core results completed at 13:05 Berlin; original artifacts are preserved.</p>",
)
(OUT / "FINAL_RESULTS.html").write_text(page)
audit = json.loads((OUT / "final_audit.json").read_text())
audit.update(
    visual_review="Eight original plots inspected; separate revised presentation copies inspected next",
    original_artifacts_preserved=True,
    excluded_track="099134",
    last_successful_track="071372",
    verification_time_berlin=datetime.now(ZoneInfo("Europe/Berlin")).isoformat(),
)
(OUT / "FINAL_VERIFICATION.json").write_text(json.dumps(audit, indent=2))
print("Final presentation copies and summary written; original artifacts preserved.")
