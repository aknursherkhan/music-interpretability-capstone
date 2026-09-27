"""Auditable validation examples and low-activation controls, no invented labels."""

import json, math, html
from pathlib import Path
import numpy as np, pandas as pd, soundfile as sf
from scipy.signal import resample_poly, spectrogram
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "run"
DEST = OUT / "feature_examples"
DEST.mkdir(exist_ok=True)
rows = json.loads((OUT / "tracks.json").read_text())
features = pd.read_csv(OUT / "genre_associated_features.csv")
z = np.load(OUT / "models/layer6_k32_seed42/clip_means.npy")
examples = []
cards = []
for record in features.to_dict("records"):
    f = int(record["feature"])
    valid = [i for i, r in enumerate(rows) if r["split"] == "validation"]
    selected = []
    seen = set()
    for i in sorted(valid, key=lambda i: float(z[i, f]), reverse=True):
        if z[i, f] <= 0 or rows[i]["artist_id"] in seen:
            continue
        selected.append(i)
        seen.add(rows[i]["artist_id"])
        if len(selected) == 10:
            break
    controls = []
    seen = set()
    for i in sorted(valid, key=lambda i: float(z[i, f])):
        if i in selected or rows[i]["artist_id"] in seen:
            continue
        controls.append(i)
        seen.add(rows[i]["artist_id"])
        if len(controls) == 3:
            break
    card = f'<section><h2>Feature {f}: association with {html.escape(record["genre"])}</h2><p>Selected using training genre AUROC; test AUROC {record["test_auc"]:.3f}. This is a metadata association, not a validated semantic name. Examples come only from validation tracks and distinct artists.</p>'
    for category, indices in [("high", selected), ("low_control", controls)]:
        for rank, i in enumerate(indices, 1):
            r = rows[i]
            name = f'feature_{f}_{category}_{rank:02d}_{r["track_id"]}.wav'
            path = DEST / name
            with sf.SoundFile(OUT / "audio" / f'{r["track_id"]}.mp3') as audio:
                sr = audio.samplerate
                audio.seek(5 * sr)
                y = audio.read(10 * sr, dtype="float32", always_2d=True).mean(1)
            g = math.gcd(sr, 32000)
            y = resample_poly(y, 32000 // g, sr // g)
            sf.write(path, y, 32000, subtype="PCM_16")
            examples.append(
                dict(
                    feature=f,
                    selection_genre=record["genre"],
                    category=category,
                    rank=rank,
                    track_id=r["track_id"],
                    artist_id=r["artist_id"],
                    artist=r["artist"],
                    title=r["title"],
                    genre_top=r["genre_top"],
                    activation=float(z[i, f]),
                    split="validation",
                    path="feature_examples/" + name,
                    license=r["license"],
                )
            )
            if rank <= 3:
                card += f'<article><strong>{category.replace("_"," ")} {rank}</strong> · {html.escape(r["genre_top"])} · {html.escape(r["artist"])} — {html.escape(r["title"])}<br><audio controls preload="none" src="feature_examples/{name}"></audio></article>'
    cards.append(card + "</section>")
pd.DataFrame(examples).to_csv(OUT / "feature_examples.csv", index=False)
page = (
    """<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>MusicGen SAE listening examples</title><style>body{max-width:1050px;margin:45px auto;padding:0 25px;font:16px/1.6 system-ui;color:#17242c;background:#fafafa}h1{font-size:32px}h2{font-size:22px}section{border-top:1px solid #ccc;margin-top:35px;padding-top:20px}article{padding:12px 0}audio{width:430px;max-width:100%;margin-top:8px}p{max-width:850px;color:#47545c}</style><h1>MusicGen SAE: listening evidence</h1><p>Compare high-activation examples with low-activation controls. Listen for shared instrumentation, rhythm, timbre and production, not just the genre tag. Ten-second audio is taken from seconds 5–15 of the distributed FMA excerpt. Controls are descriptive and are not matched for genre or loudness. The CSV contains all top examples, exact activation values, identities and licenses. No listening validation or causal steering claim is made.</p>"""
    + "".join(cards)
    + "</html>"
)
(OUT / "LISTENING_GUIDE.html").write_text(page)
# Fixed genre choices made before results, not chosen by test performance.
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "svg.fonttype": "none",
    }
)
fig, axes = plt.subplots(2, 3, figsize=(11, 6), layout="constrained")
for row_index, genre in enumerate(["Electronic", "Rock"]):
    feature = int(features.loc[features.genre == genre, "feature"].iloc[0])
    items = [e for e in examples if e["selection_genre"] == genre and e["category"] == "high"][:3]
    for j, ax in enumerate(axes[row_index]):
        if j >= len(items):
            ax.text(0.5, 0.5, "No additional active artist", ha="center", transform=ax.transAxes)
            ax.axis("off")
            continue
        e = items[j]
        y, sr = sf.read(OUT / e["path"])
        freq, t, power = spectrogram(y, fs=sr, nperseg=1024, noverlap=704)
        keep = (freq >= 62.5) & (freq <= 8000)
        db = 10 * np.log10(np.maximum(power, 1e-12))
        db -= db.max()
        ax.pcolormesh(
            t,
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
            title=f'Feature {feature} · {e["genre_top"]}\n{e["artist"][:32]} · {e["track_id"]}',
        )
fig.suptitle(
    "High-activation validation examples from distinct artists\nSpectrograms normalized per panel; genre names are FMA metadata, not feature labels",
    fontsize=11,
)
for ext in ["png", "svg"]:
    fig.savefig(OUT / "figures" / f"08_feature_spectrograms.{ext}", dpi=300, bbox_inches="tight")
plt.close(fig)
print("Saved", len(examples), "listening examples", flush=True)
