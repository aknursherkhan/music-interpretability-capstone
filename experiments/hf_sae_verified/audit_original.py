"""Independent read-only verification of the completed pilot."""

import json, sys
from pathlib import Path
import numpy as np, pandas as pd, torch

ROOT = Path(__file__).resolve().parent
OLD = Path(
    "/Users/aknurserhan/Documents/Capstone/musicdiscovery/outputs/hf_sae_pilot/20260923_core"
)
from sae import TopKSAE

torch.set_num_threads(4)
rows = json.loads((OLD / "tracks.json").read_text())
spl = json.loads((OLD / "split.json").read_text())
reported = json.loads((OLD / "metrics.json").read_text())
official = pd.read_csv(ROOT / "tracks.csv", header=[0, 1], index_col=0, low_memory=False)
genres = pd.read_csv(ROOT / "genres.csv", index_col=0)
ck = torch.load(OLD / "sae_best.pt", map_location="cpu")
model = TopKSAE()
model.load_state_dict(ck["state_dict"])
model.eval()
cache = np.load(OLD / "activations.npz")
x = cache["layer6"]
ids = cache["track_ids"]
train = np.isin(ids, spl["train_track_ids"])
val = ~train
mean = x[train].mean(0)
scale = np.sqrt(((x[train] - mean) ** 2).mean())
assert np.allclose(mean, ck["normalization_mean"].numpy(), atol=1e-6)
assert np.isclose(scale, float(ck["normalization_scale"]))
with torch.inference_mode():
    errors = np.concatenate(
        [
            ((model(b)[0] - b) ** 2).mean(1).numpy()
            for b in torch.from_numpy((x - mean) / scale).split(512)
        ]
    )
vm = float(errors[val].mean())
assert abs(vm - reported["validation"]["mse"]) < 1e-5
official_artists = {
    s: {int(official.loc[int(t), ("artist", "id")]) for t in spl[key]}
    for s, key in [("train", "train_track_ids"), ("validation", "validation_track_ids")]
}
labels = []
for r in rows:
    o = official.loc[int(r["track_id"])]
    labels.append(
        dict(
            track_id=r["track_id"],
            genre_top=o[("track", "genre_top")],
            artist_id=int(o[("artist", "id")]),
            old_genre_labels=r["genre_labels"],
        )
    )
pd.DataFrame(labels).to_csv(ROOT / "original_verified_genres.csv", index=False)
audit = dict(
    tracks=len(rows),
    vectors=len(x),
    train_tracks=len(spl["train_track_ids"]),
    validation_tracks=len(spl["validation_track_ids"]),
    checkpoint_epoch=ck["epoch"],
    reproduced_validation_mse=vm,
    reported_validation_mse=reported["validation"]["mse"],
    official_artist_overlap=sorted(official_artists["train"] & official_artists["validation"]),
    normalization_training_only=True,
    genre_top_counts=pd.Series([r["genre_top"] for r in labels]).value_counts().to_dict(),
    defects=[
        "One-shard convenience sample",
        "Only 15 validation tracks; no untouched test",
        "Four-second excerpts; only five minutes total",
        "No genre probe or reconstruction baseline beyond mean",
        "Exploratory top features selected using all clips",
        "CPU-only availability was sandbox-dependent, not a hardware limitation",
        "Activation extraction and SAE formulation verified as reasonable adaptation; no fabrication found",
    ],
)
(ROOT / "original_audit.json").write_text(json.dumps(audit, indent=2))
print(json.dumps(audit, indent=2))
