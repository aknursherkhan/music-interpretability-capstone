"""Audit saved artifacts, split separation, normalization and sparse-code reconstruction."""

import argparse, hashlib, json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from sae import TopKSAE

ap = argparse.ArgumentParser()
ap.add_argument("--out", type=Path, default=Path("outputs/hf_sae_pilot/20260923_core"))
args = ap.parse_args()
out = args.out
torch.set_num_threads(4)
required = [
    "activations.npz",
    "sae_best.pt",
    "extraction_config.json",
    "sae_config.json",
    "embedding_config.json",
    "metrics.json",
    "metrics.csv",
    "history.csv",
    "top_activating_features.csv",
    "EXPERIMENT_REPORT.md",
    "PRESENTATION_NOTES.md",
]
for name in required:
    assert (out / name).stat().st_size > 0, name
c = np.load(out / "activations.npz")
tr = json.loads((out / "tracks.json").read_text())
split = json.loads((out / "split.json").read_text())
m = json.loads((out / "metrics.json").read_text())
ck = torch.load(out / "sae_best.pt", map_location="cpu")
top = np.load(out / "sae_token_topk.npz")
assert m["best_epoch"] > 0, "Checkpoint is untrained initialization"
assert len(tr) == m["tracks"] and len(c["layer6"]) == m["activation_vectors"]
assert len(set(t["track_id"] for t in tr)) == len(tr)
assert set(split["train_track_ids"]).isdisjoint(split["validation_track_ids"])
assert set(split["train_track_ids"] + split["validation_track_ids"]) == set(
    t["track_id"] for t in tr
)
assert (top["values"] >= 0).all() and top["values"].shape == (len(c["layer6"]), 32)
assert np.isfinite(c["layer6"]).all() and np.isfinite(c["layer12"]).all()
for i, (s, e) in enumerate(c["boundaries"]):
    assert np.all(c["track_ids"][s:e] == tr[i]["track_id"])
    assert np.allclose(c["clip_mean_layer6"][i], c["layer6"][s:e].mean(0), atol=1e-5)
    p = np.load(out / "per_track" / f"{tr[i]['track_id']}.npz")
    assert len(p["times_s"]) == e - s and np.all(np.diff(p["times_s"]) > 0)
trainmask = np.isin(c["track_ids"], split["train_track_ids"])
valmask = ~trainmask
raw = torch.from_numpy(c["layer6"])
mean = raw[trainmask].mean(0)
scale = (raw[trainmask] - mean).square().mean().sqrt()
assert torch.allclose(mean, ck["normalization_mean"], atol=1e-5)
assert torch.allclose(scale, ck["normalization_scale"], atol=1e-5)
model = TopKSAE()
model.load_state_dict(ck["state_dict"])
model.eval()
x = (raw - mean) / scale
err = []
with torch.inference_mode():
    for s in range(0, len(x), 512):
        values = torch.from_numpy(top["values"][s : s + 512])
        indices = torch.from_numpy(top["indices"][s : s + 512].astype("int64"))
        z = torch.zeros(len(values), 4096).scatter_(1, indices, values)
        pred = model.decoder(z) + model.bias
        err.extend((pred - x[s : s + 512]).square().mean(1).tolist())
reproduced = float(np.mean(np.array(err)[valmask]))
assert abs(reproduced - m["validation"]["mse"]) < 1e-5, (reproduced, m["validation"]["mse"])
figures = sorted((out / "figures").glob("*.png"))
assert len(figures) >= 7
for p in figures:
    assert p.with_suffix(".pdf").stat().st_size > 0
examples = pd.read_csv(out / "top_activating_features.csv")
assert len(examples) >= 24
for p in examples.audio_example:
    assert (out / p).stat().st_size > 0
for _, r in examples.iterrows():
    track_id = str(r.track_id).zfill(6)
    assert track_id in c["track_ids"]
    i = next(i for i, t in enumerate(tr) if t["track_id"] == track_id)
    pos = int(c["boundaries"][i, 0] + r.token_index_within_retained_clip)
    feature = int(r.feature_index)
    match = top["indices"][pos] == feature
    assert match.sum() == 1 and np.isclose(top["values"][pos][match][0], r.activation_value)
checks = {
    "status": "passed",
    "track_disjoint": True,
    "all_tracks_accounted_for": True,
    "training_only_normalization_verified": True,
    "saved_sparse_codes_reproduce_validation_mse": reproduced,
    "reported_validation_mse": m["validation"]["mse"],
    "feature_example_values_verified": True,
    "finite_activations": True,
    "checkpoint_epoch": m["best_epoch"],
    "figure_pairs": len(figures),
    "audio_examples": len(examples),
    "note": "Visual layout inspection is recorded separately in RUN_LOG.md.",
}
(out / "artifact_audit.json").write_text(json.dumps(checks, indent=2))
manifest = {}
for name in required:
    p = out / name
    manifest[name] = {
        "bytes": p.stat().st_size,
        "sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
    }
(out / "core_manifest.json").write_text(json.dumps(manifest, indent=2))
print(json.dumps(checks, indent=2))
