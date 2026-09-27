"""Independent artifact checks before presentation-ready reporting."""

import json, hashlib
from pathlib import Path
import numpy as np, pandas as pd, torch
from sae import TopKSAE

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "run"
torch.set_num_threads(4)
rows = json.loads((OUT / "tracks.json").read_text())
result = json.loads((OUT / "results.json").read_text())
official = pd.read_csv(ROOT / "tracks.csv", header=[0, 1], index_col=0, low_memory=False)
assert len({r["track_id"] for r in rows}) == len(rows)
assert len({r["source_audio_sha256"] for r in rows}) == len(
    rows
), "Duplicate audio bytes in selected data"
groups = {
    s: {r["artist_id"] for r in rows if r["split"] == s} for s in ["train", "validation", "test"]
}
for a, b in [("train", "validation"), ("train", "test"), ("validation", "test")]:
    assert not groups[a] & groups[b]
sample_sum = np.zeros(1024, dtype="float64")
sample_sq = 0.0
sample_n = 0
max_storage_error = 0.0
for r in rows:
    ref = official.loc[int(r["track_id"])]
    assert ref[("track", "genre_top")] == r["genre_top"]
    assert int(ref[("artist", "id")]) == r["artist_id"]
    assert ref[("set", "split")] == r["original_split"]
    cache = np.load(OUT / "per_track" / f'{r["track_id"]}.npz')
    assert all(
        cache[l].shape == (497, 1024) and np.isfinite(cache[l]).all() for l in ["layer6", "layer12"]
    )
    assert (
        np.allclose(np.diff(cache["times_s"]), 0.02)
        and cache["times_s"][0] >= 5
        and cache["times_s"][-1] < 15
    )
    max_storage_error = max(max_storage_error, max(r["cache_relative_rmse"].values()))
    if r["split"] == "train":
        x = cache["layer6"][::5].astype("float64")
        sample_sum += x.sum(0)
        sample_sq += float((x * x).sum())
        sample_n += len(x)
mean = sample_sum / sample_n
scale = np.sqrt(sample_sq / (sample_n * 1024) - np.mean(mean * mean))
primary = OUT / "models/layer6_k32_seed42"
ck = torch.load(primary / "best.pt", map_location="cpu")
assert np.max(np.abs(mean - ck["mean"].numpy())) < 1e-6
assert abs(scale - float(ck["scale"])) < 1e-6
model = TopKSAE()
model.load_state_dict(ck["state_dict"])
model.eval()
frame = pd.read_csv(primary / "per_track_metrics.csv", dtype={"track_id": str})
max_metric_error = 0.0
for r in rows[:: max(1, len(rows) // 16)]:
    raw = torch.from_numpy(
        np.load(OUT / "per_track" / f'{r["track_id"]}.npz')["layer6"].astype("float32")
    )
    x = (raw - ck["mean"]) / ck["scale"]
    with torch.inference_mode():
        pred, z = model(x)
    assert (z >= 0).all() and ((z > 0).sum(1) <= 32).all()
    mse = float((pred - x).square().mean())
    saved = float(frame.loc[frame.track_id == r["track_id"], "mse"].iloc[0])
    max_metric_error = max(max_metric_error, abs(mse - saved))
    assert abs(mse - saved) < 1e-6
for item in result["sae"]:
    folder = OUT / "models" / item["name"]
    h = pd.read_csv(folder / "history.csv")
    c = torch.load(folder / "best.pt", map_location="cpu")
    assert int(h.loc[h.validation_mse.idxmin(), "epoch"]) == c["epoch"] == item["epoch"]
    norms = c["state_dict"]["decoder.weight"].norm(dim=0)
    assert torch.max(torch.abs(norms - 1)) < 1e-5
    assert item["test"]["l0"] <= item["k"]
for probe in result["genre_probes"]:
    cm = np.array(probe["confusion_matrix"])
    assert cm.sum() == sum(r["split"] == "test" for r in rows)
    assert np.isclose(np.trace(cm) / cm.sum(), probe["test_accuracy"])
    assert probe["max_solver_iterations"] < 2000, "Probe hit iteration cap"
pca = np.load(OUT / "pca_baseline.npz")
assert np.allclose(pca["components"] @ pca["components"].T, np.eye(100), atol=1e-4)
examples = pd.read_csv(OUT / "feature_examples.csv", dtype={"track_id": str})
assert set(examples.track_id) <= {r["track_id"] for r in rows if r["split"] == "validation"}
for _, g in examples.groupby(["selection_genre", "category"]):
    assert len(g.artist_id.unique()) == len(g)
assert len(list((OUT / "figures").glob("*.png"))) == 8
for p in (OUT / "figures").glob("*.png"):
    assert p.with_suffix(".svg").stat().st_size > 0
checks = dict(
    status="passed",
    tracks=len(rows),
    all_genres_verified_against_original_metadata=True,
    artist_disjoint=True,
    unique_track_ids=True,
    unique_audio_hashes=True,
    finite_correctly_shaped_caches=True,
    training_only_normalization_independently_recomputed=True,
    max_storage_relative_rmse=max_storage_error,
    max_recomputed_metric_error=max_metric_error,
    selected_checkpoints_match_history=True,
    decoder_atoms_unit_norm=True,
    confusion_matrices_reproduce_accuracy=True,
    probes_converged=True,
    pca_components_orthonormal=True,
    listening_examples_validation_only=True,
    figures=8,
    visual_review="Pending separate image inspection",
)
(OUT / "final_audit.json").write_text(json.dumps(checks, indent=2))
print(json.dumps(checks, indent=2), flush=True)
