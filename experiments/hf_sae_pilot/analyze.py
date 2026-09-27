"""Scientific plots and auditable, unnamed learned-feature examples."""

from __future__ import annotations
import argparse, json, logging, time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import soundfile as sf
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from scipy.stats import spearmanr
from sae import TopKSAE

BLUE = "#0072B2"
ORANGE = "#D55E00"
GRAY = "#666666"
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "axes.labelsize": 9,
        "axes.titlesize": 10,
        "legend.fontsize": 8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.dpi": 300,
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
    }
)


def save(fig, folder, name):
    for ext in ["png", "pdf"]:
        fig.savefig(folder / f"{name}.{ext}", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("outputs/hf_sae_pilot/20260923_core"))
    a = ap.parse_args()
    out = a.out
    figs = out / "figures"
    figs.mkdir(exist_ok=True)
    examples = out / "feature_examples"
    examples.mkdir(exist_ok=True)
    logging.basicConfig(level=logging.INFO)
    logging.getLogger("fontTools").setLevel(logging.WARNING)
    log = logging.getLogger(__name__)
    start = time.perf_counter()
    torch.set_num_threads(4)
    c = np.load(out / "activations.npz")
    tracks = json.loads((out / "tracks.json").read_text())
    metrics = json.loads((out / "metrics.json").read_text())
    ckpt = torch.load(out / "sae_best.pt", map_location="cpu")
    model = TopKSAE(c["layer6"].shape[1])
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    x = (torch.from_numpy(c["layer6"]) - ckpt["normalization_mean"]) / ckpt["normalization_scale"]
    zs = []
    with torch.inference_mode():
        for chunk in x.split(512):
            zs.append(model.encode(chunk).numpy())
    z = np.concatenate(zs)
    assert np.isfinite(z).all() and (z >= 0).all() and ((z > 0).sum(1) <= 32).all()
    bounds = c["boundaries"]
    clipz = np.stack([z[s:e].mean(0) for s, e in bounds])
    clipmax = np.stack([z[s:e].max(0) for s, e in bounds])
    np.save(out / "sae_clip_means.npy", clipz)
    # Store only the nonzero latent values/indices, avoiding a large dense token cache.
    nzidx = np.argpartition(z, -32, axis=1)[:, -32:]
    nzval = np.take_along_axis(z, nzidx, axis=1)
    np.savez_compressed(out / "sae_token_topk.npz", indices=nzidx.astype("uint16"), values=nzval)
    val = np.array([t["track_id"] in ckpt["split"]["validation_track_ids"] for t in tracks])
    token_val = np.repeat(val, np.diff(bounds).ravel())
    counts = (z > 0).sum(0)
    track_counts = (clipmax > 0).sum(0)
    fs = pd.DataFrame(
        {
            "feature": np.arange(z.shape[1]),
            "active_tokens": counts,
            "token_frequency": counts / len(z),
            "active_tracks": track_counts,
            "track_frequency": track_counts / len(tracks),
            "validation_active_tracks": (clipmax[val] > 0).sum(0),
            "mean_activation": z.mean(0),
            "maximum_activation": z.max(0),
        }
    )
    fs.to_csv(out / "feature_activity.csv", index=False)
    hist = pd.read_csv(out / "history.csv")
    fig, ax = plt.subplots(figsize=(5.3, 3.4), layout="constrained")
    ax.plot(hist.epoch, hist.train_mse, label="Train", color=BLUE)
    ax.plot(hist.epoch, hist.validation_mse, label="Validation", color=ORANGE)
    ax.axvline(metrics["best_epoch"], color=GRAY, lw=0.8, ls="--", label="Selected epoch")
    ax.set(xlabel="Epoch (0 = initialization)", ylabel="Reconstruction MSE (normalized units)")
    ax.legend(frameon=False)
    ax.grid(alpha=0.15)
    save(fig, figs, "01_reconstruction_loss")
    embedding_config = {
        "seed": 42,
        "clip_aggregation": "mean over retained token states / sparse codes",
        "PCA": "centered, no dimension-wise standardization, fit on all clips for descriptive visualization only",
        "TSNE_preprocessing": "PCA to min(30, n_tracks-1, n_dimensions); no whitening",
        "perplexity": min(20.0, (len(tracks) - 1) / 3),
        "learning_rate": "auto",
        "initialization": "pca",
        "max_iter": 1500,
        "distance": "euclidean",
        "interpretation": "Exploratory all-track visualization, not evidence of semantic concepts or supervised generalization.",
    }
    embedding_data = {}
    pca_info = {}
    for label, data, idx in [("raw_musicgen", c["clip_mean_layer6"], 2), ("sae", clipz, 4)]:
        pca = PCA(n_components=min(30, len(tracks) - 1, data.shape[1]), svd_solver="full")
        reduced = pca.fit_transform(data)
        pca_info[label] = pca.explained_variance_ratio_.tolist()
        tsne = TSNE(
            n_components=2,
            perplexity=embedding_config["perplexity"],
            learning_rate="auto",
            init="pca",
            random_state=42,
            max_iter=1500,
            n_jobs=1,
        )
        ts = tsne.fit_transform(reduced)
        embedding_config[label + "_tsne_kl_divergence"] = float(tsne.kl_divergence_)
        for kind, points, num in [("pca", reduced[:, :2], idx), ("tsne", ts, idx + 1)]:
            fig, ax = plt.subplots(figsize=(4.7, 3.7), layout="constrained")
            for mask, color, name, marker in [
                (~val, BLUE, "Train", "o"),
                (val, ORANGE, "Validation", "^"),
            ]:
                ax.scatter(
                    points[mask, 0],
                    points[mask, 1],
                    c=color,
                    label=name,
                    s=27,
                    marker=marker,
                    alpha=0.85,
                    edgecolors="white",
                    linewidth=0.35,
                )
            if kind == "pca":
                ax.set(
                    xlabel=f"PC 1 ({pca.explained_variance_ratio_[0]:.1%} variance)",
                    ylabel=f"PC 2 ({pca.explained_variance_ratio_[1]:.1%} variance)",
                )
            else:
                ax.set(xlabel="t-SNE 1 (arbitrary units)", ylabel="t-SNE 2 (arbitrary units)")
            ax.legend(frameon=False)
            if label == "sae" and kind == "pca":
                # Retain every outlier in the main axes and expose crowded central points.
                inset = ax.inset_axes([0.47, 0.43, 0.48, 0.38])
                low, high = np.quantile(points, [0.05, 0.95], axis=0)
                for mask, color, marker in [(~val, BLUE, "o"), (val, ORANGE, "^")]:
                    inset.scatter(points[mask, 0], points[mask, 1], c=color, marker=marker, s=10)
                inset.set(xlim=(low[0], high[0]), ylim=(low[1], high[1]))
                inset.set_title("Zoom: 5th–95th percentiles", fontsize=7)
                inset.tick_params(labelsize=6)
                embedding_config["sae_pca_zoom_bounds"] = [low.tolist(), high.tolist()]
            save(fig, figs, f"{num:02}_{label}_{kind}")
            embedding_data[label + "_" + kind] = points
    embedding_config["pca_explained_variance_ratio"] = pca_info
    (out / "embedding_config.json").write_text(json.dumps(embedding_config, indent=2))
    np.savez(
        out / "embeddings.npz",
        **embedding_data,
        track_ids=np.array([t["track_id"] for t in tracks]),
    )
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.1), layout="constrained")
    l0 = (z > 0).sum(1)
    axes[0].hist(l0, bins=np.arange(0, 34) - 0.5, color=BLUE)
    axes[0].set(xlabel="Nonzero features per token (L0)", ylabel="Token count", xlim=(0, 33))
    sorted_freq = np.sort(counts / len(z))[::-1]
    axes[1].plot(np.arange(1, len(counts) + 1), sorted_freq, color=BLUE, lw=1)
    axes[1].set(xlabel="Feature rank by activity", ylabel="Fraction of tokens activating feature")
    axes[1].text(
        0.98,
        0.94,
        f"Never active: {(counts==0).mean():.1%}",
        ha="right",
        va="top",
        transform=axes[1].transAxes,
    )
    save(fig, figs, "06_sparsity_activity")
    candidates = fs[(fs.active_tracks >= 3) & (fs.track_frequency < 0.9)].sort_values(
        "mean_activation", ascending=False
    )
    selected = candidates.head(8).feature.tolist()
    if len(selected) < 8:
        selected += (
            fs[~fs.feature.isin(selected) & (fs.active_tokens > 0)]
            .sort_values("mean_activation", ascending=False)
            .head(8 - len(selected))
            .feature.tolist()
        )
    top = []
    observations = []
    for f in selected:
        order = np.argsort(clipmax[:, f])[::-1]
        best_tracks = [int(i) for i in order if clipmax[i, f] > 0][:5]
        for rank, i in enumerate(best_tracks, 1):
            s, e = bounds[i]
            local = int(np.argmax(z[s:e, f]))
            m = tracks[i]
            p = np.load(out / "per_track" / f"{m['track_id']}.npz")
            position = float(p["times_s"][local])
            y, sr = sf.read(out / "clips" / f"{m['track_id']}.wav")
            local_s = position - m["excerpt_start_s"]
            snippet_start = max(0, min(local_s - 1, len(y) / sr - 2))
            filename = f"feature_{f:04d}_rank{rank}_{m['track_id']}.wav"
            sf.write(
                examples / filename, y[int(snippet_start * sr) : int((snippet_start + 2) * sr)], sr
            )
            top.append(
                {
                    "feature_index": f,
                    "rank": rank,
                    "activation_value": float(z[s + local, f]),
                    "track_mean_activation": float(clipz[i, f]),
                    "track_id": m["track_id"],
                    "artist": m["artist"],
                    "title": m["title"],
                    "verified_genre_labels": "; ".join(m["genre_labels"]),
                    "split": "validation" if val[i] else "train",
                    "token_index_within_retained_clip": local,
                    "delayed_position": int(p["delayed_positions"][local]),
                    "approx_time_in_fma_excerpt_s": position,
                    "approx_time_in_pilot_clip_s": local_s,
                    "snippet_start_in_fma_excerpt_s": m["excerpt_start_s"] + snippet_start,
                    "snippet_duration_s": 2,
                    "audio_example": str(Path("feature_examples") / filename),
                    "source_url": m["url"],
                    "license": m["license_label"],
                }
            )
        correlation = spearmanr(clipz[:, f], [m["rms"] for m in tracks])
        topgenres = {}
        for i in best_tracks:
            for g in tracks[i]["genre_labels"]:
                topgenres[g] = topgenres.get(g, 0) + 1
        observations.append(
            {
                "feature": f,
                "active_tracks": int(track_counts[f]),
                "active_validation_tracks": int((clipmax[val, f] > 0).sum()),
                "mean_activation_rms_spearman_r": float(correlation.statistic),
                "top5_metadata_genre_counts": topgenres,
                "semantic_label": None,
                "note": "Metadata co-occurrence and loudness association only; no concept claim; feature selected using all tracks, so examples are exploratory.",
            }
        )
    pd.DataFrame(top).to_csv(out / "top_activating_features.csv", index=False)
    (out / "feature_observations.json").write_text(json.dumps(observations, indent=2))
    fig, axes = plt.subplots(2, 4, figsize=(10.2, 4.4), layout="constrained", sharex=True)
    for ax, f in zip(axes.flat, selected):
        i = int(np.argmax(clipmax[:, f]))
        s, e = bounds[i]
        p = np.load(out / "per_track" / f"{tracks[i]['track_id']}.npz")
        ax.plot(p["times_s"], z[s:e, f], color=BLUE, lw=0.9)
        ax.set_title(f"Feature {f} · track {tracks[i]['track_id']}")
        ax.set_xlabel("Time in FMA excerpt (s)")
        ax.set_ylabel("Activation")
    save(fig, figs, "07_feature_time_profiles")
    validation_prevalence = (clipmax[val] > 0).mean(axis=0)
    prevalence_survivors = np.flatnonzero(
        (validation_prevalence >= 0.01) & (validation_prevalence <= 0.25)
    )
    summary = {
        "selected_features": selected,
        "feature_selection": "highest mean activation among features present in >=3 and <90% of tracks, then active-feature fallback if needed",
        "dead_features_all": int((counts == 0).sum()),
        "active_features_all": int((counts > 0).sum()),
        "l0_min": int(l0.min()),
        "l0_max": int(l0.max()),
        "top_examples": len(top),
        "paper_style_prevalence_filter_survivors": prevalence_survivors.tolist(),
        "paper_style_prevalence_filter_count": len(prevalence_survivors),
        "prevalence_filter_note": "Validation-track activation prevalence in [1%,25%], threshold >0. Descriptive only: with 15 validation tracks the resolution is 6.67 percentage points; survivors are not validated semantic concepts.",
        "analysis_runtime_s": time.perf_counter() - start,
    }
    (out / "analysis_summary.json").write_text(json.dumps(summary, indent=2))
    log.info("COMPLETE %s", summary)


if __name__ == "__main__":
    main()
