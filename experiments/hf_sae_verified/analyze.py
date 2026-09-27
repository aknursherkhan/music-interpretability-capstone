"""Full-token held-out evaluation, genre probes, and publication figures."""

import json, sys, time, hashlib
from pathlib import Path
import numpy as np, pandas as pd, torch
from scipy.stats import rankdata, spearmanr
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import balanced_accuracy_score, accuracy_score, confusion_matrix, roc_auc_score
from sklearn.manifold import TSNE
from threadpoolctl import threadpool_limits
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "run"
FIG = OUT / "figures"
FIG.mkdir(exist_ok=True)
from sae import TopKSAE

torch.set_num_threads(4)
threadpool_limits(4)
COLORS = ["#0072B2", "#E69F00", "#009E73", "#CC79A7", "#D55E00", "#56B4E9", "#7B61A8", "#555555"]
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "legend.fontsize": 9,
        "savefig.dpi": 300,
        "svg.fonttype": "none",
    }
)


def save(fig, name):
    for ext in ["png", "svg"]:
        fig.savefig(FIG / f"{name}.{ext}", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def cluster_bootstrap(values, artists, seed=42):
    values = np.asarray(values)
    artists = np.asarray(artists)
    unique = np.unique(artists)
    sums = np.array([values[artists == a].sum() for a in unique])
    counts = np.array([(artists == a).sum() for a in unique])
    ix = np.random.default_rng(seed).integers(0, len(unique), (2000, len(unique)))
    means = sums[ix].sum(1) / counts[ix].sum(1)
    return np.quantile(means, [0.025, 0.975]).tolist()


def main():
    rows = json.loads((OUT / "tracks.json").read_text())
    n = len(rows)
    splits = np.array([r["split"] for r in rows])
    artists = np.array([r["artist_id"] for r in rows])
    classes = sorted({r["genre_top"] for r in rows})
    labels = np.array([classes.index(r["genre_top"]) for r in rows])
    masks = {s: splits == s for s in ["train", "validation", "test"]}
    summaries = []
    reps = {}
    primary = None
    for folder in sorted((OUT / "models").glob("layer*")):
        if not (folder / "complete.json").exists():
            continue
        ck = torch.load(folder / "best.pt", map_location="cpu")
        layer = ck["config"]["layer"]
        k = ck["config"]["k"]
        model = TopKSAE(k=k)
        model.load_state_dict(ck["state_dict"])
        model.eval()
        mean = ck["mean"]
        scale = ck["scale"]
        errors = []
        baseline = []
        clipz = []
        clipmax = []
        rawmeans = []
        l0 = []
        sums = {s: torch.zeros(1024) for s in masks}
        normsum = {s: 0.0 for s in masks}
        counts = {s: 0 for s in masks}
        firing = {s: np.zeros(4096, dtype="int64") for s in masks}
        with torch.inference_mode():
            for i, r in enumerate(rows):
                raw = torch.from_numpy(
                    np.load(OUT / "per_track" / f'{r["track_id"]}.npz')[f"layer{layer}"].astype(
                        "float32"
                    )
                )
                rawmeans.append(raw.mean(0).numpy())
                x = (raw - mean) / scale
                pred, z = model(x)
                assert torch.isfinite(pred).all() and int((z > 0).sum(1).max()) <= k
                errors.append(float((pred - x).square().mean()))
                baseline.append(float(x.square().mean()))
                clipz.append(z.mean(0).numpy())
                clipmax.append(z.max(0).values.numpy())
                l0.append(float((z > 0).sum(1).float().mean()))
                s = r["split"]
                sums[s] += x.sum(0)
                normsum[s] += float(x.square().sum())
                counts[s] += len(x)
                firing[s] += (z > 0).sum(0).numpy()
        errors = np.array(errors)
        baseline = np.array(baseline)
        clipz = np.stack(clipz)
        clipmax = np.stack(clipmax)
        np.save(folder / "clip_means.npy", clipz)
        np.save(folder / "clip_maxima.npy", clipmax)
        pd.DataFrame(
            dict(
                track_id=[r["track_id"] for r in rows],
                split=splits,
                artist_id=artists,
                genre_top=[r["genre_top"] for r in rows],
                mse=errors,
                mean_baseline_mse=baseline,
                l0=l0,
            )
        ).to_csv(folder / "per_track_metrics.csv", index=False)
        result = dict(
            name=folder.name, layer=layer, k=k, seed=ck["config"]["seed"], epoch=ck["epoch"]
        )
        for s, mask in masks.items():
            variance = normsum[s] / (counts[s] * 1024) - float(
                (sums[s] / counts[s]).square().mean()
            )
            result[s] = dict(
                mse=float(errors[mask].mean()),
                mse_raw=float(errors[mask].mean() * scale**2),
                r2=1 - float(errors[mask].mean()) / variance,
                fvu=float(errors[mask].mean() / baseline[mask].mean()),
                l0=float(np.array(l0)[mask].mean()),
                dead_fraction=float((firing[s] == 0).mean()),
                mse_artist_bootstrap_95ci=cluster_bootstrap(errors[mask], artists[mask]),
            )
        prevalence = (clipmax[masks["validation"]] > 0).mean(0)
        retained = (prevalence >= 0.01) & (prevalence <= 0.25)
        result["paper_filter_retained"] = int(retained.sum())
        result["filter_note"] = (
            "1%-25% of validation tracks, threshold >0; count is not validated concepts"
        )
        (folder / "metrics.json").write_text(json.dumps(result, indent=2))
        summaries.append(result)
        print("Evaluated", folder.name, "test R2", result["test"]["r2"], flush=True)
        if folder.name == "layer6_k32_seed42":
            reps["SAE (k=32)"] = clipz
            primary = dict(
                folder=folder, clipz=clipz, clipmax=clipmax, retained=retained, errors=errors
            )
        reps.setdefault(f"MusicGen layer {layer}", np.stack(rawmeans))
    assert primary is not None
    # Linear rank-constrained PCA baselines, fit on the same training token sample.
    ck = torch.load(primary["folder"] / "best.pt", map_location="cpu")
    mean = ck["mean"].numpy()
    scale = float(ck["scale"])
    train = np.concatenate(
        [
            np.load(OUT / "per_track" / f'{r["track_id"]}.npz')["layer6"][::5].astype("float32")
            for r in rows
            if r["split"] == "train"
        ]
    )
    train = (train - mean) / scale
    pca = PCA(
        n_components=100,
        svd_solver="randomized",
        random_state=42,
        n_oversamples=20,
        iterated_power=4,
    ).fit(train)
    np.savez(
        OUT / "pca_baseline.npz",
        components=pca.components_,
        mean=pca.mean_,
        normalization_mean=mean,
        normalization_scale=scale,
    )
    del train
    baselines = []
    for rank in [32, 100]:
        components = pca.components_[:rank]
        errors = []
        denom = []
        for r in rows:
            x = (
                np.load(OUT / "per_track" / f'{r["track_id"]}.npz')["layer6"].astype("float32")
                - mean
            ) / scale
            reconstruction = (x - pca.mean_) @ components.T @ components + pca.mean_
            errors.append(float(np.mean((x - reconstruction) ** 2)))
            denom.append(float(np.mean(x * x)))
        errors = np.array(errors)
        denom = np.array(denom)
        baselines.append(
            dict(
                name=f"PCA rank {rank}",
                rank=rank,
                test_mse=float(errors[masks["test"]].mean()),
                test_fvu=float(errors[masks["test"]].mean() / denom[masks["test"]].mean()),
                test_mse_artist_bootstrap_95ci=cluster_bootstrap(
                    errors[masks["test"]], artists[masks["test"]]
                ),
                note="Dense signed coefficients; fixed subspace, unlike adaptive Top-K over an overcomplete dictionary; not parameter matched",
            )
        )
    # Supervised genre probes diagnose information retained; they do not label SAE concepts.
    reps["Loudness only"] = np.log(np.maximum(np.array([r["rms"] for r in rows]), 1e-8))[:, None]
    probes = []
    predictions = {}
    for name, data in reps.items():
        scaler = StandardScaler().fit(data[masks["train"]])
        x = scaler.transform(data)
        best = None
        grid = []
        for c in [0.01, 0.1, 1.0]:
            clf = LogisticRegression(C=c, solver="liblinear", max_iter=2000, random_state=42).fit(
                x[masks["train"]], labels[masks["train"]]
            )
            score = balanced_accuracy_score(
                labels[masks["validation"]], clf.predict(x[masks["validation"]])
            )
            grid.append(dict(C=c, validation_balanced_accuracy=float(score)))
            if best is None or score > best[0]:
                best = (score, c, clf)
        pred = best[2].predict(x[masks["test"]])
        predictions[name] = pred
        correct = (pred == labels[masks["test"]]).astype(float)
        result = dict(
            representation=name,
            chosen_C=best[1],
            validation_balanced_accuracy=float(best[0]),
            test_balanced_accuracy=float(balanced_accuracy_score(labels[masks["test"]], pred)),
            test_accuracy=float(accuracy_score(labels[masks["test"]], pred)),
            test_accuracy_artist_bootstrap_95ci=cluster_bootstrap(correct, artists[masks["test"]]),
            validation_grid=grid,
            confusion_matrix=confusion_matrix(
                labels[masks["test"]], pred, labels=np.arange(8)
            ).tolist(),
            solver="liblinear one-vs-rest",
            scaling="training-only StandardScaler",
            max_solver_iterations=int(best[2].n_iter_.max()),
        )
        probes.append(result)
        print("Genre probe", name, result["test_accuracy"], flush=True)
    paired = (predictions["SAE (k=32)"] == labels[masks["test"]]).astype(float) - (
        predictions["MusicGen layer 6"] == labels[masks["test"]]
    ).astype(float)
    comparison = dict(
        sae_minus_raw6_accuracy=float(paired.mean()),
        paired_artist_bootstrap_95ci=cluster_bootstrap(paired, artists[masks["test"]]),
    )
    pd.DataFrame(
        dict(
            track_id=np.array([r["track_id"] for r in rows])[masks["test"]],
            genre=np.array(classes)[labels[masks["test"]]],
            **{k: np.array(classes)[v] for k, v in predictions.items()},
        )
    ).to_csv(OUT / "test_genre_predictions.csv", index=False)
    (OUT / "results.json").write_text(
        json.dumps(
            dict(
                sae=summaries,
                pca_baselines=baselines,
                genre_probes=probes,
                probe_comparison=comparison,
                classes=classes,
            ),
            indent=2,
        )
    )
    np.savez(
        OUT / "representations.npz",
        raw6=reps["MusicGen layer 6"],
        raw12=reps["MusicGen layer 12"],
        sae=primary["clipz"],
        labels=labels,
        splits=splits,
        artists=artists,
    )
    # Data coverage.
    fig, ax = plt.subplots(figsize=(8.4, 3.8), layout="constrained")
    bottom = np.zeros(8)
    for s, color in [("train", "#0072B2"), ("validation", "#E69F00"), ("test", "#009E73")]:
        counts = np.array([np.sum(masks[s] & (labels == g)) for g in range(8)])
        ax.bar(
            np.arange(8),
            counts,
            bottom=bottom,
            color=color,
            label=f"{s.capitalize()} (n={masks[s].sum()})",
        )
        bottom += counts
    ax.set(
        xticks=np.arange(8),
        xticklabels=classes,
        ylabel="Ten-second excerpts",
        title="Verified FMA-small genres; official artist-disjoint partitions",
    )
    ax.tick_params(axis="x", rotation=25)
    ax.legend(frameon=False, ncol=3)
    save(fig, "01_data_coverage")
    # Learning curves: actual training history, no smoothing.
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), layout="constrained")
    for item in summaries:
        h = pd.read_csv(OUT / "models" / item["name"] / "history.csv")
        label = f'L{item["layer"]}, k={item["k"]}, seed {item["seed"]}'
        axes[0].plot(h.epoch, h.validation_mse, label=label, lw=1.4)
    axes[0].set(
        xlabel="Epoch",
        ylabel="Validation MSE (training-normalized)",
        title="Checkpoint selection uses validation only",
    )
    axes[0].legend(frameon=False, fontsize=7)
    primary_history = pd.read_csv(primary["folder"] / "history.csv")
    axes[1].plot(
        primary_history.epoch,
        primary_history.online_train_mse,
        label="Online training loss",
        color=COLORS[0],
    )
    axes[1].plot(
        primary_history.epoch,
        primary_history.validation_mse,
        label="Validation loss",
        color=COLORS[4],
    )
    axes[1].set(
        xlabel="Epoch",
        ylabel="MSE (training-normalized)",
        title="Primary SAE: layer 6, k=32, seed 42",
    )
    axes[1].legend(frameon=False)
    save(fig, "02_learning_curves")
    # Matched layer-6 reconstruction comparison; lower is better.
    items = [x for x in summaries if x["layer"] == 6]
    names = [f'SAE k={x["k"]}\nseed {x["seed"]}' for x in items] + [x["name"] for x in baselines]
    values = [x["test"]["mse"] for x in items] + [x["test_mse"] for x in baselines]
    cis = [x["test"]["mse_artist_bootstrap_95ci"] for x in items] + [
        x["test_mse_artist_bootstrap_95ci"] for x in baselines
    ]
    err = np.abs(np.array(cis).T - np.array(values))
    fig, ax = plt.subplots(figsize=(8.8, 4), layout="constrained")
    ax.bar(
        np.arange(len(names)),
        values,
        color=[COLORS[0]] * len(items) + [COLORS[7]] * 2,
        yerr=err,
        capsize=3,
    )
    ax.set(
        xticks=np.arange(len(names)),
        xticklabels=names,
        ylabel="Test reconstruction MSE",
        title="Layer 6: unseen-artist reconstruction with 95% cluster-bootstrap intervals",
    )
    save(fig, "03_test_reconstruction")
    # Genre information with an explicit loudness control.
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    values = [p["test_accuracy"] for p in probes]
    ci = np.array([p["test_accuracy_artist_bootstrap_95ci"] for p in probes]).T
    axes[0].bar(
        np.arange(len(probes)),
        values,
        yerr=np.abs(ci - np.array(values)),
        color=[COLORS[0], COLORS[2], COLORS[5], COLORS[7]][: len(probes)],
        capsize=3,
    )
    axes[0].axhline(0.125, color="#777777", linestyle="--", label="Balanced chance (12.5%)")
    axes[0].set(
        xticks=np.arange(len(probes)),
        xticklabels=[p["representation"].replace("MusicGen ", "MusicGen\n") for p in probes],
        ylabel="Test genre accuracy",
        ylim=(0, 1),
        title="Linear probes trained on clip means",
    )
    axes[0].tick_params(axis="x", rotation=15)
    axes[0].legend(frameon=False, fontsize=8)
    cm = np.array(
        next(p for p in probes if p["representation"] == "SAE (k=32)")["confusion_matrix"]
    )
    norm = cm / cm.sum(1, keepdims=True)
    im = axes[1].imshow(norm, cmap="Blues", vmin=0, vmax=1)
    for i in range(8):
        for j in range(8):
            axes[1].text(
                j,
                i,
                str(cm[i, j]),
                ha="center",
                va="center",
                fontsize=7,
                color="white" if norm[i, j] > 0.5 else "black",
            )
    axes[1].set(
        xticks=np.arange(8),
        yticks=np.arange(8),
        xticklabels=classes,
        yticklabels=classes,
        xlabel="Predicted genre",
        ylabel="FMA metadata genre",
        title="Primary SAE probe: held-out tracks",
    )
    axes[1].tick_params(axis="x", rotation=65, labelsize=7)
    axes[1].tick_params(axis="y", labelsize=7)
    save(fig, "04_genre_evaluation")
    # All-track descriptive projections, separate from supervised evaluation.
    embeddings = {}
    projection_config = {}
    for kind in ["PCA", "t-SNE"]:
        fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.8), layout="constrained")
        for ax, key in zip(axes, ["MusicGen layer 6", "SAE (k=32)"]):
            data = reps[key]
            p = PCA(n_components=50, svd_solver="randomized", random_state=42).fit(data)
            reduced = p.transform(data)
            if kind == "PCA":
                points = reduced[:, :2]
            else:
                tsne = TSNE(
                    n_components=2,
                    perplexity=30,
                    init="pca",
                    learning_rate="auto",
                    max_iter=1500,
                    random_state=42,
                    n_jobs=4,
                )
                points = tsne.fit_transform(reduced)
                projection_config[key] = dict(
                    kl_divergence=float(tsne.kl_divergence_),
                    perplexity=30,
                    seed=42,
                    pca_components=50,
                    iterations=1500,
                )
            embeddings[key + " " + kind] = points
            for g, genre in enumerate(classes):
                mask = labels == g
                ax.scatter(
                    points[mask, 0],
                    points[mask, 1],
                    s=9,
                    alpha=0.65,
                    c=COLORS[g],
                    label=genre,
                    edgecolors="none",
                )
            ax.set(
                title=key,
                xlabel=(
                    f"PC 1 ({p.explained_variance_ratio_[0]:.1%})" if kind == "PCA" else "t-SNE 1"
                ),
                ylabel=(
                    f"PC 2 ({p.explained_variance_ratio_[1]:.1%})" if kind == "PCA" else "t-SNE 2"
                ),
            )
            if kind == "t-SNE":
                ax.set_xticks([])
                ax.set_yticks([])
        handles, names = axes[0].get_legend_handles_labels()
        fig.legend(handles, names, loc="outside lower center", ncol=4, frameon=False, markerscale=2)
        fig.suptitle(
            f"{kind}: one point per ten-second excerpt (n={n}); colors are verified metadata",
            fontsize=11,
        )
        save(fig, "05_genre_pca" if kind == "PCA" else "06_genre_tsne")
    np.savez(OUT / "embeddings.npz", **embeddings)
    (OUT / "projection_config.json").write_text(json.dumps(projection_config, indent=2))
    # Select genre-associated features using TRAIN only, within validation prevalence filter.
    z = primary["clipz"]
    candidate = np.where(primary["retained"])[0]
    feature_rows = []
    ranks = rankdata(z[masks["train"]], axis=0)
    yt = labels[masks["train"]]
    for g, genre in enumerate(classes):
        pos = yt == g
        npos = pos.sum()
        nneg = (~pos).sum()
        auc = (ranks[pos].sum(0) - npos * (npos + 1) / 2) / (npos * nneg)
        pool = candidate if len(candidate) else np.arange(4096)
        f = int(pool[np.argmax(auc[pool])])
        record = dict(
            genre=genre,
            feature=f,
            train_auc=float(auc[f]),
            validation_prevalence=float((primary["clipmax"][masks["validation"], f] > 0).mean()),
            passes_paper_filter=bool(primary["retained"][f]),
            selection="Maximum training one-v-rest AUC among validation-prevalence-filtered features; fallback to all only if zero survive",
        )
        for s in ["validation", "test"]:
            record[s + "_auc"] = float(roc_auc_score(labels[masks[s]] == g, z[masks[s], f]))
        record["rms_spearman_all"] = float(spearmanr(z[:, f], [r["rms"] for r in rows]).statistic)
        feature_rows.append(record)
    pd.DataFrame(feature_rows).to_csv(OUT / "genre_associated_features.csv", index=False)
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.3), layout="constrained")
    prevalence = (primary["clipmax"][masks["validation"]] > 0).mean(0)
    axes[0].hist(prevalence, bins=np.linspace(0, 1, 41), color=COLORS[0])
    axes[0].axvspan(0.01, 0.25, color=COLORS[2], alpha=0.15, label="Paper filter: 1%-25%")
    axes[0].set(
        xlabel="Fraction of validation tracks activating feature",
        ylabel="Number of SAE features",
        title=f'{primary["retained"].sum()} / 4096 features pass prevalence filter',
    )
    axes[0].legend(frameon=False, fontsize=8)
    xx = np.arange(8)
    axes[1].plot(
        xx,
        [r["train_auc"] for r in feature_rows],
        "o-",
        label="Training (selection)",
        color=COLORS[0],
    )
    axes[1].plot(xx, [r["test_auc"] for r in feature_rows], "s-", label="Test", color=COLORS[4])
    axes[1].axhline(0.5, color="#777777", ls="--")
    axes[1].set(
        xticks=xx,
        xticklabels=classes,
        ylim=(0, 1),
        ylabel="One-versus-rest genre AUROC",
        title=("Filtered candidates" if len(candidate) else "Unfiltered exploratory fallback")
        + "\nTrain-selected features; checked on test tracks",
    )
    axes[1].tick_params(axis="x", rotation=45)
    axes[1].legend(frameon=False, fontsize=8)
    save(fig, "07_feature_selectivity")
    (OUT / "analysis_complete.json").write_text(
        json.dumps(dict(status="complete", figures=7, models=len(summaries), tracks=n))
    )
    print("ANALYSIS COMPLETE", flush=True)


if __name__ == "__main__":
    main()
