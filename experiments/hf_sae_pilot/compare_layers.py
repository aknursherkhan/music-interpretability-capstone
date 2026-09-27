"""One optional extension: paired layer-6/layer-12 clip geometry comparison."""

from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist, squareform
from scipy.stats import spearmanr
from sklearn.decomposition import PCA
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def gram(features: np.ndarray) -> np.ndarray:
    centered = features - features.mean(axis=0, keepdims=True)
    return centered @ centered.T


def cka(left: np.ndarray, right: np.ndarray) -> float:
    return float(np.sum(left * right) / (np.linalg.norm(left) * np.linalg.norm(right)))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("outputs/hf_sae_pilot/20260923_core"))
    args = parser.parse_args()
    root = args.out
    assert (
        root / "core_manifest.json"
    ).exists(), "Save and audit the core before optional analysis"
    out = root / "layer_comparison"
    out.mkdir(exist_ok=True)
    cache = np.load(root / "activations.npz")
    x = cache["clip_mean_layer6"].astype("float64")
    y = cache["clip_mean_layer12"].astype("float64")
    n = len(x)
    k = min(5, n - 1)
    gx, gy = gram(x), gram(y)
    observed = cka(gx, gy)
    rng = np.random.default_rng(42)
    shuffled = []
    for _ in range(1000):
        order = rng.permutation(n)
        shuffled.append(cka(gx, gy[np.ix_(order, order)]))
    shuffled = np.array(shuffled)
    distances = []
    ratios = []
    ranks = []
    for data in [x, y]:
        centered = data - data.mean(axis=0)
        standardized = centered / np.sqrt(np.mean(centered**2))
        distances.append(pdist(standardized) / np.sqrt(data.shape[1]))
        ratio = PCA(svd_solver="full").fit(data).explained_variance_ratio_
        ratios.append(ratio)
        ranks.append(float(1 / np.sum(ratio**2)))
    rho = float(spearmanr(*distances).statistic)
    neighbors = []
    for values in distances:
        matrix = squareform(values)
        np.fill_diagonal(matrix, np.inf)
        neighbors.append(np.argsort(matrix, axis=1)[:, :k])
    overlaps = np.array([len(set(a) & set(b)) / k for a, b in zip(*neighbors)])
    ids = [row["track_id"] for row in json.loads((root / "tracks.json").read_text())]
    pd.DataFrame({"track_id": ids, "fraction_shared_five_nearest_neighbors": overlaps}).to_csv(
        out / "per_track_neighbors.csv", index=False
    )
    metrics = {
        "tracks": n,
        "layers": [6, 12],
        "aggregation": "mean of the identical 197 retained positions per clip",
        "linear_cka": observed,
        "linear_cka_definition": "Frobenius cosine of centered linear Gram matrices; finite-sample biased estimator",
        "permutation_seed": 42,
        "permutations": len(shuffled),
        "shuffled_cka_mean": float(shuffled.mean()),
        "shuffled_cka_95_interval": np.quantile(shuffled, [0.025, 0.975]).tolist(),
        "permutation_exceedance_fraction_plus_one": float(
            (1 + (shuffled >= observed).sum()) / (len(shuffled) + 1)
        ),
        "pairwise_distance_spearman": rho,
        "pairwise_distance_count": len(distances[0]),
        "pairwise_distance_preprocessing": "separate per-layer centering and global RMS scaling; Euclidean distance divided by sqrt(hidden dimension)",
        "neighbors_k": k,
        "mean_neighbor_overlap": float(overlaps.mean()),
        "random_neighbor_overlap_expectation": k / (n - 1),
        "layer6_effective_rank": ranks[0],
        "layer12_effective_rank": ranks[1],
        "layer6_pc1_variance": float(ratios[0][0]),
        "layer12_pc1_variance": float(ratios[1][0]),
        "interpretation_limits": "All 75 clips, descriptive paired comparison. Pairwise distances are dependent. Permutations shuffle whole track correspondences, not tokens. Shared geometry is not semantic validation; no layer-12 SAE is trained.",
    }
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    pd.json_normalize(metrics).to_csv(out / "metrics.csv", index=False)
    np.savez(
        out / "geometry.npz",
        layer6_distances=distances[0],
        layer12_distances=distances[1],
        layer6_pca_ratio=ratios[0],
        layer12_pca_ratio=ratios[1],
        shuffled_cka=shuffled,
    )
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "axes.labelsize": 9,
            "axes.titlesize": 10,
            "legend.fontsize": 8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "pdf.fonttype": 42,
        }
    )
    blue, orange = "#0072B2", "#D55E00"
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.2), layout="constrained")
    axes[0].scatter(distances[0], distances[1], s=4, alpha=0.18, c=blue, rasterized=True)
    axes[0].set(xlabel="Layer 6 pairwise distance", ylabel="Layer 12 pairwise distance")
    axes[0].text(0.04, 0.95, f"Spearman ρ = {rho:.3f}", transform=axes[0].transAxes, va="top")
    for label, ratio, color in [("Layer 6", ratios[0], blue), ("Layer 12", ratios[1], orange)]:
        axes[1].plot(np.arange(1, len(ratio) + 1), np.cumsum(ratio), label=label, color=color)
    axes[1].set(
        xlabel="Number of principal components",
        ylabel="Cumulative explained variance",
        ylim=(0, 1.02),
    )
    axes[1].legend(frameon=False)
    axes[2].hist(shuffled, bins=30, color=blue, alpha=0.85, label="Shuffled track pairing")
    axes[2].axvline(observed, color=orange, lw=1.5, label="Observed pairing")
    axes[2].set(xlabel="Linear CKA", ylabel="Permutation count")
    axes[2].legend(frameon=False, loc="center", bbox_to_anchor=(0.60, 0.66))
    for suffix in ["png", "pdf"]:
        fig.savefig(
            out / f"layer_comparison.{suffix}", dpi=300, bbox_inches="tight", facecolor="white"
        )
    plt.close(fig)
    report = f"""# Optional extension: layer 6 versus layer 12

This extension began only after every core artifact existed and the core audit passed. It uses the same {n} real tracks and the layer-12 cache collected in the original forward passes. It compares raw clip geometry; no second SAE or extra music generation was run.

| Statistic | Observed result |
|---|---:|
| Centered linear CKA | {observed:.4f} |
| Shuffled-correspondence CKA mean | {shuffled.mean():.4f} |
| Shuffled CKA 95% range | {np.quantile(shuffled,.025):.4f}–{np.quantile(shuffled,.975):.4f} |
| Spearman correlation of pairwise distances | {rho:.4f} |
| Mean fraction of shared 5-nearest neighbors | {overlaps.mean():.1%} |
| Random-neighbor overlap expectation | {k/(n-1):.1%} |
| Layer 6 / layer 12 PC1 variance | {ratios[0][0]:.1%} / {ratios[1][0]:.1%} |
| Layer 6 / layer 12 effective rank | {ranks[0]:.2f} / {ranks[1]:.2f} |

## Method and interpretation

Each clip is represented by the mean of its 197 retained token states. CKA is the Frobenius cosine of centered linear Gram matrices. This finite-sample estimator has positive bias, so its absolute value is accompanied by 1,000 whole-track correspondence permutations (seed 42). The plus-one exceedance fraction is {metrics['permutation_exceedance_fraction_plus_one']:.4f}; this describes the alignment test on the observed sample, not generalization to a broader music population.

Distance correlation uses {len(distances[0])} track pairs. Pairs share tracks and are not independent, so no naive pairwise-correlation p-value is reported. Each layer is centered and globally RMS-scaled before Euclidean distances; this scalar scaling does not change ranks or neighbor identities. Effective rank is the participation ratio `(sum eigenvalues)^2 / sum eigenvalues^2` of the centered clip covariance.

The measured correspondence quantifies preserved clip relationships alongside changes in distance and neighborhood geometry. It does not establish which layer contains more interpretable musical concepts. Both representations process the same inputs; shared geometry is expected. The analysis is descriptive across all selected tracks and uses no genre labels or semantic supervision.

Files: `metrics.json`, `metrics.csv`, `per_track_neighbors.csv`, `geometry.npz`, and `layer_comparison.png/.pdf`.

Method reference: [Kornblith et al., Similarity of Neural Network Representations Revisited, ICML 2019](https://proceedings.mlr.press/v97/kornblith19a.html).
"""
    (out / "LAYER_COMPARISON.md").write_text(report)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
