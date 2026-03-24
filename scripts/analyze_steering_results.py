# Copyright (c) 2026
# Nikhil Singh <nsingh1@mit.edu>
# Manuel Cherep <mcherep@mit.edu>

# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:

# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.

# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

import json
import argparse
import matplotlib.pyplot as plt
import numpy as np
import os

def format_latex_table(results, strength, target_baseline):
    print("\\begin{table}[h!]")
    print("\\centering")
    print("\\begin{tabular}{|c|c|c|c|c|c|}")
    print("\\hline")
    print("Model & EF & k & L & Positive Features & Improvement Rate \\\\")
    print("\\hline")

    for sae_name, data in results.items():
        if "params" not in data:
            continue
        params = data["params"]
        comparisons = data["comparisons"]

        ef = params["EF"]
        k = params["k"]
        l = params["L"]

        all_improvements = []

        if target_baseline in comparisons:
            for feature_id, metrics_by_strength in comparisons[target_baseline].items():
                if strength not in metrics_by_strength:
                    continue
                metrics = metrics_by_strength[strength]
                improvement = metrics["steered_to_feature_similarity"] - metrics["baseline_to_feature_similarity"]
                all_improvements.append(improvement)

        positive_improvements = [x for x in all_improvements if x > 0]
        total_features = len(all_improvements)
        positive_count = len(positive_improvements)
        pct_positive = (positive_count / total_features) * 100

        pos_feat_str = f"{positive_count}/{total_features}"
        pct_str = f"{pct_positive:.1f}\\%"

        print(f"MGL & {ef} & {k} & {l} & {pos_feat_str} & {pct_str} \\\\")

    print("\\hline")
    print("\\end{tabular}")
    print("\\caption{Steering evaluation results}")
    print("\\end{table}")

def get_top_steerable_features(results, strength, target_baseline, top_k=10):
    """Get top features by baseline dissimilarity and steering improvement"""
    feature_metrics = {}

    for sae_name, data in results.items():
        if "params" not in data:
            continue
        params = data["params"]
        comparisons = data["comparisons"]

        if target_baseline not in comparisons:
            continue

        for feature_id, metrics_by_strength in comparisons[target_baseline].items():
            if strength not in metrics_by_strength:
                continue
            metrics = metrics_by_strength[strength]
            key = (sae_name, feature_id)

            feature_metrics[key] = {
                "sae": sae_name,
                "feature_id": feature_id,
                "baseline_similarity": metrics["baseline_similarity"],
                "steered_to_feature_similarity": metrics["steered_to_feature_similarity"],
                "baseline_to_feature_similarity": metrics["baseline_to_feature_similarity"],
                "ef": params["EF"],
                "k": params["k"],
                "l": params["L"]
            }

    features = []
    for key, data in feature_metrics.items():
        steering_improvement = data["steered_to_feature_similarity"] - data["baseline_to_feature_similarity"]

        features.append({
            "sae": data["sae"],
            "feature_id": data["feature_id"],
            "baseline_similarity": data["baseline_similarity"],
            "steered_to_feature_similarity": data["steered_to_feature_similarity"],
            "baseline_to_feature_similarity": data["baseline_to_feature_similarity"],
            "steering_improvement": steering_improvement,
            "ef": data["ef"],
            "k": data["k"],
            "l": data["l"]
        })

    # Sort by lowest baseline similarity (most different from baseline)
    by_baseline_dissim = sorted(features, key=lambda x: x["baseline_similarity"])[:top_k]

    # Sort by highest steering improvement (best steering toward feature examples)
    by_steering_improvement = sorted(features, key=lambda x: x["steering_improvement"], reverse=True)[:top_k]

    return by_baseline_dissim, by_steering_improvement

def print_top_features(by_baseline_dissim, by_steering_improvement, top_k=10):
    print(f"\nTop {top_k} Features by Baseline Dissimilarity (Most Steerable):")
    print("=" * 85)
    print(f"{'SAE':<20} {'Feature':<8} {'Base Sim':<10} {'Steer Imp':<10} {'EF/k/L':<12}")
    print("-" * 85)

    for feat in by_baseline_dissim:
        config = f"{feat['ef']}/{feat['k']}/{feat['l']}"
        print(f"{feat['sae']:<20} {feat['feature_id']:<8} "
              f"{feat['baseline_similarity']:<10.4f} {feat['steering_improvement']:<10.4f} {config:<12}")

    print(f"\nTop {top_k} Features by Steering Improvement (Best Feature Steering):")
    print("=" * 85)
    print(f"{'SAE':<20} {'Feature':<8} {'Steer Imp':<10} {'Base->Feat':<10} {'Steered->Feat':<12} {'EF/k/L':<12}")
    print("-" * 85)

    for feat in by_steering_improvement:
        config = f"{feat['ef']}/{feat['k']}/{feat['l']}"
        print(f"{feat['sae']:<20} {feat['feature_id']:<8} "
              f"{feat['steering_improvement']:<10.4f} {feat['baseline_to_feature_similarity']:<10.4f} {feat['steered_to_feature_similarity']:<12.4f} {config:<12}")

def print_summary_stats(results, strength, target_baseline):
    print("\nSummary Statistics:")
    print("=" * 70)

    for sae_name, data in results.items():
        if "params" not in data:
            continue
        params = data["params"]
        comparisons = data["comparisons"]

        all_improvements = []

        if target_baseline in comparisons:
            for feature_id, metrics_by_strength in comparisons[target_baseline].items():
                if strength not in metrics_by_strength:
                    continue
                metrics = metrics_by_strength[strength]
                improvement = metrics["steered_to_feature_similarity"] - metrics["baseline_to_feature_similarity"]
                all_improvements.append(improvement)
        else:
            print(f"  No baseline {target_baseline} found")
            continue

        mean_improvement = sum(all_improvements) / len(all_improvements)
        positive_improvements = [x for x in all_improvements if x > 0]
        pct_positive = (len(positive_improvements) / len(all_improvements)) * 100
        max_improvement = max(all_improvements)
        min_improvement = min(all_improvements)

        print(f"{sae_name} (EF={params['EF']}, k={params['k']}, L={params['L']}) - Baseline {target_baseline}:")
        print(f"  Mean Steering Improvement: {mean_improvement:+.4f}")
        print(f"  Features with Positive Improvement: {len(positive_improvements)}/{len(all_improvements)} ({pct_positive:.1f}%)")
        print(f"  Best/Worst Improvement: {max_improvement:+.4f} / {min_improvement:+.4f}")
        print()

def plot_improvement_distributions(results, strength, output_dir):
    """Plot steering improvement distributions for each SAE"""
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    axes = axes.flatten()

    for idx, (sae_name, data) in enumerate(results.items()):
        if "params" not in data:
            continue
        comparisons = data["comparisons"]
        params = data["params"]

        improvements = []
        for baseline_idx, baseline_comps in comparisons.items():
            for feature_id, metrics_by_strength in baseline_comps.items():
                if strength not in metrics_by_strength:
                    continue
                metrics = metrics_by_strength[strength]
                improvement = metrics["steered_to_feature_similarity"] - metrics["baseline_to_feature_similarity"]
                improvements.append(improvement)

        ax = axes[idx]
        ax.hist(improvements, bins=30, alpha=0.7, edgecolor='black')
        ax.axvline(0, color='red', linestyle='--', alpha=0.7, label='No improvement')
        ax.axvline(np.mean(improvements), color='orange', linestyle='-', alpha=0.7, label=f'Mean: {np.mean(improvements):.3f}')

        ax.set_title(f'{sae_name}\n(EF={params["EF"]}, k={params["k"]}, L={params["L"]})')
        ax.set_xlabel('Steering Improvement')
        ax.set_ylabel('Count')
        ax.legend()
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    output_path = os.path.join(output_dir, 'steering_improvement_distributions.png')
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.show()

def save_top_features_data(by_steering_improvement, output_file, target_baseline, top_k=50):
    """Save top features data for audio collection"""
    top_data = {
        "baseline_index": int(target_baseline),
        "top_features": []
    }

    for feat in by_steering_improvement[:top_k]:
        top_data["top_features"].append({
            "sae": feat["sae"],
            "feature_id": feat["feature_id"],
            "baseline_similarity": feat["baseline_similarity"],
            "steered_to_feature_similarity": feat["steered_to_feature_similarity"],
            "baseline_to_feature_similarity": feat["baseline_to_feature_similarity"],
            "steering_improvement": feat["steering_improvement"],
            "ef": feat["ef"],
            "k": feat["k"],
            "l": feat["l"]
        })

    with open(output_file, "w") as f:
        json.dump(top_data, f, indent=2)

    print(f"Top features data saved to {output_file}")

def run(results_file, strength, target_baseline):
    with open(results_file, "r") as f:
        results = json.load(f)

    output_dir = os.path.dirname(os.path.abspath(results_file))

    print_summary_stats(results, strength, target_baseline)

    by_baseline_dissim, by_steering_improvement = get_top_steerable_features(results, strength, target_baseline, top_k=50)
    print_top_features(by_baseline_dissim, by_steering_improvement)

    top_features_path = os.path.join(output_dir, "top_steerable_features.json")
    save_top_features_data(by_steering_improvement, top_features_path, target_baseline, top_k=50)

    print("\nPlotting steering improvement distributions...")
    plot_improvement_distributions(results, strength, output_dir)

    print("\nLaTeX Table:")
    print("=" * 50)
    format_latex_table(results, strength, target_baseline)

def main():
    parser = argparse.ArgumentParser(description="Convert evaluation results to LaTeX table")
    parser.add_argument(
        "--results",
        type=str,
        required=True,
        help="Path to evaluation_results.json file"
    )
    parser.add_argument(
        "--strength",
        type=float,
        default=1.0,
        help="Steering strength to analyze (default: 1.0)"
    )
    parser.add_argument(
        "--baseline",
        type=int,
        default=3,
        help="Baseline index to analyze (default: 3)"
    )
    args = parser.parse_args()

    run(args.results, str(args.strength), str(args.baseline))

if __name__ == "__main__":
    main()
