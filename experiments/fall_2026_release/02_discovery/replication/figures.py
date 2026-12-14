"""Plot the frozen reference distributions and observed comparisons."""
import os
import tempfile

import numpy as np

from shared import GROUPS, METRICS, OUT, PRIMARY, TITLES, csv_rows, plan

BLUE, RUST, INK, SOFT = "#225a73", "#a74c24", "#26333b", "#9aa7ad"
GROUP_LABELS = ("Purposive", "Matched random")


def save(fig, name):
    fig.savefig(OUT / (name + ".png"), dpi=240, facecolor="white", bbox_inches="tight")
    fig.savefig(OUT / (name + ".svg"), facecolor="white", bbox_inches="tight",
                metadata={"Date": "2026-12-11"})


def header(fig, title, caption, caption_y=.91):
    fig.suptitle(title, x=.065, y=.98, ha="left", fontsize=16, fontweight="bold")
    fig.text(.065, caption_y, caption, color=INK, fontsize=9.4)


def activation(plt):
    pairs = csv_rows(OUT / "activation_gap_pairs.csv")
    features = csv_rows(OUT / "activation_gap_features.csv")
    matches = csv_rows(OUT / "activation_gap_matches.csv")
    fig, axes = plt.subplots(1, 3, figsize=(10.7, 4.05))
    for ax, rows, key, title in (
        (axes[0], pairs, "gap_pp", "A   Individual pairs"),
        (axes[1], features, "mean_gap_pp", "B   Means of two pairs"),
    ):
        for color, group, label in zip((BLUE, RUST), GROUPS, GROUP_LABELS, strict=True):
            x = np.sort([float(r[key]) for r in rows if r["group"] == group])
            ax.step(np.r_[0, x, 100], np.r_[0, np.arange(1, len(x) + 1)/len(x), 1],
                    where="post", linewidth=1.8, color=color, label=label)
        ax.set(xlim=(0, 101), ylim=(0, 1.02), xlabel="Firing-rate gap (pp)")
        ax.set_title(title, loc="left", fontweight="semibold")
    axes[0].set_ylabel("Cumulative fraction")
    axes[0].legend(loc="upper left", frameon=False, fontsize=8)
    m = np.sort([float(r["purposive_minus_random_gap_pp"]) for r in matches])
    ax = axes[2]
    ax.scatter(m, np.arange(1, len(m)+1), s=19, color=BLUE, zorder=3)
    ax.axvline(0, color=SOFT, linestyle="--", linewidth=1)
    ax.axvline(np.median(m), color=RUST, linewidth=1)
    ax.set(title="", xlabel="Purposive minus random (pp)", ylabel="Matched feature rank",
           yticks=[1, 5, 10, 15, 19])
    ax.set_title("C   Within-match difference", loc="left", fontweight="semibold")
    for a in axes:
        a.grid(color="#e6ebed", axis="y", linewidth=.7)
        a.set_axisbelow(True)
    header(fig, "Selected firing-rate gaps differ between the discovery groups",
           "High minus low selected firing rate within existing five-second pairs.", caption_y=.885)
    fig.subplots_adjust(left=.075, right=.985, bottom=.16, top=.77, wspace=.41)
    save(fig, "figure_1_activation_gaps")
    plt.close(fig)


def acoustic(plt):
    data = csv_rows(OUT / "acoustic_null_group_summary.csv")
    fig, axes = plt.subplots(2, 5, figsize=(12.2, 5.2))
    for j, metric in enumerate(PRIMARY):
        axes[0, j].set_title(TITLES[metric], loc="left", fontweight="semibold", fontsize=9.4)
        for row, stat in enumerate(("median_matched_magnitude_difference",
                                     "matched_consistency_count_difference")):
            ax = axes[row, j]
            scopes = ("all", "without_temporal_routes")
            for y, scope, color in zip((1, 0), scopes, (BLUE, RUST), strict=True):
                r = next(r for r in data if r["scope"] == scope and r["descriptor"] == metric
                         and r["population"] == "purposive_minus_random" and r["statistic"] == stat)
                low, median, high, obs = (float(r[k]) for k in ("q_lo", "median", "q_hi", "observed"))
                ax.hlines(y, low, high, color=color, alpha=.56, linewidth=2)
                ax.plot(median, y, marker="|", color=color, markersize=12, markeredgewidth=1.3)
                ax.scatter(obs, y, s=29, color=color, edgecolors="white", linewidths=.5, zorder=4)
            ax.set(ylim=(-.5, 1.5), yticks=[1, 0])
            if j == 0:
                ax.set_yticklabels(["Full", "Omit temporal"], fontsize=8)
                ax.text(-.4, 1.22, "Magnitude" if row == 0 else "Direction",
                        fontsize=9.5, fontweight="semibold", ha="left", transform=ax.transAxes)
            else:
                ax.set_yticklabels([])
            ax.set_xlabel(METRICS[metric] if row == 0 else "features", fontsize=8)
            ax.axvline(0, linestyle=":", color=SOFT, lw=.9, zorder=0)
            ax.grid(color="#e6ebed", axis="x", linewidth=.55)
            ax.tick_params(axis="x", labelsize=7.8)
    header(fig, "Acoustic comparisons against the matched-window reference",
           "Purposive minus random. Dots show observed differences. Lines and ticks show null 95% ranges and medians.")
    fig.text(.065, .03, "Full sample, 19 matches. Temporal routes omitted, 14 matches. Direction counts same-sign contrasts in two pairs.", fontsize=8.5)
    fig.subplots_adjust(left=.137, right=.985, bottom=.13, top=.78, wspace=.38, hspace=.65)
    save(fig, "figure_2_acoustic_null")
    plt.close(fig)


def lexical(plt):
    histogram = csv_rows(OUT / "lexical_permutation_histograms.csv")
    summary = csv_rows(OUT / "lexical_permutation_summary.csv")
    modes = ("independent_pairs", "shared_pcm_track_or_artist_blocks")
    outcomes = ("shared_high_direction", "discordant_with_high_hypothesis", "unresolved")
    labels = ("Shared high direction", "Conflicting outcome", "Unresolved")
    fig, axes = plt.subplots(2, 3, figsize=(10, 5.3))
    for i, marker in enumerate(("primary", "secondary")):
        for j, (outcome, label) in enumerate(zip(outcomes, labels, strict=True)):
            ax = axes[i, j]
            for mode, color, group in zip(modes, (BLUE, RUST), ("Independent", "Reuse blocks"), strict=True):
                vals = [r for r in histogram if r["view"] == "all_four_pairs" and r["mode"] == mode
                        and r["outcome"] == outcome and r["marker_class"] == marker]
                x = [int(r["count"]) for r in vals]
                freq = [int(r["frequency"]) / int(r["draws"]) for r in vals]
                ax.plot(x, freq, color=color, marker="o", markersize=3.1, linewidth=1.17, label=group)
            observed = next(int(r["observed"]) for r in summary if r["view"] == "all_four_pairs"
                            and r["mode"] == modes[0] and r["outcome"] == outcome and r["marker_class"] == marker)
            ax.axvline(observed, color=INK, linestyle="--", linewidth=.9)
            ax.set_ylim(bottom=0)
            ax.xaxis.get_major_locator().set_params(integer=True)
            ax.grid(color="#e6ebed", axis="y", linewidth=.65)
            if i == 0:
                ax.set_title(label, fontweight="semibold", loc="left")
            if j == 0:
                ax.set_ylabel(marker.capitalize() + "\nFraction of swaps")
            if i == 1:
                ax.set_xlabel("Outcome count")
    handles, names = axes[0, 0].get_legend_handles_labels()
    from matplotlib.lines import Line2D
    fig.legend(handles + [Line2D([0], [0], color=INK, ls="--")], names + ["Observed"],
               frameon=False, loc="lower left", bbox_to_anchor=(.08, .015), ncol=3)
    header(fig, "Lexical agreement under joint pair swaps",
           "Reference distributions from all original pairs. Primary features and secondary markers are separate.")
    fig.subplots_adjust(left=.10, right=.98, bottom=.16, top=.81, wspace=.32, hspace=.39)
    save(fig, "figure_3_lexical_permutation")
    plt.close(fig)


if __name__ == "__main__":
    plan()
    with tempfile.TemporaryDirectory() as tmp:
        os.environ["MPLCONFIGDIR"] = tmp
        os.environ["XDG_CACHE_HOME"] = tmp
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        plt.rcParams.update({
            "font.family": "DejaVu Sans", "font.size": 8.6, "text.color": INK,
            "axes.labelcolor": INK, "axes.edgecolor": "#c0cbd0",
            "axes.spines.top": False, "axes.spines.right": False,
            "xtick.color": INK, "ytick.color": INK, "svg.fonttype": "none",
            "svg.hashsalt": "capstone-sanity-2026-12-11",
        })
        activation(plt)
        acoustic(plt)
        lexical(plt)
