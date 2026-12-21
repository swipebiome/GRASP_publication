"""
Module 3 — Taxonomic Composition
Mean relative abundance tables at Phylum / Family / Genus level.
Stacked bar charts and heatmaps.
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import LinearSegmentedColormap
import warnings
warnings.filterwarnings("ignore")

BASE = os.path.dirname(os.path.abspath(__file__))
OUT_TABLES = os.path.join(BASE, "tables")
OUT_FIGS = os.path.join(BASE, "figures")

GROUP_COLORS = {"A": "#2196F3", "B": "#9E9E9E", "C": "#FF5722"}
GROUP_LABELS = {"A": "LOAM 10g", "B": "Placebo", "C": "LOAM 20g"}
GROUPS = ["A", "B", "C"]
TP_ORDER = ["T0", "T30"]

# Colour palette for stacked bars (top 10 taxa + other)
TAXA_PALETTE = [
    "#E41A1C", "#377EB8", "#4DAF4A", "#984EA3", "#FF7F00",
    "#A65628", "#F781BF", "#999999", "#66C2A5", "#FC8D62",
    "#8DA0CB",
]

meta = pd.read_csv(os.path.join(OUT_TABLES, "metadata_clean.csv"), index_col="sample_id")

def load_abundance(rank):
    df = pd.read_csv(os.path.join(OUT_TABLES, f"abundance_{rank}.csv"), index_col="sample_id")
    return df.loc[meta.index]

# ── Mean relative abundance tables ───────────────────────────────────────────
print("Computing mean relative abundance tables...")
summary_rows = []
for rank in ["phylum", "family", "genus"]:
    ab = load_abundance(rank)
    ab_meta = ab.join(meta[["group", "timepoint"]])
    grouped = ab_meta.groupby(["group", "timepoint"])
    mean_ab = grouped.mean()
    std_ab = grouped.std()
    mean_ab.to_csv(os.path.join(OUT_TABLES, f"composition_{rank}_mean.csv"))
    std_ab.to_csv(os.path.join(OUT_TABLES, f"composition_{rank}_std.csv"))
    print(f"  {rank.capitalize()}: {ab.shape[1]} taxa")

# ── Helper: build stacked bar data ───────────────────────────────────────────
def stacked_bar_data(rank, top_n=10):
    ab = load_abundance(rank)
    ab_meta = ab.join(meta[["group", "timepoint"]])
    # Compute mean across all samples per group × timepoint
    gtp_mean = ab_meta.groupby(["group", "timepoint"]).mean()
    # Top taxa by overall mean abundance
    overall_mean = ab.mean(axis=0).sort_values(ascending=False)
    top_taxa = overall_mean.head(top_n).index.tolist()
    other_taxa = overall_mean.index[top_n:].tolist()
    out = gtp_mean[top_taxa].copy()
    if other_taxa:
        out["Other"] = gtp_mean[other_taxa].sum(axis=1)
    return out, top_taxa + ["Other"]

# ── Fig 3a: Stacked bar — Phylum ─────────────────────────────────────────────
print("Generating composition figures...")

def plot_stacked_bars(rank, top_n, filename, title):
    data, taxa_order = stacked_bar_data(rank, top_n)
    n_groups = len(GROUPS)
    n_tp = len(TP_ORDER)
    n_bars = n_groups * n_tp
    fig, ax = plt.subplots(figsize=(max(10, n_bars * 0.9), 6))
    colors = TAXA_PALETTE[:len(taxa_order)]
    bar_width = 0.7
    positions = []
    tick_labels = []
    x = 0
    group_centers = {}
    for grp in GROUPS:
        group_start = x
        for tp in TP_ORDER:
            try:
                row = data.loc[(grp, tp)]
            except KeyError:
                x += 1
                continue
            bottom = 0
            for taxon, color in zip(taxa_order, colors):
                val = row.get(taxon, 0)
                ax.bar(x, val, bar_width, bottom=bottom, color=color, edgecolor="white", linewidth=0.3)
                bottom += val
            positions.append(x)
            tick_labels.append(tp)
            x += 1
        group_centers[grp] = (group_start + x - 1) / 2
        x += 0.6  # gap between groups

    ax.set_xticks(positions)
    ax.set_xticklabels(tick_labels, fontsize=8)
    for grp, cx in group_centers.items():
        ax.text(cx, -8, f"Group {grp}\n({GROUP_LABELS[grp]})",
                ha="center", va="top", fontsize=8, fontweight="bold",
                transform=ax.get_xaxis_transform())
    ax.set_ylabel("Relative abundance (%)", fontsize=10)
    ax.set_ylim(0, 105)
    ax.set_title(title, fontsize=12, fontweight="bold")
    patches = [mpatches.Patch(color=c, label=t) for c, t in zip(colors, taxa_order)]
    ax.legend(handles=patches, bbox_to_anchor=(1.01, 1), loc="upper left", fontsize=7, frameon=True)
    plt.tight_layout()
    fig.savefig(os.path.join(OUT_FIGS, filename), dpi=150, bbox_inches="tight")
    plt.close()

plot_stacked_bars("phylum", 10, "fig3a_barplot_phylum.png",
                  "Taxonomic Composition — Phylum Level")
plot_stacked_bars("genus", 10, "fig3b_barplot_genus.png",
                  "Taxonomic Composition — Genus Level (Top 10)")

# ── Fig 3c: Heatmap — top 30 genera, all samples ─────────────────────────────
def plot_heatmap_samples(rank, top_n, filename, title, z_score=True):
    ab = load_abundance(rank)
    overall_mean = ab.mean(axis=0).sort_values(ascending=False)
    top_taxa = overall_mean.head(top_n).index.tolist()
    sub = ab[top_taxa]
    # Sort samples by group then timepoint
    sort_key = meta["group"] + meta["timepoint"]
    order = meta.assign(sort_key=sort_key).sort_values(["group", "timepoint"]).index
    sub = sub.loc[order]
    grp_labels = meta.loc[order, "group"].values
    tp_labels = meta.loc[order, "timepoint"].values

    data_mat = sub.values.T
    if z_score:
        row_std = data_mat.std(axis=1, keepdims=True)
        row_std[row_std == 0] = 1
        data_mat = (data_mat - data_mat.mean(axis=1, keepdims=True)) / row_std

    fig, ax = plt.subplots(figsize=(max(14, len(order)*0.18), max(8, top_n*0.28)))
    cmap = LinearSegmentedColormap.from_list("rw_b", ["#053061", "#2166AC", "#F7F7F7", "#D6604D", "#67001F"])
    vabs = np.percentile(np.abs(data_mat), 95)
    im = ax.imshow(data_mat, aspect="auto", cmap=cmap, vmin=-vabs, vmax=vabs, interpolation="none")

    ax.set_yticks(range(top_n))
    ax.set_yticklabels(top_taxa, fontsize=6.5)
    ax.set_xticks([])
    ax.set_title(title, fontsize=11, fontweight="bold", pad=18)
    plt.colorbar(im, ax=ax, shrink=0.4, label="z-score" if z_score else "Relative abundance (%)")

    # Group colour bars at top
    ax2 = ax.twiny()
    ax2.set_xlim(0, len(order))
    for xi, (g, t) in enumerate(zip(grp_labels, tp_labels)):
        ax2.axvspan(xi-0.5, xi+0.5,
                    color=GROUP_COLORS.get(g, "white"),
                    alpha=0.7 if t == "T0" else 0.35,
                    ymin=0.92, ymax=1.0)
    ax2.set_xticks([])
    patches = [mpatches.Patch(color=GROUP_COLORS[g], label=f"Group {g} ({GROUP_LABELS[g]})")
               for g in GROUPS]
    patches += [mpatches.Patch(color="grey", alpha=0.9, label="T0"),
                mpatches.Patch(color="grey", alpha=0.4, label="T30")]
    ax.legend(handles=patches, bbox_to_anchor=(1.01, 1), loc="upper left", fontsize=7)
    plt.tight_layout()
    fig.savefig(os.path.join(OUT_FIGS, filename), dpi=150, bbox_inches="tight")
    plt.close()

plot_heatmap_samples("genus", 30, "fig3c_heatmap_genus.png",
                     "Genus-Level Relative Abundance — All Samples (z-scored)")

# ── Fig 3d: Heatmap — Δ abundance (T30 − T0) per group ──────────────────────
def plot_delta_heatmap(rank, top_n, filename, title):
    ab = load_abundance(rank)
    overall_mean = ab.mean(axis=0).sort_values(ascending=False)
    top_taxa = overall_mean.head(top_n).index.tolist()

    delta_data = {}
    for grp in GROUPS:
        sub = ab.join(meta[["participant_id", "group", "timepoint"]])
        sub = sub[sub["group"] == grp]
        t0 = sub[sub["timepoint"] == "T0"].set_index("participant_id")[top_taxa]
        t30 = sub[sub["timepoint"] == "T30"].set_index("participant_id")[top_taxa]
        shared = t0.index.intersection(t30.index)
        delta = (t30.loc[shared] - t0.loc[shared]).mean(axis=0)
        delta_data[f"Group {grp}\n({GROUP_LABELS[grp]})"] = delta

    delta_df = pd.DataFrame(delta_data)
    cmap = LinearSegmentedColormap.from_list("rw_b", ["#053061", "#2166AC", "#F7F7F7", "#D6604D", "#67001F"])

    fig, ax = plt.subplots(figsize=(6, max(8, top_n * 0.3)))
    vabs = delta_df.abs().values.max()
    im = ax.imshow(delta_df.values, aspect="auto", cmap=cmap, vmin=-vabs, vmax=vabs)
    ax.set_yticks(range(top_n))
    ax.set_yticklabels(top_taxa, fontsize=7)
    ax.set_xticks(range(len(GROUPS)))
    ax.set_xticklabels(delta_df.columns, fontsize=8)
    ax.set_title(title, fontsize=11, fontweight="bold")
    plt.colorbar(im, ax=ax, shrink=0.5, label="Mean Δ abundance (%)")
    plt.tight_layout()
    fig.savefig(os.path.join(OUT_FIGS, filename), dpi=150, bbox_inches="tight")
    plt.close()

plot_delta_heatmap("genus", 30, "fig3d_heatmap_delta.png",
                   "Mean Δ Genus Abundance (Day30 − Baseline) per Group")

print("✓ Module 3 complete.")
