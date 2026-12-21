"""
Module 4 — Differential Abundance
Within-group paired Wilcoxon (T0→T30) and between-group Mann-Whitney U on delta values.
BH-FDR correction. Volcano plots, dot plots, key taxa box plots.
"""

import os
import numpy as np
import pandas as pd
from scipy import stats
from itertools import combinations
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import warnings
warnings.filterwarnings("ignore")

BASE = os.path.dirname(os.path.abspath(__file__))
OUT_TABLES = os.path.join(BASE, "tables")
OUT_FIGS = os.path.join(BASE, "figures")

GROUP_COLORS = {"A": "#2196F3", "B": "#9E9E9E", "C": "#FF5722"}
GROUP_LABELS = {"A": "LOAM 10g", "B": "Placebo", "C": "LOAM 20g"}
GROUPS = ["A", "B", "C"]
FDR_THRESH = 0.10

meta = pd.read_csv(os.path.join(OUT_TABLES, "metadata_clean.csv"), index_col="sample_id")

def load_ab(rank="genus"):
    df = pd.read_csv(os.path.join(OUT_TABLES, f"abundance_{rank}.csv"), index_col="sample_id")
    return df.loc[meta.index]

# ── BH-FDR correction ─────────────────────────────────────────────────────────
def bh_fdr(pvals):
    pvals = np.array(pvals)
    n = len(pvals)
    order = np.argsort(pvals)
    ranks = np.empty(n, dtype=int)
    ranks[order] = np.arange(1, n+1)
    q = pvals * n / ranks
    # Enforce monotonicity
    min_q = np.ones(n)
    for i in range(n-1, -1, -1):
        min_q[i] = min(q[order[i]], min_q[order[i+1]] if i < n-1 else 1.0)
    q_vals = np.empty(n)
    q_vals[order] = min_q
    return np.minimum(q_vals, 1.0)

def cliff_delta(x, y):
    """Effect size for Mann-Whitney U."""
    n1, n2 = len(x), len(y)
    if n1 == 0 or n2 == 0:
        return np.nan
    count = sum(1 if xi > yj else (-1 if xi < yj else 0)
                for xi in x for yj in y)
    return count / (n1 * n2)

def rank_biserial_wilcoxon(x, y):
    """Effect size for paired Wilcoxon."""
    d = np.array(x) - np.array(y)
    d = d[d != 0]
    if len(d) == 0:
        return 0.0
    r = stats.rankdata(np.abs(d))
    W_plus = r[d > 0].sum()
    W_minus = r[d < 0].sum()
    return (W_plus - W_minus) / (len(d) * (len(d) + 1) / 2)

# ── Build delta matrix ────────────────────────────────────────────────────────
def build_delta(ab):
    ab_m = ab.join(meta[["participant_id", "group", "timepoint"]])
    rows = []
    for grp in GROUPS:
        sub = ab_m[ab_m["group"] == grp]
        t0 = sub[sub["timepoint"] == "T0"].set_index("participant_id").drop(
            columns=["group", "timepoint"])
        t30 = sub[sub["timepoint"] == "T30"].set_index("participant_id").drop(
            columns=["group", "timepoint"])
        shared = t0.index.intersection(t30.index)
        delta = t30.loc[shared] - t0.loc[shared]
        delta.insert(0, "group", grp)
        rows.append(delta)
    return pd.concat(rows)

# ── Within-group Wilcoxon ─────────────────────────────────────────────────────
def within_group_wilcoxon(ab, rank):
    ab_m = ab.join(meta[["participant_id", "group", "timepoint"]])
    results = []
    taxa = [c for c in ab.columns]

    for grp in GROUPS:
        sub = ab_m[ab_m["group"] == grp]
        t0 = sub[sub["timepoint"] == "T0"].set_index("participant_id")[taxa]
        t30 = sub[sub["timepoint"] == "T30"].set_index("participant_id")[taxa]
        shared = t0.index.intersection(t30.index)
        if len(shared) < 4:
            continue
        for taxon in taxa:
            v0 = t0.loc[shared, taxon].values
            v30 = t30.loc[shared, taxon].values
            d = v30 - v0
            if np.all(d == 0):
                continue
            try:
                stat, p = stats.wilcoxon(v0, v30, zero_method="wilcox", alternative="two-sided")
            except Exception:
                continue
            rbc = rank_biserial_wilcoxon(v30, v0)
            mean_t0 = np.mean(v0)
            mean_t30 = np.mean(v30)
            log2fc = np.log2((mean_t30 + 0.001) / (mean_t0 + 0.001))
            results.append({
                "rank": rank, "taxon": taxon, "group": grp,
                "n_pairs": len(shared),
                "mean_T0": mean_t0, "mean_T30": mean_t30,
                "log2FC": log2fc,
                "wilcoxon_stat": stat, "p_value": p,
                "effect_size_rbc": rbc
            })

    df = pd.DataFrame(results)
    if df.empty:
        return df
    for grp in GROUPS:
        mask = df["group"] == grp
        if mask.sum() > 0:
            df.loc[mask, "q_value"] = bh_fdr(df.loc[mask, "p_value"].values)
    return df

# ── Between-group Mann-Whitney on Δ ─────────────────────────────────────────
def between_group_mwu(delta_df, rank, pairs):
    taxa = [c for c in delta_df.columns if c != "group"]
    results = []
    for g1, g2 in pairs:
        d1 = delta_df[delta_df["group"] == g1][taxa]
        d2 = delta_df[delta_df["group"] == g2][taxa]
        for taxon in taxa:
            v1 = d1[taxon].dropna().values
            v2 = d2[taxon].dropna().values
            if len(v1) < 3 or len(v2) < 3:
                continue
            stat, p = stats.mannwhitneyu(v1, v2, alternative="two-sided")
            cd = cliff_delta(v1, v2)
            mean1 = np.mean(v1)
            mean2 = np.mean(v2)
            log2fc = np.log2((abs(mean1) + 0.001) / (abs(mean2) + 0.001)) * np.sign(mean1 - mean2)
            results.append({
                "rank": rank, "taxon": taxon,
                "group1": g1, "group2": g2,
                "n1": len(v1), "n2": len(v2),
                "mean_delta_g1": mean1, "mean_delta_g2": mean2,
                "log2FC_delta": log2fc,
                "MWU_stat": stat, "p_value": p,
                "cliff_delta": cd
            })

    df = pd.DataFrame(results)
    if not df.empty:
        df["q_value"] = bh_fdr(df["p_value"].values)
    return df

print("Running differential abundance tests at genus level...")
ab_genus = load_ab("genus")
within_genus = within_group_wilcoxon(ab_genus, "genus")
delta_genus = build_delta(ab_genus)
pairs = [("A", "B"), ("C", "B"), ("A", "C")]
between_genus = between_group_mwu(delta_genus, "genus", pairs)

print(f"  Within-group: {len(within_genus)} tests")
print(f"  Between-group: {len(between_genus)} tests")

# Also run at phylum and family
print("Running at phylum and family levels...")
ab_phylum = load_ab("phylum")
within_phylum = within_group_wilcoxon(ab_phylum, "phylum")
delta_phylum = build_delta(ab_phylum)
between_phylum = between_group_mwu(delta_phylum, "phylum", pairs)

ab_family = load_ab("family")
within_family = within_group_wilcoxon(ab_family, "family")
delta_family = build_delta(ab_family)
between_family = between_group_mwu(delta_family, "family", pairs)

# ── Save results ──────────────────────────────────────────────────────────────
for grp in GROUPS:
    sub = within_genus[within_genus["group"] == grp].sort_values("q_value")
    sub.to_csv(os.path.join(OUT_TABLES, f"da_groupA_t0_vs_t30.csv".replace("A", grp)), index=False)

for g1, g2 in pairs:
    sub = between_genus[(between_genus["group1"] == g1) & (between_genus["group2"] == g2)].sort_values("q_value")
    sub.to_csv(os.path.join(OUT_TABLES, f"da_delta_{g1}_vs_{g2}.csv"), index=False)

all_within = pd.concat([within_phylum, within_family, within_genus], ignore_index=True)
all_between = pd.concat([between_phylum, between_family, between_genus], ignore_index=True)

sig_within = all_within[all_within["q_value"] < FDR_THRESH].sort_values("q_value")
sig_between = all_between[all_between["q_value"] < FDR_THRESH].sort_values("q_value")
sig_all = pd.concat([
    sig_within.rename(columns={"group": "comparison_group"}).assign(test_type="within_group"),
    sig_between.assign(test_type="between_group")
], ignore_index=True)
sig_all.to_csv(os.path.join(OUT_TABLES, "da_summary_significant.csv"), index=False)
print(f"  Significant hits (FDR<{FDR_THRESH}): {len(sig_within)} within-group, {len(sig_between)} between-group")

# ── Figures ───────────────────────────────────────────────────────────────────
print("Generating figures...")

# Fig 4a-c: Volcano plots (one per group, within-group)
fig, axes = plt.subplots(1, 3, figsize=(15, 5))
for gi, grp in enumerate(GROUPS):
    ax = axes[gi]
    sub = within_genus[within_genus["group"] == grp].copy()
    if sub.empty:
        continue
    sub["-log10q"] = -np.log10(sub["q_value"].clip(lower=1e-10))
    colors_v = []
    for _, row in sub.iterrows():
        if row["q_value"] < FDR_THRESH and row["log2FC"] > 0.5:
            colors_v.append("#D32F2F")
        elif row["q_value"] < FDR_THRESH and row["log2FC"] < -0.5:
            colors_v.append("#1976D2")
        else:
            colors_v.append("#BDBDBD")
    ax.scatter(sub["log2FC"], sub["-log10q"], c=colors_v, alpha=0.75, s=30, edgecolors="none")
    ax.axhline(-np.log10(FDR_THRESH), color="black", linestyle="--", linewidth=0.8)
    ax.axvline(0.5, color="#D32F2F", linestyle=":", linewidth=0.8)
    ax.axvline(-0.5, color="#1976D2", linestyle=":", linewidth=0.8)
    # Label top 10 significant
    top = sub[sub["q_value"] < FDR_THRESH].nsmallest(10, "q_value")
    for _, row in top.iterrows():
        ax.annotate(row["taxon"], (row["log2FC"], row["-log10q"]),
                    fontsize=5, xytext=(3, 3), textcoords="offset points", alpha=0.9)
    ax.set_xlabel("log₂ Fold-Change (T30/T0)", fontsize=9)
    ax.set_ylabel("-log₁₀(q-value)", fontsize=9)
    ax.set_title(f"Group {grp} ({GROUP_LABELS[grp]})\nT0 → T30", fontsize=10, fontweight="bold")
    n_up = ((sub["q_value"] < FDR_THRESH) & (sub["log2FC"] > 0.5)).sum()
    n_dn = ((sub["q_value"] < FDR_THRESH) & (sub["log2FC"] < -0.5)).sum()
    ax.text(0.02, 0.97, f"↑ {n_up}  ↓ {n_dn}", transform=ax.transAxes,
            fontsize=8, va="top", ha="left")

fig.suptitle("Differential Abundance — Genus Level (Wilcoxon paired, FDR<0.10)", fontsize=12, fontweight="bold")
plt.tight_layout()
fig.savefig(os.path.join(OUT_FIGS, "fig4abc_volcano_groups.png"), dpi=150, bbox_inches="tight")
plt.close()

# Fig 4d: Dot plot — significant genera across all within-group comparisons
sig_genera = within_genus[within_genus["q_value"] < FDR_THRESH]["taxon"].unique()
if len(sig_genera) == 0:
    # Use top 20 by minimum q across groups
    min_q = within_genus.groupby("taxon")["q_value"].min()
    sig_genera = min_q.nsmallest(20).index.tolist()

plot_taxa = sig_genera[:30]

fig, ax = plt.subplots(figsize=(8, max(5, len(plot_taxa) * 0.4)))
y_pos = {t: i for i, t in enumerate(plot_taxa[::-1])}
x_offsets = {"A": -0.2, "B": 0.0, "C": 0.2}

for grp in GROUPS:
    sub = within_genus[within_genus["group"] == grp]
    sub = sub[sub["taxon"].isin(plot_taxa)]
    for _, row in sub.iterrows():
        y = y_pos[row["taxon"]]
        x = row["log2FC"]
        size = max(10, min(200, -np.log10(row["q_value"] + 1e-10) * 30))
        edge = "black" if row["q_value"] < FDR_THRESH else "none"
        ax.scatter(x + x_offsets[grp] * 0.05, y + x_offsets[grp] * 0.25,
                   color=GROUP_COLORS[grp], s=size, alpha=0.8,
                   edgecolors=edge, linewidths=0.6,
                   label=f"Group {grp}" if row["taxon"] == plot_taxa[0] else "")

ax.axvline(0, color="black", linewidth=0.6)
ax.set_yticks(list(y_pos.values()))
ax.set_yticklabels(list(y_pos.keys()), fontsize=7)
ax.set_xlabel("log₂ Fold-Change (T30/T0)", fontsize=9)
ax.set_title("Differential Genera — Dot Plot\n(bubble size = −log₁₀q)", fontsize=10, fontweight="bold")
patches = [mpatches.Patch(color=GROUP_COLORS[g], label=f"Group {g} ({GROUP_LABELS[g]})") for g in GROUPS]
ax.legend(handles=patches, fontsize=8, loc="lower right")
plt.tight_layout()
fig.savefig(os.path.join(OUT_FIGS, "fig4d_dotplot_da_genus.png"), dpi=150, bbox_inches="tight")
plt.close()

# Fig 4e: Box plots for top significant genera
top_taxa_plot = within_genus.groupby("taxon")["q_value"].min().nsmallest(9).index.tolist()
ab_m = ab_genus.join(meta[["participant_id", "group", "timepoint"]])

n = len(top_taxa_plot)
ncols = 3
nrows = (n + ncols - 1) // ncols
fig, axes = plt.subplots(nrows, ncols, figsize=(14, 4 * nrows))
axes = axes.flatten()

for ti, taxon in enumerate(top_taxa_plot):
    ax = axes[ti]
    x_pos = 0
    xticks, xlabels = [], []
    for grp in GROUPS:
        sub = ab_m[ab_m["group"] == grp]
        t0_vals = sub[sub["timepoint"] == "T0"][taxon].values
        t30_vals = sub[sub["timepoint"] == "T30"][taxon].values
        bp = ax.boxplot([t0_vals, t30_vals], positions=[x_pos, x_pos+1],
                        widths=0.6, patch_artist=True,
                        medianprops=dict(color="black", linewidth=1.5),
                        flierprops=dict(marker="o", markersize=3, alpha=0.5))
        for patch, alpha_v in zip(bp["boxes"], [0.9, 0.5]):
            patch.set_facecolor(GROUP_COLORS[grp])
            patch.set_alpha(alpha_v)
        jitter = 0.1
        ax.scatter(np.random.uniform(x_pos-jitter, x_pos+jitter, len(t0_vals)), t0_vals,
                   color=GROUP_COLORS[grp], s=12, alpha=0.6, zorder=3)
        ax.scatter(np.random.uniform(x_pos+1-jitter, x_pos+1+jitter, len(t30_vals)), t30_vals,
                   color=GROUP_COLORS[grp], s=12, alpha=0.4, zorder=3)
        xticks += [x_pos, x_pos+1]
        xlabels += ["T0", "T30"]
        x_pos += 3

    ax.set_xticks(xticks)
    ax.set_xticklabels(xlabels, fontsize=7)
    ax.set_title(taxon, fontsize=8, fontweight="bold", style="italic")
    ax.set_ylabel("Relative abundance (%)", fontsize=7)
    # Add group labels
    for gi, grp in enumerate(GROUPS):
        ax.text(gi * 3 + 0.5, ax.get_ylim()[0] - (ax.get_ylim()[1]-ax.get_ylim()[0])*0.12,
                f"Grp {grp}", ha="center", fontsize=6.5, color=GROUP_COLORS[grp],
                transform=ax.get_xaxis_transform())

for ti in range(n, len(axes)):
    axes[ti].set_visible(False)

fig.suptitle("Key Differential Genera — Relative Abundance by Group & Timepoint",
             fontsize=11, fontweight="bold")
plt.tight_layout()
fig.savefig(os.path.join(OUT_FIGS, "fig4e_boxplot_keygenera.png"), dpi=150, bbox_inches="tight")
plt.close()

print("✓ Module 4 complete.")
