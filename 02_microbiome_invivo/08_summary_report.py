"""
Module 8 — Summary Report
Consolidates all significant results. Generates master results CSV and
a publication-ready multi-panel figure.
"""

import os
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.gridspec as gridspec
from matplotlib.colors import LinearSegmentedColormap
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

# ── Load all result tables ─────────────────────────────────────────────────────
alpha = pd.read_csv(os.path.join(OUT_TABLES, "alpha_diversity_all.csv"), index_col="sample_id")
alpha_stats = pd.read_csv(os.path.join(OUT_TABLES, "alpha_diversity_stats.csv"))
permanova = pd.read_csv(os.path.join(OUT_TABLES, "beta_permanova_results.csv"))
da_summary = pd.read_csv(os.path.join(OUT_TABLES, "da_summary_significant.csv")) if os.path.exists(
    os.path.join(OUT_TABLES, "da_summary_significant.csv")) else pd.DataFrame()

# Load within-group DA for all groups
da_within_dfs = []
for grp in GROUPS:
    path = os.path.join(OUT_TABLES, f"da_group{grp}_t0_vs_t30.csv")
    if os.path.exists(path):
        df = pd.read_csv(path)
        da_within_dfs.append(df)
da_within = pd.concat(da_within_dfs, ignore_index=True) if da_within_dfs else pd.DataFrame()

pct = pd.read_csv(os.path.join(OUT_TABLES, "abundance_genus.csv"), index_col="sample_id")
pct = pct.loc[meta.index]
pct_phylum = pd.read_csv(os.path.join(OUT_TABLES, "abundance_phylum.csv"), index_col="sample_id")
pct_phylum = pct_phylum.loc[meta.index]

# ── Master results summary ─────────────────────────────────────────────────────
print("Building master results summary...")
summary_rows = []

# Alpha diversity highlights
for _, row in alpha_stats.iterrows():
    if row["p_value"] < 0.10:
        summary_rows.append({
            "module": "Alpha diversity",
            "analysis": row["comparison"],
            "test": row["test"],
            "metric": row["metric"],
            "taxon": "",
            "statistic": round(row["statistic"], 3),
            "p_value": round(row["p_value"], 4),
            "q_value": np.nan,
            "effect_size": round(row["effect_size"], 3),
            "direction": ""
        })

# PERMANOVA highlights
for _, row in permanova.iterrows():
    if row["p_value"] < 0.10:
        summary_rows.append({
            "module": "Beta diversity",
            "analysis": f"PERMANOVA_{row['factor']}_{row['distance']}",
            "test": "PERMANOVA",
            "metric": row["distance"],
            "taxon": "",
            "statistic": round(row["F"], 3),
            "p_value": round(row["p_value"], 4),
            "q_value": np.nan,
            "effect_size": round(row["R2"], 3),
            "direction": ""
        })

# DA highlights
if not da_within.empty and "q_value" in da_within.columns:
    sig_da = da_within[da_within["q_value"] < FDR_THRESH] if not da_within.empty else da_within
    for _, row in sig_da.iterrows():
        summary_rows.append({
            "module": "Differential abundance",
            "analysis": f"within_Group{row.get('group','?')}_T0vsT30",
            "test": "Wilcoxon_paired",
            "metric": "genus",
            "taxon": row["taxon"],
            "statistic": round(row["wilcoxon_stat"], 3),
            "p_value": round(row["p_value"], 4),
            "q_value": round(row["q_value"], 4),
            "effect_size": round(row["effect_size_rbc"], 3),
            "direction": "up" if row["log2FC"] > 0 else "down"
        })

summary_df = pd.DataFrame(summary_rows)
summary_df.to_csv(os.path.join(OUT_TABLES, "GRASP_full_results_summary.csv"), index=False)
print(f"  Total notable findings: {len(summary_df)}")

# ── Multi-panel figure ─────────────────────────────────────────────────────────
print("Building multi-panel figure...")

fig = plt.figure(figsize=(18, 20))
gs = gridspec.GridSpec(4, 3, figure=fig, hspace=0.45, wspace=0.38)

# ── Panel A: Alpha diversity (Shannon) T0 vs T30 per group ───────────────────
ax_a = fig.add_subplot(gs[0, :])
metric = "shannon"
x_offset = 0
group_centers = {}
jitter = 0.12
for gi, grp in enumerate(GROUPS):
    sub = alpha[alpha["group"] == grp]
    t0_vals = sub[sub["timepoint"] == "T0"][metric].values
    t30_vals = sub[sub["timepoint"] == "T30"][metric].values
    for xi, (tp, vals, alpha_val) in enumerate(
            [("T0", t0_vals, 0.9), ("T30", t30_vals, 0.55)]):
        xpos = x_offset + xi
        bp = ax_a.boxplot([vals], positions=[xpos], widths=0.55, patch_artist=True,
                          medianprops=dict(color="black", linewidth=1.5),
                          whiskerprops=dict(linewidth=1), capprops=dict(linewidth=1),
                          flierprops=dict(marker="o", markersize=3, alpha=0.4))
        bp["boxes"][0].set_facecolor(GROUP_COLORS[grp])
        bp["boxes"][0].set_alpha(alpha_val)
        ax_a.scatter(np.random.uniform(xpos-jitter, xpos+jitter, len(vals)), vals,
                     color=GROUP_COLORS[grp], alpha=0.6, s=18, zorder=3)
    # Paired lines
    t0_df = sub[sub["timepoint"] == "T0"].set_index("participant_id")[metric]
    t30_df = sub[sub["timepoint"] == "T30"].set_index("participant_id")[metric]
    shared = t0_df.index.intersection(t30_df.index)
    for pid in shared:
        ax_a.plot([x_offset, x_offset+1], [t0_df[pid], t30_df[pid]],
                  color=GROUP_COLORS[grp], alpha=0.15, linewidth=0.8)
    group_centers[grp] = x_offset + 0.5
    x_offset += 3.5

ax_a.set_xticks([c - 0.5 for c in group_centers.values()] +
                 [c + 0.5 for c in group_centers.values()])
ax_a.set_xticklabels(["T0", "T30"] * 3, fontsize=8)
for grp, cx in group_centers.items():
    ax_a.text(cx, ax_a.get_ylim()[0] - 0.08 * (ax_a.get_ylim()[1]-ax_a.get_ylim()[0]),
              f"Group {grp}\n({GROUP_LABELS[grp]})", ha="center", fontsize=8,
              color=GROUP_COLORS[grp], fontweight="bold")
ax_a.set_ylabel("Shannon Entropy", fontsize=9)
ax_a.set_title("A. Alpha Diversity (Shannon) — Baseline vs Day 30", fontsize=10, fontweight="bold", loc="left")

# ── Panel B: PCoA Bray-Curtis ─────────────────────────────────────────────────
# Recompute PCoA inline from saved abundance
from scipy.spatial.distance import braycurtis as bc_dist

def fast_pcoa(pct_df):
    n = pct_df.shape[0]
    arr = pct_df.values
    D = np.zeros((n, n))
    for i in range(n):
        for j in range(i+1, n):
            D[i, j] = D[j, i] = bc_dist(arr[i], arr[j])
    D2 = D**2
    H = np.eye(n) - np.ones((n, n))/n
    B = -0.5 * H @ D2 @ H
    eigvals, eigvecs = np.linalg.eigh(B)
    idx = np.argsort(eigvals)[::-1]
    eigvals, eigvecs = eigvals[idx], eigvecs[:, idx]
    pos = eigvals > 0
    coords = eigvecs[:, pos] * np.sqrt(eigvals[pos])
    var = eigvals[pos] / eigvals[pos].sum()
    return pd.DataFrame(coords[:, :2], index=pct_df.index, columns=["PC1","PC2"]), var

ax_b = fig.add_subplot(gs[1, :2])
coords, var_exp = fast_pcoa(pct)
TP_MARKERS = {"T0": "o", "T30": "s"}
for grp in GROUPS:
    for tp, marker in TP_MARKERS.items():
        mask = (meta["group"] == grp) & (meta["timepoint"] == tp)
        idx = meta[mask].index
        c = coords.loc[idx]
        ax_b.scatter(c["PC1"], c["PC2"], color=GROUP_COLORS[grp], marker=marker,
                     alpha=0.85, s=55, edgecolors="white", linewidths=0.3)
ax_b.set_xlabel(f"PC1 ({var_exp[0]*100:.1f}%)", fontsize=8)
ax_b.set_ylabel(f"PC2 ({var_exp[1]*100:.1f}%)", fontsize=8)
ax_b.set_title("B. Beta Diversity — PCoA (Bray-Curtis)", fontsize=10, fontweight="bold", loc="left")
ax_b.axhline(0, color="grey", linewidth=0.3)
ax_b.axvline(0, color="grey", linewidth=0.3)
patches = [mpatches.Patch(color=GROUP_COLORS[g], label=f"Grp {g} ({GROUP_LABELS[g]})")
           for g in GROUPS]
t_lines = [plt.Line2D([0],[0], marker=m, color="grey", linestyle="None",
                       markersize=7, label=tp)
           for tp, m in TP_MARKERS.items()]
ax_b.legend(handles=patches+t_lines, fontsize=6.5, loc="best")

# ── Panel C: PERMANOVA summary ────────────────────────────────────────────────
ax_c = fig.add_subplot(gs[1, 2])
perm_sub = permanova[permanova["distance"] == "Bray-Curtis"][["factor","R2","p_value"]].copy()
perm_sub = perm_sub.sort_values("R2", ascending=True)
colors_p = ["#E57373" if p < 0.05 else "#90A4AE" for p in perm_sub["p_value"]]
ax_c.barh(range(len(perm_sub)), perm_sub["R2"].values, color=colors_p, alpha=0.85)
ax_c.set_yticks(range(len(perm_sub)))
ax_c.set_yticklabels(perm_sub["factor"].values, fontsize=7)
ax_c.set_xlabel("R² (PERMANOVA)", fontsize=8)
ax_c.set_title("C. PERMANOVA\n(Bray-Curtis)", fontsize=10, fontweight="bold", loc="left")
patches_p = [mpatches.Patch(color="#E57373", label="p<0.05"),
             mpatches.Patch(color="#90A4AE", label="p≥0.05")]
ax_c.legend(handles=patches_p, fontsize=7)

# ── Panel D: Phylum-level stacked bars ───────────────────────────────────────
ax_d = fig.add_subplot(gs[2, :])
pct_phy_m = pct_phylum.join(meta[["group", "timepoint"]])
top_phy = pct_phylum.mean().nlargest(8).index.tolist()
other_phy = [c for c in pct_phylum.columns if c not in top_phy]
TAXA_PALETTE = ["#E41A1C","#377EB8","#4DAF4A","#984EA3","#FF7F00","#A65628","#F781BF","#999999","#66C2A5"]

x_pos = 0
xtick_pos, xtick_lbl = [], []
grp_centers = {}
for grp in GROUPS:
    gs_start = x_pos
    for tp in ["T0", "T30"]:
        row = pct_phy_m[(pct_phy_m["group"]==grp) & (pct_phy_m["timepoint"]==tp)][top_phy].mean()
        if row.isna().all():
            x_pos += 1
            continue
        other_val = pct_phy_m[(pct_phy_m["group"]==grp) & (pct_phy_m["timepoint"]==tp)][other_phy].mean().sum()
        bottom = 0
        for pi, phy in enumerate(top_phy):
            val = row[phy]
            ax_d.bar(x_pos, val, 0.7, bottom=bottom, color=TAXA_PALETTE[pi], edgecolor="white", linewidth=0.3)
            bottom += val
        ax_d.bar(x_pos, other_val, 0.7, bottom=bottom, color=TAXA_PALETTE[-1], edgecolor="white", linewidth=0.3)
        xtick_pos.append(x_pos)
        xtick_lbl.append(tp)
        x_pos += 1
    grp_centers[grp] = (gs_start + x_pos - 1) / 2
    x_pos += 0.8

ax_d.set_xticks(xtick_pos)
ax_d.set_xticklabels(xtick_lbl, fontsize=7)
for grp, cx in grp_centers.items():
    ax_d.text(cx, -12, f"Group {grp}\n({GROUP_LABELS[grp]})",
              ha="center", va="top", fontsize=7.5, fontweight="bold",
              color=GROUP_COLORS[grp], transform=ax_d.get_xaxis_transform())
ax_d.set_ylabel("Relative abundance (%)", fontsize=9)
ax_d.set_ylim(0, 108)
ax_d.set_title("D. Phylum Composition — Baseline vs Day 30", fontsize=10, fontweight="bold", loc="left")
phy_patches = [mpatches.Patch(color=TAXA_PALETTE[i], label=p)
               for i, p in enumerate(top_phy + ["Other"])]
ax_d.legend(handles=phy_patches, fontsize=6, bbox_to_anchor=(1.01,1), loc="upper left")

# ── Panel E: Δ Shannon by group ──────────────────────────────────────────────
ax_e = fig.add_subplot(gs[3, 0])
delta_vals = []
for grp in GROUPS:
    sub = alpha[alpha["group"] == grp]
    t0 = sub[sub["timepoint"] == "T0"].set_index("participant_id")["shannon"]
    t30 = sub[sub["timepoint"] == "T30"].set_index("participant_id")["shannon"]
    shared = t0.index.intersection(t30.index)
    delta_vals.append((t30.loc[shared] - t0.loc[shared]).values)
bp = ax_e.boxplot(delta_vals, positions=[0,1,2], widths=0.55, patch_artist=True,
                  medianprops=dict(color="black", linewidth=1.5))
for patch, grp in zip(bp["boxes"], GROUPS):
    patch.set_facecolor(GROUP_COLORS[grp])
    patch.set_alpha(0.85)
for xi, (grp, v) in enumerate(zip(GROUPS, delta_vals)):
    ax_e.scatter(np.random.uniform(xi-0.12, xi+0.12, len(v)), v,
                 color=GROUP_COLORS[grp], alpha=0.7, s=18, zorder=3)
ax_e.axhline(0, color="black", linestyle="--", linewidth=0.8)
ax_e.set_xticks([0,1,2])
ax_e.set_xticklabels([f"Grp {g}\n({GROUP_LABELS[g]})" for g in GROUPS], fontsize=7)
ax_e.set_ylabel("Δ Shannon (Day30 − Baseline)", fontsize=8)
ax_e.set_title("E. Change in Shannon\nDiversity", fontsize=10, fontweight="bold", loc="left")

# ── Panel F: Top genera by mean Δ abundance (Group A vs B) ───────────────────
ax_f = fig.add_subplot(gs[3, 1:])
pct_m = pct.join(meta[["participant_id", "group", "timepoint"]])
delta_rows_f = []
for grp in GROUPS:
    sub = pct_m[pct_m["group"] == grp]
    t0 = sub[sub["timepoint"] == "T0"].set_index("participant_id").drop(columns=["group","timepoint"])
    t30 = sub[sub["timepoint"] == "T30"].set_index("participant_id").drop(columns=["group","timepoint"])
    shared = t0.index.intersection(t30.index)
    delta_mean = (t30.loc[shared] - t0.loc[shared]).mean()
    delta_mean.name = grp
    delta_rows_f.append(delta_mean)
delta_all = pd.concat(delta_rows_f, axis=1)

# Top 15 genera by max absolute Δ across any group
top_genera = delta_all.abs().max(axis=1).nlargest(15).index.tolist()
delta_plot = delta_all.loc[top_genera]

cmap_rw = LinearSegmentedColormap.from_list("rw_b",
    ["#053061","#2166AC","#F7F7F7","#D6604D","#67001F"])
vabs = delta_plot.abs().values.max()
im = ax_f.imshow(delta_plot.values, aspect="auto", cmap=cmap_rw, vmin=-vabs, vmax=vabs)
ax_f.set_yticks(range(15))
ax_f.set_yticklabels(top_genera, fontsize=6.5, style="italic")
ax_f.set_xticks(range(3))
ax_f.set_xticklabels([f"Grp {g}\n({GROUP_LABELS[g]})" for g in GROUPS], fontsize=8)
ax_f.set_title("F. Mean Δ Genus Abundance\n(Day30 − Baseline)", fontsize=10, fontweight="bold", loc="left")
plt.colorbar(im, ax=ax_f, shrink=0.7, label="Δ (%)")

fig.suptitle("GRASP Trial — Microbiome Analysis Summary", fontsize=14, fontweight="bold", y=1.01)
fig.savefig(os.path.join(OUT_FIGS, "fig_main_panel.png"), dpi=150, bbox_inches="tight")
plt.close()
print("  Multi-panel figure saved.")

# ── Print text summary ─────────────────────────────────────────────────────────
print("\n" + "="*60)
print("GRASP TRIAL — MICROBIOME ANALYSIS SUMMARY")
print("="*60)
print(f"\nParticipants included: {meta['participant_id'].nunique()}")
for grp in GROUPS:
    n = meta[meta["group"]==grp]["participant_id"].nunique()
    print(f"  Group {grp} ({GROUP_LABELS[grp]}): {n} participants")

print(f"\nAlpha diversity (notable findings, p<0.10):")
notable_alpha = alpha_stats[alpha_stats["p_value"] < 0.10]
if notable_alpha.empty:
    print("  No significant differences detected.")
else:
    for _, row in notable_alpha.iterrows():
        print(f"  {row['comparison']} | {row['metric']} | p={row['p_value']:.3f} | effect={row['effect_size']:.3f}")

print(f"\nBeta diversity PERMANOVA (p<0.10):")
perm_sig = permanova[permanova["p_value"] < 0.10]
if perm_sig.empty:
    print("  No significant differences detected.")
else:
    for _, row in perm_sig.iterrows():
        print(f"  {row['factor']} | {row['distance']} | F={row['F']:.2f} | R²={row['R2']:.3f} | p={row['p_value']:.3f}")

print(f"\nDifferential abundance (FDR<{FDR_THRESH}):")
if da_within.empty or "q_value" not in da_within.columns:
    print("  No significant taxa detected.")
else:
    sig = da_within[da_within["q_value"] < FDR_THRESH]
    if sig.empty:
        print("  No significant taxa detected at current sample sizes.")
        print("  (Note: top trending taxa reported in fig4abc_volcano_groups.png)")
    else:
        for _, row in sig.iterrows():
            print(f"  Group {row['group']} | {row['taxon']} | log2FC={row['log2FC']:.2f} | q={row['q_value']:.3f}")

print("\n✓ Module 8 complete.")
print(f"\nAll outputs saved in:\n  Tables: {OUT_TABLES}\n  Figures: {OUT_FIGS}")
