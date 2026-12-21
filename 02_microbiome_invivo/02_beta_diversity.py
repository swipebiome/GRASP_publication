"""
Module 2 — Beta Diversity
Bray-Curtis, Jaccard, Aitchison distances. PCoA, UMAP. PERMANOVA, ANOSIM.
"""

import os
import numpy as np
import pandas as pd
from scipy import stats
from scipy.spatial.distance import braycurtis, jaccard, cdist, squareform
from scipy.spatial import distance as spdist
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
TP_MARKERS = {"T0": "o", "T30": "s"}
GROUPS = ["A", "B", "C"]

meta = pd.read_csv(os.path.join(OUT_TABLES, "metadata_clean.csv"), index_col="sample_id")
pct = pd.read_csv(os.path.join(OUT_TABLES, "abundance_genus.csv"), index_col="sample_id")
pct = pct.loc[meta.index]

# ── CLR transform for Aitchison distance ─────────────────────────────────────
def clr_transform(df, pseudocount=0.001):
    X = df.values + pseudocount
    log_X = np.log(X)
    gm = log_X.mean(axis=1, keepdims=True)
    return pd.DataFrame(log_X - gm, index=df.index, columns=df.columns)

clr = clr_transform(pct)

# ── Compute pairwise distance matrices ────────────────────────────────────────
print("Computing distance matrices...")

def pairwise_dist(df, metric):
    arr = df.values
    n = arr.shape[0]
    D = np.zeros((n, n))
    for i in range(n):
        for j in range(i+1, n):
            if metric == "braycurtis":
                d = braycurtis(arr[i], arr[j])
            elif metric == "jaccard":
                a, b = arr[i] > 0, arr[j] > 0
                union = np.logical_or(a, b).sum()
                d = 0.0 if union == 0 else 1 - np.logical_and(a, b).sum() / union
            else:
                d = np.sqrt(np.sum((arr[i] - arr[j])**2))
            D[i, j] = D[j, i] = d
    return pd.DataFrame(D, index=df.index, columns=df.index)

D_bc = pairwise_dist(pct, "braycurtis")
D_jac = pairwise_dist(pct, "jaccard")
D_ait = pairwise_dist(clr, "euclidean")  # Aitchison = Euclidean on CLR
print("  Bray-Curtis, Jaccard, Aitchison matrices computed.")

# ── PCoA ─────────────────────────────────────────────────────────────────────
def pcoa(D):
    n = D.shape[0]
    D2 = D.values ** 2
    H = np.eye(n) - np.ones((n, n)) / n
    B = -0.5 * H @ D2 @ H
    eigvals, eigvecs = np.linalg.eigh(B)
    idx = np.argsort(eigvals)[::-1]
    eigvals, eigvecs = eigvals[idx], eigvecs[:, idx]
    pos_mask = eigvals > 0
    coords = eigvecs[:, pos_mask] * np.sqrt(eigvals[pos_mask])
    var_exp = eigvals[pos_mask] / eigvals[pos_mask].sum()
    return pd.DataFrame(coords[:, :3], index=D.index, columns=["PC1", "PC2", "PC3"]), var_exp

print("Running PCoA...")
pcoa_bc, var_bc = pcoa(D_bc)
pcoa_jac, var_jac = pcoa(D_jac)
pcoa_ait, var_ait = pcoa(D_ait)

# ── PERMANOVA (adonis) ────────────────────────────────────────────────────────
def permanova(D_mat, labels, n_perm=999):
    """One-way PERMANOVA."""
    D = D_mat.values
    n = len(labels)
    unique_groups = np.unique(labels)
    k = len(unique_groups)

    def pseudo_F(D, labels):
        # Anderson (2001) PERMANOVA: SS = sum(d²_ij) / N (upper triangle)
        iu = np.triu_indices(n, k=1)
        SS_total = (D[iu] ** 2).sum() / n
        SS_within = 0.0
        for g in unique_groups:
            idx = np.where(labels == g)[0]
            ng = len(idx)
            if ng < 2:
                continue
            D_g = D[np.ix_(idx, idx)]
            iu_g = np.triu_indices(ng, k=1)
            SS_within += (D_g[iu_g] ** 2).sum() / ng
        SS_between = SS_total - SS_within
        if SS_within <= 0:
            return np.nan
        F = (SS_between / (k - 1)) / (SS_within / (n - k))
        return F

    obs_F = pseudo_F(D, labels)
    perm_F = []
    rng = np.random.default_rng(42)
    for _ in range(n_perm):
        perm_labels = rng.permutation(labels)
        perm_F.append(pseudo_F(D, perm_labels))

    perm_F_arr = np.array([f for f in perm_F if not np.isnan(f)])
    p = (np.sum(perm_F_arr >= obs_F) + 1) / (len(perm_F_arr) + 1)
    # R² = SS_between / SS_total = F*(k-1) / (F*(k-1) + n-k)
    r2 = (obs_F * (k-1)) / (obs_F * (k-1) + n - k) if not np.isnan(obs_F) else np.nan
    return {"F": obs_F, "R2": r2, "p_value": p, "n_perm": n_perm}

print("Running PERMANOVA...")
perm_rows = []
for label_col, label_name in [("group", "Group"), ("timepoint", "Timepoint")]:
    lbl = meta[label_col].values
    for dist_name, D_mat in [("Bray-Curtis", D_bc), ("Jaccard", D_jac), ("Aitchison", D_ait)]:
        res = permanova(D_mat, lbl)
        perm_rows.append({"factor": label_name, "distance": dist_name, **res})

# Group within each timepoint
for tp in ["T0", "T30"]:
    idx = meta[meta["timepoint"] == tp].index
    lbl = meta.loc[idx, "group"].values
    for dist_name, D_full in [("Bray-Curtis", D_bc), ("Jaccard", D_jac), ("Aitchison", D_ait)]:
        D_sub = D_full.loc[idx, idx]
        res = permanova(D_sub, lbl)
        perm_rows.append({"factor": f"Group_at_{tp}", "distance": dist_name, **res})

permanova_df = pd.DataFrame(perm_rows)
permanova_df.to_csv(os.path.join(OUT_TABLES, "beta_permanova_results.csv"), index=False)
print(f"  PERMANOVA results: {len(permanova_df)} rows.")

# ── ANOSIM ───────────────────────────────────────────────────────────────────
def anosim(D_mat, labels, n_perm=999):
    D = D_mat.values
    n = len(labels)
    ranks = stats.rankdata(D[np.triu_indices(n, k=1)])
    pairs = list(zip(*np.triu_indices(n, k=1)))
    within, between = [], []
    for (i, j), r in zip(pairs, ranks):
        if labels[i] == labels[j]:
            within.append(r)
        else:
            between.append(r)
    if not within or not between:
        return {"R": np.nan, "p_value": np.nan}
    R_obs = (np.mean(between) - np.mean(within)) / (n * (n-1) / 4)
    rng = np.random.default_rng(42)
    perm_R = []
    for _ in range(n_perm):
        perm_labels = rng.permutation(labels)
        w, b = [], []
        for (i, j), r in zip(pairs, ranks):
            if perm_labels[i] == perm_labels[j]:
                w.append(r)
            else:
                b.append(r)
        perm_R.append((np.mean(b) - np.mean(w)) / (n * (n-1) / 4))
    p = (np.sum(np.array(perm_R) >= R_obs) + 1) / (n_perm + 1)
    return {"R": R_obs, "p_value": p}

print("Running ANOSIM...")
anosim_rows = []
for tp in ["T0", "T30", "all"]:
    if tp == "all":
        idx = meta.index
    else:
        idx = meta[meta["timepoint"] == tp].index
    lbl = meta.loc[idx, "group"].values
    for dist_name, D_full in [("Bray-Curtis", D_bc), ("Jaccard", D_jac)]:
        D_sub = D_full.loc[idx, idx]
        res = anosim(D_sub, lbl)
        anosim_rows.append({"timepoint": tp, "distance": dist_name, **res})

anosim_df = pd.DataFrame(anosim_rows)
anosim_df.to_csv(os.path.join(OUT_TABLES, "beta_anosim_results.csv"), index=False)
print(f"  ANOSIM results: {len(anosim_df)} rows.")

# ── UMAP ─────────────────────────────────────────────────────────────────────
try:
    from umap import UMAP
    print("Running UMAP...")
    reducer = UMAP(n_components=2, metric="precomputed", random_state=42, n_jobs=1)
    umap_coords = reducer.fit_transform(D_bc.values)
    umap_df = pd.DataFrame(umap_coords, index=meta.index, columns=["UMAP1", "UMAP2"])
    umap_ok = True
except Exception as e:
    print(f"  UMAP skipped: {e}")
    umap_ok = False

# ── Figures ───────────────────────────────────────────────────────────────────
print("Generating figures...")

def pcoa_scatter(ax, coords, meta_df, var_exp, color_by="group", marker_by="timepoint",
                 title=""):
    for grp in GROUPS:
        for tp in ["T0", "T30"]:
            mask = (meta_df["group"] == grp) & (meta_df["timepoint"] == tp)
            idx = meta_df[mask].index
            c = coords.loc[idx]
            ax.scatter(c["PC1"], c["PC2"],
                       color=GROUP_COLORS[grp],
                       marker=TP_MARKERS[tp],
                       alpha=0.85, s=55, edgecolors="white", linewidths=0.3,
                       label=f"{GROUP_LABELS[grp]} {tp}")
    ax.set_xlabel(f"PC1 ({var_exp[0]*100:.1f}%)", fontsize=8)
    ax.set_ylabel(f"PC2 ({var_exp[1]*100:.1f}%)", fontsize=8)
    ax.set_title(title, fontsize=9)
    ax.axhline(0, color="grey", linewidth=0.3)
    ax.axvline(0, color="grey", linewidth=0.3)

# Fig 2a — PCoA Bray-Curtis coloured by group + timepoint shape
fig, ax = plt.subplots(figsize=(7, 6))
pcoa_scatter(ax, pcoa_bc, meta, var_bc, title="PCoA — Bray-Curtis")
patches = [mpatches.Patch(color=GROUP_COLORS[g], label=f"Group {g} ({GROUP_LABELS[g]})")
           for g in GROUPS]
lines = [plt.Line2D([0], [0], marker=m, color="grey", linestyle="None",
                    markersize=7, label=tp)
         for tp, m in TP_MARKERS.items()]
ax.legend(handles=patches + lines, fontsize=7, loc="best")
plt.tight_layout()
fig.savefig(os.path.join(OUT_FIGS, "fig2a_pcoa_bray_group.png"), dpi=150)
plt.close()

# Fig 2b — PCoA Bray-Curtis faceted by group
fig, axes = plt.subplots(1, 3, figsize=(13, 5))
for gi, grp in enumerate(GROUPS):
    ax = axes[gi]
    for other_grp in GROUPS:
        for tp in ["T0", "T30"]:
            mask = (meta["group"] == other_grp) & (meta["timepoint"] == tp)
            idx = meta[mask].index
            c = pcoa_bc.loc[idx]
            color = GROUP_COLORS[other_grp]
            alpha = 0.15 if other_grp != grp else 0.9
            size = 20 if other_grp != grp else 60
            ax.scatter(c["PC1"], c["PC2"], color=color, marker=TP_MARKERS[tp],
                       alpha=alpha, s=size, edgecolors="white" if other_grp == grp else "none",
                       linewidths=0.4)
    ax.set_title(f"Group {grp} ({GROUP_LABELS[grp]})", fontsize=10, fontweight="bold")
    ax.set_xlabel(f"PC1 ({var_bc[0]*100:.1f}%)", fontsize=8)
    ax.set_ylabel(f"PC2 ({var_bc[1]*100:.1f}%)" if gi == 0 else "", fontsize=8)
    ax.axhline(0, color="grey", linewidth=0.3)
    ax.axvline(0, color="grey", linewidth=0.3)
    lines = [plt.Line2D([0], [0], marker=m, color=GROUP_COLORS[grp],
                        linestyle="None", markersize=7, label=tp)
             for tp, m in TP_MARKERS.items()]
    ax.legend(handles=lines, fontsize=8)
fig.suptitle("PCoA (Bray-Curtis) — Individual Group Trajectories", fontsize=12, fontweight="bold")
plt.tight_layout()
fig.savefig(os.path.join(OUT_FIGS, "fig2b_pcoa_bray_timepoint.png"), dpi=150)
plt.close()

# Fig 2c — PCoA Aitchison
fig, ax = plt.subplots(figsize=(7, 6))
pcoa_scatter(ax, pcoa_ait, meta, var_ait, title="PCoA — Aitchison (CLR)")
patches = [mpatches.Patch(color=GROUP_COLORS[g], label=f"Group {g} ({GROUP_LABELS[g]})")
           for g in GROUPS]
lines = [plt.Line2D([0], [0], marker=m, color="grey", linestyle="None",
                    markersize=7, label=tp)
         for tp, m in TP_MARKERS.items()]
ax.legend(handles=patches + lines, fontsize=7)
plt.tight_layout()
fig.savefig(os.path.join(OUT_FIGS, "fig2c_pcoa_aitchison.png"), dpi=150)
plt.close()

# Fig 2d — UMAP
if umap_ok:
    fig, ax = plt.subplots(figsize=(7, 6))
    for grp in GROUPS:
        for tp in ["T0", "T30"]:
            mask = (meta["group"] == grp) & (meta["timepoint"] == tp)
            idx = meta[mask].index
            c = umap_df.loc[idx]
            ax.scatter(c["UMAP1"], c["UMAP2"], color=GROUP_COLORS[grp],
                       marker=TP_MARKERS[tp], alpha=0.85, s=55,
                       edgecolors="white", linewidths=0.3)
    ax.set_xlabel("UMAP1", fontsize=8)
    ax.set_ylabel("UMAP2", fontsize=8)
    ax.set_title("UMAP — Bray-Curtis distance", fontsize=10)
    patches = [mpatches.Patch(color=GROUP_COLORS[g], label=f"Group {g} ({GROUP_LABELS[g]})")
               for g in GROUPS]
    lines = [plt.Line2D([0], [0], marker=m, color="grey", linestyle="None",
                        markersize=7, label=tp)
             for tp, m in TP_MARKERS.items()]
    ax.legend(handles=patches + lines, fontsize=7)
    plt.tight_layout()
    fig.savefig(os.path.join(OUT_FIGS, "fig2d_umap_group.png"), dpi=150)
    plt.close()

# Fig 2e — Within-person vs between-person distance boxplot
print("  Computing within- vs between-person distances...")
dist_rows = []
for grp in GROUPS:
    sub_meta = meta[meta["group"] == grp]
    participants = sub_meta["participant_id"].unique()
    for pid in participants:
        pidx = sub_meta[sub_meta["participant_id"] == pid].index
        if len(pidx) == 2:
            d = D_bc.loc[pidx[0], pidx[1]]
            dist_rows.append({"group": grp, "type": "within_person", "distance": d})
    # Between-person at same timepoint
    for tp in ["T0", "T30"]:
        tp_idx = sub_meta[sub_meta["timepoint"] == tp].index
        for i in range(len(tp_idx)):
            for j in range(i+1, len(tp_idx)):
                d = D_bc.loc[tp_idx[i], tp_idx[j]]
                dist_rows.append({"group": grp, "type": f"between_{tp}", "distance": d})

dist_df = pd.DataFrame(dist_rows)
dist_df.to_csv(os.path.join(OUT_TABLES, "beta_within_between_distances.csv"), index=False)

fig, axes = plt.subplots(1, 3, figsize=(13, 5), sharey=True)
dist_types = ["within_person", "between_T0", "between_T30"]
type_labels = ["Within-person\n(T0→T30)", "Between-person\n(at T0)", "Between-person\n(at T30)"]
for gi, grp in enumerate(GROUPS):
    ax = axes[gi]
    grp_data = dist_df[dist_df["group"] == grp]
    vals = [grp_data[grp_data["type"] == t]["distance"].values for t in dist_types]
    bp = ax.boxplot(vals, positions=range(3), widths=0.5, patch_artist=True,
                    medianprops=dict(color="black", linewidth=1.5))
    for patch, dt in zip(bp["boxes"], dist_types):
        alpha = 0.9 if dt == "within_person" else 0.5
        patch.set_facecolor(GROUP_COLORS[grp])
        patch.set_alpha(alpha)
    ax.set_xticks(range(3))
    ax.set_xticklabels(type_labels, fontsize=7)
    ax.set_title(f"Group {grp} ({GROUP_LABELS[grp]})", fontsize=10, fontweight="bold")
    if gi == 0:
        ax.set_ylabel("Bray-Curtis distance", fontsize=9)

fig.suptitle("Within- vs Between-Person Beta Diversity", fontsize=12, fontweight="bold")
plt.tight_layout()
fig.savefig(os.path.join(OUT_FIGS, "fig2e_distance_boxplot.png"), dpi=150)
plt.close()

print("✓ Module 2 complete.")
