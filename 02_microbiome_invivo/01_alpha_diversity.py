"""
Module 1 — Alpha Diversity
Computes Shannon, Simpson, Chao1, Observed, Pielou's evenness from genus counts.
Tests: within-group paired Wilcoxon (T0→T30), between-group Kruskal-Wallis + Dunn on T30 and Δ.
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
from matplotlib.lines import Line2D
import warnings
warnings.filterwarnings("ignore")

BASE = os.path.dirname(os.path.abspath(__file__))
OUT_TABLES = os.path.join(BASE, "tables")
OUT_FIGS = os.path.join(BASE, "figures")

GROUP_COLORS = {"A": "#2196F3", "B": "#9E9E9E", "C": "#FF5722"}
GROUP_LABELS = {"A": "LOAM 10g", "B": "Placebo", "C": "LOAM 20g"}

# ── Load data ─────────────────────────────────────────────────────────────────
meta = pd.read_csv(os.path.join(OUT_TABLES, "metadata_clean.csv"), index_col="sample_id")
counts = pd.read_csv(os.path.join(OUT_TABLES, "counts_genus.csv"), index_col="sample_id")
counts = counts.loc[meta.index]

# ── Alpha diversity metrics ───────────────────────────────────────────────────
def shannon(row):
    r = row[row > 0]
    total = r.sum()
    if total == 0:
        return 0.0
    p = r / total
    return -np.sum(p * np.log(p))

def simpson(row):
    r = row[row > 0]
    total = r.sum()
    if total == 0:
        return 0.0
    p = r / total
    return 1 - np.sum(p ** 2)

def chao1(row):
    r = row[row > 0]
    observed = len(r)
    singletons = (r == 1).sum()
    doubletons = (r == 2).sum()
    if doubletons == 0:
        return observed + singletons * (singletons - 1) / 2
    return observed + (singletons ** 2) / (2 * doubletons)

def observed(row):
    return (row > 0).sum()

def evenness(row):
    sh = shannon(row)
    obs = observed(row)
    if obs <= 1:
        return 0.0
    return sh / np.log(obs)

metrics_funcs = {
    "observed_genera": observed,
    "shannon": shannon,
    "simpson": simpson,
    "chao1": chao1,
    "pielou_evenness": evenness,
}

print("Computing alpha diversity metrics...")
alpha = pd.DataFrame({name: counts.apply(fn, axis=1) for name, fn in metrics_funcs.items()})
alpha = alpha.join(meta[["participant_id", "group", "timepoint"]])
alpha.index.name = "sample_id"
alpha.to_csv(os.path.join(OUT_TABLES, "alpha_diversity_all.csv"))
print(f"  Computed {len(metrics_funcs)} metrics for {len(alpha)} samples.")

# ── Statistical tests ─────────────────────────────────────────────────────────
def dunn_posthoc(groups_data):
    """Manual Dunn's test with Bonferroni correction."""
    keys = list(groups_data.keys())
    pairs = list(combinations(keys, 2))
    all_vals = np.concatenate(list(groups_data.values()))
    n = len(all_vals)
    ranks = stats.rankdata(all_vals)
    results = []
    start = 0
    rank_sums = {}
    for k, v in groups_data.items():
        rank_sums[k] = (ranks[start:start+len(v)].mean(), len(v))
        start += len(v)
    for g1, g2 in pairs:
        r1, n1 = rank_sums[g1]
        r2, n2 = rank_sums[g2]
        se = np.sqrt((n * (n + 1) / 12) * (1/n1 + 1/n2))
        z = abs(r1 - r2) / se
        p = 2 * (1 - stats.norm.cdf(z))
        results.append({"group1": g1, "group2": g2, "z": z, "p_raw": p})
    res_df = pd.DataFrame(results)
    res_df["p_bonferroni"] = np.minimum(res_df["p_raw"] * len(pairs), 1.0)
    return res_df

def rank_biserial(x, y):
    """Effect size for Wilcoxon signed-rank: rank-biserial correlation."""
    n = len(x)
    d = np.array(x) - np.array(y)
    d = d[d != 0]
    if len(d) == 0:
        return 0.0
    r = stats.rankdata(np.abs(d))
    W_plus = r[d > 0].sum()
    W_minus = r[d < 0].sum()
    W = max(W_plus, W_minus)
    return 1 - (4 * W) / (len(d) * (len(d) + 1))

stat_rows = []
groups = alpha["group"].unique()
GROUPS = ["A", "B", "C"]

for metric in metrics_funcs.keys():
    # ── Within-group: paired Wilcoxon T0 → T30 ──────────────────────────────
    for grp in GROUPS:
        sub = alpha[alpha["group"] == grp]
        t0 = sub[sub["timepoint"] == "T0"].set_index("participant_id")[metric]
        t30 = sub[sub["timepoint"] == "T30"].set_index("participant_id")[metric]
        shared = t0.index.intersection(t30.index)
        if len(shared) < 4:
            continue
        v0, v30 = t0.loc[shared].values, t30.loc[shared].values
        stat, pval = stats.wilcoxon(v0, v30, alternative="two-sided", zero_method="wilcox")
        rbc = rank_biserial(v30, v0)
        stat_rows.append({
            "metric": metric, "comparison": f"T0_vs_T30_Group{grp}",
            "test": "Wilcoxon_paired", "n": len(shared),
            "statistic": stat, "p_value": pval, "effect_size": rbc,
            "effect_size_type": "rank_biserial"
        })

    # ── Between-group: Kruskal-Wallis at T0 ──────────────────────────────────
    for tp in ["T0", "T30"]:
        sub = alpha[alpha["timepoint"] == tp]
        grp_vals = {g: sub[sub["group"] == g][metric].values for g in GROUPS}
        grp_vals = {g: v for g, v in grp_vals.items() if len(v) > 1}
        if len(grp_vals) < 2:
            continue
        H, pval = stats.kruskal(*grp_vals.values())
        n_total = sum(len(v) for v in grp_vals.values())
        eta2 = (H - len(grp_vals) + 1) / (n_total - len(grp_vals))
        stat_rows.append({
            "metric": metric, "comparison": f"between_groups_{tp}",
            "test": "Kruskal-Wallis", "n": n_total,
            "statistic": H, "p_value": pval, "effect_size": max(eta2, 0),
            "effect_size_type": "eta2"
        })
        if pval < 0.10:
            dunn = dunn_posthoc(grp_vals)
            for _, dr in dunn.iterrows():
                stat_rows.append({
                    "metric": metric,
                    "comparison": f"Dunn_{dr['group1']}_vs_{dr['group2']}_{tp}",
                    "test": "Dunn_posthoc", "n": n_total,
                    "statistic": dr["z"], "p_value": dr["p_bonferroni"],
                    "effect_size": np.nan, "effect_size_type": "NA"
                })

    # ── Between-group: Kruskal-Wallis on Δ (T30 − T0) ────────────────────────
    delta_rows = []
    for grp in GROUPS:
        sub = alpha[alpha["group"] == grp]
        t0 = sub[sub["timepoint"] == "T0"].set_index("participant_id")[metric]
        t30 = sub[sub["timepoint"] == "T30"].set_index("participant_id")[metric]
        shared = t0.index.intersection(t30.index)
        for pid in shared:
            delta_rows.append({"participant_id": pid, "group": grp,
                                "delta": t30[pid] - t0[pid]})
    delta_df = pd.DataFrame(delta_rows)
    if not delta_df.empty:
        grp_delta = {g: delta_df[delta_df["group"] == g]["delta"].values for g in GROUPS}
        grp_delta = {g: v for g, v in grp_delta.items() if len(v) > 1}
        if len(grp_delta) >= 2:
            H, pval = stats.kruskal(*grp_delta.values())
            n_total = sum(len(v) for v in grp_delta.values())
            eta2 = (H - len(grp_delta) + 1) / (n_total - len(grp_delta))
            stat_rows.append({
                "metric": metric, "comparison": "between_groups_delta",
                "test": "Kruskal-Wallis", "n": n_total,
                "statistic": H, "p_value": pval,
                "effect_size": max(eta2, 0), "effect_size_type": "eta2"
            })

stats_df = pd.DataFrame(stat_rows)
stats_df.to_csv(os.path.join(OUT_TABLES, "alpha_diversity_stats.csv"), index=False)
print(f"  Statistical tests complete: {len(stats_df)} rows.")

# ── Figures ───────────────────────────────────────────────────────────────────
METRICS_LABELS = {
    "observed_genera": "Observed Genera",
    "shannon": "Shannon Entropy",
    "simpson": "Simpson Index",
    "chao1": "Chao1 Richness",
    "pielou_evenness": "Pielou's Evenness",
}

def add_sig(ax, x1, x2, y, p, offset=0.02):
    yrange = ax.get_ylim()[1] - ax.get_ylim()[0]
    h = yrange * offset
    stars = "ns" if p >= 0.05 else ("*" if p >= 0.01 else ("**" if p >= 0.001 else "***"))
    ax.plot([x1, x1, x2, x2], [y, y+h, y+h, y], lw=0.8, c="black")
    ax.text((x1+x2)/2, y+h, stars, ha="center", va="bottom", fontsize=7)

# ── Fig 1a: Box plots T0 vs T30 faceted by group ─────────────────────────────
print("  Generating figures...")
fig, axes = plt.subplots(len(metrics_funcs), 3, figsize=(12, 3.5 * len(metrics_funcs)), sharey="row")
for mi, metric in enumerate(metrics_funcs.keys()):
    for gi, grp in enumerate(GROUPS):
        ax = axes[mi, gi]
        sub = alpha[alpha["group"] == grp]
        t0_vals = sub[sub["timepoint"] == "T0"][metric].values
        t30_vals = sub[sub["timepoint"] == "T30"][metric].values
        bp = ax.boxplot([t0_vals, t30_vals], positions=[0, 1],
                        widths=0.5, patch_artist=True,
                        medianprops=dict(color="black", linewidth=1.5),
                        whiskerprops=dict(linewidth=1),
                        capprops=dict(linewidth=1),
                        flierprops=dict(marker="o", markersize=3, alpha=0.5))
        c = GROUP_COLORS[grp]
        for patch, alpha_val in zip(bp["boxes"], [1.0, 0.5]):
            patch.set_facecolor(c)
            patch.set_alpha(alpha_val)
        # Overlay individual points
        jitter = 0.08
        ax.scatter(np.random.uniform(-jitter, jitter, len(t0_vals)), t0_vals,
                   color=c, alpha=0.6, s=15, zorder=3)
        ax.scatter(np.random.uniform(1-jitter, 1+jitter, len(t30_vals)), t30_vals,
                   color=c, alpha=0.4, s=15, zorder=3)
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["T0", "T30"], fontsize=8)
        if gi == 0:
            ax.set_ylabel(METRICS_LABELS[metric], fontsize=8)
        if mi == 0:
            ax.set_title(f"Group {grp}\n({GROUP_LABELS[grp]})", fontsize=9, fontweight="bold")

        # Add p-value from Wilcoxon
        row = stats_df[(stats_df["metric"] == metric) &
                       (stats_df["comparison"] == f"T0_vs_T30_Group{grp}")]
        if not row.empty:
            p = row.iloc[0]["p_value"]
            ymax = max(max(t0_vals) if len(t0_vals) else 0,
                       max(t30_vals) if len(t30_vals) else 0)
            yrange = ax.get_ylim()[1] - ax.get_ylim()[0]
            add_sig(ax, 0, 1, ymax + yrange * 0.02, p)

fig.suptitle("Alpha Diversity: Baseline vs Day 30 by Group", fontsize=12, fontweight="bold", y=1.01)
plt.tight_layout()
fig.savefig(os.path.join(OUT_FIGS, "fig1a_alpha_boxplot_timepoint.png"), dpi=150, bbox_inches="tight")
plt.close()

# ── Fig 1b: Box plots at T30 comparing groups ─────────────────────────────────
fig, axes = plt.subplots(1, len(metrics_funcs), figsize=(4 * len(metrics_funcs), 5))
t30_data = alpha[alpha["timepoint"] == "T30"]
for mi, metric in enumerate(metrics_funcs.keys()):
    ax = axes[mi]
    vals = [t30_data[t30_data["group"] == g][metric].values for g in GROUPS]
    bp = ax.boxplot(vals, positions=[0, 1, 2], widths=0.5, patch_artist=True,
                    medianprops=dict(color="black", linewidth=1.5))
    for patch, grp in zip(bp["boxes"], GROUPS):
        patch.set_facecolor(GROUP_COLORS[grp])
        patch.set_alpha(0.8)
    jitter = 0.08
    for xi, (grp, v) in enumerate(zip(GROUPS, vals)):
        ax.scatter(np.random.uniform(xi-jitter, xi+jitter, len(v)), v,
                   color=GROUP_COLORS[grp], alpha=0.7, s=20, zorder=3)
    ax.set_xticks([0, 1, 2])
    ax.set_xticklabels([f"Group {g}\n({GROUP_LABELS[g]})" for g in GROUPS], fontsize=7)
    ax.set_title(METRICS_LABELS[metric], fontsize=9)
    if mi == 0:
        ax.set_ylabel("Value", fontsize=9)

fig.suptitle("Alpha Diversity at Day 30 — Group Comparison", fontsize=12, fontweight="bold")
plt.tight_layout()
fig.savefig(os.path.join(OUT_FIGS, "fig1b_alpha_boxplot_group.png"), dpi=150, bbox_inches="tight")
plt.close()

# ── Fig 1c: Δ diversity box plots ─────────────────────────────────────────────
fig, axes = plt.subplots(1, len(metrics_funcs), figsize=(4 * len(metrics_funcs), 5))
for mi, metric in enumerate(metrics_funcs.keys()):
    ax = axes[mi]
    delta_by_group = []
    for grp in GROUPS:
        sub = alpha[alpha["group"] == grp]
        t0 = sub[sub["timepoint"] == "T0"].set_index("participant_id")[metric]
        t30 = sub[sub["timepoint"] == "T30"].set_index("participant_id")[metric]
        shared = t0.index.intersection(t30.index)
        delta_by_group.append((t30.loc[shared] - t0.loc[shared]).values)
    bp = ax.boxplot(delta_by_group, positions=[0, 1, 2], widths=0.5, patch_artist=True,
                    medianprops=dict(color="black", linewidth=1.5))
    for patch, grp in zip(bp["boxes"], GROUPS):
        patch.set_facecolor(GROUP_COLORS[grp])
        patch.set_alpha(0.8)
    for xi, (grp, v) in enumerate(zip(GROUPS, delta_by_group)):
        jitter = 0.08
        ax.scatter(np.random.uniform(xi-jitter, xi+jitter, len(v)), v,
                   color=GROUP_COLORS[grp], alpha=0.7, s=20, zorder=3)
    ax.axhline(0, color="black", linestyle="--", linewidth=0.8)
    ax.set_xticks([0, 1, 2])
    ax.set_xticklabels([f"Group {g}\n({GROUP_LABELS[g]})" for g in GROUPS], fontsize=7)
    ax.set_title(METRICS_LABELS[metric], fontsize=9)
    ax.set_ylabel("Δ (Day30 − Baseline)" if mi == 0 else "")

fig.suptitle("Change in Alpha Diversity from Baseline to Day 30", fontsize=12, fontweight="bold")
plt.tight_layout()
fig.savefig(os.path.join(OUT_FIGS, "fig1c_alpha_delta.png"), dpi=150, bbox_inches="tight")
plt.close()

# ── Fig 1d: Spaghetti plots ───────────────────────────────────────────────────
fig, axes = plt.subplots(len(metrics_funcs), 3,
                          figsize=(12, 3.2 * len(metrics_funcs)), sharey="row")
for mi, metric in enumerate(metrics_funcs.keys()):
    for gi, grp in enumerate(GROUPS):
        ax = axes[mi, gi]
        sub = alpha[alpha["group"] == grp]
        t0 = sub[sub["timepoint"] == "T0"].set_index("participant_id")[metric]
        t30 = sub[sub["timepoint"] == "T30"].set_index("participant_id")[metric]
        shared = t0.index.intersection(t30.index)
        c = GROUP_COLORS[grp]
        for pid in shared:
            ax.plot([0, 1], [t0[pid], t30[pid]], color=c, alpha=0.4, linewidth=0.9)
        ax.scatter([0]*len(shared), t0.loc[shared], color=c, s=20, zorder=3)
        ax.scatter([1]*len(shared), t30.loc[shared], color=c, s=20, alpha=0.7, zorder=3)
        # Median line
        ax.plot([0, 1], [t0.loc[shared].median(), t30.loc[shared].median()],
                color=c, linewidth=2.5, label="Median")
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["T0", "T30"], fontsize=8)
        if gi == 0:
            ax.set_ylabel(METRICS_LABELS[metric], fontsize=8)
        if mi == 0:
            ax.set_title(f"Group {grp} ({GROUP_LABELS[grp]})", fontsize=9, fontweight="bold")

fig.suptitle("Individual Alpha Diversity Trajectories (T0 → T30)", fontsize=12, fontweight="bold", y=1.01)
plt.tight_layout()
fig.savefig(os.path.join(OUT_FIGS, "fig1d_alpha_paired_lines.png"), dpi=150, bbox_inches="tight")
plt.close()

print("✓ Module 1 complete.")
