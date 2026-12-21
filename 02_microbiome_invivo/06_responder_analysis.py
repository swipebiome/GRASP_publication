"""
Module 6 — Responder Analysis
Define responders by within-person Bray-Curtis shift (top tertile per group).
Baseline predictors of response via logistic regression and Random Forest.
"""

import os
import numpy as np
import pandas as pd
from scipy import stats
from scipy.spatial.distance import braycurtis
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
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
pct = pd.read_csv(os.path.join(OUT_TABLES, "abundance_genus.csv"), index_col="sample_id")
pct = pct.loc[meta.index]

# ── Compute within-person Bray-Curtis shift ────────────────────────────────────
print("Computing within-person microbiome shift...")
shift_rows = []
for grp in GROUPS:
    sub = meta[meta["group"] == grp]
    participants = sub["participant_id"].unique()
    for pid in participants:
        pidx = sub[sub["participant_id"] == pid].index
        t0_ids = sub[(sub["participant_id"] == pid) & (sub["timepoint"] == "T0")].index
        t30_ids = sub[(sub["participant_id"] == pid) & (sub["timepoint"] == "T30")].index
        if len(t0_ids) == 0 or len(t30_ids) == 0:
            continue
        v0 = pct.loc[t0_ids[0]].values
        v30 = pct.loc[t30_ids[0]].values
        bc = braycurtis(v0, v30)
        shift_rows.append({
            "participant_id": pid, "group": grp,
            "bc_shift": bc,
            "t0_sample": t0_ids[0], "t30_sample": t30_ids[0]
        })

shift_df = pd.DataFrame(shift_rows)

# Define responders: top tertile of Bray-Curtis shift within each group
shift_df["responder"] = False
for grp in GROUPS:
    mask = shift_df["group"] == grp
    thresh = shift_df.loc[mask, "bc_shift"].quantile(2/3)
    shift_df.loc[mask & (shift_df["bc_shift"] >= thresh), "responder"] = True

shift_df.to_csv(os.path.join(OUT_TABLES, "responder_labels.csv"), index=False)
n_resp = shift_df["responder"].sum()
n_nonresp = (~shift_df["responder"]).sum()
print(f"  Responders: {n_resp}, Non-responders: {n_nonresp}")

# ── Compare baseline taxa: Responders vs Non-responders ───────────────────────
print("Testing baseline taxa differences: Responders vs Non-responders...")
baseline_meta = meta[meta["timepoint"] == "T0"]
baseline_pct = pct.loc[baseline_meta.index].copy()
baseline_pct = baseline_pct.join(meta.loc[baseline_meta.index, "participant_id"])
resp_map = shift_df.set_index("participant_id")["responder"]
baseline_pct["responder"] = baseline_pct["participant_id"].map(resp_map)
baseline_pct = baseline_pct.dropna(subset=["responder"])

taxa = [c for c in pct.columns]
resp_test_rows = []
for taxon in taxa:
    r = baseline_pct[baseline_pct["responder"]][taxon].values
    nr = baseline_pct[~baseline_pct["responder"]][taxon].values
    if len(r) < 3 or len(nr) < 3:
        continue
    stat, p = stats.mannwhitneyu(r, nr, alternative="two-sided")
    mean_r, mean_nr = np.mean(r), np.mean(nr)
    log2fc = np.log2((mean_r + 0.001) / (mean_nr + 0.001))
    resp_test_rows.append({
        "taxon": taxon, "mean_responder": mean_r, "mean_nonresponder": mean_nr,
        "log2FC": log2fc, "MWU_stat": stat, "p_value": p
    })

resp_test_df = pd.DataFrame(resp_test_rows)
if not resp_test_df.empty:
    order = np.argsort(resp_test_df["p_value"].values)
    n = len(resp_test_df)
    q = resp_test_df["p_value"].values * n / (np.arange(1, n+1))[np.argsort(order)]
    q_mono = np.minimum.accumulate(q[::-1])[::-1]
    q_out = np.empty(n)
    q_out[order] = q_mono
    resp_test_df["q_value"] = np.minimum(q_out, 1.0)
    resp_test_df = resp_test_df.sort_values("q_value")
    resp_test_df.to_csv(os.path.join(OUT_TABLES, "responder_baseline_taxa.csv"), index=False)
    sig_resp = resp_test_df[resp_test_df["q_value"] < FDR_THRESH]
    print(f"  Significant baseline predictors of response (FDR<{FDR_THRESH}): {len(sig_resp)}")

# ── Random Forest — predict responder from baseline ───────────────────────────
print("Running Random Forest to predict responders from baseline microbiome...")
X = baseline_pct[taxa].values
y = baseline_pct["responder"].astype(int).values

if len(np.unique(y)) < 2 or X.shape[0] < 10:
    print("  Insufficient samples for RF — skipping.")
    rf_ok = False
else:
    rf_pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("rf", RandomForestClassifier(n_estimators=500, max_features="sqrt",
                                       random_state=42, class_weight="balanced"))
    ])
    cv = StratifiedKFold(n_splits=min(5, int(y.sum())), shuffle=True, random_state=42)
    auc_scores = cross_val_score(rf_pipeline, X, y, cv=cv, scoring="roc_auc")
    print(f"  RF cross-validated AUC: {auc_scores.mean():.3f} ± {auc_scores.std():.3f}")

    # Fit on all data for feature importance
    rf_pipeline.fit(X, y)
    rf_model = rf_pipeline.named_steps["rf"]
    importances = rf_model.feature_importances_
    feat_imp = pd.Series(importances, index=taxa).sort_values(ascending=False)
    feat_imp_df = feat_imp.reset_index()
    feat_imp_df.columns = ["taxon", "importance"]
    feat_imp_df["auc_mean"] = auc_scores.mean()
    feat_imp_df["auc_std"] = auc_scores.std()
    feat_imp_df.to_csv(os.path.join(OUT_TABLES, "responder_rf_importance.csv"), index=False)
    rf_ok = True

# ── PCoA from bc_distance for responder plot ─────────────────────────────────
print("Generating figures...")

# Fig 6a — Bray-Curtis shift distribution per group coloured by responder
fig, axes = plt.subplots(1, 3, figsize=(13, 5))
for gi, grp in enumerate(GROUPS):
    ax = axes[gi]
    sub = shift_df[shift_df["group"] == grp]
    resp = sub[sub["responder"]]
    nonresp = sub[~sub["responder"]]
    ax.scatter(range(len(nonresp)), nonresp["bc_shift"].values,
               color="#BDBDBD", s=60, label="Non-responder", zorder=2, edgecolors="white")
    ax.scatter(range(len(nonresp), len(sub)), resp["bc_shift"].values,
               color=GROUP_COLORS[grp], s=80, label="Responder", zorder=3, edgecolors="white")
    ax.axhline(sub["bc_shift"].quantile(2/3), color="red", linestyle="--",
               linewidth=1, label="Top tertile threshold")
    ax.set_xlabel("Participant", fontsize=8)
    ax.set_ylabel("Bray-Curtis shift (T0→T30)", fontsize=8)
    ax.set_title(f"Group {grp} ({GROUP_LABELS[grp]})", fontsize=10, fontweight="bold")
    ax.legend(fontsize=7)

fig.suptitle("Within-Person Microbiome Shift — Responder Classification",
             fontsize=12, fontweight="bold")
plt.tight_layout()
fig.savefig(os.path.join(OUT_FIGS, "fig6a_responder_shift.png"), dpi=150)
plt.close()

# Fig 6b — Baseline taxa differing between responders and non-responders
top_resp_taxa = resp_test_df.nsmallest(12, "q_value")["taxon"].tolist() if not resp_test_df.empty else taxa[:6]

fig, axes = plt.subplots(2, 6, figsize=(16, 7))
axes = axes.flatten()
for ti, taxon in enumerate(top_resp_taxa[:12]):
    ax = axes[ti]
    r_vals = baseline_pct[baseline_pct["responder"]][taxon].values
    nr_vals = baseline_pct[~baseline_pct["responder"]][taxon].values
    bp = ax.boxplot([nr_vals, r_vals], positions=[0, 1], widths=0.5,
                    patch_artist=True,
                    medianprops=dict(color="black", linewidth=1.5),
                    flierprops=dict(marker="o", markersize=3, alpha=0.5))
    bp["boxes"][0].set_facecolor("#BDBDBD")
    bp["boxes"][1].set_facecolor("#E53935")
    for vals, xi in [(nr_vals, 0), (r_vals, 1)]:
        jitter = 0.08
        ax.scatter(np.random.uniform(xi-jitter, xi+jitter, len(vals)), vals,
                   color="grey" if xi == 0 else "#E53935", alpha=0.6, s=15, zorder=3)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Non-R", "Resp"], fontsize=7)
    q_val = resp_test_df[resp_test_df["taxon"] == taxon]["q_value"].values
    q_label = f"q={q_val[0]:.3f}" if len(q_val) > 0 else ""
    ax.set_title(f"{taxon}\n{q_label}", fontsize=6.5, style="italic")
    ax.set_ylabel("Abundance (%)" if ti % 6 == 0 else "", fontsize=7)

for ti in range(len(top_resp_taxa), 12):
    axes[ti].set_visible(False)

fig.suptitle("Baseline Taxa Predicting Microbiome Response", fontsize=12, fontweight="bold")
plt.tight_layout()
fig.savefig(os.path.join(OUT_FIGS, "fig6b_responder_baseline.png"), dpi=150, bbox_inches="tight")
plt.close()

# Fig 6c — RF feature importance
if rf_ok:
    top_imp = feat_imp.head(20)
    fig, ax = plt.subplots(figsize=(7, 6))
    y_pos = range(len(top_imp))
    ax.barh(list(y_pos), top_imp.values[::-1], color="#5C6BC0", alpha=0.8)
    ax.set_yticks(list(y_pos))
    ax.set_yticklabels(top_imp.index[::-1], fontsize=7, style="italic")
    ax.set_xlabel("Feature Importance (Gini)", fontsize=9)
    ax.set_title(f"Random Forest — Baseline Predictors of Microbiome Response\n"
                 f"CV AUC = {auc_scores.mean():.3f} ± {auc_scores.std():.3f}", fontsize=9, fontweight="bold")
    plt.tight_layout()
    fig.savefig(os.path.join(OUT_FIGS, "fig6c_rf_importance.png"), dpi=150)
    plt.close()

print("✓ Module 6 complete.")
