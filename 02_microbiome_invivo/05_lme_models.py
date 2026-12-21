"""
Module 5 — Linear Mixed Effects Models
CLR-transformed genus abundances ~ Group * Timepoint + (1|ParticipantID).
Forest plot of Group × Timepoint interaction coefficients.
"""

import os
import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.formula.api as smf
import warnings
warnings.filterwarnings("ignore")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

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

# ── CLR transform ─────────────────────────────────────────────────────────────
def clr_transform(df, pseudocount=0.001):
    X = df.values + pseudocount
    log_X = np.log(X)
    gm = log_X.mean(axis=1, keepdims=True)
    return pd.DataFrame(log_X - gm, index=df.index, columns=df.columns)

clr = clr_transform(pct)

# Keep top 50 genera by mean abundance
top50 = pct.mean(axis=0).nlargest(50).index.tolist()
clr50 = clr[top50]

# ── Build long-format dataframe ───────────────────────────────────────────────
long = clr50.join(meta[["participant_id", "group", "timepoint"]])
long["timepoint_bin"] = (long["timepoint"] == "T30").astype(int)
long["group_ref_B"] = long["group"]  # Group B = reference

print(f"Fitting LME models for {len(top50)} genera...")

results = []
for taxon in top50:
    df_lme = long[["participant_id", "group_ref_B", "timepoint_bin", taxon]].dropna()
    df_lme = df_lme.rename(columns={taxon: "abundance"})
    df_lme["group_ref_B"] = pd.Categorical(df_lme["group_ref_B"], categories=["B", "A", "C"])

    try:
        model = smf.mixedlm(
            "abundance ~ C(group_ref_B) * timepoint_bin",
            data=df_lme,
            groups=df_lme["participant_id"]
        )
        fit = model.fit(reml=True, method="lbfgs")

        for term in fit.params.index:
            if term == "Group Var" or term == "Intercept":
                continue
            results.append({
                "taxon": taxon,
                "term": term,
                "coef": fit.params[term],
                "se": fit.bse[term],
                "z": fit.tvalues[term],
                "p_value": fit.pvalues[term],
                "CI_low": fit.params[term] - 1.96 * fit.bse[term],
                "CI_high": fit.params[term] + 1.96 * fit.bse[term],
            })
    except Exception:
        continue

res_df = pd.DataFrame(results)
if res_df.empty:
    print("  No LME results — skipping.")
else:
    # FDR per term
    for term in res_df["term"].unique():
        mask = res_df["term"] == term
        p_vals = res_df.loc[mask, "p_value"].values
        n = len(p_vals)
        if n == 0:
            continue
        order = np.argsort(p_vals)
        q = p_vals * n / (np.arange(1, n+1))[np.argsort(order)]
        # Monotonic
        q_mono = np.minimum.accumulate(q[::-1])[::-1]
        q_out = np.empty(n)
        q_out[order] = q_mono
        res_df.loc[mask, "q_value"] = np.minimum(q_out, 1.0)

    res_df.to_csv(os.path.join(OUT_TABLES, "lme_results_genus.csv"), index=False)

    # Significant interaction terms
    interact_terms = res_df[res_df["term"].str.contains("timepoint_bin")]
    sig_interact = interact_terms[interact_terms["q_value"] < FDR_THRESH].sort_values("q_value")
    sig_interact.to_csv(os.path.join(OUT_TABLES, "lme_interaction_significant.csv"), index=False)
    print(f"  Total LME coefficients: {len(res_df)}")
    print(f"  Significant interactions (FDR<{FDR_THRESH}): {len(sig_interact)}")

    # ── Forest plot ───────────────────────────────────────────────────────────
    # Show interaction terms: Group A × T30 and Group C × T30
    plot_terms = [t for t in interact_terms["term"].unique()
                  if "timepoint_bin" in t and ("A" in t or "C" in t)]

    if not plot_terms:
        # Fall back to timepoint_bin main effect
        plot_terms = ["timepoint_bin"]

    print(f"  Generating forest plot for terms: {plot_terms}")

    # Select top 20 genera by smallest q (or p if no sig)
    rank_col = "q_value" if "q_value" in interact_terms.columns else "p_value"
    top_genera = (
        interact_terms[interact_terms["term"].isin(plot_terms)]
        .groupby("taxon")[rank_col].min()
        .nsmallest(20)
        .index.tolist()
    )
    plot_data = interact_terms[
        interact_terms["taxon"].isin(top_genera) &
        interact_terms["term"].isin(plot_terms)
    ].copy()

    term_colors = {}
    for pt in plot_terms:
        if "[T.A]" in pt or "A]" in pt:
            term_colors[pt] = GROUP_COLORS["A"]
        elif "[T.C]" in pt or "C]" in pt:
            term_colors[pt] = GROUP_COLORS["C"]
        else:
            term_colors[pt] = "#555555"

    fig, ax = plt.subplots(figsize=(8, max(5, len(top_genera) * 0.55)))
    y_pos = {t: i for i, t in enumerate(top_genera[::-1])}
    offsets = {pt: (i - len(plot_terms)/2 + 0.5) * 0.25 for i, pt in enumerate(plot_terms)}

    for _, row in plot_data.iterrows():
        y = y_pos[row["taxon"]]
        pt = row["term"]
        color = term_colors.get(pt, "#555555")
        offset = offsets.get(pt, 0)
        ax.errorbar(row["coef"], y + offset,
                    xerr=[[row["coef"] - row["CI_low"]], [row["CI_high"] - row["coef"]]],
                    fmt="o", color=color, markersize=5, capsize=3,
                    elinewidth=1.2, markeredgewidth=0.5,
                    alpha=0.85 if row.get("q_value", 1) < FDR_THRESH else 0.4)

    ax.axvline(0, color="black", linewidth=0.8, linestyle="--")
    ax.set_yticks(list(y_pos.values()))
    ax.set_yticklabels(list(y_pos.keys()), fontsize=7, style="italic")
    ax.set_xlabel("LME coefficient (Group × Timepoint interaction)\n[CLR scale]", fontsize=9)
    ax.set_title("Group × Time Interaction Effects on Genus Abundance\n(top 20 genera)", fontsize=10, fontweight="bold")
    patches = [mpatches.Patch(color=term_colors[pt], label=pt.replace("C(group_ref_B)", "Group").replace(":timepoint_bin", "×T30"))
               for pt in plot_terms]
    ax.legend(handles=patches, fontsize=8, loc="lower right")
    plt.tight_layout()
    fig.savefig(os.path.join(OUT_FIGS, "fig5_lme_coef_plot.png"), dpi=150, bbox_inches="tight")
    plt.close()

# ── Dose-response model: Δabundance ~ Dose + Baseline ────────────────────────
print("Running dose-response model (Group A vs C)...")
ac_meta = meta[meta["group"].isin(["A", "C"])].copy()
ac_pct = pct.loc[ac_meta.index]
ac_clr = clr_transform(ac_pct)

dose_results = []
for taxon in top50:
    dose_rows = []
    for grp in ["A", "C"]:
        sub = ac_meta[ac_meta["group"] == grp]
        t0_ids = sub[sub["timepoint"] == "T0"].index
        t30_ids = sub[sub["timepoint"] == "T30"].index
        t0 = sub[sub["timepoint"] == "T0"].copy()
        t30 = sub[sub["timepoint"] == "T30"].copy()
        t0_pids = t0["participant_id"].values
        t30_df = t30.set_index("participant_id")
        t0_df = t0.set_index("participant_id")
        shared = list(set(t0_df.index) & set(t30_df.index))
        for pid in shared:
            sid_t0 = t0_df.loc[pid].name if hasattr(t0_df.loc[pid], "name") else t0_df.loc[pid].index[0]
            sid_t30 = t30_df.loc[pid].name if hasattr(t30_df.loc[pid], "name") else t30_df.loc[pid].index[0]
            try:
                base = ac_clr.loc[sid_t0, taxon]
                delta = ac_clr.loc[sid_t30, taxon] - base
                dose_rows.append({"participant_id": pid, "group": grp,
                                   "dose": 10 if grp == "A" else 20,
                                   "baseline": base, "delta": delta})
            except Exception:
                continue
    if not dose_rows:
        continue
    dose_df = pd.DataFrame(dose_rows)
    if len(dose_df) < 6:
        continue
    try:
        model = smf.ols("delta ~ dose + baseline", data=dose_df)
        fit = model.fit()
        dose_results.append({
            "taxon": taxon,
            "dose_coef": fit.params.get("dose", np.nan),
            "dose_p": fit.pvalues.get("dose", np.nan),
            "baseline_coef": fit.params.get("baseline", np.nan),
            "baseline_p": fit.pvalues.get("baseline", np.nan),
            "r_squared": fit.rsquared,
            "n": len(dose_df)
        })
    except Exception:
        continue

if dose_results:
    dose_df_res = pd.DataFrame(dose_results).sort_values("dose_p")
    n = len(dose_df_res)
    order = np.argsort(dose_df_res["dose_p"].values)
    q = dose_df_res["dose_p"].values * n / (np.arange(1, n+1))[np.argsort(order)]
    q_mono = np.minimum.accumulate(q[::-1])[::-1]
    q_out = np.empty(n)
    q_out[order] = q_mono
    dose_df_res["dose_q"] = np.minimum(q_out, 1.0)
    dose_df_res.to_csv(os.path.join(OUT_TABLES, "lme_dose_response.csv"), index=False)
    sig_dose = dose_df_res[dose_df_res["dose_q"] < FDR_THRESH]
    print(f"  Dose-response significant genera (FDR<{FDR_THRESH}): {len(sig_dose)}")

print("✓ Module 5 complete.")
