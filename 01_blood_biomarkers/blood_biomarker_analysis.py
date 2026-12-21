"""
GRASP Trial - Full Statistical Analysis Script
Author: Claude (Anthropic) — generated for Dr Karan / GutWise / SwipeBiome
Date: 2026-05-01

Steps:
  1  Paired_Data              — long-format paired table
  2  Summary_Stats            — descriptive stats per Group × Biomarker
  3  Within_Group_Tests       — Wilcoxon signed-rank + BH-FDR
  4  Between_Group_Tests      — Kruskal-Wallis + Dunn's (Bonferroni) + BH-FDR
  5  Effect_Sizes             — rank-biserial r + 95 % bootstrap CI on Delta
  6  Key_Findings             — curated table with plain-English interpretation
  7  Responder_Classification — HOMA-IR, hs-CRP, Composite responder labels
  8  Responder_Rates          — Fisher's exact + sensitivity analysis
  9  Responder_Profiles       — baseline & Delta Mann-Whitney; predictive biomarkers

Stored in the same folder as the input CSV for audit.
"""

import os
import warnings
import numpy as np
import pandas as pd
from scipy import stats
from scipy.stats import wilcoxon, kruskal, mannwhitneyu, fisher_exact, norm
from statsmodels.stats.multitest import multipletests

warnings.filterwarnings("ignore")
np.random.seed(42)

# ─────────────────────────────────────────────
# PATHS
# ─────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CSV_PATH  = os.path.join(BASE_DIR, "Blood_urine_analysis_data.csv")
EXCEL_OUT = os.path.join(BASE_DIR, "GRASP_Trial_Statistical_Analysis.xlsx")

# ─────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────
ERROR_CODES = {-16.0, -17.0}

def to_float(v):
    """Convert a raw CSV cell to float; return NaN for any error sentinel."""
    if v is None:
        return np.nan
    s = str(v).strip()
    if s in ("", "#N/A", "nan", "None", "#VALUE!", "#REF!", "#DIV/0!"):
        return np.nan
    try:
        f = float(s)
        return np.nan if f in ERROR_CODES else f
    except ValueError:
        return np.nan

def iqr(arr):
    a = arr[~np.isnan(arr)]
    return float(np.percentile(a, 75) - np.percentile(a, 25)) if len(a) > 1 else np.nan

def classify_effect(r):
    if np.isnan(r):
        return "N/A"
    a = abs(r)
    if a < 0.3:
        return "Small"
    if a <= 0.5:
        return "Medium"
    return "Large"

def boot_ci(arr, n_boot=2000, ci=95):
    """Bootstrap CI for the median of arr."""
    arr = arr[~np.isnan(arr)]
    if len(arr) < 4:
        return np.nan, np.nan
    boots = [np.median(np.random.choice(arr, size=len(arr), replace=True))
             for _ in range(n_boot)]
    lo = (100 - ci) / 2
    return float(np.percentile(boots, lo)), float(np.percentile(boots, 100 - lo))

def rank_biserial_wilcoxon(x, y):
    """Rank-biserial r for paired Wilcoxon (x=before, y=after)."""
    diffs = np.array(x) - np.array(y)
    diffs = diffs[~np.isnan(diffs)]
    diffs = diffs[diffs != 0]
    n = len(diffs)
    if n < 4:
        return np.nan
    try:
        w, _ = wilcoxon(diffs, zero_method="wilcox")
        max_w = n * (n + 1) / 2
        return float(1 - 2 * w / max_w)
    except Exception:
        return np.nan

def rank_biserial_mwu(x, y):
    """Rank-biserial r for Mann-Whitney U."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    x = x[~np.isnan(x)]
    y = y[~np.isnan(y)]
    if len(x) < 2 or len(y) < 2:
        return np.nan
    try:
        u, _ = mannwhitneyu(x, y, alternative="two-sided")
        return float(1 - 2 * u / (len(x) * len(y)))
    except Exception:
        return np.nan

def bh_correct(pvals):
    """BH-FDR correction; NaNs pass through."""
    arr = np.array(pvals, dtype=float)
    valid = ~np.isnan(arr)
    q = np.full(len(arr), np.nan)
    if valid.sum() > 0:
        _, q_adj, _, _ = multipletests(arr[valid], method="fdr_bh")
        q[valid] = q_adj
    return q

def dunn_pairwise(groups_dict):
    """
    Dunn's post-hoc test (z-score method) for all pairs in groups_dict.
    Returns {(g1, g2): p_value}.
    """
    all_vals, all_labels = [], []
    for g, vals in groups_dict.items():
        v = np.asarray(vals, dtype=float)
        v = v[~np.isnan(v)]
        all_vals.extend(v)
        all_labels.extend([g] * len(v))

    all_vals   = np.array(all_vals, dtype=float)
    all_labels = np.array(all_labels)
    n          = len(all_vals)
    ranks      = stats.rankdata(all_vals)

    _, cnts      = np.unique(all_vals, return_counts=True)
    tie_corr     = np.sum(cnts ** 3 - cnts) / (12 * (n - 1)) if n > 1 else 0.0

    results = {}
    keys = list(groups_dict.keys())
    for i in range(len(keys)):
        for j in range(i + 1, len(keys)):
            g1, g2 = keys[i], keys[j]
            r1 = ranks[all_labels == g1]
            r2 = ranks[all_labels == g2]
            n1, n2 = len(r1), len(r2)
            if n1 < 2 or n2 < 2:
                results[(g1, g2)] = np.nan
                continue
            diff  = abs(np.mean(r1) - np.mean(r2))
            se    = np.sqrt((n * (n + 1) / 12 - tie_corr) * (1 / n1 + 1 / n2))
            z     = diff / se if se > 0 else np.nan
            p     = float(2 * (1 - norm.cdf(abs(z)))) if not np.isnan(z) else np.nan
            results[(g1, g2)] = p
    return results

def fisher_pair(df, resp_col, g1, g2):
    """Fisher's exact test between two groups on a responder column."""
    a = df[df["Group"] == g1][resp_col]
    b = df[df["Group"] == g2][resp_col]
    r1  = int((a == "Responder").sum())
    nr1 = int((a == "Non-Responder").sum())
    r2  = int((b == "Responder").sum())
    nr2 = int((b == "Non-Responder").sum())
    n1, n2 = r1 + nr1, r2 + nr2
    pct1 = 100 * r1 / n1 if n1 > 0 else np.nan
    pct2 = 100 * r2 / n2 if n2 > 0 else np.nan
    if n1 < 2 or n2 < 2:
        return r1, nr1, pct1, r2, nr2, pct2, np.nan, np.nan, np.nan, np.nan
    try:
        OR, p = fisher_exact([[r1, nr1], [r2, nr2]])
    except Exception:
        OR, p = np.nan, np.nan
    # Woolf CI
    try:
        if all(v > 0 for v in [r1, nr1, r2, nr2]):
            lOR  = np.log(OR)
            se   = np.sqrt(1/r1 + 1/nr1 + 1/r2 + 1/nr2)
            ci_l = np.exp(lOR - 1.96 * se)
            ci_h = np.exp(lOR + 1.96 * se)
        else:
            ci_l, ci_h = np.nan, np.nan
    except Exception:
        ci_l, ci_h = np.nan, np.nan
    return r1, nr1, pct1, r2, nr2, pct2, OR, ci_l, ci_h, p

# ─────────────────────────────────────────────
# STEP 0 — Parse CSV
# ─────────────────────────────────────────────
print("Parsing CSV …")
raw = pd.read_csv(CSV_PATH, header=None, dtype=str)

# Metadata (0-indexed rows, columns from index 3 onward = column D+)
part_ids   = raw.iloc[1, 3:].values   # Row 2
timepoints = raw.iloc[3, 3:].values   # Row 4
groups     = raw.iloc[4, 3:].values   # Row 5

# Biomarker metadata (rows 6+, first 3 cols)
sample_types = raw.iloc[6:, 0].values
units_col    = raw.iloc[6:, 1].values
test_names   = raw.iloc[6:, 2].values
bio_data     = raw.iloc[6:, 3:].values   # shape: n_biomarkers × n_samples

n_bio = bio_data.shape[0]
n_sam = bio_data.shape[1]

records = []
for col in range(n_sam):
    pid = str(part_ids[col]).strip()
    tp  = str(timepoints[col]).strip()
    grp = str(groups[col]).strip()

    if pid in ("#N/A", "", "nan"):
        continue
    if tp not in ("Day 0", "Day 30"):
        continue
    if grp not in ("A", "B", "C"):
        continue

    for row in range(n_bio):
        bname = str(test_names[row]).strip()
        if not bname or bname in ("nan", ""):
            continue
        val = to_float(bio_data[row, col])
        records.append({
            "ParticipantID": pid,
            "Timepoint":     tp,
            "Group":         grp,
            "Biomarker":     bname,
            "Units":         str(units_col[row]).strip(),
            "SampleType":    str(sample_types[row]).strip(),
            "Value":         val,
        })

df_raw = pd.DataFrame(records)
print(f"  Records: {len(df_raw):,}  |  "
      f"Participants: {df_raw['ParticipantID'].nunique()}  |  "
      f"Biomarkers: {df_raw['Biomarker'].nunique()}")

# ─────────────────────────────────────────────
# STEP 1 — Paired_Data
# ─────────────────────────────────────────────
print("Step 1: Paired data …")

d0  = (df_raw[df_raw["Timepoint"] == "Day 0"]
       .groupby(["ParticipantID", "Group", "Biomarker", "Units"])["Value"]
       .first().reset_index().rename(columns={"Value": "Day0_Value"}))

d30 = (df_raw[df_raw["Timepoint"] == "Day 30"]
       .groupby(["ParticipantID", "Group", "Biomarker", "Units"])["Value"]
       .first().reset_index().rename(columns={"Value": "Day30_Value"}))

paired = pd.merge(
    d0,
    d30[["ParticipantID", "Group", "Biomarker", "Day30_Value"]],
    on=["ParticipantID", "Group", "Biomarker"],
    how="inner",
).dropna(subset=["Day0_Value", "Day30_Value"])

paired["Delta"]      = paired["Day30_Value"] - paired["Day0_Value"]
paired["Pct_Change"] = np.where(
    paired["Day0_Value"] != 0,
    paired["Delta"] / paired["Day0_Value"] * 100,
    np.nan,
)
paired = paired.sort_values(["ParticipantID", "Biomarker"]).reset_index(drop=True)
print(f"  Paired rows: {len(paired):,}  |  "
      f"Participants with pairs: {paired['ParticipantID'].nunique()}")

# ─────────────────────────────────────────────
# STEP 2 — Summary_Stats
# ─────────────────────────────────────────────
print("Step 2: Summary stats …")

sum_rows = []
for (bio, grp), g in paired.groupby(["Biomarker", "Group"]):
    delta = g["Delta"].dropna().values
    pct   = g["Pct_Change"].dropna().values
    n     = len(g)
    sum_rows.append({
        "Biomarker":          bio,
        "Units":              g["Units"].iloc[0],
        "Group":              grp,
        "N_paired":           n,
        "Median_Day0":        float(np.median(g["Day0_Value"].dropna()))  if len(g["Day0_Value"].dropna()) else np.nan,
        "Median_Day30":       float(np.median(g["Day30_Value"].dropna())) if len(g["Day30_Value"].dropna()) else np.nan,
        "Median_Delta":       float(np.median(delta)) if len(delta) else np.nan,
        "IQR_Delta":          iqr(delta),
        "Median_Pct_Change":  float(np.median(pct))   if len(pct)   else np.nan,
        "Underpowered":       "Yes — interpret with caution" if n < 8 else "No",
    })

df_summary = (pd.DataFrame(sum_rows)
              .sort_values(["Biomarker", "Group"])
              .reset_index(drop=True))

# ─────────────────────────────────────────────
# STEP 3 — Within_Group_Tests
# ─────────────────────────────────────────────
print("Step 3: Within-group Wilcoxon …")

w_rows = []
for (bio, grp), g in paired.groupby(["Biomarker", "Group"]):
    sub = g.dropna(subset=["Day0_Value", "Day30_Value"])
    n   = len(sub)

    if n < 4:
        w_rows.append(dict(Group=grp, Biomarker=bio, N=n,
                           W_statistic=np.nan, p_value_raw=np.nan,
                           p_value_BH=np.nan, Significant_q05="Insufficient data",
                           Direction="N/A",
                           Underpowered="Yes — interpret with caution"))
        continue

    try:
        diffs = sub["Day30_Value"].values - sub["Day0_Value"].values
        nz    = diffs[diffs != 0]
        if len(nz) < 3:
            w_stat, p = np.nan, np.nan
        else:
            w_stat, p = wilcoxon(sub["Day0_Value"].values,
                                  sub["Day30_Value"].values,
                                  alternative="two-sided",
                                  zero_method="wilcox")
    except Exception:
        w_stat, p = np.nan, np.nan

    med0 = float(np.median(sub["Day0_Value"]))
    med30= float(np.median(sub["Day30_Value"]))
    if med30 > med0:      direction = "Increased"
    elif med30 < med0:    direction = "Decreased"
    else:                 direction = "No change"

    w_rows.append(dict(Group=grp, Biomarker=bio, N=n,
                       W_statistic=w_stat, p_value_raw=p,
                       p_value_BH=np.nan, Significant_q05=np.nan,
                       Direction=direction,
                       Underpowered="Yes — interpret with caution" if n < 8 else "No"))

df_within = pd.DataFrame(w_rows)

for grp in ["A", "B", "C"]:
    mask = (df_within["Group"] == grp) & df_within["p_value_raw"].notna()
    if mask.sum():
        q = bh_correct(df_within.loc[mask, "p_value_raw"].values)
        df_within.loc[mask, "p_value_BH"]    = q
        df_within.loc[mask, "Significant_q05"] = ["Yes" if v < 0.05 else "No" for v in q]

df_within["Significant_q05"] = df_within["Significant_q05"].fillna("Insufficient data")
df_within = df_within.sort_values(["Group", "Biomarker"]).reset_index(drop=True)

sig_cnt = (df_within["Significant_q05"] == "Yes").sum()
print(f"  Within-group significant findings (q<0.05): {sig_cnt}")

# ─────────────────────────────────────────────
# STEP 4 — Between_Group_Tests
# ─────────────────────────────────────────────
print("Step 4: Between-group KW + Dunn …")

bt_rows = []
for bio in paired["Biomarker"].unique():
    bdf   = paired[paired["Biomarker"] == bio]
    gdata = {g: bdf[bdf["Group"] == g]["Delta"].dropna().values
             for g in ["A", "B", "C"]}
    gdata = {g: v for g, v in gdata.items() if len(v) >= 2}

    base = dict(Biomarker=bio, KW_H=np.nan, KW_p_raw=np.nan, KW_p_BH=np.nan,
                Dunn_AvsB_p=np.nan, Dunn_AvsB_p_adj=np.nan,
                Dunn_CvsB_p=np.nan, Dunn_CvsB_p_adj=np.nan,
                Dunn_AvsC_p=np.nan, Dunn_AvsC_p_adj=np.nan,
                Flag_ActiveVsPlacebo="Insufficient data")

    if len(gdata) < 2:
        bt_rows.append(base)
        continue

    try:
        h, kw_p = kruskal(*gdata.values())
    except Exception:
        h, kw_p = np.nan, np.nan

    dunn = dunn_pairwise(gdata)
    pairs = [("A", "B"), ("C", "B"), ("A", "C")]
    keys  = ["Dunn_AvsB_p", "Dunn_CvsB_p", "Dunn_AvsC_p"]
    raw_p = {}
    for (g1, g2), k in zip(pairs, keys):
        p = dunn.get((g1, g2), dunn.get((g2, g1), np.nan))
        raw_p[k] = p
        base[k]  = p
        adj_key  = k + "_adj"
        base[adj_key] = min(p * 3, 1.0) if not np.isnan(p) else np.nan

    base.update(KW_H=h, KW_p_raw=kw_p)
    bt_rows.append(base)

df_between = pd.DataFrame(bt_rows)

# BH-FDR on KW p-values
mask_kw = df_between["KW_p_raw"].notna()
if mask_kw.sum():
    df_between.loc[mask_kw, "KW_p_BH"] = bh_correct(
        df_between.loc[mask_kw, "KW_p_raw"].values)

def flag_active(row):
    flags = []
    if not np.isnan(row["Dunn_AvsB_p_adj"]) and row["Dunn_AvsB_p_adj"] < 0.05:
        flags.append("A vs B")
    if not np.isnan(row["Dunn_CvsB_p_adj"]) and row["Dunn_CvsB_p_adj"] < 0.05:
        flags.append("C vs B")
    return "; ".join(flags) if flags else "No"

df_between["Flag_ActiveVsPlacebo"] = df_between.apply(flag_active, axis=1)
df_between = df_between.sort_values("Biomarker").reset_index(drop=True)

# ─────────────────────────────────────────────
# STEP 5 — Effect_Sizes
# ─────────────────────────────────────────────
print("Step 5: Effect sizes …")

eff_rows = []

# Within-group significant
for _, row in df_within[df_within["Significant_q05"] == "Yes"].iterrows():
    grp = row["Group"]
    bio = row["Biomarker"]
    sub = paired[(paired["Group"] == grp) & (paired["Biomarker"] == bio)].dropna(
        subset=["Day0_Value", "Day30_Value"])
    r = rank_biserial_wilcoxon(sub["Day0_Value"].values, sub["Day30_Value"].values)
    delta_arr = sub["Delta"].dropna().values
    ci_l, ci_h = boot_ci(delta_arr)
    eff_rows.append(dict(
        Source="Within-group", Group=grp, Biomarker=bio,
        Test="Wilcoxon signed-rank", N=len(sub),
        q_value=row["p_value_BH"],
        Rank_Biserial_r=r, Effect_Class=classify_effect(r),
        Median_Delta=float(np.median(delta_arr)) if len(delta_arr) else np.nan,
        Delta_CI95_Low=ci_l, Delta_CI95_High=ci_h,
    ))

# Between-group: KW omnibus effect size (eta-squared) + pairwise rank-biserial r
# Include any biomarker with KW raw p<0.05 OR a significant Dunn's pair
bt_candidates = df_between[
    (df_between["KW_p_raw"] < 0.05) |
    (df_between["Dunn_AvsB_p_adj"] < 0.05) |
    (df_between["Dunn_CvsB_p_adj"] < 0.05) |
    (df_between["Dunn_AvsC_p_adj"] < 0.05)
]

for _, row in bt_candidates.iterrows():
    bio = row["Biomarker"]
    bdf = paired[paired["Biomarker"] == bio]
    groups_present = [g for g in ["A", "B", "C"]
                      if len(bdf[bdf["Group"] == g]["Delta"].dropna()) >= 2]
    k = len(groups_present)
    delta_all = bdf["Delta"].dropna().values
    N = len(delta_all)

    # KW eta-squared = (H - k + 1) / (N - k)
    H = row["KW_H"]
    eta2 = (H - k + 1) / (N - k) if (not np.isnan(H) and N > k and k > 1) else np.nan
    eta2 = float(np.clip(eta2, 0, 1)) if not np.isnan(eta2) else np.nan

    ci_l, ci_h = boot_ci(delta_all)
    eff_rows.append(dict(
        Source="Between-group (KW omnibus)", Group=" vs ".join(groups_present),
        Biomarker=bio, Test="Kruskal-Wallis",
        N=N, q_value=row["KW_p_BH"],
        Rank_Biserial_r=eta2,          # eta-squared stored here for omnibus
        Effect_Class=classify_effect(eta2),
        Median_Delta=float(np.median(delta_all)) if N else np.nan,
        Delta_CI95_Low=ci_l, Delta_CI95_High=ci_h,
        Note="r column = KW eta-squared (omnibus)",
    ))

    # Pairwise rank-biserial r for each Dunn's pair
    for g1, g2, p_adj_col in [("A", "B", "Dunn_AvsB_p_adj"),
                               ("C", "B", "Dunn_CvsB_p_adj"),
                               ("A", "C", "Dunn_AvsC_p_adj")]:
        p_adj = row[p_adj_col]
        x = bdf[bdf["Group"] == g1]["Delta"].dropna().values
        y = bdf[bdf["Group"] == g2]["Delta"].dropna().values
        if len(x) < 2 or len(y) < 2:
            continue
        r_pair = rank_biserial_mwu(x, y)
        delta_pair = np.concatenate([x, y])
        ci_l2, ci_h2 = boot_ci(delta_pair)
        eff_rows.append(dict(
            Source=f"Between-group (Dunn {g1} vs {g2})", Group=f"{g1} vs {g2}",
            Biomarker=bio, Test="Mann-Whitney U (Dunn post-hoc)",
            N=len(x) + len(y), q_value=p_adj,
            Rank_Biserial_r=r_pair, Effect_Class=classify_effect(r_pair),
            Median_Delta=float(np.median(delta_pair)),
            Delta_CI95_Low=ci_l2, Delta_CI95_High=ci_h2,
            Note=f"Dunn Bonferroni-adj p={p_adj:.4f}" if not np.isnan(p_adj) else "",
        ))

df_effects = (pd.DataFrame(eff_rows) if eff_rows else
              pd.DataFrame(columns=["Source","Group","Biomarker","Test","N",
                                    "q_value","Rank_Biserial_r","Effect_Class",
                                    "Median_Delta","Delta_CI95_Low","Delta_CI95_High","Note"]))
if "Note" not in df_effects.columns:
    df_effects["Note"] = ""

# ─────────────────────────────────────────────
# STEP 6 — Key_Findings
# ─────────────────────────────────────────────
print("Step 6: Key findings …")

A_sig = set(df_within[(df_within["Group"]=="A")&(df_within["Significant_q05"]=="Yes")]["Biomarker"])
B_sig = set(df_within[(df_within["Group"]=="B")&(df_within["Significant_q05"]=="Yes")]["Biomarker"])
C_sig = set(df_within[(df_within["Group"]=="C")&(df_within["Significant_q05"]=="Yes")]["Biomarker"])

key_rows = []

# Condition (a): sig in A or C, NOT in B
for bio in (A_sig | C_sig) - B_sig:
    sig_grps = [g for g, s in [("A", A_sig), ("C", C_sig)] if bio in s]
    dirs = {}
    for g in sig_grps:
        r = df_within[(df_within["Group"]==g)&(df_within["Biomarker"]==bio)]
        dirs[g] = r["Direction"].values[0] if len(r) else "N/A"

    r_vals = [abs(df_effects.loc[(df_effects["Group"]==g)&
                                  (df_effects["Biomarker"]==bio),
                                  "Rank_Biserial_r"].values[0])
              for g in sig_grps
              if len(df_effects[(df_effects["Group"]==g)&(df_effects["Biomarker"]==bio)]) > 0
              and not np.isnan(df_effects.loc[(df_effects["Group"]==g)&
                                              (df_effects["Biomarker"]==bio),
                                              "Rank_Biserial_r"].values[0])]
    r_max = max(r_vals) if r_vals else np.nan

    dir_str = " / ".join(f"Grp {g}: {d}" for g, d in dirs.items())
    grp_str = ", ".join(sig_grps)
    interp  = (f"{bio} changed significantly in Group{'s' if len(sig_grps)>1 else ''} "
               f"{grp_str} (LOAM) but NOT in the placebo group — consistent with a "
               f"true intervention effect. Direction: {dir_str}.")

    key_rows.append(dict(
        Biomarker=bio,
        Condition="True intervention effect (sig in active, not placebo)",
        Sig_Groups=grp_str,
        Direction=dir_str,
        Max_Effect_r=r_max,
        Effect_Class=classify_effect(r_max),
        Interpretation=interp,
    ))

# Condition (b): between-group sig with active > placebo
for _, row in df_between[df_between["Flag_ActiveVsPlacebo"] != "No"].iterrows():
    bio      = row["Biomarker"]
    flag_str = row["Flag_ActiveVsPlacebo"]
    if any(d["Biomarker"] == bio for d in key_rows):
        continue

    # Collect pairwise rank-biserial r values for all flagged pairs
    r_vals = []
    pair_details = []
    for pair_label, p_col, p_adj_col in [
            ("A vs B", "Dunn_AvsB_p", "Dunn_AvsB_p_adj"),
            ("C vs B", "Dunn_CvsB_p", "Dunn_CvsB_p_adj"),
            ("A vs C", "Dunn_AvsC_p", "Dunn_AvsC_p_adj")]:
        p_adj = row[p_adj_col]
        if np.isnan(p_adj) or p_adj >= 0.05:
            continue
        # Look up pairwise r in df_effects
        match = df_effects[(df_effects["Biomarker"] == bio) &
                           (df_effects["Source"].str.contains(
                               pair_label.replace(" vs ", " vs "), regex=False))]
        if len(match) and not np.isnan(match["Rank_Biserial_r"].values[0]):
            r = float(match["Rank_Biserial_r"].values[0])
            r_vals.append(abs(r))
            pair_details.append(f"{pair_label}: r={r:.3f} ({classify_effect(r)}), adj-p={p_adj:.4f}")

    r_max      = max(r_vals) if r_vals else np.nan
    r_max_sign = ([match["Rank_Biserial_r"].values[0]
                   for pair_label, p_adj_col in [("A vs B","Dunn_AvsB_p_adj"),
                                                  ("C vs B","Dunn_CvsB_p_adj"),
                                                  ("A vs C","Dunn_AvsC_p_adj")]
                   if not np.isnan(row[p_adj_col]) and row[p_adj_col] < 0.05
                   for match in [df_effects[(df_effects["Biomarker"]==bio)&
                                            (df_effects["Source"].str.contains(pair_label))]]
                   if len(match) and not np.isnan(match["Rank_Biserial_r"].values[0])]
                  or [np.nan])
    r_best = float(r_max_sign[0]) if r_max_sign[0] is not np.nan else np.nan

    kw_q_str = f"{row['KW_p_BH']:.3f}" if not np.isnan(row["KW_p_BH"]) else "n/a"
    interp = (f"{bio}: Delta values differ significantly between groups "
              f"(KW p={row['KW_p_raw']:.4f}, BH-q={kw_q_str}). "
              f"Active vs placebo — {flag_str}. "
              + ("Pairwise: " + "; ".join(pair_details) if pair_details else ""))

    key_rows.append(dict(
        Biomarker=bio,
        Condition="Between-group difference (active ≠ placebo)",
        Sig_Groups=flag_str,
        Direction="See Between_Group_Tests sheet",
        Max_Effect_r=r_max,
        Effect_Class=classify_effect(r_max),
        Interpretation=interp,
    ))

df_key = (pd.DataFrame(key_rows).sort_values("Max_Effect_r", ascending=False)
          .reset_index(drop=True) if key_rows else
          pd.DataFrame(columns=["Biomarker","Condition","Sig_Groups","Direction",
                                 "Max_Effect_r","Effect_Class","Interpretation"]))
print(f"  Key findings: {len(df_key)}")

# ─────────────────────────────────────────────
# STEP 7 — Responder_Classification
# ─────────────────────────────────────────────
print("Step 7: Responder classification …")

pid_grp = paired.drop_duplicates("ParticipantID").set_index("ParticipantID")["Group"]

def get_bio(pid, bio_name, col):
    row = paired[(paired["ParticipantID"]==pid)&(paired["Biomarker"]==bio_name)]
    return row[col].values[0] if len(row) else np.nan

resp_rows = []
for pid in paired["ParticipantID"].unique():
    grp = pid_grp.get(pid, "Unknown")

    homa_d0  = get_bio(pid, "HOMA-IR", "Day0_Value")
    homa_d30 = get_bio(pid, "HOMA-IR", "Day30_Value")
    homa_pct = get_bio(pid, "HOMA-IR", "Pct_Change")
    homa_del = get_bio(pid, "HOMA-IR", "Delta")
    homa_r   = ("Responder" if not np.isnan(homa_pct) and homa_pct <= -10
                else ("Non-Responder" if not np.isnan(homa_pct) else "Missing"))

    crp_d0   = get_bio(pid, "hs-CRP", "Day0_Value")
    crp_d30  = get_bio(pid, "hs-CRP", "Day30_Value")
    crp_pct  = get_bio(pid, "hs-CRP", "Pct_Change")
    crp_del  = get_bio(pid, "hs-CRP", "Delta")
    crp_r    = ("Responder" if not np.isnan(crp_pct) and crp_pct <= -10
                else ("Non-Responder" if not np.isnan(crp_pct) else "Missing"))

    chol_del = get_bio(pid, "Cholesterol, Total", "Delta")

    resp_rows.append(dict(
        ParticipantID=pid, Group=grp,
        HOMA_IR_Day0=homa_d0,  HOMA_IR_Day30=homa_d30,
        HOMA_IR_PctChange=homa_pct, HOMA_IR_Delta=homa_del, HOMA_IR_Responder=homa_r,
        hsCRP_Day0=crp_d0,     hsCRP_Day30=crp_d30,
        hsCRP_PctChange=crp_pct, hsCRP_Delta=crp_del, hsCRP_Responder=crp_r,
        Chol_Delta=chol_del,
        Composite_Zscore=np.nan, Composite_Responder="",
    ))

df_resp = pd.DataFrame(resp_rows)

# Z-score each anchor delta across all participants, then average
for col in ["HOMA_IR_Delta", "hsCRP_Delta", "Chol_Delta"]:
    v = df_resp[col].values.astype(float)
    mu, sd = np.nanmean(v), np.nanstd(v)
    df_resp[col + "_z"] = (v - mu) / sd if sd > 0 else np.nan

df_resp["Composite_Zscore"] = df_resp[
    ["HOMA_IR_Delta_z", "hsCRP_Delta_z", "Chol_Delta_z"]
].mean(axis=1)

df_resp["Composite_Responder"] = df_resp["Composite_Zscore"].apply(
    lambda z: "Responder" if not np.isnan(z) and z < 0 else
              ("Non-Responder" if not np.isnan(z) else "Missing"))

def completeness(row):
    avail = sum(1 for x in [row["HOMA_IR_PctChange"],
                             row["hsCRP_PctChange"],
                             row["Chol_Delta"]]
                if not np.isnan(x))
    return "Insufficient data" if avail < 2 else "Sufficient"

df_resp["Data_Completeness"] = df_resp.apply(completeness, axis=1)

df_resp_out = df_resp[[
    "ParticipantID","Group",
    "HOMA_IR_Day0","HOMA_IR_Day30","HOMA_IR_PctChange","HOMA_IR_Responder",
    "hsCRP_Day0","hsCRP_Day30","hsCRP_PctChange","hsCRP_Responder",
    "Composite_Zscore","Composite_Responder","Data_Completeness",
]].copy()
df_resp_out.columns = [
    "ParticipantID","Group",
    "HOMA-IR_Day0","HOMA-IR_Day30","HOMA-IR_PctChange","HOMA-IR_Responder",
    "hsCRP_Day0","hsCRP_Day30","hsCRP_PctChange","hsCRP_Responder",
    "Composite_Zscore","Composite_Responder","Data_Completeness",
]

# ─────────────────────────────────────────────
# STEP 8 — Responder_Rates
# ─────────────────────────────────────────────
print("Step 8: Responder rates …")

# Merge responder cols back onto a working frame
df_r8 = df_resp_out.copy()

rate_rows = []
for rd, rc in [("HOMA-IR (≥10% decrease)",  "HOMA-IR_Responder"),
               ("hs-CRP (≥10% decrease)",   "hsCRP_Responder"),
               ("Composite Z-score < 0",     "Composite_Responder")]:
    for g1, g2 in [("A","B"), ("C","B"), ("A","C")]:
        r1,nr1,pct1, r2,nr2,pct2, OR, ci_l,ci_h, p = fisher_pair(df_r8, rc, g1, g2)
        rate_rows.append({
            "Responder_Definition": rd,
            "Group_Comparison":     f"{g1} vs {g2}",
            f"Grp_{g1}_Resp_N":     r1,
            f"Grp_{g1}_NonResp_N":  nr1,
            f"Grp_{g1}_Resp_Pct":   round(pct1,1) if not np.isnan(pct1) else np.nan,
            f"Grp_{g2}_Resp_N":     r2,
            f"Grp_{g2}_NonResp_N":  nr2,
            f"Grp_{g2}_Resp_Pct":   round(pct2,1) if not np.isnan(pct2) else np.nan,
            "Odds_Ratio":           OR,
            "OR_CI95_Low":          ci_l,
            "OR_CI95_High":         ci_h,
            "p_value":              p,
        })

df_rates = pd.DataFrame(rate_rows)

# Sensitivity analysis: HOMA-IR at –5 % and –15 %
sens_rows = []
for cutoff in [-5, -15]:
    col = f"HOMA-IR_Resp_{abs(cutoff)}pct"
    df_r8[col] = df_r8["HOMA-IR_PctChange"].apply(
        lambda x: "Responder" if not np.isnan(float(x)) and float(x) <= cutoff
                  else "Non-Responder")
    for grp in ["A","B","C"]:
        gdf  = df_r8[df_r8["Group"] == grp]
        nr   = int((gdf[col] == "Responder").sum())
        nnr  = int((gdf[col] == "Non-Responder").sum())
        ntot = nr + nnr
        sens_rows.append({
            "Cutoff":          f"{cutoff}%",
            "Group":           grp,
            "N_Responders":    nr,
            "N_NonResponders": nnr,
            "Responder_Pct":   round(100*nr/ntot,1) if ntot else np.nan,
        })

df_sens = pd.DataFrame(sens_rows)

# ─────────────────────────────────────────────
# STEP 9 — Responder_Profiles
# ─────────────────────────────────────────────
print("Step 9: Responder profiles …")

resp_map = df_resp_out.set_index("ParticipantID")["Composite_Responder"].to_dict()
paired["Composite_Responder"] = paired["ParticipantID"].map(resp_map)

prof_rows = []
for bio in paired["Biomarker"].unique():
    bdf = paired[paired["Biomarker"] == bio]
    R   = bdf[bdf["Composite_Responder"] == "Responder"]
    NR  = bdf[bdf["Composite_Responder"] == "Non-Responder"]

    rd0 = R["Day0_Value"].dropna().values
    nd0 = NR["Day0_Value"].dropna().values
    if len(rd0) >= 3 and len(nd0) >= 3:
        try:    _, pb = mannwhitneyu(rd0, nd0, alternative="two-sided")
        except: pb = np.nan
    else:       pb = np.nan

    rde = R["Delta"].dropna().values
    nde = NR["Delta"].dropna().values
    if len(rde) >= 3 and len(nde) >= 3:
        try:    _, pd_ = mannwhitneyu(rde, nde, alternative="two-sided")
        except: pd_ = np.nan
    else:       pd_ = np.nan

    prof_rows.append(dict(
        Biomarker=bio,
        N_Responders=len(R), N_NonResponders=len(NR),
        Resp_Median_Day0=float(np.median(rd0)) if len(rd0) else np.nan,
        NonResp_Median_Day0=float(np.median(nd0)) if len(nd0) else np.nan,
        p_baseline=pb, q_baseline=np.nan,
        Resp_Median_Delta=float(np.median(rde)) if len(rde) else np.nan,
        NonResp_Median_Delta=float(np.median(nde)) if len(nde) else np.nan,
        p_delta=pd_, q_delta=np.nan,
        Candidate_Predictive_Biomarker="No",
    ))

df_prof = pd.DataFrame(prof_rows)

mask_b = df_prof["p_baseline"].notna()
if mask_b.sum():
    df_prof.loc[mask_b, "q_baseline"] = bh_correct(df_prof.loc[mask_b, "p_baseline"].values)

mask_d = df_prof["p_delta"].notna()
if mask_d.sum():
    df_prof.loc[mask_d, "q_delta"] = bh_correct(df_prof.loc[mask_d, "p_delta"].values)

df_prof["Candidate_Predictive_Biomarker"] = df_prof.apply(
    lambda r: "Yes ★" if (not np.isnan(r["q_baseline"]) and r["q_baseline"] < 0.05 and
                          not np.isnan(r["q_delta"])    and r["q_delta"]    < 0.05)
              else "No", axis=1)

df_prof = df_prof.sort_values("Biomarker").reset_index(drop=True)
cand = (df_prof["Candidate_Predictive_Biomarker"] == "Yes ★").sum()
print(f"  Candidate predictive biomarkers: {cand}")

# ─────────────────────────────────────────────
# WRITE EXCEL
# ─────────────────────────────────────────────
print(f"\nWriting Excel → {EXCEL_OUT}")

with pd.ExcelWriter(EXCEL_OUT, engine="openpyxl") as writer:

    # 1 — Paired_Data
    (paired[["ParticipantID","Group","Biomarker","Units",
             "Day0_Value","Day30_Value","Delta","Pct_Change"]]
     .to_excel(writer, sheet_name="Paired_Data", index=False))

    # 2 — Summary_Stats
    df_summary.to_excel(writer, sheet_name="Summary_Stats", index=False)

    # 3 — Within_Group_Tests
    df_within.to_excel(writer, sheet_name="Within_Group_Tests", index=False)

    # 4 — Between_Group_Tests
    df_between.to_excel(writer, sheet_name="Between_Group_Tests", index=False)

    # 5 — Effect_Sizes
    df_effects.to_excel(writer, sheet_name="Effect_Sizes", index=False)

    # 6 — Key_Findings
    df_key.to_excel(writer, sheet_name="Key_Findings", index=False)

    # 7 — Responder_Classification
    df_resp_out.to_excel(writer, sheet_name="Responder_Classification", index=False)

    # 8 — Responder_Rates  (main table + sensitivity below)
    sheet_name = "Responder_Rates"
    df_rates.to_excel(writer, sheet_name=sheet_name, index=False, startrow=0)
    ws = writer.sheets[sheet_name]
    sep_row = len(df_rates) + 2          # 0-indexed + 1 header + 1 blank
    ws.cell(row=sep_row + 1, column=1,
            value="HOMA-IR Sensitivity Analysis (alternative cut-offs)")
    df_sens.to_excel(writer, sheet_name=sheet_name, index=False,
                     startrow=sep_row + 1)

    # 9 — Responder_Profiles
    df_prof.to_excel(writer, sheet_name="Responder_Profiles", index=False)

# ─────────────────────────────────────────────
# FINAL SUMMARY
# ─────────────────────────────────────────────
print("\n" + "="*55)
print("  GRASP TRIAL — ANALYSIS COMPLETE")
print("="*55)
print(f"  Biomarkers analysed   : {paired['Biomarker'].nunique()}")
print(f"  Participants with pairs: {paired['ParticipantID'].nunique()}")
print(f"  Within-group sig (q<.05): {(df_within['Significant_q05']=='Yes').sum()}")
kw_sig = int((df_between["KW_p_BH"] < 0.05).sum()) if df_between["KW_p_BH"].notna().any() else 0
print(f"  Between-group sig (q<.05): {kw_sig}")
print(f"  Key findings          : {len(df_key)}")
print(f"  Candidate pred. biom. : {cand}")
print(f"\n  Excel saved → {EXCEL_OUT}")
print("="*55)
