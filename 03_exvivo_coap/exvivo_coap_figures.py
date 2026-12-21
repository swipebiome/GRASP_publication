"""
Ex vivo Colon-on-a-Plate (CoaP) figure generation — GRASP trial.

Regenerates the ex vivo fermentation and microbial community figures from the
ProDigest raw data exports (study P1854), for both the healthy and the
ulcerative colitis (UC) donor cohorts.

Figures produced
----------------
  Fig 1  / Fig 16  pH kinetics (0, 6, 24, 48 h)                     Healthy / UC
  Fig 2  / Fig 17  Gas production, absolute + % vs NC               Healthy / UC
  Fig 3  / Fig 18  SCFA absolute (acetate, propionate, butyrate)    Healthy / UC
  Fig 4  / Fig 19  SCFA % difference vs NC at 0-48 h                Healthy / UC
  Fig 5  / Fig 20  Lactate, absolute + % vs NC                      Healthy / UC
  Fig 6            Proteolytic markers (BCFA, NH4), abs + %         Healthy
  Fig 21 / Fig 22  Proteolytic markers, absolute / %                UC
  Fig 7  / Fig 23  Alpha diversity (Chao1, Pielou, Shannon)         Healthy / UC
  Fig 8  / Fig 24  Beta diversity, PCA (Aitchison)                  Healthy / UC
  Fig 9  / Fig 25  Beta diversity, DAPC                             Healthy / UC
  Fig 10 / Fig 26  MaAsLin3 differential abundance, genus level     Healthy / UC
  Fig 11 / Fig 27  MaAsLin3 differential abundance, species level   Healthy / UC

Statistics
----------
Treatment versus negative control (NC) comparisons are paired across the six
donors of a cohort. Normality of the paired differences is assessed with the
Shapiro-Wilk test; a paired two-sided t-test is used when normality holds and a
Wilcoxon signed-rank test otherwise. Percentage-difference panels test the
per-donor percentage change against zero with a one-sample Wilcoxon signed-rank
test. Asterisks on the figures mark p < 0.05.

Input data
----------
Set COAP_DIR to the directory holding the ProDigest exports:
  P1854_RawData_Activity.xlsx        fermentation parameters
  P1854_RawData_Metagenomics.xlsx    shotgun counts, taxonomy, sample metadata
  P1854_PCA_Healthy.xlsx             PCA ordination coordinates
  P1854_PCA_UC.xlsx
  P1854_DAPC_Healthy.xlsx            DAPC ordination coordinates
  P1854_DAPC_UC.xlsx
  mod-*_Healthy_Genus.xlsx           MaAsLin3 outputs
  mod-*_Healthy_spp.xlsx
  mod-*_UC_Genus.xlsx
  mod-*_UC_Species.xlsx

Usage
-----
  python exvivo_coap_figures.py --input /path/to/prodigest --output /path/to/figures
"""

import argparse
import glob
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter
from scipy.stats import shapiro, ttest_rel, wilcoxon

# ──────────────────────────────────────────────────────────────────────
# Presentation constants
# ──────────────────────────────────────────────────────────────────────
TIMEFRAME_COLOUR = {"0-6h": "#89b4e8", "0-24h": "#e88a8a", "0-48h": "#88c48e"}
TIMEPOINT_COLOUR = {"0h": "#dedede", "6h": "#89b4e8", "24h": "#e88a8a", "48h": "#88c48e"}
TREATMENT_COLOUR = {"NC": "#1b9e77", "LOAM": "#d95f02", "Inulin": "#7570b3"}

TIMEFRAMES = ["0-6h", "0-24h", "0-48h"]
TIMEPOINTS = ["0h", "6h", "24h", "48h"]
TREATMENTS = ["NC", "LOAM", "Inulin"]

DONOR_MARKER = {
    "Donor A": "o", "Donor B": "s", "Donor C": "^",
    "Donor D": "D", "Donor E": "+", "Donor F": "P",
}

ALPHA = 0.05

# The activity workbook holds two stacked blocks. Rows 2-37 carry the kinetic
# timepoint readings (used here for pH); rows 41-76 carry ProDigest's
# pre-computed cumulative values over each incubation interval.
KINETIC_ROWS = range(2, 38)
CUMULATIVE_ROWS = range(41, 77)
PH_COLUMNS = {"0h": 4, "6h": 5, "24h": 6, "48h": 7}

# Column index of each metric's 0-6h / 0-24h / 0-48h value in the second block.
CUMULATIVE_COLUMNS = {
    "Gas (kPa)":       {"0-6h": 8,  "0-24h": 9,  "0-48h": 10},
    "Acetate (mM)":    {"0-6h": 11, "0-24h": 12, "0-48h": 13},
    "Propionate (mM)": {"0-6h": 14, "0-24h": 15, "0-48h": 16},
    "Butyrate (mM)":   {"0-6h": 17, "0-24h": 18, "0-48h": 19},
    "BCFA (mM)":       {"0-6h": 20, "0-24h": 21, "0-48h": 22},
    "Lactate (mM)":    {"0-6h": 23, "0-24h": 24, "0-48h": 25},
    "NH4 (mg/L)":      {"0-6h": 26, "0-24h": 27, "0-48h": 28},
}

plt.rcParams.update({"font.family": "sans-serif", "font.size": 10})


# ──────────────────────────────────────────────────────────────────────
# Parsing
# ──────────────────────────────────────────────────────────────────────
def coerce_value(raw):
    """Return a float, halving the limit for '<LoQ'-style cells, else None."""
    if pd.isna(raw):
        return None
    try:
        return float(raw)
    except (TypeError, ValueError):
        pass
    text = str(raw).strip()
    if text.startswith("<"):
        try:
            return float(text.lstrip("<").strip()) / 2
        except ValueError:
            return None
    return None


def condition_to_treatment(condition):
    """Map a ProDigest condition label onto a treatment arm. PC denotes inulin."""
    if condition.endswith("_NC"):
        return "NC"
    if condition.endswith("_LOAM"):
        return "LOAM"
    if condition.endswith("_PC"):
        return "Inulin"
    return None


def normalise_treatment(label):
    text = str(label).strip()
    if text in ("NC", "Blank", "Untreated"):
        return "NC"
    if "LOAM" in text.upper():
        return "LOAM"
    if text.upper() in ("PC", "INULIN") or "Inul" in text:
        return "Inulin"
    return text


def parse_ph(activity):
    """Long-format pH readings at each kinetic timepoint."""
    records = []
    for row in KINETIC_ROWS:
        condition = activity.iat[row, 1]
        if pd.isna(condition):
            continue
        treatment = condition_to_treatment(str(condition))
        if treatment is None:
            continue
        cohort = "Healthy" if "Healthy" in str(condition) else "UC"
        donor = str(activity.iat[row, 3]).strip()
        for timepoint, column in PH_COLUMNS.items():
            value = coerce_value(activity.iat[row, column])
            if value is not None:
                records.append({
                    "cohort": cohort, "donor": donor, "treatment": treatment,
                    "timepoint": timepoint, "value": value,
                })
    return pd.DataFrame(records)


def parse_cumulative(activity):
    """Long-format cumulative metabolite and gas values per incubation interval."""
    records = []
    for row in CUMULATIVE_ROWS:
        condition = activity.iat[row, 1]
        if pd.isna(condition):
            continue
        treatment = condition_to_treatment(str(condition))
        if treatment is None:
            continue
        cohort = "Healthy" if "Healthy" in str(condition) else "UC"
        donor = str(activity.iat[row, 3]).strip()
        for metric, columns in CUMULATIVE_COLUMNS.items():
            for timeframe, column in columns.items():
                value = coerce_value(activity.iat[row, column])
                if value is not None:
                    records.append({
                        "cohort": cohort, "donor": donor, "treatment": treatment,
                        "metric": metric, "timeframe": timeframe, "value": value,
                    })
    return pd.DataFrame(records)


# ──────────────────────────────────────────────────────────────────────
# Statistics
# ──────────────────────────────────────────────────────────────────────
def paired_pvalue(treated, control):
    """Paired t-test where the differences are normal, Wilcoxon otherwise."""
    treated = np.asarray(treated, dtype=float)
    control = np.asarray(control, dtype=float)
    if len(treated) < 3 or len(treated) != len(control):
        return np.nan
    differences = treated - control
    if np.all(differences == 0):
        return np.nan
    try:
        if shapiro(differences).pvalue > ALPHA:
            return ttest_rel(treated, control).pvalue
        return wilcoxon(treated, control).pvalue
    except ValueError:
        return np.nan


def one_sample_pvalue(values):
    """One-sample Wilcoxon signed-rank test against zero."""
    values = np.asarray(values, dtype=float)
    values = values[~np.isnan(values)]
    if len(values) < 3 or np.all(values == 0):
        return np.nan
    try:
        return wilcoxon(values).pvalue
    except ValueError:
        return np.nan


def percentage_versus_control(data, metric, cohort, timeframes):
    """Per-donor percentage difference from the negative control."""
    rows = []
    for donor in data.donor.unique():
        for treatment in ("LOAM", "Inulin"):
            for timeframe in timeframes:
                selector = (
                    (data.cohort == cohort) & (data.donor == donor)
                    & (data.metric == metric) & (data.timeframe == timeframe)
                )
                control = data[selector & (data.treatment == "NC")]
                treated = data[selector & (data.treatment == treatment)]
                if control.empty or treated.empty:
                    continue
                baseline = control.iloc[0]["value"]
                if baseline == 0:
                    continue
                change = treated.iloc[0]["value"] - baseline
                rows.append({
                    "donor": donor, "treatment": treatment, "timeframe": timeframe,
                    "pct": 100.0 * change / abs(baseline),
                })
    return pd.DataFrame(rows)


# ──────────────────────────────────────────────────────────────────────
# Shared drawing helpers
# ──────────────────────────────────────────────────────────────────────
def style_box(box, colour):
    box.set_facecolor(colour)
    box.set_edgecolor("black")


def draw_box(ax, values, position, width, colour):
    artists = ax.boxplot(
        [values], positions=[position], widths=width, patch_artist=True,
        medianprops=dict(color="grey", lw=1.0), showmeans=True,
        meanprops=dict(marker="o", markerfacecolor="black",
                       markeredgecolor="black", markersize=5),
        flierprops=dict(marker=""),
    )
    style_box(artists["boxes"][0], colour)


def scatter_donors(ax, position, frame, column):
    for _, row in frame.iterrows():
        value = row[column]
        if pd.notna(value):
            ax.scatter(position, value, marker=DONOR_MARKER.get(row["donor"], "o"),
                       s=32, color="black", zorder=3)


def mark_significance(ax, position, values, pvalue):
    if pd.isna(pvalue) or pvalue >= ALPHA or len(values) == 0:
        return
    top = max(values)
    ax.text(position, top + abs(top) * 0.07 + 0.5, "*",
            ha="center", va="bottom", fontsize=14, fontweight="bold")


def plot_absolute(ax, data, metric, cohort, ylabel, add_zero_line=False):
    """Boxes grouped by treatment, one box per incubation interval."""
    width = 0.22
    for group_index, treatment in enumerate(TREATMENTS):
        for timeframe_index, timeframe in enumerate(TIMEFRAMES):
            position = group_index + (timeframe_index - 1) * (width + 0.02)
            subset = data[
                (data.cohort == cohort) & (data.treatment == treatment)
                & (data.metric == metric) & (data.timeframe == timeframe)
            ]
            values = subset["value"].values
            if len(values) == 0:
                continue
            draw_box(ax, values, position, width, TIMEFRAME_COLOUR[timeframe])
            scatter_donors(ax, position, subset, "value")
            if treatment != "NC":
                control = data[
                    (data.cohort == cohort) & (data.treatment == "NC")
                    & (data.metric == metric) & (data.timeframe == timeframe)
                ].sort_values("donor")["value"].values
                treated = subset.sort_values("donor")["value"].values
                mark_significance(ax, position, values,
                                  paired_pvalue(treated, control))
    if add_zero_line:
        ax.axhline(0, color="black", lw=0.6, ls="--")
    ax.set_xticks(range(len(TREATMENTS)))
    ax.set_xticklabels(TREATMENTS)
    ax.set_xlabel("Treatment")
    ax.set_ylabel(ylabel)
    ax.grid(True, alpha=0.3, axis="y")
    ax.set_axisbelow(True)


def plot_percentage(ax, data, metric, cohort, ylabel, timeframes=None):
    """Percentage difference from the negative control, LOAM and inulin only."""
    timeframes = timeframes or TIMEFRAMES
    percentages = percentage_versus_control(data, metric, cohort, timeframes)
    if percentages.empty:
        return
    width = 0.22
    ax.axhline(0, color="black", lw=0.8, ls="--")
    for group_index, treatment in enumerate(("LOAM", "Inulin")):
        for timeframe_index, timeframe in enumerate(timeframes):
            offset = (timeframe_index - (len(timeframes) - 1) / 2) * (width + 0.02)
            position = group_index + offset
            subset = percentages[
                (percentages.treatment == treatment)
                & (percentages.timeframe == timeframe)
            ]
            values = subset["pct"].dropna().values
            if len(values) == 0:
                continue
            draw_box(ax, values, position, width, TIMEFRAME_COLOUR[timeframe])
            scatter_donors(ax, position, subset, "pct")
            mark_significance(ax, position, values, one_sample_pvalue(values))
    ax.set_xticks(range(2))
    ax.set_xticklabels(["LOAM", "Inulin"])
    ax.set_xlabel("Treatment")
    ax.set_ylabel(ylabel)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{int(y)}%"))
    ax.grid(True, alpha=0.3, axis="y")
    ax.set_axisbelow(True)


def timeframe_handles(timeframes=None):
    timeframes = timeframes or TIMEFRAMES
    return [mpatches.Patch(facecolor=TIMEFRAME_COLOUR[t], edgecolor="black", label=t)
            for t in timeframes]


def donor_handles():
    return [Line2D([0], [0], marker=marker, color="w", markerfacecolor="black",
                   markeredgecolor="black", markersize=8, label=donor)
            for donor, marker in DONOR_MARKER.items()]


def add_side_legends(fig, timeframes=None):
    fig.legend(handles=timeframe_handles(timeframes), title="Timepoint",
               loc="center left", bbox_to_anchor=(0.92, 0.72), frameon=False)
    fig.legend(handles=donor_handles(), title="Donor",
               loc="center left", bbox_to_anchor=(0.92, 0.35), frameon=False)


def save(fig, output_dir, filename):
    path = os.path.join(output_dir, filename)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  wrote {filename}")


# ──────────────────────────────────────────────────────────────────────
# Fermentation figures
# ──────────────────────────────────────────────────────────────────────
def figure_ph(ph_data, cohort, number, output_dir):
    fig, ax = plt.subplots(figsize=(8, 5))
    width = 0.18
    for group_index, treatment in enumerate(TREATMENTS):
        for timepoint_index, timepoint in enumerate(TIMEPOINTS):
            position = group_index + (timepoint_index - 1.5) * (width + 0.02)
            subset = ph_data[
                (ph_data.cohort == cohort) & (ph_data.treatment == treatment)
                & (ph_data.timepoint == timepoint)
            ]
            values = subset["value"].values
            if len(values) == 0:
                continue
            draw_box(ax, values, position, width, TIMEPOINT_COLOUR[timepoint])
            scatter_donors(ax, position, subset, "value")
            if treatment != "NC":
                control = ph_data[
                    (ph_data.cohort == cohort) & (ph_data.treatment == "NC")
                    & (ph_data.timepoint == timepoint)
                ].sort_values("donor")["value"].values
                treated = subset.sort_values("donor")["value"].values
                pvalue = paired_pvalue(treated, control)
                if not pd.isna(pvalue) and pvalue < ALPHA:
                    ax.text(position, max(values) + 0.05, "*", ha="center",
                            va="bottom", fontsize=13, fontweight="bold")
    ax.set_xticks(range(len(TREATMENTS)))
    ax.set_xticklabels(TREATMENTS)
    ax.set_xlabel("Treatment")
    ax.set_ylabel("pH")
    ax.grid(True, alpha=0.3, axis="y")
    ax.set_axisbelow(True)

    timepoint_patches = [
        mpatches.Patch(facecolor=TIMEPOINT_COLOUR[t], edgecolor="black", label=t)
        for t in TIMEPOINTS
    ]
    fig.legend(handles=timepoint_patches, title="Timepoint", loc="center left",
               bbox_to_anchor=(0.92, 0.70), frameon=False)
    fig.legend(handles=donor_handles(), title="Donor", loc="center left",
               bbox_to_anchor=(0.92, 0.35), frameon=False)
    fig.suptitle(f"Figure {number} — pH ({cohort} cohort, n=6)", fontweight="bold")
    fig.tight_layout(rect=[0, 0, 0.9, 0.96])
    save(fig, output_dir, f"Fig_{number:02d}_pH_{cohort}.png")


def figure_gas(cumulative, cohort, number, output_dir):
    fig, (upper, lower) = plt.subplots(2, 1, figsize=(8, 10))
    plot_absolute(upper, cumulative, "Gas (kPa)", cohort, "Gas (kPa)")
    plot_percentage(lower, cumulative, "Gas (kPa)", cohort, "Gas ((TR-NC)/NC)")
    add_side_legends(fig)
    fig.suptitle(f"Figure {number} — Gas production ({cohort} cohort, n=6)",
                 fontweight="bold")
    fig.tight_layout(rect=[0, 0, 0.9, 0.96])
    save(fig, output_dir, f"Fig_{number:02d}_Gas_{cohort}.png")


def figure_scfa_absolute(cumulative, cohort, number, output_dir):
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    plot_absolute(axes[0, 0], cumulative, "Acetate (mM)", cohort, "Acetate (mM)")
    plot_absolute(axes[0, 1], cumulative, "Propionate (mM)", cohort, "Propionate (mM)")
    plot_absolute(axes[1, 0], cumulative, "Butyrate (mM)", cohort, "Butyrate (mM)")
    axes[1, 1].axis("off")
    axes[1, 1].legend(handles=timeframe_handles() + donor_handles(),
                      title="Timepoint / Donor", loc="center",
                      frameon=False, ncol=2)
    fig.suptitle(f"Figure {number} — SCFA production ({cohort} cohort, n=6)",
                 fontweight="bold")
    fig.tight_layout()
    save(fig, output_dir, f"Fig_{number:02d}_SCFA_abs_{cohort}.png")


def figure_scfa_percentage(cumulative, cohort, number, output_dir):
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    endpoint = ["0-48h"]
    plot_percentage(axes[0, 0], cumulative, "Acetate (mM)", cohort,
                    "Acetate ((TR-NC)/NC)", endpoint)
    plot_percentage(axes[0, 1], cumulative, "Propionate (mM)", cohort,
                    "Propionate ((TR-NC)/NC)", endpoint)
    plot_percentage(axes[1, 0], cumulative, "Butyrate (mM)", cohort,
                    "Butyrate ((TR-NC)/NC)", endpoint)
    axes[1, 1].axis("off")
    axes[1, 1].legend(handles=timeframe_handles(endpoint) + donor_handles(),
                      title="Timepoint / Donor", loc="center",
                      frameon=False, ncol=2)
    fig.suptitle(
        f"Figure {number} — SCFA percentage difference versus NC at 48 h "
        f"({cohort} cohort)", fontweight="bold")
    fig.tight_layout()
    save(fig, output_dir, f"Fig_{number:02d}_SCFA_pct_{cohort}.png")


def figure_lactate(cumulative, cohort, number, output_dir):
    fig, (upper, lower) = plt.subplots(2, 1, figsize=(8, 10))
    plot_absolute(upper, cumulative, "Lactate (mM)", cohort, "Lactate (mM)")
    plot_percentage(lower, cumulative, "Lactate (mM)", cohort,
                    "Lactate ((TR-NC)/NC)", ["0-6h"])
    add_side_legends(fig)
    fig.suptitle(f"Figure {number} — Lactate production ({cohort} cohort, n=6)",
                 fontweight="bold")
    fig.tight_layout(rect=[0, 0, 0.9, 0.96])
    save(fig, output_dir, f"Fig_{number:02d}_Lactate_{cohort}.png")


def figure_proteolytic_combined(cumulative, cohort, number, output_dir):
    """Absolute values on the top row, percentage difference beneath."""
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    plot_absolute(axes[0, 0], cumulative, "BCFA (mM)", cohort, "BCFA (mM)")
    plot_absolute(axes[0, 1], cumulative, "NH4 (mg/L)", cohort, "NH4 (mg/L)")
    plot_percentage(axes[1, 0], cumulative, "BCFA (mM)", cohort,
                    "BCFA ((TR-NC)/NC)", ["0-48h"])
    plot_percentage(axes[1, 1], cumulative, "NH4 (mg/L)", cohort,
                    "NH4 ((TR-NC)/NC)", ["0-48h"])
    add_side_legends(fig)
    fig.suptitle(
        f"Figure {number} — Proteolytic markers (BCFA, NH4), {cohort} cohort",
        fontweight="bold")
    fig.tight_layout(rect=[0, 0, 0.9, 0.96])
    save(fig, output_dir, f"Fig_{number:02d}_BCFA_NH4_{cohort}.png")


def figure_proteolytic_absolute(cumulative, cohort, number, output_dir):
    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 5))
    plot_absolute(left, cumulative, "BCFA (mM)", cohort, "BCFA (mM)")
    plot_absolute(right, cumulative, "NH4 (mg/L)", cohort, "NH4 (mg/L)")
    add_side_legends(fig)
    fig.suptitle(
        f"Figure {number} — Proteolytic markers, absolute ({cohort} cohort)",
        fontweight="bold")
    fig.tight_layout(rect=[0, 0, 0.9, 0.95])
    save(fig, output_dir, f"Fig_{number:02d}_BCFA_NH4_abs_{cohort}.png")


def figure_proteolytic_percentage(cumulative, cohort, number, output_dir):
    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 5))
    endpoint = ["0-48h"]
    plot_percentage(left, cumulative, "BCFA (mM)", cohort,
                    "BCFA ((TR-NC)/NC)", endpoint)
    plot_percentage(right, cumulative, "NH4 (mg/L)", cohort,
                    "NH4 ((TR-NC)/NC)", endpoint)
    fig.legend(handles=timeframe_handles(endpoint), title="Timepoint",
               loc="center left", bbox_to_anchor=(0.92, 0.65), frameon=False)
    fig.legend(handles=donor_handles(), title="Donor", loc="center left",
               bbox_to_anchor=(0.92, 0.35), frameon=False)
    fig.suptitle(
        f"Figure {number} — Proteolytic markers, percentage difference versus NC "
        f"at 48 h ({cohort} cohort)", fontweight="bold")
    fig.tight_layout(rect=[0, 0, 0.9, 0.95])
    save(fig, output_dir, f"Fig_{number:02d}_BCFA_NH4_pct_{cohort}.png")


# ──────────────────────────────────────────────────────────────────────
# Microbial community figures
# ──────────────────────────────────────────────────────────────────────
def chao1(counts):
    observed = counts[counts > 0]
    richness = len(observed)
    singletons = int((observed == 1).sum())
    doubletons = int((observed == 2).sum())
    return richness + (singletons * (singletons - 1)) / (2 * (doubletons + 1))


def shannon_and_pielou(counts):
    observed = counts[counts > 0]
    if len(observed) < 2:
        return 0.0, 0.0
    proportions = observed / observed.sum()
    shannon = float(-np.sum(proportions * np.log(proportions)))
    return shannon, shannon / np.log(len(observed))


def compute_alpha_diversity(coap_dir):
    """Alpha diversity per sample from the 48 h shotgun count table."""
    path = os.path.join(coap_dir, "P1854_RawData_Metagenomics.xlsx")
    metadata = pd.read_excel(path, sheet_name="Meta")
    counts = pd.read_excel(path, sheet_name="Count")
    taxonomy_columns = ["Domain", "Phylum", "Class", "Order",
                        "Family", "Genus", "Species"]
    sample_columns = [c for c in counts.columns if c not in taxonomy_columns]

    rows = []
    for sample in sample_columns:
        record = metadata[metadata.SampleID == sample]
        if record.empty:
            continue
        record = record.iloc[0]
        values = counts[sample].values
        shannon, pielou = shannon_and_pielou(values)
        rows.append({
            "Cohort": record.Cohort,
            "Donor": record.Donor,
            "Treatment": normalise_treatment(record.Treatment),
            "Chao1": chao1(values),
            "Shannon": shannon,
            "Pielou": pielou,
        })
    return pd.DataFrame(rows)


def figure_alpha_diversity(alpha, cohort, number, output_dir):
    metrics = ["Chao1", "Pielou", "Shannon"]
    fig, axes = plt.subplots(2, 3, figsize=(13, 9))
    cohort_data = alpha[alpha.Cohort == cohort]

    for column, metric in enumerate(metrics):
        ax = axes[0, column]
        for index, treatment in enumerate(TREATMENTS):
            subset = cohort_data[cohort_data.Treatment == treatment]
            values = subset[metric].values
            if len(values) == 0:
                continue
            draw_box(ax, values, index, 0.6, TREATMENT_COLOUR[treatment])
            for _, row in subset.iterrows():
                ax.scatter(index, row[metric],
                           marker=DONOR_MARKER.get(row.Donor, "o"),
                           s=28, color="black", zorder=3)
            if treatment != "NC":
                control = cohort_data[cohort_data.Treatment == "NC"]
                pvalue = paired_pvalue(
                    subset.sort_values("Donor")[metric].values,
                    control.sort_values("Donor")[metric].values,
                )
                mark_significance(ax, index, values, pvalue)
        ax.set_xticks(range(len(TREATMENTS)))
        ax.set_xticklabels(TREATMENTS)
        ax.set_ylabel(metric)
        ax.grid(True, alpha=0.3, axis="y")
        ax.set_axisbelow(True)

    for column, metric in enumerate(metrics):
        ax = axes[1, column]
        rows = []
        for donor in cohort_data.Donor.unique():
            control = cohort_data[(cohort_data.Donor == donor)
                                  & (cohort_data.Treatment == "NC")]
            if control.empty or control.iloc[0][metric] == 0:
                continue
            baseline = control.iloc[0][metric]
            for treatment in ("LOAM", "Inulin"):
                treated = cohort_data[(cohort_data.Donor == donor)
                                      & (cohort_data.Treatment == treatment)]
                if treated.empty:
                    continue
                rows.append({
                    "Donor": donor, "Treatment": treatment,
                    "pct": 100 * (treated.iloc[0][metric] - baseline) / abs(baseline),
                })
        percentages = pd.DataFrame(rows)
        ax.axhline(0, color="black", lw=0.6, ls="--")
        for index, treatment in enumerate(("LOAM", "Inulin")):
            subset = percentages[percentages.Treatment == treatment] \
                if not percentages.empty else pd.DataFrame()
            values = subset["pct"].values if not subset.empty else np.array([])
            if len(values) == 0:
                continue
            draw_box(ax, values, index, 0.6, TREATMENT_COLOUR[treatment])
            for _, row in subset.iterrows():
                ax.scatter(index, row["pct"],
                           marker=DONOR_MARKER.get(row.Donor, "o"),
                           s=28, color="black", zorder=3)
            mark_significance(ax, index, values, one_sample_pvalue(values))
        ax.set_xticks(range(2))
        ax.set_xticklabels(["LOAM", "Inulin"])
        ax.set_ylabel(f"Δ{metric} ((TR-NC)/NC)")
        ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{int(y)}%"))
        ax.grid(True, alpha=0.3, axis="y")
        ax.set_axisbelow(True)

    fig.suptitle(f"Figure {number} — Alpha diversity at 48 h ({cohort} cohort)",
                 fontweight="bold")
    fig.tight_layout()
    save(fig, output_dir, f"Fig_{number:02d}_AlphaDiv_{cohort}.png")


def confidence_ellipse(ax, x, y, colour):
    """95% confidence ellipse for a treatment group's ordination scores."""
    if len(x) < 3:
        return
    covariance = np.cov(x, y)
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    order = eigenvalues.argsort()[::-1]
    eigenvalues, eigenvectors = eigenvalues[order], eigenvectors[:, order]
    angle = np.degrees(np.arctan2(*eigenvectors[:, 0][::-1]))
    width, height = 2 * np.sqrt(5.991 * eigenvalues)
    ax.add_patch(mpatches.Ellipse(
        (x.mean(), y.mean()), width, height, angle=angle,
        facecolor="none", edgecolor=colour, lw=2))


def ordination_legends(fig):
    treatment_handles = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor=TREATMENT_COLOUR[t],
               markeredgecolor="black", markersize=10, label=t)
        for t in TREATMENTS
    ]
    fig.legend(handles=treatment_handles, title="Treatment", loc="center left",
               bbox_to_anchor=(0.92, 0.70), frameon=False)
    fig.legend(handles=donor_handles(), title="Donor", loc="center left",
               bbox_to_anchor=(0.92, 0.35), frameon=False)


def figure_pca(coap_dir, cohort, number, variance, output_dir):
    frame = pd.read_excel(os.path.join(coap_dir, f"P1854_PCA_{cohort}.xlsx"))
    frame["Treatment"] = frame["Treatment"].map(normalise_treatment)
    pc1_variance, pc2_variance = variance

    fig, ax = plt.subplots(figsize=(8, 6))
    for treatment in TREATMENTS:
        subset = frame[frame.Treatment == treatment]
        for _, row in subset.iterrows():
            ax.scatter(row.PC1, row.PC2, color=TREATMENT_COLOUR[treatment], s=100,
                       edgecolor="black", marker=DONOR_MARKER.get(row.Donor, "o"),
                       zorder=3, alpha=0.9)
        confidence_ellipse(ax, subset.PC1.values, subset.PC2.values,
                           TREATMENT_COLOUR[treatment])
    ax.axhline(0, color="grey", lw=0.5, ls="--")
    ax.axvline(0, color="grey", lw=0.5, ls="--")
    ax.set_xlabel(f"PC1 ({pc1_variance}%)")
    ax.set_ylabel(f"PC2 ({pc2_variance}%)")
    ax.grid(True, alpha=0.3)
    ordination_legends(fig)
    fig.suptitle(f"Figure {number} — PCA, Aitchison distance ({cohort} cohort)",
                 fontweight="bold")
    fig.tight_layout(rect=[0, 0, 0.9, 0.96])
    save(fig, output_dir, f"Fig_{number:02d}_PCA_{cohort}.png")


def figure_dapc(coap_dir, cohort, number, variance, output_dir):
    frame = pd.read_excel(os.path.join(coap_dir, f"P1854_DAPC_{cohort}.xlsx"))
    frame["Treatment"] = frame["Treatment"].map(normalise_treatment)
    ld1_variance, ld2_variance = variance

    fig, ax = plt.subplots(figsize=(8, 6))
    for treatment in TREATMENTS:
        subset = frame[frame.Treatment == treatment]
        centroid_x, centroid_y = subset.LD1.mean(), subset.LD2.mean()
        for _, row in subset.iterrows():
            ax.scatter(row.LD1, row.LD2, color=TREATMENT_COLOUR[treatment], s=100,
                       edgecolor="black", marker=DONOR_MARKER.get(row.Donor, "o"),
                       zorder=3, alpha=0.9)
            ax.plot([centroid_x, row.LD1], [centroid_y, row.LD2],
                    color=TREATMENT_COLOUR[treatment], alpha=0.5, lw=1)
    ax.axhline(0, color="grey", lw=0.5, ls="--")
    ax.axvline(0, color="grey", lw=0.5, ls="--")
    ax.set_xlabel(f"LD1 ({ld1_variance}%)")
    ax.set_ylabel(f"LD2 ({ld2_variance}%)")
    ax.grid(True, alpha=0.3)
    ordination_legends(fig)
    fig.suptitle(f"Figure {number} — DAPC ({cohort} cohort)", fontweight="bold")
    fig.tight_layout(rect=[0, 0, 0.9, 0.96])
    save(fig, output_dir, f"Fig_{number:02d}_DAPC_{cohort}.png")


def find_maaslin_file(coap_dir, cohort, level):
    """Locate the MaAsLin3 export for a cohort and taxonomic level."""
    patterns = {
        ("Healthy", "Genus"):   "*Healthy_Genus.xlsx",
        ("Healthy", "Species"): "*Healthy_spp.xlsx",
        ("UC", "Genus"):        "*UC Genus.xlsx",
        ("UC", "Species"):      "*UC Species.xlsx",
    }
    matches = glob.glob(os.path.join(coap_dir, patterns[(cohort, level)]))
    if not matches:
        raise FileNotFoundError(
            f"No MaAsLin3 export found for {cohort} {level} in {coap_dir}")
    return matches[0]


def figure_maaslin(coap_dir, cohort, level, number, output_dir, max_features=40):
    """Heatmap of MaAsLin3 coefficients with significance and relevance markers."""
    frame = pd.read_excel(find_maaslin_file(coap_dir, cohort, level))
    frame["Treatment"] = frame["Treatment"].astype(str).map(normalise_treatment)

    coefficients = frame.pivot_table(index="feature", columns="Treatment",
                                     values="coef", aggfunc="first")
    qvalue_column = "qval_joint" if "qval_joint" in frame.columns else "qval_individual"
    qvalues = frame.pivot_table(index="feature", columns="Treatment",
                                values=qvalue_column, aggfunc="first")

    contrasts = [c for c in ("LOAM", "Inulin") if c in coefficients.columns]
    coefficients = coefficients[contrasts]
    qvalues = qvalues[contrasts]

    # Keep features that are statistically significant or biologically relevant.
    retained = ((coefficients.abs() >= 2) | (qvalues <= 0.1)).any(axis=1)
    coefficients = coefficients[retained]
    qvalues = qvalues.reindex(coefficients.index)

    ordering = coefficients.abs().max(axis=1).sort_values(
        ascending=False).index[:max_features]
    coefficients = coefficients.loc[ordering]
    qvalues = qvalues.reindex(ordering)

    height = max(5, 0.3 * len(coefficients) + 1)
    fig, ax = plt.subplots(figsize=(6, height))
    limit = max(abs(coefficients.values).max(), 1)
    image = ax.imshow(coefficients.values, aspect="auto", cmap="RdBu_r",
                      vmin=-limit, vmax=limit)
    ax.set_xticks(range(len(coefficients.columns)))
    ax.set_xticklabels([f"NC vs. {c}" for c in coefficients.columns])
    ax.set_yticks(range(len(coefficients.index)))
    ax.set_yticklabels([str(f).replace("_", " ") for f in coefficients.index],
                       fontsize=8, fontstyle="italic")

    for row in range(coefficients.shape[0]):
        for column in range(coefficients.shape[1]):
            coefficient = coefficients.iat[row, column]
            if pd.isna(coefficient):
                continue
            qvalue = qvalues.iat[row, column] if column < qvalues.shape[1] else np.nan
            significant = (not pd.isna(qvalue)) and qvalue <= 0.1
            relevant = abs(coefficient) >= 2
            if significant and relevant:
                marker = "■"
            elif significant:
                marker = "○"
            elif relevant:
                marker = "×"
            else:
                continue
            ax.text(column, row, marker, ha="center", va="center",
                    color="black", fontsize=9)

    colourbar = fig.colorbar(image, ax=ax, shrink=0.6)
    colourbar.set_label("Coefficient [log2(fold change)]")

    legend_entries = [
        Line2D([0], [0], marker="s", color="w", markerfacecolor="w",
               markeredgecolor="black", markersize=9,
               label="statistically significant and biologically relevant"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="w",
               markeredgecolor="black", markersize=9,
               label="statistically significant"),
        Line2D([0], [0], marker="x", color="black", markersize=9,
               label="biologically relevant"),
    ]
    ax.legend(handles=legend_entries, title="Significance (q-threshold = 0.1)",
              loc="center left", bbox_to_anchor=(1.3, 0.5), frameon=False)
    fig.suptitle(f"Figure {number} — MaAsLin3, {level} level ({cohort} cohort)",
                 fontweight="bold")
    fig.tight_layout()
    save(fig, output_dir, f"Fig_{number:02d}_MaAsLin_{cohort}_{level}.png")


# ──────────────────────────────────────────────────────────────────────
# Entry point
# ──────────────────────────────────────────────────────────────────────
# Variance explained by the leading ordination axes, as reported by ProDigest.
PCA_VARIANCE = {"Healthy": (33.22, 16.37), "UC": (28.64, 13.55)}
DAPC_VARIANCE = {"Healthy": (68.72, 31.28), "UC": (92.57, 7.43)}


def main():
    parser = argparse.ArgumentParser(
        description="Generate the ex vivo CoaP figures for the GRASP trial.")
    parser.add_argument("--input", required=True,
                        help="Directory holding the ProDigest P1854 exports.")
    parser.add_argument("--output", required=True,
                        help="Directory to write the figures into.")
    arguments = parser.parse_args()

    coap_dir = arguments.input
    output_dir = arguments.output
    os.makedirs(output_dir, exist_ok=True)

    activity = pd.read_excel(
        os.path.join(coap_dir, "P1854_RawData_Activity.xlsx"), header=None)
    ph_data = parse_ph(activity)
    cumulative = parse_cumulative(activity)
    print(f"Parsed {len(ph_data)} pH readings and "
          f"{len(cumulative)} cumulative measurements.")

    print("Fermentation figures:")
    figure_ph(ph_data, "Healthy", 1, output_dir)
    figure_ph(ph_data, "UC", 16, output_dir)
    figure_gas(cumulative, "Healthy", 2, output_dir)
    figure_gas(cumulative, "UC", 17, output_dir)
    figure_scfa_absolute(cumulative, "Healthy", 3, output_dir)
    figure_scfa_absolute(cumulative, "UC", 18, output_dir)
    figure_scfa_percentage(cumulative, "Healthy", 4, output_dir)
    figure_scfa_percentage(cumulative, "UC", 19, output_dir)
    figure_lactate(cumulative, "Healthy", 5, output_dir)
    figure_lactate(cumulative, "UC", 20, output_dir)
    figure_proteolytic_combined(cumulative, "Healthy", 6, output_dir)
    figure_proteolytic_absolute(cumulative, "UC", 21, output_dir)
    figure_proteolytic_percentage(cumulative, "UC", 22, output_dir)

    print("Microbial community figures:")
    alpha = compute_alpha_diversity(coap_dir)
    figure_alpha_diversity(alpha, "Healthy", 7, output_dir)
    figure_alpha_diversity(alpha, "UC", 23, output_dir)
    figure_pca(coap_dir, "Healthy", 8, PCA_VARIANCE["Healthy"], output_dir)
    figure_pca(coap_dir, "UC", 24, PCA_VARIANCE["UC"], output_dir)
    figure_dapc(coap_dir, "Healthy", 9, DAPC_VARIANCE["Healthy"], output_dir)
    figure_dapc(coap_dir, "UC", 25, DAPC_VARIANCE["UC"], output_dir)
    figure_maaslin(coap_dir, "Healthy", "Genus", 10, output_dir)
    figure_maaslin(coap_dir, "Healthy", "Species", 11, output_dir)
    figure_maaslin(coap_dir, "UC", "Genus", 26, output_dir)
    figure_maaslin(coap_dir, "UC", "Species", 27, output_dir)

    print(f"\nAll figures written to {output_dir}")


if __name__ == "__main__":
    main()
