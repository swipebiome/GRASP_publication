"""
Module 0 — Data Preparation & QC
Loads metadata, matches taxonomy files, builds per-rank abundance matrices.
"""

import os
import re
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

BASE = os.path.dirname(os.path.abspath(__file__))
TAX_DIR = os.path.join(BASE, "combined_taxonomy_files")
OUT_TABLES = os.path.join(BASE, "tables")
OUT_FIGS = os.path.join(BASE, "figures")
os.makedirs(OUT_TABLES, exist_ok=True)
os.makedirs(OUT_FIGS, exist_ok=True)

RANKS = ["Phylum", "Class", "Order", "Family", "Genus", "Species"]
MIN_READS = 10_000
PREVALENCE_THRESH = 0.10  # taxa must appear in ≥ 10% of samples

# ── 1. Build a case-insensitive lookup from actual filenames ──────────────────
file_lookup = {}
for fname in os.listdir(TAX_DIR):
    if fname.endswith("_taxonomy_table.csv"):
        kit_id = fname.replace("_taxonomy_table.csv", "").upper()
        file_lookup[kit_id] = os.path.join(TAX_DIR, fname)

def find_file(kit_id):
    key = str(kit_id).strip().upper()
    if key in file_lookup:
        return file_lookup[key]
    # Handle common O↔0 substitution in kit IDs
    swapped = re.sub(r'O', '0', key) if 'O' in key else re.sub(r'0', 'O', key)
    if swapped in file_lookup:
        return file_lookup[swapped]
    # Try both directions simultaneously for mixed IDs
    for alt in [key.replace('0', 'O'), key.replace('O', '0')]:
        if alt in file_lookup:
            return file_lookup[alt]
    return None

# ── 2. Load & filter metadata ─────────────────────────────────────────────────
meta_raw = pd.read_excel(
    os.path.join(BASE, "Baseline_vs_30days.xlsx"),
    sheet_name="sample_matching"
)
meta = meta_raw[meta_raw["Analysis"] == "Include"].copy()
meta = meta[meta["Group"].notna()].copy()   # drop the 1 unassigned participant
meta["Group"] = meta["Group"].astype(str).str.strip()
meta = meta.rename(columns={
    "Study Participant ID": "participant_id",
    "Stool Kit ID Baseline": "baseline_kit",
    "Stool Kit ID 30_days": "day30_kit",
    "Group": "group"
})[["participant_id", "group", "baseline_kit", "day30_kit"]]
meta["participant_id"] = meta["participant_id"].astype(str)

# ── 3. Check which files can be located ──────────────────────────────────────
missing = []
for _, row in meta.iterrows():
    for col in ["baseline_kit", "day30_kit"]:
        if find_file(row[col]) is None:
            missing.append((row["participant_id"], row["group"], col, row[col]))

if missing:
    print("WARNING — could not locate files for:")
    for m in missing:
        print(f"  participant {m[0]} ({m[1]}) | {m[2]} | kit {m[3]}")
else:
    print("All kit files located successfully.")

# ── 4. Load one taxonomy file → Series of {tax_name: percent_hits} per rank ──
def load_taxa(kit_id, rank):
    path = find_file(kit_id)
    if path is None:
        return None, None
    df = pd.read_csv(path)
    sub = df[df["tax_rank"] == rank][["tax_name", "num_hits", "percent_hits"]].copy()
    sub = sub.set_index("tax_name")
    return sub["percent_hits"], sub["num_hits"]

# ── 5. Build wide abundance & count matrices for each rank ───────────────────
def build_matrix(meta, rank):
    rows_pct, rows_cnt, row_meta = [], [], []
    for _, row in meta.iterrows():
        for col, timepoint in [("baseline_kit", "T0"), ("day30_kit", "T30")]:
            pct, cnt = load_taxa(row[col], rank)
            if pct is None:
                continue
            rows_pct.append(pct.rename(row[col]))
            rows_cnt.append(cnt.rename(row[col]))
            row_meta.append({
                "sample_id": row[col],
                "participant_id": row["participant_id"],
                "group": row["group"],
                "timepoint": timepoint
            })

    pct_df = pd.DataFrame(rows_pct).fillna(0)
    cnt_df = pd.DataFrame(rows_cnt).fillna(0)
    meta_df = pd.DataFrame(row_meta).set_index("sample_id")

    # Re-index so rows align with meta_df
    pct_df.index.name = "sample_id"
    cnt_df.index.name = "sample_id"

    return pct_df, cnt_df, meta_df

print("\nBuilding abundance matrices...")
matrices = {}
for rank in RANKS:
    pct, cnt, sample_meta = build_matrix(meta, rank)
    matrices[rank] = {"pct": pct, "cnt": cnt, "meta": sample_meta}
    print(f"  {rank}: {pct.shape[0]} samples × {pct.shape[1]} taxa")

# Save sample metadata (from Genus matrix — same for all ranks)
sample_meta = matrices["Genus"]["meta"].copy()
sample_meta.to_csv(os.path.join(OUT_TABLES, "metadata_clean.csv"))
meta.to_csv(os.path.join(OUT_TABLES, "metadata_participants.csv"), index=False)

# ── 6. QC: read depth ────────────────────────────────────────────────────────
# Use genus-level num_hits summed across all genera as proxy for total reads
genus_cnt = matrices["Genus"]["cnt"]
read_depth = genus_cnt.sum(axis=1).rename("total_reads")
read_depth_df = sample_meta.join(read_depth)
read_depth_df["low_depth"] = read_depth_df["total_reads"] < MIN_READS
read_depth_df.to_csv(os.path.join(OUT_TABLES, "read_depth_qc.csv"))

low = read_depth_df[read_depth_df["low_depth"]]
if not low.empty:
    print(f"\nWARNING — {len(low)} samples below {MIN_READS:,} reads:")
    print(low[["participant_id", "group", "timepoint", "total_reads"]].to_string())
else:
    print(f"\nAll samples pass read-depth QC (>= {MIN_READS:,} reads).")

# ── 7. Prevalence filter & save matrices ─────────────────────────────────────
print("\nApplying prevalence filter and saving matrices...")
for rank in RANKS:
    pct = matrices[rank]["pct"]
    cnt = matrices[rank]["cnt"]

    n_samples = pct.shape[0]
    prev = (pct > 0).sum(axis=0) / n_samples
    keep = prev[prev >= PREVALENCE_THRESH].index

    pct_filt = pct[keep]
    cnt_filt = cnt[keep]

    pct_filt.to_csv(os.path.join(OUT_TABLES, f"abundance_{rank.lower()}.csv"))
    cnt_filt.to_csv(os.path.join(OUT_TABLES, f"counts_{rank.lower()}.csv"))

    matrices[rank]["pct_filt"] = pct_filt
    matrices[rank]["cnt_filt"] = cnt_filt
    print(f"  {rank}: {pct.shape[1]} → {pct_filt.shape[1]} taxa after prevalence filter")

# ── 8. Read depth figure ─────────────────────────────────────────────────────
GROUP_COLORS = {"A": "#2196F3", "B": "#9E9E9E", "C": "#FF5722"}

fig, ax = plt.subplots(figsize=(14, 5))
rd = read_depth_df.reset_index().sort_values(["group", "timepoint", "participant_id"])
colors = [GROUP_COLORS.get(g, "black") for g in rd["group"]]
alphas = [1.0 if t == "T0" else 0.55 for t in rd["timepoint"]]
bars = ax.bar(range(len(rd)), rd["total_reads"], color=colors, alpha=0.8)
for bar, a in zip(bars, alphas):
    bar.set_alpha(a)

ax.axhline(MIN_READS, color="red", linestyle="--", linewidth=1, label=f"Min reads ({MIN_READS:,})")
ax.set_xticks(range(len(rd)))
ax.set_xticklabels(rd["sample_id"], rotation=90, fontsize=5)
ax.set_ylabel("Total genus-level reads")
ax.set_title("Read depth per sample — GRASP trial")

patches = [mpatches.Patch(color=c, label=f"Group {g}") for g, c in GROUP_COLORS.items()]
patches += [mpatches.Patch(color="grey", alpha=1.0, label="T0 (baseline)"),
            mpatches.Patch(color="grey", alpha=0.55, label="T30 (Day 30)")]
ax.legend(handles=patches, fontsize=8)
plt.tight_layout()
fig.savefig(os.path.join(OUT_FIGS, "fig0_read_depth.png"), dpi=150)
plt.close()

print("\n✓ Module 0 complete. Outputs in tables/ and figures/")
