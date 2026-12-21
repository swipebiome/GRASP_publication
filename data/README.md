# Input data

No participant data is stored in this repository. The scripts expect the files
below to be supplied locally.

## Blood and urine biomarkers (`01_blood_biomarkers/`)

| File | Contents |
| --- | --- |
| `Blood_urine_analysis_data.csv` | De-identified Day-0 and Day-30 values for the 55-analyte panel, with treatment arm. |

Place this file alongside the script; it resolves the path relative to its own
location.

## In vivo gut microbiota (`02_microbiome_invivo/`)

| File | Contents |
| --- | --- |
| Per-sample taxonomy tables | 16S rRNA (V4) classifications from the sequencing provider. |
| Sample metadata | Participant ID, treatment arm, timepoint (T0 / T30). |

Module `00_data_prep.py` reads these and writes the per-rank abundance matrices
that the later modules consume, so run it first.

## Ex vivo Colon-on-a-Plate (`03_exvivo_coap/`)

ProDigest study P1854 exports, passed to the script with `--input`:

| File | Contents |
| --- | --- |
| `P1854_RawData_Activity.xlsx` | pH, gas, SCFA, BCFA, lactate, ammonium. |
| `P1854_RawData_Metagenomics.xlsx` | Shotgun counts, taxonomy and sample metadata at 48 h. |
| `P1854_PCA_Healthy.xlsx`, `P1854_PCA_UC.xlsx` | PCA ordination coordinates. |
| `P1854_DAPC_Healthy.xlsx`, `P1854_DAPC_UC.xlsx` | DAPC ordination coordinates. |
| `mod-*_Healthy_Genus.xlsx`, `mod-*_Healthy_spp.xlsx` | MaAsLin3 output, healthy cohort. |
| `mod-*_UC Genus.xlsx`, `mod-*_UC Species.xlsx` | MaAsLin3 output, UC cohort. |

The activity workbook holds two stacked blocks: kinetic readings at 0, 6, 24 and
48 h, then ProDigest's pre-computed cumulative values over the 0-6 h, 0-24 h and
0-48 h intervals. The parser reads pH from the first block and every other
metric from the second.

## Obtaining the data

Raw sequencing reads for both the in vivo 16S cohort and the ex vivo shotgun
study are deposited in the NCBI Sequence Read Archive under BioProject
accession **[to be inserted before publication]**.

De-identified participant-level clinical, biomarker and microbiota summary data
are available from the corresponding author on reasonable request. Access to
individual-level raw clinical data is restricted under Sterling IRB Protocol
GW-2025-02 to protect participant privacy.
