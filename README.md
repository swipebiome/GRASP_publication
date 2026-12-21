# GRASP trial — analysis code

Analysis code for the GRASP trial (*Gut Resilience and Symptom Improvement with
Prebiotics*), a 30-day randomised, double-blind, placebo-controlled, dose-ranging
trial of the multi-component prebiotic fibre blend LOAM in healthy adults,
together with its *ex vivo* Colon-on-a-Plate® (CoaP) companion study.

**Trial registration:** ClinicalTrials.gov [NCT07514741](https://clinicaltrials.gov/study/NCT07514741)
**Ethics:** Sterling IRB, Protocol GW-2025-02 (IRB ID #14602-AZorgani)

---

## Repository layout

```
GRASP_code/
├── 01_blood_biomarkers/
│   └── blood_biomarker_analysis.py      55-analyte panel, Day 0 vs Day 30
├── 02_microbiome_invivo/
│   ├── 00_data_prep.py                  metadata, taxonomy, abundance matrices
│   ├── 01_alpha_diversity.py            Shannon, Simpson, Chao1, Pielou
│   ├── 02_beta_diversity.py             Bray-Curtis, Jaccard, Aitchison; PERMANOVA
│   ├── 03_composition.py                phylum / family / genus composition
│   ├── 04_differential_abundance.py     paired Wilcoxon, Mann-Whitney, BH-FDR
│   ├── 05_lme_models.py                 CLR ~ Group × Timepoint + (1|Participant)
│   ├── 06_responder_analysis.py         random forest and logistic responder models
│   ├── 07_cooccurrence_network.py       Spearman co-occurrence networks
│   └── 08_summary_report.py             consolidated results and summary figure
├── 03_exvivo_coap/
│   └── exvivo_coap_figures.py           CoaP fermentation and community figures
├── data/
│   └── README.md                        how to obtain the input data
├── requirements.txt
└── README.md
```

---

## What each module does

### 01 — Blood and urine biomarkers

`blood_biomarker_analysis.py` analyses the 55-analyte panel across the three
treatment arms. It builds the paired Day-0 / Day-30 table, computes descriptive
statistics, runs within-group Wilcoxon signed-rank tests and between-group
Kruskal-Wallis tests with Dunn post-hoc comparisons (Benjamini-Hochberg
corrected), derives rank-biserial effect sizes with bootstrap confidence
intervals, and classifies biomarker responders (HOMA-IR, hs-CRP and a composite
Z-score) with Fisher's exact tests on the resulting rates.

Reads `Blood_urine_analysis_data.csv`; writes a multi-sheet workbook,
`GRASP_Trial_Statistical_Analysis.xlsx`.

### 02 — In vivo gut microbiota (16S rRNA)

Nine modules, intended to be run in numerical order because each consumes the
outputs of the modules before it.

Module 0 prepares the data: it loads the sample metadata, matches the taxonomy
files and builds per-rank abundance matrices. Module 1 computes alpha diversity
and tests it within groups (paired Wilcoxon, T0 to T30) and between groups
(Kruskal-Wallis with Dunn post-hoc). Module 2 computes Bray-Curtis, Jaccard and
Aitchison distances and tests community structure by PERMANOVA and ANOSIM, with
PCoA and UMAP ordinations. Module 3 summarises taxonomic composition at phylum,
family and genus level. Module 4 performs differential abundance testing with
BH-FDR correction and volcano plots.

Module 5 fits linear mixed-effects models on CLR-transformed genus abundances
with a Group × Timepoint interaction and a participant random intercept. Module
6 defines responders by within-person Bray-Curtis shift and predicts response
from baseline composition using logistic regression and a random forest. Module
7 builds co-occurrence networks from Spearman correlations among the top 50
genera. Module 8 consolidates every significant result into a master CSV and a
publication-ready multi-panel figure.

### 03 — Ex vivo Colon-on-a-Plate fermentation

`exvivo_coap_figures.py` regenerates all 23 ex vivo figures for both donor
cohorts from the ProDigest P1854 exports: pH kinetics, cumulative gas, SCFA
(acetate, propionate, butyrate), lactate, proteolytic markers (BCFA and
ammonium), alpha diversity, PCA and DAPC ordinations, and MaAsLin3 differential
abundance heatmaps at genus and species level.

```bash
python 03_exvivo_coap/exvivo_coap_figures.py \
    --input  /path/to/prodigest_exports \
    --output /path/to/figures
```

---

## Statistical approach

Paired within-participant comparisons use the Wilcoxon signed-rank test, or a
paired *t*-test where a Shapiro-Wilk test supports normality of the differences.
Between-group comparisons use Kruskal-Wallis tests with Dunn post-hoc
comparisons. Multiple testing is controlled with the Benjamini-Hochberg
procedure; *q* ≤ 0.1 is the threshold for the MaAsLin3 analyses and *q* < 0.05
elsewhere. Differential abundance in the ex vivo arm additionally requires
|log₂ fold change| ≥ 2 for biological relevance. Effect sizes are reported as
Cohen's *d* for participant-reported outcomes and as rank-biserial *r* with
bootstrap confidence intervals for biomarkers.

The random forest in module 6 is an exploratory, hypothesis-generating analysis
rather than a predictive instrument: it is evaluated by 5-fold stratified
cross-validated AUC repeated over several random seeds, and the reported AUC of
0.625 is well below the range that would support clinical use.

---

## Requirements

Python 3.9 or later. Install dependencies with:

```bash
pip install -r requirements.txt
```

---

## Input data

The scripts read de-identified participant data and sequencing-derived
abundance tables that are not redistributed in this repository. See
[`data/README.md`](data/README.md) for how to obtain them.

Raw sequencing reads are deposited in the NCBI Sequence Read Archive under
BioProject accession **[to be inserted before publication]**.

---

## Provenance and authorship

These scripts were developed for the GRASP trial analysis with AI assistance
(Anthropic Claude) and were reviewed and validated by the study team. All
statistical choices, interpretations and conclusions are the authors'.

Code that was authored elsewhere is not included here. Taxonomic classification
of the ex vivo shotgun data was performed by ProDigest using Kneaddata, Kraken2
and Bracken against the GTDB reference; this repository consumes those
classified outputs rather than reproducing that pipeline. Likewise, 16S read
processing through DADA2 was performed by the sequencing provider.

---

## Citation

If you use this code, please cite the GRASP trial publication (citation to be
added upon acceptance) and this repository via its Zenodo DOI
(**[to be inserted before publication]**).

---

## Licence

Released under the MIT Licence. See `LICENSE`.
