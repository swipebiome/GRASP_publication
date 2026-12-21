"""
Module 7 — Co-occurrence Network Analysis
Spearman correlations (compositionally robust approximation) among top 50 genera.
Networks for T0 baseline, T30 per group. Node-level metrics.
"""

import os
import numpy as np
import pandas as pd
from scipy import stats
import networkx as nx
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
CORR_THRESH = 0.40   # |r| threshold for edge inclusion
P_THRESH = 0.05
TOP_N = 40

meta = pd.read_csv(os.path.join(OUT_TABLES, "metadata_clean.csv"), index_col="sample_id")
pct = pd.read_csv(os.path.join(OUT_TABLES, "abundance_genus.csv"), index_col="sample_id")
pct = pct.loc[meta.index]

# CLR for compositional robustness
def clr_transform(df, pseudocount=0.001):
    X = df.values + pseudocount
    log_X = np.log(X)
    gm = log_X.mean(axis=1, keepdims=True)
    return pd.DataFrame(log_X - gm, index=df.index, columns=df.columns)

top_taxa = pct.mean(axis=0).nlargest(TOP_N).index.tolist()
clr = clr_transform(pct[top_taxa])

# ── Spearman correlation network builder ─────────────────────────────────────
def build_network(df, label, corr_thresh=CORR_THRESH, p_thresh=P_THRESH):
    n = df.shape[1]
    taxa = df.columns.tolist()
    G = nx.Graph()
    G.add_nodes_from(taxa)

    for i in range(n):
        for j in range(i+1, n):
            r, p = stats.spearmanr(df.iloc[:, i], df.iloc[:, j])
            if abs(r) >= corr_thresh and p < p_thresh:
                G.add_edge(taxa[i], taxa[j], weight=r,
                           sign="pos" if r > 0 else "neg")
    return G

# ── Compute network metrics ───────────────────────────────────────────────────
def network_metrics(G, label):
    if G.number_of_nodes() == 0:
        return pd.DataFrame()
    degree = dict(G.degree())
    weighted_degree = dict(G.degree(weight="weight"))
    # betweenness centrality
    bc = nx.betweenness_centrality(G, normalized=True)
    # clustering
    cl = nx.clustering(G)
    rows = []
    for node in G.nodes():
        rows.append({
            "label": label, "taxon": node,
            "degree": degree[node],
            "weighted_degree": weighted_degree[node],
            "betweenness": bc[node],
            "clustering": cl[node],
        })
    df = pd.DataFrame(rows)
    df["n_nodes"] = G.number_of_nodes()
    df["n_edges"] = G.number_of_edges()
    df["density"] = nx.density(G)
    if G.number_of_edges() > 0:
        try:
            largest_cc = max(nx.connected_components(G), key=len)
            sub = G.subgraph(largest_cc)
            df["modularity"] = np.nan  # will compute below
        except Exception:
            pass
    return df

print("Building co-occurrence networks...")
subsets = {"T0_all": meta[meta["timepoint"] == "T0"].index}
for grp in GROUPS:
    subsets[f"T30_{grp}"] = meta[(meta["timepoint"] == "T30") & (meta["group"] == grp)].index

networks = {}
metrics_dfs = []
for label, idx in subsets.items():
    sub_clr = clr.loc[idx]
    if len(sub_clr) < 6:
        print(f"  Skipping {label}: only {len(sub_clr)} samples")
        continue
    G = build_network(sub_clr, label)
    networks[label] = G
    m = network_metrics(G, label)
    metrics_dfs.append(m)
    n_pos = sum(1 for _, _, d in G.edges(data=True) if d.get("sign") == "pos")
    n_neg = G.number_of_edges() - n_pos
    print(f"  {label}: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges "
          f"(+{n_pos} / -{n_neg})")

if metrics_dfs:
    metrics_df = pd.concat(metrics_dfs, ignore_index=True)
    metrics_df.to_csv(os.path.join(OUT_TABLES, "network_metrics_all.csv"), index=False)

# ── Global metrics summary ────────────────────────────────────────────────────
global_rows = []
for label, G in networks.items():
    global_rows.append({
        "network": label,
        "n_nodes": G.number_of_nodes(),
        "n_edges": G.number_of_edges(),
        "density": nx.density(G),
        "n_pos_edges": sum(1 for _, _, d in G.edges(data=True) if d.get("sign") == "pos"),
        "n_neg_edges": sum(1 for _, _, d in G.edges(data=True) if d.get("sign") == "neg"),
        "mean_degree": np.mean([d for _, d in G.degree()]) if G.number_of_nodes() > 0 else 0,
        "n_components": nx.number_connected_components(G),
    })
global_df = pd.DataFrame(global_rows)
global_df.to_csv(os.path.join(OUT_TABLES, "network_global_metrics.csv"), index=False)

# ── Visualisation ─────────────────────────────────────────────────────────────
print("Generating network figures...")

# Consistent node colour by phylum (approximate from genus name lookups — use degree for size)
PHYLUM_COLORS = {
    "Firmicutes": "#E41A1C", "Bacteroidetes": "#377EB8", "Actinobacteria": "#4DAF4A",
    "Proteobacteria": "#984EA3", "Verrucomicrobia": "#FF7F00", "Other": "#999999"
}

FIRMICUTES_GENERA = {"Lactobacillus", "Bifidobacterium", "Ruminococcus", "Faecalibacterium",
                     "Blautia", "Clostridium", "Dorea", "Roseburia", "Coprococcus",
                     "Eubacterium", "Lachnospiraceae", "Erysipelotrichaceae", "Streptococcus",
                     "Enterococcus", "Veillonella", "Dialister"}
BACTEROIDETES_GENERA = {"Bacteroides", "Prevotella", "Parabacteroides", "Alistipes"}
ACTINOBACTERIA_GENERA = {"Bifidobacterium", "Collinsella", "Eggerthella", "Gordonibacter"}
PROTEO_GENERA = {"Escherichia", "Klebsiella", "Helicobacter", "Sutterella", "Bilophila"}
VERRUCO_GENERA = {"Akkermansia"}

def genus_color(genus):
    for g in FIRMICUTES_GENERA:
        if g.lower() in genus.lower():
            return PHYLUM_COLORS["Firmicutes"]
    for g in BACTEROIDETES_GENERA:
        if g.lower() in genus.lower():
            return PHYLUM_COLORS["Bacteroidetes"]
    for g in ACTINOBACTERIA_GENERA:
        if g.lower() in genus.lower():
            return PHYLUM_COLORS["Actinobacteria"]
    for g in PROTEO_GENERA:
        if g.lower() in genus.lower():
            return PHYLUM_COLORS["Proteobacteria"]
    for g in VERRUCO_GENERA:
        if g.lower() in genus.lower():
            return PHYLUM_COLORS["Verrucomicrobia"]
    return PHYLUM_COLORS["Other"]

def draw_network(G, ax, title, pos=None):
    if G.number_of_nodes() == 0:
        ax.text(0.5, 0.5, "No edges\n(insufficient samples)", ha="center", va="center",
                transform=ax.transAxes, fontsize=9)
        ax.set_title(title, fontsize=9)
        return None

    if pos is None:
        pos = nx.spring_layout(G, seed=42, k=2.5/np.sqrt(G.number_of_nodes()+1))

    node_colors = [genus_color(n) for n in G.nodes()]
    node_sizes = [150 + G.degree(n) * 40 for n in G.nodes()]

    pos_edges = [(u, v) for u, v, d in G.edges(data=True) if d.get("sign") == "pos"]
    neg_edges = [(u, v) for u, v, d in G.edges(data=True) if d.get("sign") == "neg"]

    nx.draw_networkx_edges(G, pos, edgelist=pos_edges, ax=ax,
                           edge_color="#2ECC71", alpha=0.5, width=1.2)
    nx.draw_networkx_edges(G, pos, edgelist=neg_edges, ax=ax,
                           edge_color="#E74C3C", alpha=0.5, width=1.2, style="dashed")
    nx.draw_networkx_nodes(G, pos, ax=ax, node_color=node_colors,
                           node_size=node_sizes, alpha=0.9)
    # Only label high-degree nodes
    top_degree_nodes = sorted(G.degree(), key=lambda x: x[1], reverse=True)[:12]
    label_dict = {n: n for n, _ in top_degree_nodes}
    nx.draw_networkx_labels(G, pos, labels=label_dict, ax=ax, font_size=5)
    ax.set_title(title, fontsize=9, fontweight="bold")
    ax.axis("off")
    return pos

# Individual network figures
fig_labels = {
    "T0_all": "fig7a_network_T0.png",
    "T30_A": "fig7b_network_T30_A.png",
    "T30_B": "fig7c_network_T30_B.png",
    "T30_C": "fig7d_network_T30_C.png",
}
fig_titles = {
    "T0_all": "Co-occurrence Network — Baseline (T0, all groups)",
    "T30_A": f"Co-occurrence Network — Day 30, Group A ({GROUP_LABELS['A']})",
    "T30_B": f"Co-occurrence Network — Day 30, Group B ({GROUP_LABELS['B']})",
    "T30_C": f"Co-occurrence Network — Day 30, Group C ({GROUP_LABELS['C']})",
}

for net_label, fig_file in fig_labels.items():
    G = networks.get(net_label)
    if G is None:
        continue
    fig, ax = plt.subplots(figsize=(9, 8))
    draw_network(G, ax, fig_titles[net_label])
    # Legend
    phy_patches = [mpatches.Patch(color=c, label=p) for p, c in PHYLUM_COLORS.items()]
    edge_patches = [
        plt.Line2D([0], [0], color="#2ECC71", lw=1.5, label="Positive corr."),
        plt.Line2D([0], [0], color="#E74C3C", lw=1.5, linestyle="dashed", label="Negative corr."),
    ]
    ax.legend(handles=phy_patches + edge_patches, fontsize=6.5,
              loc="lower left", bbox_to_anchor=(0, 0))
    plt.tight_layout()
    fig.savefig(os.path.join(OUT_FIGS, fig_file), dpi=150, bbox_inches="tight")
    plt.close()

# Fig 7e — Global metrics comparison
if not global_df.empty:
    fig, axes = plt.subplots(1, 3, figsize=(12, 5))
    metrics_plot = ["n_edges", "density", "mean_degree"]
    metric_labels = ["Number of Edges", "Network Density", "Mean Degree"]
    bar_colors = ["#2196F3", "#9E9E9E", "#FF5722", "#795548"]
    labels = global_df["network"].tolist()
    colors_bar = []
    for lbl in labels:
        if "T0" in lbl:
            colors_bar.append("#795548")
        elif "_A" in lbl:
            colors_bar.append(GROUP_COLORS["A"])
        elif "_B" in lbl:
            colors_bar.append(GROUP_COLORS["B"])
        elif "_C" in lbl:
            colors_bar.append(GROUP_COLORS["C"])
        else:
            colors_bar.append("#999")

    for mi, (metric, mlabel) in enumerate(zip(metrics_plot, metric_labels)):
        ax = axes[mi]
        vals = global_df[metric].values
        bars = ax.bar(range(len(labels)), vals, color=colors_bar, alpha=0.85, edgecolor="white")
        ax.set_xticks(range(len(labels)))
        ax.set_xticklabels(labels, rotation=30, ha="right", fontsize=8)
        ax.set_ylabel(mlabel, fontsize=9)
        ax.set_title(mlabel, fontsize=9)
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.001,
                    f"{v:.2f}" if isinstance(v, float) else str(v),
                    ha="center", va="bottom", fontsize=7)

    fig.suptitle("Co-occurrence Network Global Metrics", fontsize=12, fontweight="bold")
    plt.tight_layout()
    fig.savefig(os.path.join(OUT_FIGS, "fig7e_network_metrics_comparison.png"), dpi=150)
    plt.close()

print("✓ Module 7 complete.")
