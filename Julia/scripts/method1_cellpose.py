"""
Method 1: Cellpose-only segmentation (labels taken from the paper's file).

Data: tx_merfish_Pt43.csv from Zenodo record 11198494 (Chen et al., Nat Immunol 2024)
      One transcript per row: x/y position, gene, Cellpose cell ID, Baysor cell ID.

What this script does
  1. Loads the transcript table (only the columns it needs, to save memory)
  2. Optionally crops a square region by x/y coordinates
  3. Computes the proxy metrics from the proposal for the Cellpose labels:
       - fraction of transcripts assigned to any cell
       - transcripts per cell and genes per cell
       - number of cells
       - "impossible marker" rate (e.g. CD3E + EPCAM in one cell)
  4. Saves a metrics table, a per-cell table, and a summary figure

The SAME function works for any method's cell-ID column, so the group can use it
to score Baysor, ProSeg, etc. by changing --cell-col.

Usage
  python method1_cellpose.py tx_merfish_Pt43.csv --inspect
      -> prints the column names and first rows so you can check names

  python method1_cellpose.py tx_merfish_Pt43.csv --cell-col cellpose_cell_id
      -> whole sample

  python method1_cellpose.py tx_merfish_Pt43.csv --cell-col cellpose_cell_id \
      --x0 5000 --y0 5000 --size 1000 --name hub_region
      -> 1000 x 1000 (units of the file, usually microns = 1 mm^2) crop

Requirements: pandas, numpy, matplotlib   (pip install pandas numpy matplotlib)
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

# Marker gene groups for lineages that should never be in the same cell.
# NOTE: EPCAM and COL1A1 are NOT in the Pt43 MERFISH panel, so epithelial and
# fibroblast cells are marked with other genes that are in the panel.
# A cell counts as positive for a lineage if it has >= --min-marker transcripts
# from that lineage's group.
LINEAGES = {
    "T cell":      ["CD3E", "CD3D", "CD3G", "TRAC"],
    "B cell":      ["CD19", "MS4A1", "CD79A"],
    "Epithelial":  ["KRT8", "PERP"],   # lung tissue: only clean epithelial genes in panel
    "Fibroblast":  ["COL1A2", "COL3A1"],
    "Endothelial": ["PECAM1", "VWF"],
    "Macrophage":  ["CD163", "C1QA", "C1QB", "C1QC"],
}
# Pairs of lineages to test. A cell positive for both is a likely merge of two cells.
LINEAGE_PAIRS = [
    ("T cell", "Epithelial"),   # the proposal's CD3E + EPCAM idea
    ("T cell", "B cell"),
    ("T cell", "Fibroblast"),
    ("Epithelial", "Fibroblast"),
    ("Epithelial", "Macrophage"),
    ("Epithelial", "Endothelial"),
]

# Negative-control probes (should never be real signal); excluded from cell counts
def is_blank(gene_series):
    return gene_series.astype(str).str.startswith("Blank")

# Common names for the coordinate / gene columns; the script picks whichever exists.
X_NAMES = ["x", "global_x", "x_location", "X"]
Y_NAMES = ["y", "global_y", "y_location", "Y"]
GENE_NAMES = ["gene", "target", "feature_name", "Gene"]

# Values that mean "this transcript is not in any cell"
UNASSIGNED_VALUES = {0, -1, "0", "-1", "", "nan", "NaN", "None", "UNASSIGNED"}


def pick(columns, candidates, label):
    for c in candidates:
        if c in columns:
            return c
    raise SystemExit(
        f"Could not find the {label} column. Columns in file: {list(columns)}\n"
        f"Pass it explicitly with --{label}-col."
    )


def load(path, cell_col, x_col=None, y_col=None, gene_col=None):
    header = pd.read_csv(path, nrows=0).columns
    x_col = x_col or pick(header, X_NAMES, "x")
    y_col = y_col or pick(header, Y_NAMES, "y")
    gene_col = gene_col or pick(header, GENE_NAMES, "gene")
    if cell_col not in header:
        raise SystemExit(f"'{cell_col}' not in file. Columns: {list(header)}")
    df = pd.read_csv(path, usecols=[x_col, y_col, gene_col, cell_col])
    df = df.rename(columns={x_col: "x", y_col: "y", gene_col: "gene", cell_col: "cell"})
    df["gene"] = df["gene"].astype("category")
    return df


def crop(df, x0, y0, size):
    m = df["x"].between(x0, x0 + size) & df["y"].between(y0, y0 + size)
    return df.loc[m].copy()


def is_assigned(cell):
    s = cell.astype(str)
    return cell.notna() & ~s.isin({str(v) for v in UNASSIGNED_VALUES})


def score(df, min_counts_marker=1):
    """Proxy metrics for one segmentation. df has columns x, y, gene, cell."""
    blank = is_blank(df["gene"])
    assigned_all = is_assigned(df["cell"])
    # blank (negative-control) probes: what share of them land inside cells?
    blank_in_cells = float(assigned_all[blank].mean()) if blank.any() else float("nan")
    df = df.loc[~blank]
    assigned = assigned_all[~blank]
    a = df.loc[assigned]

    per_cell = a.groupby("cell", observed=True).agg(
        n_transcripts=("gene", "size"),
        n_genes=("gene", "nunique"),
        x=("x", "mean"),
        y=("y", "mean"),
        x_span=("x", lambda v: v.max() - v.min()),
        y_span=("y", lambda v: v.max() - v.min()),
    )
    # rough cell diameter from the transcript spread
    per_cell["approx_diameter"] = per_cell[["x_span", "y_span"]].mean(axis=1)

    # cell x gene counts, used for the marker test
    counts = a.groupby(["cell", "gene"], observed=True).size().unstack(fill_value=0)

    # lineage positivity per cell
    positive = {}
    missing_genes = []
    for lin, genes in LINEAGES.items():
        present = [g for g in genes if g in counts.columns]
        missing_genes += [g for g in genes if g not in counts.columns]
        if present:
            positive[lin] = counts[present].sum(axis=1) >= min_counts_marker
    marker_results = {}
    for l1, l2 in LINEAGE_PAIRS:
        if l1 in positive and l2 in positive:
            both = positive[l1] & positive[l2]
            marker_results[f"{l1} + {l2}"] = {
                "n_cells": int(both.sum()),
                "pct_of_cells": round(100 * both.mean(), 3),
            }
    if "T cell" in positive and "Epithelial" in positive:
        per_cell["T_epi_double"] = (positive["T cell"] & positive["Epithelial"]).reindex(
            per_cell.index, fill_value=False)

    metrics = {
        "n_transcripts_total (excl. blanks)": int(len(df)),
        "pct_blank_probes_inside_cells": round(100 * blank_in_cells, 2),
        "n_transcripts_assigned": int(assigned.sum()),
        "frac_transcripts_assigned": round(float(assigned.mean()), 4),
        "n_cells": int(len(per_cell)),
        "transcripts_per_cell_median": float(per_cell["n_transcripts"].median()),
        "transcripts_per_cell_mean": round(float(per_cell["n_transcripts"].mean()), 2),
        "genes_per_cell_median": float(per_cell["n_genes"].median()),
        "genes_per_cell_mean": round(float(per_cell["n_genes"].mean()), 2),
        "approx_diameter_median": round(float(per_cell["approx_diameter"].median()), 2),
        "impossible_marker_pairs": marker_results,
        "marker_genes_not_in_panel": sorted(set(missing_genes)),
    }
    return metrics, per_cell, counts


def plot(df, per_cell, metrics, out_png, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(2, 2, figsize=(11, 9))

    # 1. spatial map: assigned vs unassigned transcripts
    sample = df.sample(min(len(df), 200_000), random_state=0)
    assigned = is_assigned(sample["cell"])
    ax[0, 0].scatter(sample.loc[~assigned, "x"], sample.loc[~assigned, "y"],
                     s=0.2, c="lightgray", label="not in a cell", rasterized=True)
    ax[0, 0].scatter(sample.loc[assigned, "x"], sample.loc[assigned, "y"],
                     s=0.2, c="tab:blue", label="in a cell", rasterized=True)
    if "T_epi_double" in per_cell:
        d = per_cell[per_cell["T_epi_double"]]
        ax[0, 0].scatter(d["x"], d["y"], s=12, facecolors="none", edgecolors="red",
                         label="T cell + epithelial markers")
    ax[0, 0].set_aspect("equal")
    ax[0, 0].set_title(f"Transcripts ({metrics['frac_transcripts_assigned']:.1%} in cells)")
    leg = ax[0, 0].legend(fontsize=8, loc="upper right")
    for h in leg.legend_handles:
        h.set_sizes([20])

    # 2. transcripts per cell
    ax[0, 1].hist(per_cell["n_transcripts"].clip(upper=60), bins=60, color="tab:blue")
    ax[0, 1].axvline(per_cell["n_transcripts"].median(), color="k", ls="--",
                     label=f"median {per_cell['n_transcripts'].median():.0f}")
    ax[0, 1].set_xlabel("transcripts per cell"); ax[0, 1].set_ylabel("cells")
    ax[0, 1].legend()

    # 3. genes per cell
    ax[1, 0].hist(per_cell["n_genes"].clip(upper=40), bins=40, color="tab:green")
    ax[1, 0].axvline(per_cell["n_genes"].median(), color="k", ls="--",
                     label=f"median {per_cell['n_genes'].median():.0f}")
    ax[1, 0].set_xlabel("genes per cell"); ax[1, 0].set_ylabel("cells")
    ax[1, 0].legend()

    # 4. impossible-marker rates
    mp = metrics["impossible_marker_pairs"]
    if mp:
        names = list(mp)
        ax[1, 1].barh(names, [mp[n]["pct_of_cells"] for n in names], color="tab:red")
        ax[1, 1].set_xlabel("% of cells expressing both (likely merged cells)")
    else:
        ax[1, 1].text(0.5, 0.5, "No marker pairs found in panel", ha="center")
    ax[1, 1].set_title("Impossible marker combinations")

    fig.suptitle(f"{title}: {metrics['n_cells']:,} cells")
    fig.tight_layout()
    fig.savefig(out_png, dpi=150)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("csv")
    p.add_argument("--inspect", action="store_true", help="print columns and first rows, then stop")
    p.add_argument("--cell-col", help="column with the cell IDs to score (Cellpose for Method 1)")
    p.add_argument("--x-col"); p.add_argument("--y-col"); p.add_argument("--gene-col")
    p.add_argument("--x0", type=float); p.add_argument("--y0", type=float)
    p.add_argument("--size", type=float, default=1000, help="crop width/height (default 1000)")
    p.add_argument("--name", default="Pt43_cellpose", help="label for output files")
    p.add_argument("--out", default="results_method1")
    args = p.parse_args()

    if args.inspect:
        head = pd.read_csv(args.csv, nrows=5)
        print("Columns:", list(head.columns)); print(head.to_string())
        return
    if not args.cell_col:
        raise SystemExit("Pass --cell-col (run with --inspect first to see the names).")

    t0 = time.time()
    df = load(args.csv, args.cell_col, args.x_col, args.y_col, args.gene_col)
    print(f"Loaded {len(df):,} transcripts in {time.time() - t0:.1f}s")
    print(f"x range {df.x.min():.0f}-{df.x.max():.0f}, y range {df.y.min():.0f}-{df.y.max():.0f}")

    if args.x0 is not None and args.y0 is not None:
        df = crop(df, args.x0, args.y0, args.size)
        print(f"Cropped to {len(df):,} transcripts")
        if df.empty:
            raise SystemExit("Crop is empty - check x0/y0 against the ranges above.")

    metrics, per_cell, counts = score(df)
    metrics["method"] = "Cellpose only (paper labels)" if args.name.endswith("cellpose") else args.cell_col
    metrics["region"] = (
        {"x0": args.x0, "y0": args.y0, "size": args.size} if args.x0 is not None else "whole sample"
    )

    out = Path(args.out); out.mkdir(exist_ok=True)
    (out / f"{args.name}_metrics.json").write_text(json.dumps(metrics, indent=2))
    per_cell.to_csv(out / f"{args.name}_per_cell.csv")
    counts.to_csv(out / f"{args.name}_cell_by_gene.csv")   # input for scanpy clustering later
    plot(df, per_cell, metrics, out / f"{args.name}_summary.png", args.name)

    print(json.dumps(metrics, indent=2))
    print(f"Saved to {out}/  (total {time.time() - t0:.1f}s)")


if __name__ == "__main__":
    main()
