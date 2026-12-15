"""
Method 1 (Cellpose only) - full analysis for the group project.

For each region (stem-immunity hub, tumor, stroma) and the whole sample:
  1. Proxy segmentation metrics (from method1_cellpose.score)
  2. Clustering quality (scanpy Leiden + silhouette)
  3. Marker-based cell typing
  4. Downstream check: are mregDCs next to Tregs more than chance?

Runs the paper's Baysor labels as a reference column too (--with-baysor).

Usage: python method1_full.py tx_merfish_Pt43.csv regions.json --with-baysor --out results_full
       add --extra-col my_proseg_ids  to also score a teammate's column (0 = unassigned)
"""
import argparse, json, time, sys, warnings
from pathlib import Path
import numpy as np, pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from method1_cellpose import score, is_blank, is_assigned  # noqa

warnings.filterwarnings("ignore")

# Cell-type markers (all present in the Pt43 panel). Order = priority when tied.
CELLTYPES = {
    "Treg":        ["FOXP3"],
    "mregDC":      ["LAMP3"],
    "CD8 T":       ["CD8A", "CD8B"],
    "T (other)":   ["CD3E", "CD3D", "CD3G", "TRAC", "CD4", "IL7R"],
    "B":           ["CD19", "MS4A1", "CD79A"],
    "Plasma":      ["MZB1"],
    "Macrophage":  ["CD163", "C1QA", "C1QB", "C1QC", "APOE", "MRC1"],
    "Neutrophil":  ["S100A8", "S100A9", "CSF3R", "FCGR3B"],
    "Mast":        ["CPA3", "MS4A2", "KIT"],
    "Epithelial":  ["KRT8", "PERP"],   # lung: KRT20/CDX2/OLFM4 are gut markers
    "Fibroblast":  ["COL1A2", "COL3A1", "FAP", "PDGFRA", "SFRP2"],
    "Smooth muscle": ["ACTA2", "MYH11", "ACTG2", "TAGLN"],
    "Endothelial": ["PECAM1", "VWF", "KDR", "FLT1"],
}
T_GENES = ["CD3E", "CD3D", "CD3G", "TRAC"]
NEIGHBOR_UM = 30      # "next to" = centroids within 30 microns
N_PERM = 1000
MIN_COUNTS_CLUSTER = 5


def call_types(counts):
    """Assign each cell the type whose marker genes it has most of (>=1 transcript)."""
    scores = pd.DataFrame(index=counts.index)
    for t, genes in CELLTYPES.items():
        g = [x for x in genes if x in counts.columns]
        scores[t] = counts[g].sum(axis=1) if g else 0
    # Treg requires FOXP3 (+ any T gene if available); mregDC requires LAMP3 and no T genes
    tg = [g for g in T_GENES if g in counts.columns]
    has_t = counts[tg].sum(axis=1) > 0
    best = scores.idxmax(axis=1)
    top = scores.max(axis=1)
    label = best.where(top >= 1, "Unassigned")
    label[(scores["Treg"] >= 1)] = "Treg"
    label[(scores["mregDC"] >= 1) & ~has_t] = "mregDC"
    label[(scores["mregDC"] >= 1) & has_t & (scores["Treg"] < 1)] = best  # LAMP3 in a T cell: keep best
    return label


def cluster_quality(counts, labels, seed=0):
    import scanpy as sc
    from sklearn.metrics import silhouette_score
    keep = counts.sum(axis=1) >= MIN_COUNTS_CLUSTER
    X = counts.loc[keep]
    if len(X) > 50000:  # subsample very large sets for speed
        X = X.sample(50000, random_state=seed)
    out = {"cells_used_for_clustering": int(keep.sum()),
           "pct_cells_with_enough_RNA": round(100 * keep.mean(), 1)}
    if keep.sum() < 200:
        return out, None
    ad = sc.AnnData(X.values.astype(np.float32))
    ad.var_names = X.columns.astype(str)
    sc.pp.normalize_total(ad, target_sum=100)
    sc.pp.log1p(ad)
    sc.pp.pca(ad, n_comps=min(30, X.shape[1] - 1), random_state=seed)
    sc.pp.neighbors(ad, n_neighbors=15, random_state=seed, transformer="sklearn")
    sc.tl.leiden(ad, resolution=1.0, random_state=seed, flavor="igraph", n_iterations=2)
    pcs = ad.obsm["X_pca"]
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(pcs), min(len(pcs), 10000), replace=False)
    lab_leiden = ad.obs["leiden"].values
    out["n_leiden_clusters"] = int(len(set(lab_leiden)))
    out["silhouette_leiden"] = round(float(silhouette_score(pcs[idx], lab_leiden[idx])), 3)
    typed = labels.loc[X.index].values
    m = typed[idx] != "Unassigned"
    if len(set(typed[idx][m])) > 1:
        out["silhouette_marker_types"] = round(float(silhouette_score(pcs[idx][m], typed[idx][m])), 3)
    # cluster purity: for each Leiden cluster, share of its typed cells that are its majority type
    tab = pd.crosstab(lab_leiden[typed != "Unassigned"], typed[typed != "Unassigned"])
    out["cluster_purity"] = round(float((tab.max(axis=1).sum()) / tab.values.sum()), 3)
    return out, ad


def neighbor_test(per_cell, labels, a="mregDC", b="Treg", r=NEIGHBOR_UM, seed=0):
    from scipy.spatial import cKDTree
    xy = per_cell[["x", "y"]].values
    lab = labels.reindex(per_cell.index).values
    ia, ib = np.where(lab == a)[0], np.where(lab == b)[0]
    res = {"n_" + a: int(len(ia)), "n_" + b: int(len(ib))}
    if len(ia) < 5 or len(ib) < 5:
        res["note"] = "too few cells to test"
        return res
    tree_all = cKDTree(xy)
    def frac_near(b_idx):
        t = cKDTree(xy[b_idx]); d, _ = t.query(xy[ia], k=1)
        return float((d <= r).mean())
    obs = frac_near(ib)
    rng = np.random.default_rng(seed)
    # null: Treg labels shuffled among all non-mregDC cells, positions fixed
    pool = np.setdiff1d(np.arange(len(xy)), ia)
    null = np.array([frac_near(rng.choice(pool, len(ib), replace=False)) for _ in range(N_PERM)])
    res.update({
        f"pct_{a}_with_{b}_within_{r}um": round(100 * obs, 1),
        "pct_expected_by_chance": round(100 * null.mean(), 1),
        "enrichment_ratio": round(obs / null.mean(), 2) if null.mean() > 0 else None,
        "p_value_permutation": round(float((np.sum(null >= obs) + 1) / (N_PERM + 1)), 4),
    })
    return res


def analyze(df, cell_col):
    t0 = time.time()
    d = df.rename(columns={cell_col: "cell"})[["x", "y", "gene", "cell"]]
    metrics, per_cell, counts = score(d)
    labels = call_types(counts)
    comp = labels.value_counts(normalize=True).mul(100).round(1).to_dict()
    cq, _ = cluster_quality(counts, labels)
    nb = neighbor_test(per_cell, labels)
    metrics.update({"clustering": cq, "cell_type_pct": comp, "mregDC_Treg_test": nb,
                    "analysis_runtime_s": round(time.time() - t0, 1)})
    return metrics, labels, per_cell


def main():
    p = argparse.ArgumentParser()
    p.add_argument("csv"); p.add_argument("regions")
    p.add_argument("--out", default="results_full")
    p.add_argument("--with-baysor", action="store_true")
    p.add_argument("--extra-col", action="append", default=[],
                   help="another cell-ID column to score (e.g. a teammate's ProSeg IDs); repeatable")
    args = p.parse_args()
    out = Path(args.out); out.mkdir(exist_ok=True)
    df = pd.read_csv(args.csv, usecols=["global_x", "global_y", "gene",
                                        "cellpose_segmentation", "baysor_segmentation"] + args.extra_col)
    df = df.rename(columns={"global_x": "x", "global_y": "y"})
    regions = json.load(open(args.regions))
    regions["whole_sample"] = None
    methods = {"Cellpose (Method 1)": "cellpose_segmentation"}
    if args.with_baysor:
        methods["Baysor+prior (Method 2, reference)"] = "baysor_segmentation"
    for c in args.extra_col:
        methods[c] = c
    allres = {}
    for rname, r in regions.items():
        sub = df if r is None else df[df.x.between(r["x0"], r["x0"] + r["size"]) &
                                      df.y.between(r["y0"], r["y0"] + r["size"])]
        for mname, col in methods.items():
            print(f"[{rname}] {mname}: {len(sub):,} transcripts", flush=True)
            m, labels, per_cell = analyze(sub, col)
            m["region"] = r if r else "whole sample"
            allres[f"{rname} | {mname}"] = m
            per_cell.assign(cell_type=labels.reindex(per_cell.index)).to_csv(
                out / f"{rname}_{col.split('_')[0]}_cells.csv")
    json.dump(allres, open(out / "all_results.json", "w"), indent=1, default=str)
    print("done")


if __name__ == "__main__":
    main()
