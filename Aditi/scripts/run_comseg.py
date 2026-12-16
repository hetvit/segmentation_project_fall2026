"""ComSeg (Phase 1, method #4) on the three shared Pt43 regions.

Run from the repository root:
    python Aditi/scripts/run_comseg.py
    python Aditi/scripts/run_comseg.py --regions stroma            # one region
    python Aditi/scripts/run_comseg.py --crop 150 --out /tmp/test  # quick smoke test
"""
import argparse
import json
import platform
import resource
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

REGIONS = {"stem_immunity": "hub", "tumor_epithelium": "tumor", "stroma": "stroma"}


def peak_mem_gb():
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return round(r / (1e9 if sys.platform == "darwin" else 1e6), 2)  # bytes on mac, KB on linux


def load_region(shared, region, crop):
    data = pd.read_csv(shared / f"{region}_transcripts.csv")
    if not data.transcript_id.is_unique:
        raise ValueError(f"{region}: transcript_id is not unique")
    data = data.rename(columns={"in_core": "in_scoring_box"})
    box = pd.read_csv(shared / "region_summary.csv").set_index("region").loc[region]
    box = dict(x_min=box.x_min, x_max=box.x_max, y_min=box.y_min, y_max=box.y_max)
    if crop:  # smoke test: small square at the core's lower-left corner, plus buffer
        x0, y0 = box["x_min"], box["y_min"]
        box = dict(x_min=x0, x_max=x0 + crop, y_min=y0, y_max=y0 + crop)
        keep = data.global_x.between(x0 - 50, x0 + crop + 50) & data.global_y.between(y0 - 50, y0 + crop + 50)
        data = data[keep].reset_index(drop=True)
        data["in_scoring_box"] = (data.global_x.between(box["x_min"], box["x_max"])
                                  & data.global_y.between(box["y_min"], box["y_max"]))
    return data, box


def speed_patch():
    """ComSeg 1.8.5 _associate_rna2landmark rebuilds (deep-copies) the undirected subgraph of a
    connected component once per centroid inside it. With thousands of Cellpose centroids per
    region that takes hours. Build it once per component instead. Results are identical."""
    import inspect, re, textwrap
    from comseg import model
    fn = model.ComSegGraph._associate_rna2landmark
    if getattr(fn, "_patched", False):
        return
    src = textwrap.dedent(inspect.getsource(fn))
    assert src.count("G.subgraph(cc).to_undirected()") == 2, "unexpected ComSeg version; remove speed_patch"
    src = re.sub(r"\n(\s*)for cc in list\(nx.connected_components\(subgraph\)\):\n",
                 r"\n\1for cc in list(nx.connected_components(subgraph)):\n\1    G_cc = G.subgraph(cc).to_undirected()\n",
                 src, count=1)
    src = src.replace("G.subgraph(cc).to_undirected(),", "G_cc,")
    ns = dict(vars(model))
    exec(src, ns)
    ns["_associate_rna2landmark"]._patched = True
    model.ComSegGraph._associate_rna2landmark = ns["_associate_rna2landmark"]


def run_comseg(data, region, work, a):
    from comseg import dataset as ds, dictionary
    speed_patch()
    inp, cen = work / "input", work / "centroids"
    inp.mkdir(parents=True, exist_ok=True); cen.mkdir(parents=True, exist_ok=True)

    spots = pd.DataFrame({"x": data.global_x, "y": data.global_y, "z": 0, "gene": data.gene,
                          "cellpose_segmentation": data.cellpose_segmentation,
                          "transcript_id": data.transcript_id})
    spots.to_csv(inp / f"{region}.csv", index=False)
    c = spots[spots.cellpose_segmentation != 0].groupby("cellpose_segmentation")[["x", "y"]].mean()
    c.assign(z=0).reset_index().to_csv(cen / f"{region}.csv", index=False)

    dataset = ds.ComSegDataset(path_dataset_folder=str(inp), prior_name="cellpose_segmentation",
                               dict_scale={"x": 1, "y": 1, "z": 1},
                               mean_cell_diameter=a.mean_cell_diameter, gene_column="gene",
                               image_csv_files=[f"{region}.csv"], disable_tqdm=True)
    dataset.dict_centroid = None  # ComSeg 1.8.5 expects this attribute when centroids come from CSV
    dataset.compute_edge_weight(n_neighbors=40, sampling=True, sampling_size=10000)
    cs = dictionary.ComSegDict(dataset=dataset, mean_cell_diameter=a.mean_cell_diameter,
                               community_detection="with_prior", seed=a.seed, disable_tqdm=True)
    cs.run_all(max_cell_radius=a.max_cell_radius, path_dataset_folder_centroid=str(cen),
               file_extension=".csv")
    G = cs[region].G
    res = pd.DataFrame([(d["transcript_id"], d["cell_index_pred"]) for _, d in G.nodes(data=True)
                        if d["gene"] != "centroid"], columns=["transcript_id", "landmark"])
    return res.set_index("transcript_id").landmark


def polygon(points, ratio):
    import shapely
    from shapely.geometry import MultiPoint
    if len(points) < 3:
        return None
    g = shapely.concave_hull(MultiPoint(points), ratio=ratio)
    return g if g.area > 0 else None


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--shared", type=Path, default=Path("hetviT/Proseg/shared_regions"))
    p.add_argument("--out", type=Path, default=Path("Aditi"))
    p.add_argument("--regions", nargs="+", default=list(REGIONS), choices=list(REGIONS))
    p.add_argument("--mean-cell-diameter", type=float, default=15)
    p.add_argument("--max-cell-radius", type=float, default=15)
    p.add_argument("--hull-ratio", type=float, default=0.3, help="shapely concave_hull ratio (1 = convex)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--crop", type=float, help="smoke test: only a CROP x CROP um corner of each core")
    a = p.parse_args()
    import comseg, shapely
    np.random.seed(a.seed)

    for region in a.regions:
        t0 = time.time()
        short = REGIONS[region]
        folder = a.out / "segmentation_outputs" / "comseg" / region
        folder.mkdir(parents=True, exist_ok=True)
        data, box = load_region(a.shared, region, a.crop)
        print(f"[{region}] {len(data):,} transcripts", flush=True)

        landmark = run_comseg(data, region, a.out / "comseg_work" / region, a)
        runtime = round(time.time() - t0, 1)
        landmark = landmark.reindex(data.transcript_id)
        if landmark.isna().any():
            raise ValueError(f"{region}: {landmark.isna().sum()} transcripts missing from ComSeg output")
        landmark = landmark.astype(int).values
        lm = np.unique(landmark[landmark != 0])
        new_id = dict(zip(lm, range(1, len(lm) + 1)))
        data["comseg_cell_id"] = [new_id.get(v, 0) for v in landmark]

        # transcript assignments + scoring file (every input row, same order)
        data.rename(columns={"global_x": "x", "global_y": "y", "global_z": "z", "comseg_cell_id": "cell_id"})[
            ["transcript_id", "gene", "x", "y", "z", "cell_id", "in_scoring_box"]].to_csv(
            folder / "transcript_assignments.csv", index=False)
        data.to_csv(a.out / f"Pt43_{short}_comseg.csv", index=False)

        # cells: Blank probes left out of counts and matrix
        blank = data.gene.str.fullmatch(r"Blank-\d+")
        tx = data[(data.comseg_cell_id != 0) & ~blank]
        genes = sorted(data.gene[~blank].unique())
        cells = tx.groupby("comseg_cell_id").agg(centroid_x=("global_x", "mean"), centroid_y=("global_y", "mean"),
                                                n_transcripts=("gene", "size"), n_genes=("gene", "nunique"))
        cells.index.name = "cell_id"
        cells["landmark_cellpose_id"] = pd.Series({v: k for k, v in new_id.items()})
        cells["centroid_in_scoring_box"] = (cells.centroid_x.between(box["x_min"], box["x_max"], inclusive="left")
                                            & cells.centroid_y.between(box["y_min"], box["y_max"], inclusive="left"))
        feats, areas = [], {}
        for cid, g in tx.groupby("comseg_cell_id"):
            poly = polygon(g[["global_x", "global_y"]].values, a.hull_ratio)
            areas[cid] = poly.area if poly is not None else np.nan
            if poly is not None:
                feats.append({"type": "Feature", "properties": {"cell_id": int(cid)},
                              "geometry": shapely.geometry.mapping(poly)})
        cells["area_um2"] = pd.Series(areas)
        cells.to_csv(folder / "cell_metadata.csv")
        (folder / "cell_boundaries.geojson").write_text(json.dumps(
            {"type": "FeatureCollection", "coordinate_system": "global_x/global_y, um",
             "boundary_type": "inferred: concave hull of assigned transcripts (not native ComSeg)",
             "features": feats}))
        matrix = tx.groupby(["comseg_cell_id", "gene"]).size().unstack(fill_value=0).reindex(
            index=cells.index, columns=genes, fill_value=0)
        if not matrix.sum(axis=1).eq(cells.n_transcripts).all():
            raise ValueError("matrix totals disagree with n_transcripts")
        matrix.to_csv(folder / "cell_gene_matrix.csv")

        # summary: transcript metrics on core non-Blank transcripts, cell metrics on core cells
        core = data.in_scoring_box & ~blank
        assigned = int((data.comseg_cell_id[core] != 0).sum())
        cc = cells[cells.centroid_in_scoring_box]
        area_mm2 = (box["x_max"] - box["x_min"]) * (box["y_max"] - box["y_min"]) / 1e6
        q = cc.area_um2.quantile([0.25, 0.75])
        summary = dict(method="ComSeg", prior="cellpose_segmentation (with_prior)", region=region,
                       input_transcripts=int(core.sum()), assigned=assigned,
                       unassigned=int(core.sum()) - assigned,
                       assignment_rate_pct=round(100 * assigned / max(int(core.sum()), 1), 2),
                       n_cells=len(cc), cells_per_mm2=round(len(cc) / area_mm2, 1),
                       median_transcripts=cc.n_transcripts.median(), mean_transcripts=round(cc.n_transcripts.mean(), 2),
                       median_genes=cc.n_genes.median(), mean_genes=round(cc.n_genes.mean(), 2),
                       median_area_um2=round(cc.area_um2.median(), 2), area_iqr_um2=round(q[0.75] - q[0.25], 2),
                       runtime_s=runtime, peak_mem_gb=peak_mem_gb())
        pd.DataFrame([summary]).to_csv(folder / "segmentation_summary.csv", index=False)

        config = dict(software={"comseg": comseg.__version__ if hasattr(comseg, "__version__") else "1.8.5",
                                "python": platform.python_version(), "shapely": shapely.__version__},
                      hardware=dict(machine=platform.machine(), system=platform.platform(),
                                    processor=platform.processor()),
                      parameters=dict(community_detection="with_prior", prior_name="cellpose_segmentation",
                                      dict_scale={"x": 1, "y": 1, "z": 1}, mean_cell_diameter=a.mean_cell_diameter,
                                      max_cell_radius=a.max_cell_radius, k_nearest_neighbors=10,
                                      edge_weight=dict(n_neighbors=40, distance="pearson", sampling_size=10000),
                                      clustering="leiden, resolution 1, n_pcs 3, min_merge_correlation 0.8",
                                      norm_vector=False, seed=a.seed),
                      region_box_um=box, crop_um=a.crop, runtime_s=runtime, peak_mem_gb=peak_mem_gb(),
                      preprocessing=["in_core renamed to in_scoring_box",
                                     "ComSeg run in 2D (z set to 0); original global_z kept in outputs",
                                     "landmark centroids = mean x/y of transcripts per Cellpose cell",
                                     "all transcripts incl. 50 um buffer and Blank probes used for segmentation"],
                      definitions=dict(centroid="mean x/y of a cell's assigned non-Blank transcripts",
                                       area_um2=f"area of shapely concave hull (ratio {a.hull_ratio}) of the same transcripts",
                                       cell_id="renumbered 1..N per region; 0 = unassigned",
                                       boundary_cells="cell metrics use cells whose centroid is in the scoring box (provisional)"),
                      deviations=["no nuclei available: Cellpose cells used as ComSeg landmarks",
                                  "boundaries inferred from transcripts, not native ComSeg polygons"])
        (folder / "run_config.json").write_text(json.dumps(config, indent=2, default=str))
        print(f"[{region}] done in {runtime}s: {json.dumps(summary, default=str)}", flush=True)


if __name__ == "__main__":
    main()
