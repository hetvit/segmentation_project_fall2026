"""
Score every teammate's segmentation on the shared regions with the same metrics.

Each input is a region file (Pt43_<region>_input.csv) with extra cell-ID columns
added by teammates (one column per method, 0 = unassigned). Only transcripts with
in_scoring_box == True are scored; the 50 um margin is there only so methods do not
cut cells at the box edge.

Usage:
  python score_group.py Pt43_hub_*.csv Pt43_tumor_*.csv Pt43_stroma_*.csv --out group_results

Every column named *_segmentation or *_cell_id in each file is scored. Files for the
same region (e.g. Pt43_hub_proseg.csv, Pt43_hub_comseg.csv) are all read; the region
name is taken from the file name (Pt43_<region>_...).

Output: group_results/group_summary.csv (one row per region x method) and
        group_results/group_results.json (everything, incl. cell-type percentages)
"""
import argparse, json, re
from pathlib import Path
import pandas as pd
from method1_full import analyze


def main():
    p = argparse.ArgumentParser()
    p.add_argument("files", nargs="+")
    p.add_argument("--out", default="group_results")
    a = p.parse_args()
    out = Path(a.out); out.mkdir(exist_ok=True)
    allres, rows = {}, []
    for f in a.files:
        region = re.match(r"Pt43_([a-z]+)_", Path(f).name).group(1)
        df = pd.read_csv(f)
        df = df[df["in_scoring_box"].astype(bool)].rename(columns={"global_x": "x", "global_y": "y"})
        cols = [c for c in df.columns if c.endswith("_segmentation") or c.endswith("_cell_id")]
        for c in cols:
            key = f"{region} | {c}"
            if key in allres:
                continue
            m, _, _ = analyze(df, c)
            allres[key] = m
            cq, nb, mp = m["clustering"], m["mregDC_Treg_test"], m["impossible_marker_pairs"]
            rows.append({
                "region": region, "method_column": c,
                "cells": m["n_cells"],
                "pct_molecules_in_cells": round(100 * m["frac_transcripts_assigned"], 1),
                "pct_blank_in_cells": m["pct_blank_probes_inside_cells"],
                "median_molecules_per_cell": m["transcripts_per_cell_median"],
                "median_genes_per_cell": m["genes_per_cell_median"],
                "pct_cells_>=5_molecules": cq.get("pct_cells_with_enough_RNA"),
                **{f"pct_{k.replace(' + ', '+').replace(' ', '_')}": v["pct_of_cells"] for k, v in mp.items()},
                "cluster_purity": cq.get("cluster_purity"),
                "silhouette": cq.get("silhouette_leiden"),
                "pct_cells_untyped": m["cell_type_pct"].get("Unassigned"),
                "mregDC_Treg_enrichment": nb.get("enrichment_ratio"),
                "mregDC_Treg_p": nb.get("p_value_permutation"),
            })
            print(f"scored {key}", flush=True)
    pd.DataFrame(rows).sort_values(["region", "method_column"]).to_csv(out / "group_summary.csv", index=False)
    json.dump(allres, open(out / "group_results.json", "w"), indent=1, default=str)
    print(f"saved {out}/group_summary.csv")


if __name__ == "__main__":
    main()
