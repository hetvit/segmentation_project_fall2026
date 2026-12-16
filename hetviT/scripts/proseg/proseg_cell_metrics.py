from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parents[2]
SHARED_DIR = BASE_DIR / "Proseg" / "shared_regions"
RESULTS_DIR = BASE_DIR / "Proseg" / "results"

regions = {
    "stem_immunity": (9000, 1000),
    "tumor_epithelium": (6500, 2500),
    "stroma": (5500, 3250)
}

REGION_SIZE = 1000

all_cells = []
summary = []

for region, (x_min, y_min) in regions.items():

    print(f"\n--- {region} ---")

    original = pd.read_csv(
        SHARED_DIR / f"{region}_transcripts.csv"
    )

    proseg = pd.read_csv(
        RESULTS_DIR / region / "transcript_metadata.csv"
    )

    merged = original.merge(
        proseg[["transcript_id", "assignment", "background"]],
        on="transcript_id",
        how="left",
        validate="one_to_one"
    )

    methods = {
        "Cellpose_published": (
            "cellpose_segmentation",
            merged["cellpose_segmentation"].notna()
            & merged["cellpose_segmentation"].ne(0)
        ),
        "Baysor_with_prior_published": (
            "baysor_segmentation",
            merged["baysor_segmentation"].notna()
            & merged["baysor_segmentation"].ne(0)
        ),
        "ProSeg_Cellpose_prior": (
            "assignment",
            merged["assignment"].notna()
            & merged["background"].eq(False)
        )
    }

    for method, (column, assigned) in methods.items():

        data = merged.loc[assigned].copy()
        # Exclude negative-control probes from biological metrics
        data = data[
        ~data["gene"].str.fullmatch(r"Blank-\d+", na=False)
        ].copy()

        # Calculate cell properties using buffered transcripts
        cell_metrics = data.groupby(column).agg(
            centroid_x=("global_x", "mean"),
            centroid_y=("global_y", "mean"),
            n_transcripts=("transcript_id", "size"),
            n_genes=("gene", "nunique")
        ).reset_index()

        cell_metrics = cell_metrics.rename(
            columns={column: "cell_id"}
        )

        # Retain cells with centroids inside the core
        core_cells = cell_metrics[
            (cell_metrics["centroid_x"] >= x_min)
            & (cell_metrics["centroid_x"] < x_min + REGION_SIZE)
            & (cell_metrics["centroid_y"] >= y_min)
            & (cell_metrics["centroid_y"] < y_min + REGION_SIZE)
        ].copy()

        core_cells["region"] = region
        core_cells["method"] = method

        all_cells.append(core_cells)

        summary.append({
            "region": region,
            "method": method,
            "n_cells": len(core_cells),
            "mean_transcripts_per_cell":
                core_cells["n_transcripts"].mean(),
            "median_transcripts_per_cell":
                core_cells["n_transcripts"].median(),
            "mean_genes_per_cell":
                core_cells["n_genes"].mean(),
            "median_genes_per_cell":
                core_cells["n_genes"].median(),
            "cells_below_10_transcripts_pct":
                100 * (core_cells["n_transcripts"] < 10).mean()
        })

        print(f"\n{method}")
        print(f"Core centroid cells: {len(core_cells)}")
        print(f"Mean transcripts/cell: "
              f"{core_cells['n_transcripts'].mean():.2f}")
        print(f"Mean genes/cell: "
              f"{core_cells['n_genes'].mean():.2f}")

# Export individual cell metrics
cell_df = pd.concat(all_cells, ignore_index=True)

cell_df.to_csv(
    RESULTS_DIR / "individual_cell_metrics.csv",
    index=False
)

# Export consolidated summary
summary_df = pd.DataFrame(summary)

summary_df.to_csv(
    RESULTS_DIR / "boundary_corrected_metrics.csv",
    index=False
)

print("\n--- BOUNDARY-CORRECTED RESULTS ---")
print(summary_df.round(2).to_string(index=False))

# ==================================================
# Inspect gene names and potential negative controls
# ==================================================

original = pd.read_csv(
    SHARED_DIR / "stem_immunity_transcripts.csv"
)

genes = sorted(original["gene"].unique())

print("\n--- GENE INVENTORY ---")
print("Total unique features:", len(genes))

for gene in genes:
    print(gene)

gene_counts = original["gene"].value_counts()

gene_counts.to_csv(
    RESULTS_DIR / "gene_inventory.csv",
    header=["transcript_count"]
)