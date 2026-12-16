from pathlib import Path
import pandas as pd
import numpy as np
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "results/shared_analysis"

methods = [
    "Cellpose",
    "Baysor_no_prior",
    "Baysor_with_prior",
    "ComSeg",
    "ProSeg"
]

regions = [
    "stem_immunity",
    "tumor_epithelium",
    "stroma"
]

radii = [10, 20, 30]

# Conservative broad-lineage marker sets
markers = {
    "Lymphocyte": [
        "CD3D", "CD3E", "CD3G", "TRAC",
        "CD19", "MS4A1", "CD79A"
    ],
    "Epithelial": ["KRT8", "PERP"],
    "Fibroblast": ["COL1A2", "COL3A1"],
    "Endothelial": ["PECAM1", "VWF"],
    "Myeloid": ["CD163", "C1QA", "C1QB", "C1QC"]
}

# Conservative incompatible lineage combinations
pairs = [
    ("Lymphocyte", "Epithelial"),
    ("Lymphocyte", "Fibroblast"),
    ("Epithelial", "Fibroblast"),
    ("Epithelial", "Myeloid"),
    ("Epithelial", "Endothelial")
]

incompatible = {
    lineage: set()
    for lineage in markers
}

for a, b in pairs:
    incompatible[a].add(b)
    incompatible[b].add(a)

summary = []

for method in methods:
    for region in regions:

        print(f"\n--- {method}: {region} ---")

        folder = DATA / method / region

        cells = pd.read_csv(
            folder / "cell_annotations.csv",
            dtype={"cell_id": str}
        )

        expression = pd.read_csv(
            folder / "cell_gene_matrix.csv",
            index_col=0
        )

        expression.index = expression.index.astype(str)

        assert cells["cell_id"].is_unique
        assert expression.index.is_unique

        expression = expression.reindex(
            cells["cell_id"]
        )

        assert not expression.isna().any().any()

        labels = cells[
            "type_lvl1_filtered"
        ].to_numpy()

        coordinates = cells[[
            "centroid_x",
            "centroid_y"
        ]].to_numpy()

        totals = expression.sum(axis=1).to_numpy()

        assert (totals > 0).all()

        tree = cKDTree(coordinates)

        # Count marker transcripts per lineage
        marker_counts = {}

        for lineage, genes in markers.items():

            available = [
                g for g in genes
                if g in expression.columns
            ]

            marker_counts[lineage] = (
                expression[available]
                .sum(axis=1)
                .to_numpy()
            )

        for radius in radii:

            neighborhoods = tree.query_ball_point(
                coordinates,
                r=radius
            )

            contamination = np.full(
                len(cells), np.nan
            )

            foreign_counts = np.full(
                len(cells), np.nan
            )

            eligible_neighbors = np.zeros(
                len(cells), dtype=int
            )

            for i, neighbors in enumerate(
                neighborhoods
            ):

                own_type = labels[i]

                if own_type not in incompatible:
                    continue

                neighbors = [
                    j for j in neighbors
                    if j != i
                    and labels[j] in incompatible[own_type]
                ]

                eligible_neighbors[i] = len(neighbors)

                if not neighbors:
                    continue

                neighboring_types = {
                    labels[j] for j in neighbors
                }

                foreign = sum(
                    marker_counts[lineage][i]
                    for lineage in neighboring_types
                )

                foreign_counts[i] = foreign

                contamination[i] = (
                    100 * foreign / totals[i]
                )

            valid = np.isfinite(contamination)

            n_eligible = int(valid.sum())

            cells[
                f"eligible_neighbors_{radius}um"
            ] = eligible_neighbors

            cells[
                f"contamination_{radius}um_pct"
            ] = contamination

            result = {
                "method": method,
                "region": region,
                "radius_um": radius,
                "total_qc_cells": len(cells),
                "eligible_cells": n_eligible,
                "eligible_cells_pct":
                    100 * n_eligible / len(cells),
                "mean_contamination_pct":
                    contamination[valid].mean()
                    if n_eligible else np.nan,
                "median_contamination_pct":
                    np.median(contamination[valid])
                    if n_eligible else np.nan,
                "cells_with_contamination_pct":
                    100 * (contamination[valid] > 0).mean()
                    if n_eligible else np.nan,
                "pooled_contamination_pct":
                    100 * foreign_counts[valid].sum()
                    / totals[valid].sum()
                    if n_eligible else np.nan
            }

            summary.append(result)

            print(
                f"{radius} um: "
                f"eligible={n_eligible}, "
                f"mean contamination="
                f"{result['mean_contamination_pct']:.3f}%, "
                f"affected cells="
                f"{result['cells_with_contamination_pct']:.2f}%"
            )

        cells.to_csv(
            folder / "neighbor_contamination.csv",
            index=False
        )

summary_df = pd.DataFrame(summary)

summary_df.to_csv(
    DATA / "neighbor_contamination_summary.csv",
    index=False
)

primary = summary_df[
    summary_df["radius_um"] == 20
]

primary.to_csv(
    DATA / "neighbor_contamination_primary.csv",
    index=False
)

print("\n--- PRIMARY RESULTS: 20 UM ---")
print(primary.round(3).to_string(index=False))

print("\nNeighbor contamination analysis complete.")