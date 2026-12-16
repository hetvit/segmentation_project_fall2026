from pathlib import Path
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "results/shared_analysis"
SHARED = ROOT / "hetviT/Proseg/shared_regions"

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

markers = {
    "T_cell": ["CD3E", "CD3D", "CD3G", "TRAC"],
    "B_cell": ["CD19", "MS4A1", "CD79A"],
    "Epithelial": ["KRT8", "PERP"],
    "Fibroblast": ["COL1A2", "COL3A1"],
    "Endothelial": ["PECAM1", "VWF"],
    "Macrophage": ["CD163", "C1QA", "C1QB", "C1QC"]
}

pairs = [
    ("T_cell", "Epithelial"),
    ("T_cell", "B_cell"),
    ("T_cell", "Fibroblast"),
    ("Epithelial", "Fibroblast"),
    ("Epithelial", "Macrophage"),
    ("Epithelial", "Endothelial")
]


def pct(numerator, denominator):
    return (
        100 * numerator / denominator
        if denominator > 0 else np.nan
    )


def pair_count(counts):
    counts = counts.astype("int64")
    return int((counts * (counts - 1)).sum())


summary = []
purity_summary = []

for region in regions:

    original = pd.read_csv(
        SHARED / f"{region}_transcripts.csv",
        usecols=[
            "transcript_id",
            "cellpose_segmentation"
        ]
    )

    for method in methods:

        print(f"\n--- {method}: {region} ---")

        folder = DATA / method / region

        data = pd.read_csv(
            folder / "transcript_assignments.csv.gz",
            dtype={"cell_id": str}
        )

        data = data.merge(
            original,
            on="transcript_id",
            validate="one_to_one"
        )

        # 1. Restrict technical evaluation to core
        core = data[data["in_core"]].copy()

        nonblank = core[~core["is_blank"]].copy()
        blanks = core[core["is_blank"]].copy()

        assigned = nonblank[
            nonblank["assigned"]
            & nonblank["cell_id"].notna()
        ].copy()

        # 2. Cell-level metrics
        cells = assigned.groupby("cell_id").agg(
            n_transcripts=("gene", "size"),
            n_genes=("gene", "nunique"),
            centroid_x=("global_x", "mean"),
            centroid_y=("global_y", "mean"),
            x_min=("global_x", "min"),
            x_max=("global_x", "max"),
            y_min=("global_y", "min"),
            y_max=("global_y", "max")
        )

        cells["approx_diameter_um"] = (
            (cells["x_max"] - cells["x_min"])
            + (cells["y_max"] - cells["y_min"])
        ) / 2

        cells["passes_qc"] = (
            cells["n_transcripts"] >= 10
        )

        n_cells = len(cells)

        # 3. Incompatible marker co-expression
        expression = pd.crosstab(
            assigned["cell_id"],
            assigned["gene"]
        )

        positive = pd.DataFrame(index=cells.index)

        for lineage, genes in markers.items():

            available = [
                g for g in genes
                if g in expression.columns
            ]

            positive[lineage] = (
                expression[available].sum(axis=1) >= 1
            ).reindex(cells.index, fill_value=False)

        cells["incompatible_markers"] = False

        for a, b in pairs:

            pair_name = f"{a}_and_{b}"

            both = positive[a] & positive[b]

            cells[pair_name] = both
            cells["incompatible_markers"] |= both

            purity_summary.append({
                "method": method,
                "region": region,
                "marker_pair": pair_name,
                "positive_cells": int(both.sum()),
                "total_cells": n_cells,
                "coexpression_pct": pct(
                    both.sum(), n_cells
                )
            })

        # 4. Split/merge disagreement with Cellpose
        joint = assigned[
            assigned["cellpose_segmentation"].notna()
            & assigned["cellpose_segmentation"].ne(0)
        ].copy()

        prior_pairs = pair_count(
            joint.groupby(
                "cellpose_segmentation"
            ).size()
        )

        inferred_pairs = pair_count(
            joint.groupby("cell_id").size()
        )

        shared_pairs = pair_count(
            joint.groupby([
                "cellpose_segmentation",
                "cell_id"
            ]).size()
        )

        # 5. Regional summary
        result = {
            "method": method,
            "region": region,

            # Capture
            "input_core_transcripts": len(core),
            "nonblank_core_transcripts": len(nonblank),
            "assigned_nonblank_transcripts": len(assigned),
            "capture_pct": pct(
                len(assigned), len(nonblank)
            ),
            "blank_assignment_pct": pct(
                blanks["assigned"].sum(),
                len(blanks)
            ),

            # Morphology
            "cell_count": n_cells,
            "mean_diameter_um":
                cells["approx_diameter_um"].mean(),
            "median_diameter_um":
                cells["approx_diameter_um"].median(),

            # Expression
            "mean_transcripts_per_cell":
                cells["n_transcripts"].mean(),
            "median_transcripts_per_cell":
                cells["n_transcripts"].median(),
            "mean_genes_per_cell":
                cells["n_genes"].mean(),
            "median_genes_per_cell":
                cells["n_genes"].median(),

            # QC
            "under5_pct": pct(
                (cells["n_transcripts"] < 5).sum(),
                n_cells
            ),
            "qc_passing_cells": int(
                cells["passes_qc"].sum()
            ),
            "qc_retention_pct": pct(
                cells["passes_qc"].sum(),
                n_cells
            ),
            "qc_retained_transcripts": int(
                cells.loc[
                    cells["passes_qc"],
                    "n_transcripts"
                ].sum()
            ),

            # Purity
            "incompatible_marker_pct": pct(
                cells["incompatible_markers"].sum(),
                n_cells
            ),
            "T_fibroblast_pct": pct(
                cells["T_cell_and_Fibroblast"].sum(),
                n_cells
            ),

            # Segmentation disagreement
            "jointly_assigned_transcripts": len(joint),
            "split_pairs_pct": pct(
                prior_pairs - shared_pairs,
                prior_pairs
            ),
            "merged_pairs_pct": pct(
                inferred_pairs - shared_pairs,
                inferred_pairs
            )
        }

        summary.append(result)

        cells.reset_index().to_csv(
            folder / "technical_cell_metrics.csv",
            index=False
        )

        print(
            f"Cells: {n_cells}, "
            f"Capture: {result['capture_pct']:.2f}%, "
            f"QC retention: "
            f"{result['qc_retention_pct']:.2f}%"
        )

# 6. Combine technical results
master = pd.DataFrame(summary)

# Add previously calculated neighbor contamination
neighbor = pd.read_csv(
    DATA / "neighbor_contamination_summary.csv"
)

neighbor = neighbor[
    neighbor["radius_um"] == 20
][[
    "method",
    "region",
    "eligible_cells",
    "eligible_cells_pct",
    "mean_contamination_pct",
    "median_contamination_pct",
    "cells_with_contamination_pct",
    "pooled_contamination_pct"
]]

master = master.merge(
    neighbor,
    on=["method", "region"],
    how="left",
    validate="one_to_one"
)

assert len(master) == 15

assert master["eligible_cells"].notna().all()

# 7. Export final tables
master.to_csv(
    DATA / "master_technical_metrics.csv",
    index=False
)

pd.DataFrame(purity_summary).to_csv(
    DATA / "master_marker_purity.csv",
    index=False
)

# Concise report summary
columns = [
    "method",
    "region",
    "cell_count",
    "capture_pct",
    "blank_assignment_pct",
    "median_transcripts_per_cell",
    "median_genes_per_cell",
    "mean_diameter_um",
    "qc_retention_pct",
    "incompatible_marker_pct",
    "mean_contamination_pct",
    "split_pairs_pct",
    "merged_pairs_pct"
]

master[columns].to_csv(
    DATA / "technical_report_summary.csv",
    index=False
)

print("\n--- FINAL TECHNICAL BENCHMARK ---")
print(
    master[columns]
    .round(3)
    .to_string(index=False)
)

print("\nAim 1 technical benchmarking complete.")