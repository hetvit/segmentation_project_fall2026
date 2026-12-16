from pathlib import Path
import pandas as pd
import numpy as np

BASE_DIR = Path(__file__).resolve().parent
SHARED_DIR = BASE_DIR / "Proseg" / "shared_regions"
RESULTS_DIR = BASE_DIR / "Proseg" / "results"

regions = [
    "stem_immunity",
    "tumor_epithelium",
    "stroma"
]

# Match Baysor marker definitions
markers = {
    "T_cell": ["CD3E", "CD3D", "CD3G", "TRAC"],
    "B_cell": ["CD19", "MS4A1", "CD79A"],
    "Epithelial": ["KRT8", "PERP"],
    "Fibroblast": ["COL1A2", "COL3A1"],
    "Endothelial": ["PECAM1", "VWF"],
    "Macrophage": ["CD163", "C1QA", "C1QB", "C1QC"]
}

incompatible_pairs = [
    ("T_cell", "Epithelial"),
    ("T_cell", "B_cell"),
    ("T_cell", "Fibroblast"),
    ("Epithelial", "Fibroblast"),
    ("Epithelial", "Macrophage"),
    ("Epithelial", "Endothelial")
]

def pair_count(counts):
    counts = counts.astype("int64")
    return int((counts * (counts - 1)).sum())

def percentage(numerator, denominator):
    if denominator == 0:
        return np.nan
    return 100 * numerator / denominator

summary = []
all_cells = []
purity_results = []

for region in regions:

    print(f"\n--- {region} ---")

    # 1. Load original and ProSeg transcript data
    original = pd.read_csv(
        SHARED_DIR / f"{region}_transcripts.csv"
    )

    proseg = pd.read_csv(
        RESULTS_DIR / region / "transcript_metadata.csv"
    )

    assert original["transcript_id"].is_unique
    assert proseg["transcript_id"].is_unique

    assert set(original["transcript_id"]) == set(
        proseg["transcript_id"]
    )

    data = original.merge(
        proseg[[
            "transcript_id",
            "assignment",
            "background"
        ]],
        on="transcript_id",
        validate="one_to_one"
    )

    # 2. Restrict analysis to core transcripts
    core = data[data["in_core"]].copy()

    core["is_blank"] = core["gene"].str.startswith(
        "Blank"
    )

    # ProSeg cell ID 0 is a valid assignment
    core["assigned"] = (
        core["assignment"].notna()
        & core["background"].eq(False)
    )

    nonblank = core[~core["is_blank"]].copy()
    blanks = core[core["is_blank"]].copy()

    assigned = nonblank[
        nonblank["assigned"]
    ].copy()

    assigned["cell_id"] = (
        assigned["assignment"].astype(int)
    )

    # 3. Transcript capture and blank assignment
    capture_pct = percentage(
        len(assigned),
        len(nonblank)
    )

    blank_assignment_pct = percentage(
        blanks["assigned"].sum(),
        len(blanks)
    )

    # 4. Individual cell metrics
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

    # Match Cellpose approximate diameter definition
    cells["approx_diameter_um"] = (
        (cells["x_max"] - cells["x_min"])
        + (cells["y_max"] - cells["y_min"])
    ) / 2

    cells["passes_qc"] = (
        cells["n_transcripts"] >= 10
    )

    n_cells = len(cells)

    under5_pct = percentage(
        (cells["n_transcripts"] < 5).sum(),
        n_cells
    )

    qc_retention_pct = percentage(
        cells["passes_qc"].sum(),
        n_cells
    )

    # 5. Incompatible marker co-expression
    expression = pd.crosstab(
        assigned["cell_id"],
        assigned["gene"]
    )

    positive = pd.DataFrame(index=cells.index)

    for lineage, genes in markers.items():

        present = [
            gene for gene in genes
            if gene in expression.columns
        ]

        positive[lineage] = (
            expression[present].sum(axis=1) >= 1
        ).reindex(cells.index, fill_value=False)

    cells["incompatible_markers"] = False

    for lineage1, lineage2 in incompatible_pairs:

        pair_name = f"{lineage1}_and_{lineage2}"

        both = (
            positive[lineage1]
            & positive[lineage2]
        )

        cells[pair_name] = both

        cells["incompatible_markers"] |= both

        purity_results.append({
            "region": region,
            "marker_pair": pair_name,
            "positive_cells": int(both.sum()),
            "total_cells": n_cells,
            "coexpression_pct": percentage(
                both.sum(), n_cells
            )
        })

    mixed_pct = percentage(
        cells["incompatible_markers"].sum(),
        n_cells
    )

    t_fib_pct = percentage(
        cells["T_cell_and_Fibroblast"].sum(),
        n_cells
    )

    # 6. Split and merged pairs relative to Cellpose
    jointly_assigned = assigned[
        assigned["cellpose_segmentation"].notna()
        & assigned["cellpose_segmentation"].ne(0)
    ].copy()

    prior_counts = jointly_assigned.groupby(
        "cellpose_segmentation"
    ).size()

    inferred_counts = jointly_assigned.groupby(
        "cell_id"
    ).size()

    joint_counts = jointly_assigned.groupby([
        "cellpose_segmentation",
        "cell_id"
    ]).size()

    shared_pairs = pair_count(joint_counts)
    prior_pairs = pair_count(prior_counts)
    inferred_pairs = pair_count(inferred_counts)

    split_pct = percentage(
        prior_pairs - shared_pairs,
        prior_pairs
    )

    merged_pct = percentage(
        inferred_pairs - shared_pairs,
        inferred_pairs
    )

    # 7. Save regional summary
    result = {
        "method": "ProSeg",
        "region": region,
        "input_core_transcripts": len(core),
        "nonblank_core_transcripts": len(nonblank),
        "assigned_nonblank_transcripts": len(assigned),
        "capture_pct": capture_pct,
        "blank_transcripts": len(blanks),
        "assigned_blank_transcripts": int(
            blanks["assigned"].sum()
        ),
        "blank_assignment_pct": blank_assignment_pct,
        "cell_count": n_cells,
        "input_gene_count": nonblank["gene"].nunique(),
        "assigned_gene_count": assigned["gene"].nunique(),
        "mean_transcripts_per_cell": (
            cells["n_transcripts"].mean()
        ),
        "median_transcripts_per_cell": (
            cells["n_transcripts"].median()
        ),
        "mean_genes_per_cell": cells["n_genes"].mean(),
        "median_genes_per_cell": cells["n_genes"].median(),
        "mean_diameter_um": (
            cells["approx_diameter_um"].mean()
        ),
        "median_diameter_um": (
            cells["approx_diameter_um"].median()
        ),
        "under5_pct": under5_pct,
        "qc_passing_cells": int(
            cells["passes_qc"].sum()
        ),
        "qc_retention_pct": qc_retention_pct,
        "qc_retained_transcripts": int(
            cells.loc[
                cells["passes_qc"], "n_transcripts"
            ].sum()
        ),
        "incompatible_marker_pct": mixed_pct,
        "T_fibroblast_pct": t_fib_pct,
        "jointly_assigned_transcripts": len(
            jointly_assigned
        ),
        "split_pairs_pct": split_pct,
        "merged_pairs_pct": merged_pct
    }

    summary.append(result)

    cells["region"] = region
    cells["method"] = "ProSeg"

    all_cells.append(cells.reset_index())

    print(pd.Series(result).to_string())

# 8. Export results
summary_df = pd.DataFrame(summary)

summary_df.to_csv(
    RESULTS_DIR / "proseg_additional_metrics.csv",
    index=False
)

pd.concat(all_cells, ignore_index=True).to_csv(
    RESULTS_DIR / "proseg_core_cell_metrics.csv",
    index=False
)

pd.DataFrame(purity_results).to_csv(
    RESULTS_DIR / "proseg_marker_purity.csv",
    index=False
)

print("\n--- FINAL SUMMARY ---")
print(summary_df.round(3).T.to_string())

print("\nAdditional ProSeg metrics complete.")