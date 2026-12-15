from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
SHARED_DIR = BASE_DIR / "Proseg" / "shared_regions"
RESULTS_DIR = BASE_DIR / "Proseg" / "results"
EXPRESSION_DIR = RESULTS_DIR / "expression"

EXPRESSION_DIR.mkdir(parents=True, exist_ok=True)

regions = ["stem_immunity", "tumor_epithelium", "stroma"]

cell_metrics = pd.read_csv(
    RESULTS_DIR / "individual_cell_metrics.csv"
)

MIN_TRANSCRIPTS = 10

# Establish a common biological gene list
all_genes = set()

for region in regions:

    original = pd.read_csv(
        SHARED_DIR / f"{region}_transcripts.csv",
        usecols=["gene"]
    )

    biological = original.loc[
        ~original["gene"].str.fullmatch(r"Blank-\d+", na=False),
        "gene"
    ]

    all_genes.update(biological.unique())

genes = sorted(all_genes)

print("Total biological gene features:", len(genes))

summary = []

for region in regions:

    print(f"\n--- {region} ---")

    # Load ProSeg transcript assignments
    transcripts = pd.read_csv(
        RESULTS_DIR / region / "transcript_metadata.csv"
    )

    # Retain assigned, non-background biological transcripts
    transcripts = transcripts[
        transcripts["assignment"].notna()
        & transcripts["background"].eq(False)
        & ~transcripts["gene"].str.fullmatch(
            r"Blank-\d+", na=False
        )
    ].copy()

    transcripts["cell_id"] = transcripts["assignment"].astype(int)

    # Select core-centroid ProSeg cells
    cells = cell_metrics[
        (cell_metrics["region"] == region)
        & (cell_metrics["method"] == "ProSeg_Cellpose_prior")
    ].copy()

    cells["cell_id"] = cells["cell_id"].astype(int)

    # Apply minimum transcript threshold
    qc_cells = cells[
        cells["n_transcripts"] >= MIN_TRANSCRIPTS
    ].copy()

    transcripts = transcripts[
        transcripts["cell_id"].isin(qc_cells["cell_id"])
    ]

    # Construct cell-by-gene expression matrix
    expression = pd.crosstab(
        transcripts["cell_id"],
        transcripts["gene"]
    )

    expression = expression.reindex(
        index=qc_cells["cell_id"],
        columns=genes,
        fill_value=0
    )

    # Validate expression counts against previous metrics
    expected_counts = (
        qc_cells.set_index("cell_id")["n_transcripts"]
        .reindex(expression.index)
    )

    assert expression.sum(axis=1).eq(expected_counts).all()

    # Export expression matrix
    expression.to_csv(
        EXPRESSION_DIR / f"{region}_expression.csv"
    )

    # Export corresponding cell metadata
    qc_cells.to_csv(
        EXPRESSION_DIR / f"{region}_qc_cells.csv",
        index=False
    )

    retention = 100 * len(qc_cells) / len(cells)

    summary.append({
        "region": region,
        "cells_before_qc": len(cells),
        "cells_after_qc": len(qc_cells),
        "cells_removed": len(cells) - len(qc_cells),
        "retention_pct": retention,
        "n_genes": len(genes),
        "total_transcripts": int(expression.to_numpy().sum())
    })

    print("Cells before QC:", len(cells))
    print("Cells after QC:", len(qc_cells))
    print(f"Cell retention: {retention:.2f}%")
    print("Expression matrix shape:", expression.shape)
    print("Expression count validation: PASSED")

summary_df = pd.DataFrame(summary)

summary_df.to_csv(
    EXPRESSION_DIR / "expression_qc_summary.csv",
    index=False
)

print("\n--- EXPRESSION QC SUMMARY ---")
print(summary_df.round(2).to_string(index=False))