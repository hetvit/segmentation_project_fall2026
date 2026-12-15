from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
SHARED_DIR = BASE_DIR / "Proseg" / "shared_regions"
RESULTS_DIR = BASE_DIR / "Proseg" / "results"

regions = ["stem_immunity", "tumor_epithelium", "stroma"]

benchmark_results = []

for region in regions:

    print(f"\n{'=' * 60}")
    print(f"REGION: {region}")
    print("=" * 60)

    # ==================================================
    # 1. Load datasets
    # ==================================================

    original = pd.read_csv(
        SHARED_DIR / f"{region}_transcripts.csv"
    )

    proseg = pd.read_csv(
        RESULTS_DIR / region / "transcript_metadata.csv"
    )

    cells = pd.read_csv(
        RESULTS_DIR / region / "cell_metadata.csv"
    )

    # ==================================================
    # 2. Validate transcript and cell IDs
    # ==================================================

    original_ids = set(original["transcript_id"])
    proseg_ids = set(proseg["transcript_id"])

    missing = len(original_ids - proseg_ids)
    unexpected = len(proseg_ids - original_ids)

    invalid_assignments = len(
        set(proseg["assignment"].dropna())
        - set(cells["cell"])
    )

    print("\n--- Validation ---")
    print("Original transcripts:", len(original))
    print("ProSeg transcripts:", len(proseg))
    print("Missing transcripts:", missing)
    print("Unexpected transcripts:", unexpected)
    print("Invalid cell assignments:", invalid_assignments)

    assert original["transcript_id"].is_unique
    assert proseg["transcript_id"].is_unique
    assert cells["cell"].is_unique
    assert missing == 0
    assert unexpected == 0
    assert invalid_assignments == 0

    # ==================================================
    # 3. Merge and isolate core region
    # ==================================================

    merged = original.merge(
        proseg[["transcript_id", "assignment", "background"]],
        on="transcript_id",
        how="left",
        validate="one_to_one"
    )

    core = merged[merged["in_core"]].copy()

    print("Core transcripts:", len(core))

    # ==================================================
    # 4. Define valid assignments
    # ==================================================

    methods = {
        "Cellpose_published": (
            "cellpose_segmentation",
            core["cellpose_segmentation"].notna()
            & core["cellpose_segmentation"].ne(0)
        ),
        "Baysor_with_prior_published": (
            "baysor_segmentation",
            core["baysor_segmentation"].notna()
            & core["baysor_segmentation"].ne(0)
        ),
        "ProSeg_Cellpose_prior": (
            "assignment",
            core["assignment"].notna()
            & core["background"].eq(False)
        )
    }

    # ==================================================
    # 5. Calculate technical metrics
    # ==================================================

    for method, (column, assigned) in methods.items():

        assigned_data = core.loc[assigned]

        transcripts_per_cell = (
            assigned_data.groupby(column).size()
        )

        genes_per_cell = (
            assigned_data.groupby(column)["gene"].nunique()
        )

        benchmark_results.append({
            "region": region,
            "method": method,
            "total_transcripts": len(core),
            "assigned_transcripts": int(assigned.sum()),
            "unassigned_transcripts": int((~assigned).sum()),
            "assignment_rate_pct": 100 * assigned.mean(),
            "n_cells": len(transcripts_per_cell),
            "mean_transcripts_per_cell":
                transcripts_per_cell.mean(),
            "median_transcripts_per_cell":
                transcripts_per_cell.median(),
            "std_transcripts_per_cell":
                transcripts_per_cell.std(),
            "mean_genes_per_cell":
                genes_per_cell.mean(),
            "median_genes_per_cell":
                genes_per_cell.median(),
            "cells_below_10_transcripts_pct":
                100 * (transcripts_per_cell < 10).mean()
        })

        print(f"\n--- {method} ---")
        print(f"Assignment rate: {100 * assigned.mean():.2f}%")
        print(f"Number of cells: {len(transcripts_per_cell)}")
        print(f"Mean transcripts/cell: "
              f"{transcripts_per_cell.mean():.2f}")
        print(f"Median transcripts/cell: "
              f"{transcripts_per_cell.median():.2f}")
        print(f"Mean genes/cell: {genes_per_cell.mean():.2f}")

# ==================================================
# 6. Export consolidated benchmarking results
# ==================================================

benchmark_df = pd.DataFrame(benchmark_results)

output_file = RESULTS_DIR / "technical_benchmarking.csv"

benchmark_df.to_csv(output_file, index=False)

print("\n--- CONSOLIDATED BENCHMARKING RESULTS ---")
print(benchmark_df.round(2).to_string(index=False))

print(f"\nResults saved to: {output_file}")