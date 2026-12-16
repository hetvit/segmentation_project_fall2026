import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from pathlib import Path

# ==================================================
# 1. Load dataset
# ==================================================

BASE_DIR = Path(__file__).resolve().parents[2]
DATA_PATH = BASE_DIR / "Proseg" / "data" / "tx_merfish_Pt43.csv"

print("Loading file:", DATA_PATH)
print("File exists:", DATA_PATH.exists())

df = pd.read_csv(DATA_PATH)

print("\nDataset dimensions:")
print(df.shape)

print("\nColumn names:")
print(df.columns.tolist())

print("\nFirst five rows:")
print(df.head().to_string())

print("\nDataset information:")
df.info()

print("\nMissing values:")
print(df.isna().sum())

print("\nSummary statistics:")
print(df.describe())

# Assign a unique ID to every transcript
df["transcript_id"] = df.index


# ==================================================
# 2. Basic dataset statistics
# ==================================================

print("\n--- Dataset Overview ---")
print("Total transcripts:", len(df))
print("Unique genes:", df["gene"].nunique())
print("Unique FOVs:", df["fov"].nunique())
print("Z planes:", sorted(df["global_z"].unique()))

for method in ["cellpose_segmentation", "baysor_segmentation"]:

    assigned = df[df[method] != 0]
    unassigned = df[df[method] == 0]

    transcripts_per_cell = assigned.groupby(method).size()
    genes_per_cell = assigned.groupby(method)["gene"].nunique()

    print(f"\n--- {method} ---")
    print("Assigned transcripts:", len(assigned))
    print("Unassigned transcripts:", len(unassigned))
    print("Assignment rate (%):", 100 * len(assigned) / len(df))
    print("Total cells:", assigned[method].nunique())
    print("Mean transcripts per cell:", transcripts_per_cell.mean())
    print("Median transcripts per cell:", transcripts_per_cell.median())
    print("Mean genes per cell:", genes_per_cell.mean())
    print("Median genes per cell:", genes_per_cell.median())


# ==================================================
# 3. Visualize tissue distribution
# ==================================================

sample = df.sample(n=200000, random_state=42)

plt.figure(figsize=(12, 10))

plt.scatter(
    sample["global_x"],
    sample["global_y"],
    s=0.3,
    alpha=0.5
)

plt.xlabel("Global X")
plt.ylabel("Global Y")
plt.title("Patient 43 - MERFISH Transcript Distribution")
plt.axis("equal")
plt.tight_layout()

plt.savefig(
    BASE_DIR / "Proseg" / "tissue_overview.png",
    dpi=300
)


# ==================================================
# 4. Spatial marker expression maps
# ==================================================

marker_groups = {
    "Immune": ["CD3D", "CD3E", "CD4", "CD8A"],
    "Stem immunity": ["TCF7", "PDCD1", "CCL19", "CXCL10", "CXCL11"],
    "mregDC": ["LAMP3", "CCR7", "FSCN1"],
    "Treg": ["FOXP3", "IL2RA", "CTLA4"],
    "Tumor epithelium": ["KRT8"],
    "Stroma": ["COL1A2", "COL3A1", "FAP", "PDGFRA"]
}

available_genes = set(df["gene"].unique())

fig, axes = plt.subplots(2, 3, figsize=(18, 12))

for ax, (region, markers) in zip(axes.flat, marker_groups.items()):

    present = [g for g in markers if g in available_genes]
    missing = [g for g in markers if g not in available_genes]

    print(f"\n{region}")
    print("Available markers:", present)
    print("Missing markers:", missing)

    subset = df[df["gene"].isin(present)]

    ax.scatter(
        sample["global_x"],
        sample["global_y"],
        s=0.1,
        color="lightgray",
        alpha=0.3
    )

    ax.scatter(
        subset["global_x"],
        subset["global_y"],
        s=0.5,
        color="red",
        alpha=0.5
    )

    ax.set_title(region)
    ax.set_xlabel("Global X")
    ax.set_ylabel("Global Y")
    ax.set_aspect("equal")
    ax.set_xlim(df["global_x"].min(), df["global_x"].max())
    ax.set_ylim(df["global_y"].min(), df["global_y"].max())

plt.tight_layout()

plt.savefig(
    BASE_DIR / "Proseg" / "marker_expression_maps.png",
    dpi=300
)


# ==================================================
# 5. Divide tissue into square regions
# ==================================================

grid_size = 1000

df["grid_x"] = (df["global_x"] // grid_size).astype(int)
df["grid_y"] = (df["global_y"] // grid_size).astype(int)

grid = df.groupby(["grid_x", "grid_y"]).size().to_frame(
    "total_transcripts"
)


# ==================================================
# 6. Calculate marker enrichment
# ==================================================

for region in ["Stem immunity", "Tumor epithelium", "Stroma"]:

    subset = df[df["gene"].isin(marker_groups[region])]

    counts = subset.groupby(["grid_x", "grid_y"]).size()

    grid[region] = counts.reindex(grid.index, fill_value=0)

    grid[region + "_pct"] = (
        100 * grid[region] / grid["total_transcripts"]
    )

# Exclude squares with very few transcripts
grid = grid[grid["total_transcripts"] >= 10000]


# ==================================================
# 7. Identify marker-based candidate regions
# ==================================================

for region in ["Stem immunity", "Tumor epithelium", "Stroma"]:

    print(f"\nTop candidates for {region}:")
    print(grid.nlargest(5, region + "_pct").to_string())

# Original marker-based candidates
regions = {
    "Stem immunity": (4000, 0, "green"),
    "Tumor epithelium": (7000, 3000, "red"),
    "Stroma": (5000, 4000, "orange")
}

fig, ax = plt.subplots(figsize=(12, 10))

ax.scatter(
    sample["global_x"],
    sample["global_y"],
    s=0.3,
    color="lightgray"
)

for name, (x, y, color) in regions.items():

    rect = Rectangle(
        (x, y),
        grid_size,
        grid_size,
        edgecolor=color,
        facecolor="none",
        linewidth=2.5,
        label=name
    )

    ax.add_patch(rect)

ax.set_xlabel("Global X")
ax.set_ylabel("Global Y")
ax.set_title("Patient 43 - Marker-Based Candidate Regions")
ax.set_aspect("equal")
ax.legend()

plt.tight_layout()

plt.savefig(
    BASE_DIR / "Proseg" / "candidate_regions.png",
    dpi=300
)


# ==================================================
# 8. Load published tissue annotations
# ==================================================

metadata = pd.read_csv(
    BASE_DIR / "Proseg" / "data" / "metadata.txt.gz",
    sep="\t",
    skiprows=[1],
    dtype={"NAME": str}
)

spatial = pd.read_csv(
    BASE_DIR / "Proseg" / "data" / "spatial_Pt43.txt.gz",
    sep="\t",
    skiprows=[1],
    dtype={"NAME": str}
)

metadata = metadata[metadata["donor_id"] == "Pt43"]

# Merge spatial coordinates and annotations
annotated = spatial.merge(metadata, on="NAME")

print("\nTotal published annotated cells:", len(annotated))

print("\nPublished region counts:")
print(annotated["hubType"].value_counts())

print("\nAvailable metadata columns:")
print(annotated.columns.tolist())

# Plot published regions
fig, ax = plt.subplots(figsize=(12, 10))

colors = {
    "tumor": "teal",
    "hybrid_hub": "blue",
    "immune_hub": "orange",
    "vascular": "red"
}

for region, color in colors.items():

    subset = annotated[annotated["hubType"] == region]

    ax.scatter(
        subset["X"],
        subset["Y"],
        s=1,
        color=color,
        label=region
    )

ax.set_xlabel("Global X")
ax.set_ylabel("Global Y")
ax.set_title("Patient 43 - Published Region Annotations")
ax.set_aspect("equal")
ax.legend()

plt.tight_layout()

plt.savefig(
    BASE_DIR / "Proseg" / "published_regions.png",
    dpi=300
)


# ==================================================
# 9. Rank regions using published annotations
# ==================================================

annotated["grid_x"] = (
    annotated["X"] // grid_size
).astype(int)

annotated["grid_y"] = (
    annotated["Y"] // grid_size
).astype(int)

region_counts = pd.crosstab(
    [annotated["grid_x"], annotated["grid_y"]],
    annotated["hubType"]
)

region_counts["total_cells"] = (
    annotated.groupby(["grid_x", "grid_y"])
    .size()
    .reindex(region_counts.index)
)

for region in ["hybrid_hub", "tumor"]:

    region_counts[region + "_pct"] = (
        100 * region_counts[region]
        / region_counts["total_cells"]
    )

# Preliminary minimum cell count
region_counts = region_counts[
    region_counts["total_cells"] >= 500
].copy()

for region in ["hybrid_hub", "tumor"]:

    print(f"\nTop candidates for {region}:")

    print(
        region_counts.nlargest(
            5, region + "_pct"
        ).to_string()
    )


# ==================================================
# 10. Inspect published cell-type annotations
# ==================================================

print("\nLevel 1 cell types:")
print(annotated["type_lvl1"].value_counts())

print("\nLevel 2 cell types:")
print(annotated["type_lvl2"].value_counts())


# ==================================================
# 11. Identify candidate stromal regions
# ==================================================

fibroblast_mask = (
    annotated["type_lvl1"].str.contains(
        "fibro", case=False, na=False
    )
    |
    annotated["type_lvl2"].str.contains(
        "fibro", case=False, na=False
    )
)

fibroblast_counts = (
    annotated[fibroblast_mask]
    .groupby(["grid_x", "grid_y"])
    .size()
)

region_counts["fibroblasts"] = fibroblast_counts.reindex(
    region_counts.index,
    fill_value=0
)

region_counts["fibroblast_pct"] = (
    100 * region_counts["fibroblasts"]
    / region_counts["total_cells"]
)

# Include transcript counts for candidate comparison
region_counts["total_transcripts"] = (
    df.groupby(["grid_x", "grid_y"])
    .size()
    .reindex(region_counts.index, fill_value=0)
)

print("\nTop five stroma candidates:")

print(
    region_counts.nlargest(5, "fibroblast_pct")
    .to_string()
)


# ==================================================
# 12. Select preliminary candidate regions
# ==================================================

candidate_regions = {
    "Stem immunity": (9, 1),
    "Tumor epithelium": (7, 3)
}

# Select the most fibroblast-enriched region
# with sufficient transcripts and annotated cells

stroma_candidates = region_counts[
    region_counts["total_transcripts"] >= 10000
].copy()

if (
    not stroma_candidates.empty
    and stroma_candidates["fibroblasts"].max() > 0
):

    stroma_grid = (
        stroma_candidates["fibroblast_pct"].idxmax()
    )

    candidate_regions["Stroma"] = stroma_grid

else:
    print("\nWARNING: No suitable fibroblast region identified.")

print("\nPreliminary selected regions:")

for name, (gx, gy) in candidate_regions.items():

    print(
        name,
        "X:", gx * grid_size, "-", (gx + 1) * grid_size,
        "Y:", gy * grid_size, "-", (gy + 1) * grid_size
    )


# ==================================================
# 13. Validate candidate region composition
# ==================================================

for name, (gx, gy) in candidate_regions.items():

    cells = annotated[
        (annotated["grid_x"] == gx)
        & (annotated["grid_y"] == gy)
    ]

    transcripts = df[
        (df["grid_x"] == gx)
        & (df["grid_y"] == gy)
    ]

    print(f"\n========== {name} ==========")

    print("X range:", gx * grid_size, (gx + 1) * grid_size)
    print("Y range:", gy * grid_size, (gy + 1) * grid_size)

    print("Total annotated cells:", len(cells))
    print("Total transcripts:", len(transcripts))
    print("Unique genes:", transcripts["gene"].nunique())

    print("\nPublished region composition:")
    print(cells["hubType"].value_counts())

    print("\nLevel 1 cell types:")
    print(cells["type_lvl1"].value_counts())

    print("\nLevel 2 cell types:")
    print(cells["type_lvl2"].value_counts())

    print("\nCell-type percentages:")
    print(
        cells["type_lvl1"].value_counts(normalize=True)
        .mul(100).round(2)
    )

    # Check biologically relevant cell types
    treg_count = cells["type_lvl2"].str.contains(
        "Treg", case=False, na=False
    ).sum()

    mregdc_count = cells["type_lvl2"].str.contains(
        "mreg", case=False, na=False
    ).sum()

    tcf7_count = cells["type_lvl2"].str.contains(
        "TCF7", case=False, na=False
    ).sum()

    epithelial_count = cells["type_lvl1"].str.contains(
        "epithelial", case=False, na=False
    ).sum()

    fibroblast_count = (
        cells["type_lvl1"].str.contains(
            "fibro", case=False, na=False
        )
        |
        cells["type_lvl2"].str.contains(
            "fibro", case=False, na=False
        )
    ).sum()

    print("\nBiologically relevant cell counts:")
    print("Treg cells:", treg_count)
    print("mregDC cells:", mregdc_count)
    print("TCF7+ cells:", tcf7_count)
    print("Epithelial cells:", epithelial_count)
    print("Fibroblast cells:", fibroblast_count)

    # Marker expression within each region
    print("\nMarker transcript counts:")

    for group, markers in marker_groups.items():

        marker_count = transcripts["gene"].isin(markers).sum()

        print(f"{group}: {marker_count}")

    # Published segmentation assignment rates
    print("\nPublished segmentation assignment rates:")

    for method in ["cellpose_segmentation", "baysor_segmentation"]:

        assignment_rate = (
            100 * (transcripts[method] != 0).mean()
        )

        print(f"{method}: {assignment_rate:.2f}%")


# ==================================================
# 14. Visualize updated candidate regions
# ==================================================

fig, ax = plt.subplots(figsize=(12, 10))

# Transcript background
ax.scatter(
    sample["global_x"],
    sample["global_y"],
    s=0.3,
    color="lightgray",
    alpha=0.5
)

# Published region annotations
for region, color in colors.items():

    subset = annotated[annotated["hubType"] == region]

    ax.scatter(
        subset["X"],
        subset["Y"],
        s=1,
        color=color,
        alpha=0.5,
        label=region
    )

# Candidate region boundaries
box_colors = {
    "Stem immunity": "green",
    "Tumor epithelium": "red",
    "Stroma": "purple"
}

for name, (gx, gy) in candidate_regions.items():

    x = gx * grid_size
    y = gy * grid_size

    rect = Rectangle(
        (x, y),
        grid_size,
        grid_size,
        edgecolor=box_colors[name],
        facecolor="none",
        linewidth=3,
        label=name + " candidate"
    )

    ax.add_patch(rect)

ax.set_xlabel("Global X")
ax.set_ylabel("Global Y")
ax.set_title("Patient 43 - Updated Candidate Regions")
ax.set_aspect("equal")
ax.legend()

plt.tight_layout()

plt.savefig(
    BASE_DIR / "Proseg" / "updated_candidate_regions.png",
    dpi=300
)

print("\nAnalysis complete.")

# ==================================================
# 15. Evaluate spatial coverage of candidate regions
# ==================================================

subgrid_size = 100
total_subgrids = (grid_size // subgrid_size) ** 2

for name, (gx, gy) in candidate_regions.items():

    transcripts = df[
        (df["grid_x"] == gx) &
        (df["grid_y"] == gy)
    ].copy()

    cells = annotated[
        (annotated["grid_x"] == gx) &
        (annotated["grid_y"] == gy)
    ].copy()

    # Divide each candidate into 100 smaller squares
    transcript_bins = transcripts.groupby([
        transcripts["global_x"] // subgrid_size,
        transcripts["global_y"] // subgrid_size
    ]).size()

    cell_bins = cells.groupby([
        cells["X"] // subgrid_size,
        cells["Y"] // subgrid_size
    ]).size()

    tissue_coverage = (
        100 * (transcript_bins >= 10).sum()
        / total_subgrids
    )

    annotation_coverage = (
        100 * (cell_bins >= 1).sum()
        / total_subgrids
    )

    print(f"\n--- {name} coverage ---")
    print(f"Tissue coverage: {tissue_coverage:.2f}%")
    print(f"Annotation coverage: {annotation_coverage:.2f}%")

    # ==================================================
# 16. Optimize tumor and stroma region boundaries
# ==================================================

for name in ["Tumor epithelium", "Stroma"]:

    gx, gy = candidate_regions[name]

    x0 = gx * grid_size
    y0 = gy * grid_size

    results = []

    for dx in [-500, -250, 0, 250, 500]:
        for dy in [-500, -250, 0, 250, 500]:

            x = x0 + dx
            y = y0 + dy

            transcripts = df[
                (df["global_x"] >= x) &
                (df["global_x"] < x + 1000) &
                (df["global_y"] >= y) &
                (df["global_y"] < y + 1000)
            ]

            cells = annotated[
                (annotated["X"] >= x) &
                (annotated["X"] < x + 1000) &
                (annotated["Y"] >= y) &
                (annotated["Y"] < y + 1000)
            ]

            if len(cells) < 500:
                continue

            transcript_bins = transcripts.groupby([
                (transcripts["global_x"] - x) // 100,
                (transcripts["global_y"] - y) // 100
            ]).size()

            cell_bins = cells.groupby([
                (cells["X"] - x) // 100,
                (cells["Y"] - y) // 100
            ]).size()

            tissue_coverage = (transcript_bins >= 10).sum()
            annotation_coverage = len(cell_bins)

            epithelial_pct = (
                100 * (cells["type_lvl1"] == "Epithelial").mean()
            )

            fibroblast_pct = (
                100 * (cells["type_lvl1"] == "Fibroblast").mean()
            )

            results.append({
                "x": x,
                "y": y,
                "transcripts": len(transcripts),
                "cells": len(cells),
                "tissue_coverage": tissue_coverage,
                "annotation_coverage": annotation_coverage,
                "epithelial_pct": epithelial_pct,
                "fibroblast_pct": fibroblast_pct
            })

    results = pd.DataFrame(results)

    target = (
        "epithelial_pct"
        if name == "Tumor epithelium"
        else "fibroblast_pct"
    )

    # Prefer regions with at least 80% coverage
    eligible = results[
        (results["tissue_coverage"] >= 80) &
        (results["annotation_coverage"] >= 80)
    ]

    print(f"\n--- Optimized {name} candidates ---")

    if not eligible.empty:
        print(eligible.nlargest(5, target).to_string(index=False))
    else:
        print("No candidates meet both coverage thresholds.")
        print(
            results.nlargest(5, "annotation_coverage")
            .to_string(index=False)
        )
# ==================================================
# 17. Export selected tissue regions
# ==================================================

OUTPUT_DIR = BASE_DIR / "Proseg" / "shared_regions"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

final_regions = {
    "stem_immunity": (9000, 1000),
    "tumor_epithelium": (6500, 2500),
    "stroma": (5500, 3250)
}

region_summary = []

fig, ax = plt.subplots(figsize=(12, 10))

ax.scatter(
    sample["global_x"],
    sample["global_y"],
    s=0.3,
    color="lightgray"
)

for region, color in colors.items():

    subset = annotated[annotated["hubType"] == region]

    ax.scatter(
        subset["X"],
        subset["Y"],
        s=1,
        color=color,
        alpha=0.5,
        label=region
    )

final_colors = {
    "stem_immunity": "green",
    "tumor_epithelium": "red",
    "stroma": "purple"
}

# Include surrounding tissue to reduce edge effects
buffer = 50

for name, (x, y) in final_regions.items():

    transcripts = df[
        (df["global_x"] >= x - buffer) &
        (df["global_x"] < x + 1000 + buffer) &
        (df["global_y"] >= y - buffer) &
        (df["global_y"] < y + 1000 + buffer)
    ].copy()

    # Identify transcripts inside the evaluation region
    transcripts["in_core"] = (
        (transcripts["global_x"] >= x) &
        (transcripts["global_x"] < x + 1000) &
        (transcripts["global_y"] >= y) &
        (transcripts["global_y"] < y + 1000)
    )

    transcripts = transcripts.drop(
        columns=["grid_x", "grid_y"]
    )

    cells = annotated[
        (annotated["X"] >= x) &
        (annotated["X"] < x + 1000) &
        (annotated["Y"] >= y) &
        (annotated["Y"] < y + 1000)
    ].copy()

    # Export segmentation input
    transcripts.to_csv(
        OUTPUT_DIR / f"{name}_transcripts.csv",
        index=False
    )

    # Export published biological reference
    cells.to_csv(
        OUTPUT_DIR / f"{name}_reference_cells.csv",
        index=False
    )

    region_summary.append({
        "region": name,
        "x_min": x,
        "x_max": x + 1000,
        "y_min": y,
        "y_max": y + 1000,
        "buffer": buffer,
        "core_transcripts": transcripts["in_core"].sum(),
        "total_transcripts": len(transcripts),
        "annotated_cells": len(cells)
    })

    rect = Rectangle(
        (x, y),
        1000,
        1000,
        edgecolor=final_colors[name],
        facecolor="none",
        linewidth=3,
        label=name
    )

    ax.add_patch(rect)

    print(f"\nExported {name}")
    print("Core transcripts:", transcripts["in_core"].sum())
    print("Transcripts including buffer:", len(transcripts))
    print("Reference cells:", len(cells))

summary = pd.DataFrame(region_summary)

summary.to_csv(
    OUTPUT_DIR / "region_summary.csv",
    index=False
)

ax.set_xlabel("Global X")
ax.set_ylabel("Global Y")
ax.set_title("Patient 43 - Selected Benchmarking Regions")
ax.set_aspect("equal")
ax.legend()

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "final_regions.png",
    dpi=300
)

print("\nFinal region summary:")
print(summary.to_string(index=False))

print("\nFiles saved to:", OUTPUT_DIR)

# ==================================================
# 18. Final regional benchmarking statistics
# ==================================================

baseline_results = []
composition_results = []
marker_results = []

for name in final_regions:

    transcripts = pd.read_csv(
        OUTPUT_DIR / f"{name}_transcripts.csv"
    )

    cells = pd.read_csv(
        OUTPUT_DIR / f"{name}_reference_cells.csv"
    )

    core = transcripts[transcripts["in_core"]].copy()

    assert transcripts["transcript_id"].is_unique

    # Published segmentation baseline metrics
    for method in [
        "cellpose_segmentation",
        "baysor_segmentation"
    ]:

        assigned = core[core[method] != 0]

        transcripts_per_cell = assigned.groupby(method).size()

        genes_per_cell = (
            assigned.groupby(method)["gene"].nunique()
        )

        baseline_results.append({
            "region": name,
            "method": method,
            "total_transcripts": len(core),
            "assigned_transcripts": len(assigned),
            "unassigned_transcripts": len(core) - len(assigned),
            "assignment_rate_pct": 100 * len(assigned) / len(core),
            "cells_intersecting_core": assigned[method].nunique(),
            "mean_core_transcripts_per_cell": transcripts_per_cell.mean(),
            "median_core_transcripts_per_cell": transcripts_per_cell.median(),
            "mean_core_genes_per_cell": genes_per_cell.mean(),
            "median_core_genes_per_cell": genes_per_cell.median()
        })

    # Published cell-type composition
    for level in ["type_lvl1", "type_lvl2", "hubType"]:

        counts = cells[level].value_counts(dropna=False)

        for label, count in counts.items():

            composition_results.append({
                "region": name,
                "annotation_level": level,
                "cell_type": label,
                "count": count,
                "percentage": 100 * count / len(cells)
            })

    # Marker enrichment
    for group, markers in marker_groups.items():

        count = core["gene"].isin(markers).sum()

        marker_results.append({
            "region": name,
            "marker_group": group,
            "marker_transcripts": count,
            "percentage": 100 * count / len(core)
        })


# Export final benchmarking statistics
baseline_df = pd.DataFrame(baseline_results)
composition_df = pd.DataFrame(composition_results)
marker_df = pd.DataFrame(marker_results)

baseline_df.to_csv(
    OUTPUT_DIR / "baseline_segmentation_metrics.csv",
    index=False
)

composition_df.to_csv(
    OUTPUT_DIR / "reference_cell_composition.csv",
    index=False
)

marker_df.to_csv(
    OUTPUT_DIR / "regional_marker_enrichment.csv",
    index=False
)

print("\n--- Final baseline segmentation metrics ---")
print(baseline_df.round(2).to_string(index=False))

print("\n--- Final regional cell-type composition ---")
print(composition_df.round(2).to_string(index=False))

print("\n--- Final regional marker enrichment ---")
print(marker_df.round(2).to_string(index=False))

print("\nFinal preprocessing complete.")
# Display all figures
plt.show()