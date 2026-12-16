from pathlib import Path
import pandas as pd
import numpy as np
import json
import gzip
from shapely.geometry import shape

BASE_DIR = Path(__file__).resolve().parents[2]
RESULTS_DIR = BASE_DIR / "Proseg" / "results"

regions = ["stem_immunity", "tumor_epithelium", "stroma"]

# Load previously calculated cell metrics
cell_metrics = pd.read_csv(
    RESULTS_DIR / "individual_cell_metrics.csv"
)

all_morphology = []
summary = []

for region in regions:

    print(f"\n--- {region} ---")

    polygon_file = (
        RESULTS_DIR / region / "cell_polygons.geojson"
    )

    # Handle compressed or uncompressed GeoJSON
    with open(polygon_file, "rb") as f:
        compressed = f.read(2) == b"\x1f\x8b"

    opener = gzip.open if compressed else open

    with opener(polygon_file, "rt", encoding="utf-8") as f:
        polygons = json.load(f)

    # Select ProSeg cells with centroids inside the core
    core_cells = cell_metrics[
        (cell_metrics["region"] == region)
        & (cell_metrics["method"] == "ProSeg_Cellpose_prior")
    ].copy()

    core_ids = set(core_cells["cell_id"].astype(int))

    records = []
    invalid_count = 0

    for feature in polygons["features"]:

        cell_id = int(feature["properties"]["cell"])

        if cell_id not in core_ids:
            continue

        geom = shape(feature["geometry"])

        if geom.is_empty or not geom.is_valid:
            invalid_count += 1
            continue

        # Area and perimeter
        area = geom.area
        perimeter = geom.length

        if area <= 0 or perimeter <= 0:
            invalid_count += 1
            continue

        # Circularity
        circularity = 4 * np.pi * area / perimeter**2

        # Solidity
        hull_area = geom.convex_hull.area

        solidity = (
            area / hull_area if hull_area > 0 else np.nan
        )

        # Aspect ratio from minimum rotated rectangle
        rectangle = geom.minimum_rotated_rectangle

        aspect_ratio = np.nan

        if rectangle.geom_type == "Polygon":

            coords = np.array(rectangle.exterior.coords)

            lengths = np.linalg.norm(
                np.diff(coords, axis=0), axis=1
            )

            if lengths.min() > 0:
                aspect_ratio = lengths.max() / lengths.min()

        # Number of disconnected polygon components
        n_components = (
            len(geom.geoms)
            if geom.geom_type == "MultiPolygon"
            else 1
        )

        records.append({
            "region": region,
            "cell_id": cell_id,
            "area_um2": area,
            "perimeter_um": perimeter,
            "circularity": circularity,
            "aspect_ratio": aspect_ratio,
            "solidity": solidity,
            "n_components": n_components
        })

    morphology = pd.DataFrame(records)

    morphology = morphology.merge(
        core_cells,
        on=["region", "cell_id"],
        how="left",
        validate="one_to_one"
    )

    all_morphology.append(morphology)

    summary.append({
        "region": region,
        "n_cells": len(morphology),
        "mean_area_um2": morphology["area_um2"].mean(),
        "median_area_um2": morphology["area_um2"].median(),
        "mean_perimeter_um": morphology["perimeter_um"].mean(),
        "mean_circularity": morphology["circularity"].mean(),
        "mean_aspect_ratio": morphology["aspect_ratio"].mean(),
        "mean_solidity": morphology["solidity"].mean(),
        "fragmented_cells_pct":
            100 * (morphology["n_components"] > 1).mean()
    })

    print("Expected core cells:", len(core_cells))
    print("Matched valid polygons:", len(morphology))
    print("Invalid or degenerate polygons:", invalid_count)
    print("Unmatched core cells:", len(core_cells) - len(morphology))

# Export individual morphology measurements
morphology_df = pd.concat(all_morphology, ignore_index=True)

morphology_df.to_csv(
    RESULTS_DIR / "proseg_individual_morphology.csv",
    index=False
)

# Export regional summary
summary_df = pd.DataFrame(summary)

summary_df.to_csv(
    RESULTS_DIR / "proseg_morphology_summary.csv",
    index=False
)

print("\n--- MORPHOLOGY SUMMARY ---")
print(summary_df.round(3).to_string(index=False))