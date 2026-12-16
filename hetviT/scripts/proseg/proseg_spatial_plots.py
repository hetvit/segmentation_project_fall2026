from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import json
import gzip
from shapely.geometry import shape, box
from matplotlib.collections import LineCollection

BASE_DIR = Path(__file__).resolve().parents[2]
SHARED_DIR = BASE_DIR / "Proseg" / "shared_regions"
RESULTS_DIR = BASE_DIR / "Proseg" / "results"
FIGURES_DIR = BASE_DIR / "Proseg" / "figures"

FIGURES_DIR.mkdir(parents=True, exist_ok=True)

regions = {
    "stem_immunity": (9000, 1000),
    "tumor_epithelium": (6500, 2500),
    "stroma": (5500, 3250)
}

# Visualize a 100 x 100 µm central window
WINDOW_SIZE = 100

for region, (x_min, y_min) in regions.items():

    print(f"Plotting {region}...")

    cx = x_min + 500
    cy = y_min + 500

    xmin = cx - WINDOW_SIZE / 2
    xmax = cx + WINDOW_SIZE / 2
    ymin = cy - WINDOW_SIZE / 2
    ymax = cy + WINDOW_SIZE / 2

    window = box(xmin, ymin, xmax, ymax)

    # Load transcripts
    original = pd.read_csv(
        SHARED_DIR / f"{region}_transcripts.csv"
    )

    proseg = pd.read_csv(
        RESULTS_DIR / region / "transcript_metadata.csv"
    )

    merged = original.merge(
        proseg[["transcript_id", "assignment", "background"]],
        on="transcript_id",
        validate="one_to_one"
    )

    transcripts = merged[
        merged["global_x"].between(xmin, xmax)
        & merged["global_y"].between(ymin, ymax)
    ].copy()

    transcripts = transcripts[
        ~transcripts["gene"].str.fullmatch(
            r"Blank-\d+", na=False
        )
    ]

    # Load segmentation polygons
    polygon_file = (
        RESULTS_DIR / region / "cell_polygons.geojson"
    )

    with open(polygon_file, "rb") as f:
        compressed = f.read(2) == b"\x1f\x8b"

    opener = gzip.open if compressed else open

    with opener(polygon_file, "rt", encoding="utf-8") as f:
        polygons = json.load(f)

    boundaries = []

    for feature in polygons["features"]:

        geom = shape(feature["geometry"])

        if geom.is_empty or not geom.intersects(window):
            continue

        parts = (
            list(geom.geoms)
            if geom.geom_type == "MultiPolygon"
            else [geom]
        )

        for part in parts:
            boundaries.append(list(part.exterior.coords))

            for interior in part.interiors:
                boundaries.append(list(interior.coords))

    # Create figure
    fig, ax = plt.subplots(figsize=(8, 8))

    ax.set_facecolor("#FAFAFA")

    ax.add_collection(
        LineCollection(
            boundaries,
            colors="#333333",
            linewidths=0.7,
            alpha=0.8
        )
    )

    assigned = (
        transcripts["assignment"].notna()
        & transcripts["background"].eq(False)
    )

    ax.scatter(
        transcripts.loc[assigned, "global_x"],
        transcripts.loc[assigned, "global_y"],
        s=5,
        color="#4477AA",
        alpha=0.8,
        label="Assigned transcripts"
    )

    ax.scatter(
        transcripts.loc[~assigned, "global_x"],
        transcripts.loc[~assigned, "global_y"],
        s=5,
        color="#CC6677",
        alpha=0.8,
        label="Unassigned/background"
    )

    ax.set_xlim(xmin, xmax)
    ax.set_ylim(ymin, ymax)
    ax.set_aspect("equal")

    ax.set_xlabel("X (µm)")
    ax.set_ylabel("Y (µm)")

    ax.set_title(
        f"ProSeg: {region.replace('_', ' ').title()}"
    )

    ax.legend(loc="upper right", fontsize=8)

    fig.tight_layout()

    fig.savefig(
        FIGURES_DIR / f"proseg_spatial_{region}.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

    print("Transcripts in window:", len(transcripts))

print("\nAll spatial segmentation figures generated.")