from pathlib import Path
import subprocess
import time

BASE_DIR = Path(__file__).resolve().parents[2]
SHARED_DIR = BASE_DIR / "Proseg" / "shared_regions"
RESULTS_DIR = BASE_DIR / "Proseg" / "results"

regions = ["stem_immunity", "tumor_epithelium", "stroma"]

for region in regions:

    print(f"\n--- Running ProSeg: {region} ---", flush=True)

    input_file = SHARED_DIR / f"{region}_transcripts.csv"
    output_dir = RESULTS_DIR / region

    output_dir.mkdir(parents=True, exist_ok=True)

    if not input_file.exists():
        raise FileNotFoundError(input_file)

    command = [
        "proseg",
        str(input_file),
        "--gene-column", "gene",
        "--transcript-id-column", "transcript_id",
        "--x-column", "global_x",
        "--y-column", "global_y",
        "--z-column", "global_z",
        "--fov-column", "fov",
        "--cell-id-column", "cellpose_segmentation",
        "--cell-id-unassigned", "0",
        "--use-cell-initialization",
        "--coordinate-scale", "1",
        "--ignore-z-coord",
        "--burnin-samples", "200",
        "--samples", "200",
        "--hillclimb", "50",
        "--recorded-samples", "100",
        "--output-path", str(output_dir),
        "--output-transcript-metadata", "transcript_metadata.csv",
        "--output-cell-metadata", "cell_metadata.csv",
        "--output-counts", "cell_counts.csv",
        "--output-cell-polygons", "cell_polygons.geojson"
    ]

    start = time.perf_counter()

    subprocess.run(command, check=True)

    elapsed = time.perf_counter() - start

    print(f"Completed: {region}")
    print(f"Runtime: {elapsed:.2f} seconds")

print("\nAll requested ProSeg runs completed.")