from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent

files = {
    "Cellpose": (
        ROOT / "hetviT/Proseg/shared_regions/"
        "stem_immunity_transcripts.csv"
    ),

    "Baysor_no_prior": (
        ROOT / "hetviP/Baysor/no_prior/stem_immunity/"
        "segmentation.csv.gz"
    ),

    "Baysor_with_prior": (
        ROOT / "hetviP/Baysor/0.7/stem_immunity/"
        "segmentation.csv.gz"
    ),

    "ComSeg": (
        ROOT / "Aditi/segmentation_outputs/comseg/"
        "stem_immunity/transcript_assignments.csv"
    ),

    "ProSeg": (
        ROOT / "hetviT/Proseg/results/stem_immunity/"
        "transcript_metadata.csv"
    )
}

for method, path in files.items():

    print("\n" + "=" * 60)
    print(method)
    print("=" * 60)

    if not path.exists():
        print("FILE NOT FOUND:", path)
        continue

    df = pd.read_csv(path, nrows=5)

    print("\nColumns:")
    print(df.columns.tolist())

    print("\nFirst 5 rows:")
    print(df.to_string(index=False))

# Check existing classifier files
annotation_dir = (
    ROOT / "hetviT/Proseg/results/annotation"
)

print("\n--- Classifier availability ---")

for level in ["type_lvl1", "type_lvl2"]:

    path = annotation_dir / f"classifier_{level}.joblib"

    print(path.name, "Exists:", path.exists())