import gzip
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
REF_DIR = BASE_DIR / "Proseg" / "data" / "reference_counts"

files = [
    "barcodes.tsv.gz",
    "features.tsv.gz",
    "counts.mtx.gz"
]

for filename in files:

    print(f"\n--- {filename} ---")

    with gzip.open(REF_DIR / filename, "rt") as f:
        for i in range(5):
            print(f.readline().strip())