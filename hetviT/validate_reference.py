from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "Proseg" / "data"
REF_DIR = DATA_DIR / "reference_counts"
EXPRESSION_DIR = BASE_DIR / "Proseg" / "results" / "expression"

# Load reference barcodes
barcodes = pd.read_csv(
    REF_DIR / "barcodes.tsv.gz",
    header=None,
    dtype=str
)[0]

# Load reference gene names
features = pd.read_csv(
    REF_DIR / "features.tsv.gz",
    header=None,
    sep="\t",
    dtype=str
)[0]

# Load published cell annotations
metadata = pd.read_csv(
    DATA_DIR / "metadata.txt.gz",
    sep="\t",
    skiprows=[1],
    dtype={"NAME": str}
)

# Standardize barcode formatting
metadata["NAME"] = metadata["NAME"].str.zfill(7)

print("--- BARCODE VALIDATION ---")
print("Reference barcodes:", len(barcodes))
print("Unique barcodes:", barcodes.nunique())
print("Metadata cells:", len(metadata))

matched = metadata[
    metadata["NAME"].isin(barcodes)
].copy()

print("Matched metadata cells:", len(matched))
print(
    "Metadata match percentage:",
    round(100 * len(matched) / len(metadata), 2)
)

print("\n--- PATIENT COVERAGE ---")
print(matched["donor_id"].value_counts())

print("\n--- CELL TYPE COVERAGE ---")
print(pd.crosstab(
    matched["type_lvl1"],
    matched["donor_id"]
))

print("\n--- GENE VALIDATION ---")

expression = pd.read_csv(
    EXPRESSION_DIR / "stem_immunity_expression.csv",
    nrows=0
)

proseg_genes = set(expression.columns) - {"cell_id"}
reference_genes = set(features)

print("Reference genes:", len(reference_genes))
print("ProSeg genes:", len(proseg_genes))
print("Matching genes:", len(reference_genes & proseg_genes))
print("Reference-only genes:", reference_genes - proseg_genes)
print("ProSeg-only genes:", proseg_genes - reference_genes)