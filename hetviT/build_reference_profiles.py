from pathlib import Path
import pandas as pd
import numpy as np
from scipy.io import mmread
from scipy import sparse

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "Proseg" / "data"
REF_DIR = DATA_DIR / "reference_counts"
OUTPUT_DIR = BASE_DIR / "Proseg" / "results" / "annotation"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Load reference identifiers
barcodes = pd.read_csv(
    REF_DIR / "barcodes.tsv.gz",
    header=None,
    dtype=str
)[0]

genes = pd.read_csv(
    REF_DIR / "features.tsv.gz",
    header=None,
    sep="\t"
)[0].tolist()

metadata = pd.read_csv(
    DATA_DIR / "metadata.txt.gz",
    sep="\t",
    skiprows=[1],
    dtype={"NAME": str}
)

metadata["NAME"] = metadata["NAME"].str.zfill(7)

# Align metadata with expression matrix
metadata = metadata.set_index("NAME").loc[barcodes]

# Load sparse expression matrix
print("Loading reference expression matrix...")

counts = mmread(
    REF_DIR / "counts.mtx.gz"
).T.tocsr()

assert counts.shape == (len(barcodes), len(genes))

print("Reference matrix shape:", counts.shape)

# Exclude Pt43 from reference profile construction
train_mask = metadata["donor_id"].isin(
    ["Pt38", "Pt67", "Pt73"]
).to_numpy()

counts = counts[train_mask]
metadata = metadata.iloc[np.flatnonzero(train_mask)].copy()

# Apply consistent transcript QC
totals = np.asarray(counts.sum(axis=1)).ravel()

qc_mask = totals >= 10

counts = counts[qc_mask]
metadata = metadata.iloc[np.flatnonzero(qc_mask)].copy()
totals = totals[qc_mask]

# Normalize expression and log-transform
normalized = sparse.diags(
    1000 / totals
) @ counts

normalized = normalized.tocsr()
normalized.data = np.log1p(normalized.data)

print("Reference cells after QC:", len(metadata))

# Generate broad and detailed reference profiles
for level in ["type_lvl1", "type_lvl2"]:

    profiles = {}
    cell_numbers = {}

    labels = metadata[level].to_numpy()

    for cell_type in sorted(metadata[level].dropna().unique()):

        mask = labels == cell_type

        profiles[cell_type] = np.asarray(
            normalized[mask].mean(axis=0)
        ).ravel()

        cell_numbers[cell_type] = int(mask.sum())

    profiles_df = pd.DataFrame.from_dict(
        profiles,
        orient="index",
        columns=genes
    )

    profiles_df.index.name = "cell_type"

    profiles_df.to_csv(
        OUTPUT_DIR / f"reference_profiles_{level}.csv"
    )

    print(f"\n--- {level} ---")
    print("Number of profiles:", len(profiles_df))
    print(pd.Series(cell_numbers).to_string())

print("\nReference profile construction complete.")