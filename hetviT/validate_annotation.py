from pathlib import Path
import pandas as pd
import numpy as np
from scipy.io import mmread
from scipy import sparse
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.metrics import classification_report, accuracy_score

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "Proseg" / "data"
REF_DIR = DATA_DIR / "reference_counts"
ANNOTATION_DIR = BASE_DIR / "Proseg" / "results" / "annotation"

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
metadata = metadata.set_index("NAME").loc[barcodes]

# Load expression matrix
print("Loading reference expression matrix...")

counts = mmread(
    REF_DIR / "counts.mtx.gz"
).T.tocsr()

# Select only Patient 43
mask = metadata["donor_id"].eq("Pt43").to_numpy()

counts = counts[mask]
metadata = metadata.iloc[np.flatnonzero(mask)].copy()

# Apply consistent QC
totals = np.asarray(counts.sum(axis=1)).ravel()
qc = totals >= 10

counts = counts[qc]
metadata = metadata.iloc[np.flatnonzero(qc)].copy()
totals = totals[qc]

# Normalize expression
normalized = sparse.diags(1000 / totals) @ counts
normalized = normalized.tocsr()
normalized.data = np.log1p(normalized.data)

print("Pt43 validation cells:", len(metadata))

# Validate broad and detailed annotations
for level in ["type_lvl1", "type_lvl2"]:

    profiles = pd.read_csv(
        ANNOTATION_DIR / f"reference_profiles_{level}.csv",
        index_col=0
    )

    profiles = profiles[genes]

    similarities = cosine_similarity(
        normalized,
        profiles.to_numpy()
    )

    best = similarities.argmax(axis=1)
    predicted = profiles.index.to_numpy()[best]
    actual = metadata[level].to_numpy()

    print(f"\n--- {level} VALIDATION ---")

    print(
        "Overall accuracy:",
        round(accuracy_score(actual, predicted) * 100, 2),
        "%"
    )

    report = classification_report(
        actual,
        predicted,
        zero_division=0,
        output_dict=True
    )

    report_df = pd.DataFrame(report).T

    print(report_df.round(3).to_string())

    report_df.to_csv(
        ANNOTATION_DIR / f"validation_{level}.csv"
    )

    confusion = pd.crosstab(
        pd.Series(actual, name="Actual"),
        pd.Series(predicted, name="Predicted")
    )

    confusion.to_csv(
        ANNOTATION_DIR / f"confusion_{level}.csv"
    )

print("\nAnnotation validation complete.")