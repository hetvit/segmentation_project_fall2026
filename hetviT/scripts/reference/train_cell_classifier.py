from pathlib import Path
import pandas as pd
import numpy as np
import joblib

from scipy.io import mmread
from scipy import sparse
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, accuracy_score

BASE_DIR = Path(__file__).resolve().parents[2]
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

# Load sparse expression matrix
print("Loading reference expression matrix...")

counts = mmread(
    REF_DIR / "counts.mtx.gz"
).T.tocsr()

assert counts.shape == (len(barcodes), len(genes))

# Apply transcript QC
totals = np.asarray(counts.sum(axis=1)).ravel()
qc = totals >= 10

counts = counts[qc]
metadata = metadata.iloc[np.flatnonzero(qc)].copy()
totals = totals[qc]

# Normalize expression
normalized = sparse.diags(
    1000 / totals
) @ counts

normalized = normalized.tocsr()
normalized.data = np.log1p(normalized.data)

del counts

# Define training and validation patients
train_mask = metadata["donor_id"].isin(
    ["Pt38", "Pt67", "Pt73"]
).to_numpy()

test_mask = metadata["donor_id"].eq("Pt43").to_numpy()

X_test = normalized[test_mask]

# Train broad and detailed classifiers
for level in ["type_lvl1", "type_lvl2"]:

    print(f"\n--- Training {level} classifier ---", flush=True)

    # Limit training size to reduce computation
    rng = np.random.default_rng(42)
    train_indices = np.flatnonzero(train_mask)
    labels = metadata[level].to_numpy()

    selected = []

    for cell_type in sorted(metadata[level].dropna().unique()):

        indices = train_indices[
            labels[train_indices] == cell_type
        ]

        if len(indices) > 10000:
            indices = rng.choice(
                indices,
                size=10000,
                replace=False
            )

        selected.extend(indices)

    selected = np.array(selected, dtype=int)

    X_train = normalized[selected]
    y_train = labels[selected]
    y_test = labels[test_mask]

    print("Training cells:", len(y_train))
    print("Validation cells:", len(y_test))

    model = LogisticRegression(
        solver="lbfgs",
        max_iter=500,
        random_state=42
    )

    model.fit(X_train, y_train)

    predicted = model.predict(X_test)

    accuracy = accuracy_score(y_test, predicted)

    print(f"Validation accuracy: {accuracy * 100:.2f}%")

    report = pd.DataFrame(
        classification_report(
            y_test,
            predicted,
            output_dict=True,
            zero_division=0
        )
    ).T

    print(report.round(3).to_string())

    report.to_csv(
        ANNOTATION_DIR / f"logistic_validation_{level}.csv"
    )

    # Save classifier and gene ordering
    joblib.dump(
        {
            "model": model,
            "genes": genes
        },
        ANNOTATION_DIR / f"classifier_{level}.joblib"
    )

    del X_train

print("\nClassifier training complete.")