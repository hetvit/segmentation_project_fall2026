from pathlib import Path
import pandas as pd
import numpy as np
import joblib

BASE_DIR = Path(__file__).resolve().parent
RESULTS_DIR = BASE_DIR / "Proseg" / "results"
EXPRESSION_DIR = RESULTS_DIR / "expression"
ANNOTATION_DIR = RESULTS_DIR / "annotation"

regions = [
    "stem_immunity",
    "tumor_epithelium",
    "stroma"
]

# Load trained classifiers
classifiers = {
    level: joblib.load(
        ANNOTATION_DIR / f"classifier_{level}.joblib"
    )
    for level in ["type_lvl1", "type_lvl2"]
}

summary = []

for region in regions:

    print(f"\n--- {region} ---")

    expression = pd.read_csv(
        EXPRESSION_DIR / f"{region}_expression.csv",
        index_col=0
    )

    cells = pd.read_csv(
        EXPRESSION_DIR / f"{region}_qc_cells.csv"
    )

    # Apply consistent normalization
    normalized = expression.div(
        expression.sum(axis=1),
        axis=0
    ) * 1000

    normalized = np.log1p(normalized)

    annotations = pd.DataFrame({
        "cell_id": expression.index
    })

    for level, classifier in classifiers.items():

        model = classifier["model"]
        genes = classifier["genes"]

        X = normalized[genes].to_numpy()

        probabilities = model.predict_proba(X)

        best = probabilities.argmax(axis=1)

        annotations[level] = model.classes_[best]

        annotations[f"{level}_confidence"] = (
            probabilities.max(axis=1)
        )

        # Flag uncertain predictions
        annotations[f"{level}_filtered"] = np.where(
            annotations[f"{level}_confidence"] >= 0.5,
            annotations[level],
            "Unknown"
        )

    annotated = cells.merge(
        annotations,
        on="cell_id",
        validate="one_to_one"
    )

    assert len(annotated) == len(expression)

    annotated.to_csv(
        ANNOTATION_DIR / f"{region}_final_annotations.csv",
        index=False
    )

    print("Total cells:", len(annotated))

    for level in ["type_lvl1", "type_lvl2"]:

        labels = annotated[f"{level}_filtered"]

        print(f"\n{level}:")
        print(labels.value_counts())

        unknown = labels.eq("Unknown").sum()

        summary.append({
            "region": region,
            "annotation_level": level,
            "total_cells": len(annotated),
            "classified_cells": len(annotated) - unknown,
            "unknown_cells": unknown,
            "classified_pct": (
                100 * (len(annotated) - unknown)
                / len(annotated)
            )
        })

summary_df = pd.DataFrame(summary)

summary_df.to_csv(
    ANNOTATION_DIR / "final_annotation_summary.csv",
    index=False
)

print("\n--- FINAL ANNOTATION SUMMARY ---")
print(summary_df.round(2).to_string(index=False))