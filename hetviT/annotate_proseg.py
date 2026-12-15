from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

BASE_DIR = Path(__file__).resolve().parent
RESULTS_DIR = BASE_DIR / "Proseg" / "results"
EXPRESSION_DIR = RESULTS_DIR / "expression"
ANNOTATION_DIR = RESULTS_DIR / "annotation"

regions = [
    "stem_immunity",
    "tumor_epithelium",
    "stroma"
]

# Load reference profiles
broad_profiles = pd.read_csv(
    ANNOTATION_DIR / "reference_profiles_type_lvl1.csv",
    index_col=0
)

detailed_profiles = pd.read_csv(
    ANNOTATION_DIR / "reference_profiles_type_lvl2.csv",
    index_col=0
)

# Assign labels using cosine similarity
def annotate(expression, profiles):

    expression = expression[profiles.columns]

    similarities = cosine_similarity(
        expression,
        profiles
    )

    ranked = np.argsort(similarities, axis=1)

    best = ranked[:, -1]
    second = ranked[:, -2]

    rows = np.arange(len(expression))

    labels = profiles.index.to_numpy()[best]
    scores = similarities[rows, best]
    margins = scores - similarities[rows, second]

    return labels, scores, margins


for region in regions:

    print(f"\n--- {region} ---")

    expression = pd.read_csv(
        EXPRESSION_DIR / f"{region}_expression.csv",
        index_col=0
    )

    cells = pd.read_csv(
        EXPRESSION_DIR / f"{region}_qc_cells.csv"
    )

    # Apply the same normalization as reference profiles
    normalized = expression.div(
        expression.sum(axis=1),
        axis=0
    ) * 1000

    normalized = np.log1p(normalized)

    annotations = pd.DataFrame({
        "cell_id": expression.index
    })

    # Broad and detailed annotations
    for level, profiles in [
        ("type_lvl1", broad_profiles),
        ("type_lvl2", detailed_profiles)
    ]:

        labels, scores, margins = annotate(
            normalized,
            profiles
        )

        annotations[level] = labels
        annotations[f"{level}_similarity"] = scores
        annotations[f"{level}_margin"] = margins

    # Combine annotations with spatial coordinates
    annotated = cells.merge(
        annotations,
        on="cell_id",
        validate="one_to_one"
    )

    assert len(annotated) == len(expression)

    annotated.to_csv(
        ANNOTATION_DIR / f"{region}_annotated_cells.csv",
        index=False
    )

    print("Annotated cells:", len(annotated))

    print("\nBroad cell types:")
    print(annotated["type_lvl1"].value_counts())

    print("\nDetailed cell types:")
    print(annotated["type_lvl2"].value_counts())

    print("\nSimilarity and margin summary:")
    print(
        annotated[
            [
                "type_lvl1_similarity",
                "type_lvl1_margin",
                "type_lvl2_similarity",
                "type_lvl2_margin"
            ]
        ].describe().round(3)
    )

print("\nAnnotation complete.")