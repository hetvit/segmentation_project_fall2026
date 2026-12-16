from pathlib import Path
import pandas as pd
import numpy as np
import joblib

ROOT = Path(__file__).resolve().parent.parent

SHARED = ROOT / "hetviT/Proseg/shared_regions"
PROSEG = ROOT / "hetviT/Proseg/results"
BAYSOR = ROOT / "hetviP/Baysor"
COMSEG = ROOT / "Aditi/segmentation_outputs/comseg"

OUTPUT = ROOT / "results/shared_analysis"
OUTPUT.mkdir(parents=True, exist_ok=True)

# Primary Baysor prior setting (provisional)
PRIOR = "0.7"

regions = {
    "stem_immunity": (9000, 1000),
    "tumor_epithelium": (6500, 2500),
    "stroma": (5500, 3250)
}

methods = [
    "Cellpose",
    "Baysor_no_prior",
    "Baysor_with_prior",
    "ComSeg",
    "ProSeg"
]

# Load existing trained classifiers
classifiers = {}

for level in ["type_lvl1", "type_lvl2"]:
    classifiers[level] = joblib.load(
        PROSEG / "annotation" /
        f"classifier_{level}.joblib"
    )


def load_assignments(method, region, original):

    if method == "Cellpose":

        assignments = original[[
            "transcript_id",
            "cellpose_segmentation"
        ]].copy()

        assignments["cell_id"] = (
            assignments["cellpose_segmentation"]
            .where(
                assignments["cellpose_segmentation"] != 0
            )
        )

    elif method in [
        "Baysor_no_prior",
        "Baysor_with_prior"
    ]:

        setting = (
            "no_prior"
            if method == "Baysor_no_prior"
            else PRIOR
        )

        assignments = pd.read_csv(
            BAYSOR / setting / region /
            "segmentation.csv.gz"
        )

        assignments["cell_id"] = (
            assignments["cell"].where(
                assignments["is_noise"].eq(False)
                & assignments["cell"].notna()
                & ~assignments["cell"].astype(str).isin(
                    ["0", "cell_0"]
                )
            )
        )

    elif method == "ComSeg":

        assignments = pd.read_csv(
            COMSEG / region /
            "transcript_assignments.csv"
        )

        # Assumes positive IDs identify ComSeg cells
        assignments["cell_id"] = (
            assignments["cell_id"].where(
                assignments["cell_id"] > 0
            )
        )

    elif method == "ProSeg":

        assignments = pd.read_csv(
            PROSEG / region /
            "transcript_metadata.csv"
        )

        # Cell ID 0 is valid for ProSeg
        assignments["cell_id"] = (
            assignments["assignment"].where(
                assignments["background"].eq(False)
                & assignments["assignment"].notna()
            )
        )

    assert assignments["transcript_id"].is_unique

    unexpected = (
        set(assignments["transcript_id"])
        - set(original["transcript_id"])
    )

    assert not unexpected, (
        f"Unexpected transcript IDs: {len(unexpected)}"
    )

    if "gene" in assignments.columns:

        check = original[[
            "transcript_id", "gene"
        ]].merge(
            assignments[["transcript_id", "gene"]],
            on="transcript_id",
            suffixes=("_original", "_method")
        )

        assert (
            check["gene_original"]
            == check["gene_method"]
        ).all(), "Gene mismatch"

    missing = (
        set(original["transcript_id"])
        - set(assignments["transcript_id"])
    )

    print("Missing transcript IDs:", len(missing))

    return assignments[[
        "transcript_id", "cell_id"
    ]]


summary = []

for region, (x0, y0) in regions.items():

    original = pd.read_csv(
        SHARED / f"{region}_transcripts.csv"
    )

    assert original["transcript_id"].is_unique

    for method in methods:

        print("\n" + "=" * 60)
        print(method, region)
        print("=" * 60)

        out_dir = OUTPUT / method / region
        out_dir.mkdir(parents=True, exist_ok=True)

        # 1. Standardize assignments
        assignments = load_assignments(
            method, region, original
        )

        data = original[[
            "transcript_id",
            "gene",
            "global_x",
            "global_y",
            "global_z",
            "in_core"
        ]].merge(
            assignments,
            on="transcript_id",
            how="left",
            validate="one_to_one"
        )

        data["assigned"] = data["cell_id"].notna()

        data["is_blank"] = data["gene"].str.startswith(
            "Blank"
        )

        # Retain standardized assignments
        data.to_csv(
            out_dir / "transcript_assignments.csv.gz",
            index=False,
            compression="gzip"
        )

        # 2. Remove blank and unassigned transcripts
        assigned = data[
            data["assigned"] & ~data["is_blank"]
        ].copy()

        # 3. Calculate cell metadata using buffered data
        cells = assigned.groupby("cell_id").agg(
            centroid_x=("global_x", "mean"),
            centroid_y=("global_y", "mean"),
            n_transcripts=("gene", "size"),
            n_genes=("gene", "nunique")
        )

        # Select cells whose centroids lie in the core
        cells = cells[
            cells["centroid_x"].between(
                x0, x0 + 1000, inclusive="left"
            )
            & cells["centroid_y"].between(
                y0, y0 + 1000, inclusive="left"
            )
        ].copy()

        before_qc = len(cells)

        # 4. Apply shared QC threshold
        cells = cells[
            cells["n_transcripts"] >= 10
        ].copy()

        if cells.empty:
            raise ValueError(
                f"No QC-passing cells: {method}, {region}"
            )

        selected = assigned[
            assigned["cell_id"].isin(cells.index)
        ]

        # 5. Construct expression matrix
        expression = pd.crosstab(
            selected["cell_id"],
            selected["gene"]
        ).reindex(
            cells.index,
            fill_value=0
        )

        assert np.array_equal(
            expression.sum(axis=1).values,
            cells["n_transcripts"].values
        )

        expression.to_csv(
            out_dir / "cell_gene_matrix.csv"
        )

        # 6. Apply existing classifiers
        for level, bundle in classifiers.items():

            model = bundle["model"]
            genes = bundle["genes"]

            X = expression.reindex(
                columns=genes,
                fill_value=0
            )

            # Same normalization as classifier training
            X = X.div(
                X.sum(axis=1), axis=0
            ) * 1000

            X = np.log1p(X)

            probabilities = model.predict_proba(
                X.to_numpy()
            )

            best = probabilities.argmax(axis=1)
            confidence = probabilities.max(axis=1)

            labels = model.classes_[best]

            cells[level] = labels
            cells[f"{level}_confidence"] = confidence

            cells[f"{level}_filtered"] = np.where(
                confidence >= 0.5,
                labels,
                "Unknown"
            )

        # 7. Save standardized annotations
        cells["method"] = method
        cells["region"] = region

        cells.reset_index().to_csv(
            out_dir / "cell_annotations.csv",
            index=False
        )

        broad_classified = (
            cells["type_lvl1_filtered"] != "Unknown"
        ).sum()

        detailed_classified = (
            cells["type_lvl2_filtered"] != "Unknown"
        ).sum()

        summary.append({
            "method": method,
            "region": region,
            "cells_before_qc": before_qc,
            "cells_after_qc": len(cells),
            "qc_retention_pct":
                100 * len(cells) / before_qc,
            "broad_classified": broad_classified,
            "broad_classified_pct":
                100 * broad_classified / len(cells),
            "detailed_classified": detailed_classified,
            "detailed_classified_pct":
                100 * detailed_classified / len(cells)
        })

        print("Cells before QC:", before_qc)
        print("Cells after QC:", len(cells))

        print("\nBroad cell types:")
        print(
            cells["type_lvl1_filtered"].value_counts()
        )

        print("\nKey immune populations:")

        for label, count in (
            cells["type_lvl2_filtered"]
            .value_counts().items()
        ):
            if any(
                term in label
                for term in ["Treg", "mreg", "TCF7"]
            ):
                print(label, count)

# 8. Export overall summary
summary_df = pd.DataFrame(summary)

summary_df.to_csv(
    OUTPUT / "annotation_summary.csv",
    index=False
)

print("\n--- FINAL ANNOTATION SUMMARY ---")
print(summary_df.round(2).to_string(index=False))

print("\nAll methods annotated successfully.")