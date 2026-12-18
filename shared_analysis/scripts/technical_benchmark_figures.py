from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "shared_analysis/results"
FIGURES = DATA / "figures"

FIGURES.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(
    DATA / "master_technical_metrics.csv"
)

methods = [
    "Cellpose",
    "Baysor_no_prior",
    "Baysor_with_prior",
    "ComSeg",
    "ProSeg"
]

method_labels = [
    "Cellpose",
    "Baysor\n(no prior)",
    "Baysor\n(with prior)",
    "ComSeg",
    "ProSeg"
]

regions = [
    "stem_immunity",
    "tumor_epithelium",
    "stroma"
]

region_labels = [
    "Stem-immunity",
    "Tumor epithelium",
    "Stroma"
]

colors = [
    "#4C78A8",
    "#E45756",
    "#72B7B2"
]

assert len(df) == 15
assert not df.duplicated(
    ["method", "region"]
).any()

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.labelsize": 10,
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
    "pdf.fonttype": 42,
    "ps.fonttype": 42
})


def grouped_bar(ax, metric, title, ylabel,
                ylim=None, panel=None):

    pivot = df.pivot(
        index="method",
        columns="region",
        values=metric
    ).reindex(
        index=methods,
        columns=regions
    )

    x = np.arange(len(methods))
    width = 0.25

    for i, region in enumerate(regions):

        ax.bar(
            x + (i - 1) * width,
            pivot[region].values,
            width=width,
            color=colors[i],
            label=region_labels[i],
            edgecolor="white",
            linewidth=0.4
        )

    ax.set_xticks(x)
    ax.set_xticklabels(method_labels, fontsize=8)
    ax.set_ylabel(ylabel)
    ax.set_title(title, loc="left", pad=10)

    ax.set_axisbelow(True)
    ax.grid(
        axis="y",
        alpha=0.2,
        linewidth=0.6
    )

    if ylim is not None:
        ax.set_ylim(ylim)
    else:
        ax.set_ylim(bottom=0)

    if panel:
        ax.text(
            -0.12, 1.10,
            panel,
            transform=ax.transAxes,
            fontsize=14,
            fontweight="bold"
        )


def save_figure(fig, name):

    fig.savefig(
        FIGURES / f"{name}.png",
        dpi=300,
        bbox_inches="tight"
    )

    fig.savefig(
        FIGURES / f"{name}.pdf",
        bbox_inches="tight"
    )

    plt.close(fig)

    print("Saved:", name)


# ==================================================
# FIGURE 2: MAIN TECHNICAL BENCHMARK
# ==================================================

fig, axes = plt.subplots(
    2, 3,
    figsize=(14, 8)
)

main_metrics = [
    (
        "capture_pct",
        "Transcript capture",
        "Non-blank transcripts assigned (%)",
        (0, 100)
    ),
    (
        "blank_assignment_pct",
        "Blank probe assignment",
        "Blank probes assigned (%)",
        (0, 100)
    ),
    (
        "median_transcripts_per_cell",
        "Transcripts per cell",
        "Median transcript count",
        None
    ),
    (
        "mean_diameter_um",
        "Approximate cell diameter",
        "Mean diameter (Âµm)",
        None
    ),
    (
        "incompatible_marker_pct",
        "Incompatible marker co-expression",
        "Cells with incompatible markers (%)",
        None
    ),
    (
        "mean_contamination_pct",
        "Neighbor-associated contamination",
        "Mean contamination proxy (%)",
        None
    )
]

for ax, metric, panel in zip(
    axes.flat,
    main_metrics,
    "ABCDEF"
):

    grouped_bar(
        ax,
        metric[0],
        metric[1],
        metric[2],
        ylim=metric[3],
        panel=panel
    )

handles, labels = axes[0, 0].get_legend_handles_labels()

fig.legend(
    handles,
    labels,
    loc="upper center",
    ncol=3,
    frameon=False,
    bbox_to_anchor=(0.5, 0.95)
)

fig.suptitle(
    "Technical performance across segmentation methods",
    fontsize=16,
    fontweight="bold",
    y=0.99
)

fig.tight_layout(
    rect=[0.02, 0.02, 0.98, 0.89],
    h_pad=3,
    w_pad=2
)

save_figure(
    fig,
    "figure2_technical_benchmark"
)


# ==================================================
# SUPPLEMENTARY FIGURE: ADDITIONAL TECHNICAL METRICS
# ==================================================

fig, axes = plt.subplots(
    2, 3,
    figsize=(14, 8)
)

supp_metrics = [
    (
        "cell_count",
        "Detected cells",
        "Cell count",
        None
    ),
    (
        "median_genes_per_cell",
        "Genes per cell",
        "Median gene count",
        None
    ),
    (
        "under5_pct",
        "Low-transcript cells",
        "Cells with <5 transcripts (%)",
        (0, 100)
    ),
    (
        "qc_retention_pct",
        "Quality-control retention",
        "Cells with â‰¥10 transcripts (%)",
        (0, 100)
    ),
    (
        "split_pairs_pct",
        "Split-pair disagreement",
        "Split pairs relative to Cellpose (%)",
        (0, 100)
    ),
    (
        "merged_pairs_pct",
        "Merged-pair disagreement",
        "Merged pairs relative to Cellpose (%)",
        (0, 100)
    )
]

for ax, metric, panel in zip(
    axes.flat,
    supp_metrics,
    "ABCDEF"
):

    grouped_bar(
        ax,
        metric[0],
        metric[1],
        metric[2],
        ylim=metric[3],
        panel=panel
    )

handles, labels = axes[0, 0].get_legend_handles_labels()

fig.legend(
    handles,
    labels,
    loc="upper center",
    ncol=3,
    frameon=False,
    bbox_to_anchor=(0.5, 0.95)
)

fig.suptitle(
    "Additional segmentation benchmarking metrics",
    fontsize=16,
    fontweight="bold",
    y=0.99
)

fig.tight_layout(
    rect=[0.02, 0.02, 0.98, 0.89],
    h_pad=3,
    w_pad=2
)

save_figure(
    fig,
    "supplementary_technical_metrics"
)


# ==================================================
# SUPPLEMENTARY FIGURE: NEIGHBOR RADIUS SENSITIVITY
# ==================================================

neighbor = pd.read_csv(
    DATA / "neighbor_contamination_summary.csv"
)

method_colors = [
    "#4C78A8",
    "#F58518",
    "#54A24B",
    "#B279A2",
    "#E45756"
]

fig, axes = plt.subplots(
    1, 3,
    figsize=(13, 4),
    sharey=True
)

for ax, region, label, panel in zip(
    axes,
    regions,
    region_labels,
    "ABC"
):

    subset = neighbor[
        neighbor["region"] == region
    ]

    for method, display, color in zip(
        methods,
        method_labels,
        method_colors
    ):

        values = subset[
            subset["method"] == method
        ].sort_values("radius_um")

        ax.plot(
            values["radius_um"],
            values["mean_contamination_pct"],
            marker="o",
            linewidth=1.8,
            color=color,
            label=display.replace("\n", " ")
        )

    ax.set_title(label)
    ax.set_xlabel(r"Neighborhood radius ($\mu$m)")
    ax.set_xticks([10, 20, 30])
    ax.set_ylim(0, neighbor["mean_contamination_pct"].max() * 1.15)
    ax.grid(axis="y", alpha=0.2)

    ax.text(
        -0.12, 1.08,
        panel,
        transform=ax.transAxes,
        fontsize=14,
        fontweight="bold"
    )

axes[0].set_ylabel(
    "Mean contamination proxy (%)"
)

handles, labels = axes[0].get_legend_handles_labels()

fig.legend(
    handles,
    labels,
    loc="upper center",
    ncol=5,
    frameon=False,
    bbox_to_anchor=(0.5, 0.93)
)

fig.suptitle(
    "Sensitivity of neighbor-associated contamination",
    fontsize=14,
    fontweight="bold"
)

fig.tight_layout(
    rect=[0.02, 0.02, 0.98, 0.80]
)

save_figure(
    fig,
    "supplementary_neighbor_sensitivity"
)

print("\nAll Aim 1 figures generated.")
