from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

BASE_DIR = Path(__file__).resolve().parents[2]
RESULTS_DIR = BASE_DIR / "Proseg" / "results"
FIGURES_DIR = BASE_DIR / "Proseg" / "figures"

FIGURES_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(
    RESULTS_DIR / "proseg_individual_morphology.csv"
)

regions = [
    "stem_immunity",
    "tumor_epithelium",
    "stroma"
]

labels = [
    "Stem-immunity",
    "Tumor epithelium",
    "Stroma"
]

colors = ["#4477AA", "#CC6677", "#228833"]

metrics = {
    "area_um2": "Cell area (µm²)",
    "perimeter_um": "Cell perimeter (µm)",
    "circularity": "Circularity",
    "aspect_ratio": "Aspect ratio",
    "solidity": "Solidity"
}

# ==================================================
# 1. Morphology distributions
# ==================================================

for metric, ylabel in metrics.items():

    values = [
        df.loc[df["region"] == region, metric].dropna()
        for region in regions
    ]

    fig, ax = plt.subplots(figsize=(7, 5))

    bp = ax.boxplot(
        values,
        tick_labels=labels,
        patch_artist=True,
        showfliers=False
    )

    for patch, color in zip(bp["boxes"], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)

    ax.set_ylabel(ylabel)
    ax.set_title(f"ProSeg: {ylabel} by tissue region")
    ax.grid(axis="y", alpha=0.2)

    fig.tight_layout()

    fig.savefig(
        FIGURES_DIR / f"proseg_{metric}.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

# ==================================================
# 2. Fragmentation comparison
# ==================================================

fragmentation = [
    100 * (
        df.loc[df["region"] == region, "n_components"] > 1
    ).mean()
    for region in regions
]

fig, ax = plt.subplots(figsize=(7, 5))

bars = ax.bar(labels, fragmentation, color=colors)

ax.bar_label(bars, fmt="%.2f%%", padding=3)
ax.set_ylabel("Fragmented cells (%)")
ax.set_title("ProSeg: Cell fragmentation by tissue region")
ax.set_ylim(0, max(fragmentation) * 1.2)

fig.tight_layout()

fig.savefig(
    FIGURES_DIR / "proseg_fragmentation.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)

print("All six morphology figures generated.")
print(f"Figures saved to: {FIGURES_DIR}")