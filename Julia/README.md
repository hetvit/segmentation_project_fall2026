# Julia: Method 1 (Cellpose) + shared region files and scoring scripts

Part of the group project comparing four cell segmentation methods on MERFISH data from
lung cancer patient Pt43 (Chen et al., *Nature Immunology* 2024).

| # | Method | Owner | Status |
|---|---|---|---|
| 1 | Cellpose only + Baysor without prior | Julia | Cellpose done; Baysor without prior to do |
| 2 | Baysor with Cellpose prior | Person 2 | The paper's `baysor_segmentation` column is this method; rerun for runtime/memory |
| 3 | ProSeg | Person 3 | |
| 4 | ComSeg | Person 4 | |

## Data

The full transcript table `tx_merfish_Pt43.csv` (263 MB, too big for GitHub) is on Zenodo:
https://zenodo.org/records/11198494

`Julia/data/` holds the three region files everyone runs their method on. Each is a 1 x 1 mm
square plus a 50 µm margin, cut from the full table.

| Region | x range (µm) | y range (µm) | Molecules scored | File |
|---|---|---|---|---|
| Stem-immunity hub | 3,445–4,445 | 2,832–3,832 | 65,791 | `data/Pt43_hub_input.csv` |
| Tumor epithelium | 6,695–7,695 | 582–1,582 | 192,045 | `data/Pt43_tumor_input.csv` |
| Stroma | 4,695–5,695 | 5,082–6,082 | 56,184 | `data/Pt43_stroma_input.csv` |

Exact corners are in `regions.json`. Columns: `global_x, global_y, global_z, fov, gene,
cellpose_segmentation, baysor_segmentation, in_scoring_box`.

## How to add your method's results

1. Run your method on each region file, margin included. Keep every row, in the same order.
2. Add one column, `<method>_cell_id` (e.g. `proseg_cell_id`), with 0 = unassigned.
3. Save as `Pt43_<region>_<method>.csv` (e.g. `Pt43_hub_proseg.csv`) in your own folder of the repo.
4. Add a short `run_log.txt` next to it: software + version, key parameters,
   runtime, peak memory, computer used.

## Scoring everyone the same way

```bash
pip install -r requirements.txt
cd scripts
python score_group.py ../../*/Pt43_*_*.csv --out ../results/group
```

This writes `Julia/results/group/group_summary.csv`: one row per region and method, with
cells found, % molecules in cells, % Blank probes in cells, molecules and genes per cell,
impossible-marker rates, cluster purity, silhouette, % untyped cells, and the
mregDC–Treg neighbor test. Only rows with `in_scoring_box = True` are scored.

## Scripts

| File | What it does |
|---|---|
| `scripts/method1_cellpose.py` | Basic metrics + summary figure for one segmentation column |
| `scripts/method1_full.py` | Full analysis: metrics, clustering, cell typing, mregDC–Treg test |
| `scripts/score_group.py` | Scores every method's column in the region files into one table |
| `scripts/pick_regions.py` | How the three squares were chosen (from raw gene composition) |

## Results so far

`results/method1_cellpose/`: Cellpose (Method 1) on all three regions and the whole sample,
with the paper's Baysor labels as a reference. Figures: region map, metrics by region, hub
cell types.
