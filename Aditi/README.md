# Aditi: Method 4 (ComSeg)

ComSeg 1.8.5 on the three shared Pt43 regions in `hetviT/Proseg/shared_regions/`
(hub = stem_immunity, tumor = tumor_epithelium, stroma = stroma). Those files are only read.

## Setup (once)

```bash
python3.11 -m venv ~/venvs/comseg
source ~/venvs/comseg/bin/activate
pip install -r Aditi/requirements.txt
```

`pandas<3` is required: ComSeg 1.8.5 crashes with pandas 3.

## Run (from the repository root)

```bash
/usr/bin/time -l python Aditi/scripts/run_comseg.py            # all three regions
python Aditi/scripts/run_comseg.py --regions stroma            # one region
python Aditi/scripts/run_comseg.py --crop 150 --out /tmp/test  # ~1 min smoke test
```

`/usr/bin/time -l` prints peak memory on a Mac. The script also records runtime and peak memory.

## Settings

- `community_detection="with_prior"`, prior = `cellpose_segmentation`.
- Landmarks (ComSeg requires a centroid per cell; there are no nuclei here) are the Cellpose
  cells, placed at the mean x/y of each cell's transcripts.
- Run in 2D (ComSeg sees z = 0) because the z spacing is unconfirmed. The original `global_z` is kept in the outputs.
- Coordinates are already in µm (dict_scale = 1), mean cell diameter = 15 µm, max cell radius = 15 µm, seed = 0.
- All transcripts are used for segmentation, including the 50 µm buffer and Blank probes. Blank probes are left out of
  the matrix and the per-cell counts.
- Boundary cells (provisional): cell-level metrics count cells whose centroid is inside the
  scoring box (`centroid_in_scoring_box`), the same rule as the hetviP Baysor runs.

## Outputs

`Aditi/segmentation_outputs/comseg/<region>/`

| File | Contents |
|---|---|
| transcript_assignments.csv | transcript_id, gene, x, y, z (original), cell_id (0 = unassigned), in_scoring_box. Every input row. |
| cell_metadata.csv | cell_id, centroid_x/y, n_transcripts, n_genes, area_um2, landmark_cellpose_id, centroid_in_scoring_box |
| cell_gene_matrix.csv | Raw counts, cells × genes (Blank probes excluded) |
| cell_boundaries.geojson | Inferred concave-hull polygons of each cell's transcripts (these are not native ComSeg boundaries) |
| segmentation_summary.csv | Capture, cell counts, density, expression and area summaries, runtime, memory |
| run_config.json | Versions, parameters, seed, hardware, preprocessing, deviations |