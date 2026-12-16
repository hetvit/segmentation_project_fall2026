# Shared Segmentation Analysis

Comparative analysis of Cellpose, Baysor without prior,
Baysor with prior, ComSeg, and ProSeg across three
tissue regions from Patient 43.

## Directory Structure

- scripts/: Cross-method analysis and visualization scripts.
- results/: Technical and biological analysis outputs.
- results/figures/: Final report and supplementary figures.

## Analysis Pipeline

Run scripts from the repository root in the following order:

1. annotate_all_methods.py
   - Standardized expression matrices, QC and cell-type annotation.

2. neighbor_contamination.py
   - Neighbor-associated transcript contamination analysis.

3. combine_technical_metrics.py
   - Consolidated technical benchmarking across methods.

4. technical_benchmark_figures.py
   - Aim 1 technical benchmarking figures.

5. biological_analysis.py
   - Cell-type composition, spatial enrichment,
     neighborhood organization and technical-biological relationships.

6. refine_biological_figures.py
   - Final Aim 2 report figures.

## Dependencies

The analysis uses segmentation outputs from the individual
team member directories, shared tissue regions, and trained
cell-type classifiers stored under hetviT/Proseg/.

Intermediate transcript assignment files are generated
locally and excluded from version control.
