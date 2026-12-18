# Does Segmentation Shape the Biology?

**Benchmarking Cell Segmentation in Spatial Transcriptomics of Lung Cancer**

CS 294-302: Deep Learning for Cancer Immunology | UC Berkeley, Fall 2026

**Authors:** Hetvi Trivedi, Aditi Mundra, Hetvi Patel, and Julia Sprecher

## Project Overview

This project benchmarks five segmentation configurations (Cellpose, Baysor with and without a Cellpose prior, ProSeg, and ComSeg) using publicly available MERFISH data from Chen et al. (2024). We evaluate technical performance and the impact of segmentation on cellular composition, spatial associations, and neighborhood organization across three lung cancer tissue regions.

## Repository Organization

| Directory | Description |
|---|---|
| `hetviT/` | ProSeg segmentation and cell-type classifier development |
| `hetviP/` | Baysor segmentation |
| `Aditi/` | ComSeg segmentation |
| `Julia/` | Cellpose evaluation and data preprocessing |
| `shared_analysis/scripts/` | Cross-method technical and biological analyses |
| `shared_analysis/results/` | Benchmarking results, tables, and figures |
