# Patient 43 Baysor segmentation

Each of no_prior, 0.3, 0.5, 0.7 and 0.9 contains all three shared regions.
The numerical folders use cellpose_segmentation as the prior. All runs used
Baysor 0.9.0, 2D, m=3, scale=3 micrometers, scale SD=100%, one cluster,
500 iterations and 16 threads. See the per-run logs and parameter dumps.

Read segmentation.csv.gz directly with pandas.read_csv. Join transcript_id
to the matching shared region CSV. Keep the buffer during segmentation.
Cell labels are local to each run. Use is_noise to identify noise.
Cell stats are native Baysor outputs. No common cross-method filtering has
been applied. prior_summary.csv includes preliminary QC counts only for
prior runs. Do not compare those directly with the earlier scale grid.

To rerun from the repository root with the Mac binary installed, use
python hetviP/Baysor/baysor_priors.py for the four prior settings and
python hetviP/baysor_grid.py for the no-prior grid (select s3).
These commands generate fresh outputs under results and require new output
directories. The archived tables here are compressed copies of the original
segmentation.csv files. Expression matrices, polygons and binaries are omitted.
