"""Run from repository root with Python, pandas and the Baysor 0.9.0 Mac binary.
python hetviP/baysor_priors.py
Use --existing DIR to process earlier raw outputs. No prior runs are overwritten.
"""
import argparse
import subprocess
from pathlib import Path
import pandas as pd

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--existing', type=Path)
parser.add_argument('--out', type=Path, default=Path('results/baysor_priors'))
args = parser.parse_args()
root = args.out
root.mkdir(parents=True, exist_ok=False)
raw = args.existing or root / 'raw'
shared = Path('hetviT/Proseg/shared_regions')
regions = pd.read_csv(shared/'region_summary.csv')
genes = set()
for region in regions.region:
    g = pd.read_csv(shared/f'{region}_transcripts.csv', usecols=['gene']).gene
    genes.update(g[~g.str.fullmatch(r'Blank-\d+')])
genes = sorted(genes)
summary = []
for box in regions.itertuples():
    region = box.region
    source = shared/f'{region}_transcripts.csv'
    data = pd.read_csv(source).set_index('transcript_id', verify_integrity=True)
    bio = data.gene.isin(genes)
    core = data.in_core & bio
    for p in ['0.3','0.5','0.7','0.9']:
        run = raw/f'{region}_{p}'
        if not args.existing:
            subprocess.run(['tools/baysor-0.9.0-macos-arm64/bin/baysor','run',
                '-x','global_x','-y','global_y','-g','gene','-m','3','-s','3',
                '--scale-std','100%','--iters','500','--n-clusters','1','--threads','16',
                '--prior-segmentation-confidence',p,'-o',run,source,':cellpose_segmentation'],check=True)
        seg = pd.read_csv(run/'segmentation.csv').set_index('transcript_id', verify_integrity=True)
        if len(seg)!=len(data) or not seg.gene.reindex(data.index).equals(data.gene):
            raise ValueError(f'Transcript ID or gene mismatch: {run}')
        seg = seg.loc[data.index]
        ids = seg.cell.str.extract(r'^cell_(\d+)$',expand=False)
        if (ids.isna() & ~seg.is_noise & ~seg.cell.fillna('0').isin(['0'])).any():
            raise ValueError('Unexpected cell label')
        ids = ids.mask(seg.is_noise).fillna(0).astype(int).rename('cell_id')
        folder = root/f'prior_{p}'
        folder.mkdir(exist_ok=True)
        ids.to_csv(folder/f'{region}_assignments.csv.gz')
        assigned = ids.ne(0)
        tx = data.loc[bio & assigned].assign(cell_id=ids)
        cells = tx.groupby('cell_id').agg(centroid_x=('global_x','mean'),
            centroid_y=('global_y','mean'),n_transcripts=('gene','size'),n_genes=('gene','nunique'))
        cells = cells[(cells.centroid_x>=box.x_min)&(cells.centroid_x<box.x_max)&
                      (cells.centroid_y>=box.y_min)&(cells.centroid_y<box.y_max)].copy()
        cells['region'] = region
        cells['method'] = 'Baysor_Cellpose_prior_'+p
        qc = cells[cells.n_transcripts>=10]
        matrix = tx.groupby(['cell_id','gene']).size().unstack(fill_value=0).reindex(
            index=qc.index,columns=genes,fill_value=0)
        if not matrix.sum(axis=1).eq(qc.n_transcripts).all():
            raise ValueError('Expression totals disagree')
        matrix.to_csv(folder/f'{region}_expression.csv')
        qc.to_csv(folder/f'{region}_qc_cells.csv')
        summary.append(dict(region=region,prior=p,input_rows=len(data),core_bio=int(core.sum()),
            capture_pct=round(100*assigned[core].mean(),3),core_cells=len(cells),qc_cells=len(qc),
            genes=len(genes),qc_transcripts=int(qc.n_transcripts.sum())))
pd.DataFrame(summary).to_csv(root/'prior_summary.csv', index=False)
