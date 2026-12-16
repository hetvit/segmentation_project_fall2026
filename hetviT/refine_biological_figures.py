from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.spatial import cKDTree
from scipy.spatial.distance import jensenshannon
from sklearn.cluster import KMeans

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / 'results/shared_analysis'
REF = ROOT / 'hetviT/Proseg/shared_regions'
FIG = DATA / 'figures'
FIG.mkdir(parents=True, exist_ok=True)
methods = ['Published','Cellpose','Baysor_no_prior','Baysor_with_prior','ComSeg','ProSeg']
short = ['Ref','CP','B−','B+','CS','PS']
regions = ['stem_immunity','tumor_epithelium','stroma']
origins = [(9000,1000),(6500,2500),(5500,3250)]
region_names = ['Stem-immunity','Tumor epithelium','Stroma']
RADIUS = 20
N_PERM = 999
rng = np.random.default_rng(42)
frames = {}
for r in regions:
    ref = pd.read_csv(REF / f'{r}_reference_cells.csv').rename(columns={'X':'centroid_x','Y':'centroid_y','type_lvl1':'type_lvl1_filtered','type_lvl2':'type_lvl2_filtered'})
    frames['Published',r] = ref.loc[ref.ntx >= 10].copy()
    for m in methods[1:]:
        frames[m,r] = pd.read_csv(DATA/m/r/'cell_annotations.csv')
for d in frames.values():
    for c in ['type_lvl1_filtered','type_lvl2_filtered']:
        d[c] = d[c].fillna('Unknown').astype(str)
    assert len(d)>0 and np.isfinite(d[['centroid_x','centroid_y']]).all().all()
labels = sorted(set().union(*(set(d.type_lvl1_filtered) for d in frames.values()))-{'Unknown'}) + ['Unknown']
known = labels[:-1]
colors = dict(zip(labels,plt.get_cmap('tab20').colors))
colors['Unknown'] = '#bdbdbd'
# Load existing results; do not repeat permutation tests or clustering.
C,I,D,S,T,N,tech = [pd.read_csv(DATA/f'{name}.csv') for name in ['cell_type_composition','key_immune_populations','composition_divergence','spatial_enrichment','mregdc_treg_enrichment','niche_composition','technical_biological_relationships']]
matrices={}
for (m,r), sub in S.groupby(['method','region']):
    mat=pd.DataFrame(np.nan,index=labels,columns=labels)
    for row in sub.itertuples():
        mat.loc[row.type_a,row.type_b]=row.enrichment
        mat.loc[row.type_b,row.type_a]=row.enrichment
    matrices[m,r]=mat.to_numpy()
profiles=pd.read_csv(DATA/'niche_cluster_profiles.csv').set_index('niche')
niche_names={-1:'Isolated'}
for k,row in profiles.iterrows():
    top=row.drop(labels=['Unknown'],errors='ignore').nlargest(2)
    niche_names[k]=f'{top.index[0]}-rich' if top.iloc[0]>=.4 else f'{top.index[0]}–{top.index[1]}'
region_colors=['#4C78A8','#E45756','#72B7B2']
key='Ref: published  |  CP: Cellpose  |  B−: Baysor without prior  |  B+: Baysor with prior  |  CS: ComSeg  |  PS: ProSeg'
plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
def save(fig,name):
    fig.savefig(FIG/f'{name}.png',dpi=300,bbox_inches='tight'); fig.savefig(FIG/f'{name}.pdf',bbox_inches='tight'); plt.close(fig)
def panel(ax,s): ax.set_title(s,loc='left',fontweight='bold')
# Figure 3: three regional composition panels, targeted populations, divergence, matched maps.
fig=plt.figure(figsize=(15,11),layout='constrained'); gs=fig.add_gridspec(3,6,height_ratios=[1,1,1.05])
for j,r in enumerate(regions):
    ax=fig.add_subplot(gs[0,2*j:2*j+2]); tab=C[C.region==r].pivot(index='method',columns='cell_type',values='fraction').reindex(index=methods,columns=labels); bottom=np.zeros(6)
    for l in labels:
        ax.bar(short,100*tab[l],bottom=bottom,color=colors[l],label=l); bottom+=100*tab[l].to_numpy()
    ax.set_ylim(0,100); ax.set_ylabel('Cells (%)'); panel(ax,('A. ' if j==0 else '')+region_names[j])
    if j==2: ax.legend(fontsize=7,bbox_to_anchor=(1.02,1),loc='upper left')
for j,pop in enumerate(['Treg','mregDC','TCF7+ T']):
    ax=fig.add_subplot(gs[1,j]); sub=I[(I.region=='stem_immunity')&(I.population==pop)].set_index('method').reindex(methods); ax.bar(short,100*sub.fraction); ax.set_ylabel('All QC cells (%)'); panel(ax,('B. ' if j==0 else '')+pop+' (hub)'); ax.tick_params(axis='x',labelsize=7)
ax=fig.add_subplot(gs[1,3:]); tab=D[D.method!='Published'].pivot(index='method',columns='region',values='js_divergence').reindex(index=methods[1:],columns=regions); x=np.arange(5)
for j,r in enumerate(regions): ax.bar(x+(j-1)*.25,tab[r],width=.25,label=region_names[j],color=region_colors[j])
ax.set_xticks(x,short[1:]); ax.set_ylabel('JS divergence (bits)'); panel(ax,'C. Composition divergence from reference'); ax.legend(fontsize=7)
for j,m in enumerate(methods):
    ax=fig.add_subplot(gs[2,j]); d=frames[m,'stem_immunity']; d=d[d.centroid_x.between(9400,9600)&d.centroid_y.between(1400,1600)]
    ax.scatter(d.centroid_x,d.centroid_y,c=d.type_lvl1_filtered.map(colors),s=4,linewidths=0); ax.set(xlim=(9400,9600),ylim=(1400,1600),aspect='equal',xticks=[],yticks=[]); panel(ax,('D. Hub: ' if j==0 else '')+short[j]); ax.plot([9410,9460],[1410,1410],color='black',lw=2); ax.text(9435,1415,'50 µm',ha='center',va='bottom',fontsize=7)
fig.supxlabel(key,fontsize=9); fig.suptitle('Segmentation-dependent cellular composition',fontweight='bold'); save(fig,'figure3_cellular_composition_refined')
# Figure 4: stem hub enrichment, targeted tests, shared niches, technical relationships.
fig=plt.figure(figsize=(16,11),layout='constrained'); gs=fig.add_gridspec(3,6,height_ratios=[1.25,1,1])
for j,m in enumerate(methods):
    ax=fig.add_subplot(gs[0,j]); mat=matrices[m,'stem_immunity'][:-1,:-1]; im=ax.imshow(np.log2(np.maximum(mat,1/8)),vmin=-3,vmax=3,cmap='RdBu_r'); ax.set_xticks(range(len(known)),known,rotation=90,fontsize=8); ax.set_yticks(range(len(known)),known if j==0 else ['']*len(known),fontsize=8); panel(ax,('A. Hub: ' if j==0 else '')+short[j])
fig.colorbar(im,ax=fig.axes[:6],shrink=.6,label='log2 observed/expected')
ax=fig.add_subplot(gs[1,:3]); x=np.arange(6)
for j,r in enumerate(regions):
    t=T[T.region==r].set_index('method').reindex(methods); ax.bar(x+(j-1)*.25,t.enrichment,width=.25,label=region_names[j],color=region_colors[j]);
    for k,(_,row) in enumerate(t.iterrows()):
        xx=k+(j-1)*.25
        ax.vlines(xx,row.null_low,row.null_high,color='black',lw=1.1,zorder=4)
        ax.hlines([row.null_low,row.null_high],xx-.035,xx+.035,color='black',lw=1,zorder=4)
        if row.q_enrichment<.05: ax.text(xx,max(row.enrichment,row.null_high)+.04,'*',ha='center',va='bottom')
ax.axhline(1,color='black',linestyle='--',linewidth=.8); ax.set_xticks(x,short); ax.set_ylabel('Observed / expected pairs'); panel(ax,'B. mregDC–Treg enrichment'); ax.legend(fontsize=7); ax.set_ylim(0,1.15*max(T.enrichment.max(),T.null_high.max())); ax.set_xlabel('Black ranges: 95% permutation null; * BH q < 0.05',fontsize=8)
ax=fig.add_subplot(gs[1,3:]); tab=N[N.region=='stem_immunity'].pivot(index='method',columns='niche',values='fraction').reindex(index=methods,columns=range(-1,4)); bottom=np.zeros(6)
for k in range(-1,4): ax.bar(short,100*tab[k],bottom=bottom,label=niche_names[k]); bottom+=100*tab[k].to_numpy()
ax.set_ylabel('Cells (%)'); panel(ax,'C. Shared neighborhood clusters (hub)'); ax.legend(fontsize=7,ncol=2)
for j,metric in enumerate(['capture_pct','mean_contamination_pct']):
    ax=fig.add_subplot(gs[2,3*j:3*j+3]);
    for i,r in enumerate(regions):
        sub=tech[tech.region==r]
        for row in sub.itertuples():
            k=methods.index(row.method)-1
            ax.scatter(getattr(row,metric),row.js_divergence,color=region_colors[i],marker=['o','s','^','D','P'][k],s=45)
    from matplotlib.lines import Line2D
    handles=[Line2D([],[],marker='o',ls='',color=c,label=r) for c,r in zip(region_colors,region_names)]
    handles += [Line2D([],[],marker=mk,ls='',color='gray',label=lab) for mk,lab in zip(['o','s','^','D','P'],short[1:])]
    ax.legend(handles=handles,fontsize=7,ncol=2)
    ax.set_xlabel('Capture (%)' if j==0 else 'Neighbor contamination proxy (%)'); ax.set_ylabel('JS divergence (bits)'); panel(ax,('D. ' if j==0 else '')+'Technical–biological relationship')
fig.supxlabel(key,fontsize=9); fig.suptitle('Segmentation-dependent spatial biology',fontweight='bold'); save(fig,'figure4_spatial_biology_refined')

print('Refined figures saved to', FIG)
