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
composition=[]; immune=[]; divergence=[]; spatial=[]; targeted=[]; features={}; matrices={}
for (m,r),d in frames.items():
    print(m,r,flush=True)
    broad=d.type_lvl1_filtered.to_numpy(); detail=d.type_lvl2_filtered.to_numpy(); xy=d[['centroid_x','centroid_y']].to_numpy()
    p=d.type_lvl1_filtered.value_counts(normalize=True).reindex(labels,fill_value=0)
    for label in labels:
        composition.append(dict(method=m,region=r,cell_type=label,count=int((broad==label).sum()),fraction=p[label]))
    masks=[detail=='Treg', np.array(['mreg' in x.lower() for x in detail]),np.array(['TCF7+' in x and ' T' in x for x in detail])]
    for name,mask in zip(['Treg','mregDC','TCF7+ T'],masks):
        immune.append(dict(method=m,region=r,population=name,count=int(mask.sum()),fraction=mask.mean()))
    q=frames['Published',r].type_lvl1_filtered.value_counts(normalize=True).reindex(labels,fill_value=0)
    pk=p[known]; qk=q[known]
    divergence.append(dict(method=m,region=r,js_divergence=float(jensenshannon(p,q,base=2)**2),js_known_only=float(jensenshannon(pk/pk.sum(),qk/qk.sum(),base=2)**2) if pk.sum() and qk.sum() else np.nan))
    edges=cKDTree(xy).query_pairs(RADIUS,output_type='ndarray')
    a,b=edges.T
    codes=pd.Categorical(broad,categories=labels).codes
    # Neighborhood fractions, excluding self but retaining Unknown as a category.
    counts=np.zeros((len(d),len(labels)),dtype=float)
    np.add.at(counts,(a,codes[b]),1); np.add.at(counts,(b,codes[a]),1)
    degree=counts.sum(axis=1); valid=degree>0
    f=np.zeros_like(counts); f[valid]=counts[valid]/degree[valid,None]
    features[m,r]=(f,valid)
    # Undirected pair enrichment against exact expectation under random labels.
    obs=np.zeros((len(labels),len(labels)))
    np.add.at(obs,(codes[a],codes[b]),1); np.add.at(obs,(codes[b],codes[a]),1)
    n=np.bincount(codes,minlength=len(labels)).astype(float)
    exp=2*len(edges)*(np.outer(n,n)-np.diag(n))/(len(d)*(len(d)-1))
    ratio=np.divide(obs,exp,out=np.full_like(obs,np.nan),where=exp>0)
    matrices[m,r]=ratio
    for i,l1 in enumerate(labels):
        for j,l2 in enumerate(labels[i:],i):
            spatial.append(dict(method=m,region=r,type_a=l1,type_b=l2,observed=obs[i,j]/(2 if i==j else 1),expected=exp[i,j]/(2 if i==j else 1),enrichment=ratio[i,j]))
    # Permute detailed labels among confidently detailed-annotated cells only.
    valid_detail=detail!='Unknown'
    ed=edges[valid_detail[a]&valid_detail[b]]
    idx=np.flatnonzero(valid_detail); mapping=np.full(len(d),-1); mapping[idx]=np.arange(len(idx))
    aa,bb=mapping[ed].T
    v=np.zeros(len(idx),dtype=np.int8); v[masks[0][idx]]=1; v[masks[1][idx]]=2
    nt=(v==1).sum(); nm=(v==2).sum()
    def count_pairs(z):
        return int(((z[aa]==1)&(z[bb]==2) | (z[aa]==2)&(z[bb]==1)).sum())
    observed=count_pairs(v)
    expected=2*len(ed)*nt*nm/(len(v)*(len(v)-1)) if len(v)>1 else 0
    null=np.array([count_pairs(rng.permutation(v)) for _ in range(N_PERM)]) if expected>0 else np.array([])
    targeted.append(dict(method=m,region=r,treg_count=nt,mregdc_count=nm,classified_cells=len(v),observed_pairs=observed,expected_pairs=expected,enrichment=observed/expected if expected else np.nan,p_enrichment=(1+(null>=observed).sum())/(N_PERM+1) if len(null) else np.nan,null_low=np.quantile(null,.025)/expected if len(null) else np.nan,null_high=np.quantile(null,.975)/expected if len(null) else np.nan))

# Fit one shared niche model using balanced samples from all datasets.
training=np.vstack([f[rng.choice(np.flatnonzero(v),min(2000,v.sum()),replace=False)] for f,v in features.values() if v.any()])
km=KMeans(n_clusters=4,random_state=42,n_init=10).fit(training)
niche=[]; niche_labels={}
for (m,r),(f,v) in features.items():
    z=np.full(len(f),-1); z[v]=km.predict(f[v]); niche_labels[m,r]=z
    for k in range(-1,4):
        niche.append(dict(method=m,region=r,niche=k,count=int((z==k).sum()),fraction=(z==k).mean()))
C=pd.DataFrame(composition); I=pd.DataFrame(immune); D=pd.DataFrame(divergence); S=pd.DataFrame(spatial); T=pd.DataFrame(targeted); N=pd.DataFrame(niche)
# Benjamini-Hochberg correction across the 18 targeted tests.
p=T.p_enrichment.dropna().sort_values(); adj=np.minimum.accumulate((p.to_numpy()*len(p)/np.arange(1,len(p)+1))[::-1])[::-1]; T['q_enrichment']=pd.Series(np.minimum(adj,1),index=p.index)
for name,table in [('cell_type_composition',C),('key_immune_populations',I),('composition_divergence',D),('spatial_enrichment',S),('mregdc_treg_enrichment',T),('niche_composition',N)]:
    table.to_csv(DATA/f'{name}.csv',index=False)
pd.DataFrame(km.cluster_centers_,columns=labels).to_csv(DATA/'niche_cluster_profiles.csv',index_label='niche')
tech=pd.read_csv(DATA/'master_technical_metrics.csv').merge(D,on=['method','region'],validate='one_to_one')
tech.to_csv(DATA/'technical_biological_relationships.csv',index=False)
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
    ax=fig.add_subplot(gs[1,j]); sub=I[(I.region=='stem_immunity')&(I.population==pop)].set_index('method').reindex(methods); ax.bar(short,100*sub.fraction); ax.set_ylabel('All QC cells (%)'); panel(ax,('B. ' if j==0 else '')+pop); ax.tick_params(axis='x',labelsize=7)
ax=fig.add_subplot(gs[1,3:]); tab=D[D.method!='Published'].pivot(index='method',columns='region',values='js_divergence').reindex(index=methods[1:],columns=regions); x=np.arange(5)
for j,r in enumerate(regions): ax.bar(x+(j-1)*.25,tab[r],width=.25,label=region_names[j])
ax.set_xticks(x,short[1:]); ax.set_ylabel('JS divergence (bits)'); panel(ax,'C. Composition divergence from reference'); ax.legend(fontsize=7)
for j,m in enumerate(methods):
    ax=fig.add_subplot(gs[2,j]); d=frames[m,'stem_immunity']; d=d[d.centroid_x.between(9400,9600)&d.centroid_y.between(1400,1600)]
    ax.scatter(d.centroid_x,d.centroid_y,c=d.type_lvl1_filtered.map(colors),s=4,linewidths=0); ax.set(xlim=(9400,9600),ylim=(1400,1600),aspect='equal',xticks=[],yticks=[]); panel(ax,('D. ' if j==0 else '')+short[j])
fig.suptitle('Segmentation-dependent cellular composition',fontweight='bold'); save(fig,'figure3_cellular_composition')
# Figure 4: stem hub enrichment, targeted tests, shared niches, technical relationships.
fig=plt.figure(figsize=(16,11),layout='constrained'); gs=fig.add_gridspec(3,6,height_ratios=[1.25,1,1])
for j,m in enumerate(methods):
    ax=fig.add_subplot(gs[0,j]); mat=matrices[m,'stem_immunity'][:-1,:-1]; im=ax.imshow(np.log2(np.maximum(mat,1/8)),vmin=-3,vmax=3,cmap='RdBu_r'); ax.set_xticks(range(len(known)),known,rotation=90,fontsize=6); ax.set_yticks(range(len(known)),known if j==0 else ['']*len(known),fontsize=6); panel(ax,('A. ' if j==0 else '')+short[j])
fig.colorbar(im,ax=fig.axes[:6],shrink=.6,label='log2 observed/expected')
ax=fig.add_subplot(gs[1,:3]); x=np.arange(6)
for j,r in enumerate(regions):
    t=T[T.region==r].set_index('method').reindex(methods); ax.bar(x+(j-1)*.25,t.enrichment,width=.25,label=region_names[j]);
    for k,(_,row) in enumerate(t.iterrows()):
        if row.q_enrichment<.05: ax.text(k+(j-1)*.25,row.enrichment,'*',ha='center',va='bottom')
ax.axhline(1,color='black',linestyle='--',linewidth=.8); ax.set_xticks(x,short); ax.set_ylabel('Observed / expected pairs'); panel(ax,'B. mregDC–Treg enrichment'); ax.legend(fontsize=7)
ax=fig.add_subplot(gs[1,3:]); tab=N[N.region=='stem_immunity'].pivot(index='method',columns='niche',values='fraction').reindex(index=methods,columns=range(-1,4)); bottom=np.zeros(6)
for k in range(-1,4): ax.bar(short,100*tab[k],bottom=bottom,label='Isolated' if k==-1 else f'Niche {k+1}'); bottom+=100*tab[k].to_numpy()
ax.set_ylabel('Cells (%)'); panel(ax,'C. Shared neighborhood clusters'); ax.legend(fontsize=7,ncol=2)
for j,metric in enumerate(['capture_pct','mean_contamination_pct']):
    ax=fig.add_subplot(gs[2,3*j:3*j+3]);
    for r in regions:
        sub=tech[tech.region==r]; ax.scatter(sub[metric],sub.js_divergence,label=r)
        for _,row in sub.iterrows(): ax.annotate(short[methods.index(row.method)],(row[metric],row.js_divergence),fontsize=7,xytext=(3,3),textcoords='offset points')
    ax.set_xlabel('Capture (%)' if j==0 else 'Neighbor contamination proxy (%)'); ax.set_ylabel('JS divergence (bits)'); panel(ax,('D. ' if j==0 else '')+'Technical–biological relationship'); ax.legend(fontsize=7)
fig.suptitle('Segmentation-dependent spatial biology',fontweight='bold'); save(fig,'figure4_spatial_biology')
# Supplement: all region heatmaps and niche maps.
fig,axs=plt.subplots(3,6,figsize=(16,9),layout='constrained')
for i,r in enumerate(regions):
    for j,m in enumerate(methods):
        ax=axs[i,j]; im=ax.imshow(np.log2(np.maximum(matrices[m,r][:-1,:-1],1/8)),vmin=-3,vmax=3,cmap='RdBu_r'); ax.set_xticks(range(len(known)),known if i==2 else ['']*len(known),rotation=90,fontsize=6); ax.set_yticks(range(len(known)),known if j==0 else ['']*len(known),fontsize=6); ax.set_title(short[j] if i==0 else '');
        if j==0: ax.set_ylabel(region_names[i])
fig.colorbar(im,ax=axs.ravel().tolist(),label='log2 observed/expected',shrink=.6); save(fig,'supplementary_spatial_enrichment')
fig,axs=plt.subplots(3,6,figsize=(15,8),layout='constrained')
for i,r in enumerate(regions):
    for j,m in enumerate(methods):
        ax=axs[i,j]; d=frames[m,r]; z=niche_labels[m,r]; ax.scatter(d.centroid_x,d.centroid_y,c=z,cmap='tab10',vmin=-1,vmax=8,s=1,linewidths=0); ax.set(aspect='equal',xticks=[],yticks=[]); ax.set_title(short[j] if i==0 else '');
        if j==0: ax.set_ylabel(region_names[i])
save(fig,'supplementary_niche_maps')
print(T.round(3).to_string(index=False)); print('Aim 2 outputs saved to',DATA)
