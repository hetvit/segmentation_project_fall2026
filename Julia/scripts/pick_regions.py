import pandas as pd, numpy as np, json, sys
df=pd.read_csv(sys.argv[1],usecols=["global_x","global_y","gene"])
df=df[~df.gene.str.startswith("Blank")]
T=1000; S=250
sets={"mregDC":["LAMP3","CCR7","FSCN1","CCL19","CCL22"],
      "Tcell":["CD3E","CD3D","CD8A","TCF7","PDCD1","CXCL13"],
      "epi":["KRT8","PERP"],
      "fib":["COL1A2","COL3A1","FAP","PDGFRA","PDGFRB","THY1"],
      "imm":["PTPRC"],"B":["CD19","MS4A1","CD79A","CXCR5"]}
x,y=df.global_x.values,df.global_y.values
rows=[]
for x0 in np.arange(x.min(),x.max()-T,S):
  mx=(x>=x0)&(x<x0+T)
  sub=df[mx]
  for y0 in np.arange(y.min(),y.max()-T,S):
    s=sub[(sub.global_y>=y0)&(sub.global_y<y0+T)]
    n=len(s)
    if n<20000: continue
    # tissue coverage: fraction of 50um bins that contain transcripts
    bx=((s.global_x-x0)//50).astype(int); by=((s.global_y-y0)//50).astype(int)
    cov=len(set(zip(bx,by)))/400
    r={"x0":float(x0),"y0":float(y0),"n":n,"cov":cov}
    for k,g in sets.items(): r[k]=s.gene.isin(g).sum()/n
    rows.append(r)
t=pd.DataFrame(rows); t=t[t["cov"]>0.9]
z=lambda c:(t[c]-t[c].mean())/t[c].std()
t["hub"]=z("mregDC")+z("Tcell")-1.5*z("B")
t["tumor"]=z("epi")-z("fib")
t["stroma"]=z("fib")-z("epi")-0.5*z("Tcell")
t_all=t
out={}
for k in ["hub","tumor","stroma"]:
  tt=t[t.n>t.n.median()] if k!="stroma" else t
  r=tt.sort_values(k,ascending=False).iloc[0]
  out[k]={"x0":r.x0,"y0":r.y0,"size":T,"n_transcripts":int(r.n),**{s:round(float(r[s]),4) for s in sets}}
print(json.dumps(out,indent=1)); json.dump(out,open("regions.json","w"),indent=1)
print(t[t.n>t.n.median()].sort_values("hub",ascending=False)[["x0","y0","n","mregDC","Tcell","B","epi"]].head(8).to_string())
print("median n",t.n.median())
