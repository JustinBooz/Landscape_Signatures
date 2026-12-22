"""Descriptive continuous-score audit of the 16-axis panorama neighborhood pilot.
No categorical score bands, new geometry, independence tests or concept renaming.
"""
from pathlib import Path
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','4')
import json,html
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from field_location_atlas_20261001 import save,sha,page
BASE=Path(__file__).resolve().parents[2]/'graph_pipeline/outputs_v2_vitl_sparse_atom_gram_20260925/field_location_neighborhood_atlas_20261001'
OUT=BASE/'continuous_relations'

def corr_cov(c):
    sd=np.sqrt(np.maximum(np.diag(c),0));return np.clip(c/np.maximum(np.outer(sd,sd),1e-30),-1,1)

def covariance(x,w,groups=None):
    total=w.sum();mu=np.average(x,axis=0,weights=w);c=(x.T@(x*w[:,None]))/total-np.outer(mu,mu)
    if groups is not None:
        ng=int(groups.max())+1;ww=np.bincount(groups,weights=w,minlength=ng);means=np.column_stack([np.bincount(groups,weights=w*x[:,j],minlength=ng) for j in range(x.shape[1])])/np.maximum(ww[:,None],1e-30)
        between=(means.T@(means*ww[:,None]))/total-np.outer(mu,mu);c-=between
    return c

def main():
    OUT.mkdir(exist_ok=True);cfg=json.loads((BASE/'configuration.json').read_text());axes=cfg['axes'];A=len(axes);parents=pd.read_parquet(BASE/'parents.parquet');w=np.load(BASE/'density_weights.npy');eligible=np.ones(len(parents),bool)
    for r in [100,250,500]:
        m=np.load(BASE/f'neighborhood_{r}m.npy',mmap_mode='r');eligible&=(m[:,-2]>=5)&(m[:,-1]>=3-1e-4)&(m[:,-4]>0)
    ww=w[eligible].astype(float);src=parents.source.astype(str).str.replace('mapillary_pano_ch','mapillary',regex=False).str.replace('mapillary_pano','mapillary',regex=False);source_codes,_=pd.factorize(src[eligible],sort=True)
    xy=parents.loc[eligible,['lv95_easting','lv95_northing']].to_numpy();blocks={}
    for size in [2000,5000,10000]:blocks[size]=np.unique(np.floor(xy/size).astype(np.int64),axis=0,return_inverse=True)[1]
    results={};rows=[]
    for label,radius in [('parent',0),('100m',100),('250m',250),('500m',500)]:
        if radius:
            m=np.load(BASE/f'neighborhood_{radius}m.npy',mmap_mode='r');x=m[:,:A*5].reshape(len(parents),A,5)[:,:,3][eligible].astype(float)/m[eligible,-4,None]
        else:x=np.load(BASE/'parent_features.npy',mmap_mode='r').reshape(len(parents),A,5)[:,:,3][eligible].astype(float)
        modes={'pooled':None,'within_source':source_codes,**{f'within_{size}m_blocks':g for size,g in blocks.items()}}
        for name,g in modes.items():
            c=covariance(x,ww,g);results[label+'__'+name]=corr_cov(c)
        for j,a in enumerate(axes):
            for k in range(j+1,A):rows.append(dict(scale=label,axis_a=a,axis_b=axes[k],**{name:float(results[label+'__'+name][j,k]) for name in modes}))
        print('Continuous audit',label,len(x),'centers',flush=True)
    np.savez_compressed(OUT/'correlations.npz',**results);pd.DataFrame(rows).to_parquet(OUT/'pair_relations.parquet',index=False)
    fig,axs=plt.subplots(2,4,figsize=(17,8.2),layout='constrained')
    for j,label in enumerate(['parent','100m','250m','500m']):
        for i,mode in enumerate(['pooled','within_5000m_blocks']):
            ax=axs[i,j];im=ax.imshow(results[label+'__'+mode],cmap='RdBu_r',vmin=-1,vmax=1);ax.set_title(label+' · '+('pooled' if i==0 else 'within 5 km blocks'));ax.set_xticks(range(A),[str(a) for a in axes],fontsize=7,rotation=90);ax.set_yticks(range(A),[str(a) for a in axes],fontsize=7)
    fig.colorbar(im,ax=axs.ravel().tolist(),shrink=.8,label='Weighted Pearson correlation (descriptive)');fig.savefig(OUT/'continuous_correlations.svg');fig.savefig(OUT/'continuous_correlations.png',dpi=140);plt.close(fig)
    d=pd.DataFrame(rows);wide=d[d.scale=='500m'].copy();wide['abs']=wide.pooled.abs();wide=wide.sort_values('abs',ascending=False)
    table='<table><tr><th>Axes</th><th>Parent means</th><th>100 m</th><th>250 m</th><th>500 m</th><th>500 m within-source</th><th>500 m within 5 km blocks</th></tr>'
    for row in wide.itertuples():
        rr=d[(d.axis_a==row.axis_a)&(d.axis_b==row.axis_b)].set_index('scale');table+=f'<tr><td><a href="../pair_d{row.axis_a:03d}_d{row.axis_b:03d}.html">d{row.axis_a} × d{row.axis_b}</a></td>'+''.join(f'<td>{rr.loc[s,"pooled"]:+.3f}</td>' for s in ['parent','100m','250m','500m'])+f'<td>{row.within_source:+.3f}</td><td>{row.within_5000m_blocks:+.3f}</td></tr>'
    table+='</table>'
    text=f'<a href="../index.html">← Neighborhood atlas</a><h1>Continuous relationships between the review axes</h1><p>The same {eligible.sum():,} supported parent-camera centers are compared at all scales. Score-band boundaries do not enter these correlations. Neighborhoods exclude their nominated parent; the parent-mean column measures that parent itself.</p><p>These are descriptive linear associations in the existing 16-axis panorama frame, not a comprehensive analysis of all images or axes. Center weights use the existing 25 m capture-density rule. Within-source demeaning groups centers by their parent panorama’s provider. It removes between-center-provider mean differences; it neither removes sources from neighborhoods nor controls neighborhood source composition. Within-block demeaning removes geographic block mean differences; the 2/5/10 km blocks are sensitivity diagnostics, not inferred regions. Neighborhoods still overlap and share observations: no independence, significance or causal claim follows. Smoothing can strengthen shared spatial trends. Linear correlation can also miss asymmetric pole overlaps.</p><img style="width:100%" src="continuous_correlations.svg" alt="Continuous axis correlation matrices before and after geographic block demeaning"><p><a href="pair_relations.parquet">All pairs and geographic/source diagnostics</a> · <a href="correlations.npz">All correlation matrices</a></p><h2>All 120 pairs, ordered by absolute pooled association at 500 m</h2>'+table
    (OUT/'index.html').write_text(page('Continuous neighborhood axis relationships',text))
    save(OUT,'complete.json',dict(complete=True,axes=axes,supported_centers=int(eligible.sum()),scales=['parent','100m','250m','500m'],geographic_demeaning_m=[2000,5000,10000],source_demeaning=True,scope='Descriptive first-order continuous-score audit of existing 16-axis panorama frame only',driver_sha256=sha(__file__)))
    from bs4 import BeautifulSoup
    p=BASE/'index.html';soup=BeautifulSoup(p.read_text(),'html.parser');old=soup.find(id='continuous-relations-link')
    if old:old.decompose()
    soup.find('main').insert(0,BeautifulSoup('<aside id="continuous-relations-link"><p><a href="continuous_relations/index.html"><b>Continuous axis relationships: beyond low/middle/high thresholds →</b></a></p></aside>','html.parser'));p.write_text(str(soup))
    print(wide[['axis_a','axis_b','pooled','within_source','within_5000m_blocks']].head(8).to_string(index=False),flush=True)
if __name__=='__main__':main()
