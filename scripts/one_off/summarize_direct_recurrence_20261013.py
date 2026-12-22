#!/usr/bin/env python3
"""Local scientific evidence and fixed-rule photo selection; no website deployment."""
from pathlib import Path
import argparse,json,sys
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from direct_recurrence_20261013 import OUT,read,write,sha,hashed,RADII,VARIANTS,polygon

def distribution(x):
 a=np.asarray(x,float);a=a[np.isfinite(a)]
 return dict(n=len(a),q05=float(np.quantile(a,.05)),median=float(np.median(a)),q95=float(np.quantile(a,.95))) if len(a) else dict(n=0)
def rho(a,b):
 a,b=np.asarray(a,float),np.asarray(b,float);ok=np.isfinite(a)&np.isfinite(b)
 return float(spearmanr(a[ok],b[ok]).statistic) if ok.sum()>2 and np.ptp(a[ok]) and np.ptp(b[ok]) else None

def main():
 p=argparse.ArgumentParser();p.add_argument('--output',type=Path,default=OUT);a=p.parse_args();o=a.output
 m=pd.read_parquet(o/'queries.parquet');res=read(o/'RESULTS.json');z=np.load(o/'RESULTS.npz');d=np.sqrt(z['distance_squared']);idx=z['candidate_id'];random=m.query_random.to_numpy(bool);ri=3
 if not np.array_equal(z['query_capture_id'],m.capture_id):raise ValueError('Query order mismatch')
 support=read(o/'QUERY_SUPPORT.json');support=support.get('captures',support.get('records'))
 if isinstance(support,dict):support=list(support.values())
 support={int(q['capture_id']):q for q in support}
 fraction=np.array([support[int(i)]['supported_cell_fraction'] for i in m.capture_id])
 sizes=[]
 for v in ['half0','half1','quarter0','fit_track','different_family','verified_reference']:
  j=VARIANTS.index(v);sizes.append(dict(comparison=v,radius_km=RADII[ri]/1000,rank_correlation=rho(d[random,0,ri],d[random,j,ri]),distance_increase=distribution(d[random,j,ri]-d[random,0,ri]),relative_distance_increase=distribution(np.divide(d[random,j,ri]-d[random,0,ri],d[random,0,ri],out=np.full(random.sum(),np.nan),where=d[random,0,ri]>0)),same_counterpart_fraction=float(np.mean(idx[random,j,ri]==idx[random,0,ri]))))
 summary=dict(status='local measurement evaluation; interpretation not certified',population=res,primary_random_queries=int(random.sum()),curve=[dict(radius_km=r/1000,nearest_native_distance=distribution(d[random,0,k])) for k,r in enumerate(RADII)],comparisons=sizes,diagnostics=dict(support_distance_rho=rho(fraction[random],d[random,0,ri]),profile_norm_distance_rho=rho(m.profile_norm.to_numpy()[random],d[random,0,ri]),support_profile_norm_rho=rho(fraction[random],m.profile_norm.to_numpy()[random]),reference_halves_distance_rho=rho(d[random,4,ri],d[random,5,ri]),usable_fraction=distribution(fraction[random])),by_source=[dict(source_code=int(s),distance50=distribution(d[random&(m.source_code.to_numpy()==s),0,ri]),n=int(np.sum(random&(m.source_code.to_numpy()==s)))) for s in sorted(m.source_code.unique())],gallery_separate=True,inputs_sha256=sha(o/'INPUTS.json'))
 write(o/'SUMMARY.json',summary)
 # Rules are computational panel diagnostics, not chosen landscape categories.
 rr=np.flatnonzero(random);seedorder=rr[np.argsort(hashed(m.capture_id.to_numpy()[rr]^np.int64(731)))];order=rr[np.lexsort((m.capture_id.to_numpy()[rr],d[rr,0,ri]))]
 take=set(np.flatnonzero(m.query_gallery))|set(seedorder[:12])|set(order[:4])|set(order[-4:])
 data=read(o/'REVIEW_INPUT.json');sel=[]
 for qi,q in enumerate(data['queries']):
  if qi not in take:continue
  q['supported_cell_fraction']=float(fraction[qi]);q['review_selection']='existing gallery' if bool(m.iloc[qi].query_gallery) else 'fixed hash' if qi in seedorder[:12] else '50 km distance extreme'
  # Show all five exclusions and different-source 50km, deduplicating neither
  # identities nor distances: the repeated nearest counterpart is informative.
  q['comparisons']=[q['comparisons'][0],dict(label='Different source family, 50 km',candidates=[q['comparisons'][1]['candidates'][ri]])];q.pop('candidates',None);sel.append(q)
 data['queries']=sel;data['selection']='23 existing gallery queries + 12 fixed-hash random queries + 4 lowest and 4 highest 50-km native distances in the 256-query random panel, union retained; selections made before photographic inspection. All reference captures were searched, regardless of photograph availability.'
 write(o/'PHOTO_SELECTION.json',data)
 plt.style.use('dark_background');plt.rcParams.update({'figure.facecolor':'#090909','axes.facecolor':'#090909','font.size':10,'savefig.facecolor':'#090909'})
 fig,ax=plt.subplots(2,2,figsize=(12,9),constrained_layout=True)
 for q in rr:ax[0,0].plot(RADII/1000,d[q,0],color='#63c4b3',alpha=.1,lw=.65)
 ax[0,0].plot(RADII/1000,np.median(d[random,0],axis=0),color='white',lw=2,label='Panel median');ax[0,0].set(xscale='log',xlabel='Minimum separation (km)',ylabel='Nearest full-profile distance',title='How closely does appearance recur farther away?');ax[0,0].legend()
 ax[0,1].scatter(d[random,4,ri],d[random,5,ri],s=12,c='#d8b772',alpha=.65);lim=max(ax[0,1].get_xlim()[1],ax[0,1].get_ylim()[1]);ax[0,1].plot([0,lim],[0,lim],c='white',lw=.5);ax[0,1].set(xlabel='Reference half A: native distance',ylabel='Reference half B: native distance',title='Independent reference-group halves, 50 km')
 scatter=ax[1,0].scatter(fraction[random],d[random,0,ri],c=m.profile_norm.to_numpy()[random],cmap='cividis',s=16);ax[1,0].set(xlabel='Retained usable cells / supported-view cells',ylabel='Nearest full-profile distance, 50 km',title='Mask coverage and profile magnitude');fig.colorbar(scatter,ax=ax[1,0],label='Profile norm')
 ax[1,1].scatter(d[random,0,ri],d[random,1,ri],s=14,c='#d792c8',alpha=.7);lim=max(ax[1,1].get_xlim()[1],ax[1,1].get_ylim()[1]);ax[1,1].plot([0,lim],[0,lim],c='white',lw=.5);ax[1,1].set(xlabel='All-source nearest distance',ylabel='Different-family nearest distance',title='Source-removal sensitivity, 50 km')
 fig.savefig(o/'diagnostics.png',dpi=160);plt.close(fig)
 fig,ax=plt.subplots(figsize=(11,7),constrained_layout=True);poly=polygon()
 for g in getattr(poly,'geoms',[poly]):
  xy=np.array(g.exterior.coords);ax.plot(xy[:,0],xy[:,1],color='#555',lw=.5)
 allq=read(o/'REVIEW_INPUT.json')['queries'];norm=plt.Normalize(vmin=float(np.min(d[random,0,ri])),vmax=float(np.max(d[random,0,ri])))
 for qi in rr:
  q=allq[qi];c=q['comparisons'][0]['candidates'][ri];color=plt.colormaps['viridis_r'](norm(d[qi,0,ri]));ax.plot([q['e'],c['e']],[q['n'],c['n']],color=color,alpha=.28,lw=.7);ax.scatter(q['e'],q['n'],s=12,color=color,zorder=3)
 ax.set_aspect('equal');ax.set_axis_off();ax.set_title('Every random-panel query linked to its closest profile at least 50 km away\nLine presence does not establish that the match is visually close.');fig.colorbar(plt.cm.ScalarMappable(norm=norm,cmap='viridis_r'),ax=ax,label='Native profile distance: lower = closer',shrink=.65);fig.savefig(o/'matches_map.png',dpi=160);plt.close(fig)
 print(json.dumps(summary,indent=2))
if __name__=='__main__':main()
