#!/usr/bin/env python3
"""Render original capture scores for local inspection; no geographic score bins."""
from pathlib import Path
import argparse, json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap,Normalize
from direct_recurrence_20261013 import read,write,sha,polygon

OUT=Path('/media/jubooz/DISK_4/visual_analogue_dispersion_20261013')
PALETTE=np.array([[90,63,139],[149,89,146],[217,111,89],[249,172,83],[255,241,170]])/255
CMAP=LinearSegmentedColormap.from_list('analogue',PALETTE)
FIELDS=['capture_id','capture_e','capture_n','n_supported_views','source_code','supported','support_fraction','match_gain','effective_groups','k_sensitivity','mean_pair_distance_km']+[f'dispersion_gt_{r}_km' for r in (1,5,20,50,100)]

def raster(frame,key,box,width=1300,domain=(0,1)):
    xmin,ymin,xmax,ymax=box;height=round(width*(ymax-ymin)/(xmax-xmin))
    f=frame.loc[(frame.capture_e>=xmin)&(frame.capture_e<xmax)&(frame.capture_n>=ymin)&(frame.capture_n<ymax)]
    xx=np.floor((f.capture_e.to_numpy()-xmin)/(xmax-xmin)*width).astype(int)
    yy=np.floor((ymax-f.capture_n.to_numpy())/(ymax-ymin)*height).astype(int)
    yy=np.clip(yy,0,height-1);ix=yy*width+xx;size=width*height
    count=np.bincount(ix,minlength=size);total=np.bincount(ix,weights=f[key].to_numpy(),minlength=size)
    coverage=np.bincount(ix,weights=f.support_fraction.to_numpy(),minlength=size)
    mean=np.divide(total,count,out=np.zeros(size),where=count>0)
    cov=np.divide(coverage,count,out=np.zeros(size),where=count>0)
    rgba=CMAP(Normalize(*domain,clip=True)(mean));rgba[:,3]=np.minimum(1,count*.8)*cov
    return rgba.reshape(height,width,4)

def draw(frame,target,partial):
    plt.rcParams.update({'figure.facecolor':'black','axes.facecolor':'black','text.color':'#eee','axes.labelcolor':'#aaa','xtick.color':'#888','ytick.color':'#888','font.family':'DejaVu Sans','font.size':10})
    poly=polygon();bounds=poly.bounds;pad=4000;box=[bounds[0]-pad,bounds[1]-pad,bounds[2]+pad,bounds[3]+pad]
    shapes=list(poly.geoms) if hasattr(poly,'geoms') else [poly]
    fig,axes=plt.subplots(1,3,figsize=(20,6.1),constrained_layout=True)
    for ax,r in zip(axes,[5,20,50]):
        key=f'dispersion_gt_{r}_km';dom=np.quantile(frame[key],[.02,.98])
        if dom[0]==dom[1]:dom=[0,1]
        ax.imshow(raster(frame,key,box,1800,dom),extent=[box[0],box[2],box[1],box[3]],origin='upper',interpolation='none')
        for s in shapes:
            xy=np.asarray(s.exterior.coords);ax.plot(xy[:,0],xy[:,1],color='#777',lw=.3)
        ax.set_title(f'Analogue pairs more than {r} km apart');ax.axis('off')
        cb=fig.colorbar(plt.cm.ScalarMappable(norm=Normalize(*dom),cmap=CMAP),ax=ax,orientation='horizontal',fraction=.08,pad=.02,extend='both')
        cb.set_label('Homogeneity index · fixed national 2–98% colour range')
    fig.suptitle(('PARTIAL RUN · ' if partial else '')+'Geographic spread of directly observed visual analogues',fontsize=19)
    fig.savefig(target/'national.png',dpi=160);plt.close(fig)
    city_file=Path(__file__).resolve().parents[2]/'v2_data/cloudflare_main_v2_20261008/graph_pipeline/outputs_v2_vitl_sparse_atom_gram_20260925/campaign_findings_20260927/manifold/cities.json'
    city_lookup={c['name']:c for c in read(city_file)}
    centres=[(name,city_lookup[name]['e'],city_lookup[name]['n']) for name in ('Zürich','Winterthur','Bern','Genève')]
    fig,axes=plt.subplots(2,2,figsize=(13,12),constrained_layout=True)
    domain=np.quantile(frame.dispersion_gt_20_km,[.02,.98])
    for ax,(name,e,n) in zip(axes.ravel(),centres):
        b=[e-7500,n-7500,e+7500,n+7500]
        ax.imshow(raster(frame,'dispersion_gt_20_km',b,1400,domain),extent=[-7.5,7.5,-7.5,7.5],interpolation='none')
        ax.set_title(name+' · 15 km frame');ax.set_xlabel('km east / west of frame centre');ax.set_ylabel('km north / south')
    cb=fig.colorbar(plt.cm.ScalarMappable(norm=Normalize(*domain),cmap=CMAP),ax=list(axes.ravel()),shrink=.65,extend='both')
    cb.set_label('H(20 km) · same national colour range in every frame')
    fig.savefig(target/'cities.png',dpi=145);plt.close(fig)

def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,default=OUT);p.add_argument('--partial',action='store_true');a=p.parse_args()
    target=a.output/('preview' if a.partial else 'report');target.mkdir(exist_ok=True)
    if not a.partial and not (a.output/'NATIONAL.json').exists():raise ValueError('National scoring incomplete')
    files=sorted((a.output/'parts').glob('*.parquet'))
    f=pd.concat([pd.read_parquet(p,columns=FIELDS) for p in files],ignore_index=True);total=len(f);f=f.loc[f.supported].copy()
    if not len(f):raise ValueError('No supported scores')
    quantiles={k:np.nanquantile(f[k],[0,.02,.25,.5,.75,.98,1]) for k in FIELDS if k not in ['capture_id','capture_e','capture_n','source_code','supported','n_supported_views']}
    groups={}
    for key in ('n_supported_views','source_code'):
        groups[key]=[{key:int(v),'count':len(s),'median_h20':float(s.dispersion_gt_20_km.median()),'median_support':float(s.support_fraction.median())} for v,s in f.groupby(key)]
    result=dict(complete=not a.partial,shards=len(files),all_captures=total,scored_captures=len(f),quantiles=quantiles,groups=groups,
        finite_scores=True,point_preservation=True,colour_rule='National2nd–98th percentiles per radius for display only; index values unchanged. Outside values use endpoint colours.')
    write(target/'SUMMARY.json',result);draw(f,target,a.partial)
    banner='<p class="notice">Partial execution preview. This is not a national release.</p>' if a.partial else ''
    (target/'index.html').write_text('''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Mapping visual homogeneity</title><style>body{background:#000;color:#eee;font:17px/1.6 Arial;margin:0 auto;max-width:1500px;padding:35px}h1{font-size:40px;font-weight:500}h2{font-weight:500}p{max-width:850px}img{width:100%;height:auto}a{color:#ffd99b}.notice{color:#ffc173}small{color:#bbb}</style><h1>How widely does a landscape’s appearance recur?</h1>'''+banner+f'''<p>The map compares photographs directly in the existing landscape model. A higher homogeneity index means that the closest visual look-alikes are spread across distant places. A lower index means that those look-alikes are concentrated geographically.</p><p>{len(f):,} original capture locations are scored here, using all 2,112 profile coordinates and a geographically balanced reference bank of 262,144 original captures. Single views compare with single views; four-view panoramas compare with four-view panoramas.</p><img src="national.png" alt="Homogeneity across Switzerland at three distance thresholds"><p><small>Each dot is an original capture. Scores blend only when observations share a screen pixel. Colours use the displayed national range, fixed across locations; endpoints include values beyond that range. Transparency shows retained image support. Blank areas have no scored observations.</small></p><h2>The same measure at city scale</h2><img src="cities.png" alt="Four city frames with the same homogeneity colour scale"><p>The calculation remains the same as the view changes. The map is a heuristic of geographic repetition in this visual representation, not a measure of change over time or a claim that all retrieved photographs look identical to people.</p><p><a href="../photo_review/index.html">Inspect score-selected photographs and their actual visual analogues</a> · <a href="SUMMARY.json">Map summary</a> · <a href="../PANEL.json">Reference and neighbour-count sensitivity</a></p><p>The adopted score uses 32 analogues. Results for 16 and 64 are retained to show sensitivity. Match strength and photographic support remain separate from the index; low support does not establish uniqueness.</p></html>''')
    print(json.dumps({'report':str(target/'index.html'),'captures':total,'scored':len(f),'shards':len(files)}),flush=True)
if __name__=='__main__':main()
