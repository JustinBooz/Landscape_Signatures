"""Derive place/photo pairs from saved fitted regional profiles, never gallery choices.

Search all stored profile cuts (K=5,10,20,50,100), separately at each of the
ten existing bandwidths. Rank pairs by their two-group between-region inertia
per lattice cell, using the original sqrt-eigenvalue-weighted 1,024 coordinates.
This favours extensive contrasts, not tiny extreme regions. Uncertainty remains
separate evidence, not an arbitrary composite ranking score.

For each winning region, select its observed >=20-image Swiss cell nearest to
the region centroid, then the eligible image nearest to that observed cell's
mean. Search every eligible image in that cell, irrespective of cached photos.
External biogeographic names are joined ONLY after selection. No model is fit.
"""
from pathlib import Path
import os,sys,json,hashlib,html,shutil
from datetime import datetime,timezone
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import geopandas as gpd

ROOT=Path(__file__).resolve().parents[2]
BASE=ROOT/'graph_pipeline/outputs_v2_vitl_sparse_atom_gram_20260925'
REG=BASE/'spatial_regions_r1024'
OUT=BASE/'campaign_findings_20260927/derived_pairs'
OUT.mkdir(parents=True,exist_ok=True);(OUT/'images').mkdir(exist_ok=True)
MAN=ROOT/'graph_pipeline/outputs_v2_vitl_exterior_v1_geometry/manifest.parquet'
SCORES=Path('/media/jubooz/DISK_3/v2_sparse_atom_token_scores_r1024_20260925/mean.npy')
sys.path.insert(0,str(ROOT/'graph_pipeline'))

def save(name,x):
    (OUT/name).write_text(json.dumps(x,ensure_ascii=False,indent=2,default=lambda a:a.item() if hasattr(a,'item') else str(a))+'\n')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def log(*x):print(*x,flush=True)

def derive():
    L=np.load(REG/'fields/lattice.npz',allow_pickle=True)
    mu=L['corpus_mu'];sd=L['corpus_sd'];lam=L['eigenvalues'];w=np.sqrt(np.maximum(lam,0));count=L['count'];H=int(L['H']);W=int(L['W']);E0=int(L['E0']);N0=int(L['N0'])
    assert len(mu)==1024
    ids=np.flatnonzero(count>=20)
    # The national scope restriction uses municipality polygons, never typology labels.
    municipalities=gpd.read_file(ROOT/'geodata/LABES/labes_36_zersiedlung/LABES_36_GIS/LABES_36_Zersiedlung_2018.gdb',layer='Zersiedlung_2018_Gemeinde')[['name','bfs_nummer','geometry']]
    points=gpd.GeoDataFrame({'cell':ids},geometry=gpd.points_from_xy((ids%W+E0+.5)*1000,(ids//W+N0+.5)*1000),crs=2056)
    joined=gpd.sjoin(points,municipalities,how='inner',predicate='intersects').drop_duplicates('cell')
    ids=joined.cell.to_numpy();lookup={int(c):i for i,c in enumerate(ids)}
    cellmeans=np.asarray(np.load(REG/'fields/sums.npy',mmap_mode='r')[ids],np.float64)/count[ids,None]
    log('Observed Swiss candidate cells:',len(ids))
    pairs=[];allranks=[];provenance=[]
    for h in [1,2,3,5,7,10,15,20,30,50]:
        labels=np.load(REG/f'regions/h{h:02d}_labels.npz')
        candidates=[];profiles={};celllabels={}
        for K in [5,10,20,50,100]:
            tabpath=REG/f'regions/h{h:02d}_K{K:03d}.parquet';zpath=REG/f'regions/h{h:02d}_K{K:03d}_z.npy'
            tab=pd.read_parquet(tabpath).set_index('region');z=np.load(zpath);F=mu+z*sd;profiles[K]=(tab,F)
            labs=labels['labels'][np.flatnonzero(labels['K']==K)[0]]
            full=np.full(H*W,-1,dtype=np.int32);full[labels['cells']]=labs;cl=full[ids];celllabels[K]=cl
            eligible=np.bincount(cl[cl>=0],minlength=K)>0
            n=tab.cells.to_numpy();N=n.sum()
            for a in range(K-1):
                if not eligible[a]:continue
                for b in range(a+1,K):
                    if not eligible[b]:continue
                    delta=F[a]-F[b];factor=n[a]*n[b]/(n[a]+n[b])/N
                    candidates.append({'h_km':h,'K':K,'region_a':a,'region_b':b,'contrast_energy':float(factor*np.sum(delta*delta*lam)),'unweighted_energy':float(factor*np.sum(delta*delta))})
            provenance.extend([{'path':str(tabpath),'sha256':sha(tabpath)},{'path':str(zpath),'sha256':sha(zpath)}])
        ordered=sorted(candidates,key=lambda p:(-p['contrast_energy'],p['K'],p['region_a'],p['region_b']))
        for rank,p in enumerate(ordered,1):p['rank_at_bandwidth']=rank
        unweighted=sorted(candidates,key=lambda p:(-p['unweighted_energy'],p['K'],p['region_a'],p['region_b']))
        winner=dict(ordered[0]);winner['id']=len(pairs)+1;winner['unweighted_winner']={k:unweighted[0][k] for k in ['K','region_a','region_b']};winner['candidates_ranked']=len(ordered)
        K=winner['K'];tab,F=profiles[K];winner['sides']=[]
        for role in ['a','b']:
            reg=winner[f'region_{role}'];ix=np.flatnonzero(celllabels[K]==reg)
            distances=np.sum(np.square((cellmeans[ix]-F[reg])*w),axis=1)
            best=int(ix[np.lexsort((ids[ix],distances))[0]])
            # A support sensitivity is measured without changing the declared >=20 rule.
            sensitivity={}
            for minimum in [10,50]:
                if minimum==10:
                    # >=10 would introduce cells not in this candidate catalogue; do not mislabel it.
                    continue
                sub=ix[count[ids[ix]]>=minimum]
                if len(sub):
                    ds=np.sum(np.square((cellmeans[sub]-F[reg])*w),axis=1);pick=int(sub[np.lexsort((ids[sub],ds))[0]]);sensitivity[str(minimum)]=int(ids[pick])
            winner['sides'].append({'region':int(reg),'region_statistics':tab.loc[reg].to_dict(),'cell':int(ids[best]),'cell_easting':float((ids[best]%W+E0+.5)*1000),'cell_northing':float((ids[best]//W+N0+.5)*1000),'cell_images':int(count[ids[best]]),'candidate_cells':int(len(ix)),'cell_to_region_distance_squared':float(distances[np.flatnonzero(ix==best)[0]]),'cell_at_50_image_support':sensitivity.get('50')})
        delta=(F[winner['region_a']]-F[winner['region_b']])*w;contrib=delta*delta;order=np.argsort(-contrib)
        winner['direction_contributions']=[{'direction':int(d+1),'fraction':float(contrib[d]/contrib.sum()),'mean_a':float(F[winner['region_a'],d]),'mean_b':float(F[winner['region_b'],d])} for d in order[:10]]
        winner['top10_fraction']=float(contrib[order[:10]].sum()/contrib.sum())
        pairs.append(winner);allranks.extend(ordered);log('Selected',h,'km K',K,'regions',winner['region_a'],winner['region_b'],'cells',[s['cell'] for s in winner['sides']])
    pd.DataFrame(allranks).to_parquet(OUT/'all_region_pair_rankings.parquet',index=False)
    save('place_selection.json',pairs)
    # A single metadata pass finds every eligible image in the selected cells.
    wanted={s['cell'] for p in pairs for s in p['sides']};pool={c:[] for c in wanted}
    pf=pq.ParquetFile(MAN)
    for batch in pf.iter_batches(batch_size=262144,columns=['global_index','lv95_easting','lv95_northing']):
        b=batch.to_pandas();ix=np.floor(b.lv95_easting.to_numpy()/1000).astype(int)-E0;iy=np.floor(b.lv95_northing.to_numpy()/1000).astype(int)-N0;cells=iy*W+ix
        for c in wanted:
            take=(cells==c)&(ix>=0)&(ix<W)&(iy>=0)&(iy<H)
            if take.any():pool[c].extend(b.global_index.to_numpy()[take].tolist())
    scores=np.load(SCORES,mmap_mode='r');image_selection={}
    for c,candidates in pool.items():
        candidates=np.asarray(candidates,dtype=np.int64);arr=np.asarray(scores[candidates],np.float64);valid=np.isfinite(arr).all(axis=1);candidates=candidates[valid];arr=arr[valid]
        assert len(candidates)==count[c],(c,len(candidates),count[c])
        center=cellmeans[lookup[c]];d=np.sum(np.square((arr-center)*w),axis=1);rank=np.lexsort((candidates,d));best=int(candidates[rank[0]])
        image_selection[c]={'compact_global_index':best,'images_ranked':int(len(candidates)),'image_to_cell_distance_squared':float(d[rank[0]]),'alternatives_by_distance':[{'compact_global_index':int(candidates[x]),'distance_squared':float(d[x])} for x in rank[:10]]}
        log('Representative image',c,best,'among',len(candidates))
    selectedids=[s['compact_global_index'] for s in image_selection.values()]
    cols=['global_index','original_global_index','image_uid','image_id','sample_key','image_type','embedding_file','source','lat','lon','capture_date','lv95_easting','lv95_northing']
    selected=pq.read_table(MAN,columns=cols,filters=[('global_index','in',selectedids)]).to_pandas()
    pts=gpd.GeoDataFrame(selected,geometry=gpd.points_from_xy(selected.lv95_easting,selected.lv95_northing),crs=2056)
    pts=gpd.sjoin(pts,municipalities,how='left',predicate='intersects').drop(columns='index_right').drop_duplicates('global_index')
    # Interpretive join, after every selection ID is fixed.
    bio=gpd.read_file('zip://'+str(ROOT/'geodata/reference_typologies/biogeographic_regions_opal/biogeographische_regionen_2056.shp.zip')+'!N2020_Revision_BiogeoRegion.shp')[['DERegionNa','DEBioBedeu','geometry']]
    pts=gpd.sjoin(pts,bio,how='left',predicate='intersects').drop(columns='index_right').drop_duplicates('global_index')
    metadata=pts.drop(columns='geometry').set_index('global_index').to_dict('index')
    for p in pairs:
        for s in p['sides']:
            s.update(image_selection[s['cell']]);s['image']=metadata[s['compact_global_index']]
    save('derived_pairs.json',pairs)
    save('selection_method.json',{'complete':True,'created_utc':datetime.now(timezone.utc).isoformat(),'criterion':'n_a*n_b/(n_a+n_b)/N * sum_d lambda_d*(region_mean_a[d]-region_mean_b[d])**2','meaning':'Between-region inertia per spatial cell for the pair, in the existing weighted regional-field coordinates. Favors extensive visual contrasts; not semantic quality or biogeographic validation.','search_scope':'All stored 1024-coordinate profiles at K=5,10,20,50,100, across each of 10 completed bandwidths. Cuts at other K have labels but no stored profiles and are outside this extraction.','reporting_rule':'One highest-energy pair per existing bandwidth; 10 is a display count matching the completed scale ladder, not ten independent discoveries. Repeated places/images retained.','place_rule':'Observed 1-km cell with >=20 images, centroid in Swiss municipality coverage, inside the chosen fitted region, nearest in the same full 1024-coordinate weighted distance to its region centroid. No gallery restriction.','image_rule':'Every eligible image in the chosen cell considered; pick nearest to observed cell mean in the same coordinates. Compact and original IDs kept separately. No provider, caption, aesthetic, biogeographic or manual content filter.','uncertainty':'Existing region bootstrap stability, source-removal, source-reweighting, direction-weighting sensitivity and split-half profile agreement are reported separately. These do not certify the selected photographs.','sensitivity':'Unweighted profile ranking winner recorded at every bandwidth; representative cell at >=50-image support recorded. No threshold tuned on photographs.','image_scores_path':str(SCORES),'manifest':str(MAN),'inputs':provenance,'script_sha256':sha(__file__)})
    return pairs

def fetch(pairs):
    from corpus_tars import open_tar,member_name
    images={s['compact_global_index']:s['image'] for p in pairs for s in p['sides']}
    def one(item):
        compact,meta=item;dest=OUT/'images'/f'{meta["original_global_index"]}.jpg'
        if dest.exists():return compact,{'path':str(dest),'status':'existing checkpoint','sha256':sha(dest)}
        # Identity resolution is independent of photo availability; never substitute another scene.
        cached=ROOT/'v2_data/caption_campaign/targeted/release_20260927/images'/f'{meta["image_uid"]}.jpg'
        if cached.exists():
            shutil.copyfile(cached,dest);record={'path':str(dest),'status':'existing canonical-UID release image','source':str(cached),'sha256':sha(dest)}
        else:
            row=SimpleNamespace(**meta);tar,path,status=open_tar(embedding_file=row.embedding_file,stream=True)
            with tar:
                wanted=member_name(row)
                for member in tar:
                    if member.name==wanted:
                        dest.write_bytes(tar.extractfile(member).read());break
                else:raise FileNotFoundError(wanted)
            record={'path':str(dest),'status':status,'archive':str(path),'member':wanted,'sha256':sha(dest)}
        log('Fetched',compact,meta['original_global_index']);return compact,record
    with ThreadPoolExecutor(max_workers=4) as executor:records=dict(executor.map(one,images.items()))
    for p in pairs:
        for s in p['sides']:s['photograph']=records[s['compact_global_index']]
    save('derived_pairs.json',pairs)
    return pairs

def render(pairs):
    def e(x):return html.escape(str(x),quote=True)
    def link(path,label):return f'<a href="{e(os.path.relpath(path,OUT))}">{e(label)}</a>'
    cards=[]
    for p in pairs:
        sides=[]
        for s in p['sides']:
            m=s['image'];r=s['region_statistics'];place=m.get('name','Unnamed point');image=s['photograph']['path']
            sides.append(f'''<div><a href="{e(os.path.relpath(image,OUT))}"><img src="{e(os.path.relpath(image,OUT))}" loading="lazy"></a><h3>{e(place)} · region {s['region']}</h3><p>{e(m.get('DERegionNa'))} / {e(m.get('DEBioBedeu'))}</p><p class="meta">Original image {m['original_global_index']:,}; compact row {s['compact_global_index']:,}<br>{e(m['source'])} · {e(m['capture_date'])}<br>Camera: {m['lv95_easting']:.0f}, {m['lv95_northing']:.0f} LV95<br>Selected cell: {s['cell_easting']:.0f}, {s['cell_northing']:.0f} LV95; {s['cell_images']:,} images<br>Place selected from {s['candidate_cells']:,} observed cells; image selected from all {s['images_ranked']:,} eligible images in that cell.</p><p class="meta">Region stability {r['stability']:.2f}; split-half profile r {r['profile_split_half_r']:.2f}<br>Source-removal sensitivity {r['capture_sensitivity']:.2f}; source reweighting {r['source_reweight_sensitivity']:.2f}; direction weighting {r['direction_weighting_sensitivity']:.2f}<br>Dominant source {e(r['dominant_source'])}: {r['dominant_source_share']:.0%}<br>Observed cells: {r['observed_cells_share']:.0%} of region.</p></div>''')
        axes=' · '.join(link(BASE/f'direction_atlas_r1024/photos/pages/d{x["direction"]:03d}.html',f'd{x["direction"]}: {x["fraction"]:.1%}') for x in p['direction_contributions'][:5])
        uw=p['unweighted_winner'];same=(uw['K'],uw['region_a'],uw['region_b'])==(p['K'],p['region_a'],p['region_b'])
        cards.append(f'''<article id="pair{p['id']}"><p class="eyebrow">Analysis output {p['id']:02d} · {p['h_km']} km smoothing</p><h2>{e(p['sides'][0]['image'].get('name'))} ↔ {e(p['sides'][1]['image'].get('name'))}</h2><p>Winning fitted-region pair: K={p['K']}, regions {p['region_a']} and {p['region_b']}. Ranked first among {p['candidates_ranked']:,} available contrasts at this bandwidth; contrast energy {p['contrast_energy']:.6g}.</p><div class="scenes">{''.join(sides)}</div><div class="note"><b>What drives this contrast:</b> {axes}. These are shares of this pair’s squared centroid separation, not shares of national token variance.<br><b>Weighting sensitivity:</b> {'The same pair wins without eigenvalue weighting.' if same else f'Unweighted ranking instead selects K={uw["K"]}, regions {uw["region_a"]} / {uw["region_b"]}.'}<br>{link(REG/f'maps/h{p["h_km"]:02d}_K{p["K"]:03d}.png','Original region map and uncertainty panels')}</div></article>''')
    nimages=len({s['compact_global_index'] for p in pairs for s in p['sides']});nplaces=len({s['cell'] for p in pairs for s in p['sides']})
    css='''body{background:#f5f5ed;color:#233c36;font:16px/1.6 Arial;margin:0}main{max-width:1150px;margin:auto;padding:35px}h1,h2{font-family:Georgia;font-weight:400;line-height:1.15}h1{font-size:54px}h2{font-size:32px}h3{font-size:23px}a{color:#176b58}.eyebrow{font-size:12px;text-transform:uppercase;letter-spacing:.12em}.note{background:#e6ece1;padding:20px;font-size:14px;margin:20px 0}article{background:white;padding:25px;margin:30px 0;border:1px solid #d5ddd2}.scenes{display:grid;grid-template-columns:1fr 1fr;gap:25px}.scenes img{width:100%;height:340px;object-fit:contain;background:#e8ece5}.meta{font-size:12px;color:#56695d}nav{display:flex;gap:15px;flex-wrap:wrap}@media(max-width:700px){.scenes{grid-template-columns:1fr}main{padding:18px}h1{font-size:38px}}'''
    page=f'''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>Pairs derived from regional analyses</title><style>{css}</style></head><body><main><a href="../index.html">Campaign report</a><p class="eyebrow">Replacement for the editorial exemplars</p><h1>Pairs selected by the analysis.</h1><p>Ten outputs across the ten existing spatial scales. Regions, places and photographs were selected by recorded numerical rules before viewing the photographs or joining biogeographic labels. There are {nplaces} distinct selected cells and {nimages} distinct images; repetitions across scales are retained.</p><div class="note"><b>Selection:</b> at each bandwidth, rank every pair of regions with stored profiles at K=5,10,20,50,100 by between-region inertia, using all 1,024 coordinates and the field’s existing eigenvalue weights. This favors extensive differences. Then select the observed Swiss cell nearest each winning region centroid, and the image nearest that cell mean from all eligible images in the cell.<br><b>Limits:</b> this extracts the strongest contrasts under that stated criterion; it does not certify landscape meaning, independence from capture or ten distinct biogeographic discoveries. Other K have saved labels but no saved centroid profiles and are outside this extraction. The 1-km cells and >=20-image support are inherited reporting units, not natural landscape boundaries. Full source photographs may contain parts excluded from the token scores.</div><nav>{''.join(f'<a href="#pair{p["id"]}">{p["h_km"]} km</a>' for p in pairs)}</nav>{''.join(cards)}<footer><p>{link(OUT/'derived_pairs.json','Every selected ID and measurement')} · {link(OUT/'all_region_pair_rankings.parquet','Complete numerical ranking')} · {link(OUT/'selection_method.json','Selection rules and input hashes')}</p><p>External categories were joined after selection. Region uncertainty is shown separately rather than folded into an invented confidence score. Photograph retrieval used the canonical corpus resolver or existing canonical-UID release cache; no substitutes were selected for visual appeal.</p></footer></main></body></html>'''
    (OUT/'index.html').write_text(page);log('Report:',OUT/'index.html')

if __name__=='__main__':
    pairs=json.loads((OUT/'derived_pairs.json').read_text()) if (OUT/'selection_method.json').exists() else derive()
    pairs=fetch(pairs);render(pairs)
