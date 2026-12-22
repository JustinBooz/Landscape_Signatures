"""Numerically select global-axis pole photographs from the complete score store.

Primary display: ten global axes with largest existing 5-km Moran I, because
the user requested broad geographic structure. Also show the first ten axes
by eigenvalue. These are separate orders, not an invented composite score.

For each axis/pole, find the Swiss-covered image nearest the stored q5/q95
score (centres of the existing outer deciles). Exact-distance ties use a
deterministic SplitMix64 row hash, not row order, source or image appearance.
q1/q99 and q10/q90 alternatives are recorded in the same corpus pass.
No captions, place names, biogeographic categories or photographs choose IDs.
"""
from pathlib import Path
import json,sys,os,hashlib,html
from datetime import datetime,timezone
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import geopandas as gpd

ROOT=Path(__file__).resolve().parents[2]
BASE=ROOT/'graph_pipeline/outputs_v2_vitl_sparse_atom_gram_20260925'
OUT=BASE/'campaign_findings_20260927/global_axis_pairs'
OUT.mkdir(parents=True,exist_ok=True);(OUT/'images').mkdir(exist_ok=True)
SCORE=Path('/media/jubooz/DISK_3/v2_sparse_atom_token_scores_r1024_20260925/mean.npy')
MAN=ROOT/'graph_pipeline/outputs_v2_vitl_exterior_v1_geometry/manifest.parquet'
def save(n,x):
    (OUT/n).write_text(json.dumps(x,ensure_ascii=False,indent=2,default=lambda y:y.item() if hasattr(y,'item') else str(y))+'\n')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def mix(x):
    x=x.astype(np.uint64)+np.uint64(0x9E3779B97F4A7C15)
    x=(x^(x>>np.uint64(30)))*np.uint64(0xBF58476D1CE4E5B9)
    x=(x^(x>>np.uint64(27)))*np.uint64(0x94D049BB133111EB)
    return x^(x>>np.uint64(31))

def select():
    table=pd.read_parquet(BASE/'direction_atlas_r1024/directions.parquet')
    geographical=table.sort_values(['morans_i_5km','direction'],ascending=[False,True]).head(10).direction.astype(int).tolist()
    variance=table.sort_values(['eigenvalue','direction'],ascending=[False,True]).head(10).direction.astype(int).tolist()
    axes=sorted(set(geographical+variance));tab=table.set_index('direction');percentiles=[1,5,10,90,95,99]
    targets=np.array([[tab.loc[d,f'q{q}'] for q in percentiles] for d in axes],np.float32)
    scores=np.load(SCORE,mmap_mode='r');bits=np.load(BASE/'external_evidence/biogeo_6/membership.npz')['image_bits']
    covered=(bits>>np.uint64(63)).astype(bool);assert len(covered)==len(scores) and scores.shape[1]==1024
    bestdist=np.full(targets.shape,np.inf);besthash=np.full(targets.shape,np.iinfo(np.uint64).max,dtype=np.uint64);bestrow=np.full(targets.shape,-1,np.int64);tiecounts=np.zeros(targets.shape,np.int64)
    axiscols=np.array(axes)-1;seen=0
    for start in range(0,len(scores),131072):
        end=min(start+131072,len(scores));rows=np.flatnonzero(covered[start:end])+start
        if not len(rows):continue
        values=np.asarray(scores[start:end,axiscols],np.float32)[rows-start]
        hashes=mix(rows);seen+=len(rows)
        for j in range(len(axes)):
            column=values[:,j]
            for k in range(len(percentiles)):
                distance=np.abs(column-targets[j,k]);distance[~np.isfinite(distance)]=np.inf
                minimum=float(distance.min())
                if not np.isfinite(minimum) or minimum>bestdist[j,k]:continue
                matches=np.flatnonzero(distance==minimum);winner=matches[np.argmin(hashes[matches])]
                if minimum<bestdist[j,k]:tiecounts[j,k]=len(matches)
                else:tiecounts[j,k]+=len(matches)
                if minimum<bestdist[j,k] or hashes[winner]<besthash[j,k]:bestdist[j,k]=minimum;besthash[j,k]=hashes[winner];bestrow[j,k]=rows[winner]
        if start//131072%16==0:print('score rows scanned',end,'/',len(scores),flush=True)
    assert (bestrow>=0).all()
    records=[]
    for j,d in enumerate(axes):
        for k,q in enumerate(percentiles):records.append({'direction':d,'target_percentile':q,'target_score':float(targets[j,k]),'compact_global_index':int(bestrow[j,k]),'actual_score':float(scores[bestrow[j,k],d-1]),'absolute_score_error':float(bestdist[j,k]),'exact_distance_ties':int(tiecounts[j,k]),'tie_hash':int(besthash[j,k])})
    save('pole_selection_before_metadata.json',records)
    selectedids=sorted({r['compact_global_index'] for r in records})
    cols=['global_index','original_global_index','image_uid','image_id','sample_key','image_type','embedding_file','source','lat','lon','capture_date','lv95_easting','lv95_northing']
    metadata=pq.read_table(MAN,columns=cols,filters=[('global_index','in',selectedids)]).to_pandas()
    assert len(metadata)==len(selectedids)
    original=np.load(ROOT/'graph_pipeline/outputs_v2_vitl_maskaware_regionmean_geometry/original_row.npy',mmap_mode='r')
    assert np.array_equal(original[metadata.global_index.to_numpy()],metadata.original_global_index.to_numpy())
    retained=np.load(ROOT/'graph_pipeline/outputs_v2_vitl_exterior_mask_v1_20260925/retained_regions.npy',mmap_mode='r')
    metadata['retained_regions']=retained[metadata.original_global_index.to_numpy()].astype(int)
    pts=gpd.GeoDataFrame(metadata,geometry=gpd.points_from_xy(metadata.lv95_easting,metadata.lv95_northing),crs=2056)
    mun=gpd.read_file(ROOT/'geodata/LABES/labes_36_zersiedlung/LABES_36_GIS/LABES_36_Zersiedlung_2018.gdb',layer='Zersiedlung_2018_Gemeinde')[['name','bfs_nummer','geometry']]
    pts=gpd.sjoin(pts,mun,how='left',predicate='intersects').drop(columns='index_right').drop_duplicates('global_index')
    bio=gpd.read_file('zip://'+str(ROOT/'geodata/reference_typologies/biogeographic_regions_opal/biogeographische_regionen_2056.shp.zip')+'!N2020_Revision_BiogeoRegion.shp')[['DERegionNa','DEBioBedeu','geometry']]
    pts=gpd.sjoin(pts,bio,how='left',predicate='intersects').drop(columns='index_right').drop_duplicates('global_index')
    meta=pts.drop(columns='geometry').set_index('global_index').to_dict('index')
    for r in records:r['image']=meta[r['compact_global_index']]
    save('all_quantile_selections.json',records)
    pairs=[]
    for d in axes:
        stats=tab.loc[d].to_dict();stats['individual_variance_fraction']=float(tab.loc[d,'cumulative_fraction']-(tab.loc[d-1,'cumulative_fraction'] if d>1 else 0))
        pairs.append({'direction':d,'geographic_rank':geographical.index(d)+1 if d in geographical else None,'variance_rank':variance.index(d)+1 if d in variance else None,'statistics':stats,'sides':[next(r for r in records if r['direction']==d and r['target_percentile']==q) for q in [5,95]],'sensitivity_poles':[r for r in records if r['direction']==d and r['target_percentile'] in [1,10,90,99]]})
    save('derived_pairs.json',pairs)
    method={'complete':True,'created_utc':datetime.now(timezone.utc).isoformat(),'geographic_axes':geographical,'variance_axes':variance,'all_global_axes_available':len(table),'axes_displayed':len(axes),'eligible_score_rows':len(scores),'swiss_covered_rows_scanned':seen,'selection_rule':'Nearest score to stored global q5/q95, among Swiss-covered eligible images; ties resolved by SplitMix64(compact row). No manual substitutions.','pole_definition':'q5/q95 are centres of the pre-existing outer deciles, a reporting convention rather than natural boundaries; q1/q99 and q10/q90 alternatives retained. Target percentiles describe the full score corpus, not recomputed Swiss-only percentiles.','axis_order':'Geographic: descending existing Moran I at 5 km over all 1024 global axes. Variance: descending eigenvalue. Display 10 in each order; overlap shared. No stability threshold or semantic screening.','limitations':'A score-typical pole image is not a multivariate medoid of all pole content. Moran I is geographic coherence, not biogeographic meaning or source independence. The display count and decile convention do not establish ten natural landscape axes. One photograph per pole cannot characterize its full diversity.','external_data_role':'Only the membership covered bit defines Swiss coverage before selection; six/twelve category labels and municipality names are joined after IDs are fixed.','ranking_sha256':sha(BASE/'direction_atlas_r1024/directions.parquet'),'contract':str(BASE/'token_scores_r1024/contract.json'),'contract_sha256':sha(BASE/'token_scores_r1024/contract.json'),'scores':str(SCORE),'manifest':str(MAN),'script_sha256':sha(__file__)}
    save('selection_method.json',method)
    table.assign(geographic_rank=table.morans_i_5km.rank(method='first',ascending=False)).to_parquet(OUT/'all_1024_axis_rankings.parquet',index=False)
    return pairs

def prepare_views(pairs):
    """Display the producer-compatible crop and the existing mask; never change selection."""
    from PIL import Image,ImageDraw
    sys.path.insert(0,str(ROOT/'graph_pipeline'))
    from s37c_region_crop_select import square518
    mask_path=ROOT/'graph_pipeline/outputs_v2_vitl_exterior_mask_v1_20260925/primary_bits.npy'
    bits=np.load(mask_path,mmap_mode='r')
    for p in pairs:
        for s in p['sides']:
            original=s['image']['original_global_index'];ph=s['photograph'];mask=int(bits[original])
            assert mask.bit_count()==s['image']['retained_regions']
            with Image.open(ph['path']) as im:crop=square518(im.convert('RGB'))
            cropfile=OUT/'images'/f'{original}_score_view.png';crop.save(cropfile)
            overlay=Image.new('RGBA',crop.size,(0,0,0,0));draw=ImageDraw.Draw(overlay)
            for cell in range(64):
                if (mask>>cell)&1:continue
                r,c=divmod(cell,8)
                draw.rectangle((round(c*518/8),round(r*518/8),round((c+1)*518/8),round((r+1)*518/8)),fill=(15,25,20,220))
            maskfile=OUT/'images'/f'{original}_mask_view.png';Image.alpha_composite(crop.convert('RGBA'),overlay).convert('RGB').save(maskfile)
            ph.update(score_view=str(cropfile),mask_view=str(maskfile),mask_bits=mask,mask_source=str(mask_path),view_transform='Existing square518: short side resized bicubic to 518, centre crop; discarded 8x8 cells shaded for the mask diagnostic.')
    save('derived_pairs.json',pairs)

def render(pairs):
    def e(s):return html.escape(str(s),quote=True)
    def link(p,t):return f'<a href="{e(os.path.relpath(p,OUT))}">{e(t)}</a>'
    def card(p):
        d=p['direction'];r=p['statistics'];sides=[]
        for side,role in zip(p['sides'],['Negative-score pole','Positive-score pole']):
            m=side['image'];ph=side['photograph'];place=m.get('name');place=place if isinstance(place,str) else 'Location without municipality label'
            display=ph.get('mask_view',ph['path'])
            sides.append(f'''<div><p class="eyebrow">{role} · target q{side['target_percentile']}</p><a href="{e(os.path.relpath(display,OUT))}"><img loading="lazy" src="{e(os.path.relpath(display,OUT))}" alt="Numerically selected d{d} pole image; excluded cells shaded"></a><p class="meta">{link(Path(ph.get('score_view',ph['path'])),'Unshaded crop')} · {link(Path(ph['path']),'Source photograph')} · {m['retained_regions']} / 64 retained cells</p><h3>{e(place)}</h3><p class="meta">{e(m.get('DERegionNa'))} / {e(m.get('DEBioBedeu'))}<br>{e(m['source'])} · {e(m['capture_date'])}<br>Original image {m['original_global_index']:,} · compact row {side['compact_global_index']:,}<br>LV95 {m['lv95_easting']:.0f}, {m['lv95_northing']:.0f}<br>Score {side['actual_score']:+.6f}; target {side['target_score']:+.6f}<br>{side['exact_distance_ties']:,} equal-distance candidates; fixed hash tie-break.</p></div>''')
        mapfile=BASE/f'direction_atlas_r1024/maps/d{d:03d}.png'
        return f'''<article id="d{d}"><p class="eyebrow">Global axis · geographic rank {p['geographic_rank'] if p['geographic_rank'] else 'outside displayed ten'} · variance order {d}</p><h2>Direction {d}</h2><div class="metrics"><span><b>{r['individual_variance_fraction']:.2%}</b> token variance</span><span><b>{r['morans_i_5km']:.3f}</b> Moran I · 5 km</span><span><b>{r['split_half_matched_cos']:.3f}</b> spatial split cosine</span></div><div class="scenes">{''.join(sides)}</div><details><summary>Original geographic map, full pole gallery and selection alternatives</summary><a href="{e(os.path.relpath(mapfile,OUT))}"><img class="map" loading="lazy" src="{e(os.path.relpath(mapfile,OUT))}" alt="d{d} geographic score map"></a><p>{link(BASE/f'direction_atlas_r1024/photos/pages/d{d:03d}.html','All original decile photographs and token contributions')} · {link(BASE/f'concept_atlas/objects/d{d}+.html','Positive-pole measured concepts')} · {link(BASE/f'concept_atlas/objects/d{d}-.html','Negative-pole measured concepts')}</p><p class="meta">Alternative percentile-selected original image IDs: {', '.join('q'+str(x['target_percentile'])+': '+str(x['image']['original_global_index']) for x in p['sensitivity_poles'])}. These were computed before inspecting photographs; no alternatives were substituted.</p></details></article>'''
    geo=sorted([p for p in pairs if p['geographic_rank']],key=lambda p:p['geographic_rank'])
    var=sorted([p for p in pairs if p['variance_rank']],key=lambda p:p['variance_rank'])
    extras=[p for p in var if not p['geographic_rank']]
    css='''*{box-sizing:border-box}body{background:#f5f5ed;color:#233c36;font:16px/1.6 Arial;margin:0}main{max-width:1180px;margin:auto;padding:34px}h1,h2{font-family:Georgia,serif;font-weight:400;line-height:1.15}h1{font-size:52px}h2{font-size:34px}h3{font-size:23px;margin:12px 0}.eyebrow{font-size:11px;letter-spacing:.1em;text-transform:uppercase}a{color:#176b58}.note{padding:22px;background:#e5ecdf;margin:24px 0}.meta{font-size:12px;color:#5d7063}.scenes{display:grid;grid-template-columns:1fr 1fr;gap:24px}.scenes img{width:100%;height:370px;object-fit:contain;background:#e6eae3}.metrics{display:flex;gap:25px;margin:20px 0;font-size:12px}.metrics b{font-size:23px;display:block}article{padding:25px;background:#fff;border:1px solid #d7dfd4;margin:28px 0;scroll-margin-top:15px}details{padding-top:20px}summary{cursor:pointer}.map{width:100%;height:auto}.links{display:flex;gap:13px;flex-wrap:wrap}@media(max-width:650px){main{padding:18px}.scenes{grid-template-columns:1fr}h1{font-size:38px}.scenes img{height:auto;max-height:450px}}'''
    method=json.loads((OUT/'selection_method.json').read_text())
    page=f'''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>Global-axis pairs derived from scores</title><style>{css}</style></head><body><main><a href="../index.html">Campaign report</a><p class="eyebrow">Computed replacement · global axes first</p><h1>Pole pairs produced by the global-axis results.</h1><p><a href="examples/index.html">Expanded atlas: twenty mapped observations per direction →</a></p><p>The ten main pairs below are the ten most geographically autocorrelated global axes in the completed 1,024-axis table. Photographs were selected by score alone from {method['swiss_covered_rows_scanned']:,} Swiss-covered eligible images. No photograph, caption, place name or biogeographic type was used to choose a pair.</p><div class="note"><b>How each pair is produced:</b> select the image nearest the stored 5th percentile and the image nearest the 95th percentile of that axis. These are the centres of the existing outer deciles. Float16 score ties are common, so a fixed row hash resolves them without favouring the first source in the manifest. Metadata and images are retrieved only after IDs are fixed.<br><b>What this means:</b> these are score-typical pole observations, not hand-picked illustrations or complete summaries of everything at a pole. Geographic coherence, variance coverage, numerical stability and landscape meaning remain separate.</div><h2>Geographic coherence order</h2><nav class="links">{''.join(f'<a href="#d{p["direction"]}">d{p["direction"]}</a>' for p in geo)}</nav>{''.join(card(p) for p in geo)}<h2 id="variance">Leading global axes by explained variance</h2><p><a href="examples/variance.html">Maps for all ten leading variance directions, with twenty observations per axis →</a></p><p>The variance order is shown separately so geographic selection does not hide the largest global directions. Links to already displayed axes lead back to the same computed pairs.</p><nav class="links">{''.join(f'<a href="#d{p["direction"]}">d{p["direction"]}</a>' for p in var)}</nav>{''.join(card(p) for p in extras)}<footer><div class="note"><b>Limits carried forward:</b> the geographic ranking uses the existing 5-km Moran statistic, not a newly tuned geographic scale. Ten is the requested display count. Capture and season were not screened away; a confounded or uninformative selected photograph is retained as a finding. The image nearest one score target is not necessarily representative in other axes. q1/q99 and q10/q90 alternatives are recorded for percentile sensitivity. Source photographs can show excluded parts; axis scores use retained region tokens.</div><p>{link(OUT/'derived_pairs.json','Selected pairs and exact identities')} · {link(OUT/'all_quantile_selections.json','All percentile alternatives')} · {link(OUT/'all_1024_axis_rankings.parquet','Complete axis ranking')} · {link(OUT/'selection_method.json','Method, scope and provenance')}</p><p class="meta">Municipality names follow the available 2018 polygons. Biogeographic labels are interpretive joins performed after selection. The previous editorial pairs are superseded for the user’s analytical-pair requirement.</p></footer></main></body></html>'''
    page=page.replace('</h1>', '</h1><p class="meta">The images below use the producer-compatible 518-pixel crop. Darkened cells were excluded by the existing mask; links show the unshaded crop and source photograph. Archive identity status is preserved in the JSON.</p>', 1)
    (OUT/'index.html').write_text(page)
    print('Report ready:',OUT/'index.html',flush=True)

if __name__=='__main__':
    pairs=json.loads((OUT/'derived_pairs.json').read_text()) if (OUT/'selection_method.json').exists() else select()
    import derive_regional_pairs_20260927 as retrieval
    retrieval.OUT=OUT
    pairs=retrieval.fetch(pairs)
    prepare_views(pairs)
    render(pairs)
