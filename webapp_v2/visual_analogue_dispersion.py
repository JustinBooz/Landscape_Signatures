"""Package completed visual-analogue dispersion at original capture positions.

Retrieval chunks and broad-view drawing summaries never define the measurement.
The raw index and separate support diagnostics are retained for every capture.
"""
from __future__ import annotations
import argparse, gzip, html, json, shutil
from pathlib import Path
import numpy as np
import pandas as pd
try:
    from .plonk_homogeneity import MODEL, _binary, _json, _public_provenance, sha
except ImportError:
    from plonk_homogeneity import MODEL, _binary, _json, _public_provenance, sha

SOURCE=Path('/media/jubooz/DISK_4/visual_analogue_dispersion_20261013')
BASE='/atlas/visual_analogue_dispersion/'
METRIC='visual-analogue-dispersion-v1'
RADII=(1,5,20,50,100)
SCORES=tuple(f'dispersion_gt_{r}_km' for r in RADII)
DIAGNOSTICS=('mean_pair_distance_km','match_gain','mean_match_distance','reference_support_fraction',
             'effective_groups','known_group_fraction','k_sensitivity','support_fraction','intact_fraction')
MEASURES=SCORES+DIAGNOSTICS
PALETTE=[[90,63,139],[149,89,146],[217,111,89],[249,172,83],[255,241,170]]

def require_complete(source=SOURCE):
    source=Path(source);path=source/'NATIONAL.json';m=json.loads(path.read_text())
    if not(m.get('complete') and m.get('model')==MODEL and m.get('axes')==2112 and m.get('metric_id')==METRIC and m.get('files') and m.get('captures',0)>0):
        raise ValueError('Complete frozen-model visual analogue results are required')
    if sum(int(r['rows']) for r in m['files'])!=m['captures']:raise ValueError('Incomplete national row receipts')
    acceleration=source/'ACCELERATION.json'
    if acceleration.exists():
        execution=json.loads(acceleration.read_text())
        if execution.get('status')!='complete' or execution.get('original_inputs_sha256')!=m.get('identity_hash'):raise ValueError('Accelerated execution is incomplete or unbound')
    config=m.get('config',{})
    if config.get('default_k')!=32 or config.get('ks')!=[16,32,64] or config.get('default_radius_km')!=20 or config.get('radii_m')!=[1000,5000,20000,50000,100000]:raise ValueError('Unexpected analogue comparison settings')
    if sha(source/'INPUTS.json')!=m.get('identity_hash'):raise ValueError('National source binding changed')
    return m

def read_source(source):
    source=Path(source);m=require_complete(source);chunks=[]
    needed={'capture_id','capture_e','capture_n','source_code','supported','n_supported_views','independent_support_eligible','closest_id','closest_distance',*MEASURES}
    for item in m['files']:
        path=(source/item['file']).resolve()
        if not path.is_relative_to(source.resolve()) or sha(path)!=item['sha256']:raise ValueError('Analogue source receipt differs')
        f=pd.read_parquet(path).rename(columns={'e':'capture_e','n':'capture_n'})
        if len(f)!=item['rows'] or not needed.issubset(f.columns):raise ValueError('Incomplete analogue source columns: '+str(needed-set(f.columns)))
        chunks.append(f[sorted(needed)])
    f=pd.concat(chunks,ignore_index=True)
    if len(f)!=m['captures'] or f.capture_id.duplicated().any():raise ValueError('Capture identity/count mismatch')
    if not np.isfinite(f[['capture_e','capture_n']].to_numpy()).all():raise ValueError('Missing original coordinates')
    f['supported']=f.supported.fillna(False).astype(bool);good=f.loc[f.supported]
    a=good[list(SCORES)].to_numpy();diagnostics=good[list(DIAGNOSTICS)].to_numpy()
    bounded=good[['match_gain','reference_support_fraction','known_group_fraction','k_sensitivity','support_fraction','intact_fraction']].to_numpy()
    if not len(good) or not np.isfinite(a).all() or np.any(a<0) or np.any(a>1) or np.any(np.diff(a,axis=1)>1e-7):raise ValueError('Invalid dispersion curves')
    if not np.isfinite(diagnostics).all() or np.any(diagnostics<0) or np.any(bounded>1+1e-7):raise ValueError('Invalid analogue diagnostics')
    if f.capture_id.min()<0 or f.capture_id.max()>2**53-1:raise ValueError('Unsafe browser capture identity')
    return m,f

def summary(f):
    good=f.loc[f.supported]
    return dict(captures=len(f),supported=len(good),sums={k:float(good[k].sum()) for k in MEASURES},
                source_counts=[int((good.source_code==k).sum()) for k in range(8)],
                verified=int(good.independent_support_eligible.fillna(False).sum()))

def manifold_summary(target,f,stage,cell_source):
    cells=pd.read_parquet(cell_source,columns=['e','n','captures'])
    keys=np.floor(cells.e.to_numpy()/500).astype('i8')*10000+np.floor(cells.n.to_numpy()/500).astype('i8')
    capture_keys=np.floor(f.capture_e.to_numpy()/500).astype('i8')*10000+np.floor(f.capture_n.to_numpy()/500).astype('i8')
    if len(np.unique(keys))!=len(keys):raise ValueError('Non-unique 3D footprints')
    order=np.argsort(keys);p=np.searchsorted(keys[order],capture_keys)
    if np.any(p>=len(keys)) or not np.array_equal(keys[order][p],capture_keys):raise ValueError('Capture outside existing 3D footprints')
    ids=order[p];total=np.bincount(ids,minlength=len(cells));good=f.supported.to_numpy()
    if not np.array_equal(total,cells.captures.to_numpy()):raise ValueError('3D capture population changed')
    counts=np.bincount(ids[good],minlength=len(cells))
    columns=dict(scored_capture_count=counts.astype('<u4'),total_capture_count=total.astype('<u4'))
    for k in MEASURES:
        out=np.full(len(cells),np.nan,dtype='<f4');sums=np.bincount(ids[good],weights=f[k].to_numpy()[good],minlength=len(cells))
        np.divide(sums,counts,out=out,where=counts>0);columns['mean_'+k]=out
    rec=_binary(target,'manifold_summary.bin.gz',columns)
    for c in rec['layout'].values():c['shape']=[len(cells)]
    current=json.loads((stage/'atlas/current_manifold/MANIFOLD.json').read_text());ar=current['areas'];ap=stage/ar['url'].lstrip('/')
    if sha(ap)!=ar['sha256']:raise ValueError('Existing 3D geometry checksum differs')
    values=np.frombuffer(gzip.decompress(ap.read_bytes()),dtype='<f4').reshape(ar['shape'])
    if not np.array_equal(values[:,:3],cells.to_numpy().astype('<f4')):raise ValueError('Existing 3D geometry row order differs')
    rec.update(url=BASE+rec['file'],rows=len(cells),cell_source_sha256=sha(cell_source),areas_sha256=ar['sha256'],
               meaning='Equal-capture means in existing 3D display footprints; the heuristic remains measured per capture.')
    return rec


def package_examples(target,source,national):
    origin=source/'public_examples';data=json.loads((origin/'examples.json').read_text())
    if data.get('schema')!='visual-analogue-public-examples-v1' or data.get('binding_hashes',{}).get('model')!=MODEL:raise ValueError('Unexpected photographic example generation')
    if data['binding_hashes'].get('prepared')!=national['config']['preparation_sha256']:raise ValueError('Photographic and national reference preparations differ')
    for name in ('index.html','examples.json'):
        text=(origin/name).read_text()
        if any(x in text for x in ('/home/','/media/','capture_key','raw_member','embedding_file')):raise ValueError('Private locator in public photographs')
    files=['index.html','examples.json','Areal.woff2','overview.jpg']
    for row in data['examples']:
        rel=row['contact_sheet'];file=(origin/rel).resolve()
        if not file.is_relative_to(origin.resolve()) or not rel.startswith('images/') or sha(file)!=row['contact_sha256']:raise ValueError('Photographic contact identity differs')
        files.append(rel)
    out=target/'examples';records=[]
    for name in sorted(set(files)):
        dest=out/name;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(origin/name,dest)
        records.append(dict(file=name,sha256=sha(dest),bytes=dest.stat().st_size))
    return dict(url=BASE+'examples/',examples=len(data['examples']),captures=data['photographs']['distinct_captures'],views=data['photographs']['views'],
                binding_hashes=data['binding_hashes'],selection=data['selection'],files=records)


def add_report_figures(stage,source=SOURCE):
    stage,source=Path(stage),Path(source);target=stage/'atlas/visual_analogue_dispersion';report=source/'report'
    if not (report/'SUMMARY.json').is_file():return None
    summary=json.loads((report/'SUMMARY.json').read_text());m=json.loads((target/'DISPERSION.json').read_text())
    if not(summary.get('complete') and summary.get('point_preservation') and summary.get('all_captures')==m['captures'] and summary.get('scored_captures')==m['supported']):raise ValueError('Completed figure population differs from the map')
    for r in (5,20,50):
        q=summary['quantiles'][f'dispersion_gt_{r}_km']
        if not np.allclose([q[1],q[5]],m['display']['colour_domains'][str(r)],rtol=0,atol=1e-10):raise ValueError('Figure colour range differs from the map')
    evidence=target/'evidence';records=[]
    for name in ('national.png','cities.png'):
        origin=report/name;dest=evidence/name
        if origin.stat().st_size>25*1024**2:raise ValueError('Figure exceeds delivery limit')
        shutil.copy2(origin,dest);records.append(dict(file=name,sha256=sha(dest),bytes=dest.stat().st_size))
    receipt=dict(complete=True,metric_id=METRIC,model=MODEL,manifest_sha256=sha(target/'DISPERSION.json'),source_summary_sha256=sha(report/'SUMMARY.json'),
        captures=m['captures'],supported=m['supported'],files=records,
        interpretation='Original photographed positions. National contrast ranges stay fixed across locations; transparency follows retained image support. Scores only blend within screen pixels.')
    _json(evidence/'FIGURES.json',receipt)
    page=evidence/'index.html';text=page.read_text()
    section='<section id="evidence-maps"><h2>Across Switzerland</h2><figure style="margin:0"><a href="national.png"><img src="national.png" alt="Original photograph locations across Switzerland, showing visual analogue dispersion at 5, 20 and 50 km" style="display:block;width:100%;height:auto"></a><figcaption>Original photographed locations, with separate comparisons at 5, 20 and 50 km. Each colour range is fixed nationally; faint points have less retained image support. Open the figure to inspect it at full size.</figcaption></figure><h2>The same measure in four cities</h2><figure style="margin:0"><a href="cities.png"><img src="cities.png" alt="Zürich, Winterthur, Bern and Geneva in 15 km frames, using the same national 20 km dispersion colour range" style="display:block;width:100%;height:auto"></a><figcaption>Four 15 km city frames use the same 20 km comparison and national colour range. Geographic sampling gaps remain blank.</figcaption></figure><p><a href="FIGURES.json">Figure provenance</a></p></section>'
    if 'id="evidence-maps"' not in text:text=text.replace('<h2>Read the map colours</h2>',section+'<h2>Read the map colours</h2>')
    text=text.replace('max-width:800px','max-width:1400px').replace('h1,h2{font-weight:500}','h1,h2{font-weight:500}p,figcaption{max-width:900px}figcaption{font-size:14px;color:#bdbdbd;margin:12px 0 24px}')
    page.write_text(text)
    return receipt

def package(stage,source=SOURCE,*,include_examples=True,tile_m=20000,max_points=100000,cells=Path('/media/jubooz/DISK_4/multilevel_maps_500m_20261009/cells.parquet')):
    stage,source=Path(stage),Path(source);national,f=read_source(source);target=stage/'atlas/visual_analogue_dispersion';target.mkdir(parents=True,exist_ok=True)
    f['_te']=np.floor(f.capture_e/tile_m).astype('i8');f['_tn']=np.floor(f.capture_n/tile_m).astype('i8')
    records=[];coordinate_error=0.
    for (te,tn),tile in f.groupby(['_te','_tn'],sort=True):
        tile=tile.sort_values('capture_id')
        for start in range(0,len(tile),max_points):
            p=tile.iloc[start:start+max_points];xy=p[['capture_e','capture_n']].to_numpy('f8');display=xy.astype('<f4');good=p.supported.to_numpy()
            coordinate_error=max(coordinate_error,float(np.abs(xy-display).max()))
            cols={'capture_id':p.capture_id.to_numpy('<f8'),'closest_id':p.closest_id.where(good,-1).to_numpy('<f8'),'e':display[:,0],'n':display[:,1]}
            cols.update({k:p[k].where(good).to_numpy('<f4') for k in (*MEASURES,'closest_distance')})
            cols.update(supported=good.astype('<u4'),source_code=p.source_code.to_numpy('<i4'),
                        n_supported_views=p.n_supported_views.to_numpy('<u4'),verified_acquisition=p.independent_support_eligible.fillna(False).to_numpy('<u4'))
            rec=_binary(target,f'points_{te}_{tn}_{start//max_points}.bin.gz',cols)
            rec.update(points=len(p),supported=int(good.sum()),bounds=[float(np.minimum(xy,display)[:,0].min()),float(np.minimum(xy,display)[:,1].min()),float(np.maximum(xy,display)[:,0].max()),float(np.maximum(xy,display)[:,1].max())],summary=summary(p));records.append(rec)
    good=f.loc[f.supported,['capture_e','capture_n',*SCORES,'capture_id','support_fraction']].copy()
    good['_e']=np.floor(good.capture_e/50).astype('i8');good['_n']=np.floor(good.capture_n/50).astype('i8')
    agg={'e':('capture_e','mean'),'n':('capture_n','mean'),'count':('capture_id','size'),'support_fraction':('support_fraction','mean')}
    agg.update({k:(k,'mean') for k in SCORES});overview=good.groupby(['_e','_n'],sort=True).agg(**agg).reset_index(drop=True);overviews=[]
    for start in range(0,len(overview),250000):
        p=overview.iloc[start:start+250000];cols={k:p[k].to_numpy('<f4') for k in ('e','n',*SCORES,'support_fraction')};cols['count']=p['count'].to_numpy('<u4')
        rec=_binary(target,f'overview_{start:07d}.bin.gz',cols);rec['points']=len(p);overviews.append(rec)
    colour_domains={str(r):np.quantile(f.loc[f.supported,f'dispersion_gt_{r}_km'].to_numpy(),[.02,.98]).tolist() for r in RADII}
    m=dict(schema='visual-analogue-dispersion-field-v1',complete=True,metric_id=METRIC,model=MODEL,axes=2112,crs='EPSG:2056',
           captures=len(f),supported=int(f.supported.sum()),reference_count=national.get('reference_count'),radii_km=list(RADII),default_radius_km=20,
           palette_stops_rgb=PALETTE,parts=records,summary=summary(f),
           overview=dict(parts=overviews,spacing_m=50,captures=int(overview['count'].sum()),use='Rendering only when 50 m is subpixel; means of individual scores.'),
           storage=dict(tile_m=tile_m,max_points=max_points,meaning='Retrieval chunks, not geographic estimates.'),
           display=dict(scale='Raw index 0–1. Atlas colours use a fixed national linear contrast stretch per comparison distance; 3D height stays raw.',homogeneity='H(r)',uniqueness='1-H(r)',max_coordinate_error_m=coordinate_error,
                        colour_domains=colour_domains,colour_percentiles=[2,98],colour_population='All supported national captures, one weight per capture.',
                        colour_transform='Linear between national 2nd and 98th percentile values; values outside use endpoint colours. Uniqueness domain is [1-high,1-low]. Fixed for every viewport; not a percentile-rank score.',
                        support='Opacity follows retained image support separately; it does not multiply the index.'),
           measurement=dict(formula='H(r) = acquisition-group-balanced share of analogue-pair distances greater than r',
             neighbours=32,comparison_neighbours=[16,32,64],
             interpretation='Geographic dispersion of the closest same-view-format photographs in the existing full visual representation.',
             limits='A descriptive heuristic, not a geographic posterior, human-validated sameness, or historical change. Matching format does not remove all capture and support effects.',
             aggregation='Equal-capture means of individual indices.'),
           provenance=_public_provenance(dict(source_receipt_sha256=sha(source/'NATIONAL.json'),identity_hash=national.get('identity_hash',national.get('identity')),config=national.get('config'),
             packager_sha256=sha(__file__),evidence_url=BASE+'evidence/')),
           checks=dict(all_captures_preserved=sum(r['points'] for r in records)==len(f),unique_capture_ids=True,bounded_monotone_curves=True,binary_roundtrip=True,missing_remains_missing=True))
    m['manifold_summary']=manifold_summary(target,f,stage,cells)
    if include_examples:m['photographic_examples']=package_examples(target,source,national)
    _json(target/'DISPERSION.json',m)
    evidence=target/'evidence';evidence.mkdir(exist_ok=True)
    (evidence/'index.html').write_text('''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Visual analogues · calculation</title><style>@font-face{font-family:Areal;src:url(/assets/fonts/Areal.woff2) format("woff2");font-display:swap}body{margin:5vw auto;padding:0 24px;max-width:800px;background:#000;color:#eee;font:17px/1.65 Areal,Arial,sans-serif}a{color:#ffd99b}h1,h2{font-weight:500}code{color:#ffd99b}</style><a href="/#/atlas?layers=current-resemblance">← Atlas</a><h1>How widely does this appearance recur?</h1><p>For each capture, the existing landscape representation identifies its closest photographic analogues with the same number of supported views. The comparison keeps all 2,112 measured coordinates. No new model is trained. The reference bank retains up to 262,144 original captures selected across 250 m geographic and supported-view-count sampling strata. This balances coverage and computation; the strata do not become scoring cells. Retrieval approximates an exhaustive search of the corpus.</p><p>The index measures how often pairs of these analogues lie farther apart than the chosen distance, giving acquisition groups balanced influence. Higher homogeneity means geographically dispersed look-alikes; higher uniqueness means more geographically concentrated look-alikes. A score of 0.7 is a weighted pair share, not a 70% probability of visual equivalence.</p><h2>Read the map colours</h2><p>The index itself remains on its original 0–1 scale. For legibility, Atlas colours stretch linearly between the national 2nd and 98th percentile values at each comparison distance. Values beyond those endpoints share the endpoint colours. The legend shows the actual index values, and this mapping stays fixed at every zoom and location. It is a display contrast adjustment, not conversion to percentile ranks. The 3D height still uses the raw index.</p><p><a href="../examples/">Inspect photographed examples →</a></p><h2>Strength and support remain visible</h2><p>A broad spread of weak matches is not persuasive evidence of homogeneity. The popup separately reports squared-distance match gain relative to reference photographs, the retained image support, acquisition groups and unresolved captures and sensitivity to using 16 or 64 instead of 32 analogues.</p><p>The default distance is 20 km. Distances and analogue counts are explicit comparison settings, not discovered boundaries. The index is specific to the available Swiss reference photographs. It does not establish historical homogenization or agreement with human perception.</p><p>Photographs are drawn at their recorded positions. Nearby points blend only on screen; lower retained image support makes points more transparent without changing their score. The 3D field averages individual scores within its existing display footprints. Unsupported values remain blank.</p><p><a href="../DISPERSION.json">Complete calculation and delivery record</a></p></html>''')
    add_report_figures(stage,source)
    return m

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--stage',type=Path,required=True);p.add_argument('--source',type=Path,default=SOURCE);a=p.parse_args();m=package(a.stage,a.source)
    print(json.dumps({k:m[k] for k in ('schema','captures','supported','reference_count')}))
