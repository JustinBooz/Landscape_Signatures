"""Twenty score-selected observations per displayed direction; no visual selection."""
from pathlib import Path
import sys,json,os,html,shutil,math
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor,as_completed
from types import SimpleNamespace
import numpy as np
import pandas as pd
import geopandas as gpd
import pyarrow.parquet as pq
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import derive_global_axis_pairs_20260927 as old
ROOT=old.ROOT;BASE=old.BASE;PREV=old.OUT;OUT=PREV/'examples'
OUT.mkdir(exist_ok=True);(OUT/'images').mkdir(exist_ok=True)
sys.path.insert(0,str(ROOT/'graph_pipeline'))
def clean(v):
    if isinstance(v,dict):return {k:clean(x) for k,x in v.items()}
    if isinstance(v,(list,tuple)):return [clean(x) for x in v]
    if hasattr(v,'item'):v=v.item()
    if isinstance(v,float) and not math.isfinite(v):return None
    return v
def save(n,v): (OUT/n).write_text(json.dumps(clean(v),indent=2,ensure_ascii=False,allow_nan=False,default=str))
def select():
    pairs=json.loads((PREV/'derived_pairs.json').read_text());scores=np.load(old.SCORE,mmap_mode='r')
    covered=(np.load(BASE/'external_evidence/biogeo_6/membership.npz')['image_bits']>>np.uint64(63)).astype(bool)
    records=[]
    # Prior full scan established exact target matches for every pole. Select ten smallest hashes among all exact matches.
    pools={(p['direction'],s['target_percentile']):[] for p in pairs for s in p['sides']}
    targets={(p['direction'],s['target_percentile']):s['target_score'] for p in pairs for s in p['sides']}
    counts=dict.fromkeys(pools,0);axes=[p['direction'] for p in pairs]
    for start in range(0,len(scores),131072):
        rows=np.flatnonzero(covered[start:start+131072])+start
        vals=np.asarray(scores[start:start+131072,np.array(axes)-1],np.float32)[rows-start]
        for j,d in enumerate(axes):
            for q in (5,95):
                key=(d,q);hits=rows[vals[:,j]==targets[key]];counts[key]+=len(hits)
                if len(hits):
                    candidates=np.concatenate([np.asarray(pools[key],dtype=np.int64),hits]);pools[key]=candidates[np.argsort(old.mix(candidates),kind='stable')[:10]].tolist()
        if start//131072%24==0:print('Scanned',start+len(vals),flush=True)
    for p in pairs:
        sides=[]
        for prev in p['sides']:
            key=(p['direction'],prev['target_percentile']);assert len(pools[key])==10 and pools[key][0]==prev['compact_global_index']
            for rank,row in enumerate(pools[key],1):
                sides.append(dict(direction=key[0],target_percentile=key[1],target_score=targets[key],actual_score=float(scores[row,key[0]-1]),absolute_score_error=0,compact_global_index=row,tie_hash=int(old.mix(np.array([row]))[0]),exact_distance_ties=counts[key],rank=rank,label=('L' if key[1]==5 else 'H')+f'{rank:02d}'))
        p['sides']=sides;records.extend(sides)
    save('selection_before_metadata.json',records)
    ids=sorted({s['compact_global_index'] for s in records})
    cols=['global_index','original_global_index','image_uid','image_id','sample_key','image_type','embedding_file','source','lat','lon','capture_date','lv95_easting','lv95_northing']
    meta=pq.read_table(old.MAN,columns=cols,filters=[('global_index','in',ids)]).to_pandas()
    original=np.load(ROOT/'graph_pipeline/outputs_v2_vitl_maskaware_regionmean_geometry/original_row.npy',mmap_mode='r')
    assert np.array_equal(original[meta.global_index],meta.original_global_index)
    retained=np.load(ROOT/'graph_pipeline/outputs_v2_vitl_exterior_mask_v1_20260925/retained_regions.npy',mmap_mode='r')
    meta['retained_regions']=retained[meta.original_global_index].astype(int)
    pts=gpd.GeoDataFrame(meta,geometry=gpd.points_from_xy(meta.lv95_easting,meta.lv95_northing),crs=2056)
    mun=gpd.read_file(ROOT/'geodata/LABES/labes_36_zersiedlung/LABES_36_GIS/LABES_36_Zersiedlung_2018.gdb',layer='Zersiedlung_2018_Gemeinde')[['name','geometry']].set_crs(2056,allow_override=True)
    pts=gpd.sjoin(pts,mun,how='left',predicate='intersects').drop(columns='index_right').drop_duplicates('global_index')
    bio=readbio()[['DERegionNa','DEBioBedeu','geometry']]
    pts=gpd.sjoin(pts,bio,how='left',predicate='intersects').drop(columns='index_right').drop_duplicates('global_index')
    lookup=pts.drop(columns='geometry').set_index('global_index').to_dict('index')
    for s in records:s['image']=lookup[s['compact_global_index']]
    save('examples.json',pairs)
    save('method.json',dict(selection='For each previously displayed global direction, take the ten smallest SplitMix64(compact row) hashes among all Swiss-covered observations exactly matching the stored global q5 or q95 score. Previous exhaustive selection established zero minimum distance and all previous winners remain rank 1. IDs frozen before metadata joins or photograph retrieval.',eligible_images=int(covered.sum()),directions=axes,examples_per_direction=20,examples_per_pole=10,limitations='Reporting sample at two score targets, not independent sites, geographic stratification, multivariate medoids or complete pole distributions. No semantic, source, season or photographic-quality screening. Float16 ties are sampled deterministically. Map labels describe camera locations, not photograph content.',parent_method=str(PREV/'selection_method.json'),script_sha256=old.sha(__file__)))
    return pairs

def readbio():return gpd.read_file('zip://'+str(ROOT/'geodata/reference_typologies/biogeographic_regions_opal/biogeographische_regionen_2056.shp.zip')+'!N2020_Revision_BiogeoRegion.shp').set_crs(2056,allow_override=True)
def fetch(pairs):
    from corpus_tars import open_tar,member_name
    prior={s['compact_global_index']:s['photograph'] for p in json.loads((PREV/'derived_pairs.json').read_text()) for s in p['sides']}
    checkpoint=OUT/'retrieval.json';done=json.loads(checkpoint.read_text()) if checkpoint.exists() else {}
    groups=defaultdict(list)
    for p in pairs:
        for s in p['sides']:
            row=s['compact_global_index'];m=s['image'];dest=OUT/'images'/f'{m["original_global_index"]}.jpg'
            if str(row) in done:continue
            if row in prior:done[str(row)]=prior[row];continue
            cached=ROOT/'v2_data/caption_campaign/targeted/release_20260927/images'/f'{m["image_uid"]}.jpg'
            if cached.exists():
                shutil.copyfile(cached,dest);done[str(row)]=dict(path=str(dest),status='existing canonical-UID release image',source=str(cached),sha256=old.sha(dest))
            else:groups[m['embedding_file']].append(s)
    save('retrieval.json',done)
    with ProcessPoolExecutor(max_workers=4) as ex:
        futures=[ex.submit(fetch_group,item) for item in groups.items()]
        for future in as_completed(futures):
            done.update(future.result());save('retrieval.json',done);print('Retrieved',len(done),flush=True)
    for p in pairs:
        for s in p['sides']:s['photograph']=done[str(s['compact_global_index'])]
    old.OUT=OUT;old.prepare_views(pairs);save('examples.json',pairs);(OUT/'derived_pairs.json').unlink(missing_ok=True)

def fetch_group(item):
    from corpus_tars import open_tar,member_name
    emb,ss=item;wanted={member_name(SimpleNamespace(**s['image'])):s for s in ss};result={}
    tar,path,status=open_tar(embedding_file=emb,stream=True)
    with tar:
        for member in tar:
            if member.name not in wanted:continue
            s=wanted.pop(member.name);dest=OUT/'images'/f'{s["image"]["original_global_index"]}.jpg';dest.write_bytes(tar.extractfile(member).read())
            result[str(s['compact_global_index'])]=dict(path=str(dest),status=status,archive=str(path),member=member.name,sha256=old.sha(dest))
            if not wanted:break
    assert not wanted,(emb,list(wanted));return result

def concept_panel(direction,percentile):
    object_id=f'd{direction}{"-" if percentile==5 else "+"}'
    concepts=pd.read_parquet(BASE/'concept_atlas/concepts.parquet')
    phrases=pd.read_parquet(BASE/'concept_atlas/concept_phrases.parquet')
    selected=concepts[concepts.object==object_id]
    esc=lambda v:html.escape(str(v),quote=True)
    def num(v):return f'{v:.3g}' if isinstance(v,(float,int)) and math.isfinite(v) else 'not available'
    chips=[];details=[]
    for _,c in selected.iterrows():
        label=c.wording or 'No resolved wording';status=c.naming
        chips.append(f'<a class="concept {esc(status)}" href="#{esc(c.concept_id)}">{esc(label)} <small>({esc(status)})</small></a>')
        terms=phrases[phrases.concept_id==c.concept_id]
        rows=''.join(f'<tr><td>{esc(t.phrase)}</td><td>{num(t.lift)}</td><td>{num(t.ci_lo)}–{num(t.ci_hi)}</td><td>{num(t.n_in)}</td><td>{esc(t.source)}</td></tr>' for _,t in terms.iterrows())
        details.append(f'<details id="{esc(c.concept_id)}"><summary><b>{esc(label)}</b> · {esc(status)} · max phrase lift {num(c.max_lift)}</summary><p>{esc(c.reason or "No qualification recorded in the source table.")}<br>Split-half agreement: {esc(c.split_half)}; sources agreeing: {num(c.sources_agree)}/{num(c.sources_with_data)}; Molmo2 replicate lift: {num(c.model_replicate_lift)}; Gemma parent-store lift: {num(c.gemma_parent_lift)}.<br>Counterexample share: {num(c.counterexample_share)}; missing-mention share: {num(c.missing_share)}.</p><p>Stored phrase group: {esc(c.phrases)}</p><div class="tablewrap"><table><thead><tr><th>Measured phrase</th><th>Lift</th><th>Stored interval</th><th>In-pole count</th><th>Evidence source</th></tr></thead><tbody>{rows}</tbody></table></div></details>')
    return '<section class="language"><h3>Measured words and concept groups</h3><p>These are existing campaign associations for this axis pole, not captions of the twenty selected photographs. Wording, phrase grouping and the automated “named / qualified / unresolved” status are carried over verbatim; “named” does not guarantee a correct or exclusive landscape interpretation. Geographical names and questionable groups are retained for inspection.</p><div class="chips">'+''.join(chips)+'</div><details><summary>Inspect all concept evidence and original phrases</summary>'+''.join(details)+'</details><p><a href="'+os.path.relpath(BASE/f'concept_atlas/objects/{object_id}.html',OUT)+'">Original concept atlas: supporting, counterexample and missing-mention photographs</a></p></section>'

def render(pairs):
    bio=readbio();colors=['#d3c598','#e5dcab','#abc9b9','#c4b2c9','#abbdd5','#d9b598'];palette={f'R{i+1}':v for i,v in enumerate(colors)}
    e=lambda x:html.escape('Not available' if x is None or isinstance(x,float) and not math.isfinite(x) else str(x));rel=lambda p:os.path.relpath(p,OUT)
    css='body{background:#f5f5ed;color:#233c36;font:16px/1.6 Arial;margin:0}main{max-width:1400px;margin:auto;padding:30px}h1,h2{font-family:Georgia;font-weight:400}a{color:#176b58}.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(230px,1fr));gap:16px}.overview{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,500px),1fr));gap:20px}.card{background:white;padding:12px;scroll-margin-top:20px}.card img{width:100%}.meta{font-size:12px}.language{background:#e8eee3;padding:18px;margin:18px 0}.chips{display:flex;flex-wrap:wrap;gap:7px}.concept{padding:4px 9px;background:white;border:1px solid #c7d7c7;border-radius:3px}.qualified{border-color:#bc9b55}.unresolved{border-color:#b47373}details{padding:9px 0}summary{cursor:pointer}.tablewrap{overflow-x:auto}table{border-collapse:collapse;font-size:12px}td,th{padding:6px;border-bottom:1px solid #cad4c5;text-align:left}.map{width:100%;max-width:1100px}.note{padding:20px;background:#e3eadc}nav{display:flex;gap:18px;flex-wrap:wrap}'
    def page(title,body):return f'<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>{title}</title><style>{css}</style><main>{body}</main></html>'
    ordered=sorted(pairs,key=lambda p:(p['geographic_rank'] is None,p['geographic_rank'] or p['direction']))
    cards=[]
    for p in ordered:
        d=p['direction'];fig,ax=plt.subplots(figsize=(13,8))
        bio.plot(ax=ax,color=bio.RegionName.map(palette),edgecolor='white',linewidth=.5)
        low={s['rank']:s for s in p['sides'] if s['target_percentile']==5}
        high={s['rank']:s for s in p['sides'] if s['target_percentile']==95}
        for rank in range(1,11):
            a=low[rank]['image'];b=high[rank]['image']
            ax.plot([a['lv95_easting'],b['lv95_easting']],[a['lv95_northing'],b['lv95_northing']],color='#526963',ls=':',lw=1.1,alpha=.65,zorder=2,label='Same-rank display pair (L01–H01, etc.)' if rank==1 else None)

        for q,color,marker in [(5,'#176a86','o'),(95,'#aa304c','^')]:
            ss=[s for s in p['sides'] if s['target_percentile']==q];x=[s['image']['lv95_easting'] for s in ss];y=[s['image']['lv95_northing'] for s in ss]
            ax.scatter(x,y,c=color,marker=marker,s=55,edgecolors='white',linewidth=.8,zorder=4,label=f'{"L" if q==5 else "H"}: q{q} score target')
            for k,(xx,yy,s) in enumerate(zip(x,y,ss)):
                ax.annotate(s['label'],(xx,yy),xytext=(5,7 if k%2==0 else -14),textcoords='offset points',fontsize=8,color=color,fontweight='bold',bbox=dict(facecolor='white',alpha=.8,edgecolor='none',pad=1),zorder=5)
        from matplotlib.patches import Patch
        handles,labels=ax.get_legend_handles_labels()
        names_en=['Jura','Plateau','Northern Alps','Western Central Alps','Eastern Central Alps','Southern Alps']
        handles += [Patch(facecolor=c,label=n) for c,n in zip(colors,names_en)]
        ax.legend(handles=handles,loc='upper left',ncol=2,fontsize=8);ax.set_title(f'Direction {d} · 20 score-selected camera locations',loc='left',fontsize=17,pad=16);ax.set_xlabel('Easting · EPSG:2056');ax.set_ylabel('Northing · EPSG:2056');ax.ticklabel_format(style='plain');ax.spines[['top','right']].set_visible(False)
        names=bio.groupby('RegionName').DERegionNa.first();fig.text(.1,.025,'Background: '+ ' · '.join(str(names[k]) for k in sorted(names.index)),fontsize=9)
        fig.tight_layout(rect=[0,.04,1,1])
        # Move text only; never jitter the measured camera coordinates.
        fig.canvas.draw();renderer=fig.canvas.get_renderer();occupied=[]
        from matplotlib.transforms import Bbox
        annotations=list(ax.texts)
        points=[ax.transData.transform(a.xy) for a in annotations]
        marker_boxes=[Bbox.from_bounds(x-6,y-6,12,12) for x,y in points]
        for a in annotations:
            found=False
            for radius in (10,20,32,46,62):
                for dx,dy in ((radius,radius),(radius,-radius),(-radius,radius),(-radius,-radius),(0,radius),(0,-radius)):
                    a.set_position((dx,dy));a.set_ha('left' if dx>0 else 'right' if dx<0 else 'center');a.set_va('center')
                    box=a.get_window_extent(renderer).expanded(1.12,1.35)
                    if not any(box.overlaps(b) for b in occupied+marker_boxes):found=True;break
                if found:break
            occupied.append(box)
            ax.annotate('',xy=a.xy,xytext=a.get_position(),textcoords='offset points',arrowprops=dict(arrowstyle='-',color=a.get_color(),lw=.45),zorder=3)
        fig.savefig(OUT/f'd{d:03d}_locations.svg');fig.savefig(OUT/f'd{d:03d}_locations.png',dpi=140);plt.close(fig)
        r=p['statistics'];body=f'<a href="index.html">All directions</a> · <a href="../../index.html#pairs">Research synthesis</a><h1>Direction {d}: twenty observations</h1><p>Moran I at 5 km: {r["morans_i_5km"]:.3f} · token variance: {r["individual_variance_fraction"]:.2%} · spatial split cosine: {r["split_half_matched_cos"]:.3f}</p><p>Ten at each score target. Labels link each camera location to its photograph below. Dotted lines connect L01 to H01, L02 to H02, and so on, using the existing deterministic selection ranks. These are display pairings, not nearest-neighbor matches, routes, or additional analytical results. Map proximity is not a selection criterion; repeated places and capture effects are retained.</p><a href="d{d:03d}_locations.svg"><img class="map" src="d{d:03d}_locations.svg"></a>'
        for q in (5,95):
            body+=f'<h2>{"Low" if q==5 else "High"}-score pole · q{q}</h2>'+concept_panel(d,q)+'<div class="grid">'
            for s in [s for s in p['sides'] if s['target_percentile']==q]:
                m=s['image'];ph=s['photograph'];body+=f'<article class="card" id="{s["label"]}"><h3>{s["label"]} · {e(m.get("name"))}</h3><a href="{e(rel(ph["mask_view"]))}"><img loading="lazy" src="{e(rel(ph["mask_view"]))}" alt="d{d} {s["label"]}, excluded cells shaded"></a><p class="meta">{e(m.get("DERegionNa"))} · {e(m.get("DEBioBedeu"))}<br>{e(m["source"])} · {e(m["capture_date"])}<br>Score {s["actual_score"]:+.6f} · {m["retained_regions"]}/64 cells retained<br>Original ID {m["original_global_index"]} · compact {s["compact_global_index"]}<br>LV95 {m["lv95_easting"]:.0f}, {m["lv95_northing"]:.0f}<br><a href="{e(rel(ph["score_view"]))}">Unshaded crop</a> · <a href="{e(rel(ph["path"]))}">Source photograph</a></p></article>'
            body+='</div>'
        body+=f'<p><a href="{rel(BASE/f"direction_atlas_r1024/maps/d{d:03d}.png")}">Full geographic score field</a> · <a href="{rel(BASE/f"concept_atlas/objects/d{d}-.html")}">Low-pole measured concepts</a> · <a href="{rel(BASE/f"concept_atlas/objects/d{d}+.html")}">High-pole measured concepts</a></p>'
        (OUT/f'd{d:03d}.html').write_text(page(f'Direction {d} examples',body))
        cards.append(f'<article class="card"><h2><a href="d{d:03d}.html">Direction {d} → 20 photographs</a></h2><p>Geographic rank {p["geographic_rank"] or "outside top ten"} · variance order {d}<br>Moran I {r["morans_i_5km"]:.3f} · variance {r["individual_variance_fraction"]:.2%}</p><a href="d{d:03d}.html"><img loading="lazy" src="d{d:03d}_locations.svg"></a></article>')
    intro='<a href="../../index.html#pairs">Research synthesis</a> · <a href="../index.html">Original computed pairs</a><h1>Global directions: 320 observations, mapped.</h1><p>Twenty examples for each of the 16 displayed directions: ten at the low-score pole and ten at the high-score pole. Two complete map sections show the ten geographically strongest directions and the ten leading directions by explained variance. Four directions belong to both lists and use the same observations in both sections.</p><div class="note">Selection extends the accepted pairs: choose the ten lowest fixed row hashes among all exact q5/q95 score matches in 14,405,011 Swiss-covered eligible images. Every previous pole photograph remains number 01. Dotted lines connect equal selection ranks (L01–H01, etc.) for display only, without a new geographic matching claim. Each direction page also reports both poles’ measured words, concept groups and evidence. Names and biogeographic labels were joined afterwards. No visual substitutions were made.<br>These samples reveal diversity at two scores; they are not independent geographic replicates or complete descriptions of either pole. Geographic coherence does not establish biogeographic meaning. Excluded cells are shaded. Background colors show the six biogeographic regions, used only for orientation. Missing polygon labels are reported as unavailable; their coordinates and photographs are retained.</div>'
    by_direction={p['direction']:card for p,card in zip(ordered,cards)}
    geo=[p for p in ordered if p['geographic_rank']]
    variance=sorted([p for p in pairs if p['variance_rank']],key=lambda p:p['variance_rank'])
    variance_cards=''.join(by_direction[p['direction']] for p in variance)
    navigation='<nav><a href="#geographic">Geographic coherence</a><a href="#variance">Explained variance · directions 1–10</a><a href="variance.html">Dedicated variance map page</a></nav>'
    maps='<h2 id="geographic">Geographically coherent directions</h2><div class="overview">'+''.join(by_direction[p['direction']] for p in geo)+'</div><h2 id="variance">Leading global axes by explained variance</h2><p>All ten directions are shown in variance order, including those also present above. Each map uses the same twenty fixed observations, connecting lines and links to words, concepts and photographs.</p><div class="overview">'+variance_cards+'</div>'
    (OUT/'index.html').write_text(page('Mapped global direction examples',intro+navigation+maps+'<p><a href="examples.json">All identities and scores</a> · <a href="method.json">Reproducible selection method</a></p>'))
    (OUT/'variance.html').write_text(page('Leading global axes by explained variance · maps','<a href="../../index.html#pairs">Research synthesis</a> · <a href="index.html">Both map orders</a><h1>Leading global axes by explained variance</h1><p>Directions 1–10, in descending explained-variance order. Each map shows ten low-score and ten high-score observations. Dotted lines join equal selection ranks for display; they are not geographic matches. Open a direction for its measured words, concept evidence and twenty photographs.</p><div class="overview">'+variance_cards+'</div>'))

if __name__=='__main__':
    pairs=json.loads((OUT/'examples.json').read_text()) if (OUT/'examples.json').exists() else select()
    fetch(pairs);render(pairs)
    from rebase_axis_sample_maps_20260929 import field_image,maps
    maps(field_image())
    print('COMPLETE',OUT/'index.html',flush=True)
