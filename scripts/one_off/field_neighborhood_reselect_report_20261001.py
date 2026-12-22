"""Inspectable neighborhood-selected atlas and cross-axis co-occurrence evidence."""
from pathlib import Path
from types import SimpleNamespace
import json,html,hashlib
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from bs4 import BeautifulSoup
import field_location_atlas_20261001 as atlas
from field_neighborhood_reselect_20261001 import O,OLD,RADII,ROLES

def run():
    cfg=json.loads((O/'configuration.json').read_text());axes=cfg['axes'];p=pd.read_parquet(O/'parents.parquet');raw=np.load(O/'parent_features.npy',mmap_mode='r');xy=p[['lv95_easting','lv95_northing']].to_numpy();tree=cKDTree(xy)
    nominations=json.loads((O/'selection_before_retrieval.json').read_text());ints=json.loads((O/'intersections.json').read_text());loc=pd.read_parquet(O/'locations.parquet').set_index('parent_key');anchors=pd.read_parquet(O/'anchor_selections.parquet');views=pd.read_parquet(O/'candidate_views.parquet');ranks=pd.read_parquet(O/'all_axis_evidence.parquet').set_index('direction');stats=pd.read_parquet(O/'cross_axis_combinations.parquet')
    loc['name']=loc['name'].fillna('Municipality unresolved')
    density={0:np.ones(len(p),np.float32),25:np.load(O/'density_weights.npy')}
    for b in [10,50]:
        path=O/f'density_weights_{b}m.npy'
        if not path.exists():np.save(path,(1/tree.query_ball_point(xy,b,return_length=True,workers=8)).astype(np.float32))
        density[b]=np.load(path)
    selected=sorted({x['parent_index'] for x in nominations});evidence={};rows=[];neighbors={}
    neighborhood_maps={r:np.load(O/f'neighborhood_{r}m.npy',mmap_mode='r') for r in RADII}
    for g in selected:
        evidence[g]={}
        for r in RADII:
            ids=np.array(tree.query_ball_point(xy[g],r));ids=ids[ids!=g];neighbors[g,r]=ids
            for b,w in density.items():
                z=np.average(raw[ids],weights=w[ids],axis=0).reshape(len(axes),5)
                if b==25:
                    stored=neighborhood_maps[r][g];expected=(stored[:5*len(axes)]/stored[-4]).reshape(len(axes),5)
                    assert np.allclose(z,expected,rtol=3e-4,atol=3e-5),(g,r,float(np.max(np.abs(z-expected))))
                evidence[g,r,b]=z
                for j,a in enumerate(axes):rows.append(dict(parent_index=g,direction=a,radius_m=r,density_bandwidth_m=b,other_parents=len(ids),distinct_coordinates=len(np.unique(xy[ids],axis=0)),low_fraction=z[j,0],middle_fraction=z[j,1],high_fraction=z[j,2],mean=z[j,3],view_sd=float(np.sqrt(max(0,z[j,4]-z[j,3]**2)))))
    pd.DataFrame(rows).to_parquet(O/'selected_neighborhood_sensitivity.parquet',index=False)
    # Joint expression in the SAME recorded views, not just overlapping marginal neighborhoods.
    frame=pd.read_parquet(OLD/'panoramic_view_frame.parquet');codes,keys=pd.factorize(atlas.parent_keys(frame),sort=True);assert np.array_equal(keys,p.parent_key.to_numpy());order=np.argsort(codes,kind='stable');counts=np.bincount(codes);ptr=np.r_[0,np.cumsum(counts)]
    score={a:frame[f'd{a}'].to_numpy() for a in axes}
    def band(v,a,role):
        q=ranks.loc[a];return v<=q.q10 if role=='low' else v>=q.q90 if role=='high' else (v>=q.q25)&(v<=q.q75)
    joint=[]
    for it in ints:
        g=it['candidate_parent_index'];a,b=it['axis_a'],it['axis_b'];ra,rb=it['band_a'],it['band_b']
        for r in RADII:
            ids=neighbors[g,r];vi=np.concatenate([order[ptr[k]:ptr[k+1]] for k in ids]);hit=band(score[a][vi],a,ra)&band(score[b][vi],b,rb)
            starts=np.r_[0,np.cumsum(counts[ids])[:-1]];fractions=np.add.reduceat(hit.astype(float),starts)/counts[ids]
            for bw,w in density.items():
                v=float(np.average(fractions,weights=w[ids]));z=evidence[g,r,bw];ma=float(z[axes.index(a),ROLES.index(ra)]);mb=float(z[axes.index(b),ROLES.index(rb)])
                joint.append(dict(pair_id=it['pair_id'],parent_index=g,radius_m=r,density_bandwidth_m=bw,joint_same_view_fraction=v,marginal_a=ma,marginal_b=mb,product_of_marginals=ma*mb,descriptive_same_view_lift=v/(ma*mb) if ma*mb else None))
    pd.DataFrame(joint).to_parquet(O/'same_view_joint_evidence.parquet',index=False);jointlookup={(x['pair_id'],x['radius_m'],x['density_bandwidth_m']):x for x in joint};del frame,score,order,codes
    # Existing identity-checked report provides per-site canonical views and token evidence.
    atlas.report(SimpleNamespace(out=O))
    e=html.escape
    details='The full panorama-parent frame was searched. For each axis/band, rank by the smallest density-balanced band occupancy across 100, 250 and 500 m, excluding the nominated parent. Require at least five other parent panoramas, three distinct coordinates and 50% band occupancy at every radius. These are exploratory corroboration rules, not validated confidence thresholds. Select up to 12 low, 6 middle and 12 high nominees, suppressing same-panel nominees within 500 m to avoid repeatedly showing the same neighborhood. Intersections get one representative per supported band combination. Counts are review allocations. No unsupported category is backfilled. Density weights are reciprocal numbers of parents within 25 m; equal-parent and 10/50 m alternatives are reported. Dependence by sequence, date and source remains unresolved. This is a purposive search, not a probability sample or causal design. All outputs retain the frozen image axes; no axes or geography were refitted.'
    atlas.CSS+=' .joint-grid{display:grid;grid-template-columns:repeat(3,minmax(260px,1fr));gap:16px;min-width:830px}.joint-grid img{width:100%;aspect-ratio:1;object-fit:contain}.empty{background:#eee;padding:18px}.support{font-size:13px;background:#e5ebdf;padding:10px}'
    def keysite(g):return loc.loc[p.iloc[g].parent_key]
    def anchor(g,a,role):return anchors[(anchors.parent_key==p.iloc[g].parent_key)&(anchors.direction==a)&(anchors.role==role)].iloc[0]
    def image(g,a,role):
        r=anchor(g,a,role);v=views[views.original_global_index==r.original_global_index].iloc[0];return f'images/{v.image_uid}.jpg'
    def card(x):
        g=x['parent_index'];a=x['direction'];role=x['role'];s=keysite(g);support=[evidence[g,r,25][axes.index(a),ROLES.index(role)] for r in RADII];alt=min(evidence[g,r,b][axes.index(a),ROLES.index(role)] for r in RADII for b in density)
        return f'<article class="card"><a href="sites/{s.site_id}.html"><img loading="lazy" src="{image(g,a,role)}" alt="Neighborhood-selected view at {e(str(s["name"]))}"><h3>{e(str(s["name"]))}</h3></a><p>d{a} · {role} · neighborhood rank {x["rank"]}</p><p class="support">Band support at 100 / 250 / 500 m:<br>'+ ' / '.join(f'{v:.0%}' for v in support)+f'<br>Minimum across all four density-weight settings: {alt:.0%}</p><p class="meta">{e(str(s.source))} · LV95 {s.lv95_easting:.0f}, {s.lv95_northing:.0f}<br>Own panorama excluded from neighborhood support.</p></article>'
    # Reuse the existing correctly projected outline, draw candidate centers on it.
    oldsvg=BeautifulSoup((OLD/'index.html').read_text(),'html.parser').find('svg',class_='map');paths=''.join(str(x) for x in oldsvg.find_all('path'))
    import geopandas as gpd
    bio=gpd.read_file('zip://'+str(atlas.ROOT/'geodata/reference_typologies/biogeographic_regions_opal/biogeographische_regionen_2056.shp.zip')+'!N2020_Revision_BiogeoRegion.shp');xmin,ymin,xmax,ymax=bio.total_bounds;scale=min(1065/(xmax-xmin),615/(ymax-ymin))
    def maphtml(items):
        points=[]
        for g,label,color in items:
            s=keysite(g);xx=18+(s.lv95_easting-xmin)*scale;yy=650-18-(s.lv95_northing-ymin)*scale
            points.append(f'<a href="sites/{s.site_id}.html"><circle cx="{xx:.1f}" cy="{yy:.1f}" r="5" fill="{color}" stroke="white"><title>{e(str(s["name"])+" · "+label)}</title></circle></a>')
        return '<svg class="map" viewBox="0 0 1100 650" xmlns="http://www.w3.org/2000/svg">'+paths+''.join(points)+'</svg>'
    concept_records=json.loads((atlas.BASE/'campaign_findings_20260927/global_axis_pairs/examples/concept_evidence.json').read_text())
    def concepts(a,role):
        if role=='middle':return 'Intermediate scores; no invented intermediate concept label.'
        sign='-' if role=='low' else '+'
        words=[x['wording'] for x in concept_records if x['object']==f'd{a}{sign}'][:8]
        return ' · '.join(e(str(x)) for x in words) or 'No retained phrase available.'
    overview=[];boards=[]
    for a in axes:
        ns=[x for x in nominations if x['purpose']=='axis' and x['direction']==a];columns=[]
        for role in ROLES:
            matches=sorted([x for x in ns if x['role']==role],key=lambda x:x['rank']);columns.append(f'<section class="comparison-column"><header><h2>{role.title()}</h2><p>{len(matches)} supported nominees</p><p>{concepts(a,role)}</p></header><div class="comparison-scroll" tabindex="0" role="region" aria-label="{role} candidates">'+''.join(card(x) for x in matches)+('</div></section>' if matches else '<p>No neighborhood met this exploratory rule.</p></div></section>'))
        boards.append(f'<section data-direction-panel="{a}"'+(' hidden' if a!=axes[0] else '')+'><div class="comparison-wrap"><div class="comparison-board">'+''.join(columns)+'</div></div></section>')
        body=f'<a href="index.html">← Neighborhood-selected atlas</a><h1>Direction {a}: neighborhood-supported locations</h1><p>Images were selected after the neighborhood search. Support is measured in nearby views, not inferred from the displayed photograph. Pole phrases are measured corpus associations, not captions or certified names for these selected locations.</p><details><summary>Selection rule and limitations</summary><p>{details}</p></details><details><summary>Map these nominees</summary>'+maphtml([(x['parent_index'],x['role'],{'low':'#176a86','middle':'#756744','high':'#ad3c37'}[x['role']]) for x in ns])+'</details><div class="comparison-wrap"><div class="comparison-board">'+''.join(columns)+'</div></div>'
        (O/f'axis_d{a:03d}.html').write_text(atlas.page(f'd{a}: neighborhood-selected field sites',body));overview.append(f'<a href="axis_d{a:03d}.html">d{a} · {len(ns)} nominees</a>')
    for j,a in enumerate(axes):
        for b in axes[j+1:]:
            cells=[];items=[]
            for ra in ROLES:
                for rb in ROLES:
                    match=[x for x in ints if x['axis_a']==a and x['axis_b']==b and x['band_a']==ra and x['band_b']==rb];st=stats[(stats.axis_a==a)&(stats.axis_b==b)&(stats.band_a==ra)&(stats.band_b==rb)].iloc[0];label=f'd{a} {ra} × d{b} {rb}'
                    if not match:cells.append(f'<section class="empty"><h3>{label}</h3><p>No representative meets the neighborhood AND anchor-view rule. {st.qualifying_centers:,} centers met the neighborhood rule alone.</p></section>');continue
                    it=match[0];g=it['candidate_parent_index'];s=keysite(g);items.append((g,label,'#176a62'));jj=[jointlookup[it['pair_id'],r,25] for r in RADII];cell=f'<section class="card"><h3>{label}</h3><p class="meta">d{a}: {concepts(a,ra)}<br>d{b}: {concepts(b,rb)}</p><a href="sites/{s.site_id}.html"><b>{e(str(s["name"]))}</b></a><div class="two"><figure><a href="sites/{s.site_id}.html"><img loading="lazy" src="{image(g,a,ra)}" alt="Representative d{a} {ra} view"></a><figcaption>d{a} representative view</figcaption></figure><figure><a href="sites/{s.site_id}.html"><img loading="lazy" src="{image(g,b,rb)}" alt="Representative d{b} {rb} view"></a><figcaption>d{b} representative view</figcaption></figure></div><p>Minimum marginal support: {it["minimum_support"]:.0%}</p><p>Same-view joint expression at 100 / 250 / 500 m: '+ ' / '.join(f'{q["joint_same_view_fraction"]:.0%}' for q in jj)+f'</p><p class="meta">{st.qualifying_centers:,} qualifying camera centers (overlapping, not independent places). Center-level descriptive lift: {st.descriptive_lift:.2f}. Compare the full 3×3 matrix to distinguish shared from different opposite poles.</p></section>';cells.append(cell)
            body=f'<a href="index.html">← Atlas</a><h1>d{a} × d{b}: intersecting neighborhood contrasts</h1><p>Rows: d{a} low / middle / high. Columns: d{b} low / middle / high. Marginal support means both bands occur in the neighborhood; same-view joint expression tests whether both occur in the same recorded views. Low joint expression indicates juxtaposition rather than a shared view-level quality. Axis signs are arbitrary: high–low is not intrinsically disagreement.</p><details><summary>Map representatives</summary>'+maphtml(items)+'</details><div style="overflow-x:auto"><div class="joint-grid">'+''.join(cells)+'</div></div><details><summary>Method and cautions</summary><p>'+details+'</p><p>Lift compares density-weighted fractions of qualifying camera centers with the product of their marginals. It is descriptive, source-coverage dependent and spatially autocorrelated, not a significance test.</p></details>'
            (O/f'pair_d{a:03d}_d{b:03d}.html').write_text(atlas.page(f'd{a} × d{b} neighborhood intersections',body))
    relationships=[]
    for (a,b),df in stats.groupby(['axis_a','axis_b']):
        rr=dict(axis_a=int(a),axis_b=int(b))
        for ra,rb,key in [('high','high','shared_high'),('low','low','shared_low'),('low','high','low_high'),('high','low','high_low')]:
            row=df[(df.band_a==ra)&(df.band_b==rb)].iloc[0];union=row.marginal_a+row.marginal_b-row.joint_center_fraction
            rr[key]=float(row.joint_center_fraction/union) if union>0 else 0.
        rr['high_vs_low_overlap_difference']=rr['shared_high']-rr['shared_low'];relationships.append(rr)
    pd.DataFrame(relationships).to_parquet(O/'pair_relationships.parquet',index=False)
    relationhtml='<h2>Shared poles with different opposite poles</h2><p>These are density-weighted Jaccard overlaps of the supported camera-center sets, not independent areas or significance tests. The two lists show the ten largest signed differences for navigation; inspect absolute overlap and the full pair matrix before interpreting a contrast.</p>'
    for descending,label in [(True,'More shared high than shared low'),(False,'More shared low than shared high')]:
        relationhtml+='<h3>'+label+'</h3><table><tr><th>Pair</th><th>Shared high</th><th>Shared low</th><th>A low / B high</th><th>A high / B low</th></tr>'
        for rr in sorted(relationships,key=lambda x:x['high_vs_low_overlap_difference'],reverse=descending)[:10]:
            a,b=rr['axis_a'],rr['axis_b'];relationhtml+=f'<tr><td><a href="pair_d{a:03d}_d{b:03d}.html">d{a} × d{b}</a></td><td>{rr["shared_high"]:.3f}</td><td>{rr["shared_low"]:.3f}</td><td>{rr["low_high"]:.3f}</td><td>{rr["high_low"]:.3f}</td></tr>'
        relationhtml+='</table>'
    pairlinks=''.join(f'<option value="pair_d{a:03d}_d{b:03d}.html">d{a} × d{b}</option>' for j,a in enumerate(axes) for b in axes[j+1:])
    ns=[x for x in nominations if x['purpose']=='axis'];body=f'<a href="../campaign_findings_20260927/index.html">← Research synthesis</a><h1>Field locations selected by neighborhood evidence</h1><p class="lede">A new search across {len(p):,} parent panorama centers. {len(ns)} axis nominations and {len(ints)} supported cross-axis combinations nominate {len(loc)} distinct parent panoramas for review.</p><p><a href="../{OLD.name}/index.html">Original photograph-based sample, preserved</a></p><h2>Compare low, middle and high</h2><nav>'+''.join(overview)+'</nav><label>Compare direction <select onchange="document.querySelectorAll(&quot;[data-direction-panel]&quot;).forEach(p=>p.hidden=p.dataset.directionPanel!==this.value)">'+''.join(f'<option value="{a}">d{a}</option>' for a in axes)+'</select></label>'+''.join(boards)+'<h2>Where axes intersect</h2><p>Inspect shared highs or lows, opposing poles, and intermediate–extreme combinations in a 3×3 comparison.</p><label>Axis pair <select id="pair">'+pairlinks+'</select></label> <button onclick="location.href=document.getElementById(\'pair\').value">Compare all nine combinations</button>'+relationhtml+'<details><summary>Map every selected location</summary>'+maphtml([(g,'Selected neighborhood','#176a62') for g in selected])+'</details><h2>How these candidates were selected</h2><p>'+details+'</p><p>Neighborhood support establishes spatial recurrence in the observed corpus, not current field access, removal of all photographic confounds, or guaranteed independent replication. Review imagery before committing fieldwork.</p><nav><a href="selected_neighborhood_sensitivity.parquet">All selected-location sensitivities</a><a href="cross_axis_combinations.parquet">All 1,080 cross-axis combinations</a><a href="same_view_joint_evidence.parquet">Same-view joint evidence</a><a href="configuration.json">Exact configuration</a><a href="selection_before_retrieval.json">Frozen reselection</a><a href="locations.geojson">Selected locations GeoJSON</a></nav>'
    if (O/'multilevel_design/index.html').exists():
        body='<aside id="multilevel-design-link"><p><a href="multilevel_design/index.html"><b>Joint patch, scene and geographic axes: precedents and development design →</b></a> <small>Designed, not fitted.</small></p></aside>'+body
    (O/'index.html').write_text(atlas.page('Neighborhood-selected field location atlas',body));(O/'method.html').write_text(atlas.page('Neighborhood reselection method','<a href="index.html">← Atlas</a><h1>Method</h1><p>'+details+'</p>'))
    # Site-specific support tables: all represented axes, every radius and weighting setting.
    rdf=pd.DataFrame(rows)
    for g in selected:
        s=keysite(g);path=O/'sites'/f'{s.site_id}.html';soup=BeautifulSoup(path.read_text(),'html.parser');old=soup.find(id='reselected-neighborhood-support')
        if old:old.decompose()
        aa=sorted({x['direction'] for x in nominations if x['parent_index']==g});sub=rdf[(rdf.parent_index==g)&rdf.direction.isin(aa)];table='<aside id="reselected-neighborhood-support"><h2>Neighborhood evidence used for reselection</h2><p>Own parent excluded. Equal-parent weights are labelled 0 m; other values identify the density-weight radius. The selection uses 25 m weights and the minimum support over the three neighborhood radii.</p><details><summary>Numerical support across scales and weights</summary><table><tr><th>Axis</th><th>Neighborhood</th><th>Density weight</th><th>Other parents / coordinates</th><th>Low / middle / high</th><th>Mean ± view SD</th></tr>'
        for r in sub.itertuples():table+=f'<tr><td>d{r.direction}</td><td>{r.radius_m} m</td><td>{r.density_bandwidth_m} m</td><td>{r.other_parents} / {r.distinct_coordinates}</td><td>{r.low_fraction:.0%} / {r.middle_fraction:.0%} / {r.high_fraction:.0%}</td><td>{r.mean:+.3f} ± {r.view_sd:.3f}</td></tr>'
        table+='</table></details><details><summary>Local maps of observed panorama support</summary><p>North-up LV95 camera positions, not mapped landscape boundaries. Rings are 100, 250 and 500 m. The cross marks the nominated camera, excluded from the corroborating points. Each dot is another parent panorama: blue if a majority of its recorded views is low, ochre if middle, red if high, gray otherwise. Dense dots are not independent votes; the summaries use the declared weights.</p>'
        (O/'neighborhood_maps').mkdir(exist_ok=True)
        ids=neighbors[g,500]
        for ax in aa:
            j=axes.index(ax);parts=[]
            for k in ids:
                vals=raw[k,j*5:j*5+3];winner=int(np.argmax(vals));color=['#176a86','#756744','#ad3c37'][winner] if vals[winner]>.5 else '#a8aaa4'
                xx=300+(xy[k,0]-xy[g,0])*.52;yy=300-(xy[k,1]-xy[g,1])*.52
                parts.append(f'<circle cx="{xx:.2f}" cy="{yy:.2f}" r="2.5" fill="{color}" opacity=".7"/>')
            rings=''.join(f'<circle cx="300" cy="300" r="{r*.52}" fill="none" stroke="#68766c" stroke-dasharray="4 4"/><text x="305" y="{300-r*.52+14}" font-size="12">{r} m</text>' for r in RADII)
            svg='<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 600 630"><rect width="600" height="630" fill="#f3f2eb"/>'+rings+''.join(parts)+f'<path d="M290 300h20 M300 290v20" stroke="black" stroke-width="3"/><text x="20" y="22" font-size="16">d{ax} · N ↑ · {e(str(s["name"]))}</text><text x="20" y="614" font-size="12">LV95 center: {xy[g,0]:.1f}, {xy[g,1]:.1f} · {len(ids)} other parent captures</text></svg>'
            name=f'{s.site_id}_d{ax}.svg';(O/'neighborhood_maps'/name).write_text(svg)
            table+=f'<figure><img loading="lazy" style="width:100%;max-width:650px" src="../neighborhood_maps/{name}" alt="Observed parent-panorama support around the candidate on direction {ax}"><figcaption>d{ax}: all nearby parent-camera positions within 500 m.</figcaption></figure>'
        table+='</details></aside>';soup.find('h1').insert_after(BeautifulSoup(table,'html.parser'));path.write_text(str(soup))
    notice=f'<aside id="neighborhood-reselection-link"><p><a href="../{O.name}/index.html"><b>New: locations reselected using corpus-wide neighborhood evidence, with cross-axis intersection comparisons →</b></a></p></aside>'
    for path in [OLD/'index.html',atlas.BASE/'campaign_findings_20260927/index.html']:
        soup=BeautifulSoup(path.read_text(),'html.parser');old=soup.find(id='neighborhood-reselection-link')
        if old:old.decompose()
        soup.find('main').insert(0,BeautifulSoup(notice,'html.parser'));path.write_text(str(soup))
    atlas.save(O,'reselection_driver_provenance.json',dict(selection_driver_sha256=atlas.sha(Path(__file__).with_name('field_neighborhood_reselect_20261001.py')),report_driver_sha256=atlas.sha(__file__),executed_method='v2/field_location_neighborhood_selection_20261001.md',configuration_sha256=atlas.sha(O/'configuration.json')))
    atlas.save(O,'neighborhood_atlas_complete.json',dict(complete=True,selected_parent_panoramas=len(loc),axis_nominations=len(ns),supported_cross_axis_combinations=len(ints),tested_combinations=len(stats),parent_frame=len(p),selection_sha256=atlas.sha(O/'selection_before_retrieval.json'),limitations='Exploratory purposive selection; no independence or significance certification. Original baseline preserved.'))
    print('Neighborhood atlas complete',flush=True)
if __name__=='__main__':run()
