"""Render ten additional, traceable photographic comparisons of biogeographic structure.

Uses selected photographs and completed campaign measurements only; no model refit.
Input: campaign_findings_20260927/biogeographic_pairs/selected_pairs.json.
"""
from pathlib import Path
import json, html, os, hashlib
from datetime import datetime, timezone
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import geopandas as gpd

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT/'graph_pipeline/outputs_v2_vitl_sparse_atom_gram_20260925'
OUT = BASE/'campaign_findings_20260927/biogeographic_pairs'
OUT.mkdir(parents=True, exist_ok=True)
data = json.loads((OUT/'selected_pairs.json').read_text())
pairs = data['pairs']
def esc(x): return html.escape(str(x), quote=True)
def rel(p): return os.path.relpath(p, OUT)
def link(p, label): return f'<a href="{esc(rel(p))}">{esc(label)} ↗</a>'

shape = ROOT/'geodata/reference_typologies/biogeographic_regions_opal/biogeographische_regionen_2056.shp.zip'
geo = gpd.read_file('zip://'+str(shape)+'!N2020_Revision_BiogeoRegion.shp')
colors = {'R1':'#d3c598','R2':'#e5dcab','R3':'#abc9b9','R4':'#c4b2c9','R5':'#abbdd5','R6':'#d9b598'}
fig,ax=plt.subplots(figsize=(13,8))
for key, group in geo.groupby('RegionName'):
    group.plot(ax=ax,color=colors.get(key,'#eee'),edgecolor='white',linewidth=.7)
for p in pairs:
    a,b=p['scenes']
    ax.plot([a['easting'],b['easting']],[a['northing'],b['northing']],color='#233c36',lw=.8,alpha=.45,ls=':')
    for j,s in enumerate(p['scenes']):
        ax.scatter(s['easting'],s['northing'],color='#233c36',s=36,edgecolor='white',lw=.7,zorder=3)
        dx,dy=s.get('map_label_offset',[5,6])
        ax.annotate(f'{p["id"]}{"AB"[j]}',(s['easting'],s['northing']),xytext=(dx,dy),textcoords='offset points',fontsize=9,fontweight='bold')
from matplotlib.patches import Patch
names={'R1':'Jura','R2':'Plateau','R3':'Northern Alps','R4':'Western Central Alps','R5':'Eastern Central Alps','R6':'Southern Alps'}
ax.legend(handles=[Patch(facecolor=colors[k],label=v) for k,v in names.items()],loc='upper left',frameon=False,fontsize=9,ncol=2)
ax.set_aspect('equal');ax.set_xlabel('LV95 easting (m)');ax.set_ylabel('LV95 northing (m)');ax.ticklabel_format(style='plain');ax.grid(alpha=.12)
fig.tight_layout();fig.savefig(OUT/'locations.svg',bbox_inches='tight');fig.savefig(OUT/'locations.png',dpi=150,bbox_inches='tight');plt.close(fig)

cards=[]
for p in pairs:
    scenes=[]
    for j,s in enumerate(p['scenes']):
        photo=Path(s['image_path'])
        osm=f'https://www.openstreetmap.org/?mlat={s["lat"]:.6f}&mlon={s["lon"]:.6f}#map=13/{s["lat"]:.6f}/{s["lon"]:.6f}'
        scenes.append(f'''<div class="scene"><a href="{esc(rel(photo))}"><img src="{esc(rel(photo))}" alt="{esc(s['description'])}" loading="lazy"></a><h3>{p['id']}{'AB'[j]} · {esc(s['municipality'])}</h3><p>{esc(s['description'])}</p><p class="meta">{esc(s['biogeo_name'])} · {esc(s['subregion_name'])}<br>{esc(s['source'])} · {esc(s.get('date','Date unavailable'))}<br>Image {s['global_index']:,} · LV95 {s['easting']:,.0f}, {s['northing']:,.0f}<br>{esc(s.get('score_description',''))}</p><div class="links"><a href="{osm}">Map location ↗</a> · {link(Path(s['evidence_page']),'Original evidence')}</div></div>''')
    evidence_links=' · '.join(link(Path(x['path']),x['label']) for x in p.get('evidence_links',[]))
    cards.append(f'''<article id="pair{p['id']}" class="pair"><div class="pairhead"><span>{p['id']:02d}</span><div><p class="eyebrow">{esc(p['theme'])}</p><h2>{esc(p['title'])}</h2></div></div><p class="claim">{esc(p['finding'])}</p><div class="scenes">{''.join(scenes)}</div><div class="evidence"><b>Evidence across the corpus.</b> {esc(p['quantitative_evidence'])}<p class="links">{evidence_links}</p><b>Reading the photographs.</b> {esc(p['interpretation'])}<p class="limit">{esc(p['limitation'])}</p></div></article>''')

css='''*{box-sizing:border-box}body{margin:0;background:#f5f5ed;color:#233c36;font:16px/1.65 Arial,sans-serif}main{max-width:1170px;margin:auto;padding:32px}a{color:#176b58;text-underline-offset:3px}h1,h2{font-family:Georgia,serif;font-weight:400;line-height:1.13;letter-spacing:-.025em}h1{font-size:clamp(40px,5vw,70px);max-width:960px;margin:28px 0}h2{font-size:32px;margin:0}h3{font-size:22px;margin:18px 0 10px}p{margin:0 0 17px}.eyebrow{font-size:11px;text-transform:uppercase;letter-spacing:.12em;color:#176b58;font-weight:bold}.lead{font-size:20px;max-width:1000px}.intro{padding:30px 0}.note{padding:22px;background:#e7ece2;margin:25px 0;border-left:3px solid #176b58}.pair{background:white;border:1px solid #dce2da;border-radius:4px;margin:34px 0;overflow:hidden;scroll-margin-top:20px}.pairhead{display:flex;gap:20px;padding:28px 28px 14px}.pairhead>span{font:44px Georgia,serif;color:#bd6338}.pairhead .eyebrow{margin-bottom:8px}.claim{padding:0 28px;font-size:18px}.scenes{display:grid;grid-template-columns:1fr 1fr;gap:24px;padding:0 25px 25px}.scene img{width:100%;height:350px;object-fit:contain;background:#e9ece5;display:block}.meta{font-size:12px;color:#647168;line-height:1.7}.links{font-size:12px;margin-top:12px}.evidence{background:#edf1e9;padding:24px 28px;font-size:14px}.limit{margin:14px 0 0;color:#657167}.map{background:#fff;padding:14px;border:1px solid #dce2da;margin:26px 0}.map img{width:100%;height:auto}.caption{font-size:12px;color:#657167;padding:12px}.nav{display:flex;flex-wrap:wrap;gap:10px;margin:24px 0}.nav a{padding:7px 11px;background:#e5eadf;text-decoration:none;font-size:13px}.evidence-grid{display:grid;grid-template-columns:1fr 1fr;gap:24px}.evidence-grid img{width:100%;height:auto}.footer{padding:36px 0;font-size:12px;color:#657167}@media(max-width:700px){main{padding:20px}.scenes,.evidence-grid{grid-template-columns:1fr}.scene img{height:auto;max-height:440px}.pairhead{padding:22px 20px}.claim{padding:0 20px}h2{font-size:28px}}@media print{body{background:white}.nav{display:none}.pair{break-before:page}.scene img{height:280px}a{color:inherit}}'''
ladder=BASE/'external_evidence/biogeo_6/maps/matched_K_ladder_1024.png'
overview=BASE/'external_evidence/biogeo_12/maps/overview.png'
page=f'''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>Ten further pairs · Biogeographic structure</title><style>{css}</style></head><body><main><div class="note"><b>Superseded for analytical pair selection.</b> These photographs were editorially selected. <a href="../global_axis_pairs/index.html">Open the replacement computed from global-axis scores.</a></div><a href="../index.html">← Full campaign findings and the first five pairs</a><header class="intro"><p class="eyebrow">Swiss Landscape Signatures · Additional comparisons 06–15</p><h1>Large-scale structure, made visible in twenty scenes.</h1><p class="lead">Ten more pairs connect photographed relief, vegetation, agricultural mosaics and settlement form to the broad geographic organization measured in the campaign.</p><div class="note"><b>What makes these useful:</b> each comparison links real photographs, verified biogeographic membership and an existing corpus-level measurement. The photographs illustrate that measurement; their selection does not constitute another statistical test. Broad regional contrasts are better supported than exact ecological boundary recovery.</div><p class="meta">Regional z-scores are area-weighted means standardized by variation across covered observed 1-km cells. The image scores beneath photographs are raw retained-token means; these are different scales. Eight pairs share Apple capture in August–September 2021; pairs 10–11 retain source and date differences.</p><nav class="nav">{''.join(f'<a href="#pair{p["id"]}">{p["id"]:02d} · {esc(p["short_title"])}</a>' for p in pairs)}</nav></header><figure class="map"><a href="locations.svg"><img src="locations.svg" alt="Locations of twenty scenes on the six biogeographic regions"></a><figcaption class="caption">The official six-region layer supplies geographic context. Dotted lines connect selected examples, not estimated boundaries. A/B identify the two photographs in each pair. Municipality names follow the available 2018 boundary edition.</figcaption></figure>{''.join(cards)}<section class="intro"><p class="eyebrow">Evidence behind the selection</p><h2>The national pattern is stronger than any single scene pair.</h2><p>The six-region comparison covers 24,002 observed 1-km cells and about 14.34 million images. At matched category counts, adjusted mutual information spans approximately 0.39–0.57 for six regions and 0.47–0.59 for twelve subregions across the completed settings. These related levels are two views of the same reference.</p><p>Biogeographic categories alone explain 23.7% (six regions) and 26.7% (twelve) of held-out cell-profile variance. The six-region boundary distance ratio is only 1.040, with interval 0.988–1.097. The results support broad visual gradients and recurring regional mixtures, with overlap and local exceptions.</p><div class="evidence-grid"><figure class="map"><a href="{esc(rel(ladder))}"><img loading="lazy" src="{esc(rel(ladder))}" alt="Correspondence across smoothing scales"></a><figcaption class="caption">Six-region agreement across smoothing scales.</figcaption></figure><figure class="map"><a href="{esc(rel(overview))}"><img loading="lazy" src="{esc(rel(overview))}" alt="Twelve-subregion external evidence"></a><figcaption class="caption">Twelve-subregion comparison and visual profiles.</figcaption></figure></div><p>{link(BASE/'external_evidence/biogeo_6/index.html','Six-region tests')} · {link(BASE/'external_evidence/biogeo_12/index.html','Twelve-subregion tests')} · {link(BASE/'spatial_regions_r1024/index.html','Visual regionalizations at every scale')}</p></section><footer class="footer"><p>Selected from existing campaign galleries. Geographic metadata identifies where the camera was; visible content is described from the photographs. Provider/date matching is reported when present, without implying matched framing or causal identification. Direction scores refer to retained image tokens; full photographs shown for context may include excluded foreground regions.</p><p><a href="selected_pairs.json">All twenty image identities, selection notes and evidence</a> · <a href="manifest.json">Build provenance</a> · Prepared {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}.</p></footer></main></body></html>'''
(OUT/'index.html').write_text(page)
(OUT/'manifest.json').write_text(json.dumps({'created_utc':datetime.now(timezone.utc).isoformat(),'pairs':len(pairs),'unique_images':len({s['global_index'] for p in pairs for s in p['scenes']}),'selection_sha256':hashlib.sha256((OUT/'selected_pairs.json').read_bytes()).hexdigest(),'builder':str(Path(__file__).resolve()),'note':'Photographic illustrations of completed analyses; no refit or additional inferential test.'},indent=2)+'\n')
print(OUT/'index.html')
