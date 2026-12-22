#!/usr/bin/env python3
"""Package reviewed physical-location options into a local illustrated report."""
from pathlib import Path
from datetime import datetime, timezone
import json, hashlib, html, collections
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'outputs/human_study_20261001/reselection_20261013'
ANALYSIS=Path('/home/jubooz/.cache/landscape-signatures/national-structure-20261013')
H=lambda x:html.escape(str(x))
def load(f):return json.loads((OUT/f).read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
FAMILIES=[
 ('P0012','Fields, maize and village edges','Does recurring cultivation remain perceptually similar when the surrounding road, trees and settlement change? Nearby Roggliswil viewpoints offer a local contrast; Istighofen and Rifferswil offer distant comparisons. Crop height and harvest stage are plausible competing explanations.',[(20016,19694,'Nearby agricultural comparison','Same-source 2021 viewpoints 489.6 m apart have very similar measured surroundings. Tall maize beside a lane contrasts with a broader farm/orchard junction. The second capture still contains a joint view: this is not whole-panorama absence.'),(20016,355548,'Recurrence across places','Compare rural maize with a village-edge mixture of houses, orchard trees and maize. This asks whether shared visible elements outweigh different spatial settings.'),(20016,1208405,'Season/source-sensitive alternative','Lower crops and a wooded edge provide another framing. Source, capture-date and cloud/harvest differences remain unresolved.')]),
 ('P0206','Vineyards, walls and village streets','Compare the organization of a recurring cultivated setting: open slopes and distant horizon, close walls/hedges, and village streets. The model conjunction is a lead; it is not a certified vineyard class.',[(41711,367425,'Open slope versus village street','Aubonne and Luins are 9.5 km apart and both Apple 2021. Both include vineyards, but the dominant framing changes from open slopes to close buildings and a wall. New panoramas must confirm the contrast.'),(41711,309835,'Open versus exterior enclosure','Aubonne’s open hillside contrasts with Route de Vufflens in Chigny, where walls and hedges narrow the view. This is exterior enclosure, not a tunnel.'),(220781,211672,'Village edge versus woodland edge','Coinsins and St-Blaise/Laténa place vineyards beside different built and vegetated margins; same provider does not remove heading, date or support differences.')]),
 ('P0016','Woodland corridors and openings','Use overlapping woodland scenes to test whether apparent numerical differences are meaningful to participants. Density, road curvature, bank/rock, understory and openings are visible hypotheses, not established causes.',[(233135,162236,'Two leafy woodland corridors','Le Locle and Mettembert offer an Apple 2021 comparison. Mettembert’s capture mean has no single view with its nominated A-only role; retain as a woodland option, not a clean constituent-only control.'),(233135,1208423,'Leafy rock-cut road versus conifer understory','Compare close mixed woodland and rock with more spaced conifers and grassy ground. The provider and recording year differ.'),(84876,818409,'Steep narrow lane versus gravel forest road','Both show woodland travel corridors; slope, road surface, opening and tree appearance vary together, so human responses cannot identify one cause alone.')]),
 ('P0018','Residential streets and village centres','Study whether the representation’s distinctions align with perceived similarity within ordinary settlements. Buildings, gardens, road widths and mountain background are alternatives to simplistic urban/rural labels.',[(1406482,1034568,'Nearby ordinary settlements','Deitingen and Derendingen offer comparable village-road settings with different facades, gardens and built mixtures. Google capture years differ 2023/2024.'),(1406482,916130,'Through-road versus residential intersection','Lotzwil provides traffic-calming bands and a different street layout. Its capture mean is B-only although no individual view is B-only; treat that mismatch as a limitation.'),(804366,1506646,'Residential fabric with different backdrop','Obfelden’s houses/gardens and historical construction scene contrast with Schattdorf’s blocks and mountains. A 2013-versus-2023 comparison is not contemporaneously matched.')]),
 ('P0007','Lake settings with different foregrounds','Water, distant slopes and vegetated margins recur while road, footpath, settlement and viewpoints change. These nine environmentally nominated examples do not make the broader, heterogeneous P0007 conjunction a lake class.',[(10696,125063,'Lakeside road versus pedestrian path','Innerthal and Lungern have relatively close measured environments and content in this menu, while arrangement differs more. Both are Apple 2021. This remains an exploratory comparison, not isolated configuration.'),(125130,404117,'Road/boats versus village/pasture foreground','Sachseln and Unterägeri retain a lake setting while foreground transport and settlement structure differ.'),(1294448,156949,'Nearby historical-view alternative','The two Seelisberg points are about219m apart and from different sources/years. They are location alternatives, not an adopted temporal pair, and the latter lacks a B-only individual view.')]),
 ('P0030','Alpine paths, meadows and cliffs','These photographs offer visible alpine coherence although P0030 has no resolved excess beyond its fitted dependence control. Keep this informative disagreement; do not equate statistical interaction with landscape meaning. Every option carries substantial mountain logistics.',[(1514850,1302419,'Nearby vantage sensitivity','Two upper-Lauchbühl/Alp-Scheidegg points 176 m apart, same provider and month. Very similar full profiles but different threshold roles: a useful sensitivity comparison, not independent landscape recurrence.'),(1514850,1087703,'Cliff/pond enclosure versus open high meadow','Different Grindelwald locations provide strong visual contrast within mountain terrain. Feld is about 2164 m and requires a mountain approach, not village-level access.'),(541121,3553434,'Across-place mountain comparison','Surenen valley and Gotthard-area terrain supply another comparison. The Surenen point adjoins a mapped alpine hiking segment; both require equipment-carrying and current-condition checks.')]),
 ('P0234','Transport edges and capture-mode counterexamples','Use road-accessible rail-edge scenes for possible field comparisons. Four other historical captures come from railway vehicles and cannot be adopted as exact stationary field sites from this evidence.',[(36842,401713,'Rail-edge road versus village/vegetable plots','Cormoret and Neuchâtel supply the same-source 2021 comparison without using a train-mounted camera. Content distance is relatively small within this menu; configuration differs more. Environment and visible railway also differ.'),(214483,169028,'Rail corridor versus walled village road','Lützelflüh and Werthenstein provide an alternative same-source 2021 contrast. It is not a causal test of railway presence alone.'),(1143753,1108213,'Historical diagnostic only','Both Ilanz/Glion points were photographed from a railway vehicle. Their apparent similarity could involve camera/track geometry; do not plan stationary recapture on the tracks.')])]
SPECIAL={
1007572:'Do not adopt as an exterior field comparison from this record: partial overhead viaduct enclosure and no matching individual-view role.',
1143753:'Historical diagnostic, not a recommended exact field site: railway-vehicle camera, visible rig/roof, stationary access unresolved.',
1108213:'Historical diagnostic, not a recommended exact field site: railway-vehicle camera, visible rig/roof, stationary access unresolved.',
1386775:'Historical diagnostic, not a recommended exact field site: railway-vehicle camera on steep rail corridor; no stationary access established.',
1514924:'Historical diagnostic, not a recommended exact field site: railway-vehicle camera on active track; no stationary access established.',
6944082:'Alternative requiring new capture evidence: major rig/body occlusion and no individual-view match. Physical woodland-edge setting remains of interest.',
55679:'Alternative requiring new capture evidence: the membership-bearing field-facing image is heavily pixelated.',
1335245:'Alternative requiring new capture evidence: extensive blur in two historical directions.',
52545:'Interpretive alternative: the matching views show a garden/carport, not the open agricultural directions.',
445446:'Construction-sensitive alternative: the bridge has current utility works; check the dated official notice before planning recording.'}
def listify(x):return x if isinstance(x,list) else [x] if x else []
def readable_date(value):
 try:
  txt=str(value)
  if txt.isdigit() and 1e11<float(txt)<1e14:return datetime.fromtimestamp(float(txt)/1000,timezone.utc).isoformat()
 except (TypeError,ValueError,OverflowError):pass
 return str(value)
def compact_access(files):
 acc={};bindings={}
 for f in files:
  if not (OUT/f).exists():continue
  d=load(f);bindings[f]=sha(OUT/f)
  for r in d.get('records',d.get('candidates',[])):
   acc[r['capture_id']]={'evidence_file':f,'record':r,'sources':d.get('sources',{})}
 return acc,bindings

def main():
 noms=load('BANK_NOMINEES.json'); c=load('context/CONTEXT.json'); photos=load('PHOTO_REVIEW_INPUT.json'); comp=load('COMPARISONS.json')
 assert c['complete'] and photos['complete'] and comp['complete']
 cs={s['capture_id']:s for s in c['sites']};pr={r['nominee']['capture_id']:r for r in photos['records']};nr={r['capture_id']:r for r in noms['photograph_nominees']}
 vis={}
 vf=['VISUAL_REVIEW_AGRICULTURE.json','VISUAL_REVIEW_WOODLAND_SETTLEMENT_INFRA.json','VISUAL_REVIEW_MOUNTAIN_WATER.json']
 for f in vf:
  for r in load(f)['records']:
   assert r['capture_id'] not in vis;vis[r['capture_id']]=r
 assert set(cs)==set(pr)==set(nr)==set(vis)
 access,ab=compact_access(['AGRICULTURE_ACCESS_RESEARCH.json','MOUNTAIN_ACCESS_RESEARCH.json','WATER_ACCESS_RESEARCH.json','WOODLAND_SETTLEMENT_INFRA_ACCESS_RESEARCH.json'])
 pairs={tuple(sorted([p['capture_a'],p['capture_b']])):p for p in comp['pairs']}
 sites=[]
 for n in noms['photograph_nominees']:
  cid=n['capture_id'];s=cs[cid];v=vis[cid];p=pr[cid];a=access.get(cid,{}); ar=a.get('record',{})
  label=ar.get('specific_locality_display',ar.get('locality_display_label',ar.get('locality',ar.get('location_description',n['municipality']))))
  current_municipal=ar.get('current_municipality_names') or [n['municipality']]
  caution=listify(v.get('stationary_recording_concerns_visible_only'))+listify(v.get('stationary_recording_concerns'))+listify(v.get('practical_or_comparison_cautions'))+listify(v.get('image_limitations'))
  caution += listify(v.get('flags'))
  # Keep flags readable while preserving complete source records separately.
  caution=[str(x) if not isinstance(x,dict) else json.dumps(x,ensure_ascii=False) for x in caution]
  if p['same_view_role']['status']!='supported':caution.append('No individual archived view has the capture-average nominated role; not a clean whole-panorama constituent control.')
  joint_ids=[vv['global_index'] for vv in p['view_conditions']['views'] if vv['all_conditions_pass']]
  if n['role']!='joint' and joint_ids:caution.append('A constituent-only capture average contains at least one joint view. Full-panorama exploration can expose both.')
  if cid in SPECIAL:caution.insert(0,SPECIAL[cid])
  seen=set();caution=[x for x in caution if x and not(x in seen or seen.add(x))]
  desc=v.get('visible_landscape',v.get('visible_description'))
  matching=p['same_view_role']['unambiguous_view_ids'];imgs=p['photo']['views'];imgs=sorted(imgs,key=lambda z:(z['global_index'] not in matching,z['global_index']))
  urls=[]
  if ar.get('identify_url'):urls.append({'label':'Official road geometry','url':ar['identify_url']})
  if ar.get('current_locality_point_query'):urls.append({'label':'Official current locality','url':ar['current_locality_point_query']['url']})
  for k in ['official_path_query','official_name_query','terrain_height_source']:
   if ar.get(k):urls.append({'label':k.replace('_',' '),'url':ar[k]})
  sources=a.get('sources',{})
  for key in ar.get('source_ids',ar.get('access_review',{}).get('source_ids',[])):
   r=sources.get(key,{}) if isinstance(sources,dict) else {}
   if r.get('url'):urls.append({'label':r.get('authority',r.get('publisher',key)),'url':r['url'],'finding':r.get('finding',r.get('evidence'))})
  for key in ['road_and_path_query','current_locality_query']:
   if ar.get(key): urls.append({'label':key.replace('_',' '),'url':ar[key]['url']})
  for key,vv in ar.get('official_point_queries',{}).items():
   if vv.get('url'):urls.append({'label':'Official '+key+' point query','url':vv['url']})
  access_text=ar.get('road_context_summary',ar.get('practical_assessment','Official-map context pending; exact stationary recording access remains unverified.'))
  if ar.get('access_review'):
   rev=ar['access_review'];access_text=' '.join(rev.get('access_evidence',[]))+' '+rev.get('practical_inference','')
   caution.extend(rev.get('recording_constraints',[]))
  elif ar.get('nearest_mapped_road') and 'road_type_attribute' in ar:
   rd=ar['nearest_mapped_road'];access_text=f"Nearest mapped road/path is {rd['distance_to_capture_m']:.2f}m away; type {ar.get('road_type_attribute')}, surfacing {ar.get('road_surfacing_attribute')}, owner {ar.get('road_owner_attribute')}, restriction {ar.get('road_restriction_attribute')}. These attributes do not establish a stationary recording position."
   if ar.get('railway_vehicle_capture'):access_text+=' Historical viewpoint is from a railway vehicle; no public standing point on the exact track coordinate is established.'
  if ar.get('road_and_path_query') and not ar.get('nearest_mapped_road'):
   access_text='No road/path geometry was returned within the bounded exact-point map query. The historical point is a railway-vehicle viewpoint; mapped rail geometry supports that interpretation. No stationary public recording point is established.'
  if ar.get('likely_access_inference'):access_text+=' '+ar['likely_access_inference']
  if cid==445446:access_text+=' Einsiedeln municipal notice: motor traffic closure 28 September–16 October 2026; pedestrians/cycles may pass. Works affect the setting and possible audio.';urls.append({'label':'Einsiedeln current bridge-works notice','url':'https://www.einsiedeln.ch/verwaltung/mitteilungen/aktuelle-mitteilungen?m=4554'})
  site=dict(capture_id=cid,pattern_id=n['pattern_id'],role=n['role'],label=label,municipality=current_municipal,original_municipality=n['municipality'],canton=n['canton'],e=n['e'],n=n['n'],description=desc,source=n['source'],capture_dates=[readable_date(d) for d in s['source_dates']],raw_capture_dates=s['source_dates'],joint_view_ids=joint_ids,constituent_mean_contains_joint_view=n['role']!='joint' and bool(joint_ids),supported_views=n['supported_views'],retained_support_fraction=n['support_fraction'],same_view_role=p['same_view_role'],cautions=caution,field_status=SPECIAL.get(cid,'Field option; stationary access, recording footprint and current appearance require reconnaissance.'),access_summary=access_text,access_evidence=urls,access_record_file=a.get('evidence_file'),access_record=ar,photos=imgs,environment=s['environment_summary'],boundary=s['boundary'],comparison_suggestions=comp['comparison_suggestions'][str(cid)],map_url=ar.get('map_url',f"https://map.geo.admin.ch/#/map?lang=en&center={n['e']:.3f},{n['n']:.3f}&z=10&crosshair=marker,{n['e']:.3f},{n['n']:.3f}"))
  sites.append(site)
 byid={s['capture_id']:s for s in sites};families=[]
 for pid,title,why,examples in FAMILIES:
  analysis=json.loads((ANALYSIS/'candidates'/f'{int(pid[1:]):04d}.json').read_text())
  fam=dict(pattern_id=pid,title=title,question=why,ids=[s['capture_id'] for s in sites if s['pattern_id']==pid],conditions=analysis['conditions'],model_category=analysis['category'],residual_fraction_interval=analysis['copula']['bootstrap_residual_fraction_interval'],comparisons=[])
  for a,b,t,reason in examples:fam['comparisons'].append(dict(a=a,b=b,title=t,rationale=reason,measurements=pairs[tuple(sorted([a,b]))]))
  families.append(fam)
 files=['BANK_NOMINEES.json','context/CONTEXT.json','PHOTO_REVIEW_INPUT.json','COMPARISONS.json']+vf+list(ab)
 result=dict(schema='human-study-physical-site-options-v1',created_at=datetime.now(timezone.utc).isoformat(),status='reviewed_options_not_adopted_study_panel',candidate_cap=None,reviewed_locations=len(sites),reviewed_photos=sum(len(s['photos']) for s in sites),search_scope={'searched_reference_captures':262144,'pattern_leads':7,'all_controlled_representatives':3461,'retained_role_alternatives':252,'canonical_potential_universe':9945391,'scope_statement':'This first illustrated menu comes from seven exploratory leads in the reference bank. It is neither exhaustive nationwide site selection nor a national optimum. All canonical coordinates remain potential locations; 252 retained nominations include189 not yet photograph/access-reviewed.'},protocol='Physical options do not change the standing12singleton+3temporal-pair allocation:18exposures at15locations. These options are not a substitute temporal-pair inventory.',families=families,sites=sites,bindings={f:sha(OUT/f) for f in files},producer_sha256=sha(Path(__file__)),access_research_count=len(access),complete_option_review=set(access)==set(nr),meaning='Historical photographs and frozen scores support fieldsite choice. New audiovisual panoramas require their own scores. Human similarity, attention, EEG, affect and familiarity are study responses, not inferred site qualities.')
 (OUT/'SITE_OPTIONS.json').write_text(json.dumps(result,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
 # The HTML is a static local field report, not an interactive discovery tool.
 parts=['''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Human study · site options</title><style>
 :root{color-scheme:light;--paper:#f6f4ee;--ink:#202725;--muted:#53645e;--rule:#cdd4cd;--accent:#175e50}*{box-sizing:border-box}body{margin:0;background:var(--paper);color:var(--ink);font:16px/1.5 system-ui,sans-serif}main{max-width:1240px;margin:auto;padding:40px 32px}a{color:var(--accent);text-underline-offset:3px}h1{font-size:52px;line-height:1.1;max-width:840px;letter-spacing:-2px;margin:20px 0}h2{font-size:32px;line-height:1.2;margin:12px 0}h3{font-size:23px;line-height:1.3;margin:0 0 10px}p{max-width:980px}small,.muted{color:var(--muted)}.eyebrow{font-size:12px;letter-spacing:2px;text-transform:uppercase}.intro{font-size:21px;max-width:940px}.callout{border-left:4px solid var(--accent);padding:12px 22px;background:#e9eee7;margin:24px 0}.toc{display:grid;grid-template-columns:repeat(auto-fit,minmax(240px,1fr));gap:10px;margin:28px 0}.toc a{display:block;padding:15px;background:white;border:1px solid var(--rule);text-decoration:none}.family{padding-top:48px;margin-top:48px;border-top:2px solid var(--ink)}.comparison{background:#edf0e8;padding:22px;margin:18px 0}.comparison p{margin:8px 0}.stats{font-size:14px;color:var(--muted)}.cards{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:24px}.site{background:white;border:1px solid var(--rule);padding:20px;scroll-margin-top:20px}.photos{display:grid;grid-template-columns:1fr 1fr;gap:6px}.photos img{display:block;width:100%;aspect-ratio:1.6;object-fit:contain;background:#151c19}.photos figcaption{font-size:11px;line-height:1.3;margin-top:4px}.photos figure{margin:0}.role{font-size:12px;color:var(--muted);text-transform:uppercase;letter-spacing:.7px}.coords{font:13px/1.5 ui-monospace,monospace}.caution{font-size:14px;border-left:3px solid #c08c36;padding-left:12px}.site ul{padding-left:20px}.site li{margin:5px 0}.sources{font-size:13px}details{margin-top:13px}summary{cursor:pointer;color:var(--accent)}table{border-collapse:collapse;font-size:12px;width:100%;margin:12px 0}td,th{padding:5px;border-bottom:1px solid var(--rule);text-align:left}footer{margin-top:40px;padding:30px 0;border-top:1px solid var(--rule);font-size:14px}@media(max-width:760px){main{padding:24px 16px}h1{font-size:38px}.cards{grid-template-columns:1fr}}@media print{body{background:white}main{padding:0}.site{break-inside:avoid}.cards{display:block}.site{margin:12px 0}.family{break-before:page}details{display:block}a{color:inherit}.toc{display:none}}
 </style><main><div class="eyebrow">Landscape Signatures · human-study preparation · 13 October 2026</div><h1>Sites to compare, with options to choose from</h1>''']
 parts.append(f'<p class="intro">{len(sites)} photograph-reviewed locations, organized around useful comparisons. No eight-to-ten cap and no final panel imposed.</p>')
 parts.append('<p>Begin with the comparisons below, then inspect the alternatives in each group. Each location includes the exact historical photographs, LV95 coordinates, model role, environmental context and field constraints. Four railway-vehicle points are retained as diagnostic counterexamples, not recommended stationary field sites.</p>')
 parts.append('<div class="callout"><strong>What the set is for.</strong> Relate measured landscape structure to human similarity judgments, attention, perception, EEG, affect and familiarity. The computational evidence proposes contrasts; it does not supply human responses or establish landscape quality. The standing eighteen-exposure protocol remains unchanged, including its temporal arm.</div>')
 parts.append('<p><strong>Capture averages are not panoramic controls.</strong> Thirty-five of the 42 constituent-only capture averages contain an archived view satisfying both conditions. Eight locations have no single view matching their nominated average role. Those flags are visible on every card. New 360° stimuli must be scored as shown, and gaze direction matters for interpretation.</p><p><strong>Why these options?</strong> Seven exploratory leads from the completed national-structure synthesis supply examples of recurrence, constituent differences and informative failures. Nominations used all 2,112 frozen scene coordinates jointly with ten environmental fields, followed by exact-photo review, three-radius metadata and actual site-pair distances. This is a reasoned starting menu from the 262,144-capture reference bank, not an exhaustive search of all 9,945,391 canonical coordinates. The 63-location review budget is not an eligibility limit; 252 underlying role nominations remain preserved.</p>')
 parts.append('<p class="muted">Map checks establish road/path context, not permission to stop with recording equipment. Exact historical coordinates are never replaced with an easier nearby point. Any relocation or new 360° panorama needs its own recorded coordinate and model score. Photographs are recovered full-view archive thumbnails, not complete new spherical stimuli.</p><nav class="toc">')
 for f in families:parts.append(f'<a href="#{f["pattern_id"]}">{H(f["title"])}<br><small>9 reviewed locations · 3 prepared comparisons</small></a>')
 parts.append('</nav><p><a href="SITE_OPTIONS.json">Structured evidence and all 63 options</a> · <a href="BANK_NOMINEES.json">All 252 retained role nominations</a> · <a href="COMPARISONS.json">All 1,953 bounded option-pair comparisons</a></p>')
 def link(cid):return f'<a href="#site-{cid}">{H(byid[cid]["label"])} ({cid})</a>'
 for f in families:
  parts.append(f'<section class="family" id="{f["pattern_id"]}"><div class="eyebrow">{H(f["pattern_id"])} · exploratory comparison family</div><h2>{H(f["title"])}</h2><p class="intro">{H(f["question"])}</p>')
  ci=f['residual_fraction_interval'];stat='Residual tail dependence in the reference-bank analysis' if f['model_category']=='residual_tail_dependence' else 'No resolved excess beyond the fitted dependence control'
  parts.append(f'<p class="stats">{H(stat)}. Descriptive block-bootstrap residual interval: {100*ci[0]:.2f} to {100*ci[1]:.2f} percentage points. This is not a semantic confidence score or a confirmatory landscape-class test.</p>')
  for ex in f['comparisons']:
   p=ex['measurements'];parts.append(f'<div class="comparison"><h3>{H(ex["title"])}</h3><p>{link(ex["a"])} ↔ {link(ex["b"])}</p><p>{H(ex["rationale"])}</p><p class="stats">Separation {p["geographic_distance_m"]/1000:.2f}km · environment rank-RMS {p["environment_bank_rank_rms"]:.3f} · full / content / configuration distances {p["full_profile_distance"]:.3f} / {p["content_distance"]:.3f} / {p["configuration_distance"]:.3f}. Same source: {str(p["same_source"]).lower()}; same year: {str(p["same_year"]).lower()}.</p></div>')
  parts.append('<div class="cards">')
  for cid in f['ids']:
   s=byid[cid]; role={'joint':'Both coordinate conditions','a_only':'First condition only, in capture average','b_only':'Second condition only, in capture average'}[s['role']]
   parts.append(f'<article class="site" id="site-{cid}"><div class="role">{H(role)} · capture {cid}</div><h3>{H(s["label"])}</h3><div>{H(", ".join(s["municipality"]))}, {H(s["canton"])}</div><p class="coords">EPSG:2056 E {s["e"]:.2f} · N {s["n"]:.2f}<br><a href="{H(s["map_url"])}">Open exact point on official map</a></p><div class="photos">')
   for im in s['photos']:
    match=im['global_index'] in s['same_view_role']['matching_view_ids'];parts.append(f'<figure><a href="{H(im["file"])}"><img loading="lazy" src="{H(im["file"])}" alt="{H(s["label"])} historical view {im["global_index"]}"></a><figcaption>View {im["global_index"]} · {im.get("n_usable","?")}/64 retained cells · {"role match" if match else "different view role"}</figcaption></figure>')
   parts.append(f'</div><p>{H(s["description"])}</p><p class="stats">{H(s["source"])} · {H("; ".join(s["capture_dates"]))}<br>{s["supported_views"]} supported views · mean retained-cell support {100*s["retained_support_fraction"]:.1f}%</p>')
   role_status=f"{len(s['same_view_role']['matching_view_ids'])}/{s['supported_views']} archived directions match the capture-average role."
   if s['constituent_mean_contains_joint_view']:role_status+=' Other directions include BOTH conditions; this is not whole-panorama absence.'
   if s['same_view_role']['status']!='supported':role_status+=' No single archived direction matches the nominated role; do not use as a clean constituent-only control.'
   parts.append(f'<p class="caution"><strong>View consistency:</strong> {H(role_status)}</p>')
   parts.append(f'<p><strong>Field role:</strong> {H(s["field_status"])}</p><p><strong>Access evidence:</strong> {H(s["access_summary"])}</p>')
   if s['municipality']!=[s['original_municipality']]:parts.append(f'<p class="caution">Original 2025 generalized municipality join: {H(s["original_municipality"])}. Current official point query: {H(", ".join(s["municipality"]))}. Exact coordinate preserved.</p>')
   if s['cautions']:parts.append('<details><summary>Photograph and comparison qualifications</summary><ul>'+''.join(f'<li>{H(t)}</li>' for t in s['cautions'])+'</ul></details>')
   partners=[]
   for ex in f['comparisons']:
    if cid in [ex['a'],ex['b']]:partners.append(ex['b'] if ex['a']==cid else ex['a'])
   if not partners:partners=list(dict.fromkeys(t['capture_id'] for t in s['comparison_suggestions']))[:2]
   parts.append('<p><strong>Compare with:</strong> '+', '.join(link(i) for i in partners)+'.</p>')
   parts.append('<details><summary>Environmental measurements at 512 / 1,024 / 2,048 m</summary><table><tr><th>Measurement</th><th>512m</th><th>1,024m</th><th>2,048m</th></tr>')
   for k,title,mult in [('building_cover','Building footprint cover (%)',100),('forest_cover','Forest cover (%)',100),('water_cover','Water cover (%)',100),('agriculture_fraction','Agriculture point fraction (%)',100),('road_m_per_ha','Road length (m/ha)',1),('population_per_ha','Reported population /ha',1),('elevation_m','Neighborhood mean elevation (m)',1)]:
    vals=[s['environment'][r].get(k) for r in ['512','1024','2048']];parts.append('<tr><td>'+title+'</td>'+''.join(f'<td>{v*mult:.1f}</td>' if v is not None else '<td>missing</td>' for v in vals)+'</tr>')
   parts.append('</table><p class="stats">Neighborhood measurement definitions differ; these fractions are not a single composition. Current prepared metadata does not establish historical conditions. All 63points pass the 1,024 m inside-Switzerland rule against the generalized 2025 G1 boundary; generalization uncertainty remains.</p></details>')
   if s['access_evidence']:parts.append('<details class="sources"><summary>Official sources checked 13 October 2026</summary><ul>'+''.join(f'<li><a href="{H(u["url"])}">{H(u["label"])}</a>{": "+H(u["finding"]) if u.get("finding") else ""}</li>' for u in s['access_evidence'])+'</ul></details>')
   parts.append('</article>')
  parts.append('</div></section>')
 parts.append('''<footer><h2>How to use the choices</h2><p>Choose comparisons, then locations: retain some recurrence across places, some differences within similar surroundings, and at least one case where numerical and visible evidence disagree. This menu does not allocate the final eighteen exposures. The existing temporal-pair inventory remains a separate arm. Feasibility checks can narrow the options after your travel and recording constraints are known.</p><p><strong>What is already done:</strong> exact photo identities checked; 246 views reviewed; all 63selected capture means recovered from frozen release shards; three-radius environmental context joined; all 1,953pairs among these 63 locations measured; all 21comparison stories linked to their endpoints. No new fitting, GPU work or cloud compute.</p><p><strong>What remains before recording:</strong> confirm a stationary footprint at the exact point, present-day appearance and access conditions; record actual coordinates/date/heading/audio conditions; score the new panoramic stimuli. A historical capture-average threshold category does not constrain what a participant sees across 360°. Participant-specific familiarity, perceived meaning and quality are measured during the study.</p><p><strong>Distance definitions:</strong> full distance uses all 2,112 frozen scene coordinates. Configuration is recovered by inverse rotation into the 64-dimensional configuration block; content uses the orthogonal complement. Raw block scales differ. Environmental rank-RMS gives equal weight to ten field midranks against the eligible reference bank. It is a descriptive comparison, not propensity matching or an information-optimal experimental design. Full three-radius fields, missingness, acquisition-support qualifications and evidence bindings are preserved in the accompanying JSON files.</p><p><a href="context/CONTEXT.json">Exact context and bindings</a> · <a href="CONTEXT_REVIEW.json">Independent context audit</a> · <a href="COMPARISONS_REVIEW.json">Independent distance audit</a> · <a href="SEARCH_PLAN.json">Exploratory search scope</a></p></footer></main></html>''')
 (OUT/'SITE_OPTIONS.html').write_text('\n'.join(parts))
 print(json.dumps({'sites':len(sites),'photos':sum(len(s['photos']) for s in sites),'access_research_count':len(access),'html':str(OUT/'SITE_OPTIONS.html')}))
if __name__=='__main__':main()
