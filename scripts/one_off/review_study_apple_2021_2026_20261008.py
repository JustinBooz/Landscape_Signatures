#!/usr/bin/env python3
"""Package the complete Apple repeat search and fetch a bounded source-photo panel."""
import argparse, html, json, math
from collections import Counter
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from PIL import Image, ImageDraw
import pillow_heif
from streetlevel import lookaround
import study_apple_2021_2026_20261008 as M

OUT=M.OUT

def plain(x):
 if isinstance(x,np.ndarray):return [plain(v) for v in x]
 if isinstance(x,np.generic):return plain(x.item())
 if isinstance(x,dict):return {str(k):plain(v) for k,v in x.items()}
 if isinstance(x,(list,tuple)):return [plain(v) for v in x]
 if isinstance(x,float) and not math.isfinite(x):return None
 return x

def collect():
 inventory=json.loads((OUT/'inventory/DONE.json').read_text())
 coverage=json.loads((OUT/'coverage/DONE.json').read_text())
 match=json.loads((OUT/'matching/DONE.json').read_text())
 assert coverage['complete'] and not coverage['failures']
 assert M.sha(OUT/'coverage/receipts.jsonl')==coverage['ledger_sha256']
 buildings=pd.read_parquet(OUT/'matching/building_coverage.parquet')
 assert M.sha(OUT/'matching/building_coverage.parquet')==match['building_coverage_sha256']
 assert buildings.GBAUJ.between(2022,2025).all()
 entrances=pd.read_parquet(OUT/'inventory/entrances.parquet');er=json.loads((OUT/'inventory/entrances_receipt.json').read_text());assert M.sha(OUT/'inventory/entrances.parquet')==er['sha256']
 entrances['address']=entrances.STRNAME.fillna('')+' '+entrances.DEINR.fillna('')+', '+entrances.DPLZ4.fillna('')+' '+entrances.DPLZNAME.fillna('')
 addresses=entrances.groupby('EGID').address.agg(lambda s:' / '.join(dict.fromkeys(s))).to_dict()
 buildings['registered_addresses']=buildings.EGID.map(addresses)
 byid=buildings.set_index('EGID');top=[];pairs=0;camera=Counter();months=Counter();endpoint_ids={'before':set(),'after':set()};supported=set();sample=[];best={};pair_ids=set()
 for p in sorted((OUT/'matching/parts').glob('*.parquet')):
  receipt=json.loads(p.with_suffix('.json').read_text());assert M.sha(p)==receipt['sha256']
  d=pd.read_parquet(p);assert len(d)==receipt['pairs'];pairs+=len(d)
  if not len(d):continue
  assert d.before_year.eq(2021).all() and d.after_year.eq(2026).all()
  assert d.separation_m.le(10+1e-8).all()
  assert d.nearest_building_before_m.le(100+1e-8).all() and d.nearest_building_after_m.le(100+1e-8).all()
  assert d.buildings_2026.eq(0).all()
  camera.update(zip(d.before_camera_type.fillna('UNKNOWN'),d.after_camera_type.fillna('UNKNOWN')))
  months.update(zip(d.before_month,d.after_month))
  for prefix in endpoint_ids:endpoint_ids[prefix].update(zip(d[prefix+'_pano_id'],d[prefix+'_build_id']))
  pair_ids.update(zip(d.before_pano_id,d.before_build_id,d.after_pano_id,d.after_build_id))
  supported.update(receipt['supported_egids'])
  nearest=d.sort_values(['same_camera_type','separation_m'],ascending=[False,True]).explode('egids').drop_duplicates('egids')
  for r in nearest.to_dict('records'):
   egid=int(r.pop('egids'));score=(not r['same_camera_type'],r['separation_m'])
   if egid not in best or score<best[egid][0]:
    g=byid.loc[egid]
    for prefix in ('before','after'):r['building_distance_'+prefix+'_m']=math.hypot(g.GKODE-r[prefix+'_e'],g.GKODN-r[prefix+'_n'])
    best[egid]=(score,dict(EGID=egid,**r))
  # At most 12 leading pairs per provider tile enter review triage. This cannot alter the national match outputs.
  top.append(d.sort_values(['same_camera_type','ground_area_sum_m2','separation_m'],ascending=[False,False,True]).head(12))
  sample.extend(d.iloc[[0,len(d)//2,-1]].to_dict('records'))
 for r in sample:
  assert math.isclose(math.hypot(r['before_e']-r['after_e'],r['before_n']-r['after_n']),r['separation_m'],abs_tol=1e-7)
  for egid in r['egids']:
   b=byid.loc[egid];assert 2022<=b.GBAUJ<=2025
   for prefix in ('before','after'):assert math.hypot(b.GKODE-r[prefix+'_e'],b.GKODN-r[prefix+'_n'])<=100+1e-7
 assert pairs==match['pair_rows'] and len(supported)==match['buildings_with_matched_pair']
 d=pd.concat(top,ignore_index=True) if top else pd.DataFrame()
 picks=[]
 if len(d):
  d=d.drop_duplicates(['before_pano_id','before_build_id','after_pano_id','after_build_id'])
  d=d.sort_values(['same_camera_type','ground_area_sum_m2','separation_m'],ascending=[False,False,True])
  for _,r in d.iterrows():
   if any(math.hypot(r.after_e-q['after_e'],r.after_n-q['after_n'])<1500 for q in picks):continue
   q=plain(r.to_dict());g=byid.loc[q['egids']].sort_values('GAREA',ascending=False)
   q['buildings']=plain(g.reset_index()[['EGID','GBAUJ','construction_month','GAREA','GGDENAME','GDEKT','GBEZ','GKODE','GKODN']].to_dict('records'))
   for entry in q['buildings']:entry['address']=addresses.get(entry['EGID'],'')
   q['municipality']=str(g.iloc[0].GGDENAME);q['canton']=str(g.iloc[0].GDEKT);q['rank']=len(picks)+1
   picks.append(q)
   if len(picks)==8:break
 report=dict(inventory=inventory,coverage={k:v for k,v in coverage.items() if k!='failures'},matching=match,camera_pair_counts=[dict(before=a,after=b,pairs=n) for (a,b),n in camera.items()],capture_month_pair_counts=[dict(before=a,after=b,pairs=n) for (a,b),n in months.items()],unique_before_panorama_builds=len(endpoint_ids['before']),unique_after_panorama_builds=len(endpoint_ids['after']),independent_scalar_checks=len(sample),triage_rule='Review only: same-camera first, then sum of available recent-building GAREA within100m descending, pair separation ascending; up to12 leading pairs per tile, >=1500m between panel viewpoints, eight panels maximum. Full national inventory and all matches are retained. Not final site selection.',panels=picks,script_sha256=M.sha(__file__))
 report['unique_pair_identities']=len(pair_ids);report['duplicate_pair_identity_rows']=pairs-len(pair_ids)
 M.dump(OUT/'SUMMARY.json',plain(report))
 M.save(OUT/'best_pair_per_building.parquet',pd.DataFrame([r for _,r in best.values()]))
 map_records=[];cities=sorted(buildings.GGDENAME.unique());city_ids={v:k for k,v in enumerate(cities)}
 for b in buildings.itertuples(index=False):
  flags=int(b.apple_2021_within100m)+2*int(b.apple_2026_within100m)+4*int(b.matched_pair_within10m)
  map_records.append([int(b.EGID),round(b.GKODE,1),round(b.GKODN,1),int(b.GBAUJ),city_ids[b.GGDENAME],plain(b.GAREA),flags,addresses.get(b.EGID,'')])
 M.dump(OUT/'map_data.json',dict(cities=cities,buildings=map_records,best_pairs={str(e):{k:plain(r[k]) for k in ['separation_m','building_distance_before_m','building_distance_after_m','before_pano_id','before_build_id','after_pano_id','after_build_id','before_date','after_date','before_camera_type','after_camera_type','before_lat','before_lon','after_lat','after_lon']} for e,(_,r) in best.items()}))
 buildings.to_csv(OUT/'building_coverage.csv',index=False)
 buildings[buildings.matched_pair_within10m].to_csv(OUT/'matched_buildings.csv',index=False)
 print(json.dumps({k:v for k,v in report.items() if k not in ('panels','inventory','coverage')},indent=2),flush=True)

def photos():
 pillow_heif.register_heif_opener();summary=json.loads((OUT/'SUMMARY.json').read_text());s=M.Session();auth=lookaround.Authenticator()
 for r in summary['panels']:
  dest=OUT/'review'/f'{r["rank"]:02d}';dest.mkdir(parents=True,exist_ok=True);receipts=[]
  canvas=Image.new('RGB',(1920,1000),'#f8f8f6');draw=ImageDraw.Draw(canvas)
  for row,prefix in enumerate(('before','after')):
   pid=r[prefix+'_pano_id'];bid=r[prefix+'_build_id']
   draw.text((10,row*500+8),f'{r["rank"]}. {r["municipality"]} ({r["canton"]}) | {r[prefix+"_date"]} | {r[prefix+"_camera_type"]} | pair displacement {r["separation_m"]:.2f}m',fill='#111111')
   for face in range(4):
    p=dest/f'apple_{pid}_{bid}_face{face}_z3.heic'
    if not p.exists():
     raw=lookaround.get_panorama_face((int(pid),int(bid)),face,3,auth,session=s);p.write_bytes(raw)
    im=Image.open(p).convert('RGB');im.thumbnail((478,438));canvas.paste(im,(face*480,row*500+52))
    draw.text((face*480+8,row*500+30),f'Original camera face {face}; orientation is independent',fill='#111111')
    jpg=p.with_suffix('.jpg');Image.open(p).convert('RGB').save(jpg,quality=94)
    receipts.append(dict(prefix=prefix,pano_id=pid,build_id=bid,face=face,raw_path=str(p.relative_to(OUT)),raw_sha256=M.sha(p),preview_path=str(jpg.relative_to(OUT)),preview_sha256=M.sha(jpg)))
  p=dest/'source_contact_sheet.jpg';canvas.save(p,quality=94)
  M.dump(dest/'receipt.json',dict(pair=r,source_images=receipts,contact_sheet=str(p.relative_to(OUT)),contact_sheet_sha256=M.sha(p),status='Unregistered original source faces. Not matched-azimuth study stimuli.'))
  print(f'Photos saved: {r["rank"]} {r["municipality"]} {p}',flush=True)

def package():
 s=json.loads((OUT/'SUMMARY.json').read_text());i=s['inventory'];m=s['matching'];c=s['coverage']
 findings=json.loads((OUT/'visual_review.json').read_text()) if (OUT/'visual_review.json').exists() else {}
 identity_findings=json.loads((OUT/'visual_review_by_identity.json').read_text()) if (OUT/'visual_review_by_identity.json').exists() else {}
 esc=lambda v:html.escape(str(v))
 parts=['<!doctype html><html><head><meta charset="utf-8"><title>Apple 2021 / 2026 · recent construction</title><style>body{font:17px/1.55 system-ui;max-width:1500px;margin:42px auto;padding:0 28px;color:#172423;background:#fafaf6}h1{font-size:38px}h2{margin-top:2em}img{width:100%;border:1px solid #ddd}table{border-collapse:collapse;width:100%;font-size:15px}td,th{text-align:left;padding:7px;border-bottom:1px solid #ddd}code{word-break:break-all;font-size:12px}a{color:#076456}.note{background:#eaf0ed;padding:16px;border-radius:7px}small{color:#536360}article{margin-bottom:60px}</style></head><body><h1>Recent construction · Apple 2021 / 2026</h1>',
 f'<p>Construction years <b>2022–2025</b>, inclusive. Apple capture years <b>2021 and 2026</b>. Each camera position is within 100 m of the same registered building point; panorama positions differ by at most 10 m.</p>',
 f'<p class="note">The held GWR export ({esc(", ".join(i["export_dates"]))}) contains <b>{i["construction_year_rows"]:,}</b> buildings recorded in the construction interval. <b>{i["query_eligible_buildings"]:,}</b> are existing, have valid coordinates and an unconflicted exact construction year. The remaining {i["excluded_buildings"]:,} are retained in the inventory but excluded from coverage querying.</p>',
 f'<p>All <b>{c["required_tiles"]:,}</b> required provider tiles were queried successfully. <b>{m["buildings_with_2021"]:,}</b> buildings have 2021 imagery nearby; <b>{m["buildings_with_2026"]:,}</b> have 2026; <b>{m["buildings_with_both_years"]:,}</b> have both. The ≤10 m condition yields <b>{m["pair_rows"]:,} panorama combinations</b> near <b>{m["buildings_with_matched_pair"]:,} buildings</b>. Combinations and buildings are not independent study sites.</p>',
 '<p>Downloads: <a href="inventory/buildings.parquet">all interval-year records, including exclusions</a> · <a href="building_coverage.csv">queryable buildings and coverage (CSV)</a> · <a href="matched_buildings.csv">buildings with matched pairs (CSV)</a> · <a href="SUMMARY.json">summary and exact candidate identities</a>.</p>',
 '<p>Coverage means metadata exposed by Apple at retrieval time. Missing construction years are not imputed. A registered year is not proof that an intervention is visible, nor that 2021 shows an undisturbed site. The photos below are original camera faces with independent orientations, not harmonized experimental stimuli.</p>',
 f'<p><a href="map.html">Explore all {i["query_eligible_buildings"]:,} queryable buildings on the interactive coverage map</a> · <a href="best_pair_per_building.parquet">One closest pair per matched building (same-camera preferred)</a>. The latter is a navigation convenience, not a visible-change ranking.</p>',
 '<h2>Capture types</h2><table><tr><th>2021 camera</th><th>2026 camera</th><th>Pair combinations</th></tr>']
 for r in s['camera_pair_counts']:parts.append(f'<tr><td>{esc(r["before"])}</td><td>{esc(r["after"])}</td><td>{r["pairs"]:,}</td></tr>')
 parts+=['</table>']
 examples=json.loads((OUT/'reviewed_examples.json').read_text()) if (OUT/'reviewed_examples.json').exists() else {'examples':[]}
 if examples['examples']:
  parts+=['<h2>Four promising inspected contrasts</h2><p>Each example shows a clearly visible building addition between2021 and2026, with car captures in both years and positions within10m. They illustrate different construction forms. They are candidates for the supplementary temporal comparison, not a representative sample or adopted study sites.</p>']
  for example in examples['examples']:
   r=example['pair'];n=example['review']
   parts+=[f'<article><h2>{esc(example["label"])}</h2><p>{esc(r["before_date"][:10])} → {esc(r["after_date"][:10])} · <b>{r["separation_m"]:.2f} m</b> · {esc(r["before_camera_type"])} → {esc(r["after_camera_type"])}</p>',f'<p class="note"><b>{esc(n["status"])}</b> — {esc(n["observation"])}</p>',f'<a href="{esc(example["contact_sheet"])}"><img src="{esc(example["contact_sheet"])}" alt="Before and after original source faces"></a>',f'<p><a href="{esc(example["source_receipt"])}">Exact panorama IDs, positions, buildings and image hashes</a></p></article>']
 parts+=['<p>Earlier inspected alternatives remain available: <a href="scout_midpoint/review/04/source_contact_sheet.jpg">Aesch tower</a> · <a href="scout_west/review/04/source_contact_sheet.jpg">Yverdon infill</a> · <a href="scout_west/review/02/source_contact_sheet.jpg">Eclépens industrial building</a>. <a href="scout_reviewed_examples.json">Their identities and qualifications</a>.</p>']
 parts+=['<h2>Other metadata-ranked views, including rejections</h2>',f'<p><small>{esc(s["triage_rule"])}</small></p>']
 featured={(e['pair']['before_pano_id'],e['pair']['after_pano_id']) for e in examples['examples']}
 for r in s['panels']:
  if (r['before_pano_id'],r['after_pano_id']) in featured:continue
  rank=str(r['rank']);p=OUT/'review'/f'{r["rank"]:02d}'/'receipt.json';receipt=json.loads(p.read_text()) if p.exists() else None
  identity=r['before_pano_id']+'|'+r['after_pano_id']
  if rank not in findings and identity in identity_findings:findings[rank]=identity_findings[identity]
  parts += [f'<article><h2>{r["rank"]}. {esc(r["municipality"])} · {esc(r["canton"])}</h2>',f'<p>{esc(r["before_date"][:10])} → {esc(r["after_date"][:10])} · <b>{r["separation_m"]:.2f} m displacement</b> · {esc(r["before_camera_type"])} → {esc(r["after_camera_type"])}. {r["building_count"]} qualifying buildings; available registered ground area sums to {r["ground_area_sum_m2"]:,.0f} m². Nearest qualifying building: {r["nearest_building_before_m"]:.1f} m before, {r["nearest_building_after_m"]:.1f} m after.</p>']
  if rank in findings:parts.append(f'<p class="note"><b>{esc(findings[rank]["status"])}</b> — {esc(findings[rank]["observation"])}</p>')
  if receipt:parts.append(f'<a href="{esc(receipt["contact_sheet"])}"><img src="{esc(receipt["contact_sheet"])}" alt="2021 and 2026 original camera faces"></a>')
  parts.append('<details><summary>Exact source identities and buildings</summary>')
  for prefix in ('before','after'):parts.append(f'<p>{prefix}: <code>pano {esc(r[prefix+"_pano_id"])} · build {esc(r[prefix+"_build_id"])}</code><br>{r[prefix+"_lat"]:.7f}, {r[prefix+"_lon"]:.7f}</p>')
  parts.append('<table><tr><th>EGID</th><th>Year</th><th>GAREA m²</th><th>Address</th><th>Register name</th></tr>')
  for b in r['buildings']:parts.append(f'<tr><td>{b["EGID"]}</td><td>{int(b["GBAUJ"])}</td><td>{esc(b["GAREA"])}</td><td>{esc(b.get("address",b["GGDENAME"]))}</td><td>{esc(b["GBEZ"] or "")}</td></tr>')
  parts.append('</table></details></article>')
 parts+=['<p>Supplementary temporal discovery only. No main-panel site selection, model interpretation or GPU work was performed.</p></body></html>'];(OUT/'review.html').write_text('\n'.join(parts))
 print(OUT/'review.html',flush=True)

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('stage',choices=['collect','photos','package','all']);a=p.parse_args()
 if a.stage in ('collect','all'):collect()
 if a.stage in ('photos','all'):photos()
 if a.stage in ('package','all'):package()
