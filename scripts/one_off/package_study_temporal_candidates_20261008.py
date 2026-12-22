#!/usr/bin/env python3
"""Freeze a reviewable feasibility packet, preserving rejected viewpoints and limitations."""
import html,json,math
import pandas as pd
import study_temporal_candidates_20261008 as M

ASSESSMENTS={
 'suurstoffi':dict(status='strong construction contrast candidate',label='Suurstoffi East, Rotkreuz',
  observation='2013 panorama shows open ground and construction staging beside the railway. The 2021 capture shows a built street frontage, occupied buildings and parking at the corresponding position. Construction is already occurring elsewhere in the earlier panorama; this is before the buildings that now occupy this frontage, not a pristine pre-development district.',
  limitation='Google-to-Apple comparison; camera, illumination and field-of-view alignment remain to be controlled. Both are late-summer captures.',
  project_source='https://www.bgp.ch/en/projects/suurstoffi-site-east-phase-rotkreuz',project_dates='Architect documents Suurstoffi East as2014–2017; local registry records also date surviving nearby buildings to2015,2017 and2019.'),
 'franklin':dict(status='strong construction contrast candidate',label='Oerlikon station / Franklinturm, Zürich',
  observation='The 2014 panorama shows the station frontage before the Franklinturm. The 2025 capture shows the new tower and a changed station frontage/public realm. This is a compound redevelopment contrast; it does not isolate the tower from the station works.',
  limitation='Google-to-Apple comparison; camera and lighting differ. Both captures are late summer. Align the tower-facing azimuth and field of view before stimulus use.',
  project_source='https://www.porr.ch/projekte/detail/franklinturm',project_dates='Contractor gives tower construction August2019–May2023; the city separately documents station works through2016.'),
 'papieri':dict(status='reserve: construction-in-progress comparison',label='Papieri vicinity, Cham',
  observation='A new frontage is visible between the 2021 and2024 views, with enduring neighbouring buildings and road layout providing correspondence. The earlier scene already contains cranes/construction; the precise building/phase needs to be isolated before describing it as pre-project.',
  limitation='Apple-to-Apple CAR comparison and similar season, but8.92m displacement creates appreciable near-field parallax. The site is a reserve, not a certified clean before/after of the whole Papieri development.',
  project_source='https://www.papieri-cham.ch/en/news/news-detail/building-permits-granted-for-the-second-phase-of-construction-on-the-papieri-site',project_dates='December2021 announcement documents staggered second-phase starts; it does not by itself identify the building in this particular field of view.'),
 'europaallee':dict(status='rejected viewpoint for this construction arm',label='Zürich HB platform near Europaallee',
  observation='Both panoramas are dominated by railway platforms and canopy. High nearby dated-building burden does not translate into a clear view of the redevelopment. The coordinates match, but this viewpoint fails the visible-intervention requirement.',
  limitation='Do not include this pair merely because its100m construction proxy is high. Other viewpoints in the area were not exhaustively ruled out.',
  project_source=None,project_dates=None),
}

def main():
 root=M.OUT;picks=json.loads((root/'quantitative_review/review_selection.json').read_text())['pairs']
 links={r['site']:r for r in json.loads((root/'canonical_links.json').read_text())['links']}
 footprints=pd.read_parquet(root/'nearby_footprints.parquet')
 checks=[]
 # Independent scalar calculation against the vectorized interval/radius instrument.
 for r in picks:
  total=known=interval=0.
  for f in footprints.itertuples():
   if math.dist((f.centroid_e,f.centroid_n),(r['before_e'],r['before_n']))>100:continue
   total+=f.footprint_area_m2
   if f.year_valid is True and f.year_period_conflict is False and math.isfinite(f.GBAUJ):
    known+=f.footprint_area_m2
    if r['before_year']<f.GBAUJ<r['after_year']:interval+=f.footprint_area_m2
  for key,val in [('total_record_area_r100',total),('dated_record_area_r100',known),('interval_record_area_r100',interval)]:
   assert math.isclose(r[key],val,rel_tol=1e-12,abs_tol=1e-7),(r['site'],key,r[key],val)
  assert math.isclose(math.dist((r['before_e'],r['before_n']),(r['after_e'],r['after_n'])),r['separation_m'],abs_tol=1e-8)
  checks.append(dict(site=r['site'],scalar_radius_year_area_check=True,distance_check=True))
  r.update(ASSESSMENTS[r['site']]);r['canonical_link']=links[r['site']]
  receipt_path=root/'quantitative_review/review'/r['site']/'receipt.json'
  receipt=json.loads(receipt_path.read_text());assert M.sha(receipt['sheet'])==receipt['sheet_sha256']
  for source in receipt['source_images']:
   sources=source['source'].get('tiles',[source['source']])
   for item in sources: assert M.sha(item['path'])==item['sha256']
  r['contact_sheet']=receipt['sheet'];r['pixel_receipt_sha256']=M.sha(receipt_path)
 assert [y for y in [2013,2014,2020,2021] if 2013<y<2021]==[2014,2020]
 packet=dict(status='candidate identification completed; no final site/stimulus adoption',
  scope='eight purposive project seeds plus eight spatially separated national construction-burden cells; bounded provider queries, not exhaustive Swiss temporal coverage',
  matches_are='reported capture positions within10m; not a positional-accuracy guarantee',
  construction_proxy='sum of current full footprint-record area with uniquely associated, valid nonconflicting exact GWR year strictly between capture years / all current footprint-record area whose centroid lies within100m of the earlier capture; not historical net change',
  findings=picks,checks=checks,model_values_used=False,raw_sources_unchanged=True,
  input_sha256={str(p):M.sha(p) for p in [M.SPEC,root/'enriched_summary.json',root/'screen/DONE.json',root/'local/DONE.json',root/'canonical_links.json',root/'quantitative_review/review_selection.json',root/'support_checks.json']},
  implementation_sha256=M.sha(__file__))
 M.dump(root/'CANDIDATE_REVIEW.json',packet)
 esc=html.escape;parts=['<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Construction-change panorama candidates</title><style>body{font:17px/1.55 system-ui;max-width:1150px;margin:40px auto;padding:0 24px;background:#faf9f5;color:#252525}h1{font-size:32px}h2{margin-top:48px}img{width:100%;border:1px solid #ccc}table{border-collapse:collapse;width:100%}td,th{text-align:left;border-bottom:1px solid #ccc;padding:9px}small{color:#555}.badge{font-weight:650}a{color:#205d83}</style><h1>Construction-change panorama candidates</h1><p>Two strong candidates, one reserve, and one rejected viewpoint. Source pixels and capture positions were checked. These are feasibility findings for the supplementary2–4-pair arm; the main18-site design remains separate.</p><p>Sheets below show the original Google equirectangular image or Apple camera faces. They have <b>not been aligned to a common azimuth, pitch or field of view</b> and are not study-ready stimuli.</p>']
 for name in ['suurstoffi','franklin','papieri','europaallee']:
  r=next(q for q in picks if q['site']==name)
  parts.extend([f'<h2>{esc(r["label"])}</h2><p class="badge">{esc(r["status"])}</p>',f'<p>{esc(r["before_provider"])} {esc(r["before_date"])} → {esc(r["after_provider"])} {esc(r["after_date"])}. Reported position difference: <b>{r["separation_m"]:.2f}m</b>.</p>',f'<p>{esc(r["observation"])}</p>',f'<p>{esc(r["limitation"])}</p>'])
  img=str(__import__('pathlib').Path(r['contact_sheet']).relative_to(root))
  parts.append(f'<img src="{esc(img)}" alt="Original panorama evidence for {esc(r["label"])}">')
  parts.append(f'<p>100m screening support: {r["interval_record_area_r100"]:,.0f}m² current footprint-record area dated between captures; {r["interval_share_total_r100"]:.1%} of all current footprint-record area. Exact-year coverage: {r["exact_year_coverage_r100"]:.1%}. This is surviving construction burden, <b>not net land-cover change</b>.</p>')
  parts.append(f'<p><small>Before ID: {esc(r["before_pano_id"])}; after ID/build: {esc(r["after_pano_id"])}/{esc(r["after_build_id"])}. Exact-ID image rows already in corpus: {int(r["before_held_image_rows"])}/{int(r["after_held_image_rows"])}. Review pixels have now been acquired separately.</small></p>')
  if r['before_panorama_url']:parts.append(f'<p><a href="{esc(r["before_panorama_url"])}">Open exact earlier Google panorama</a></p>')
  if r['project_source']:parts.append(f'<p><a href="{esc(r["project_source"])}">Primary project chronology</a>: {esc(r["project_dates"])}</p>')
 parts.append('<p><a href="CANDIDATE_REVIEW.json">Full identities, coordinates, canonical links, measurements and verification</a></p></html>')
 (root/'review.html').write_text('\n'.join(parts))
 M.dump(root/'PACKET_VERIFIED.json',dict(passed=True,candidate_packet_sha256=M.sha(root/'CANDIDATE_REVIEW.json'),html_sha256=M.sha(root/'review.html'),checks=checks))
 print('PASS: source pixel hashes, scalar interval-area checks, exact distances, canonical links; packet written',flush=True)

if __name__=='__main__':main()
