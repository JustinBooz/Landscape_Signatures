"""Render the measured proposal; never invent landscape names or human validation."""
import json,html,os,math
from pathlib import Path
from PIL import Image,ImageOps,ImageDraw
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'outputs/human_study_20261001/learned_comparative_sites_20261007'
def e(v):return html.escape(str(v))
def main():
 if (OUT/'WITHDRAWN.json').exists():
  raise SystemExit('WITHDRAWN: preserve the withdrawal notice; this proposal must not be rendered as a study selection.')
 r=json.loads((OUT/'panel_proposal.json').read_text());pairs=json.loads((OUT/'comparison_table.json').read_text());sites=r['sites'];m=r['metrics'];byid={s['site_id']:s for s in sites}
 imgs=OUT/'images';imgs.mkdir(exist_ok=True)
 def imagepath(p):
  path=Path(p)
  if not path.exists():return None
  target=imgs/path.name
  if not target.exists():target.symlink_to(path)
  return 'images/'+path.name
 for s in sites:s['display_images']=[v for p in s['images'] if (v:=imagepath(p))]
 css='''body{font:16px/1.55 system-ui;margin:0;color:#22332d;background:#f4f3ee}main{max-width:1200px;margin:auto;padding:32px}h1{font-size:36px;line-height:1.15}h2{margin-top:36px}a{color:#175b65}small,.sub{color:#52645d}.badge{display:inline-block;background:#e6dfb7;padding:4px 10px;border-radius:4px}.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(340px,1fr));gap:20px}.card{background:white;padding:18px;border-top:4px solid #315f50}.photos{display:grid;grid-template-columns:1fr 1fr;gap:4px}.photos img{width:100%;height:150px;object-fit:contain;background:#17221d}table{width:100%;border-collapse:collapse;font-size:14px;background:white}th,td{padding:8px;border-bottom:1px solid #ddd;text-align:left}thead{position:sticky;top:0;background:#e0e9e4}details{margin:8px 0}.notice{border-left:4px solid #ab7637;padding:12px;background:#fff4dc}.metric{font-size:26px;font-weight:650}.cols{display:flex;gap:30px;flex-wrap:wrap}input,select{font:inherit;padding:7px;margin-right:8px}svg{background:white;width:100%;height:auto}nav a{margin-right:14px}code{overflow-wrap:anywhere}li{margin:5px 0}.wrap{overflow:auto}'''
 h=['<!doctype html><html lang=en><meta charset=utf-8><meta name=viewport content="width=device-width, initial-scale=1">',f'<title>18 sites: learned comparative panel</title><style>{css}</style><main>',
 '<span class=badge>PROPOSED EXPERIMENTAL PANEL · 7 OCTOBER 2026</span><h1>Which collection of sites makes the human study informative?</h1>',
 '<p>These 18 locations were selected together from measured content, configuration, geographic predictions and footprint-matched local departures. Each location contributes comparisons with the other 17. The geographic fits directly enter the selection.</p>',
 '<nav><a href="#method">Method</a><a href="#sites">18 sites</a><a href="#comparisons">Comparisons</a><a href="#sensitivity">Sensitivity</a><a href="proposed_18_sites.csv">Coordinates CSV</a><a href="panel_proposal.json">Full record</a></nav>',
 f'<div class=cols><p><span class=metric>{r["candidate_count"]}</span><br>scored candidate locations</p><p><span class=metric>18</span><br>proposed locations</p><p><span class=metric>153</span><br>possible comparisons, statistically dependent</p></div>',
 '<p class=notice>Human attention alignment is the study question, not a prerequisite for selection. This is a bounded experimental sample from an existing atlas, not a representative national sample or a proven optimum for unknown human responses. Site access, recapture positions and persistence require field verification. Archived views are not certified full study panoramas.</p>',
 '<h2 id=method>What this collection is designed to distinguish</h2><p>The design asks whether differences in content, configuration, learned geographic structure and local departure can be distinguished across the collection. It retains ordinary agreement and intermediate relationships, as well as potential contrasts. Named landscape meanings require photographs; no axis labels or caption-derived exclusions were used.</p>',
 '<p>The proposed numerical criterion rewards spread and low collinearity among four pair-distance descriptors, after adjustment for source-pair category, acquisition time, visible-region coverage and physical distance. It uses a stabilized covariance determinant. This is a geometric design proxy, not a power calculation, gaze predictor or Fisher-information estimate. The 153 comparisons are not 153 independent observations.</p>',
 '<details><summary>Exact design and input provenance</summary><p><a href="proposed_design.json">Design recorded before selection</a> · <a href="candidate_scoring_receipt.json">Scoring receipt and identities</a> · <a href="comparison_table.csv">All comparison descriptors</a></p><p>Observed visual coefficients and geographic fields use the same original W/B/means/shrinkage identities. Common-footprint geographic profiles use R64; each local departure averages theta − R_E f over its actual recorded views. Configuration distances use the training-cell-weighted reconstructed-field metric. Final release attachment and acquisition images must be checked before freezing the study panel.</p></details>']
 xs=[s['easting'] for s in sites];ys=[s['northing'] for s in sites];xmin,xmax=min(xs),max(xs);ymin,ymax=min(ys),max(ys)
 svg=['<svg viewBox="0 0 1000 540" role=img aria-label="Locations in Swiss LV95 coordinates"><text x=25 y=30>Location diagram · EPSG:2056 · not an access or route map</text>']
 for s in sites:
  x=65+865*(s['easting']-xmin)/max(xmax-xmin,1);y=480-395*(s['northing']-ymin)/max(ymax-ymin,1)
  svg.append(f'<a href="#{e(s["site_id"])}"><circle cx="{x:.1f}" cy="{y:.1f}" r=8 fill="#315f50"/><text x="{x+10:.1f}" y="{y+4:.1f}" font-size=15>{s["number"]}</text><title>{e(s.get("municipality"))} — {e(s["site_id"])}</title></a>')
 svg+=['<text x=25 y=525>Numbers correspond to the site cards below. Geographic proximity does not establish independent capture.</text></svg>'];h+=svg
 h+=['<h2 id=sites>The proposed collection</h2><div class=grid>']
 for s in sites:
  title=s.get('municipality')or s.get('biogeographic_subregion')or s['site_id'];h+=[f'<article class=card id="{s["site_id"]}"><h3>{s["number"]}. {e(title)}</h3>',f'<p class=sub>{e(s["site_id"])} · {e(s["source"])} · {e(", ".join(s.get("dates")or []))}</p><div class=photos>']
  for j,p in enumerate(s['display_images'][:4]):h.append(f'<a href="{p}"><img loading=lazy src="{p}" alt="Recorded view {j+1} for site {s["number"]}"></a>')
  h+=['</div>',f'<p>LV95: {s["easting"]:.1f}, {s["northing"]:.1f}<br>Lat/lon: {s["lat"]:.6f}, {s["lon"]:.6f}</p><ul>']
  for role in s['roles']:h.append(f'<li>{e(role)}</li>')
  h+=['</ul>',f'<p class=sub>{s["observed_views"]} scored views · dependence group {s["known_group"]} · photographic review: {e(s["photo_review"])} · field access: not checked.</p>', '<details><summary>Replacements with the other 17 held fixed</summary><ol>']
  for z in s['replacements']:h.append(f'<li>{e(z.get("municipality")or z["site_id"])} ({e(z["site_id"])}) — objective change {z["score_change"]:+.3f}; LV95 {z["easting"]:.0f}, {z["northing"]:.0f}</li>')
  h+=['</ol><p>These replacements preserve the collection criterion, not a fixed pair or named landscape type. Photograph and access checks also apply.</p></details></article>']
 h+=['</div><h2 id=comparisons>Questions supported by the comparisons</h2><p>The labels below identify measured opportunities for human comparisons. Similar/different/intermediate refer to candidate-pool distance thirds and are descriptive, not validated perceptual thresholds. These are observational contrasts, not controlled interventions proving causality.</p><input id=search placeholder="Find municipality or site"><select id=kind><option value="">All relationships</option><option>similar content / different configuration</option><option>similar geographic profile / different observed scene</option><option>similar observed scene / different geographic profile</option><option>intermediate relationship</option><option>ordinary agreement</option></select><div class=wrap><table id=pairs><thead><tr><th>Sites</th><th>Question opportunity</th><th>Content</th><th>Configuration</th><th>Geographic</th><th>Departure</th><th>Capture</th></tr></thead><tbody>']
 for p in sorted(pairs,key=lambda p:(p['relationship']=='mixed measured relationship',p['relationship'])):
  a=byid[p['site_a']];b=byid[p['site_b']]
  h.append(f'<tr><td><a href="#{a["site_id"]}">{a["number"]}. {e(a.get("municipality"))}</a><br><a href="#{b["site_id"]}">{b["number"]}. {e(b.get("municipality"))}</a></td><td>{e(p["relationship"])}</td>'+''.join(f'<td>{p[k+"_percentile"]:.2f}</td>' for k in ['content','configuration','geographic','departure'])+f'<td>{e(p["source_pair"])}<br>{p["separation_m"]/1000:.1f} km</td></tr>')
 h+=['</tbody></table></div><h2 id=sensitivity>Stability and the geographic contribution</h2><p>Overlap is not a pass/fail threshold: multiple collections can support similar comparisons. A low overlap means the named locations are sensitive and should not be described as uniquely necessary.</p><table><tr><th>Alternative design</th><th>Sites shared with primary</th><th>Objective under primary criterion</th><th>Geographic variation remaining after other descriptors</th></tr>']
 for name,v in r['variants'].items():h.append(f'<tr><td>{e(name)}</td><td>{v["overlap_with_primary"]}/18</td><td>{v["evaluated_under_primary"]:.3f}</td><td>{v["metrics_under_primary"]["geographic_remaining_variance_after_other_descriptors"]:.3f}</td></tr>')
 h+=['</table><p>The visual-only alternative excludes geographic profiles and local departures. Comparing it with the primary panel shows what the geographic fits contribute to the design proxy; it does not demonstrate human benefit in advance.</p><h3>Coverage and confounding checks</h3><table><tr><th>Descriptor</th><th>Near third</th><th>Middle third</th><th>Far third</th></tr>']
 for k,v in m['rank_bin_counts'].items():h.append(f'<tr><td>{e(k)}</td>'+''.join(f'<td>{a}</td>' for a in v)+'</tr>')
 h+=[f'</table><p>{m["known_groups"]} distinct recorded dependence groups; closest selected pair {m["min_separation_m"]:.0f} m; {m["same_source_pairs"]}/153 within-source comparisons. Sources: {e(m["sources"])}. Unknown sequence identities are disclosed, not presumed independent. Source/date/mask adjustment cannot remove every acquisition confound.</p>',
 '<h2>Before study freeze</h2><ol><li>Review every selected photograph and backup; confirm visible landscape and the stated comparative opportunity.</li><li>Verify safe lawful access, a reproducible acquisition position, current scene persistence and complete panorama capture. Historical camera coordinates are starting points.</li><li>Score the actual acquisition panoramas and confirm the comparisons survive viewpoint/date changes.</li><li>Finalize repeated pair assignments across participants, ordering, sound condition and the separate attention-analysis readout before human outcomes are seen.</li></ol>',
 '<p><a href="../questions.txt">Current human-study questions</a> · <a href="panel_proposal.json">Complete measured panel record</a> · <a href="comparison_table.csv">Comparison CSV</a> · <a href="proposed_18_sites.csv">18-site coordinates</a></p></main><script>function filter(){let q=document.querySelector("#search").value.toLowerCase(),k=document.querySelector("#kind").value;document.querySelectorAll("#pairs tbody tr").forEach(r=>r.hidden=!(r.textContent.toLowerCase().includes(q)&&r.textContent.includes(k)))}document.querySelector("#search").oninput=filter;document.querySelector("#kind").onchange=filter;</script></html>']
 (OUT/'index.html').write_text('\n'.join(h))
 # Review sheets display all available recorded views; no retouching or synthetic content.
 for page in range(3):
  group=sites[page*6:(page+1)*6];canvas=Image.new('RGB',(1200,len(group)*230),'#f4f3ee');draw=ImageDraw.Draw(canvas)
  for row,s in enumerate(group):
   y=row*230;draw.text((8,y+5),f"{s['number']}. {s.get('municipality')}  {s['source']}  {s['site_id']}",fill='black')
   for j,path in enumerate(s['images'][:4]):
    im=Image.open(path).convert('RGB');im.thumbnail((294,198));canvas.paste(im,(j*300+(294-im.width)//2,y+28+(198-im.height)//2))
  canvas.save(OUT/f'review_sheet_{page+1}.jpg',quality=90)
 print(OUT/'index.html')
if __name__=='__main__':main()
