#!/usr/bin/env python3
"""Publish completed revised city-core fits without hiding pending cities."""
import argparse
import html
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
SOURCE=ROOT/'graph_pipeline/outputs_v2_vitl_sparse_atom_gram_20260925/spatial_regions_adaptive'
GEN=SOURCE.parent/'spatial_regions_city_core_v2_20260928'
import sys
sys.path.insert(0,str(ROOT/'scripts/one_off'))
import name_adaptive_city_windows_20260928 as V

ap=argparse.ArgumentParser();ap.add_argument('--cell',type=int,choices=(25,50),required=True);args=ap.parse_args()
catalog=json.loads((SOURCE/'major_city_catalog.json').read_text())
atlas=GEN/f'atlas_{args.cell}m';(atlas/'cities').mkdir(parents=True,exist_ok=True)
rows=[];ready=0;receipts=[]
for city in catalog['cities']:
    fit=GEN/'production'/f'{args.cell}m'/city['fit_slug']
    complete=(fit/'windows_complete.json').exists()
    dest=atlas/'cities'/city['slug']
    if complete and not (dest/'index.html').exists():
        w={**city,'source_tag':f'{city["fit_slug"]}/window_00',
           'source_dir':str(fit/'window_00'),'dest_dir':str(dest),
           'support_levels':[10,20,30,50,100,300,1000],
           'map_K':[5,10,20,50,100,200,500]}
        V.build(w)
    is_ready=(dest/'index.html').exists();ready+=int(is_ready)
    links=' · '.join(f'<a href="cities/{city["slug"]}/index.html?width={n}">{n} × {n} km</a>' for n in (15,10,5)) if is_ready else 'Queued / computing'
    rows.append(f'<tr><th>{html.escape(city["name"])}</th><td>{links}</td><td>{html.escape(city["coverage_reason"])}</td></tr>')
    receipts.append(dict(name=city['name'],ready=is_ready,path=str(dest/'index.html')))
page=f'''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Revised Swiss city regionalization</title><style>{V.CSS}</style><h1>Revised Swiss city regionalization</h1><p class="note"><b>{ready} / {len(catalog['cities'])} city hierarchies ready.</b> {args.cell} m lattice; centered 15 km analytical core; 7 km photographic context; nested 15/10/5 km views.</p><p>The complete spatial Ward hierarchy is retained for every support level. Displayed K values (5–500) are diagnostic cuts, not a selected number of natural regions. Effective spatial resolution is shown separately as the local adaptive support-window side. SWISSIMAGE is orientation only and does not determine boundaries.</p><p><a href="../../spatial_regions_adaptive/index.html">Prior city generation</a> · <a href="campaign_status.json">Campaign status</a></p><table><thead><tr><th>City</th><th>Centered views</th><th>Roster basis</th></tr></thead><tbody>{''.join(rows)}</tbody></table></html>'''
tmp=atlas/'index.tmp.html';tmp.write_text(page);tmp.replace(atlas/'index.html')
(atlas/'publication_status.json').write_text(json.dumps(dict(ready=ready,total=len(catalog['cities']),cell_m=args.cell,cities=receipts),indent=2,ensure_ascii=False))
campaign=GEN/'campaign_status.json'
if campaign.exists():(atlas/'campaign_status.json').write_text(campaign.read_text())
print('Published revised atlas',ready,'/',len(catalog['cities']),flush=True)
