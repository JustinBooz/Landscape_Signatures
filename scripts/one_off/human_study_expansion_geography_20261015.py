#!/usr/bin/env python3
"""Reuse the completed official access audit on unchanged expansion coordinates."""
import ast,json,concurrent.futures as cf
from pathlib import Path
ROOT=Path('/home/jubooz/landscape_signatures');OUT=ROOT/'outputs/human_study_20261001/option_c_expansion_20261015'
# Only import definitions, not the old script's command-line driver or output writes.
src=ROOT/'scripts/one_off/human_study_final_access_20261014.py'
tree=ast.parse(src.read_text());nodes=[n for n in tree.body if isinstance(n,(ast.Import,ast.ImportFrom,ast.FunctionDef)) and not (isinstance(n,ast.Import) and any(a.name=='argparse' for a in n.names))]
ns={};exec(compile(ast.Module(body=nodes,type_ignores=[]),str(src),'exec'),ns)
ns.update(ROOT=ROOT,CACHE=OUT/'street_access_evidence',BASE='https://api3.geo.admin.ch/rest/services/ech/MapServer',STREET='ch.swisstopo.amtliches-strassenverzeichnis',ROAD='ch.swisstopo.swisstlm3d-strassen',RAIL='ch.swisstopo.swisstlm3d-eisenbahnnetz',HIKE='ch.swisstopo.swisstlm3d-wanderwege')
ns['CACHE'].mkdir(exist_ok=True)
rows=[]
for r in json.loads((OUT/'C_ALTERNATIVE_PHOTOS.json').read_text())['records']:
 if r['capture_id'] in [261804,336249,850228,1383358,1444482,1495833]:rows.append(dict(capture_id='c_'+str(r['capture_id']),e=r['photo']['e'],n=r['photo']['n'],source=r['photo']['source']))
for r in json.loads((OUT/'TEMPORAL_CONSTRUCTION_RANKING.json').read_text())['review_pairs']:
 for side in ['before','after']:rows.append(dict(capture_id=r['pair_id']+'_'+side,e=r[side+'_e'],n=r[side+'_n'],source=r[side+'_provider']))
def one(row):
 cid=row['capture_id'];b,m=ns['get'](ns['BASE']+'/identify',ns['CACHE']/f'{cid}_municipality.json',dict(sr=2056,tolerance=0,geometry=f"{row['e']},{row['n']}",geometryType='esriGeometryPoint',layers='all:ch.swisstopo.swissboundaries3d-gemeinde-flaeche.fill',timeInstant='2026',returnGeometry='false',lang='en'))
 props=[f.get('properties',f.get('attributes',{})) for f in json.loads(b).get('results',[])];current=[p for p in props if p.get('is_current_jahr')];row['municipality']=current[0]['gemname'] if len(current)==1 else 'municipal boundary unresolved'
 result=ns['one'](row);result['municipality_evidence']=dict(binding=m,records=current);return result
results=[];errors=[]
with cf.ThreadPoolExecutor(2) as pool:
 futures={pool.submit(one,r):r['capture_id'] for r in rows}
 for f in cf.as_completed(futures):
  try:results.append(f.result())
  except Exception as e:errors.append(dict(capture_id=futures[f],error=type(e).__name__))
(OUT/'EXPANSION_GEOGRAPHY.json').write_text(json.dumps(dict(complete=not errors,records=results,errors=errors,method='Existing 60 m official road/street/hiking audit; exact 2026 municipal polygon point query. No coordinate substitution. Mapped street access does not certify safe field recording.'),indent=2))
print('COMPLETE',len(results),errors,flush=True)
