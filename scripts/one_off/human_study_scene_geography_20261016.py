#!/usr/bin/env python3
"""Current official place/access evidence for exact retained scene coordinates."""
import ast,json,concurrent.futures as cf
from pathlib import Path
ROOT=Path('/home/jubooz/landscape_signatures')
OUT=ROOT/'outputs/human_study_20261001/scene_alternatives_20261016'
src=ROOT/'scripts/one_off/human_study_final_access_20261014.py'
tree=ast.parse(src.read_text())
nodes=[n for n in tree.body if isinstance(n,(ast.Import,ast.ImportFrom,ast.FunctionDef)) and not (isinstance(n,ast.Import) and any(a.name=='argparse' for a in n.names))]
ns={};exec(compile(ast.Module(body=nodes,type_ignores=[]),str(src),'exec'),ns)
ns.update(ROOT=ROOT,CACHE=OUT/'street_access_evidence',BASE='https://api3.geo.admin.ch/rest/services/ech/MapServer',STREET='ch.swisstopo.amtliches-strassenverzeichnis',ROAD='ch.swisstopo.swisstlm3d-strassen',RAIL='ch.swisstopo.swisstlm3d-eisenbahnnetz',HIKE='ch.swisstopo.swisstlm3d-wanderwege')
ns['CACHE'].mkdir(parents=True,exist_ok=True)
rows=json.loads((ROOT/'outputs/human_study_20261001/option_c_expansion_20261015/C_EXCHANGE_AUDIT.json').read_text())['records']
def one(r):
 cid=r['capture_id'];checkpoint=OUT/'street_access_evidence'/f'{cid}_COMPLETE.json'
 if checkpoint.exists():return json.loads(checkpoint.read_text())
 b,m=ns['get'](ns['BASE']+'/identify',ns['CACHE']/f'{cid}_municipality.json',dict(sr=2056,tolerance=0,geometry=f"{r['e']},{r['n']}",geometryType='esriGeometryPoint',layers='all:ch.swisstopo.swissboundaries3d-gemeinde-flaeche.fill',timeInstant='2026',returnGeometry='false',lang='en'))
 props=[f.get('properties',f.get('attributes',{})) for f in json.loads(b).get('results',[])];current=[p for p in props if p.get('is_current_jahr')]
 row=dict(capture_id=cid,e=r['e'],n=r['n'],source='See exact photograph manifest',municipality=current[0]['gemname'] if len(current)==1 else 'Municipal boundary unresolved')
 result=ns['one'](row);result['municipality_evidence']=dict(binding=m,records=current)
 checkpoint.write_text(json.dumps(result,ensure_ascii=False,indent=2));return result
results=[];errors=[]
with cf.ThreadPoolExecutor(2) as pool:
 fs={pool.submit(one,r):r['capture_id'] for r in rows}
 for f in cf.as_completed(fs):
  try:results.append(f.result())
  except Exception as exc:errors.append(dict(capture_id=fs[f],error=repr(exc)))
(OUT/'GEOGRAPHY.json').write_text(json.dumps(dict(complete=not errors,records=results,errors=errors,method='Exact 2026 municipal polygon query and existing official 60m street/road/hiking audit. No coordinate substitution. Mapped ownership does not prove permission or a safe stationary viewpoint.'),ensure_ascii=False,indent=2))
print('COMPLETE',len(results),errors,flush=True)
