"""Fast publication checks of named windows, source coverage, links and viewer syntax."""
from pathlib import Path
import json,re,subprocess,tempfile
from urllib.parse import urlsplit,unquote
from html.parser import HTMLParser
import numpy as np
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'graph_pipeline/outputs_v2_vitl_sparse_atom_gram_20260925/spatial_regions_adaptive'
class Parser(HTMLParser):
 def __init__(self):super().__init__();self.links=[]
 def handle_starttag(self,t,attrs):
  for k,v in attrs:
   if k in ('src','href'):self.links.append(v)
catalog=json.loads((OUT/'major_city_catalog.json').read_text());checked=[]
for c in catalog['cities']:
 p=OUT/'cities'/c['slug'];f=p/'index.html'
 if not f.exists():continue
 text=f.read_text();assert '<h1>'+c['name']+'</h1>' in text
 script=re.search(r'<script>(.*?)</script>',text,re.S).group(1);data=json.loads(script.split('const data=',1)[1].split(';const cx=',1)[0]);assert len(data)==60
 lattice=np.load(OUT/c['source_tag']/'lattice.npz');H=int(lattice['H']);W=int(lattice['W'])
 for entry in data.values():
  x,y,w,h=entry['crop'];assert w>0 and h>0
  if not (0<=x<=W-w and 0<=y<=H-h):assert 'PARTIAL FIELD COVERAGE' in text
  assert w==h==entry['stats']['width_km']*1000/float(lattice['cell'])
  assert 0 < entry['stats']['lattice_cells'] <= round(w*h)
  for layer in entry['layers']:assert (p/layer['path']).is_file()
 parser=Parser();parser.feed(text)
 for url in parser.links:
  u=urlsplit(url)
  if not u.scheme and u.path:assert (p/unquote(u.path)).resolve().exists(),url
 with tempfile.NamedTemporaryFile(mode='w',suffix='.js') as tmp:
  tmp.write(script);tmp.flush();subprocess.run(['node','--check',tmp.name],check=True,capture_output=True)
 checked.append(c['name'])
result=dict(ready_city_views_checked=len(checked),cities=checked,checks='City names, 15/10/5 km extents, explicit partial-field coverage, all 60 control combinations per city, raster assets, local links and JavaScript syntax passed. No model refit tests repeated.')
(OUT/'city_view_verification.json').write_text(json.dumps(result,indent=2));print(json.dumps(result))
