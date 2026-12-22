"""Explicit major-city coverage roster, with official settlement anchors and field coverage."""
from pathlib import Path
import json,re,unicodedata,requests
from concurrent.futures import ThreadPoolExecutor
import geopandas as gpd
import numpy as np
from shapely.geometry import Point
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'graph_pipeline/outputs_v2_vitl_sparse_atom_gram_20260925/spatial_regions_adaptive'
# Coverage catalogue, not a scientific definition of city or a fitted class count.
SEATS=['Zürich','Bern','Luzern','Altdorf','Schwyz','Sarnen','Stans','Glarus','Zug','Fribourg','Solothurn','Basel','Liestal','Schaffhausen','Herisau','Appenzell','St. Gallen','Chur','Aarau','Frauenfeld','Bellinzona','Lausanne','Sion','Neuchâtel','Genève','Delémont']
OTHER=['Winterthur','Biel/Bienne','Lugano','Thun','La Chaux-de-Fonds','Yverdon-les-Bains','Nyon','Vevey','Montreux','Olten','Baden','Rapperswil-Jona','Wil (SG)','Uster','Dübendorf','Dietikon','Emmen','Kriens','Köniz','Vernier','Lancy','Meyrin','Wetzikon (ZH)','Wädenswil','Davos','Locarno','Monthey','Martigny','Brig-Glis']
ALIASES={'Altdorf':'Altdorf (UR)','Glarus':'Glarus','Rapperswil-Jona':'Rapperswil-Jona','St. Gallen':'St. Gallen'}
SEARCH={'Rapperswil-Jona':'Rapperswil SG','Wil (SG)':'Wil SG','Wetzikon (ZH)':'Wetzikon ZH','Altdorf':'Altdorf UR','Biel/Bienne':'Biel','Brig-Glis':'Brig','Davos':'Davos Platz'}
mun=gpd.read_file(ROOT/'geodata/LABES/labes_36_zersiedlung/LABES_36_GIS/LABES_36_Zersiedlung_2018.gdb',layer='Zersiedlung_2018_Gemeinde').set_crs(2056,allow_override=True)
cachepath=OUT/'major_city_center_queries.json';cache=json.loads(cachepath.read_text()) if cachepath.exists() else {}
def query(name):
 if name in cache:return name,cache[name]
 params=dict(searchText=SEARCH.get(name,name),type='locations',origins='gazetteer',limit=50,sr=2056)
 r=requests.get('https://api3.geo.admin.ch/rest/services/api/SearchServer',params=params,timeout=30);r.raise_for_status();return name,dict(query_url=r.url,results=r.json()['results'])
for name,result in ThreadPoolExecutor(6).map(query,SEATS+OTHER):cache[name]=result
cachepath.write_text(json.dumps(cache,indent=2,ensure_ascii=False))
def norm(s):return ''.join(c for c in unicodedata.normalize('NFKD',s.casefold()) if not unicodedata.combining(c))
rows=[]
for name in SEATS+OTHER:
 geo=mun[mun.name==ALIASES.get(name,name)]
 if geo.empty:geo=mun[mun.name.map(norm)==norm(name)]
 assert len(geo)==1,(name,geo.name.tolist())
 polygon=geo.geometry.iloc[0];matches=[]
 for hit in cache[name]['results']:
  a=hit['attrs'];b=re.search('<b>(.*?)</b>',a['label'])
  if not b or a.get('objectclass')!='TLM_SIEDLUNGSNAME':continue
  label=b.group(1).strip();exact=norm(label)==norm(SEARCH.get(name,name));point=Point(a['y'],a['x']);distance=polygon.distance(point)
  matches.append((not exact,distance,point.distance(polygon.representative_point()),hit,label))
 matches.sort(key=lambda x:(x[1]>1500,x[0],x[1],x[2]));assert matches,name
 _,distance,_,hit,label=matches[0];assert distance<1500,(name,label,distance)
 a=hit['attrs'];cx=float(a['y']);cy=float(a['x']);coverage=[]
 for i in range(12):
  l=np.load(OUT/f'window_{i:02d}/lattice.npz');x0=float(l['x0']);y0=float(l['y0']);x1=x0+int(l['W'])*float(l['cell']);y1=y0+int(l['H'])*float(l['cell'])
  if cx-5000>=x0 and cx+5000<=x1 and cy-5000>=y0 and cy+5000<=y1:
   # Maximize contextual buffer around the 10 km display, never splice fitted labels.
   margin=min(cx-5000-x0,x1-cx-5000,cy-5000-y0,y1-cy-5000);coverage.append((margin,i))
 coverage.sort(reverse=True)
 slug=re.sub('[^a-z0-9]+','-',norm(name)).strip('-');source=f'window_{coverage[0][1]:02d}' if coverage else f'city_centered_fits/{slug}/window_00'
 rows.append(dict(name=name,slug='city-'+slug,fit_slug=slug,window=coverage[0][1] if coverage else 0,source_tag=source,city_centered=True,center_e_km=cx/1000,center_n_km=cy/1000,widths_km=[10,5],center_feature_id=hit['id'],center_label=label,center_query_url=cache[name]['query_url'],municipality=geo.name.iloc[0],center_polygon_distance_m=distance,coverage_reason='cantonal seat' if name in SEATS else 'additional major or regional urban centre',state='existing_field' if coverage else 'needs_fit',existing_field_margin_m=coverage[0][0] if coverage else None))
(OUT/'major_city_catalog.json').write_text(json.dumps(dict(cities=rows,scope='Explicit coverage roster: all 26 cantonal seats plus 29 additional large, suburban or regional urban centres. This reporting roster is not an official city classification, population-threshold selection, or scientific boundary. All twelve original density contexts are retained separately.',center_source='swisstopo SearchServer gazetteer, TLM_SIEDLUNGSNAME settlement anchors; municipality polygons disambiguate names',width_definition='square side lengths, 10 km and 5 km',reuse_rule='A complete 10 km square must lie inside a single existing 100 m fitted field. If several qualify, maximize minimum remaining margin. No splicing of different fitted partitions.'),indent=2,ensure_ascii=False))
print('Cities',len(rows),'reuse',sum(x['state']=='existing_field' for x in rows),'new fits',sum(x['state']=='needs_fit' for x in rows))
