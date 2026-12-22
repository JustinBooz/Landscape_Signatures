#!/usr/bin/env python3
"""Bounded, resumable temporal-history expansion. No fitting or score changes."""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'): os.environ[k]='2'
import sys, json, argparse, math, datetime
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.spatial import cKDTree
import study_temporal_candidates_20261008 as M
import study_temporal_support_20261008 as S

ROOT=M.ROOT
OUT=ROOT/'outputs/human_study_20261001/option_c_expansion_20261015'
DATA=Path('/media/jubooz/EXTERNAL_2/human_study_option_c_expansion_20261015')
M.OUT=DATA

def save(name,data): M.dump(OUT/name,data)

def screen():
    """All VS/TI records screened; four shifted grids reduce cell-edge effects."""
    OUT.mkdir(parents=True,exist_ok=True);DATA.mkdir(parents=True,exist_ok=True)
    target=DATA/'regional_buildings.parquet'
    if not target.exists():
        cols=['EGID','GDEKT','GGDENAME','GKODE','GKODN','GSTAT','GKLAS','GBEZ','GBAUJ','GBAUP','GAREA','GASTW','GANZWHG']
        chunks=[];total=0
        for d in pd.read_csv(ROOT/'geodata/ch/gebaeude_batiment_edificio.csv',sep='\t',usecols=cols,chunksize=100000,low_memory=False):
            total+=len(d);chunks.append(d[d.GDEKT.isin(['VS','TI'])])
        d=pd.concat(chunks,ignore_index=True);d.to_parquet(target,index=False)
        save('REGIONAL_INPUT.json',dict(source=str(ROOT/'geodata/ch/gebaeude_batiment_edificio.csv'),national_records=total,regional_records=len(d)))
    d=pd.read_parquet(target)
    for col in ['GKODE','GKODN','GBAUJ','GAREA','GASTW','GANZWHG','GSTAT','GKLAS']:d[col]=pd.to_numeric(d[col],errors='coerce')
    good=d.GSTAT.eq(1004)&d.GKODE.between(2400000,2900000)&d.GKODN.between(1050000,1350000)&d.GBAUJ.between(2008,2025)&d.GAREA.gt(0)
    # Residential classes plus mixed use with registered dwellings; no underground/garage proxy as housing.
    dwelling=d.GKLAS.isin([1110,1121,1122,1130])|d.GANZWHG.gt(0)
    underground=d.GBEZ.fillna('').str.contains(r'^(?:Tiefgarage|unterird|Souterrain|Garage souterrain|Autorimessa sotterranea|Parcheggio sotterraneo)',case=False,regex=True)
    use=d.loc[good&dwelling&~underground&~d.GKLAS.eq(1242)].copy()
    groups=[]
    for de,dn in [(0,0),(125,0),(0,125),(125,125)]:
        t=use.copy();t['cell_e']=(np.floor((t.GKODE-de)/250)*250+de).astype(int);t['cell_n']=(np.floor((t.GKODN-dn)/250)*250+dn).astype(int)
        g=t.groupby(['GDEKT','cell_e','cell_n']).agg(area=('GAREA','sum'),buildings=('EGID','nunique'),dwellings=('GANZWHG','sum'),first_year=('GBAUJ','min'),last_year=('GBAUJ','max'),distinct_years=('GBAUJ','nunique'),municipality=('GGDENAME',lambda a:' / '.join(sorted(set(a))))) .reset_index()
        groups.append(g)
    cells=pd.concat(groups,ignore_index=True).sort_values(['area','buildings'],ascending=False)
    cells.to_parquet(DATA/'all_regional_grid_scores.parquet',index=False)
    seeds=[]
    for canton in ['VS','TI']:
        centers=[]
        for r in cells[cells.GDEKT.eq(canton)&cells.buildings.ge(3)].to_dict('records'):
            xy=np.array([r['cell_e']+125,r['cell_n']+125])
            if any(np.linalg.norm(xy-z)<250 for z in centers):continue
            centers.append(xy);lon,lat=M.INV.transform(*xy)
            seeds.append(dict(site=f'{canton.lower()}_{len(centers):02d}',label=r['municipality'],lat=lat,lon=lon,e=float(xy[0]),n=float(xy[1]),origin='ranked residential construction grid; provider query budget, not temporal eligibility',grid=r))
            if len(centers)==8:break
    save('REGIONAL_SCREEN.json',dict(complete=True,eligible_recent_residential_records=len(use),all_grid_count=len(cells),seeds=seeds,selection='First eight distinct 250 m query neighborhoods per canton by summed registered residential ground area, >=3 records; four shifted grids. All grid scores retained. This budgeted provider exploration is not an exhaustive temporal search.',limitations=['Surviving registered construction, not net change; no demolished buildings.', 'EGIDs and years do not prove separate development projects.', 'No visibility inference from area or proximity.']))
    M.dump(DATA/'regional_seeds.json',seeds)
    print('REGIONAL_SCREEN',[(r['site'],r['label'],r['grid']['area'],r['grid']['buildings']) for r in seeds],flush=True)

def rivers():
    """Project source identifies target; geocoder is only a query centre."""
    definitions=[
      dict(site='sevelerbach',address='Bahnhofstrasse 17 Sevelen',label='Sevelerbach, Sevelen',start_year=2025,end_year=2025,origin='Aqua Viva project: 300 m between Gaerbistrasse and Bahnhofstrasse',url='https://aquaviva.ch/de/medien?catid=15&id=1278:mehr-natur-fuer-sevelen&view=article'),
      dict(site='geisslibach',e=2697603.,n=1281884.,label='Geisslibach, Willisdorf',start_year=2023,end_year=2023,origin='Canton TG planning endpoint at Muehle Bachmann; Aqua Viva completed 150 m works summer 2023',url='https://aquaviva.ch/de/aktuelles/fluss-frei-fuer-den-geisslibach',coordinate_url='https://grgeko.tg.ch/o/grgeko-portlet/activity/3696171/strategische%2BPlanung%2Bzur%2BRevitalisierung.pdf'),
      dict(site='haselbach',address='Dorfstrasse 54 Maschwanden',label='Haselbach, Maschwanden school',start_year=2026,end_year=2026,origin='Aqua Viva school project; work began 6 July 2026 and inaugurated October 2026; same-year after must be separately date verified',url='https://aquaviva.ch/de/aktuelles/staudenknoeterich-weg-haselbach-revitalisiert')]
    s=M.Session();rows=[]
    for d in definitions:
        if 'e' in d:d['lon'],d['lat']=M.INV.transform(d['e'],d['n'])
        else:
            raw=M.fetch(s,'https://api3.geo.admin.ch/rest/services/api/SearchServer',dict(searchText=d['address'],type='locations',origins='address',limit=1));res=json.loads(raw)['results']
            if not res: d['geocode_failed']=True;rows.append(d);continue
            a=res[0]['attrs'];d.update(lat=a['lat'],lon=a['lon'],geocoder_label=a['label']);d['e'],d['n']=M.TR.transform(d['lon'],d['lat'])
        rows.append(d)
    save('RIVER_PROJECT_SEEDS.json',dict(records=rows,scope='Three documented completed Aqua Viva projects; not all river restorations. Query centres do not certify exact works geometry or visibility.'))
    M.dump(DATA/'river_seeds.json',[r for r in rows if not r.get('geocode_failed')])
    print('RIVER_SEEDS',[(r['site'],r.get('geocoder_label'),r.get('e'),r.get('n')) for r in rows],flush=True)

def query(kind):
    seeds=json.loads((DATA/(kind+'_seeds.json')).read_text())
    # Established acquisition code: 3x3 coverage tiles and <=24 distributed history probes per centre.
    # Every retrieved endpoint is subsequently compared at exact <=10 m, including cross-provider pairs.
    M.dump(DATA/'seeds.json',seeds)
    M.query()
    for seed in seeds:
        p=DATA/'sites'/seed['site']/'panoramas.parquet'
        if not p.exists():continue
        d=pd.read_parquet(p);q=S.fast_pairs(d)
        if len(q):
            q['before_2015']=q.before_year.le(2014)
            q['brackets_project_years']=False
            if 'start_year' in seed:q['brackets_project_years']=q.before_year.lt(seed['start_year'])&q.after_year.gt(seed['end_year'])
        M.save_frame(p.parent/'pairs_10m.parquet',q)
        print('PAIR_INVENTORY',seed['site'],len(d),len(q),int(q.before_2015.sum()) if len(q) else 0,flush=True)
    save(kind.upper()+'_QUERY_COMPLETE.json',dict(complete=True,sites=[r['site'] for r in seeds],scope='Metadata availability only. Need exact imagery and spatial/project verification before recommending.',data=str(DATA)))

if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('stage',choices=['screen','rivers','query-regional','query-river']);z=a.parse_args()
    if z.stage.startswith('query-'):query(z.stage.split('-')[1])
    else:globals()[z.stage]()
