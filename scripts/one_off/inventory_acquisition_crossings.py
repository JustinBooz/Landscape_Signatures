#!/usr/bin/env python3
"""Metadata-only acquisition overlap inventory; never certifies scene overlap."""
import hashlib,json,sqlite3,itertools
from pathlib import Path
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[2]
BASE=ROOT/'graph_pipeline/outputs_v2_7b/landscape_content_separation_20260923/full_capture_crossings_20260924'
OUT=BASE/'sequence_overlap'
BATCH_SIZE=100000
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8<<20),b''):h.update(b)
 return h.hexdigest()
def main():
 receipt=json.loads((BASE/'primary_unique/complete.json').read_text()); assert receipt['complete']
 assert sha(BASE/'primary_unique/pairs.sqlite')==receipt['database_sha256']
 OUT.mkdir(exist_ok=True)
 identity={'upstream':receipt['database_sha256'],'script':sha(Path(__file__)),'spec':sha(ROOT/'v2/acquisition_overlap_inventory_20260924.md')}
 if (OUT/'complete.json').exists():
  assert json.loads((OUT/'complete.json').read_text())['identity']==identity;return
 cols=['global_index','sequence_id','creator_id','physical_id_u64','lv95_easting','lv95_northing']
 d=pd.read_parquet(BASE/'observations.parquet',columns=cols);n=len(d);assert n==receipt['observations']
 seq,names=pd.factorize(d.sequence_id,sort=True);ns=len(names);assert ns*ns<2**63
 xy=d[['lv95_easting','lv95_northing']].to_numpy();gi=d.global_index.to_numpy()
 creators=d.groupby('sequence_id',sort=True).creator_id.nunique();assert list(creators.index)==list(names)
 pd.DataFrame({'sequence_code':np.arange(ns),'sequence_id':names,'creator_count':creators.to_numpy()}).to_parquet(OUT/'sequences.parquet',index=False)
 # Restart aggregation from immutable input if interrupted. The final receipt alone indicates completion.
 tmp=OUT/'inventory.tmp.sqlite';tmp.unlink(missing_ok=True)
 db=sqlite3.connect(tmp);db.execute('PRAGMA cache_size=-131072')
 db.execute('CREATE TABLE groups (pair INTEGER PRIMARY KEY, count INTEGER, minx REAL, maxx REAL, miny REAL, maxy REAL, kminx INTEGER, kmaxx INTEGER, kminy INTEGER, kmaxy INTEGER)')
 fields=['minx','maxx','miny','maxy']; updates=['count=count+excluded.count']
 for f in fields:
  op='<' if f.startswith('min') else '>'
  updates += [f'k{f}=CASE WHEN excluded.{f}{op}{f} THEN excluded.k{f} ELSE k{f} END',f'{f}={"min" if op=="<" else "max"}({f},excluded.{f})']
 sql='INSERT INTO groups VALUES (?,?,?,?,?,?,?,?,?,?) ON CONFLICT(pair) DO UPDATE SET '+','.join(updates)
 source=sqlite3.connect(f'file:{BASE}/primary_unique/pairs.sqlite?mode=ro',uri=True)
 cursor=source.execute('SELECT pair_key FROM pairs ORDER BY pair_key');processed=0
 while True:
  rows=cursor.fetchmany(BATCH_SIZE)
  if not rows:break
  k=np.array(rows,dtype=np.int64).ravel();i=k//n;j=k%n;a=np.minimum(seq[i],seq[j]);b=np.maximum(seq[i],seq[j]);mid=(xy[i]+xy[j])/2
  q=pd.DataFrame({'pair':a*ns+b,'x':mid[:,0],'y':mid[:,1],'k':k});g=q.groupby('pair',sort=True)
  agg=g.agg(count=('k','size'),minx=('x','min'),maxx=('x','max'),miny=('y','min'),maxy=('y','max'))
  for f in fields:
   idx=g[f[-1]].idxmin() if f.startswith('min') else g[f[-1]].idxmax()
   agg['k'+f]=q.loc[idx.to_numpy(),'k'].to_numpy()
  with db:db.executemany(sql,agg.reset_index().itertuples(index=False,name=None))
  processed+=len(k)
  if processed%1000000==0:print(f'{processed}/{receipt["unique_primary_candidate_pairs"]} pairs',flush=True)
 assert processed==receipt['unique_primary_candidate_pairs']
 assert db.execute('SELECT SUM(count) FROM groups').fetchone()[0]==processed
 groups=pd.read_sql_query('SELECT * FROM groups ORDER BY pair',db)
 groups['sequence_c']=groups.pair//ns;groups['sequence_d']=groups.pair%ns
 groups['bbox_diagonal_upper_bound_m']=np.hypot(groups.maxx-groups.minx,groups.maxy-groups.miny)
 witnesses=[]
 for r in groups.loc[(groups['count']>=2)&(groups.bbox_diagonal_upper_bound_m>=250)].itertuples():
  best=None
  for kp,kq in itertools.combinations(sorted(set([r.kminx,r.kmaxx,r.kminy,r.kmaxy])),2):
   p=[kp//n,kp%n];q=[kq//n,kq%n]
   if len(set(p+q))<4:continue
   if seq[p[0]]!=r.sequence_c:p.reverse()
   if seq[q[0]]!=r.sequence_c:q.reverse()
   sep=np.linalg.norm(xy[p]-xy[q],axis=1);score=float(min(sep))
   if score>=250 and (best is None or score>best[0]):best=(score,p,q,sep)
  if best:
   score,p,q,sep=best
   witnesses.append({'sequence_c':int(r.sequence_c),'sequence_d':int(r.sequence_d),'pc':int(gi[p[0]]),'pd':int(gi[p[1]]),'qc':int(gi[q[0]]),'qd':int(gi[q[1]]),'minimum_separation_m':score,'separation_c_m':float(sep[0]),'separation_d_m':float(sep[1]),'single_creator_per_sequence':bool(creators.iloc[r.sequence_c]==1 and creators.iloc[r.sequence_d]==1),'independence_verified':False,'views_comparable_verified':False})
 groups.to_parquet(OUT/'sequence_pairs.parquet',index=False);pd.DataFrame(witnesses).to_parquet(OUT/'candidate_rectangles.parquet',index=False)
 db.close();source.close();tmp.replace(OUT/'inventory.sqlite')
 report={'complete':True,'identity':identity,'input_unique_pairs':processed,'sequences':ns,'sequence_pair_groups':len(groups),'candidate_rectangles':len(witnesses),'candidate_rectangles_single_creator_sequences':sum(x['single_creator_per_sequence'] for x in witnesses),'scope':'Metadata support only. Four extrema provide bounded witnesses, not exhaustive rectangles; no view or independence certification.', 'products':{f:sha(OUT/f) for f in ['sequences.parquet','sequence_pairs.parquet','candidate_rectangles.parquet','inventory.sqlite']}}
 (OUT/'complete.tmp.json').write_text(json.dumps(report,indent=2)+'\n');(OUT/'complete.tmp.json').replace(OUT/'complete.json');print(json.dumps(report),flush=True)
if __name__=='__main__':main()
