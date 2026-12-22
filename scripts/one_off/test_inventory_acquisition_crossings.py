"""Small end-to-end oracle including cross-batch SQL updates."""
import tempfile,json,sqlite3
from pathlib import Path
import pandas as pd
import inventory_acquisition_crossings as m

def test_inventory():
 with tempfile.TemporaryDirectory() as t:
  p=Path(t);(p/'primary_unique').mkdir();m.BASE=p;m.OUT=p/'sequence_overlap';m.BATCH_SIZE=2
  pd.DataFrame({'global_index':range(6),'sequence_id':['b']*3+['a']*3,'creator_id':[1]*3+[2]*3,'physical_id_u64':range(6),'lv95_easting':[0.,300.,700.]*2,'lv95_northing':[0.]*6}).to_parquet(p/'observations.parquet',index=False)
  db=sqlite3.connect(p/'primary_unique/pairs.sqlite');db.execute('CREATE TABLE pairs (pair_key INTEGER PRIMARY KEY)');db.executemany('INSERT INTO pairs VALUES (?)',[(3,),(10,),(17,)]);db.commit();db.close()
  (p/'primary_unique/complete.json').write_text(json.dumps({'complete':True,'database_sha256':m.sha(p/'primary_unique/pairs.sqlite'),'observations':6,'unique_primary_candidate_pairs':3}))
  m.main();r=pd.read_parquet(m.OUT/'candidate_rectangles.parquet');g=pd.read_parquet(m.OUT/'sequence_pairs.parquet')
  assert len(r)==1 and r.minimum_separation_m.iloc[0]==700
  assert tuple(r[['pc','pd','qc','qd']].iloc[0])==(3,0,5,2)
  assert g['count'].iloc[0]==3
  assert not r.views_comparable_verified.any() and not r.independence_verified.any()
  print('PASS: cross-batch accumulation, orientation, witness distance, unverified flags')
if __name__=='__main__':test_inventory()
