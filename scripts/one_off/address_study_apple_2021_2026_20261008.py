#!/usr/bin/env python3
"""Exact EGID-to-entrance administrative labels from the same held GWR export."""
import zipfile
import pandas as pd
import study_apple_2021_2026_20261008 as M

b=pd.read_parquet(M.OUT/'inventory/buildings.parquet');ids=set(b.EGID.astype(int));kept=[]
cols=['EGID','EDID','EGAID','DEINR','STRNAME','STRSP','DPLZ4','DPLZNAME','DKODE','DKODN','DOFFADR','DEXPDAT']
with zipfile.ZipFile(M.ZIP) as z,z.open('eingang_entree_entrata.csv') as f:
 for d in pd.read_csv(f,sep='\t',dtype=str,usecols=cols,chunksize=100000):
  egid=pd.to_numeric(d.EGID,errors='coerce');q=d[egid.isin(ids)].copy();q['EGID']=egid[egid.isin(ids)].astype('int64');kept.append(q)
d=pd.concat(kept,ignore_index=True);assert d.EGID.isin(ids).all()
M.save(M.OUT/'inventory/entrances.parquet',d)
M.dump(M.OUT/'inventory/entrances_receipt.json',dict(source_zip=str(M.ZIP),source_zip_sha256=M.sha(M.ZIP),source_buildings_sha256=M.sha(M.OUT/'inventory/buildings.parquet'),rows=len(d),distinct_entrances=len(d.drop_duplicates(['EGID','EDID'])),full_duplicate_rows=int(d.duplicated().sum()),language_rows={str(k):int(v) for k,v in d.STRSP.value_counts(dropna=False).items()},buildings_with_entrances=int(d.EGID.nunique()),sha256=M.sha(M.OUT/'inventory/entrances.parquet'),script_sha256=M.sha(__file__),note='Multiple language-specific address records per entrance are retained, not treated as multiple buildings.'))
print(f'{len(d)} entrances for {d.EGID.nunique()} interval-year buildings',flush=True)
