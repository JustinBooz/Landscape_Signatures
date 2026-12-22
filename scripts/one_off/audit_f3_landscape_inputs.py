#!/usr/bin/env python3
"""Independent complete selected-UID audit and bounded embedding-value audit."""
import hashlib,json,sys
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
ROOT=Path(__file__).resolve().parents[2];GP=ROOT/'graph_pipeline'
P=GP/'outputs_v2_vitl_iso/f3_landscape_anchor_20260924'
TUNNEL=GP/'outputs_v2_vitl_tunnel_filtered_20260924'
sys.path.insert(0,str(GP))
from interrogation import io as I

def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(8<<20),b''):h.update(b)
    return h.hexdigest()

def main():
    receipt=json.loads((P/'prepared.json').read_text());assert receipt['complete']
    assert sha(P/'alignment.parquet')==receipt['products']['alignment.parquet']
    align=pd.read_parquet(P/'alignment.parquet');assert align.image_uid.is_unique
    expected=align.image_uid.to_numpy();reports={}
    for v in ['7b_v2','aim_v2','vjepa2_v2']:
        rows=align[f'global_index_{v}'].to_numpy(np.int64);assert len(np.unique(rows))==len(rows)
        order=np.argsort(rows);sr=rows[order];seen=np.zeros(len(rows),bool);mismatch=0
        for batch in pq.ParquetFile(I.manifest_path(v)).iter_batches(batch_size=131072,columns=['global_index','image_uid']):
            tab=batch.to_pandas();g=tab.global_index.to_numpy(np.int64);pos=np.searchsorted(sr,g);valid=pos<len(sr)
            valid[valid] &= sr[pos[valid]]==g[valid]
            dst=order[pos[valid]];assert not seen[dst].any(),'Duplicate manifest row'
            mismatch+=int(np.sum(tab.image_uid.to_numpy()[valid]!=expected[dst]));seen[dst]=True
        assert seen.all() and mismatch==0,(v,int(seen.sum()),mismatch)
        reports[v]=dict(uids_checked=len(rows),mismatches=mismatch);print(v,reports[v],flush=True)
    sample=np.unique(np.linspace(0,len(align)-1,257,dtype=int));value_checks={}
    for arm in ['iso','rec','lo']:
        saved=np.load(P/f'{arm}.npy',mmap_mode='r')
        path=(TUNNEL/f'{arm}_embeddings_normed.mmap') if arm in ['iso','lo'] else GP/'outputs_v2_vitl_rec/embeddings_normed.mmap'
        mm=np.memmap(path,mode='r',dtype=np.float16,shape=(path.stat().st_size//2048,1024))
        source=np.asarray(mm[align.global_index_7b_v2.to_numpy()[sample]],np.float32)
        assert np.array_equal(saved[sample],source);value_checks[arm]=len(sample)
    for v in ['aim_v2','vjepa2_v2']:
        saved=np.load(P/f'{v}.npy',mmap_mode='r');source=I.load_rows(v,align[f'global_index_{v}'].to_numpy()[sample])
        assert np.array_equal(saved[sample],source);value_checks[v]=len(sample)
    out=dict(ok=True,uid_audit=reports,embedding_rows_exact=value_checks,prepared_sha256=sha(P/'prepared.json'),script_sha256=sha(__file__),scope='All selected UIDs across all three manifests; 257 deterministic spread rows per representation for exact gather values. Does not certify historical photographs reproduce tokens or semantic cleanliness.')
    (P/'input_audit.json').write_text(json.dumps(out,indent=2)+'\n')

if __name__=='__main__':main()
