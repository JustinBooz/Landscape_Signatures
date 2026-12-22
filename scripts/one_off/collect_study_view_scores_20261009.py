#!/usr/bin/env python3
"""Retrieve stored frozen scores for every canonical view at nominated captures."""
import concurrent.futures as cf,json,sys,time
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'scripts/one_off'))
from build_study_model_options_20261009 import load,dump,sha

def main():
    c,r,out,s=load();opts=pd.read_parquet(out/'review_options.parquet');ids=sorted(set(opts.capture_id))
    rows=pq.read_table(r/'rows.parquet',columns=['capture_id','global_index','row_role','n_usable','usable_bits'],filters=[('capture_id','in',ids),('row_role','=',0)]).to_pandas().set_index('global_index')
    wanted=set(map(int,rows.index));found={};vectors={};began=time.time()
    centres=np.load(out/'coverage'/json.loads((out/'coverage/state.json').read_text())['centres'])
    groups=opts.groupby('capture_id').coverage_group.first().to_dict()
    def read(entry):
        p=Path(entry['path']);st=p.stat();assert st.st_size==entry['bytes'] and st.st_mtime_ns==entry['mtime_ns']
        with np.load(p) as z:
            gi=z['global_index'];take=np.flatnonzero(np.isin(gi,list(wanted)))
            if not len(take):return None
            fields={k:z[k][take] for k in z.files}
            return fields,entry
    with cf.ThreadPoolExecutor(max_workers=4) as pool:
        for first in range(0,len(s['view_scores']['files']),128):
            for result in pool.map(read,s['view_scores']['files'][first:first+128]):
                if result is None:continue
                z,entry=result
                for j,gid in enumerate(z['global_index']):
                    gid=int(gid);assert gid not in found;row=rows.loc[gid];cid=int(z['capture_id'][j]);assert cid==row.capture_id
                    assert int(rows.at[gid,'usable_bits'])==int(z['support_bits'][j]) and int(rows.at[gid,'n_usable'])==int(z['observed_cells'][j])
                    value=z['scores'][j].astype(np.float32);assert value.shape==(s['axes'],) and np.isfinite(value).all()
                    found[gid]={k:(int(z[k][j]) if z[k].dtype.kind in 'iu' else float(z[k][j])) for k in ['rank','condition','leverage','unidentified_axes','zero_energy_axes','observed_cells']}
                    found[gid].update(capture_id=cid,stored_score_dtype='float16',distance_to_capture_group_prototype=float(np.linalg.norm(value.astype(np.float64)-centres[groups[cid]-1])),source_score_file=entry)
                    vectors[gid]=value
    unsupported=[int(g) for g in wanted if g not in found]
    assert all(int(rows.loc[g].n_usable)==0 for g in unsupported),'A usable selected frame is missing its frozen score'
    order=sorted(vectors);np.savez_compressed(out/'option_view_coordinates.npz',global_index=np.array(order,np.int64),capture_id=rows.loc[order].capture_id.to_numpy(),scores=np.stack([vectors[g] for g in order]))
    dump(out/'option_view_diagnostics.json',found)
    dump(out/'option_view_receipt.json',dict(model=s['model'],canonical_views=len(rows),scored_views=len(found),unsupported_global_indices=unsupported,axes=s['axes'],identity_bits_and_support_verified=True,scores_sha256=sha(out/'option_view_coordinates.npz'),manifest_sha256=sha(r/'release/scores.json'),code_sha256=sha(__file__),seconds=time.time()-began))
    print(json.dumps(dict(stage='stored_view_scores',canonical_views=len(rows),scored_views=len(found),seconds=time.time()-began)),flush=True)
if __name__=='__main__':main()
