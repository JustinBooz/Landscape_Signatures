#!/usr/bin/env python3
"""Photographs for numerically nominated review alternatives; no image scoring."""
import concurrent.futures as cf,json,sys,time
from pathlib import Path
import pandas as pd
import pillow_heif
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'scripts/one_off'))
from prepare_study_temporal_crops_20261009 import OUT,SOURCE,fetch
from build_study_model_options_20261009 import dump,sha
R=OUT.parent/'temporal_places'

def main():
    options=pd.read_parquet(R/'review_options.parquet');before=set(options.endpoint_id);pairs=pd.read_parquet(SOURCE/'pairs.parquet');pairs=pairs[pairs.before_endpoint_id.isin(before)]
    ids=before|set(pairs.after_endpoint_id);endpoints=pd.read_parquet(OUT/'endpoints.parquet');endpoints=endpoints[endpoints.endpoint_id.isin(ids)]
    assert set(endpoints.endpoint_id)==ids
    pairs.to_parquet(R/'review_pairs.parquet',index=False)
    dump(R/'review_photo_scope.json',dict(before_locations=len(before),pair_options=len(pairs),endpoints=len(ids),review_options_sha256=sha(R/'review_options.parquet'),meaning='Numerically nominated review alternatives only; every location/pair remains in complete rankings; no final human selection'))
    pillow_heif.register_heif_opener();failure=[];done=0;start=time.time()
    with cf.ThreadPoolExecutor(max_workers=6) as pool:
        for success,error in pool.map(fetch,endpoints.to_dict('records')):
            if success:done+=1
            else:failure.append(error)
            if (done+len(failure))%20==0:print(json.dumps(dict(endpoints=done,total=len(endpoints),failures=len(failure),seconds=time.time()-start)),flush=True)
    dump(R/'review_photos.json',dict(complete=not failure,endpoints=done,failures=failure,seconds=time.time()-start))
    if failure:raise RuntimeError('Incomplete source acquisitions; resume')

if __name__=='__main__':main()
