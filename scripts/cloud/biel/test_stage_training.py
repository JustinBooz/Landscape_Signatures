import json
import numpy as np
import pytest
from common import sha,save_json,verified_manifest
from stage_training import stage
from tensor_store import BIG,load_tensors


def test_local_staging_preserves_tensors_and_refuses_stale_inputs(tmp_path):
    src=tmp_path/'src';src.mkdir();spec={}
    for k in BIG:
        a=np.arange(18,dtype=np.int16).reshape(3,2,3);np.save(src/(k+'.npy'),a);spec[k]=k+'.npy'
    for d in ('derived','metadata','source','configs'):(src/d).mkdir()
    save_json(src/'tensors.json',spec)
    files={p.name:dict(bytes=p.stat().st_size,sha256=sha(p)) for p in src.iterdir() if p.is_file()}
    save_json(src/'manifest.json',dict(status='complete',rows=3,diagnostic=False,files=files));verified_manifest(src,full=True)
    out=tmp_path/'local';stage(src,out)
    for k,a in load_tensors(out).items():assert np.array_equal(a,np.arange(18).reshape(3,2,3))
    assert stage(src,out)['storage']=='fit_local_materialized'
    (src/'al_q.npy').write_bytes(b'broken')
    with pytest.raises(ValueError):stage(src,out)
