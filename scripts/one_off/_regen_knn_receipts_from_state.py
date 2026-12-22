"""Rebuild the kNN unit receipts from the state files' done flags (the ntfs3 receipts dir is wedged)."""
import json,sys,os
from pathlib import Path
import numpy as np
sys.path.insert(0,'scripts/one_off')
import build_exterior_mask_v1 as M
out=Path(os.environ['SKETCH_KNN_OUT']);ct=json.loads((out/'contract.json').read_text())
nd,nq=ct['units'];made=0
for qb in range(nq):
    p=out/'state'/f'q{qb:04d}.npz'
    with np.load(p) as z:done=z['done']
    assert done.shape==(nd,)
    for d in np.flatnonzero(done):
        r=out/'units'/f'd{d:03d}_q{qb:04d}.json'
        if not r.exists():
            M.save(r,dict(complete=True,gpu=-1,recovered=True,source='state done flag after the DISK_1 receipts directory wedged 2026-09-25'));made+=1
ct['patched_from']=ct['script_sha256'];ct['script_sha256']=M.sha('scripts/one_off/direct_atom_sketch_knn.py')
ct['patch_note']=ct.get('patch_note','')+' | 15:15 bookkeeping moved to DISK_2 (SKETCH_KNN_OUT); receipts regenerated from state done flags'
M.save(out/'contract.json',ct)
print('receipts regenerated',made,'contract re-pinned',ct['script_sha256'][:10])
