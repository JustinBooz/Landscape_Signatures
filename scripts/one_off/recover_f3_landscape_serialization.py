#!/usr/bin/env python3
"""Attested migration of the prepared receipt after a JSON-only producer fix."""
import json
import shutil
from pathlib import Path
from f3_landscape_anchor import OUT,ROOT,sha,identity,save_receipt,verify

OLD_PREP='bcfd80800f0ad52cd92adc9b48d018504b20a515a18322b5ce12fb6688a4e0bf'
OLD_CODE='be65b6ad4c717e36ae905d6ae00c4f2621420185d0c1968b33a88b324bcd6215'

def main():
    p=OUT/'prepared.json';script=Path(__file__).with_name('f3_landscape_anchor.py')
    migration=OUT/'serialization_recovery.json'
    if migration.exists():
        r=json.loads(migration.read_text());assert r['new_prepared_sha256']==sha(p)
        verify();return
    assert sha(p)==OLD_PREP,'Unexpected original preparation generation'
    old=json.loads(p.read_text());key=str(script)
    assert old['inputs'][key]==OLD_CODE and sha(script)!=OLD_CODE
    for name,h in old['products'].items():assert sha(OUT/name)==h,name
    for path,h in old['inputs'].items():
        if path!=key:assert sha(path)==h,path
    for path,record in old['large_inputs'].items():assert identity(path)==record,path
    src=OUT/'iso';archive=src/'failed_serialization_arrays';archive.mkdir(exist_ok=True)
    for name in ['iso_axes.npz','aim_v2_axes.npz','vjepa2_v2_axes.npz']:
        path=src/name;assert path.exists() and not (src/'complete.json').exists()
        shutil.copy2(path,archive/name);assert sha(path)==sha(archive/name)
    shutil.copy2(p,OUT/'prepared_before_serialization_recovery.json')
    old['inputs'][key]=sha(script)
    save_receipt(p,old)
    verify()
    receipt=dict(original_prepared_sha256=OLD_PREP,new_prepared_sha256=sha(p),
                 original_producer_sha256=OLD_CODE,new_producer_sha256=sha(script),
                 recovery_script_sha256=sha(__file__),preserved_partial_axes={n:sha(archive/n) for n in ['iso_axes.npz','aim_v2_axes.npz','vjepa2_v2_axes.npz']},
                 scope='JSON scalar serialization repair only; discovery must be repeated; partial axes are not fitted results.')
    save_receipt(migration,receipt)

if __name__=='__main__':main()
