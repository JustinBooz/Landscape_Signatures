"""Sealed local v3 recovery certification and conditionally authorized full fit.

Run via the shared memory gate. No cloud calls, outer-test teachers, recipe
selection or second development fit. The recovery check uses 96 train/33 inner
validation rows solely to compare exact checkpoint continuation on native33.
"""
import argparse
import json
import os
from pathlib import Path
import sys
import time

for _key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ.setdefault(_key, '1')
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')

import numpy as np
import torch
import train_v3_cloud as C
import train_v3_local as L
from common import save_json, sha, digest


def log(message):
    print(time.strftime('[%Y-%m-%d %H:%M:%S]'), message, flush=True)


def check_seal(root):
    seal = json.loads((root/'source_manifest.json').read_text())
    for name, expected in seal['files'].items():
        if sha(root/name) != expected:
            raise ValueError('source snapshot changed: '+name)
    decision = json.loads((root/'launch_decision.json').read_text())
    if decision.get('local_full_fit') != 'authorized_if_recovery_passes':
        raise ValueError('no conditional local full-fit decision')
    if sha(decision['readout_summary']) != decision['readout_summary_sha256']:
        raise ValueError('changed development evidence')
    return seal, decision


def load(root):
    seal, decision = check_seal(root)
    source = root/'source/place_model'
    t3 = C.import_v3(source)
    T, tr, va, identity, part = t3.D3.load_full(log)
    checked_tr, checked_va = C._partition(part, T['global_index'])
    if not np.array_equal(tr, checked_tr) or not np.array_equal(va, checked_va):
        raise ValueError('frozen partition changed')
    if len(tr) != 178684 or len(va) != 41421 or T['atom_ids_raw'].shape != (278751,1089,64):
        raise ValueError('requires frozen full native33/all64 population')
    for key in ('manifest_sha256', 'partition_sha256', 'teacher_index_sha256', 'targets'):
        if identity[key] != decision['input_identity'][key]:
            raise ValueError('changed input generation: '+key)
    identity = dict(identity, local_generation=dict(
        source_manifest_sha256=sha(root/'source_manifest.json'),
        launch_decision_sha256=sha(root/'launch_decision.json'),
        input_integrity='recovered verified generation with manifest/partition/target binding; not a new 531GB checksum pass'))
    return t3, T, tr, va, identity, source


def exact(a, b, where='state'):
    if torch.is_tensor(a):
        if not torch.is_tensor(b) or not torch.equal(a,b):
            raise AssertionError('tensor mismatch: '+where)
    elif isinstance(a,np.ndarray):
        if not np.array_equal(a,b):
            raise AssertionError('array mismatch: '+where)
    elif isinstance(a,dict):
        if a.keys() != b.keys():
            raise AssertionError('key mismatch: '+where)
        for k in a: exact(a[k], b[k], where+'.'+str(k))
    elif isinstance(a,(list,tuple)):
        if len(a) != len(b): raise AssertionError('length mismatch: '+where)
        for i,(aa,bb) in enumerate(zip(a,b)): exact(aa,bb,where+'.'+str(i))
    elif a != b:
        raise AssertionError('value mismatch: '+where)


def recovery(root):
    t3,T,tr,va,identity,source = load(root)
    folder = root/'recovery'
    receipt = folder/'complete.json'
    if receipt.exists():
        rec=json.loads(receipt.read_text())
        if rec['source_manifest_sha256'] != sha(root/'source_manifest.json'):
            raise ValueError('stale recovery receipt')
        return
    if (folder/'whole/latest.pt').exists() or (folder/'resumed/latest.pt').exists():
        raise ValueError('incomplete recovery generation retained; inspect before repeating')
    folder.mkdir(parents=True,exist_ok=True)
    # Actual full recipe and native shape; this tiny fixed subset is never used
    # to select a model or stopping rule. No timed benchmark is repeated.
    tr,va=tr[:96],va[:33]
    identity=dict(identity, purpose='checkpoint_recovery_only',
                  recovery_rows=dict(train=digest(tr.tolist()), val=digest(va.tolist())))
    kw=dict(T=T,tr=tr,va=va,cfg=t3.CFG,source=source,identity=identity,
            device='cuda',workers=6,depth=8,checkpoint_seconds=300,log=log)
    started=time.monotonic()
    assert L.fit(**kw,out=folder/'whole',stop_after_batches=9) is None
    assert L.fit(**kw,out=folder/'resumed',stop_after_batches=4) is None
    first=torch.load(folder/'resumed/latest.pt',map_location='cpu',weights_only=False)
    assert first['phase']=='val' and first['cursor']==32
    del first
    assert L.fit(**kw,out=folder/'resumed',stop_after_batches=5) is None
    a=torch.load(folder/'whole/latest.pt',map_location='cpu',weights_only=False)
    b=torch.load(folder/'resumed/latest.pt',map_location='cpu',weights_only=False)
    fields=('binding','model','optimizer','vocab_atoms','numpy_rng','val_rng','torch_rng','cuda_rng',
            'best_state','best_loss','best_epoch','bad','reference','order','cursor','phase','epoch',
            'batches','rows_seen','k','totals','n')
    for field in fields: exact(a[field],b[field],field)
    exact([{k:r[k] for k in ('epoch','train','val')} for r in a['curves']],
          [{k:r[k] for k in ('epoch','train','val')} for r in b['curves']], 'curves')
    save_json(receipt,dict(status='exact_native33_gpu_resume_pass',
              source_manifest_sha256=sha(root/'source_manifest.json'),
              device=torch.cuda.get_device_name(), grid=33, coefficients=64,
              train_rows=96,validation_rows=33, compared_batches=9,
              interruption='validation cursor32/33; resume through one-row partial batch and next epoch',
              compared_fields=fields, seconds=time.monotonic()-started,
              scientific_evidence=False, checkpoint_sha256={
                  n:sha(folder/n/'latest.pt') for n in ('whole','resumed')}))
    log('exact native33 GPU checkpoint continuation passed')


def fit(root):
    t3,T,tr,va,identity,source = load(root)
    rec=json.loads((root/'recovery/complete.json').read_text())
    if rec['status'] != 'exact_native33_gpu_resume_pass' or rec['source_manifest_sha256'] != sha(root/'source_manifest.json'):
        raise ValueError('missing or stale exact-resume certification')
    save_json(root/'run_status.json',dict(status='full_fit_running',
        started_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),
        train_rows=len(tr),validation_rows=len(va),outer_test='untouched',
        device=torch.cuda.get_device_name(), pid=os.getpid(), cloud_operations='none'))
    result=L.fit(T,tr,va,t3.CFG,source,root/'fit',identity,device='cuda',
                 workers=6,depth=8,checkpoint_seconds=120,log=log)
    save_json(root/'run_status.json',dict(status='full_fit_complete' if result is not None else 'checkpointed',
        updated_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),
        fit_status=json.loads((root/'fit/status.json').read_text()),
        outer_test='untouched',human_validation='not_run',cloud_operations='none'))
    return 0 if result is not None else 75


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('stage',choices=['recovery','fit'])
    ap.add_argument('--root',type=Path,required=True)
    args=ap.parse_args()
    try:
        if args.stage=='recovery': recovery(args.root);return 0
        return fit(args.root)
    except Exception as exc:
        save_json(args.root/(args.stage+'_failure.json'),dict(error=repr(exc),time_unix=time.time()))
        raise


if __name__=='__main__':
    sys.exit(main())
