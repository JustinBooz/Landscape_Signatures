#!/usr/bin/env python3
"""Arm the existing formal-stage scheduler only after both screens are backed up."""
import json
import os
from pathlib import Path
import sys
import time
R=Path('/home/jubooz/landscape_signatures')
sys.path.insert(0,str(R/'graph_pipeline'))
B=R/'v2_data/mlaxes_h200_20261005';CONFIG=B/'adaptive/cloud_config.json'


def screen_ready(root,lengths,ridges):
    from explanatory_axes.multilevel import geo_route as RT
    root=Path(root);results=[]
    for length in lengths:
        p=root/f'status_{float(length)}_completed.json'
        if not p.exists():return None
        status=json.loads(p.read_text())
        fits=[x for x in status.get('steps',[]) if x.get('step')=='fit']
        if status.get('state')!='complete' or sorted(float(x['lambda_f']) for x in fits)!=sorted(ridges):return None
        for f in fits:
            if float(f['length'])!=float(length):raise RuntimeError('Screen length binding differs')
            d=root/'fits'/f['key'];r=RT.validated_result(d)
            if r is None:return None
            if r['identity']['ridge']!=f['lambda_f']:raise RuntimeError('Screen ridge binding differs')
            results.append(dict(length=length,ridge=f['lambda_f'],key=f['key'],result=str(d/'result.json')))
    return results


def main():
    from explanatory_axes.multilevel.store import atomic_json,sha,fast_identity,same_identity
    from explanatory_axes.multilevel.geo_cloud import deadline,remote
    c=json.loads(CONFIG.read_text());assert c['approved']
    assignment=json.loads((B/'parallel/assignment.json').read_text())
    schedule=json.loads((R/'graph_pipeline/outputs_v2_vitl_multilevel_axes_20261002/geographic_production/head_screen/schedule.json').read_text())
    while True:
        deadline(c)
        for path,want in c['local_code'].items():assert sha(path)==want,f'Code changed after approval: {path}'
        records=[]
        for pod in c['pods']:
            ready=screen_ready(pod['backup_root'],assignment['lengths'][pod['role']],schedule['ridges'])
            if ready is not None:
                receipt=B/'adaptive'/('screen_complete_'+pod['role']+'.json')
                prior=json.loads(receipt.read_text()) if receipt.exists() else {}
                hashes=prior.get('full_sha_matches',{})
                for row in ready:
                    for name in ('heads.pt','G.npy','result.json'):
                        p=Path(row['result']).parent/name;key=row['key']+'/'+name
                        if key in hashes and same_identity(hashes[key]['local']):continue
                        deadline(c)
                        source='/workspace/fine_20261006/fits/'+key
                        code="import pathlib,hashlib,json;p=pathlib.Path("+repr(source)+");print(json.dumps(dict(sha256=hashlib.file_digest(p.open('rb'),'sha256').hexdigest(),bytes=p.stat().st_size)))"
                        expected=remote(pod,code,timeout=300)
                        local=fast_identity(p,full=True)
                        if local['sha256']!=expected['sha256'] or local['bytes']!=expected['bytes']:
                            raise RuntimeError('Screen download full SHA mismatch: '+str(p))
                        hashes[key]=dict(local=local,remote=expected)
                        atomic_json(receipt,dict(pod=pod['id'],verified=False,full_sha_matches=hashes))
                atomic_json(receipt,dict(pod=pod['id'],verified=True,validated_unix=time.time(),results=ready,
                                        full_sha_matches=hashes,package=c['package']))
                records.append(str(receipt))
        atomic_json(B/'adaptive/gate_status.json',dict(state='ready' if len(records)==len(c['pods']) else 'waiting_for_both_screens',
                    ready_receipts=records,updated_unix=time.time(),package=c['package']))
        if len(records)==len(c['pods']):break
        time.sleep(30)
    orch=R/'graph_pipeline/outputs_v2_vitl_multilevel_axes_20261002/orchestration'
    atomic_json(orch/'geography_authorized.json',dict(authorized_by='user: integrate adaptive/joint geography now',
                time=time.time(),integration_config=str(CONFIG),screen_receipts=records,
                note='Both screen queues numerically accepted and downloaded. Scheduler still performs current CUDA certification before formal stage. Shared cloud deadline remains enforced.'))
    print('Formal geography armed through the existing scheduler; no duplicate local jobs',flush=True)


if __name__=='__main__':main()
