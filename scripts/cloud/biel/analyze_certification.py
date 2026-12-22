"""Offline re-analysis correcting archived support units; preserves first receipts."""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
from common import sha,save_json
from certify_teachers import compare,align_parts,numeric,decode_checkpoint


def load_results(root, observations=None):
    out={}
    for f in root.glob('*.json'):
        rec=json.loads(f.read_text())
        if rec.get('status')!='teacher_batch_measured':continue
        if observations is not None and not set(rec['dependencies']['observations']) & set(observations):continue
        from common import digest
        if sha(root/(digest(rec['dependencies']['observations'])+'.npz'))!=rec['sha256']:raise ValueError('changed checkpoint')
        for r in decode_checkpoint(root,rec):
            if observations is None or r['observation_id'] in observations:out[r['observation_id']]=r
    return out


def main(a):
    rows=pd.read_parquet(a.fixtures/'parity.parquet').to_dict('records')
    singleton=load_results(a.results/'parity-b1');historical=[]
    fixture=json.loads((a.fixtures/'fixtures.json').read_text())
    with np.load(a.fixtures/'references.npz') as refs:
        for i in range(fixture['native_count']):
            ref={};rename={'al_q':'part_al_q','al_s':'part_al_s','raw_q':'part_raw_q','raw_s':'part_raw_s','cls_part':'cls_part_heads','cnt':'counts','cls_removed':'cls_removed_heads','patch_removed':'removed_prefix_heads'}
            for k in refs.files:
                if k.startswith(f'{i}/scene/'):
                    name=k.split('/')[-1]
                    if name!='nonE_share':ref[rename.get(name,name)]=refs[k]
            for k in ('al_q','al_s','cls_raw','support33'):ref[k]=refs[f'{i}/token/{k}']
            ref['global_al']=refs[f'{i}/token/glob'];current=singleton[rows[i]['observation_id']]
            result=compare(ref,current,historical=True);cur,partition=align_parts(ref,current)
            result['checks']['nonE_mean']=numeric(refs[f'{i}/scene/nonE_share'],cur['nonE_heads'].mean(1),1e-4,1e-3);result['pass_'] &= result['checks']['nonE_mean']['pass_']
            historical.append(dict(observation_id=rows[i]['observation_id'],source=rows[i]['source'],**result))
    atom_diagnostics={}
    for b in (8,16):
        batched=load_results(a.results/f'parity-b{b}');details=[]
        for oid,ref in singleton.items():
            cur=batched[oid]
            for key,val in [('mask_atom_ids','mask_atom_values'),('biel_atom_ids','biel_atom_values')]:
                if key not in ref or np.array_equal(ref[key],cur[key]):continue
                ix1=np.argsort(ref[key],axis=-1,kind='stable');ix2=np.argsort(cur[key],axis=-1,kind='stable')
                ids1=np.take_along_axis(ref[key],ix1,-1);ids2=np.take_along_axis(cur[key],ix2,-1)
                v1=np.take_along_axis(ref[val],ix1,-1);v2=np.take_along_axis(cur[val],ix2,-1)
                details.append(dict(observation_id=oid,field=key,rank_entries_changed=int((ref[key]!=cur[key]).sum()),same_atom_sets=bool(np.array_equal(ids1,ids2)),activation_comparison=numeric(v1,v2),exact_values_after_id_sort=bool(np.array_equal(v1,v2))))
        atom_diagnostics[str(b)]=details
    save_json(a.out,dict(status='historical_parity_failed' if not all(r['pass_'] for r in historical) else 'historical_parity_passed',correction='archived uint8 support compared after exact original round(fraction*255); no thresholds changed',code_sha256=sha(Path(__file__)),comparator_sha256=sha(Path(__file__).with_name('certify_teachers.py')),original_report_sha256=sha(a.results/'parity.json'),historical=historical,atom_order_diagnostics=atom_diagnostics))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for n in ('fixtures','results','out'):p.add_argument('--'+n,type=Path,required=True)
    main(p.parse_args())
