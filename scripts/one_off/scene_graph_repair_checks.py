#!/usr/bin/env python3
"""Independent real-smoke mutation checks, never mutating the corrected outputs."""
import argparse,json,sys,tempfile
from pathlib import Path
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'graph_pipeline/attention_lane'))
from scene_graph_verify import verify,validate_shard,FIELDS
from scene_graph_contract import code_hashes,SCHEMA

def run(root):
    root=Path(root);checks={}
    stems=sorted(p.name.removesuffix('.receipt.json') for p in (root/'store').glob('*.receipt.json'))
    side=pd.concat([pd.read_parquet(root/'store'/f'{s}.sidecar.parquet') for s in stems],ignore_index=True)
    led=side[['global_index','image_uid']].copy();led['eligible']=True
    def check_failure(name,table_mutation=None,array_mutation=None):
        s=stems[-1];sc=pd.read_parquet(root/'store'/f'{s}.sidecar.parquet')
        z=dict(np.load(root/'store'/f'{s}.npz'));words=dict(np.load(root/'words'/f'{s}.npz',allow_pickle=True))
        tables={name:pd.read_parquet(root/'graphs'/f'{s}.{name}.parquet') for name in FIELDS}
        if table_mutation:table_mutation(tables)
        if array_mutation:array_mutation(z)
        try:validate_shard(z,sc,tables,words)
        except ValueError as e:checks[name]=str(e)
        else:raise AssertionError('invalid fixture passed: '+name)
    check_failure('missing_normals',array_mutation=lambda z:z.pop('cell_normals'))
    check_failure('wrong_mask',array_mutation=lambda z:z['support'].__setitem__((0,0),z['support'][0,0]^128))
    check_failure('missing_node',table_mutation=lambda t:t.__setitem__('nodes',t['nodes'].iloc[1:]))
    check_failure('missing_pair',table_mutation=lambda t:t.__setitem__('edges',t['edges'].iloc[1:]))
    check_failure('missing_atom',table_mutation=lambda t:t.__setitem__('atoms',t['atoms'].iloc[1:]))
    check_failure('missing_terms',table_mutation=lambda t:t.__setitem__('nodes',t['nodes'].drop(columns='term_evidence_open.bare')))
    for name,missing_stage,add_row in (('missing_words','words',False),('missing_graphs','graphs',False),('production_missing_row',None,True),('no_checksums',None,False)):
        with tempfile.TemporaryDirectory(prefix='scene_graph_gate_') as temp:
            temp=Path(temp)
            for d in ('store','words','graphs','reference'):
                if d!=missing_stage:(temp/d).symlink_to((root/d).resolve(),target_is_directory=True)
            population=led.copy()
            if add_row:population=pd.concat([population,pd.DataFrame([dict(global_index=99999999,image_uid='required-but-absent',eligible=True)])],ignore_index=True)
            assert not verify(temp,'U4E8',check_shas=name!='no_checksums',ledger=population),name
            checks[name]=json.loads((temp/'verify_complete.json').read_text())
    record=dict(complete=True,schema=SCHEMA,code=code_hashes(),checks=checks)
    (root/'mutation_checks.json').write_text(json.dumps(record,indent=2))
    print('PASS',len(checks),'real-output mutation/coverage checks')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',required=True);run(p.parse_args().root)
