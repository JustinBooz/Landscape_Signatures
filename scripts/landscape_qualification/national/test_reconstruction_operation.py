"""Producer-style generated integration; no actual observations or parameters."""
from copy import deepcopy
from dataclasses import asdict
from fractions import Fraction
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
from unittest.mock import patch

import numpy as np
import pytest

from . import reconstruction as K
from . import reconstruction_runner as R
from . import reconstruction_source as S
from . import reconstruction_weights as W
from . import reconstruction_operation as O
from .test_reconstruction_source import Fixture, approve


def write(path,value):
    path.write_text(K.canonical(value));return R.sha(path.read_bytes())


def fixture(root,policy='all_original_cells'):
    (root/'input').mkdir();(root/'review').mkdir()
    f=Fixture(root/'input',complete_images=True)
    # Put repeated capture keys on opposite sides of a transaction boundary.
    f.contract['images']=[f.contract['images'][i] for i in (0,2,3,1)]
    for i,r in enumerate(f.contract['images']):r['ordinal']=i
    if policy=='frozen_primary_mask':
        bits=[(1<<64)-1,0,1|(1<<63),1|(1<<1)|(1<<2)|(1<<4)|(1<<63)]
        np.save(f.paths['primary'],np.array(bits,np.uint64));f.repin()
    for r in f.contract['images']:
        if policy=='frozen_primary_mask':r['expected_primary_bits']=bits[r['global_index']]
        r['retained_bits']=W.ALL_CELLS if policy=='all_original_cells' else r['expected_primary_bits']
    records=[W.ImageSupport(r['ordinal'],r['image_uid'],r['keys']['capture'],r['retained_bits'],
                           0 if r['global_index']==2 else W.ALL_CELLS) for r in f.contract['images']]
    support=root/'review/support.json'
    write(support,dict(kind='generated_support_metadata',records=[asdict(x) for x in records],all_payloads_generated=True))
    masses={r.capture_key:((7,3) if r.capture_key=='shared' else (5,7)) for r in records}
    census=W.build_census(records,masses,population_id='generated_finite_panel_v1',metadata_sha256=R.sha(support.read_bytes()),support_policy=policy)
    f.contract.update(population_contract='generated_finite_panel_v1',support_policy=policy)
    proto=f.contract['accounts']['token']
    f.contract['accounts']={n:dict(proto,population_contract='generated_finite_panel_v1',weight_policy=census['contract'][n+'_mass_policy']) for n in ('token','capture')}
    for r,w in zip(f.contract['images'],census['images']):r['weights']=w['weights']
    review={}
    for role,path in [('support_and_missingness',support),('identity_and_purposes',root/'review/identity.json'),('decoder_lineage',root/'review/decoder.json')]:
        if role!='support_and_missingness':write(path,dict(kind='generated_fixture_review',role=role,source_contract_sha256=K.fingerprint(f.contract)))
        review[role]=O.metadata_binding(path)
    limits=O.Limits(1<<20,4<<20,32<<20,3<<30,1<<20,1<<20,120.,512<<20,2)
    source_limits=asdict(f.limits);source_limits['max_seconds']=120.
    rl=R.Limits(8,64,64*300,4<<20,2,16,64,8<<20,1<<20,3<<30,120.,1<<20)
    plan=dict(scope='generated_fixture_only',source_contract=f.contract,source_admission=approve(f.contract,S.Limits(**source_limits)),
              census=census,census_sha256=K.fingerprint(census),reviewed_metadata=review,
              source_limits=source_limits,runner_limits=asdict(rl),operation_limits=asdict(limits),
              code_binding=O.code_binding(),runtime_binding=O.runtime_binding(),output_path=str(root/'result'),output_parent=R._surface(root))
    admission=dict(schema=O.VERSION+'/admission',approved=True,reviewer='generated fixture independent operation tests',plan=plan)
    path=root/'admission.json';sha=write(path,admission)
    return f,path,sha,admission


def run(root,**kwargs):
    f,p,sha,a=fixture(root,kwargs.pop('policy','all_original_cells'))
    return f,O.run_admitted(p,sha,**kwargs),a


def load(root,name):return json.loads((root/'result'/name).read_text())['body']


def oracle(f,census,name,key=None):
    xx=[];yy=[];ww=[]
    counts={k:sum(r['keys']['capture']==k for r in f.contract['images']) for k in census['contract']['capture_masses']}
    for r in f.contract['images']:
        if key and r['keys'][key[0]]!=key[1]:continue
        g=r['global_index'];bits=r['retained_bits'];n=bits.bit_count()
        if g==2 or not n:continue
        # Independent full-precision arithmetic from generated producer arrays.
        raw=f.q[g].astype(np.float32)*f.scale[g].astype(np.float32)[:,None]
        x=raw/np.maximum(np.sqrt(np.sum(raw*raw,axis=1,dtype=np.float32))[:,None],np.float32(1e-6))
        y=[]
        for cell in range(64):
            lo,hi=map(int,f.ptr[g*64+cell:g*64+cell+2]);z=np.zeros(f.M,np.float64)
            z[f.ids[lo:hi]]=f.values[lo:hi].astype(np.float64)
            y.append(z@f.W.astype(np.float64)+f.bias.astype(np.float64))
        mask=np.array([bool(bits&(1<<c)) for c in range(64)])
        m=census['contract']['capture_masses'][r['keys']['capture']]
        weight=1. if name=='token' else float(Fraction(m['numerator'],m['denominator'])/counts[r['keys']['capture']]/n)
        xx.append(x[mask].astype(np.float64));yy.append(np.asarray(y)[mask]);ww.extend([weight]*n)
    x,y,w=np.concatenate(xx),np.concatenate(yy),np.array(ww);e=x-y
    result=dict(n=len(w),weight=w.sum(),weight2=w@w)
    for tag,array in [('x',x),('y',y),('e',e)]:
        mean=np.average(array,axis=0,weights=w);result['mean_'+tag]=mean;result['m2_'+tag]=np.sum(w[:,None]*(array-mean)**2,axis=0)
    result['cross_ye']=np.sum(w[:,None]*(y-result['mean_y'])*(e-result['mean_e']),axis=0)
    return result


def assert_moment(actual,expected):
    assert actual.n==expected['n'];assert actual.weight==pytest.approx(expected['weight'],abs=1e-12)
    assert actual.weight2==pytest.approx(expected['weight2'],abs=1e-12)
    for name in K.WeightedMoments.fields:np.testing.assert_allclose(getattr(actual,name),expected[name],rtol=2e-6,atol=2e-6)


@pytest.mark.parametrize('policy',['all_original_cells','frozen_primary_mask'])
def test_complete_operation_direct_oracle_and_full_costs(tmp_path,policy):
    f,result,a=run(tmp_path,policy=policy);end=result['end'];cost=result['final_costs'];p=a['plan']
    assert end['status']=='complete' and end['scope']=='generated_fixture_only'
    assert end['result']['status']=='regional_engineering_complete' and not end['scientific_adoption']
    assert end['result']['additional_feature_access_authorized'] is False
    assert 'feature_access_authorized' not in end['result']
    assert cost['source']['counters']['fingerprint_images']==4 and cost['source']['counters']['compute_images']==4
    assert cost['source']['counters']['decoder_loads']==2 and cost['counters']['support_verifications']==4
    assert cost['runner']['counters']['decoder_calls']==4 and cost['runner']['counters']['image_weight_reductions']==8
    assert cost['runner']['counters']['input_array_bytes']>0 and 'generated_input_array_bytes' not in cost['runner']['counters']
    assert cost['process_lifetime_wall_seconds']>=cost['attempt_wall_seconds']>0
    assert cost['attempt_wall_seconds']>=end['costs']['attempt_wall_seconds']
    assert set(cost['stages'])=={'admission_metadata_ownership_initialization','source_initialization_integrity_headers','decoder_load_copy_hash','fingerprint_or_bound_restore',
        'runner_initialization_replay','compute_transactions_final_replay','closure_source_metadata_code_and_result','source_and_database_close','end_publication_fsync'}
    with sqlite3.connect(f'file:{tmp_path}/result/accounts/account.sqlite?mode=ro',uri=True) as db:
        for name in ('token','capture'):
            state,sha=db.execute('SELECT state,sha FROM totals WHERE account=?',(name,)).fetchone()
            assert_moment(R._unpack(state,sha,f.D),oracle(f,p['census'],name))
            for key,value,state,sha in db.execute('SELECT name,value,state,sha FROM groups WHERE account=?',(name,)):
                # Missing-only/zero-support groups may legitimately have zero mass.
                actual=R._unpack(state,sha,f.D)
                if actual.weight:assert_moment(actual,oracle(f,p['census'],name,(key,value)))
        assert db.execute('SELECT count(*) FROM images').fetchone()[0]==4
        assert db.execute('SELECT count(*) FROM partitions').fetchone()[0]==2
    coverage=end['result']['coverage']
    assert coverage['token']['total_slots']==coverage['capture']['total_slots']==256
    assert coverage['token']['missing_input']==64
    if policy=='all_original_cells':
        assert coverage['token']['retained_zero_target']==3 and coverage['token']['eligible_zero_code']>=3
        assert p['census']['totals']['missing']['numerator']>0
    else:assert p['census']['totals']['no_support']['numerator']>0


def test_missing_availability_mismatch_stops_without_reweighting(tmp_path):
    f,p,_,a=fixture(tmp_path)
    c=a['plan']['census']['contract'];records=[W.ImageSupport(**x) for x in c['records']]
    records=[W.ImageSupport(r.ordinal,r.image_uid,r.capture_key,r.support_bits,W.ALL_CELLS) for r in records]
    census=W.build_census(records,{k:(v['numerator'],v['denominator']) for k,v in c['capture_masses'].items()},
        population_id=c['population_id'],metadata_sha256=c['metadata_sha256'],support_policy=c['support_policy'])
    a['plan']['census']=census;a['plan']['census_sha256']=K.fingerprint(census)
    sha=write(p,a)
    with pytest.raises(ValueError,match='Actual support differs'):O.run_admitted(p,sha)
    end=load(tmp_path,'attempt_1_end.json');assert end['status']=='failed_closed'
    with sqlite3.connect(tmp_path/'result/accounts/account.sqlite') as db:assert db.execute('SELECT count(*) FROM images').fetchone()[0]==0


@pytest.mark.parametrize('mutation',['census_result','census_hash_and_result','weights','purpose','cells','scope','runtime','code','zero','metadata'])
def test_admission_mutations_reject_before_payload(tmp_path,mutation):
    f,p,sha,a=fixture(tmp_path);plan=a['plan']
    if mutation=='census_result':plan['census']['images'][0]['weights']['capture'][0]+=1
    elif mutation=='census_hash_and_result':plan['census']['token_counts']['observed']+=1;plan['census_sha256']=K.fingerprint(plan['census'])
    elif mutation=='weights':plan['source_contract']['images'][0]['weights']['token'][0]=3
    elif mutation=='purpose':plan['source_admission']['approved']=False
    elif mutation=='cells':plan['source_contract']['images'][0]['cells']=[0]
    elif mutation=='scope':plan['scope']='approved_existing_region_engineering'
    elif mutation=='runtime':plan['runtime_binding']['source']['numpy']='altered'
    elif mutation=='code':plan['code_binding'][str(Path(O.__file__).resolve())]='0'*64
    elif mutation=='zero':plan['source_contract']['accounts']['capture']['zero_target_policy']='exclude_zero_for_direction_only'
    else:plan['reviewed_metadata']['support_and_missingness']['sha256']='0'*64
    sha=write(p,a)
    with patch.object(S._Pinned,'__init__',side_effect=AssertionError('payload source opened')):
        with pytest.raises(ValueError):O.run_admitted(p,sha)


def test_plain_runner_cannot_accept_regional_contract_or_fake_context(tmp_path):
    f,p,sha,a=fixture(tmp_path)
    with pytest.raises(ValueError,match='generated'):R.RunnerContract('approved_existing_region_engineering',(),(),'', '',1)
    with pytest.raises(ValueError,match='Live regional'):R.ReconstructionRunner(tmp_path/'bad',None,None,None,{},regional_operation=object())
    assert not (tmp_path/'bad').exists()


def test_safe_resume_full_replay_and_two_attempt_bound(tmp_path):
    f,p,sha,a=fixture(tmp_path);first=O.run_admitted(p,sha,stop_after_partitions=1)
    assert first['end']['status']=='checkpoint';fp=(tmp_path/'result/fingerprint.json').read_bytes()
    second=O.run_admitted(p,sha,resume=True)
    assert second['end']['status']=='complete' and second['end']['attempt']==2
    assert second['end']['prior_attempts'][0]['status']=='checkpoint'
    assert (tmp_path/'result/fingerprint.json').read_bytes()==fp
    assert second['final_costs']['source']['counters']['fingerprint_images']==0
    assert second['final_costs']['source']['counters']['compute_images']==2
    with patch.object(S._Pinned,'__init__',side_effect=AssertionError('third payload verification')):
        with pytest.raises(ValueError,match='allowance exhausted'):O.run_admitted(p,sha,resume=True)


@pytest.mark.parametrize('event',['after_claim','before_commit'])
def test_real_process_death_consumes_attempt_and_resumes(tmp_path,event):
    f,p,sha,a=fixture(tmp_path)
    code="from scripts.landscape_qualification.national import reconstruction_operation as O; import os,sys; O.run_admitted(sys.argv[1],sys.argv[2],fault_hook=lambda e,n: os._exit(79) if e==sys.argv[3] and (e=='after_claim' or n==4) else None)"
    child=subprocess.run([sys.executable,'-c',code,str(p),sha,event],capture_output=True,timeout=90)
    assert child.returncode==79,child.stderr.decode()
    assert (tmp_path/'result/attempt_1.json').exists() and not (tmp_path/'result/attempt_1_end.json').exists()
    result=O.run_admitted(p,sha,resume=True);assert result['end']['status']=='complete' and result['end']['attempt']==2
    assert result['end']['prior_attempts'][0]['status']=='interrupted_without_end'
    with sqlite3.connect(tmp_path/'result/accounts/account.sqlite') as db:assert db.execute('SELECT count(*) FROM images').fetchone()[0]==4


@pytest.mark.parametrize('mutation',['fingerprint','sqlite','claim','source','support'])
def test_resume_tampering_rejects(tmp_path,mutation):
    f,p,sha,a=fixture(tmp_path);O.run_admitted(p,sha,stop_after_partitions=1)
    if mutation=='fingerprint':
        q=tmp_path/'result/fingerprint.json';v=json.loads(q.read_text());v['body']['entries'][0]['input_sha256']='0'*64;q.write_text(json.dumps(v))
    elif mutation=='sqlite':
        with sqlite3.connect(tmp_path/'result/accounts/account.sqlite') as db:db.execute("UPDATE images SET payload='{}' WHERE ordinal=0")
    elif mutation=='claim':(tmp_path/'result/attempt_1.json').write_text('{}')
    elif mutation=='source':
        q=f.paths['values'];data=q.read_bytes();q.write_bytes(data[:-1]+bytes([data[-1]^1]))
    else:(tmp_path/'review/support.json').write_text('{}')
    with pytest.raises(ValueError):O.run_admitted(p,sha,resume=True)


def test_output_overlap_and_replacement_ownership(tmp_path):
    f,p,_,a=fixture(tmp_path);a['plan']['output_path']=str(tmp_path/'input'/'result');a['plan']['output_parent']=R._surface(tmp_path/'input');sha=write(p,a)
    with pytest.raises(ValueError,match='overlap'):O.run_admitted(p,sha)
    assert not (tmp_path/'input/result').exists()
    a['plan']['output_path']=str(tmp_path/'result');a['plan']['output_parent']=R._surface(tmp_path);sha=write(p,a)
    op=O._Operation(p,sha,resume=False)
    try:
        with pytest.raises(BlockingIOError):O._Operation(p,sha,resume=True)
        lock=tmp_path/'result/writer.lock';lock.rename(tmp_path/'result/old.lock');lock.write_bytes(b'')
        with pytest.raises(ValueError,match='lock replaced'):op.guard()
        with pytest.raises(BlockingIOError):O._Operation(p,sha,resume=True)
    finally:op.close()


@pytest.mark.parametrize('kind',['database','account_directory','end_cost','end_scope'])
def test_additional_resume_identity_and_end_domains(tmp_path,kind):
    f,p,sha,a=fixture(tmp_path);O.run_admitted(p,sha,stop_after_partitions=1)
    if kind=='database':
        path=tmp_path/'result/accounts/account.sqlite';data=path.read_bytes();path.unlink();path.write_bytes(data)
    elif kind=='account_directory':
        path=tmp_path/'result/accounts';path.rename(tmp_path/'old_accounts');path.mkdir()
        for name in ('writer.lock','account.sqlite'):(path/name).write_bytes((tmp_path/'old_accounts'/name).read_bytes())
    else:
        path=tmp_path/'result/attempt_1_end.json';v=json.loads(path.read_text())
        if kind=='end_cost':v['body']['costs']['source']['counters']['hash_bytes']=-1
        else:v['body']['scope']='approved_existing_region_engineering'
        v['sha256']=K.fingerprint(v['body']);path.write_text(K.canonical(v))
    with patch.object(S._Pinned,'__init__',side_effect=AssertionError('must reject before source payloads')):
        with pytest.raises(ValueError):O.run_admitted(p,sha,resume=True)


def test_total_hash_budget_rejects_before_sources_or_output(tmp_path):
    f,p,sha,a=fixture(tmp_path);a['plan']['source_limits']['max_hash_bytes']=1
    a['plan']['source_admission']['limits']=a['plan']['source_limits'];sha=write(p,a)
    with patch.object(S._Pinned,'__init__',side_effect=AssertionError('source opened')):
        with pytest.raises(ValueError,match='Complete source-integrity'):O.run_admitted(p,sha)
    assert not (tmp_path/'result').exists()


def test_real_cli_canonical_module_identity_checkpoint_and_resume(tmp_path):
    env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',CUDA_VISIBLE_DEVICES='')
    setup="from pathlib import Path; import json,sys,torch; torch.set_num_threads(1); torch.set_num_interop_threads(1); from scripts.landscape_qualification.national.test_reconstruction_operation import fixture; f,p,sha,a=fixture(Path(sys.argv[1])); print(json.dumps([str(p),sha]))"
    made=subprocess.run([sys.executable,'-c',setup,str(tmp_path)],env=env,capture_output=True,text=True,timeout=90)
    assert made.returncode==0,made.stderr
    path,sha=json.loads(made.stdout)
    args=[sys.executable,'-m','scripts.landscape_qualification.national.reconstruction_operation',
          '--admission',path,'--admission-sha256',sha]
    for extra,status in [(['--stop-after-partitions','1'],'checkpoint'),(['--resume'],'complete')]:
        child=subprocess.run(args+extra,env=env,capture_output=True,text=True,timeout=90)
        assert child.returncode==0,child.stderr
        value=json.loads(child.stdout)
        assert value['end']['scope']=='generated_fixture_only' and value['end']['status']==status
        assert value['end']['result']['status']=='regional_engineering_'+status
        assert value['scientific_adoption'] is False
