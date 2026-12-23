"""Generated native-schema metadata only; no real metadata rows or other payloads."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from scripts.landscape_qualification.national import national_metadata_actual as M
from scripts.landscape_qualification.national.test_national_metadata import data

N = M.N
FILES = dict(manifest='manifest.parquet', rows='rows.parquet', captures='captures_partition.parquet',
             groups='groups_partition.parquet', views='views.parquet')


def write_json(path, value):
    path.write_bytes(N.encoded(value))
    return M.small(path)


def payloads(n=45):
    d=data(n)
    for name, records in d.items():
        for r in records:
            for k in M.TYPES[name]: r.setdefault(k,None)
    return d


def fixture(root, d=None, marker=True, schema_change=None, split_override=None):
    root.mkdir();(root/'receipts').mkdir()
    d=payloads() if d is None else d
    generation='generated:actual-adapter-test'
    for name, records in d.items():
        fields=[(c,pa.type_for_alias(t)) for c,t in M.TYPES[name].items()]
        if schema_change and schema_change[0]==name:
            fields=[(c,schema_change[2] if c==schema_change[1] else t) for c,t in fields]
        schema=pa.schema(fields)
        if marker:schema=schema.with_metadata({b'qualification_kind':b'generated_fixture',b'qualification_generation':generation.encode()})
        pq.write_table(pa.Table.from_pylist(records,schema=schema),root/FILES[name],row_group_size=7)
    # Hash-only partition component. No view body enters the four-family reader.
    pq.write_table(pa.table({'generated_view_id':[1,2]}).replace_schema_metadata(
        {b'qualification_kind':b'generated_fixture',b'qualification_generation':generation.encode()}),root/FILES['views'])
    bind={name:M.small(root/f) for name,f in FILES.items()}
    ib=write_json(root/'inputs.json',dict(manifest=dict(path=str(root/FILES['manifest']),sha256=bind['manifest']['sha256'])))
    code={name:M.small(M.A.GP/'explanatory_axes/multilevel'/(name+'.py'))['sha256'] for name in ('schema','hashing','archive','identity')}
    product=lambda k:dict(sha256=bind[k]['sha256'],bytes=bind[k]['stat']['bytes'])
    inv=dict(inputs=ib['sha256'],code=code,products={str(root/FILES['rows']):product('rows')})
    vb=write_json(root/'receipts/inventory.done.json',inv)
    split=split_override or hashlib.sha256((root/FILES['views']).read_bytes()+(root/FILES['captures']).read_bytes()).hexdigest()
    part=dict(inputs=ib['sha256'],upstream=dict(inventory=vb['sha256']),code=code,split_sha256=split,
              products={str(root/FILES[k]):product(k) for k in ('captures','groups','views')})
    pb=write_json(root/'receipts/partitions.done.json',part)
    c0=dict(split_sha256=split,source_bindings={str(root/FILES[k]):dict(bind[k],expected_sha256=bind[k]['sha256'],verification='fresh_full_file_sha256') for k in FILES})
    write_json(root/'c0.json',c0)
    header=dict(source_bindings={str(root/'inputs.json'):ib,str(root/'receipts/inventory.done.json'):vb,
                                str(root/'receipts/partitions.done.json'):pb,**M.code_bindings()})
    write_json(root/'header.json',header)
    p=root/'fixture.json';write_json(p,dict(kind='generated_fixture',generation=generation))
    return p


def admit(tmp_path, *, d=None, cap=25, **kwargs):
    p=fixture(tmp_path/'input',d,**kwargs)
    plan=M.preflight_fixture(p,tmp_path)
    a=M.disabled_admission(plan,'result');a.update(approved=True,approved_by='generated-test-only',cap=cap)
    path=tmp_path/'admission.json';bound=write_json(path,a)
    return path,bound['sha256'],plan


def load(tmp_path,name):return json.loads((tmp_path/'result'/name).read_text())


def test_header_only_capability_excludes_bodies_hashes_and_fixture_runner(tmp_path):
    p=fixture(tmp_path/'input')
    with patch.object(pq.ParquetFile,'iter_batches',side_effect=AssertionError('body')), \
         patch.object(pq.ParquetFile,'read',side_effect=AssertionError('body')), \
         patch.object(pq.ParquetFile,'read_row_group',side_effect=AssertionError('body')), \
         patch.object(N,'hash_file',side_effect=AssertionError('body hash')), \
         patch.object(N,'fixture_preflight',side_effect=AssertionError('wrong adapter')):
        plan=M.preflight_fixture(p,tmp_path)
    assert plan['sources']['manifest']['schema']['image_uid']=='large_string'
    assert plan['partition_views']['use'].startswith('hash only')
    assert plan['actual_body_rows_read'] is plan['actual_body_hashes_read'] is plan['explicit_key_order_verified'] is False
    assert len(plan['sources']['manifest']['row_groups'])==7
    assert plan['cost_forecast']['fits_1800_second_attempt']


def test_native_fixture_direct_original_algorithm_and_complete_costs(tmp_path):
    path,sha,plan=admit(tmp_path)
    with patch.object(N,'compute',wraps=N.compute) as compute,patch.object(N,'rows',wraps=N.rows) as rows, \
         patch.object(N,'fixture_preflight',side_effect=AssertionError('wrong preflight')), \
         patch.object(N,'run_fixture',side_effect=AssertionError('wrong runner')):
        result=M.run_admitted(path,sha)
    assert result['status']=='complete'
    assert [c.args[0] for c in compute.call_args_list]==list(N.STAGES)
    assert [c.args[1] for c in rows.call_args_list]==['manifest','rows','rows','manifest','captures','groups']
    assert result['costs']['projected_passes']==dict(manifest=2,rows=2,captures=1,groups=1)
    minimum=plan['cost_forecast']['full_metadata_hash_bytes_per_attempt']+plan['cost_forecast']['concatenated_partition_hash_extra_bytes_per_attempt']
    minimum+=2*sum(v['stat']['bytes'] for v in (*plan['metadata'].values(),*plan['code'].values()))+path.stat().st_size
    assert result['costs']['hash_bytes']==minimum
    assert result['costs']['projected_compressed_bytes']==plan['cost_forecast']['projected_compressed_bytes_per_attempt']
    summary=load(tmp_path,'summary.json')
    assert summary['actual_metadata_acquired'] is False and summary['selected_count']==25
    for r in summary['metadata_proposals']:
        assert r['place_exposure']=='unknown_closed'
        assert r['protections']['geographic_challenge']=='unknown_closed'
        assert not r['feature_access_authorized'] and not r['raw_image_access_authorized']
    assert result['archive_residence']==result['crop_generation']==result['mask_recipe']==result['model_place_exposure']==result['purpose_access']=='unknown_closed'


@pytest.mark.parametrize('cap',[1,7,32,53])
def test_independent_fullsort_oracle(tmp_path,cap):
    d=payloads(173);path,sha,plan=admit(tmp_path,d=d,cap=cap)
    M.run_admitted(path,sha)
    # Independent materializing oracle: every row sorted, no streaming heap or
    # accepted selector helper. Formula uses source-defined deterministic hash.
    generation=plan['generation'];native={r['global_index']:r for r in d['rows']}
    records=[];bycell={}
    for m in d['manifest']:
        r=native[m['global_index']];source=M.R.SOURCES[r['source_code']]
        support=M.R.SUPPORT[r['support_status']];cell=source+'/'+support
        rank=int(hashlib.sha256(json.dumps([generation,m['global_index'],m['image_uid']],separators=(',',':')).encode()).hexdigest(),16)
        item=(rank,m['global_index']);records.append(item);bycell.setdefault(cell,[]).append(item)
    cellhash=lambda c:hashlib.sha256(json.dumps([generation,'cell',c],separators=(',',':')).encode()).hexdigest()
    cells=sorted(bycell,key=lambda c:(cellhash(c),c))[:cap]
    selected={min(bycell[c])[1] for c in cells}
    for _,gi in sorted(records):
        if len(selected)>=cap:break
        selected.add(gi)
    observed=load(tmp_path,'denominator.json')
    assert [r['manifest']['global_index'] for r in observed['selected']]==sorted(selected)
    assert observed['manifest_rows']==observed['native_rows']==173
    assert {r['cell']:r['denominator'] for r in observed['coverage'] if r['denominator']}=={c:len(v) for c,v in bycell.items()}


@pytest.mark.parametrize('role',['manifest','rows','captures','groups'])
def test_native_explicit_keys_reject_across_rowgroup_even_unselected(tmp_path,role):
    d=payloads();d[role][7][N.KEYS[role]]=d[role][6][N.KEYS[role]]
    path,sha,_=admit(tmp_path,d=d,cap=1)
    with pytest.raises(ValueError,match='explicit'):M.run_admitted(path,sha)


def test_safe_resume_reuses_commits_and_matches_payload(tmp_path):
    path,sha,_=admit(tmp_path)
    first=M.run_admitted(path,sha,stop_after='canonical')
    before={s:(tmp_path/'result'/(s+'.json')).read_bytes() for s in ('denominator','canonical')}
    assert first['status']=='safe_checkpoint'
    with patch.object(N,'compute',wraps=N.compute) as compute:
        result=M.run_admitted(path,sha,resume=True)
    assert [c.args[0] for c in compute.call_args_list]==['captures','groups','summary']
    assert result['status']=='complete' and result['costs']['projected_passes']==dict(captures=1,groups=1)
    assert before=={s:(tmp_path/'result'/(s+'.json')).read_bytes() for s in before}
    with pytest.raises(ValueError,match='resume allowance'):M.run_admitted(path,sha,resume=True)


@pytest.mark.parametrize('mutation',['payload','pending','missing_commit'])
def test_resume_rejects_transaction_inconsistency(tmp_path,mutation):
    path,sha,_=admit(tmp_path);M.run_admitted(path,sha,stop_after='denominator')
    if mutation=='payload':
        p=tmp_path/'result/denominator.json';value=json.loads(p.read_text());value['manifest_rows']+=1;write_json(p,value)
    elif mutation=='pending':(tmp_path/'result/canonical.json.pending').write_text('{}')
    else:(tmp_path/'result/denominator.commit.json').unlink()
    with pytest.raises(ValueError,match='Checkpoint|pending|Uncommitted'):M.run_admitted(path,sha,resume=True)


def test_disabled_admission_stops_before_hash_or_body(tmp_path):
    path,_,plan=admit(tmp_path);a=M.disabled_admission(plan);b=write_json(path,a)
    with patch.object(N,'hash_file',side_effect=AssertionError('body hash')),patch.object(N,'compute',side_effect=AssertionError('body')):
        with pytest.raises(ValueError,match='admission'):M.run_admitted(path,b['sha256'])
    assert not (tmp_path/'result').exists()


@pytest.mark.parametrize('mutation',['approval','scope','image','feature','cap','limits','name','runtime','output_mount'])
def test_admission_capability_binding_rejects_mutations(tmp_path,mutation):
    path,_,_=admit(tmp_path);a=json.loads(path.read_text())
    if mutation=='approval':a['approved_by']=''
    elif mutation=='scope':a['scope']=a['plan']['scope']='actual_national_metadata'
    elif mutation=='image':a['raw_image_access_authorized']=True
    elif mutation=='feature':a['feature_access_authorized']=True
    elif mutation=='cap':a['cap']=4097
    elif mutation=='limits':a['acknowledged_limits']['attempts']=3
    elif mutation=='name':a['output_name']='../escape'
    elif mutation=='runtime':a['plan']['runtime']['pyarrow']='unbound'
    else:a['plan']['output_parent_mount']['mount_id']+=1
    b=write_json(path,a)
    with patch.object(N,'hash_file',side_effect=AssertionError('body hash')),patch.object(N,'compute',side_effect=AssertionError('body')):
        with pytest.raises(ValueError):M.run_admitted(path,b['sha256'])
    assert not (tmp_path/'result').exists()


def test_actual_scope_rejects_generated_marker_and_fixture_scope_requires_it(tmp_path):
    p=fixture(tmp_path/'input')
    with pytest.raises(ValueError,match='Generated markers'):M.parquet_header(p.parent/'manifest.parquet','manifest')
    p2=fixture(tmp_path/'unmarked',marker=False)
    with pytest.raises(ValueError,match='marker'):M.preflight_fixture(p2,tmp_path)


def test_exact_large_string_type_required(tmp_path):
    p=fixture(tmp_path/'input',schema_change=('manifest','image_uid',pa.string()))
    with pytest.raises(ValueError,match='types'):M.preflight_fixture(p,tmp_path)


@pytest.mark.parametrize('mutation',['c0_hash','c0_stat','inventory_chain','producer','split_identity'])
def test_authoritative_chain_rejects_drift(tmp_path,mutation):
    p=fixture(tmp_path/'input');root=p.parent
    if mutation.startswith('c0') or mutation=='split_identity':
        q=root/'c0.json';a=json.loads(q.read_text())
        if mutation=='c0_hash':a['source_bindings'][str(root/'rows.parquet')]['expected_sha256']='0'*64
        elif mutation=='c0_stat':a['source_bindings'][str(root/'rows.parquet')]['stat']['inode']+=1
        else:a['split_sha256']='0'*64
    else:
        q=root/'receipts/partitions.done.json';a=json.loads(q.read_text())
        if mutation=='inventory_chain':a['upstream']['inventory']='0'*64
        else:a['code']['identity']='0'*64
    write_json(q,a)
    with pytest.raises(ValueError):M.preflight_fixture(p,tmp_path)


def test_full_split_rehash_detects_consistently_wrong_receipt(tmp_path):
    path,sha,_=admit(tmp_path,split_override='0'*64)
    with patch.object(N,'compute',side_effect=AssertionError('row access before split check')):
        with pytest.raises(ValueError,match='split hash'):M.run_admitted(path,sha)
    assert load(tmp_path,'attempt_1_end.json')['status']=='failed_closed'


def test_post_admission_source_and_mount_drift_stops_before_read(tmp_path):
    path,sha,plan=admit(tmp_path)
    real=M._admission
    def drift(*a,**kw):
        result=real(*a,**kw)
        q=tmp_path/'input/rows.parquet';q.rename(q.with_suffix('.preserved'));q.write_bytes(b'replacement')
        return result
    with patch.object(M,'_admission',side_effect=drift),patch.object(N,'hash_file',side_effect=AssertionError('read replacement')):
        with pytest.raises(ValueError,match='drift'):M.run_admitted(path,sha)


def test_output_parent_replacement_rejected_before_output_create(tmp_path):
    path,sha,plan=admit(tmp_path)
    changed=deepcopy(plan);changed['output_parent_mount']['mount_id']+=1
    with pytest.raises(ValueError,match='before creation'):M.Output(tmp_path/'never_created',changed)
    assert not (tmp_path/'never_created').exists()


def test_forecast_exact_allocation_and_full_replay_accounting(tmp_path):
    _,_,plan=admit(tmp_path)
    c=plan['cost_forecast']
    assert c['full_metadata_hash_bytes_per_attempt']==sum((tmp_path/'input'/p).stat().st_size for p in FILES.values())
    assert c['concatenated_partition_hash_extra_bytes_per_attempt']==sum((tmp_path/'input'/FILES[k]).stat().st_size for k in ('views','captures'))
    assert c['maximum_stage_payload_bytes']+c['generation_commits_attempts_reserve_bytes']+c['one_pending_reserve_bytes']<=c['output_cap_bytes']
    assert c['two_attempt_io_allowance_bytes']==2*c['total_io_allowance_bytes_per_attempt']
    assert 'not instantaneous' in c['decode_caveat']


def test_process_death_before_full_hash_consumes_attempt(tmp_path):
    path,sha,_=admit(tmp_path)
    code="""import os,sys
from scripts.landscape_qualification.national import national_metadata_actual as M
M.verify_sources=lambda *a:os._exit(79)
M.run_admitted(sys.argv[1],sys.argv[2])
"""
    result=subprocess.run([sys.executable,'-c',code,str(path),sha],capture_output=True,timeout=30)
    assert result.returncode==79,result.stderr.decode()
    assert (tmp_path/'result/attempt_1.json').exists()
    assert not (tmp_path/'result/denominator.json').exists()
    assert M.run_admitted(path,sha,resume=True)['status']=='complete'
    with patch.object(M,'verify_sources',side_effect=AssertionError('third full hash')):
        with pytest.raises(ValueError,match='resume allowance'):M.run_admitted(path,sha,resume=True)


def test_projected_encoded_row_group_preflight_limit(tmp_path,monkeypatch):
    p=fixture(tmp_path/'input')
    monkeypatch.setattr(M,'PROJECTED_RG_LIMIT',1)
    with pytest.raises(ValueError,match='row group'):M.preflight_fixture(p,tmp_path)


@pytest.mark.parametrize('mutation',['empty','foreign','resumed','number','missing','end_claim','end_scope','same_body_replacement'])
def test_prior_attempt_corruption_refuses_before_full_hash(tmp_path,mutation):
    path,sha,_=admit(tmp_path);M.run_admitted(path,sha,stop_after='denominator')
    claim=tmp_path/'result/attempt_1.json';end=tmp_path/'result/attempt_1_end.json'
    if mutation=='missing':claim.unlink()
    elif mutation.startswith('end_'):
        v=json.loads(end.read_text())
        if mutation=='end_claim':v['claim']['sha256']='0'*64
        else:v['feature_access_authorized']=True
        write_json(end,v)
    else:
        v=json.loads(claim.read_text())
        if mutation=='empty':v={}
        elif mutation=='foreign':v['signature']='foreign'
        elif mutation=='resumed':v['resumed']=True
        elif mutation=='number':v['attempt']=2
        write_json(claim,v)
    with patch.object(M,'verify_sources',side_effect=AssertionError('unexpected full hash')):
        with pytest.raises(ValueError,match='Attempt'):M.run_admitted(path,sha,resume=True)
    assert not (tmp_path/'result/attempt_2.json').exists()


@pytest.mark.parametrize('slot',[1,2])
def test_deleted_claim_after_two_attempts_cannot_pay_for_third_hash(tmp_path,slot):
    path,sha,_=admit(tmp_path);M.run_admitted(path,sha,stop_after='denominator');M.run_admitted(path,sha,resume=True)
    (tmp_path/f'result/attempt_{slot}.json').unlink()
    with patch.object(M,'verify_sources',side_effect=AssertionError('third full hash')):
        with pytest.raises(ValueError,match='Attempt|Noncontiguous'):M.run_admitted(path,sha,resume=True)


@pytest.mark.parametrize('mutation',['binding','feature','version','cap','extra'])
def test_full_generation_payload_is_authoritative_before_full_hash(tmp_path,mutation):
    path,sha,_=admit(tmp_path);M.run_admitted(path,sha,stop_after='denominator')
    p=tmp_path/'result/generation.json';v=json.loads(p.read_text())
    if mutation=='binding':v['binding']['generation']='foreign'
    elif mutation=='feature':v['feature_access_authorized']=True
    elif mutation=='version':v['version']='foreign'
    elif mutation=='cap':v['cap']+=1
    else:v['extra']='unbound'
    write_json(p,v)
    with patch.object(M,'verify_sources',side_effect=AssertionError('unexpected full hash')):
        with pytest.raises(ValueError,match='Generation'):M.run_admitted(path,sha,resume=True)


def test_generation_without_durable_claim_requires_review(tmp_path):
    path,sha,_=admit(tmp_path);M.run_admitted(path,sha,stop_after='denominator')
    for p in (tmp_path/'result').iterdir():
        if p.name!='generation.json':p.unlink()
    with patch.object(M,'verify_sources',side_effect=AssertionError('unexpected full hash')):
        with pytest.raises(ValueError,match='durable attempt'):M.run_admitted(path,sha,resume=True)


@pytest.mark.parametrize('name',['generation.json','attempt_1.json'])
def test_inflight_generation_or_claim_drift_cannot_report_complete(tmp_path,name):
    path,sha,_=admit(tmp_path);original=N.compute;changed=False
    def changing(*args):
        nonlocal changed
        result=original(*args)
        if not changed:
            p=tmp_path/'result'/name;v=json.loads(p.read_text());v['feature_access_authorized']=True;write_json(p,v);changed=True
        return result
    with patch.object(N,'compute',side_effect=changing):
        with pytest.raises(ValueError,match='Generation changed|Attempt claim changed'):M.run_admitted(path,sha)
    assert load(tmp_path,'attempt_1_end.json')['status']=='failed_closed'


@pytest.mark.parametrize('mutation',[
    'scope','acquired','closed_integer','cost_negative','cost_nan','cost_infinity','cost_bool',
    'byte_fraction','rss_negative','pass_negative','pass_unknown','io_negative','io_unknown',
    'missing_cost','unknown_stage','nonprefix_stages','repeated_stage','complete_partial',
    'checkpoint_empty','checkpoint_full','extra_field','failed_without_error'])
def test_prior_end_report_domains_refuse_before_full_hash(tmp_path,mutation):
    path,sha,_=admit(tmp_path);M.run_admitted(path,sha,stop_after='denominator')
    p=tmp_path/'result/attempt_1_end.json';v=json.loads(p.read_text())
    if mutation=='scope':v['scope']='actual_national_metadata'
    elif mutation=='acquired':v['actual_metadata_acquired']=True
    elif mutation=='closed_integer':v['feature_access_authorized']=0
    elif mutation=='cost_negative':v['costs']['hash_bytes']=-1
    elif mutation=='cost_nan':v['costs']['wall_seconds']=float('nan')
    elif mutation=='cost_infinity':v['costs']['cpu_seconds']=float('inf')
    elif mutation=='cost_bool':v['costs']['wall_seconds']=False
    elif mutation=='byte_fraction':v['costs']['projected_compressed_bytes']=1.5
    elif mutation=='rss_negative':v['costs']['peak_rss_bytes']=-1
    elif mutation=='pass_negative':v['costs']['projected_passes']['rows']=-1
    elif mutation=='pass_unknown':v['costs']['projected_passes']['images']=1
    elif mutation=='io_negative':v['costs']['io_delta']['rchar']=-1
    elif mutation=='io_unknown':v['costs']['io_delta']['invented']=0
    elif mutation=='missing_cost':v['costs'].pop('cpu_seconds')
    elif mutation=='unknown_stage':v['completed_stages']=['nonexistent-stage']
    elif mutation=='nonprefix_stages':v['completed_stages']=['canonical']
    elif mutation=='repeated_stage':v['completed_stages']=['denominator','denominator']
    elif mutation=='complete_partial':v['status']='complete'
    elif mutation=='checkpoint_empty':v['completed_stages']=[]
    elif mutation=='checkpoint_full':v['completed_stages']=list(N.STAGES)
    elif mutation=='extra_field':v['extra']='unbound'
    else:v['status']='failed_closed'
    # Raw JSON intentionally permits NaN/Infinity to test corrupt external data.
    p.write_text(json.dumps(v))
    with patch.object(M,'verify_sources',side_effect=AssertionError('unexpected full hash')) as verify:
        with pytest.raises(ValueError,match='Attempt end'):M.run_admitted(path,sha,resume=True)
    assert verify.call_count==0 and not (tmp_path/'result/attempt_2.json').exists()


@pytest.mark.parametrize('phase',['before_hash','middle','closure'])
def test_failed_end_scope_and_valid_stage_prefix_resume(tmp_path,phase):
    path,sha,_=admit(tmp_path)
    original_compute=N.compute;original_hash=N.hash_file
    def compute(stage,*args):
        if phase=='middle' and stage=='captures':raise RuntimeError('generated middle failure')
        return original_compute(stage,*args)
    def hashing(p,*args):
        if phase=='closure' and Path(p)==path:raise RuntimeError('generated closure failure')
        return original_hash(p,*args)
    if phase=='before_hash':
        with patch.object(M,'verify_sources',side_effect=RuntimeError('generated pre-hash failure')):
            with pytest.raises(RuntimeError,match='generated'):M.run_admitted(path,sha)
    else:
        with patch.object(N,'compute',side_effect=compute),patch.object(N,'hash_file',side_effect=hashing):
            with pytest.raises(RuntimeError,match='generated'):M.run_admitted(path,sha)
    end=load(tmp_path,'attempt_1_end.json')
    assert end['status']=='failed_closed' and end['scope']=='generated_fixture'
    assert end['actual_metadata_acquired'] is False and end['feature_access_authorized'] is False
    expected=[] if phase=='before_hash' else list(N.STAGES[:2]) if phase=='middle' else list(N.STAGES)
    assert end['completed_stages']==expected
    before=(tmp_path/'result/attempt_1_end.json').read_bytes()
    result=M.run_admitted(path,sha,resume=True)
    assert result['status']=='complete' and result['attempt']==2
    assert (tmp_path/'result/attempt_1_end.json').read_bytes()==before
    with patch.object(M,'verify_sources',side_effect=AssertionError('third full hash')):
        with pytest.raises(ValueError,match='allowance exhausted'):M.run_admitted(path,sha,resume=True)
