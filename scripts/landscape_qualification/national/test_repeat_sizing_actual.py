"""Generated full-operation and adversarial checks; never actual data bodies."""
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
from unittest.mock import patch

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from scripts.landscape_qualification.national import repeat_sizing_actual as W
from scripts.landscape_qualification.national import test_repeat_sizing as T


@pytest.fixture(autouse=True)
def resource_fixture(monkeypatch):
    for name in W.THREAD_ENV:monkeypatch.setenv(name,'1')
    pa.set_cpu_count(1);pa.set_io_thread_count(1)
    monkeypatch.setattr(W.Budget,'resources',lambda self:None)
    monkeypatch.setattr(W,'available_memory',lambda:100<<30)


def fixture(tmp_path,value=None):
    f=deepcopy(T.fixture(8) if value is None else value)
    inputs=tmp_path/'inputs';inputs.mkdir();generation='generated:r2-sizing-operation'
    paths={name:inputs/(name+('.sqlite' if name=='c0' else '.parquet')) for name in W.R.SOURCE_ROLES}
    with sqlite3.connect(paths['c0']) as db:
        db.execute('CREATE TABLE generated_sizing_marker(marker TEXT)');db.execute('INSERT INTO generated_sizing_marker VALUES (?)',(generation,))
        db.execute('CREATE TABLE observations(global_index INTEGER PRIMARY KEY,image_uid TEXT,embedding_file TEXT,row_index_in_file INTEGER,sample_key TEXT,image_type TEXT,source TEXT)')
        db.execute('CREATE TABLE candidates(global_index INTEGER PRIMARY KEY,city TEXT)')
        db.execute('CREATE TABLE native_rows(global_index INTEGER PRIMARY KEY,capture_id INTEGER,canonical_row INTEGER)')
        db.execute('CREATE TABLE captures(capture_id INTEGER PRIMARY KEY,capture_key TEXT,group_id INTEGER,source_code INTEGER,sequence_id TEXT,capture_track INTEGER,date_resolution INTEGER,date_basis INTEGER)')
        for row in f['c0_city']:
            db.execute('INSERT INTO observations VALUES (?,?,?,?,?,?,?)',[row[k] for k in W.A.IDENTITY_FIELDS])
            db.execute('INSERT INTO candidates VALUES (?,?)',(row['global_index'],row['city']))
            db.execute('INSERT INTO native_rows VALUES (?,?,?)',[row[k] for k in ('global_index','capture_id','canonical_row')])
        for row in f['c0_captures']:db.execute('INSERT INTO captures VALUES (?,?,?,?,?,?,?,?)',[row[k] for k in W.R.CAPTURE_SHARED])
    for name in ('captures','rows','manifest'):
        schema=pa.schema([(c,pa.type_for_alias(W.TYPES[name][c])) for c in W.COLUMNS[name]],metadata={
            b'qualification_kind':b'generated_fixture',b'qualification_generation':generation.encode()})
        pq.write_table(pa.Table.from_pylist(f[name],schema=schema),paths[name],row_group_size=3)
    declaration=dict(version=W.FIXTURE_VERSION,scope='generated_only',generation=generation,
        sources={k:dict(file=p.name,sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for k,p in paths.items()},
        city_rows=len(f['c0_city']),selected_captures=len(f['c0_captures']))
    marker=inputs/'fixture.json';marker.write_bytes(W.encoded(declaration))
    plan=W.preflight_generated(marker,tmp_path);a=W.disabled_admission(plan,'out');a.update(approved=True,reviewer='generated test author')
    ap=tmp_path/'admission.json';ap.write_bytes(W.encoded(a))
    return f,paths,ap,hashlib.sha256(ap.read_bytes()).hexdigest()


def result(path):return json.loads((path/'out/result.json').read_text())

def run(tmp_path,**kwargs):
    f,paths,ap,sha=fixture(tmp_path);return f,paths,ap,sha,W.run_generated(ap,sha,**kwargs)


def equivalent(actual,expected):
    fields=('selected_city_rows','selected_captures','complete_selected_capture_exports','noncity_exports',
        'full_input_counts','missing_selected_capture_exports','missing_selected_manifest_rows','complete_identity_closure',
        'objects','storage','frozen_engine_compatibility','raw_values_persisted_in_report')
    assert {k:actual[k] for k in fields}=={k:expected[k] for k in fields}


def test_complete_five_pass_operation_matches_frozen_verifier_and_allocations(tmp_path):
    f,paths,ap,sha,report=run(tmp_path)
    assert report['status']=='complete' and report['costs']['projected_passes']=={'captures':1,'rows':2,'manifest':2}
    assert report['costs']['hash_bytes']==sum(p.stat().st_size for p in paths.values())
    actual=result(tmp_path);equivalent(actual,W.S.generated_verify(f))
    assert actual['exact_uid_uniqueness']['exact_full_byte_equality']
    assert sum(p.stat().st_size for p in (tmp_path/'out').iterdir())<16<<20
    assert set(p.name for p in (tmp_path/'out').iterdir())<=set(W.ROLE_BYTES)
    assert not actual['storage_fit_certified']
    text=json.dumps(actual)
    assert all(m['image_uid'] not in text for m in f['manifest'])
    assert 'unparsed generated date' not in text
    measured=actual['measured_packed_bytes']
    assert measured['capture_exports']==56*actual['complete_selected_capture_exports']+sum(
        len(r['view_slot'].encode()) for r in f['rows'] if r['capture_id'] in {c['capture_id'] for c in f['c0_captures']})


def test_census_resume_and_completed_replay_are_full_and_two_attempts_only(tmp_path):
    f,paths,ap,sha,report=run(tmp_path,stop_after='census')
    assert report['status']=='safe_checkpoint' and report['costs']['projected_passes']=={'captures':1,'rows':1}
    before=(tmp_path/'out/census.json').read_bytes();W.run_generated(ap,sha,resume=True)
    assert (tmp_path/'out/census.json').read_bytes()==before
    equivalent(result(tmp_path),W.S.generated_verify(f))
    with pytest.raises(ValueError,match='Two-attempt'):W.run_generated(ap,sha,resume=True)


def test_completed_result_replay_rehashes_and_recomputes_all_five_passes(tmp_path):
    f,paths,ap,sha,_=run(tmp_path);before=(tmp_path/'out/result.json').read_bytes()
    rep=W.run_generated(ap,sha,resume=True)
    assert rep['attempt']==2 and rep['costs']['projected_passes']=={'captures':1,'rows':2,'manifest':2}
    assert rep['costs']['hash_bytes']==sum(p.stat().st_size for p in paths.values())
    assert (tmp_path/'out/result.json').read_bytes()==before


@pytest.mark.parametrize('fault',['missing_capture','missing_export','missing_noncity_manifest','duplicate_export','duplicate_uid','canonical_view','canonical_role','source','provider','city_identity','capture_reference','unordered'])
def test_semantic_faults_fail_closed_and_do_not_publish_completion(tmp_path,fault):
    f=T.fixture(8)
    if fault=='missing_capture':f['captures'].pop(2)
    elif fault=='missing_export':f['rows'].pop(4)
    elif fault=='missing_noncity_manifest':f['manifest'].pop(4)
    elif fault=='duplicate_export':f['rows'].insert(5,deepcopy(f['rows'][4]))
    elif fault=='duplicate_uid':f['manifest'][4]['image_uid']=f['manifest'][3]['image_uid']
    elif fault=='canonical_view':f['rows'][4]['view_slot']='elsewhere'
    elif fault=='canonical_role':f['rows'][4]['row_role']=0
    elif fault=='source':f['manifest'][4]['source']='apple'
    elif fault=='provider':f['manifest'][4]['pano_id']='different'
    elif fault=='city_identity':f['c0_city'][0]['sample_key']='changed'
    elif fault=='capture_reference':f['c0_captures'][0]['capture_track']=3
    else:f['rows'][3],f['rows'][4]=f['rows'][4],f['rows'][3]
    _,_,ap,sha=fixture(tmp_path,f)
    with pytest.raises(ValueError):W.run_generated(ap,sha)
    assert not (tmp_path/'out/result.json').exists()
    assert (tmp_path/'out/attempt_1.json').exists()


def test_full_long_utf8_empty_null_and_noncity_extremes_match(tmp_path):
    f=T.fixture();f['manifest'][4]['capture_date']='雪'*9000
    f['c0_city'][0]['city']='007雪';f['captures'][0]['sequence_id']=f['c0_captures'][0]['sequence_id']=''
    _,_,ap,sha=fixture(tmp_path,f);W.run_generated(ap,sha)
    actual=result(tmp_path);equivalent(actual,W.S.generated_verify(f))
    assert actual['frozen_engine_compatibility']['over_4k_text_fields']['manifest_dates']['capture_date']==27000


def test_mixed_mapillary_and_uint64_provider_max_exact(tmp_path):
    f=T.fixture();cid=2;provider='18446744073709551615'
    for row in f['rows']:
        if row['capture_id']==cid:row['source_code']=6 if row['global_index']%2 else 7
    for row in f['manifest']:
        if 3<=row['global_index']<=5:
            code=6 if row['global_index']%2 else 7;row['source']=W.A.SOURCE_NAMES[code]
            row['pano_id']=None;row['mapillary_image_id']='000'+provider
            row['sample_key']='fill_'+provider+'_456_seq' if code==6 else provider
            row['image_type']='img1' if code==6 else 'img'
    f['captures'][2].update(source_code=6,capture_key='mapillary:'+provider,creator_id=(1<<63)-1)
    f['c0_captures'][1].update(source_code=6,capture_key='mapillary:'+provider)
    for city in f['c0_city']:
        m=f['manifest'][city['global_index']]
        city.update({k:m[k] for k in W.A.IDENTITY_FIELDS})
    _,_,ap,sha=fixture(tmp_path,f);W.run_generated(ap,sha);equivalent(result(tmp_path),W.S.generated_verify(f))


def test_digest_collision_does_not_merge_distinct_full_uids(tmp_path,monkeypatch):
    monkeypatch.setattr(W,'uid_digest',lambda data:b'x'*32)
    f,_,_,_,_=run(tmp_path);equivalent(result(tmp_path),W.S.generated_verify(f))
    assert result(tmp_path)['exact_uid_uniqueness']['digest_collision_comparisons']>0


def test_digest_collision_group_still_rejects_duplicate_uids(tmp_path,monkeypatch):
    monkeypatch.setattr(W,'uid_digest',lambda data:b'x'*32)
    f=T.fixture(8);f['manifest'][4]['image_uid']=f['manifest'][3]['image_uid']
    _,_,ap,sha=fixture(tmp_path,f)
    with pytest.raises(ValueError,match='Duplicate selected'):W.run_generated(ap,sha)


def test_memory_refusal_precedes_export_allocation_and_preserves_complete_census(tmp_path,monkeypatch):
    _,_,ap,sha=fixture(tmp_path);original=W.Budget.allocate;calls=[]
    def allocation(self,label,n,live,forecast=None):
        calls.append(label)
        if label=='capture_exports':raise ValueError('generated allocation refusal')
        return original(self,label,n,live,forecast)
    monkeypatch.setattr(W.Budget,'allocate',allocation)
    with patch.object(W.np,'empty',wraps=W.np.empty) as alloc:
        with pytest.raises(ValueError,match='allocation refusal'):W.run_generated(ap,sha)
    assert 'capture_exports' in calls and (tmp_path/'out/census.commit.json').exists()
    assert not (tmp_path/'out/result.json').exists()


def test_packed_allocation_guard_is_before_numpy_or_bytearray(tmp_path):
    budget=W.Budget(tmp_path)
    with patch.object(W.np,'empty',side_effect=AssertionError('should not allocate')):
        with pytest.raises(ValueError,match='refused before'):W.Packed('capture_exports',10**9,0,budget)


def test_uid_memory_forecast_refusal_precedes_second_manifest_pass(tmp_path,monkeypatch):
    _,_,ap,sha=fixture(tmp_path);original=W.S.memory_forecast
    def huge(*args,**kwargs):
        r=original(*args,**kwargs)
        if len(args)>6 and args[6] is not None and args[2]>0:r['complete_forecast_fits']=False
        return r
    monkeypatch.setattr(W.S,'memory_forecast',huge)
    with pytest.raises(ValueError,match='UID allocation'):W.run_generated(ap,sha)
    assert not (tmp_path/'out/result.json').exists()


def test_actual_admission_denied_before_any_body_reader(tmp_path):
    _,_,ap,sha=fixture(tmp_path)
    with patch.object(W,'Sources',side_effect=AssertionError('body opened')):
        with pytest.raises(ValueError,match='scope mismatch'):W.run_actual(ap,sha)
    value=json.loads(ap.read_text());value['approved']=False;ap.write_bytes(W.encoded(value));sha=hashlib.sha256(ap.read_bytes()).hexdigest()
    with patch.object(W,'Sources',side_effect=AssertionError('body opened')):
        with pytest.raises(ValueError,match='external'):W.run_generated(ap,sha)


def test_runtime_source_or_admission_drift_rejected_before_claim(tmp_path):
    _,paths,ap,sha=fixture(tmp_path);paths['rows'].write_bytes(paths['rows'].read_bytes()+b'changed')
    with pytest.raises((ValueError,pa.ArrowInvalid)):W.run_generated(ap,sha)
    assert not (tmp_path/'out').exists()


def test_full_hash_mismatch_consumes_attempt_before_source_verification(tmp_path):
    _,paths,ap,sha=fixture(tmp_path);a=json.loads(ap.read_text());marker=Path(a['plan']['fixture_manifest']);m=json.loads(marker.read_text())
    m['sources']['rows']['sha256']='0'*64;marker.write_bytes(W.encoded(m))
    a['plan']=W.preflight_generated(marker,tmp_path);ap.write_bytes(W.encoded(a));sha=hashlib.sha256(ap.read_bytes()).hexdigest()
    with pytest.raises(ValueError,match='full-file'):W.run_generated(ap,sha)
    assert (tmp_path/'out/attempt_1.json').exists()
    with pytest.raises(ValueError,match='full-file'):W.run_generated(ap,sha,resume=True)
    assert (tmp_path/'out/attempt_2.json').exists()
    with pytest.raises(ValueError,match='Two-attempt'):W.run_generated(ap,sha,resume=True)


def test_mutation_during_pass_closes_operation(tmp_path,monkeypatch):
    _,paths,ap,sha=fixture(tmp_path);original=W.Sources.stream
    def stream(self,name):
        for n,value in enumerate(original(self,name)):
            if name=='rows' and n==1:os.utime(paths['manifest'],None)
            yield value
    monkeypatch.setattr(W.Sources,'stream',stream)
    with pytest.raises(ValueError,match='Source/mount'):W.run_generated(ap,sha)
    assert not (tmp_path/'out/result.json').exists()


def test_sealed_c0_holds_snapshot_and_no_sidecars(tmp_path,monkeypatch):
    _,paths,ap,sha=fixture(tmp_path);original=W.Sources.verify;locked=[]
    def verify(self):
        db=sqlite3.connect(paths['c0'],timeout=.01)
        try:
            db.execute('BEGIN IMMEDIATE');db.execute("UPDATE candidates SET city='generated change'")
            with pytest.raises(sqlite3.OperationalError,match='locked'):db.commit()
            locked.append(True);db.rollback()
        finally:db.close()
        return original(self)
    monkeypatch.setattr(W.Sources,'verify',verify)
    # A cooperative attempted writer changes file ctime only if it actually writes;
    # its rollback sidecar disappears. Held read lock must block commit.
    W.run_generated(ap,sha);assert locked


def test_pending_publication_is_preserved_and_blocks_resume(tmp_path,monkeypatch):
    _,_,ap,sha=fixture(tmp_path);original=W.os.link
    def fail(source,target,*args,**kwargs):
        if target=='census.json':raise OSError('injected link failure')
        return original(source,target,*args,**kwargs)
    monkeypatch.setattr(W.os,'link',fail)
    with pytest.raises(OSError):W.run_generated(ap,sha)
    pending=tmp_path/'out/census.json.pending';before=pending.read_bytes()
    with pytest.raises(ValueError,match='Interrupted'):W.run_generated(ap,sha,resume=True)
    assert pending.read_bytes()==before and not (tmp_path/'out/attempt_2.json').exists()


def test_replaced_output_never_receives_failure_receipt(tmp_path,monkeypatch):
    _,_,ap,sha=fixture(tmp_path);original=W.Sources.verify
    def replace(self):
        (tmp_path/'out').rename(tmp_path/'saved');(tmp_path/'out').mkdir();return original(self)
    monkeypatch.setattr(W.Sources,'verify',replace)
    with pytest.raises(ValueError,match='Output path'):W.run_generated(ap,sha)
    assert not list((tmp_path/'out').iterdir())


def test_report_write_failure_does_not_suppress_original_error(tmp_path,monkeypatch):
    _,_,ap,sha=fixture(tmp_path);original=W.Output.write
    def write(self,name,value):
        if name=='failure.json':raise OSError('report failed')
        return original(self,name,value)
    monkeypatch.setattr(W.Output,'write',write);monkeypatch.setattr(W.Sources,'verify',lambda self:(_ for _ in ()).throw(RuntimeError('original failure')))
    with pytest.raises(RuntimeError,match='original failure'):W.run_generated(ap,sha)


def test_receipt_role_and_total_caps_and_hardlinks(tmp_path):
    _,_,ap,_=fixture(tmp_path);plan=json.loads(ap.read_text())['plan'];o=W.Output(tmp_path/'out',plan)
    try:
        with pytest.raises(ValueError,match='role allowance'):o.write('failure.json',{'huge':'x'*(65<<10)})
        o.write('generation.json',{})
        os.link(tmp_path/'out/generation.json',tmp_path/'alias')
        with pytest.raises(ValueError,match='Aliased'):o.check()
    finally:o.close()


def test_corrupted_census_commit_and_claim_fail_resume(tmp_path):
    _,_,ap,sha,_=run(tmp_path,stop_after='census')
    p=tmp_path/'out/census.json';v=json.loads(p.read_text());v['selected_city_rows']+=1;p.write_bytes(W.encoded(v))
    with pytest.raises(ValueError,match='replay or commit'):W.run_generated(ap,sha,resume=True)
    assert not (tmp_path/'out/result.json').exists()


def child_env():
    env=dict(os.environ);env.update({k:'1' for k in W.THREAD_ENV});return env


def child_code(ap,sha,extra):
    return "\n".join(["import os, pyarrow as pa", "from scripts.landscape_qualification.national import repeat_sizing_actual as W",
        "pa.set_cpu_count(1);pa.set_io_thread_count(1)","W.Budget.resources=lambda self:None", "W.available_memory=lambda:100<<30",extra,
        f"W.run_generated({str(ap)!r},{sha!r})"])


def test_real_process_death_before_full_hash_consumes_one_slot(tmp_path):
    _,_,ap,sha=fixture(tmp_path)
    code=child_code(ap,sha,'W.Sources.verify=lambda self:os._exit(83)')
    child=subprocess.run([sys.executable,'-c',code],env=child_env(),timeout=20,capture_output=True)
    assert child.returncode==83,child.stderr.decode()
    assert (tmp_path/'out/attempt_1.json').exists() and not (tmp_path/'out/census.json').exists()
    assert W.run_generated(ap,sha,resume=True)['attempt']==2
    with pytest.raises(ValueError,match='Two-attempt'):W.run_generated(ap,sha,resume=True)


def test_watchdog_terminates_even_when_reporting_fails(tmp_path):
    _,_,ap,sha=fixture(tmp_path)
    extra='''
import time
old=W.Budget.start_watchdog
def start(self,helper):
    def failed():raise OSError('injected guard failure')
    self.guard=failed
    old(self,helper)
W.Budget.start_watchdog=start
W.Sources.verify=lambda self:time.sleep(10)
original=W.Output.write
def write(self,name,value):
    if name=='failure.json':raise OSError('injected report failure')
    return original(self,name,value)
W.Output.write=write
'''
    child=subprocess.run([sys.executable,'-c',child_code(ap,sha,extra)],env=child_env(),timeout=15,capture_output=True)
    assert child.returncode==70,child.stderr.decode()


def test_true_resource_guards_are_finite_and_not_virtual_address_limits(tmp_path,monkeypatch):
    # Obtain the function from source in a child, outside autouse substitutions.
    code='''
from pathlib import Path
from unittest.mock import patch
from scripts.landscape_qualification.national import repeat_sizing_actual as W
b=W.Budget(Path('.'))
with patch.object(W,'available_memory',return_value=23<<30):
    try:b.resources()
    except ValueError as e:assert 'memory floor' in str(e)
    else:raise AssertionError('host floor bypassed')
b.started-=2401
try:b.resources()
except ValueError as e:assert 'Wall time' in str(e)
else:raise AssertionError('wall cap bypassed')
'''
    p=subprocess.run([sys.executable,'-c',code],env=child_env(),timeout=15,capture_output=True)
    assert p.returncode==0,p.stderr.decode()


def test_failure_sink_clone_owns_descriptor_after_caller_close(tmp_path):
    _,_,ap,_=fixture(tmp_path);plan=json.loads(ap.read_text())['plan'];owner=W.Output(tmp_path/'out',plan)
    sink=W.FailureSink(owner).clone();owner.close()
    other=tmp_path/'unrelated';other.mkdir();fd=os.open(other,os.O_RDONLY|os.O_DIRECTORY)
    try:
        sink.write_json('failure.json',{})
        assert (tmp_path/'out/failure.json').exists() and not list(other.iterdir())
    finally:sink.__exit__();os.close(fd)


@pytest.mark.parametrize('fault',['orphan_end','claim_gap','invalid_cost','wrong_claim','missing_result'])
def test_resume_ledger_domains_and_missing_completion_fail_before_new_hash(tmp_path,fault,monkeypatch):
    _,_,ap,sha,_=run(tmp_path)
    out=tmp_path/'out'
    if fault=='orphan_end':(out/'attempt_1.json').unlink()
    elif fault=='claim_gap':
        (out/'attempt_1.json').rename(out/'attempt_2.json');(out/'attempt_1_end.json').unlink()
    elif fault=='invalid_cost':
        p=out/'attempt_1_end.json';v=json.loads(p.read_text());v['costs']['hash_bytes']=-1;p.write_bytes(W.encoded(v))
    elif fault=='wrong_claim':
        p=out/'attempt_1.json';v=json.loads(p.read_text());v['attempt']=2;p.write_bytes(W.encoded(v))
    else:(out/'result.json').unlink()
    monkeypatch.setattr(W.Sources,'verify',lambda self:(_ for _ in ()).throw(AssertionError('hash must not run')))
    with pytest.raises(ValueError):W.run_generated(ap,sha,resume=True)


def test_file_mount_drift_is_detected_without_body_read(tmp_path,monkeypatch):
    _,_,ap,sha=fixture(tmp_path);original=W.Sources.verify
    def verify(self):
        original_mount=W.file_mount
        W.file_mount=lambda p:original_mount(p)+1
        try:self.check()
        finally:W.file_mount=original_mount
        return original(self)
    monkeypatch.setattr(W.Sources,'verify',verify)
    with pytest.raises(ValueError,match='file mount'):W.run_generated(ap,sha)


def test_guard_timeout_exits_even_if_guard_and_report_both_block(tmp_path):
    _,_,ap,sha=fixture(tmp_path)
    extra='''
import time
old=W.Budget.start_watchdog
def start(self,helper):
    self.guard=lambda:time.sleep(10)
    old(self,helper)
W.Budget.start_watchdog=start
W.Sources.verify=lambda self:time.sleep(10)
W.FailureSink.clone=lambda self:time.sleep(10)
'''
    child=subprocess.run([sys.executable,'-c',child_code(ap,sha,extra)],env=child_env(),timeout=10,capture_output=True)
    assert child.returncode==70,child.stderr.decode()


def test_process_death_between_link_and_unlink_preserves_pending_evidence(tmp_path):
    _,_,ap,sha=fixture(tmp_path)
    extra='''
original=W.os.link
def link(source,target,*args,**kwargs):
    value=original(source,target,*args,**kwargs)
    if target=='census.json':os._exit(84)
    return value
W.os.link=link
'''
    child=subprocess.run([sys.executable,'-c',child_code(ap,sha,extra)],env=child_env(),timeout=15,capture_output=True)
    assert child.returncode==84,child.stderr.decode()
    p=tmp_path/'out/census.json.pending';before=p.read_bytes();assert p.stat().st_nlink==2
    with pytest.raises(ValueError,match='Aliased|Interrupted'):W.run_generated(ap,sha,resume=True)
    assert p.read_bytes()==before and not (tmp_path/'out/attempt_2.json').exists()


def test_cleanup_resource_error_cannot_replace_original_failure(tmp_path,monkeypatch):
    _,_,ap,sha=fixture(tmp_path)
    def fail(self):
        self.budget.resources=lambda:(_ for _ in ()).throw(ValueError('later resource error'))
        raise RuntimeError('original measurement failure')
    monkeypatch.setattr(W.Sources,'verify',fail)
    with pytest.raises(RuntimeError,match='original measurement'):W.run_generated(ap,sha)
