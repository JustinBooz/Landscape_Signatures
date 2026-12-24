"""Generated actual-adapter qualification: no actual metadata bodies."""
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
from unittest.mock import patch
import pytest
from scripts.landscape_qualification.national import repeat_metadata_actual as W
from scripts.landscape_qualification.national import test_repeat_sizing_actual as ST


@pytest.fixture(autouse=True)
def fixture_resources(monkeypatch):
    for name in W.SA.THREAD_ENV:monkeypatch.setenv(name,'1')
    W.pa.set_cpu_count(1);W.pa.set_io_thread_count(1)
    monkeypatch.setattr(W.Budget,'resources',lambda self:None)
    monkeypatch.setattr(W.SA,'available_memory',lambda:100<<30)
    # Unit semantics are independent of other live jobs. Separate subprocess
    # measurements run original real memory/disk/time guards without this seam.
    monkeypatch.setattr(W.J.JoinAudit,'guard',lambda self:(self.check_mount(),self.check_database()))


def fixture(path,value=None,expected=None):
    f,paths,_,_=ST.fixture(path,value)
    expected=W.S.generated_verify(f if expected is None else expected)
    sizing=path/'generated_sizing.json';sizing.write_bytes(W.encoded(expected))
    plan=W.preflight_generated(path/'inputs/fixture.json',sizing,path)
    a=W.disabled_admission(plan,'attachment');a.update(approved=True,reviewer='generated unit qualification')
    ap=path/'attachment_admission.json';ap.write_bytes(W.encoded(a))
    return f,paths,ap,hashlib.sha256(ap.read_bytes()).hexdigest()


def run(path,**kwargs):
    f,paths,ap,sha=fixture(path)
    return f,paths,ap,sha,W.run_generated(ap,sha,**kwargs)


def summary(path):return json.loads((path/'attachment/summary.json').read_text())


def table_rows(path):
    with sqlite3.connect(path/'attachment/identity.sqlite') as db:
        db.row_factory=sqlite3.Row
        return {t:[dict(r) for r in db.execute('SELECT * FROM '+t+' ORDER BY '+W.S.PRIMARY[t])] for t in W.S.TABLES}


def assert_oracle(path,f):
    rows=table_rows(path);caps={c['capture_id'] for c in f['c0_captures']}
    exports=[r for r in f['rows'] if r['capture_id'] in caps];ids={r['global_index'] for r in exports}
    expected=dict(city_reference=f['c0_city'],capture_reference=f['c0_captures'],
        capture_metadata=[c for c in f['captures'] if c['capture_id'] in caps],capture_exports=exports,
        manifest_dates=[m for m in f['manifest'] if m['global_index'] in ids])
    assert rows==expected
    report=summary(path);assert report['complete_table_counts']=={t:len(v) for t,v in expected.items()}
    assert report['complete_selected_exports']==len(exports)
    text=json.dumps(report)
    assert all(m['image_uid'] not in text for m in f['manifest'])
    assert 'unparsed generated date' not in text
    assert not report['feature_access_authorized'] and not report['gate_B_complete']


def test_complete_worker_matches_independent_full_tables(tmp_path):
    f,paths,ap,sha,result=run(tmp_path);assert_oracle(tmp_path,f)
    assert result['status']=='complete'
    assert result['costs']['hash_bytes']==sum(p.stat().st_size for p in paths.values())
    assert result['costs']['projected_passes']==dict(captures=1,rows=1,manifest=1)
    assert result['costs']['engine']['checkpoint_integrity']['rows']==2*sum(len(v) for v in table_rows(tmp_path).values())
    assert result['costs']['database_full_hash_bytes']==(tmp_path/'attachment/identity.sqlite').stat().st_size
    assert all(x['measured_bytes']<=x['forecast_bytes'] for x in result['key_allocations'])
    assert sum(p.stat().st_size for p in (tmp_path/'attachment').iterdir())<3<<30


@pytest.mark.parametrize('stage',W.STAGES[:-1])
def test_safe_checkpoint_resume_has_complete_closure(tmp_path,stage):
    f,paths,ap,sha,result=run(tmp_path,stop_after=stage)
    assert result['status']=='safe_checkpoint' and not (tmp_path/'attachment/summary.json').exists()
    second=W.run_generated(ap,sha,resume=True);assert second['attempt']==2;assert_oracle(tmp_path,f)
    expected={role:1 for role,s in zip(('captures','rows','manifest'),W.STAGES[1:]) if W.STAGES.index(s)>W.STAGES.index(stage)}
    assert second['costs']['projected_passes']==expected
    with pytest.raises(ValueError,match='Two-attempt'):W.run_generated(ap,sha,resume=True)


def test_completed_replay_preserves_all_summary_and_database_bytes(tmp_path):
    f,paths,ap,sha,result=run(tmp_path)
    before={p.name:p.read_bytes() for p in (tmp_path/'attachment').iterdir()}
    second=W.run_generated(ap,sha,resume=True)
    assert second['costs']['projected_passes']=={} and second['inserted_rows']=={}
    assert second['costs']['hash_bytes']==sum(p.stat().st_size for p in paths.values())
    for name,data in before.items():assert (tmp_path/'attachment'/name).read_bytes()==data
    assert_oracle(tmp_path,f)


@pytest.mark.parametrize('fault',['missing_capture','missing_export','missing_noncity_manifest','duplicate_export','duplicate_uid',
    'canonical_view','canonical_role','source','provider','city_identity','capture_reference','unordered'])
def test_semantic_defects_preserve_failure_and_no_completion(tmp_path,fault):
    original=ST.T.fixture(8);f=deepcopy(original)
    if fault=='missing_capture':f['captures'].pop(2)
    elif fault=='missing_export':f['rows'].pop(4)
    elif fault=='missing_noncity_manifest':f['manifest'].pop(4)
    elif fault=='duplicate_export':f['rows'].insert(5,deepcopy(f['rows'][4]))
    elif fault=='duplicate_uid':f['manifest'][4]['image_uid']=f['manifest'][3]['image_uid']
    elif fault=='canonical_view':f['rows'][4]['view_slot']='other'
    elif fault=='canonical_role':f['rows'][4]['row_role']=0
    elif fault=='source':f['manifest'][4]['source']='apple'
    elif fault=='provider':f['manifest'][4]['pano_id']='999'
    elif fault=='city_identity':f['c0_city'][0]['sample_key']='changed'
    elif fault=='capture_reference':f['c0_captures'][0]['capture_track']=1
    elif fault=='unordered':f['rows'][4],f['rows'][5]=f['rows'][5],f['rows'][4]
    _,_,ap,sha=fixture(tmp_path,f,expected=original)
    with pytest.raises((ValueError,sqlite3.IntegrityError)):W.run_generated(ap,sha)
    assert not (tmp_path/'attachment/summary.json').exists()
    assert (tmp_path/'attachment/attempt_1.json').exists()


def test_mixed_mapillary_uint64_max_and_raw_date_text_preserved(tmp_path):
    f=ST.T.fixture(8);provider='18446744073709551615'
    for r in f['rows']:
        if r['capture_id']==2:r['source_code']=6 if r['global_index']%2 else 7
    for r in f['manifest']:
        if 3<=r['global_index']<=5:
            code=6 if r['global_index']%2 else 7;r['source']=W.A.SOURCE_NAMES[code]
            r.update(pano_id=None,mapillary_image_id='000'+provider,
                sample_key='fill_'+provider+'_456_seq' if code==6 else provider,image_type='img1' if code==6 else 'img',
                capture_date='  not-a-date 雪  ')
    f['captures'][2].update(source_code=6,capture_key='mapillary:'+provider,sequence_id='000雪')
    f['c0_captures'][1].update(source_code=6,capture_key='mapillary:'+provider,sequence_id='000雪')
    for c in f['c0_city']:c.update({k:f['manifest'][c['global_index']][k] for k in W.A.IDENTITY_FIELDS})
    _,_,ap,sha=fixture(tmp_path,f);W.run_generated(ap,sha);assert_oracle(tmp_path,f)


def test_replay_detects_tampered_table(tmp_path):
    _,_,ap,sha,_=run(tmp_path)
    with sqlite3.connect(tmp_path/'attachment/identity.sqlite') as db:db.execute("UPDATE manifest_dates SET capture_date='altered'")
    with pytest.raises(ValueError,match='checkpoint table content'):W.run_generated(ap,sha,resume=True)


def test_source_hash_mismatch_consumes_two_attempts_before_db_creation(tmp_path):
    _,_,ap,sha=fixture(tmp_path)
    a=json.loads(ap.read_text());marker=Path(a['plan']['fixture_manifest']);m=json.loads(marker.read_text())
    m['sources']['rows']['sha256']='0'*64;marker.write_bytes(W.encoded(m))
    a['plan']=W.preflight_generated(marker,a['plan']['generated_sizing_receipt'],tmp_path)
    ap.write_bytes(W.encoded(a));sha=hashlib.sha256(ap.read_bytes()).hexdigest()
    for i in range(2):
        with pytest.raises(ValueError,match='full-file'):W.run_generated(ap,sha,resume=bool(i))
        assert (tmp_path/f'attachment/attempt_{i+1}.json').exists()
    assert not (tmp_path/'attachment/identity.sqlite').exists()
    with pytest.raises(ValueError,match='Two-attempt'):W.run_generated(ap,sha,resume=True)


def test_actual_entry_cannot_admit_generated_or_disabled_plan(tmp_path):
    _,_,ap,sha=fixture(tmp_path)
    with patch.object(W.SA,'Sources',side_effect=AssertionError('body read')):
        with pytest.raises(ValueError,match='scope'):W.run_actual(ap,sha)
    a=json.loads(ap.read_text());a['approved']=False;ap.write_bytes(W.encoded(a));sha=hashlib.sha256(ap.read_bytes()).hexdigest()
    with patch.object(W.SA,'Sources',side_effect=AssertionError('body read')):
        with pytest.raises(ValueError,match='external'):W.run_generated(ap,sha)


def test_source_drift_before_claim_and_during_scan(tmp_path,monkeypatch):
    _,paths,ap,sha=fixture(tmp_path);original=W.SA.Sources.stream
    def stream(self,name):
        for n,row in enumerate(original(self,name)):
            if name=='rows' and n==1:os.utime(paths['manifest'],None)
            yield row
    monkeypatch.setattr(W.SA.Sources,'stream',stream)
    with pytest.raises(ValueError,match='changed'):W.run_generated(ap,sha)
    assert not (tmp_path/'attachment/summary.json').exists()


@pytest.mark.parametrize('mode',['wal','journal','marker'])
def test_source_seal_or_generated_marker_refused(tmp_path,mode):
    _,paths,ap,sha=fixture(tmp_path)
    if mode in ('wal','journal'):
        Path(str(paths['c0'])+'-'+mode).write_text('generated forbidden sidecar')
    else:
        with sqlite3.connect(paths['c0']) as db:db.execute("UPDATE generated_sizing_marker SET marker='wrong'")
    with pytest.raises(ValueError):W.run_generated(ap,sha)


def test_sealed_snapshot_prevents_c0_writer_commit(tmp_path,monkeypatch):
    _,paths,ap,sha=fixture(tmp_path);original=W.SA.Sources.verify;seen=[]
    def verify(self):
        with sqlite3.connect(paths['c0'],timeout=.01) as db:
            db.execute('BEGIN IMMEDIATE');db.execute("UPDATE candidates SET city='changed'")
            with pytest.raises(sqlite3.OperationalError,match='locked'):db.commit()
            db.rollback();seen.append(True)
        return original(self)
    monkeypatch.setattr(W.SA.Sources,'verify',verify)
    # A rolled-back blocked writer does not alter the frozen main-file bytes.
    W.run_generated(ap,sha)
    assert seen


@pytest.mark.parametrize('artifact',['unknown','hardlink','symlink','pending','orphan'])
def test_output_preservation_precedes_resume_hashes(tmp_path,artifact,monkeypatch):
    _,paths,ap,sha,_=run(tmp_path,stop_after=W.STAGES[0]);out=tmp_path/'attachment'
    if artifact=='unknown':(out/'unknown').write_text('preserve')
    elif artifact=='hardlink':os.link(out/'attempt_1.json',out/'attempt_2.json')
    elif artifact=='symlink':(out/'attempt_2.json').symlink_to(out/'attempt_1.json')
    elif artifact=='pending':(out/'summary.json.tmp').write_text('preserve')
    elif artifact=='orphan':(out/'attempt_2_end.json').write_text('{}')
    before={p.name:p.lstat() for p in out.iterdir()}
    monkeypatch.setattr(W.SA.Sources,'verify',lambda self:pytest.fail('must not hash'))
    with pytest.raises((ValueError,RuntimeError)):W.run_generated(ap,sha,resume=True)
    for name,s in before.items():assert (out/name).lstat()==s


def test_output_replacement_during_work_never_writes_replacement(tmp_path,monkeypatch):
    _,_,ap,sha=fixture(tmp_path);original=W.SA.Sources.verify
    def verify(self):
        original(self);out=tmp_path/'attachment';out.rename(tmp_path/'preserved_output');out.mkdir();(out/'sentinel').write_text('keep')
    monkeypatch.setattr(W.SA.Sources,'verify',verify)
    with pytest.raises(ValueError,match='Output path/mount'):W.run_generated(ap,sha)
    assert list((tmp_path/'attachment').iterdir())==[tmp_path/'attachment/sentinel']
    assert (tmp_path/'preserved_output/attempt_1.json').exists()


def test_memory_refusal_before_key_allocation(tmp_path,monkeypatch):
    _,_,ap,sha=fixture(tmp_path)
    monkeypatch.setattr(W.Budget,'allocate',lambda *args:(_ for _ in ()).throw(ValueError('generated key refusal')))
    with patch.object(W.J.Ledger,'keys',side_effect=AssertionError('allocated')):
        with pytest.raises(ValueError,match='key refusal'):W.run_generated(ap,sha)
    assert not (tmp_path/'attachment/summary.json').exists()


def test_final_write_failure_preserves_committed_db_and_retry(tmp_path,monkeypatch):
    f,_,ap,sha=fixture(tmp_path);original=W.Output.write
    def write(self,name,value):
        if name=='summary.json':raise OSError('generated final write failure')
        return original(self,name,value)
    with monkeypatch.context() as m:
        m.setattr(W.Output,'write',write)
        with pytest.raises(OSError,match='final write'):W.run_generated(ap,sha)
    assert (tmp_path/'attachment/identity.sqlite').exists()
    r=W.run_generated(ap,sha,resume=True);assert r['costs']['projected_passes']=={};assert_oracle(tmp_path,f)


def test_failure_reporting_failure_does_not_replace_original(tmp_path,monkeypatch):
    _,_,ap,sha=fixture(tmp_path);original=W.Output.write
    def write(self,name,value):
        if name.endswith('_failure.json'):raise OSError('failure sink broken')
        return original(self,name,value)
    monkeypatch.setattr(W.Output,'write',write)
    monkeypatch.setattr(W.SA.Sources,'verify',lambda self:(_ for _ in ()).throw(ValueError('original operation failure')))
    with pytest.raises(ValueError,match='original operation failure'):W.run_generated(ap,sha)


def test_strict_resource_formula_and_no_storage_certification(tmp_path):
    _,_,ap,_=fixture(tmp_path);plan=json.loads(ap.read_text())['plan'];c=plan['cost']
    assert c['forecast_with_1_30_seconds']==1.3*c['raw_seconds']
    assert c['total_charged_io_bytes']==sum(c['io_components_bytes'].values())
    assert c['two_attempt_charged_io_bytes']==2*c['total_charged_io_bytes']
    assert c['checkpoint_digest_row_visits']==2*sum(plan['sizing']['objects'][k]['rows'] for k in W.S.TABLES)
    assert sum(W.ROLES.values())+max(W.ROLES.values())<=32<<20
    assert not plan['storage_fit_certified']


def child(ap,sha,code='',resume=False,timeout=45):
    program='''import os, sys, time
from scripts.landscape_qualification.national import repeat_metadata_actual as W
W.pa.set_cpu_count(1); W.pa.set_io_thread_count(1)
'''+code+f'\nr=W.run_generated({str(ap)!r},{sha!r},resume={resume!r})\nprint(W.encoded(r).decode())\n'
    return subprocess.run([sys.executable,'-c',program],capture_output=True,text=True,timeout=timeout)


def test_actual_subprocess_transaction_death_and_recovery(tmp_path):
    f,_,ap,sha=fixture(tmp_path)
    code='''original=W.Ledger.put
def put(self,table,rows,columns):
    original(self,table,rows,columns)
    if table=='capture_exports': os._exit(79)
W.Ledger.put=put
'''
    first=child(ap,sha,code);assert first.returncode==79,first.stderr
    out=tmp_path/'attachment';assert (out/'attempt_1.json').exists() and not (out/'attempt_1_end.json').exists()
    assert not (out/'summary.json').exists()
    second=child(ap,sha,resume=True);assert second.returncode==0,second.stderr
    assert_oracle(tmp_path,f)
    r=json.loads(second.stdout);assert r['costs']['projected_passes']==dict(rows=1,manifest=1)
    assert not (out/'identity.sqlite-journal').exists()
    assert r['costs']['engine']['checkpoint_integrity']['rows']==2*sum(len(v) for v in table_rows(tmp_path).values())


@pytest.mark.parametrize('fault',['write_failure','blocked_report','replacement'])
def test_watchdog_terminates_despite_reporting_faults(tmp_path,fault):
    _,_,ap,sha=fixture(tmp_path)
    if fault=='write_failure':
        injection="W.FailureSink.write_json=lambda *args:(_ for _ in ()).throw(OSError('generated reporter failure'))"
    elif fault=='blocked_report':injection='W.FailureSink.write_json=lambda *args:time.sleep(60)'
    else:
        injection=f'''out=W.Path({str(tmp_path/'attachment')!r})
out.rename(W.Path({str(tmp_path/'preserved')!r}));out.mkdir();(out/'sentinel').write_text('keep')'''
    code='''def verify(self):
'''+''.join('    '+line+'\n' for line in injection.splitlines())+'''    self.budget.resources=lambda:(_ for _ in ()).throw(RuntimeError('generated watchdog resource refusal'))
    time.sleep(30)
W.SA.Sources.verify=verify
'''
    before=__import__('time').monotonic();r=child(ap,sha,code,timeout=8)
    assert r.returncode==70,r.stderr
    assert __import__('time').monotonic()-before<8
    if fault=='replacement':assert list((tmp_path/'attachment').iterdir())==[tmp_path/'attachment/sentinel']


def test_interrupted_publication_temp_preserved_and_resume_closed(tmp_path,monkeypatch):
    _,_,ap,sha=fixture(tmp_path);original=os.link
    def link(src,dst,*args,**kwargs):
        if dst=='summary.json':raise OSError('generated link failure')
        return original(src,dst,*args,**kwargs)
    with monkeypatch.context() as m:
        m.setattr(os,'link',link)
        with pytest.raises(OSError,match='link failure'):W.run_generated(ap,sha)
    pending=tmp_path/'attachment/summary.json.tmp';assert pending.exists();before=pending.read_bytes()
    with patch.object(W.SA,'Sources',side_effect=AssertionError('input opened')):
        with pytest.raises(ValueError,match='Interrupted'):W.run_generated(ap,sha,resume=True)
    assert pending.read_bytes()==before and not (tmp_path/'attachment/attempt_2.json').exists()


def test_receipt_failure_after_summary_commit_preserves_success_content(tmp_path,monkeypatch):
    f,_,ap,sha=fixture(tmp_path);original=W.Output.write
    def write(self,name,value):
        if name=='attempt_1_end.json':raise OSError('generated end failure')
        return original(self,name,value)
    with monkeypatch.context() as m:
        m.setattr(W.Output,'write',write)
        with pytest.raises(OSError,match='end failure'):W.run_generated(ap,sha)
    before=(tmp_path/'attachment/summary.json').read_bytes();W.run_generated(ap,sha,resume=True)
    assert (tmp_path/'attachment/summary.json').read_bytes()==before;assert_oracle(tmp_path,f)


def test_output_caps_cover_all_receipts_and_single_pending(tmp_path):
    _,_,ap,_=fixture(tmp_path);plan=json.loads(ap.read_text())['plan']
    owner=W.Output(tmp_path/'bounded_output',plan,False)
    try:
        # Sparse generated placeholder exercises logical file-size guards only.
        with (owner.path/'identity.sqlite').open('wb') as f:f.truncate(W.J.OUTPUT_CAP+1)
        with pytest.raises(ValueError,match='cap'):owner.check()
    finally:owner.close()


def test_existing_layout_extra_hash_cost_refuses_before_claim(tmp_path,monkeypatch):
    _,_,ap,sha,result=run(tmp_path,stop_after=W.STAGES[0]);out=tmp_path/'attachment'
    a=json.loads(ap.read_text());main_cap=a['plan']['sizing']['storage']['allowed_main_bytes']
    # Generated sparse growth is retained for this refusal; no body is opened.
    with (out/'identity.sqlite').open('r+b') as f:f.truncate(main_cap)
    # Generated small population has substantial forecast headroom, so use the
    # exact actual sensitivity arithmetic independently below and test the gate
    # with an otherwise identical near-cap generated plan.
    with patch.object(W,'replay_forecast',side_effect=ValueError('Existing-layout replay forecast exceeds')):
        with patch.object(W.SA,'Sources',side_effect=AssertionError('source opened')):
            with pytest.raises(ValueError,match='Existing-layout'):W.run_generated(ap,sha,resume=True)
    assert not (out/'attempt_2.json').exists()


def test_replay_forecast_charges_existing_main_without_body_reads(tmp_path):
    _,_,ap,_=fixture(tmp_path);plan=json.loads(ap.read_text())['plan']
    owner=W.Output(tmp_path/'replay_price',plan,False)
    try:
        forecast=plan['sizing']['storage']['main_forecast_bytes']
        with (owner.path/'identity.sqlite').open('wb') as f:f.truncate(forecast+(20<<20))
        r=W.replay_forecast(owner)
        assert r['extra_final_hash_bytes']==20<<20
        assert r['forecast_with_1_30_seconds']==plan['cost']['forecast_with_1_30_seconds']+1.3
        plan['cost']['forecast_with_1_30_seconds']=2399.9
        with pytest.raises(ValueError,match='Existing-layout'):W.replay_forecast(owner)
    finally:owner.close()


def test_watchdog_directory_scan_tolerates_only_normal_journal_unlink(tmp_path,monkeypatch):
    _,_,ap,_=fixture(tmp_path);plan=json.loads(ap.read_text())['plan'];owner=W.Output(tmp_path/'journal_race',plan,False)
    try:
        (owner.path/'identity.sqlite-journal').write_text('generated journal')
        original=os.stat
        def stat(name,*args,**kwargs):
            if name=='identity.sqlite-journal':raise FileNotFoundError('normal SQLite commit unlink')
            return original(name,*args,**kwargs)
        with monkeypatch.context() as m:
            m.setattr(os,'stat',stat);owner.check()
        (owner.path/'summary.json').write_text('{}')
        def receipt_stat(name,*args,**kwargs):
            if name=='summary.json':raise FileNotFoundError('missing immutable receipt')
            return original(name,*args,**kwargs)
        with monkeypatch.context() as m:
            m.setattr(os,'stat',receipt_stat)
            with pytest.raises(FileNotFoundError,match='immutable'):owner.check()
    finally:owner.close()


def test_watchdog_does_not_call_unsynchronized_original_directory_scan(tmp_path,monkeypatch):
    _,_,ap,sha=fixture(tmp_path);original=W.J.JoinAudit.guard;writer=__import__('threading').get_ident();seen=[]
    def guard(self):
        assert __import__('threading').get_ident()==writer
        seen.append(True);return original(self)
    monkeypatch.setattr(W.J.JoinAudit,'guard',guard)
    W.run_generated(ap,sha);assert seen


@pytest.mark.parametrize('victim',[
    'generation.json','attachment_generation.json','summary.json','summary.commit.json',
    'attempt_1.json','attempt_1_end.json'])
def test_pinned_publication_loss_never_returns_complete(tmp_path,monkeypatch,victim):
    """Exact F1 fault, extended to every fresh required immutable role."""
    _,paths,ap,sha=fixture(tmp_path);before={k:p.read_bytes() for k,p in paths.items()}
    original=W.Output.write;injected=[]
    monkeypatch.setattr(W.Budget,'start_watchdog',lambda *args:None)
    def write(self,name,value):
        if name=='attempt_1_end.json' and victim!=name:
            (self.path/victim).unlink();injected.append(True)
        result=original(self,name,value)
        if name=='attempt_1_end.json' and victim==name:
            (self.path/victim).unlink();injected.append(True)
        return result
    monkeypatch.setattr(W.Output,'write',write)
    with pytest.raises(ValueError,match='Pinned immutable receipt disappeared'):
        W.run_generated(ap,sha)
    assert injected and not (tmp_path/'attachment'/victim).exists()
    assert before=={k:p.read_bytes() for k,p in paths.items()}


def test_existing_pinned_failure_receipt_loss_on_resume_is_rejected(tmp_path,monkeypatch):
    _,_,ap,sha=fixture(tmp_path);original=W.Output.write
    def initial(self,name,value):
        if name=='summary.json':raise OSError('generated failure before summary')
        return original(self,name,value)
    with patch.object(W.Output,'write',initial):
        with pytest.raises(OSError):W.run_generated(ap,sha)
    assert (tmp_path/'attachment/attempt_1_failure.json').exists()
    monkeypatch.setattr(W.Budget,'start_watchdog',lambda *args:None)
    def resumed(self,name,value):
        if name=='attempt_2_end.json':(self.path/'attempt_1_failure.json').unlink()
        return original(self,name,value)
    monkeypatch.setattr(W.Output,'write',resumed)
    with pytest.raises(ValueError,match='Pinned immutable receipt disappeared'):
        W.run_generated(ap,sha,resume=True)
    assert not (tmp_path/'attachment/attempt_2_end.json').exists()


@pytest.mark.parametrize('status',['complete','safe_checkpoint'])
def test_final_readback_includes_every_receipt_and_end(tmp_path,monkeypatch,status):
    _,_,ap,sha=fixture(tmp_path);original=W.Output.final_readback;observed=[]
    def readback(self,required):
        value=original(self,required);observed.append(set(value));return value
    monkeypatch.setattr(W.Output,'final_readback',readback)
    result=W.run_generated(ap,sha,stop_after=W.STAGES[0] if status=='safe_checkpoint' else None)
    assert result['status']==status
    assert len(observed)==1 and 'attempt_1_end.json' in observed[0]
    assert observed[0]=={p.name for p in (tmp_path/'attachment').iterdir() if p.name in W.ROLES}


@pytest.mark.parametrize('when',['summary.json','summary.commit.json','attempt_1_end.json','after_end','after_readback'])
def test_same_inode_database_mutation_after_hash_never_completes(tmp_path,monkeypatch,when):
    """Exact F2 mutation at every publication/closure boundary; one DB hash."""
    _,paths,ap,sha=fixture(tmp_path);before={k:p.read_bytes() for k,p in paths.items()}
    original=W.Output.write;readback=W.Output.final_readback;injected=[];hash_bytes=[]
    hash_db=W.database_hash
    monkeypatch.setattr(W.Budget,'start_watchdog',lambda *args:None)
    def hashed(audit,budget):
        result=hash_db(audit,budget);hash_bytes.append(result['bytes']);return result
    def mutate(owner):
        path=owner.path/'identity.sqlite';prior=path.stat()
        with sqlite3.connect(path) as db:
            db.execute("UPDATE manifest_dates SET capture_date='generated-after-hash-change' WHERE global_index=(SELECT min(global_index) FROM manifest_dates)")
        assert path.stat().st_ino==prior.st_ino
        injected.append(True)
    def write(self,name,value):
        if name==when:mutate(self)
        result=original(self,name,value)
        if name=='attempt_1_end.json' and when=='after_end':mutate(self)
        return result
    def final(self,required):
        result=readback(self,required)
        if when=='after_readback':mutate(self)
        return result
    monkeypatch.setattr(W,'database_hash',hashed)
    monkeypatch.setattr(W.Output,'write',write)
    monkeypatch.setattr(W.Output,'final_readback',final)
    with pytest.raises(ValueError,match='Final database state changed'):
        W.run_generated(ap,sha)
    assert len(injected)==len(hash_bytes)==1
    assert before=={k:p.read_bytes() for k,p in paths.items()}
    # A failed return can leave immutable end content if the drift occurred
    # after its publication. Required current-state validation rejects it.
    if (tmp_path/'attachment/summary.json').exists():
        assert summary(tmp_path)['database']['sha256']!=hashlib.sha256((tmp_path/'attachment/identity.sqlite').read_bytes()).hexdigest()


def test_database_seal_descriptor_clone_is_owned_and_checks_ctime(tmp_path):
    _,_,ap,_=fixture(tmp_path);plan=json.loads(ap.read_text())['plan']
    owner=W.Output(tmp_path/'sealed_output',plan,False)
    path=owner.path/'identity.sqlite';path.write_bytes(b'generated immutable database')
    fd=os.open(path,os.O_RDONLY);bound=W.R._file_stamp(os.fstat(fd))
    try:
        owner.seal_database(fd,bound)
        sink=W.FailureSink(owner,1).clone()
        try:
            assert sink.owner.database_seal[0]!=owner.database_seal[0]
            assert os.fstat(sink.owner.database_seal[0]).st_ino==bound[1]
            # Restoring the old mtime cannot restore ctime after mutation.
            path.write_bytes(b'changed!! immutable database')
            os.utime(path,ns=(path.stat().st_atime_ns,bound[3]))
            with pytest.raises(ValueError,match='Final database state changed'):owner.check()
            with pytest.raises(ValueError,match='Final database state changed'):sink.owner.check()
        finally:sink.owner.close()
        assert os.fstat(owner.database_seal[0]).st_ino==bound[1]
    finally:os.close(fd);owner.close()


def test_closure_readback_is_priced_without_a_second_database_pass(tmp_path):
    _,_,ap,_=fixture(tmp_path);cost=json.loads(ap.read_text())['plan']['cost']
    assert cost['receipt_publication_readback_upper_bytes']==4*sum(W.ROLES.values())
    assert cost['receipt_publication_readback_upper_bytes']<=cost['small_receipt_write_readback_allowance_bytes']==32<<20
    assert cost['io_components_bytes']['final_database_hash']>0
    assert 'stat/fstat only' in cost['final_database_seal']
