"""Generated producer-shaped attachment tests; no actual source access."""
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import time
from unittest.mock import patch

import pytest
from scripts.landscape_qualification.national import repeat_acquisition_actual as X
from scripts.landscape_qualification.national import test_repeat_acquisition as T

ENV={**os.environ,**{k:'1' for k in X.THREADS},'CUDA_VISIBLE_DEVICES':''}


def fixture(root,groups=None):
    root=Path(root);root.mkdir(exist_ok=True);inputs=root/'inputs';inputs.mkdir()
    groups=groups if groups is not None else [T.fixture(['2020-01-01','1.1.2020'],capture_id=7),T.fixture(['2021-03'],source='flickr',start=200,capture_id=8)]
    path=inputs/'attachment.sqlite'
    with sqlite3.connect(path) as db:
        for table,columns in X.TABLES.items():
            pk='capture_id' if table=='capture_metadata' else 'global_index'
            db.execute('CREATE TABLE '+table+'('+','.join(k+(' TEXT' if k in X.TEXT else ' INTEGER')+(' PRIMARY KEY' if k==pk else '') for k in columns)+')')
        db.execute('CREATE INDEX capture_exports_capture ON capture_exports(capture_id)')
        db.execute('CREATE UNIQUE INDEX manifest_date_uid ON manifest_dates(image_uid)')
        db.execute('CREATE TABLE generated_acquisition_fixture(marker TEXT)')
        marker=dict(version=X.VERSION,scope='generated_only',fixture_id='generated-acquisition-tests')
        db.execute('INSERT INTO generated_acquisition_fixture VALUES(?)',(json.dumps(marker),))
        for cap,exports,manifests in groups:
            for table,rows in [('capture_metadata',[cap]),('capture_exports',exports),('manifest_dates',manifests)]:
                columns=X.TABLES[table]
                db.executemany('INSERT INTO '+table+' VALUES('+','.join('?' for _ in columns)+')',[tuple(r[k] for k in columns) for r in rows])
    counts={t:sum(1 if t=='capture_metadata' else len(g[1]) for g in groups) for t in X.TABLES}
    hist={}
    for _,_,m in groups:
        n=len({r['capture_date'] for r in m if r['capture_date'] is not None and r['capture_date'].strip(' ')})
        hist[str(n)]=hist.get(str(n),0)+1
    src=dict(path=str(path),bytes=path.stat().st_size,sha256=hashlib.sha256(path.read_bytes()).hexdigest(),state=X.stamp(path.stat()),parent_identity=X.directory(inputs))
    f=root/'fixture.json';f.write_bytes(X.encoded(dict(version=X.VERSION,scope='generated_only',fixture_id=marker['fixture_id'],source=src,counts=counts,raw_histogram=hist)))
    return f


def rebind(f):
    v=json.loads(f.read_text());p=Path(v['source']['path']);v['source'].update(bytes=p.stat().st_size,sha256=hashlib.sha256(p.read_bytes()).hexdigest(),state=X.stamp(p.stat()));f.write_bytes(X.encoded(v))


def approve(f):
    a=X.proposal_generated(f,f.parent);a.update(approved=True,reviewer='generated-fixture-test')
    p=f.parent/'admission.json';p.write_bytes(X.encoded(a));return p,hashlib.sha256(p.read_bytes()).hexdigest(),a


def cli(path,sha,extra=None,timeout=30):
    cmd=[sys.executable,'-m','scripts.landscape_qualification.national.repeat_acquisition_actual','--admission',str(path),'--sha256',sha]
    return subprocess.run(cmd+(extra or []),env=ENV,stdout=subprocess.PIPE,stderr=subprocess.PIPE,timeout=timeout)


def direct_compute(f):
    plan=X.proposal_generated(f,f.parent)['plan'];out=X.Output(plan,True);src=X.Source(plan,True)
    try:return X.compute(src,out,plan)
    finally:src.close();out.close()


def test_default_actual_closed_before_access():
    with patch.object(X,'small',side_effect=AssertionError('unexpected read')):
        with pytest.raises(ValueError,match='admission'):X.run_actual()


def test_disabled_admission_and_wrong_scope_before_database(tmp_path):
    f=fixture(tmp_path);a=X.proposal_generated(f,tmp_path);p=tmp_path/'admission.json';p.write_bytes(X.encoded(a));h=hashlib.sha256(p.read_bytes()).hexdigest()
    with patch.object(X,'Source',side_effect=AssertionError('source opened')):
        with pytest.raises(ValueError,match='admission'):X.supervise(p,h)
    p,h,a=approve(f)
    with pytest.raises(ValueError,match='scope'):X.admission(p,h,True)
    assert not (tmp_path/'operation').exists()


def test_complete_supervised_query_oracle_and_no_retry(tmp_path):
    f=fixture(tmp_path);p,h,a=approve(f);r=cli(p,h);assert r.returncode==0,r.stderr
    o=tmp_path/'operation';s=json.loads((o/'summary.json').read_text());e=json.loads((o/'attempt_1_end.json').read_text())
    assert s['aggregate']['captures']==2 and s['aggregate']['exports']==3 and s['aggregate']['multiple_raw_spellings']==1
    assert s['aggregate']['multiple_variant_classes']=={'equivalent_recorded_intervals':1}
    assert s['aggregate']['capture_first_provider']=={'flickr':1,'mapillary_expansion':1}
    assert s['aggregate']['export_provider']=={'flickr':1,'mapillary_expansion':2}
    assert s['ordered_projection_queries']==1 and sum(x['bytes'] for x in s['full_hashes'])==2*a['plan']['source']['bytes']
    assert e['summary']['sha256']==hashlib.sha256((o/'summary.json').read_bytes()).hexdigest()
    assert not s['independent_visits_qualified'] and not s['feature_access_authorized']
    assert not any(x in (o/'summary.json').read_text() for x in ('generated_100','18446744073709551615'))
    assert cli(p,h).returncode!=0


def test_all_variant_categories_and_465_denominator(tmp_path):
    variants=[(['2020-01-01','1.1.2020'],'equivalent_recorded_intervals'),(['2020-01-01T00:00:00.1Z','2020-01-01T00:00:00.10Z'],'same_value_different_precision'),(['2020','2020-02'],'common_interval_only'),(['2020','2021'],'no_common_recorded_interval'),(['2020-01-01T00:00:00Z','2020-01-01'],'incomparable_time_coordinates'),(['unknown','2020'],'unresolved_evidence_present')]
    groups=[T.fixture(variants[i%6][0]+([variants[i%6][0][0]+' '] if i>=461 else []),start=1000+i*4,capture_id=i+1) for i in range(465)]
    f=fixture(tmp_path,groups);s=direct_compute(f);assert s['aggregate']['multiple_raw_spellings']==465
    assert s['aggregate']['raw_histogram']=={'2':461,'3':4}
    assert sum(s['aggregate']['multiple_variant_classes'].values())==465
    expected={}
    for g in groups:
        c=X.A.audit_capture(*g)['variant_class'];expected[c]=expected.get(c,0)+1
    assert s['aggregate']['multiple_variant_classes']==expected


@pytest.mark.parametrize('change,match',[
    ("UPDATE capture_metadata SET n_rows=n_rows+1 WHERE capture_id=7",'completeness'),
    ("UPDATE capture_metadata SET census_matched=2 WHERE capture_id=7",'boolean'),
    ("UPDATE capture_metadata SET year=2019 WHERE capture_id=7",'calendar'),
    ("UPDATE capture_metadata SET sequence_id='0001' WHERE capture_id=7",'unmatched'),
    ("UPDATE capture_exports SET canonical_row=999 WHERE global_index=100",'canonical'),
    ("UPDATE capture_exports SET source_code=0 WHERE global_index=100",'provider'),
    ("UPDATE manifest_dates SET capture_date='x'||printf('%0154d',1) WHERE global_index=100",'width'),
    ("DELETE FROM manifest_dates WHERE global_index=100",'denominator'),
    ("UPDATE manifest_dates SET capture_date='2020-01-01' WHERE global_index=101",'census closure'),
    ("DROP INDEX capture_exports_capture",'index'),
])
def test_generated_adversarial_closure(tmp_path,change,match):
    f=fixture(tmp_path);v=json.loads(f.read_text())
    with sqlite3.connect(v['source']['path']) as db:db.execute(change)
    rebind(f)
    with pytest.raises((ValueError,sqlite3.DatabaseError),match=match):direct_compute(f)


def test_nulls_coarse_and_uint64_provider_are_preserved(tmp_path):
    groups=[T.fixture([None,'','\t','2024-02'],start=100,capture_id=2**53+1)]
    f=fixture(tmp_path,groups);s=direct_compute(f)
    assert s['aggregate']['exports']==4 and s['aggregate']['date_status']['missing:null_or_whitespace']==3
    assert s['aggregate']['recorded_precision']['month']==1


def test_mixed_mapillary_sources_not_collapsed(tmp_path):
    c,e,m=T.fixture(['2020','2020'],source='mapillary_expansion')
    e[1]['source_code']=6;m[1].update(source='mapillary_sequence',sample_key='unified_18446744073709551615_15_seq',image_type='img1',pano_id='18446744073709551615_15')
    # Both exports represent the same frame slot; provider key remains exact.
    f=fixture(tmp_path,[(c,e,m)]);s=direct_compute(f)
    assert s['aggregate']['export_provider']=={'mapillary_expansion':1,'mapillary_sequence':1}
    assert s['aggregate']['capture_first_provider']=={'mapillary_expansion':1}


def test_census_comparison_remains_separate(tmp_path):
    f=fixture(tmp_path,[T.fixture(['2020-09-13T12:26:40.000Z','2021-01-01'],census=1600000000000)])
    s=direct_compute(f)['aggregate'];assert s['capture_census_status']=={'matched_plausible':1}
    assert s['census_comparison']=={'UTC_equivalent_interval':1,'incomparable_time_coordinates':1}


def test_missing_embedded_generated_marker_refuses(tmp_path):
    f=fixture(tmp_path);v=json.loads(f.read_text())
    with sqlite3.connect(v['source']['path']) as db:db.execute('DELETE FROM generated_acquisition_fixture')
    rebind(f)
    with pytest.raises(ValueError,match='marker'):direct_compute(f)


def test_preallocation_refusal_before_batch_validator(tmp_path):
    f=fixture(tmp_path)
    with patch.dict(X.LIMITS,sampled_process_tree_rss_bytes=512<<20),patch.object(X.A,'audit_batch',side_effect=AssertionError('allocated semantic batch')):
        with pytest.raises(ValueError,match='Preallocation'):direct_compute(f)


def test_full_int16_capture_batches_without_truncation(tmp_path):
    f=fixture(tmp_path,[T.fixture(['2020']*32767)])
    s=direct_compute(f);assert s['aggregate']['exports']==32767 and s['peak_batch_records']==65534


def test_source_mutation_between_hashes(tmp_path):
    f=fixture(tmp_path);plan=X.proposal_generated(f,tmp_path)['plan'];o=X.Output(plan,True);src=X.Source(plan,True)
    try:
        with open(src.path,'r+b') as file:file.seek(-1,2);b=file.read(1);file.seek(-1,2);file.write(bytes([b[0]^1]))
        with pytest.raises(ValueError,match='state'):src.check()
    finally:src.close();o.close()


@pytest.mark.parametrize('role',['generation.json','attempt_1.json','summary.json','worker_end.json'])
def test_pinned_receipt_deletion_refuses(tmp_path,role):
    f=fixture(tmp_path);plan=X.proposal_generated(f,tmp_path)['plan'];o=X.Output(plan,True)
    try:
        o.write(role,{'ok':True});(o.path/role).unlink()
        with pytest.raises(ValueError,match='disappeared'):o.check()
    finally:o.close()


def test_source_sidecar_and_write_lock_refused(tmp_path):
    f=fixture(tmp_path);plan=X.proposal_generated(f,tmp_path)['plan'];p=Path(plan['source']['path']);p.with_name(p.name+'-wal').touch()
    with pytest.raises(ValueError,match='sidecar'):X.Source(plan,True)


def test_output_replacement_never_writes_replacement(tmp_path):
    f=fixture(tmp_path);plan=X.proposal_generated(f,tmp_path)['plan'];o=X.Output(plan,True)
    try:
        o.path.rename(tmp_path/'moved');o.path.mkdir()
        with pytest.raises(ValueError,match='mount/path'):o.write('summary.json',{'ok':True})
        assert list(o.path.iterdir())==[]
    finally:o.close()


def test_hardlink_and_interrupted_tmp_refuse(tmp_path):
    f=fixture(tmp_path);plan=X.proposal_generated(f,tmp_path)['plan'];o=X.Output(plan,True)
    try:
        (o.path/'summary.json.tmp').write_text('{}')
        with pytest.raises(ValueError,match='interrupted'):o.write('failure.json',{})
        os.link(o.path/'summary.json.tmp',o.path/'failure.json.tmp')
        with pytest.raises(ValueError,match='unsafe'):o.check()
    finally:o.close()


def test_process_death_consumes_attempt_without_retry(tmp_path):
    f=fixture(tmp_path);p,h,_=approve(f)
    code="from scripts.landscape_qualification.national import repeat_acquisition_actual as X; import os; X.Source=lambda *a,**k:os._exit(77); X.supervise(%r,%r)"%(str(p),h)
    proc=subprocess.run([sys.executable,'-c',code],env=ENV,timeout=20)
    assert proc.returncode==77 and (tmp_path/'operation/attempt_1.json').exists()
    assert not (tmp_path/'operation/summary.json').exists() and cli(p,h).returncode!=0


def test_deadline_terminates_even_without_report_directory():
    code="from scripts.landscape_qualification.national import repeat_acquisition_actual as X; import threading,time; threading.Thread(target=X.deadline_watch,args=(threading.Event(),{},.1),daemon=True).start();time.sleep(10)"
    t=time.monotonic();p=subprocess.run([sys.executable,'-c',code],env=ENV,timeout=10)
    assert p.returncode==70 and time.monotonic()-t<5


def test_failure_reporting_exception_cannot_mask_original(tmp_path):
    f=fixture(tmp_path);p,h,_=approve(f)
    # The frozen helper handles reporting errors independently of the source error.
    with patch.dict(os.environ,ENV),patch.object(X,'Source',side_effect=RuntimeError('original')):
        real=X.Output.write
        def fail(self,name,value):
            if name=='failure.json':raise OSError('report failed')
            return real(self,name,value)
        with patch.object(X.Output,'write',fail):
            with pytest.raises(RuntimeError,match='original'):X.supervise(p,h)


def test_query_plan_change_refuses(tmp_path):
    f=fixture(tmp_path)
    with patch.object(X,'QUERY_PLAN',['bad plan']):
        with pytest.raises(ValueError,match='query plan'):direct_compute(f)


@pytest.mark.parametrize('action',['summary_delete','generation_delete','end_delete','db_mutation'])
def test_final_publication_drift_refuses(tmp_path,action):
    f=fixture(tmp_path);p,h,a=approve(f);real=X.Output.write;fired=[]
    def injected(self,n,value):
        if n=='attempt_1_end.json':
            fired.append(True)
            if action=='summary_delete':(self.path/'summary.json').unlink()
            elif action=='generation_delete':(self.path/'generation.json').unlink()
            elif action=='db_mutation':
                # Deliberately bypass SQLite's read lock in a generated file;
                # the full source state seal must still catch it.
                source=Path(a['plan']['source']['path'])
                with source.open('r+b') as stream:stream.seek(-1,2);v=stream.read(1);stream.seek(-1,2);stream.write(bytes([v[0]^1]))
        result=real(self,n,value)
        if n=='attempt_1_end.json' and action=='end_delete':(self.path/n).unlink()
        return result
    with patch.dict(os.environ,ENV),patch.object(X.Output,'write',injected):
        with pytest.raises(ValueError) as caught:X.supervise(p,h)
    assert fired,'Must reach final publication: '+str(caught.value)


def test_held_source_snapshot_blocks_cooperating_sql_writer(tmp_path):
    f=fixture(tmp_path);plan=X.proposal_generated(f,tmp_path)['plan'];src=X.Source(plan,True)
    try:
        writer=sqlite3.connect(src.path,timeout=.02)
        try:
            writer.execute('UPDATE capture_metadata SET year=2019')
            with pytest.raises(sqlite3.OperationalError,match='locked'):writer.commit()
        finally:writer.rollback();writer.close()
        src.check()
    finally:src.close()


def test_external_supervisor_deadline_covers_blocked_source_open(tmp_path):
    f=fixture(tmp_path);p,h,_=approve(f)
    code="""from scripts.landscape_qualification.national import repeat_acquisition_actual as X
import time
original=X.deadline_watch
X.deadline_watch=lambda stop,context,seconds:original(stop,context,.2)
X.Source=lambda *args,**kwargs:time.sleep(20)
X.supervise(%r,%r)
"""%(str(p),h)
    t=time.monotonic();proc=subprocess.run([sys.executable,'-c',code],env=ENV,timeout=10)
    assert proc.returncode==70 and time.monotonic()-t<5
    assert (tmp_path/'operation/attempt_1.json').exists()


def test_resource_guard_refuses_sampled_overrun(tmp_path):
    f=fixture(tmp_path);plan=X.proposal_generated(f,tmp_path)['plan'];o=X.Output(plan,True)
    try:
        for replacement in (dict(cpu_seconds=451,rss_bytes=1,io={'rchar':1}),dict(cpu_seconds=1,rss_bytes=(2<<30)+1,io={'rchar':1}),dict(cpu_seconds=1,rss_bytes=1,io={'rchar':(8<<30)+1})):
            with patch.object(X,'resources',return_value=replacement):
                with pytest.raises(ValueError,match='resource'):X.local_guard(o)
    finally:o.close()


def test_required_final_artifact_readback_and_temporary_role_cap(tmp_path):
    f=fixture(tmp_path);plan=X.proposal_generated(f,tmp_path)['plan'];o=X.Output(plan,True)
    try:
        with pytest.raises(ValueError,match='Required'):o.final({'summary.json'})
        with pytest.raises(ValueError,match='size bound'):o.write('failure.json',{'x':'x'*(64<<10)})
        assert not (o.path/'failure.json.tmp').exists()
    finally:o.close()


def test_runtime_binds_single_arrow_pools():
    r=X.runtime()
    assert r['arrow_cpu_threads']==r['arrow_io_threads']==1
