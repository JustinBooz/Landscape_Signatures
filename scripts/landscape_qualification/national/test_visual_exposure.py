"""Generated only: exposure semantics, exact identity domains and finite ownership."""
import copy
import hashlib
import json
import os
from pathlib import Path
import sqlite3
from unittest import mock
import pyarrow.parquet as pq
import pytest
from scripts.landscape_qualification.national import visual_exposure as V


def row(gi=1,track=0,role=0,own=True,canonical=True,capture=True,n=8,city='biel'):
    target=gi if role==0 else gi+1000
    native=dict(global_index=gi,capture_id=gi+100,canonical_row=target,row_role=role,source_code=0,view_slot='face0',
                support_status=0 if own else 1,usable_bits=f'{(1<<n)-1:016x}' if own else '0000000000000000',
                n_usable=n if own else 0,retained_bits=f'{(1<<n)-1:016x}' if own else '0000000000000000')
    canon=dict(native,global_index=target,canonical_row=target,row_role=0,support_status=0 if canonical else 1,
               usable_bits=f'{(1<<n)-1:016x}' if canonical else '0000000000000000',n_usable=n if canonical else 0,
               retained_bits=f'{(1<<n)-1:016x}' if canonical else '0000000000000000')
    cap=dict(capture_id=gi+100,group_id=gi+200,capture_track=track,capture_supported=int(capture),development_only=0,identity_stratum=0)
    def view(v,present):
        return dict(global_index=v['global_index'],capture_id=v['capture_id'],group_id=cap['group_id'],capture_track=track,
                    usable_bits=v['usable_bits'],n_usable=v['n_usable'],development_only=0) if present else {f:None for f in V.FIELDS['vr']}
    parts=dict(o=dict(global_index=gi,image_uid=f'uid-{gi}',source='google'),p=dict(global_index=gi,image_uid=f'uid-{gi}',city=city,source='google'),
               r=native,k=canon,c=cap,g=dict(group_id=gi+200,capture_track=track,development_only=0),vr=view(native,own and role==0),vk=view(canon,canonical))
    return {a+'__'+k:v for a,values in parts.items() for k,v in values.items()}


CASES=[
 ('fit_canonical',dict(),('exposed','not_applicable','exposed_national_support_flag',False,'not_direct_selection_view')),
 ('fit_duplicate_canonical_outside_city',dict(role=1,own=False),('not_this_direct_fit_selector','exposed','exposed_national_support_flag',False,'not_direct_selection_view')),
 ('fit_unsupported_city_view_supported_capture_elsewhere',dict(own=False,canonical=False),('not_this_direct_fit_selector','not_applicable','exposed_national_support_flag',False,'not_direct_selection_view')),
 ('fit_unsupported_capture',dict(own=False,canonical=False,capture=False),('not_this_direct_fit_selector','not_applicable','no_supported_view_in_this_bound_capture',False,'not_direct_selection_view')),
 ('selection_one_cell_T_without_S_task',dict(track=1,n=1),('not_this_direct_fit_selector','not_applicable','excluded_from_fit_by_track',True,'ineligible_fewer_than_two_cells')),
 ('selection_eight_cells_recorded_S_unknown',dict(track=1),('not_this_direct_fit_selector','not_applicable','excluded_from_fit_by_track',True,'eligible')),
 ('selection_duplicate',dict(track=1,role=1,own=False),('not_this_direct_fit_selector','not_this_canonical_fit_selector','excluded_from_fit_by_track',False,'not_direct_selection_view')),
 ('calibration_supported',dict(track=2),('not_this_direct_fit_selector','not_applicable','excluded_from_fit_by_track',False,'not_direct_selection_view')),
 ('test_supported_reserved',dict(track=3),('not_this_direct_fit_selector','not_applicable','excluded_from_fit_by_track',False,'not_direct_selection_view')),
]


@pytest.mark.parametrize('name,kw,expected',CASES)
def test_generated_design_examples(name,kw,expected):
    v=V.project(row(**kw));keys=('fit_direct','fit_canonical_equivalent','fit_same_capture','selection_T_input_exposed_direct','selection_S_rule_eligible_direct')
    assert tuple(v[k] for k in keys)==expected
    assert v['selection_T_canonical_equivalent']==(name=='selection_duplicate')
    assert v['selection_T_same_capture']==(kw.get('track')==1)
    assert V.CLOSED['selection_S_recorded_task']=='unknown_not_projected'


def test_tenth_example_invalid_canonical_rejects():
    r=row();r['k__capture_id']+=1
    with pytest.raises(ValueError,match='canonical capture/view'):V.project(r)


@pytest.mark.parametrize('key,value',[
 ('r__row_role',-1),('r__source_code',-1),('r__support_status',-1),('r__n_usable',None),('r__n_usable',-1),
 ('c__capture_track',-1),('c__capture_track',4),('c__capture_supported',None),('c__capture_supported',2),('c__capture_supported',True),
 ('c__development_only',-1),('g__development_only',None),('g__group_id',True),('c__identity_stratum',4),('vr__capture_id',None),
 ('vr__n_usable',0),('vk__global_index',None),('k__canonical_row',17),('k__view_slot','other'),('r__view_slot',''),
 ('p__image_uid','foreign'),('p__city','other'),('p__global_index',8),('o__global_index',True),
 ('r__usable_bits','8000000000000000'),('r__retained_bits','0000000000000000'),('r__retained_bits','-000000000000001'),
 ('vr__development_only',True),('c__capture_supported',0)])
def test_invalid_identity_mask_domains(key,value):
    r=row();r[key]=value
    with pytest.raises(ValueError):V.project(r)


def test_uint64_bit63_exact_and_source_mixed_capture_allowed():
    r=row(n=1,role=1,own=False)
    r['k__source_code']=2
    r['k__retained_bits']=r['k__usable_bits']=r['vk__usable_bits']='8000000000000000'
    assert V.project(r)['fit_canonical_equivalent']=='exposed'


def test_duplicate_view_forbidden():
    r=row(role=1,own=False)
    r.update({k.replace('vk__','vr__'):v for k,v in r.items() if k.startswith('vk__')})
    with pytest.raises(ValueError,match='unexpectedly present'):V.project(r)


def fixture(tmp_path,records=None):
    root=tmp_path/'generated';root.mkdir();src=root/'source.sqlite';records=records or [row(i+1,**kw) for i,(_,kw,_) in enumerate(CASES)]
    with sqlite3.connect(src) as db:
        db.execute('CREATE TABLE generated_fixture_marker(marker TEXT)');db.execute('INSERT INTO generated_fixture_marker VALUES (?)',('generated:exposure',))
        done=set()
        for a,fs in V.FIELDS.items():
            table=V.TABLES[a]
            if table in done:continue
            done.add(table);defs=[]
            for i,f in enumerate(fs):
                typ='TEXT' if f in ('image_uid','source','city','view_slot','usable_bits','retained_bits') else 'INTEGER'
                defs.append(f+' '+typ+(' PRIMARY KEY' if i==0 else ''))
            db.execute('CREATE TABLE '+table+' ('+','.join(defs)+')')
        for name,kind in V.PROTECTION_KINDS.items():
            backing=name if kind=='table' else 'fixture_'+name
            db.execute('CREATE TABLE '+backing+' (reservation TEXT)')
            db.execute('INSERT INTO '+backing+' VALUES (?)',('unknown_closed',))
            if kind=='view':db.execute('CREATE VIEW '+name+' AS SELECT reservation FROM '+backing)
        seen={t:set() for t in set(V.TABLES.values())}
        for record in records:
            for a,fs in V.FIELDS.items():
                values=[record[a+'__'+f] for f in fs];table=V.TABLES[a]
                if values[0] is None or values[0] in seen[table]:continue
                seen[table].add(values[0]);db.execute('INSERT INTO '+table+' VALUES ('+','.join('?' for _ in fs)+')',values)
        counts={t:db.execute('SELECT count(*) FROM '+t).fetchone()[0] for t in V.COUNTS}
    return src,root/'result',counts


def make_plan(src,out,counts):
    return V.make_plan(src,out.parent,'generated_fixture',counts,hashlib.sha256(src.read_bytes()).hexdigest(),'generated:exposure')


def run(src,out,counts):
    return V.run_generated(src,out,counts,'generated:exposure')


def test_full_worker_roundtrip_and_metadata(tmp_path):
    src,out,counts=fixture(tmp_path);before=src.read_bytes();result=run(src,out,counts)
    assert result['status']=='complete' and result['actual_metadata_acquired'] is False
    assert result['costs']['projected_rows']==result['costs']['readback_rows']==9
    assert src.read_bytes()==before
    pf=pq.ParquetFile(out/'exposure.parquet');m=json.loads(pf.schema_arrow.metadata[b'landscape_exposure'])
    assert m['c0_sha256']==hashlib.sha256(before).hexdigest() and m['model_id']==V.MODEL
    assert m['protection_reference']['relations']==list(V.PROTECTIONS)
    assert all(m[k]==v for k,v in V.CLOSED.items())
    expected=[V.encode_row(V.project(row(i+1,**kw))) for i,(_,kw,_) in enumerate(CASES)]
    assert pf.read().to_pylist()==expected
    assert set(x.name for x in out.iterdir())=={'generation.json','attempt_1.json','summary.json','exposure.parquet','attempt_1_end.json'}
    with pytest.raises(ValueError,match='fresh disjoint'):run(src,out,counts)


@pytest.mark.parametrize('sql',[
 "UPDATE generated_fixture_marker SET marker='foreign'",'DROP TABLE generated_fixture_marker',
 'DROP TABLE policies','DELETE FROM candidates WHERE global_index=1','DELETE FROM views_native WHERE global_index=1',
 'UPDATE captures SET capture_supported=0 WHERE capture_id=101',
 "UPDATE native_rows SET usable_bits='0000000000000000' WHERE global_index=1"])
def test_worker_generated_failures(tmp_path,sql):
    src,out,counts=fixture(tmp_path)
    with sqlite3.connect(src) as db:db.execute(sql)
    with pytest.raises((ValueError,sqlite3.OperationalError)):run(src,out,counts)
    failure=json.loads((out/'attempt_1_end.json').read_text());assert failure['status']=='failed_closed'
    assert failure['costs']['wall_seconds']>=0 and failure['feature_access_authorized'] is False
    assert not (out/'summary.json').exists()


def test_source_hash_drift_after_plan(tmp_path):
    src,out,counts=fixture(tmp_path);p=make_plan(src,out,counts);p['source']['sha256']='0'*64
    with pytest.raises(ValueError,match='full hash') :V._run(p,out)


@pytest.mark.parametrize('suffix',['-wal','-shm','-journal'])
def test_source_sidecar_closed(tmp_path,suffix):
    src,out,counts=fixture(tmp_path);Path(str(src)+suffix).write_bytes(b'')
    with pytest.raises(ValueError,match='sidecar'):run(src,out,counts)


def test_source_symlink_hardlink_closed(tmp_path):
    src,out,counts=fixture(tmp_path);link=src.parent/'alias.sqlite';link.symlink_to(src)
    with pytest.raises(ValueError):run(link,out,counts)
    link.unlink();os.link(src,link)
    with pytest.raises(ValueError):run(src,out,counts)


def test_read_snapshot_blocks_writer_and_detects_file_replacement(tmp_path):
    src,out,counts=fixture(tmp_path);p=make_plan(src,out,counts);budget=V.Budget(out.parent);s=V.Snapshot(p,budget)
    try:
        w=sqlite3.connect(src,timeout=.01)
        w.execute("UPDATE generated_fixture_marker SET marker='changed'")
        with pytest.raises(sqlite3.OperationalError,match='locked'):w.commit()
        w.rollback();w.close();s.check()
        replacement=src.with_suffix('.replacement');replacement.write_bytes(src.read_bytes());os.replace(replacement,src)
        with pytest.raises(ValueError,match='identity drift'):s.check()
    finally:s.close()


def test_output_directory_replacement(tmp_path):
    src,out,counts=fixture(tmp_path);p=make_plan(src,out,counts);owner=V.Output(out,p)
    try:
        out.rename(out.with_name('old'));out.mkdir()
        with pytest.raises(ValueError,match='output path'):owner.check()
        with pytest.raises(ValueError):owner.failure({'status':'failed_closed'})
        assert not list(out.iterdir())
    finally:owner.close()


def test_interrupted_pending_table_and_bounded_failure_retained(tmp_path):
    src,out,counts=fixture(tmp_path)
    with mock.patch.object(V,'project',side_effect=KeyboardInterrupt('generated interruption')):
        with pytest.raises(KeyboardInterrupt):run(src,out,counts)
    assert (out/'exposure.parquet.pending').exists()
    failure=json.loads((out/'attempt_1_end.json').read_text());assert failure['error_type']=='KeyboardInterrupt'
    original={x.name:x.read_bytes() for x in out.iterdir()}
    with pytest.raises(ValueError):run(src,out,counts)
    assert {x.name:x.read_bytes() for x in out.iterdir()}==original


def test_reporting_failure_preserves_original_exception(tmp_path):
    src,out,counts=fixture(tmp_path)
    with mock.patch.object(V,'project',side_effect=KeyError('original')),mock.patch.object(V.Output,'failure',side_effect=OSError('report')):
        with pytest.raises(KeyError,match='original'):run(src,out,counts)


def test_admission_disabled_before_actual_plan_or_rows(tmp_path):
    p=tmp_path/'admission.json';p.write_text(json.dumps(dict(version=V.VERSION,approved=False,approved_by='',scope='actual_c0_metadata',plan={},output_name='x',one_attempt=True,feature_access_authorized=False)))
    with mock.patch.object(V,'actual_plan',side_effect=AssertionError('must not inspect actual plan')):
        with pytest.raises(ValueError,match='closed without'):V.run_admitted(p,hashlib.sha256(p.read_bytes()).hexdigest())


def test_counts_and_cost_forecast_finite(tmp_path):
    src,out,counts=fixture(tmp_path);p=make_plan(src,out,counts);p['counts']['observations']+=1
    with pytest.raises(ValueError,match='count changed'):V._run(p,out)
    c=V.cost(735141888)
    assert c['io_allowance_bytes']==3860258816 and c['forecast_with_1_30_seconds']==pytest.approx(473.2929296875)
    assert c['one_attempt_per_generation'] is True


def test_subprocess_death_consumes_fresh_generation(tmp_path):
    import subprocess,sys
    src,out,counts=fixture(tmp_path)
    code="""import os,json,sys
from scripts.landscape_qualification.national import visual_exposure as V
V.project=lambda row:os._exit(79)
V.run_generated(sys.argv[1],sys.argv[2],json.loads(sys.argv[3]),'generated:exposure')
"""
    result=subprocess.run([sys.executable,'-c',code,str(src),str(out),json.dumps(counts)],capture_output=True,timeout=30)
    assert result.returncode==79,result.stderr.decode()
    assert (out/'generation.json').exists() and (out/'attempt_1.json').exists() and not (out/'attempt_1_end.json').exists()
    old={x.name:x.read_bytes() for x in out.iterdir()}
    with pytest.raises(ValueError,match='fresh disjoint'):run(src,out,counts)
    assert {x.name:x.read_bytes() for x in out.iterdir()}==old


def test_no_partial_scope_or_code_substitution(tmp_path):
    src,out,counts=fixture(tmp_path);p=make_plan(src,out,counts);p['feature_access_authorized']=True
    with pytest.raises(ValueError,match='closed scope'):V._run(p,out)
    assert not out.exists()
    p=make_plan(src,out,counts);p['code'][str(Path(V.__file__))]['sha256']='0'*64
    with pytest.raises(ValueError,match='source or closed'):V._run(p,out)
    assert not out.exists()


def test_source_output_overlap_is_read_only(tmp_path):
    src,out,counts=fixture(tmp_path);before=src.read_bytes()
    with pytest.raises(ValueError,match='fresh disjoint'):run(src,src,counts)
    assert src.read_bytes()==before


def test_nondelete_journal_and_table_write_from_snapshot_denied(tmp_path):
    src,out,counts=fixture(tmp_path)
    with sqlite3.connect(src) as db:assert db.execute('PRAGMA journal_mode=WAL').fetchone()[0]=='wal'
    with pytest.raises(ValueError):run(src,out,counts)


def test_multiple_streaming_batches(tmp_path,monkeypatch):
    src,out,counts=fixture(tmp_path)
    monkeypatch.setitem(V.LIMITS,'batch_rows',2)
    result=run(src,out,counts)
    assert result['costs']['projected_rows']==result['costs']['readback_rows']==9
    assert pq.ParquetFile(out/'exposure.parquet').metadata.num_row_groups==5


def test_typed_readback_mismatch_closed(tmp_path):
    src,out,counts=fixture(tmp_path)
    original=V.pq.ParquetFile
    class BadReadback:
        def __init__(self,*a,**kw):self.pf=original(*a,**kw)
        def __enter__(self):return self
        def __exit__(self,*args):self.pf.close()
        @property
        def schema_arrow(self):return self.pf.schema_arrow.remove_metadata()
        @property
        def metadata(self):return self.pf.metadata
    with mock.patch.object(V.pq,'ParquetFile',BadReadback):
        with pytest.raises(ValueError,match='typed output schema'):run(src,out,counts)
    assert not (out/'exposure.parquet').exists() and (out/'exposure.parquet.pending').exists()
    assert json.loads((out/'attempt_1_end.json').read_text())['status']=='failed_closed'


def test_published_table_replacement_before_closure_refused(tmp_path):
    src,out,counts=fixture(tmp_path);original=V._verify_small;calls=0
    def change(plan,budget):
        nonlocal calls
        calls+=1
        if calls==2:
            p=out/'exposure.parquet';other=p.with_suffix('.replacement');other.write_bytes(p.read_bytes());os.replace(other,p)
        return original(plan,budget)
    with mock.patch.object(V,'_verify_small',side_effect=change):
        with pytest.raises(ValueError,match='published table identity'):run(src,out,counts)
    assert not (out/'summary.json').exists() and not (out/'attempt_1_end.json').exists()


@pytest.mark.parametrize('name',list(V.PROTECTION_KINDS))
def test_producer_relation_kind_is_exact(tmp_path,name):
    src,out,counts=fixture(tmp_path)
    kind=V.PROTECTION_KINDS[name]
    with sqlite3.connect(src) as db:
        db.execute('DROP '+kind.upper()+' '+name)
        if kind=='view':db.execute('CREATE TABLE '+name+' (reservation TEXT)')
        else:db.execute("CREATE VIEW "+name+" AS SELECT 'unknown_closed' AS reservation")
    with pytest.raises(ValueError,match='producer kind differs'):
        run(src,out,counts)
    assert not (out/'summary.json').exists()
    assert json.loads((out/'attempt_1_end.json').read_text())['status']=='failed_closed'


@pytest.mark.parametrize('name',[k for k,v in V.PROTECTION_KINDS.items() if v=='view'])
def test_missing_producer_view_rejected(tmp_path,name):
    src,out,counts=fixture(tmp_path)
    with sqlite3.connect(src) as db:db.execute('DROP VIEW '+name)
    with pytest.raises(ValueError,match='protection relation missing'):
        run(src,out,counts)
    assert not (out/'summary.json').exists()
