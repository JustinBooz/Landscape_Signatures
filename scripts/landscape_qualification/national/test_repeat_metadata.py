"""Generated capture-complete metadata fixtures; no actual observations opened."""
import hashlib
import json
import os
from pathlib import Path
import sqlite3

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from scripts.landscape_qualification.national import identity_join as J
from scripts.landscape_qualification.national import repeat_metadata as R


def hashed(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def fixture(tmp_path):
    root=tmp_path/'generated_repeat_fixture';root.mkdir()
    inputs=root/'inputs'; inputs.mkdir()
    paths={k:inputs/(k+('.sqlite' if k=='c0' else '.parquet')) for k in ('c0','captures','rows','manifest')}
    manifests=[];rows=[];caps=[]
    for i in range(4):
        manifests.append(dict(global_index=i,image_uid=f'uid{i}',embedding_file=f'part{i//2}.pt',row_index_in_file=i%2,
                              sample_key=f'image{i}',image_type='img',source='google' if i<2 else 'apple',
                              pano_id='00042' if i<2 else 'apple2',mapillary_image_id=None,
                              capture_date=['2019-12-31','2021-01-01',None,''][i]))
        rows.append(dict(global_index=i,capture_id=10 if i<2 else 20,canonical_row=0 if i<2 else 2,
                         row_role=i%2,source_code=0 if i<2 else 3,view_slot='face0'))
    for i in range(2):
        caps.append(dict(capture_id=10+10*i,capture_key='google:42' if i==0 else 'apple:apple2',group_id=i,source_code=0 if i==0 else 3,
                         sequence_id=None if i==0 else 'seq',creator_id=-1 if i==0 else 2**60+1,
                         capture_track=0 if i==0 else 3,date_resolution=3,date_basis=0,season=4,year=2021,
                         census_captured_at=-1 if i==0 else R.CENSUS_MIN_MS,census_matched=bool(i),n_rows=2))
    for k,data in [('captures',caps),('rows',rows),('manifest',manifests)]:
        t=pa.Table.from_pylist(data).replace_schema_metadata({R.FIXTURE_MARKER:json.dumps(embedded(k)).encode()})
        # A string column with only nulls must remain a declared string domain.
        if k=='manifest':
            index=t.schema.get_field_index('mapillary_image_id')
            t=t.set_column(index,'mapillary_image_id',pa.array([None]*len(manifests),type=pa.string()))
        pq.write_table(t,paths[k])
    with sqlite3.connect(paths['c0']) as db:
        db.execute('CREATE TABLE generated_fixture_marker(marker TEXT NOT NULL)')
        db.execute('INSERT INTO generated_fixture_marker VALUES (?)',(json.dumps(embedded('c0')),))
        db.execute('CREATE TABLE observations(global_index INTEGER PRIMARY KEY,image_uid TEXT,embedding_file TEXT,row_index_in_file INTEGER,sample_key TEXT,image_type TEXT,source TEXT)')
        db.execute('CREATE TABLE candidates(global_index INTEGER PRIMARY KEY,city TEXT)')
        db.execute('CREATE TABLE native_rows(global_index INTEGER PRIMARY KEY,capture_id INTEGER,canonical_row INTEGER)')
        db.execute('CREATE TABLE captures(capture_id INTEGER PRIMARY KEY,capture_key TEXT,group_id INTEGER,source_code INTEGER,sequence_id TEXT,capture_track INTEGER,date_resolution INTEGER,date_basis INTEGER)')
        for i in (0,2):
            db.execute('INSERT INTO observations VALUES (?,?,?,?,?,?,?)',[manifests[i][k] for k in J.A.IDENTITY_FIELDS])
            db.execute('INSERT INTO candidates VALUES (?,?)',(i,'biel' if i==0 else 'zurich'))
            db.execute('INSERT INTO native_rows VALUES (?,?,?)',(i,rows[i]['capture_id'],rows[i]['canonical_row']))
        for c in caps:db.execute('INSERT INTO captures VALUES (?,?,?,?,?,?,?,?)',[c[k] for k in R.CAPTURE_SHARED])
    seal_fixture(root,paths)
    return root,paths


def embedded(role):
    return dict(version=R.FIXTURE_VERSION,scope='generated_only',fixture_id='test-generated-01',role=role)


def seal_fixture(root,paths):
    """Test producer explicitly labels and hashes generated source bytes."""
    sources={}
    for role,path in paths.items():
        marker=path.parent/(role+'.generated.json')
        marker.write_text(json.dumps(dict(embedded(role),source=path.name,sha256=hashed(path)),sort_keys=True))
        sources[role]=dict(path=path.name,sha256=hashed(path),marker=marker.name,marker_sha256=hashed(marker))
    receipt=root/'fixture.json'
    receipt.write_text(json.dumps(dict(version=R.FIXTURE_VERSION,scope='generated_only',fixture_id='test-generated-01',input_directory='inputs',sources=sources),sort_keys=True))
    return receipt


def audit(root):
    out=root/'out';out.mkdir(exist_ok=True)
    a=J.JoinAudit(out,batch_rows=2);a.guard=lambda:None
    return a


def run(root,paths):
    receipt=seal_fixture(root,paths)
    return R.run_generated(audit(root),paths,{k:hashed(p) for k,p in paths.items()},root,fixture_receipt=receipt)


def mutate(path,fn):
    table=pq.read_table(path);rows=table.to_pylist();fn(rows)
    pq.write_table(pa.Table.from_pylist(rows,schema=table.schema),path)


def test_complete_noncity_export_dates_and_resume(tmp_path):
    root,paths=fixture(tmp_path);result=run(root,paths)
    assert result['capture_availability']==dict(captures=2,complete_export_rows=4,recorded_sequence=1,recorded_positive_creator=1,plausible_matched_census=1)
    assert result['raw_date_variants_per_capture']==[dict(raw_date_variants=0,captures=1),dict(raw_date_variants=2,captures=1)]
    assert sum(x['rows'] for x in result['city_availability'])==2
    assert not any(result[k] for k in ('feature_access_authorized','independent_visits_qualified','gate_B_complete'))
    with sqlite3.connect(root/'out/identity.sqlite') as db:
        before=list(db.execute('SELECT * FROM stages'))
        assert db.execute('SELECT creator_id FROM capture_metadata WHERE capture_id=20').fetchone()[0]==2**60+1
        assert db.execute('SELECT count(*) FROM manifest_dates').fetchone()[0]==4
    again=run(root,paths)
    assert again['city_availability']==result['city_availability']
    with sqlite3.connect(root/'out/identity.sqlite') as db:assert list(db.execute('SELECT * FROM stages'))==before


@pytest.mark.parametrize('kind',['missing_capture','capture_key','capture_track','capture_date_basis','bad_n_rows','missing_export','duplicate_export','canonical_missing','canonical_other_capture','missing_manifest','duplicate_manifest','uid','source'])
def test_identity_and_complete_denominator_reject(tmp_path,kind):
    root,paths=fixture(tmp_path)
    if kind=='missing_capture':mutate(paths['captures'],lambda rs:rs.pop())
    elif kind.startswith('capture_'):mutate(paths['captures'],lambda rs:rs[0].update({{'capture_key':'capture_key','capture_track':'capture_track','capture_date_basis':'date_basis'}[kind]:'wrong' if kind=='capture_key' else 1}))
    elif kind=='bad_n_rows':mutate(paths['captures'],lambda rs:rs[0].update(n_rows=1))
    elif kind=='missing_export':mutate(paths['rows'],lambda rs:rs.pop())
    elif kind=='duplicate_export':mutate(paths['rows'],lambda rs:rs.append(dict(rs[0])))
    elif kind=='canonical_missing':mutate(paths['rows'],lambda rs:rs[1].update(canonical_row=999))
    elif kind=='canonical_other_capture':mutate(paths['rows'],lambda rs:rs[1].update(canonical_row=2))
    elif kind=='missing_manifest':mutate(paths['manifest'],lambda rs:rs.pop())
    elif kind=='duplicate_manifest':mutate(paths['manifest'],lambda rs:rs.append(dict(rs[0])))
    elif kind=='uid':mutate(paths['manifest'],lambda rs:rs[0].update(image_uid='wrong'))
    else:mutate(paths['manifest'],lambda rs:rs[1].update(source='apple'))
    with pytest.raises((ValueError,sqlite3.IntegrityError)):run(root,paths)
    assert not (root/'out/summary.json').exists()


def test_source_change_cannot_resume(tmp_path):
    root,paths=fixture(tmp_path);run(root,paths)
    mutate(paths['manifest'],lambda rs:rs[1].update(capture_date='2022'))
    with pytest.raises(ValueError,match='source/policy/code changed'):run(root,paths)


def test_saved_attachment_tampering_rejects(tmp_path):
    root,paths=fixture(tmp_path);run(root,paths)
    with sqlite3.connect(root/'out/identity.sqlite') as db:db.execute("UPDATE manifest_dates SET capture_date='tampered' WHERE global_index=1")
    with pytest.raises(ValueError,match='content changed'):run(root,paths)


def test_partial_checkpoint_restarts_exactly(tmp_path,monkeypatch):
    root,paths=fixture(tmp_path);original=R.date_stage
    def fail(l,p):
        original(l,p)
        raise RuntimeError('injected interruption')
    monkeypatch.setattr(R,'date_stage',fail)
    with pytest.raises(RuntimeError,match='interruption'):run(root,paths)
    with sqlite3.connect(root/'out/identity.sqlite') as db:
        assert db.execute('SELECT count(*) FROM stages').fetchone()[0]==3
        assert db.execute("SELECT count(*) FROM sqlite_master WHERE name='manifest_dates'").fetchone()[0]==0
    monkeypatch.setattr(R,'date_stage',original)
    assert run(root,paths)['capture_availability']['complete_export_rows']==4


def test_reject_outside_fixture_before_payload_access(tmp_path):
    root,paths=fixture(tmp_path);outside=tmp_path/'outside.parquet';outside.write_bytes(b'not a parquet')
    paths['manifest']=outside
    with pytest.raises(ValueError,match='outside source denied'):run(root,paths)


def test_unknown_raw_date_text_preserved_not_visit_pass(tmp_path):
    root,paths=fixture(tmp_path);mutate(paths['manifest'],lambda rs:rs[0].update(capture_date='not a timestamp'))
    result=run(root,paths)
    assert result['city_availability'][0]['nonempty_raw_dates']==1
    assert result['independent_visits_qualified'] is False


def test_unbounded_capture_closure_rejects_without_truncation(tmp_path,monkeypatch):
    root,paths=fixture(tmp_path);monkeypatch.setattr(R,'MAX_EXPORT_ROWS',3)
    with pytest.raises(ValueError,match='complete capture exports exceed'):run(root,paths)


@pytest.mark.parametrize('kind',['different_view','target_duplicate','canonical_points_elsewhere','null_role','null_view'])
def test_complete_export_role_and_view_closure(tmp_path,kind):
    root,paths=fixture(tmp_path)
    changes={'different_view':(1,dict(view_slot='another_view')),
             'target_duplicate':(0,dict(row_role=1)),
             'canonical_points_elsewhere':(1,dict(row_role=0)),
             'null_role':(1,dict(row_role=None)), 'null_view':(1,dict(view_slot=None))}
    index,fields=changes[kind]
    mutate(paths['rows'],lambda rs:rs[index].update(fields))
    with pytest.raises(ValueError):run(root,paths)
    assert not (root/'out/summary.json').exists()


@pytest.mark.parametrize('field,value',[
    ('embedding_file',None),('sample_key',None),('image_type','image'),
    ('embedding_file',''),('sample_key',''),('sample_key','../bad'),
    ('sample_key','bad\\member'),('image_type',None),('source',None),
    ('image_uid',None),('image_uid',' '),('image_type','img2'),
])
def test_noncity_identity_and_native_member_domains(tmp_path,field,value):
    root,paths=fixture(tmp_path)
    mutate(paths['manifest'],lambda rs:rs[1].update({field:value}))
    with pytest.raises(ValueError):run(root,paths)


def test_noncity_provider_reassignment_rejected(tmp_path):
    root,paths=fixture(tmp_path)
    mutate(paths['rows'],lambda rs:rs[1].update(source_code=3))
    mutate(paths['manifest'],lambda rs:rs[1].update(source='apple'))
    with pytest.raises(ValueError,match='normalized capture key'):run(root,paths)


@pytest.mark.parametrize('prefix',['unified_','fill_'])
def test_legitimate_mixed_mapillary_codes_and_exact_decimal_ids(tmp_path,prefix):
    root,paths=fixture(tmp_path)
    number=str(2**60+1)
    def manifest(rs):
        rs[2].update(source='mapillary_sequence',sample_key=prefix+number+'_456_seq',
                     image_type='img1',pano_id=number+'_456',mapillary_image_id='000'+number)
        rs[3].update(source='mapillary_expansion',sample_key=number,
                     image_type='img',pano_id=number,mapillary_image_id=number)
    mutate(paths['manifest'],manifest)
    mutate(paths['rows'],lambda rs:[rs[i].update(source_code=6 if i==2 else 7,view_slot='frame') for i in (2,3)])
    mutate(paths['captures'],lambda rs:rs[1].update(source_code=6,capture_key='mapillary:'+number))
    with sqlite3.connect(paths['c0']) as db:
        db.execute('UPDATE observations SET source=?,sample_key=?,image_type=? WHERE global_index=2',
                   ('mapillary_sequence',prefix+number+'_456_seq','img1'))
        db.execute('UPDATE captures SET source_code=6,capture_key=? WHERE capture_id=20',('mapillary:'+number,))
    result=run(root,paths)
    assert result['capture_availability']['complete_export_rows']==4
    assert result['feature_access_authorized'] is False
    with sqlite3.connect(root/'out/identity.sqlite') as db:
        assert db.execute('SELECT DISTINCT source_code FROM capture_exports WHERE capture_id=20 ORDER BY source_code').fetchall()==[(6,),(7,)]


def direct(root,paths,a=None):
    return R.run_generated(a or audit(root),paths,{k:hashed(p) for k,p in paths.items()},root,
                           fixture_receipt=root/'fixture.json')


@pytest.mark.parametrize('name',['summary.json','failure.json','generation.json','identity.sqlite','summary.json.tmp'])
def test_source_in_any_output_role_rejected_before_write(tmp_path,monkeypatch,name):
    root,paths=fixture(tmp_path); a=audit(root)
    destination=a.out/name
    paths['manifest'].rename(destination);paths['manifest']=destination
    before=destination.read_bytes()
    monkeypatch.setattr(a,'bind',lambda *args,**kwargs:pytest.fail('source body hash must not begin'))
    with pytest.raises(ValueError,match='source/output containment'):direct(root,paths,a)
    assert destination.read_bytes()==before
    assert sorted(p.name for p in a.out.iterdir())==[name]


@pytest.mark.parametrize('kind',['source_hardlink','source_symlink','output_hardlink','output_symlink','output_inside_inputs'])
def test_nonalias_ownership_before_source_body_or_output_writes(tmp_path,monkeypatch,kind):
    root,paths=fixture(tmp_path);a=audit(root)
    if kind=='source_hardlink':os.link(paths['manifest'],tmp_path/'outside.parquet')
    elif kind=='source_symlink':
        outside=tmp_path/'outside.parquet';paths['manifest'].rename(outside);paths['manifest'].symlink_to(outside)
    elif kind=='output_hardlink':os.link(paths['manifest'],a.out/'summary.json')
    elif kind=='output_symlink':(a.out/'summary.json').symlink_to(paths['manifest'])
    else:
        output=root/'inputs'/'nested_output';output.mkdir();a=J.JoinAudit(output,batch_rows=2);a.guard=lambda:None
    before=paths['manifest'].read_bytes()
    monkeypatch.setattr(a,'bind',lambda *args,**kwargs:pytest.fail('source body hash must not begin'))
    with pytest.raises(ValueError):direct(root,paths,a)
    assert paths['manifest'].read_bytes()==before
    assert not (a.out/'identity.sqlite').exists()


@pytest.mark.parametrize('kind',['missing_receipt','wrong_scope','missing_source_marker','wrong_source_marker','wrong_marker_hash','missing_embedded_parquet','wrong_embedded_c0'])
def test_explicit_generated_provenance_required_before_body_hash(tmp_path,monkeypatch,kind):
    root,paths=fixture(tmp_path);a=audit(root)
    if kind=='missing_receipt':(root/'fixture.json').unlink()
    elif kind=='wrong_scope':
        receipt=json.loads((root/'fixture.json').read_text());receipt['scope']='actual'
        (root/'fixture.json').write_text(json.dumps(receipt))
    elif kind=='missing_source_marker':(root/'inputs/manifest.generated.json').unlink()
    elif kind=='wrong_source_marker':
        p=root/'inputs/manifest.generated.json';m=json.loads(p.read_text());m['scope']='actual';p.write_text(json.dumps(m))
    elif kind=='wrong_marker_hash':
        p=root/'fixture.json';r=json.loads(p.read_text());r['sources']['manifest']['marker_sha256']='0'*64;p.write_text(json.dumps(r))
    elif kind=='missing_embedded_parquet':
        t=pq.read_table(paths['manifest']).replace_schema_metadata(None);pq.write_table(t,paths['manifest']);seal_fixture(root,paths)
    else:
        with sqlite3.connect(paths['c0']) as db:db.execute("UPDATE generated_fixture_marker SET marker='{}'")
        seal_fixture(root,paths)
    monkeypatch.setattr(a,'bind',lambda *args,**kwargs:pytest.fail('source body hash must not begin'))
    with pytest.raises((ValueError,FileNotFoundError)):direct(root,paths,a)
    assert not (a.out/'identity.sqlite').exists()


@pytest.mark.parametrize('suffix',['-wal','-shm','-journal'])
def test_c0_sidecars_reject_before_body_hash(tmp_path,monkeypatch,suffix):
    root,paths=fixture(tmp_path);a=audit(root)
    sidecar=Path(str(paths['c0'])+suffix);sidecar.write_bytes(b'generated-sidecar')
    before=paths['c0'].read_bytes()
    monkeypatch.setattr(a,'bind',lambda *args,**kwargs:pytest.fail('source body hash must not begin'))
    with pytest.raises(ValueError,match='sealed'):direct(root,paths,a)
    assert paths['c0'].read_bytes()==before and sidecar.read_bytes()==b'generated-sidecar'
    assert not list(a.out.iterdir())


def test_live_wal_cannot_change_logical_contents_under_same_main_hash(tmp_path):
    root,paths=fixture(tmp_path)
    writer=sqlite3.connect(paths['c0'])
    try:
        writer.execute('PRAGMA journal_mode=WAL');writer.execute('PRAGMA wal_autocheckpoint=0')
        writer.execute('PRAGMA wal_checkpoint(TRUNCATE)')
        before=hashed(paths['c0'])
        writer.execute("UPDATE candidates SET city='zurich' WHERE global_index=0");writer.commit()
        assert hashed(paths['c0'])==before
        seal_fixture(root,paths)
        with pytest.raises(ValueError,match='sealed'):direct(root,paths)
        assert not (root/'out/summary.json').exists()
    finally:writer.close()


def test_wal_header_without_sidecars_still_rejects(tmp_path):
    root,paths=fixture(tmp_path)
    with sqlite3.connect(paths['c0']) as db:db.execute('PRAGMA journal_mode=WAL')
    db.close()
    assert not Path(str(paths['c0'])+'-wal').exists()
    with pytest.raises(ValueError,match='DELETE journal mode'):run(root,paths)


def blocked_writer(path):
    writer=sqlite3.connect(path,timeout=.01)
    try:
        writer.execute("UPDATE candidates SET city='changed' WHERE global_index=0")
        with pytest.raises(sqlite3.OperationalError,match='locked'):writer.commit()
        writer.rollback()
    finally:writer.close()


def test_c0_sqlite_read_lock_held_during_binding_reads_and_publication(tmp_path,monkeypatch):
    root,paths=fixture(tmp_path);a=audit(root)
    original_bind=a.bind;original_date=R.date_stage;original_write=a.write_json
    checks=[]
    def bind(path,*args,**kwargs):
        if Path(path)==paths['c0']:
            blocked_writer(path);checks.append('binding')
        return original_bind(path,*args,**kwargs)
    def dates(l,path):
        blocked_writer(paths['c0']);checks.append('reading');return original_date(l,path)
    def write(name,data):
        if name=='summary.json':blocked_writer(paths['c0']);checks.append('publication')
        return original_write(name,data)
    monkeypatch.setattr(a,'bind',bind);monkeypatch.setattr(R,'date_stage',dates);monkeypatch.setattr(a,'write_json',write)
    direct(root,paths,a)
    assert set(checks)=={'binding','reading','publication'}
    # The held transaction is released only after successful publication/close.
    with sqlite3.connect(paths['c0'],timeout=.1) as db:db.execute("UPDATE candidates SET city='after' WHERE global_index=0")


@pytest.mark.parametrize('kind',['input_directory','input_file','new_hardlink','new_journal','output_alias'])
def test_live_source_ownership_drift_stops_without_publication(tmp_path,monkeypatch,kind):
    root,paths=fixture(tmp_path);original=R.date_stage
    def drift(l,path):
        if kind=='input_directory':
            (root/'inputs').rename(root/'old_inputs');(root/'inputs').mkdir()
        elif kind=='input_file':
            p=paths['manifest'];replacement=p.with_name('replacement');replacement.write_bytes(p.read_bytes());os.replace(replacement,p)
        elif kind=='new_hardlink':os.link(paths['manifest'],tmp_path/'later_alias')
        elif kind=='new_journal':Path(str(paths['c0'])+'-journal').write_bytes(b'generated')
        else:(l.a.out/'summary.json').symlink_to(paths['manifest'])
        return original(l,path)
    monkeypatch.setattr(R,'date_stage',drift)
    with pytest.raises((ValueError,OSError)):run(root,paths)
    assert not (root/'out/failure.json').exists()
    assert not (root/'out/summary.json').exists() or (root/'out/summary.json').is_symlink()


def test_projected_provider_columns_and_cost_boundary_are_explicit(tmp_path):
    root,paths=fixture(tmp_path);r=run(root,paths)
    manifest=[x for x in r['costs']['projected_reads'] if x['path']==str(paths['manifest'])]
    assert len(manifest)==1
    assert {'pano_id','mapillary_image_id'} <= set(manifest[0]['columns'])
    assert not r['storage_fit_proven'] and not r['complete_export_limit_is_storage_forecast']
    assert 'Before summary' in r['cost_boundary']


def test_native_missing_provider_id_uses_row_fallback_without_inventing_capture(tmp_path):
    root,paths=fixture(tmp_path)
    mutate(paths['rows'],lambda rs:rs.pop(1))
    mutate(paths['captures'],lambda rs:rs[0].update(n_rows=1,capture_key='google:row:0'))
    mutate(paths['manifest'],lambda rs:rs[0].update(pano_id=None))
    with sqlite3.connect(paths['c0']) as db:db.execute("UPDATE captures SET capture_key='google:row:0' WHERE capture_id=10")
    r=run(root,paths)
    assert r['capture_availability']['complete_export_rows']==3


@pytest.mark.parametrize('key',['pano_id','mapillary_image_id'])
def test_numeric_provider_column_does_not_silently_become_text(tmp_path,key):
    root,paths=fixture(tmp_path)
    table=pq.read_table(paths['manifest'])
    table=table.set_column(table.schema.get_field_index(key),key,pa.array([42,42,12,12],type=pa.int64()))
    pq.write_table(table,paths['manifest'])
    with pytest.raises(ValueError,match='provider identity text'):run(root,paths)


@pytest.mark.parametrize('bad_hash',[None,'','0'*63,'G'*64])
def test_required_source_hash_cannot_disable_binding(tmp_path,bad_hash):
    root,paths=fixture(tmp_path);hashes={k:hashed(p) for k,p in paths.items()};hashes['c0']=bad_hash
    with pytest.raises(ValueError,match='SHA256'):
        R.run_generated(audit(root),paths,hashes,root,fixture_receipt=root/'fixture.json')
    assert not list((root/'out').iterdir())
