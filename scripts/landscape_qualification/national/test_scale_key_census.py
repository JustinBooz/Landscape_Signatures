"""Generated-only K0 operation/identity/recovery cases; no actual files."""
import copy
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import pytest
import pyarrow as pa
import pyarrow.parquet as pq
from scripts.landscape_qualification.national import scale_key_census as K


def datasets():
    def cap(i,g,src=1,views=1,nsrc=1,track=0,stratum=0,e=.1,n=.1,pop=True):
        return dict(capture_id=i,capture_key=f'mapillary:{i}' if src in (1,7) else f'commons:{i}',source_code=src,group_id=g,identity_stratum=stratum,capture_track=track,development_only=False,capture_supported=views>0,population=pop,n_supported_views=views,n_sources=nsrc,capture_e=e,capture_n=n,coord_basis=3 if e is None else 0,coord_version='generated-camera-v1')
    captures=[cap(10,1,views=2,nsrc=2),cap(11,1,e=1.1),cap(20,2,src=4,track=3,stratum=2,e=None,n=None),cap(30,3,views=0,stratum=3),cap(40,4,track=-1,pop=False)]
    def group(i,n,sup,src=1,track=0,stratum=0):
        return dict(group_id=i,group_key=f'g:{i}',n_captures=n,n_supported_captures=sup,identity_stratum=stratum,mixed=False,n_sources=src,n_sequences=1 if stratum==0 else 0,capture_track=track,development_only=False)
    groups=[group(1,2,2,2),group(2,1,1,track=3,stratum=2),group(3,1,0,stratum=3),group(4,1,1,track=-1)]
    def row(i,c,source=1,canon=None,slot='a',bits=3,support=0):
        return dict(global_index=i,capture_id=c,canonical_row=i if canon is None else canon,row_role=int(canon is not None),source_code=source,view_slot=slot,retained_bits=bits,usable_bits=bits,n_usable=bits.bit_count(),support_status=support)
    rows=[row(100,10),row(101,10,7,slot='b',bits=1),row(102,10,7,canon=101,slot='b'),row(110,11),row(200,20,4),row(300,30,bits=0,support=1),row(400,40)]
    views=[]
    capby={c['capture_id']:c for c in captures}
    for r in rows:
        c=capby[r['capture_id']]
        if r['row_role'] or r['support_status'] or not c['population']:continue
        views.append(dict(global_index=r['global_index'],capture_id=c['capture_id'],group_id=c['group_id'],capture_track=c['capture_track'],n_usable=r['n_usable'],usable_bits=r['usable_bits'],view_in_capture=int(r['global_index']==101),n_views_capture=c['n_supported_views'],source_code=c['source_code'],identity_stratum=c['identity_stratum'],development_only=c['development_only']))
    members=[dict(capture_id=c['capture_id'],n_views=c['n_supported_views'],bucket=c['capture_id']%256) for c in captures if c['capture_supported'] and c['population']]
    manifest=[dict(global_index=r['global_index'],image_uid=f'generated:uid:{r["global_index"]}',source=K.J.A.SOURCE_NAMES[r['source_code']]) for r in rows]
    return dict(members=members,captures=captures,groups=groups,rows=rows,manifest=manifest,views=views)


def fixture(tmp_path, data=None, generation='generated:k0-test'):
    root=tmp_path/'inputs';root.mkdir();data=datasets() if data is None else data
    for role,rows in data.items():
        schema=pa.schema([pa.field(c,pa.type_for_alias(t),nullable=c in K.NULLABLE.get(role,set())) for c,t in K.TYPES[role].items()])
        table=pa.Table.from_pylist(rows,schema=schema).replace_schema_metadata({b'qualification_kind':K.FIXTURE.encode(),b'qualification_generation':generation.encode(),b'qualification_role':role.encode()})
        pq.write_table(table,root/(role+'.parquet'),row_group_size=2)
    receipt=dict(version=K.FIXTURE,scope='generated_only',generation=generation,
                 sources={r:dict(file=r+'.parquet',sha256=K.sha_file(root/(r+'.parquet'))) for r in data},
                 scopes=[dict(name='national',H=2,W=2,x0=0.,y0=0.,cell_m=1.,block_m=1.),dict(name='city',H=1,W=1,x0=0.,y0=0.,cell_m=2.,block_m=2.)])
    p=root/'fixture.json';p.write_text(json.dumps(receipt,sort_keys=True));return p,tmp_path/'output'


def mutate(path,role,fn):
    receipt=json.loads(path.read_text());p=path.parent/receipt['sources'][role]['file']
    old=pq.read_table(p);rows=old.to_pylist();fn(rows)
    pq.write_table(pa.Table.from_pylist(rows,schema=old.schema),p,row_group_size=2)
    receipt['sources'][role]['sha256']=K.sha_file(p);path.write_text(json.dumps(receipt,sort_keys=True))


def test_full_operation_preserves_key_and_permission_distinctions(tmp_path):
    f,o=fixture(tmp_path);result=K.run_generated(f,o);s=result['summary']
    assert result['status']=='complete'
    assert s['counts']==dict(members=3,captures=3,groups=2,rows=5,manifest=5,views=4)
    assert s['membership_count']==4 and s['captures_in_multiple_scopes']==2
    assert s['row_capture_source_disagreements']==2
    assert s['dependence_components_multiple_scopes']==1
    assert s['largest_whole_native_component']==2
    by={r['name']:r for r in s['scopes']}
    assert by['national']['refined_candidate_key_count']==2 and by['city']['refined_candidate_key_count']==1
    assert by['city']['counts']==dict(included=2,unknown_coordinate=1)
    assert sum(v['n'] for v in s['protections'])==15
    assert next(v['n'] for v in s['protections'] if v['purpose']=='capture_track_test' and v['status']=='member_closed')==1
    assert s['query_incidence_exact'] is False and s['common_view_status']=='unknown_closed'
    assert all(s[k] is False for k in K.CLOSED)
    assert result['end']['costs']['projected_passes']=={r:1 for r in K.TYPES}
    assert result['end']['database_sha256']==K.sha_file(o/'identity.sqlite')
    with sqlite3.connect(o/'identity.sqlite') as db:
        assert db.execute('SELECT usable_bits FROM rows WHERE global_index=100').fetchone()[0]=='0000000000000003'
        assert db.execute('SELECT count(*) FROM memberships WHERE group_id=1').fetchone()[0]==4


@pytest.mark.parametrize('role,change,message',[
 ('members',lambda r:r.pop(),'population/release'),
 ('members',lambda r:r[0].update(n_views=3),'count closure'),
 ('members',lambda r:r[0].update(bucket=9),'bucket'),
 ('captures',lambda r:r[0].update(capture_supported=False),'support/count'),
 ('captures',lambda r:r[0].update(capture_track=-2),'native track'),
 ('captures',lambda r:r[0].update(n_sources=1),'source count'),
 ('groups',lambda r:r[0].update(n_captures=3),'group denominator'),
 ('groups',lambda r:r[0].update(capture_track=3),'capture/group'),
 ('rows',lambda r:r[2].update(canonical_row=110),'canonical export'),
 ('rows',lambda r:r[2].update(view_slot='wrong'),'canonical export'),
 ('rows',lambda r:r[0].update(n_usable=1),'popcount'),
 ('rows',lambda r:r[0].update(retained_bits=1),'outside retained'),
 ('rows',lambda r:r[0].update(source_code=-1),'enum'),
 ('manifest',lambda r:r[0].update(source='apple'),'provider mismatch'),
 ('manifest',lambda r:r[1].update(image_uid=r[0]['image_uid']),'UNIQUE'),
 ('views',lambda r:r.pop(0),'supported canonical view absent'),
 ('views',lambda r:r[1].update(view_in_capture=0),'ordinals'),
 ('views',lambda r:r[0].update(group_id=2),'view/native'),
 ('views',lambda r:r[0].update(source_code=7),'view/native'),
 ('views',lambda r:r[0].update(usable_bits=5),'view/native'),
 ('views',lambda r:r.append(dict(r[-1])),'duplicate/nonmonotonic'),
])
def test_coherently_rebound_invalid_generated_sources_reject(tmp_path,role,change,message):
    f,o=fixture(tmp_path);mutate(f,role,change)
    with pytest.raises((ValueError,sqlite3.IntegrityError),match=message):K.run_generated(f,o)
    end=json.loads((o/'attempt_1_end.json').read_text());assert end['status']=='failed_closed'
    assert end['costs']['hash_bytes']>0 and all(end[k] is False for k in K.CLOSED)


@pytest.mark.parametrize('role,field,bad',[
 ('rows','capture_id',None),('rows','n_usable',-1),('captures','capture_supported',None),
 ('views','group_id',True),('captures','source_code',-1),('captures','coord_basis',4),
 ('captures','capture_track',4),('views','n_views_capture',0),('manifest','image_uid',42),
 ('groups','n_captures',0),('rows','support_status',4),('captures','population',1),
])
def test_direct_source_domain_rejections(role,field,bad):
    row=dict(datasets()[role][0]);row[field]=bad
    with pytest.raises(ValueError):K.semantic(role,row)


def test_valid_zero_code_and_unknown_coordinate_denominators(tmp_path):
    data=datasets();data['rows'][-2].update(retained_bits=7,usable_bits=0,n_usable=0,support_status=3)
    data['captures'][0]['capture_e']=float('nan')
    f,o=fixture(tmp_path,data);s=K.run_generated(f,o)['summary']
    assert next(x['n'] for x in s['denominators'] if x['role']=='rows' and x['label']=='support_status:3')==1
    assert next(x for x in s['scopes'] if x['name']=='national')['counts']['unknown_coordinate']==2


def test_all_uint64_mask_bits_preserved(tmp_path):
    data=datasets();data['rows'][0].update(retained_bits=(1<<64)-1,usable_bits=(1<<64)-1,n_usable=64);data['views'][0].update(usable_bits=(1<<64)-1,n_usable=64)
    f,o=fixture(tmp_path,data);K.run_generated(f,o)
    with sqlite3.connect(o/'identity.sqlite') as db:assert db.execute('SELECT usable_bits FROM views WHERE global_index=100').fetchone()[0]=='ffffffffffffffff'


@pytest.mark.parametrize('stage',K.STAGES[:-1])
def test_resume_only_replays_uncommitted_stages(tmp_path,stage):
    f,o=fixture(tmp_path);first=K.run_generated(f,o,stop_after=stage);second=K.run_generated(f,o,resume=True)
    assert first['status']=='safe_checkpoint' and second['status']=='complete'
    assert second['end']['attempt']==2 and len(second['prior_attempt_reports'])==1
    expected={} if stage in ('02_constituents','03_memberships') else {r:1 for r in K.TYPES}
    assert second['end']['costs']['projected_passes']==expected
    assert second['end']['costs']['hash_bytes']>0
    with pytest.raises(ValueError,match='completed generation'):K.run_generated(f,o,resume=True)


def test_two_safe_checkpoints_exhaust_attempt_allowance(tmp_path):
    f,o=fixture(tmp_path);K.run_generated(f,o,stop_after=K.STAGES[0]);K.run_generated(f,o,resume=True,stop_after=K.STAGES[1])
    with pytest.raises(ValueError,match='allowance exhausted'):K.run_generated(f,o,resume=True)


def test_tampered_checkpoint_rejected(tmp_path):
    f,o=fixture(tmp_path);K.run_generated(f,o,stop_after='02_constituents')
    with sqlite3.connect(o/'identity.sqlite') as db:db.execute('UPDATE captures SET capture_track=0 WHERE capture_id=20')
    with pytest.raises(ValueError,match='checkpoint table content'):K.run_generated(f,o,resume=True)


def test_db_inode_replacement_rejected(tmp_path):
    f,o=fixture(tmp_path);K.run_generated(f,o,stop_after='02_constituents');p=o/'identity.sqlite';tmp=o/'swap';tmp.write_bytes(p.read_bytes());tmp.replace(p)
    with pytest.raises(ValueError,match='database regular-file identity'):K.run_generated(f,o,resume=True)


@pytest.mark.parametrize('mutation',[
 lambda x:x.update(scope='actual'),lambda x:x.update(actual_metadata_acquired=True),
 lambda x:x['costs'].update(wall_seconds=-1),lambda x:x['costs'].update(cpu_seconds=float('nan')),
 lambda x:x.update(completed_stages=['02_constituents']),lambda x:x.update(status='complete'),
 lambda x:x['costs']['projected_passes'].update(foreign=1),lambda x:x.update(claim={}),
])
def test_prior_end_reporting_domain_rejects_before_hash(tmp_path,monkeypatch,mutation):
    f,o=fixture(tmp_path);K.run_generated(f,o,stop_after='01_sources');p=o/'attempt_1_end.json';end=json.loads(p.read_text());mutation(end);p.write_text(json.dumps(end))
    monkeypatch.setattr(K,'headers_and_hashes',lambda *args:pytest.fail('body hashes reached before invalid end rejection'))
    with pytest.raises(ValueError):K.run_generated(f,o,resume=True)


def test_marker_or_source_change_prevents_resume(tmp_path,monkeypatch):
    f,o=fixture(tmp_path);K.run_generated(f,o,stop_after='01_sources')
    r=json.loads((o/'census_generation.json').read_text());r['binding']['limits']['attempts']=99;(o/'census_generation.json').write_text(json.dumps(r))
    monkeypatch.setattr(K,'headers_and_hashes',lambda *args:pytest.fail('hash reached'))
    with pytest.raises(ValueError,match='generation/source/config/code'):K.run_generated(f,o,resume=True)


def test_missing_attempt_and_generation_only_require_review(tmp_path):
    f,o=fixture(tmp_path);K.run_generated(f,o,stop_after='01_sources')
    (o/'attempt_1.json').unlink();(o/'attempt_1_end.json').unlink()
    with pytest.raises(ValueError,match='generation-only'):K.run_generated(f,o,resume=True)


def test_crash_after_claim_is_charged_and_resume_works(tmp_path):
    f,o=fixture(tmp_path)
    code='from scripts.landscape_qualification.national import scale_key_census as K; import os; K.headers_and_hashes=lambda *a:os._exit(19); K.run_generated('+repr(str(f))+','+repr(str(o))+')'
    proc=subprocess.run([sys.executable,'-c',code],env={**os.environ,'OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1'},capture_output=True)
    assert proc.returncode==19 and (o/'attempt_1.json').exists() and not (o/'attempt_1_end.json').exists()
    assert K.run_generated(f,o,resume=True)['end']['attempt']==2


def test_fixture_source_output_overlap_and_existing_output_preserved(tmp_path):
    f,o=fixture(tmp_path)
    with pytest.raises(ValueError,match='overlap'):K.run_generated(f,f.parent/'out')
    o.mkdir();(o/'precious').write_text('keep')
    with pytest.raises(FileExistsError):K.run_generated(f,o)
    assert (o/'precious').read_text()=='keep'


def test_symlink_input_and_unmarked_payload_reject(tmp_path):
    f,o=fixture(tmp_path);p=f.parent/'views.parquet';old=p.with_suffix('.saved');p.rename(old);p.symlink_to(old.name)
    with pytest.raises(ValueError,match='nonregular'):K.run_generated(f,o)
    assert not o.exists()


def test_missing_embedded_marker_rejects(tmp_path):
    f,o=fixture(tmp_path);p=f.parent/'views.parquet';t=pq.read_table(p).replace_schema_metadata(None);pq.write_table(t,p)
    r=json.loads(f.read_text());r['sources']['views']['sha256']=K.sha_file(p);f.write_text(json.dumps(r))
    with pytest.raises(ValueError,match='unmarked'):K.run_generated(f,o)


def test_source_change_midstream_stops_and_preserves_error(tmp_path,monkeypatch):
    f,o=fixture(tmp_path);original=K.source_stage
    def change(*args):
        original(*args);p=f.parent/'views.parquet';os.utime(p,None)
    monkeypatch.setattr(K,'source_stage',change)
    with pytest.raises(ValueError,match='source identity changed'):K.run_generated(f,o)


def test_actual_entry_refuses_without_access(monkeypatch):
    monkeypatch.setattr(K.Path,'read_bytes',lambda *a:pytest.fail('file read'))
    with pytest.raises(PermissionError,match='not admitted'):K.run_actual('/actual/path')


def test_source_proposal_only_names_actual_inputs():
    p=K.source_proposal();assert not p['actual_entry_built'] and not p['query_incidence_exact']
    assert p['input_paths']['groups'].endswith('groups_partition.parquet')
    assert p['separately_priced_metadata_admission']['projected_passes_per_attempt']=={r:1 for r in K.TYPES}


def repeated_data(n=601):
    """Several batches, exact large integer IDs, dependent groups and UTF-8 UIDs."""
    template=datasets();data={r:[] for r in K.TYPES}
    for i in range(n):
        capid=(1<<53)+i+100;gi=(1<<53)+i+10000;group=i//5
        c=dict(template['captures'][0],capture_id=capid,capture_key=f'mapillary:{capid}',group_id=group,n_supported_views=1,n_sources=1,capture_e=float(i%10)+.1,capture_n=float(i//10%10)+.1)
        r=dict(template['rows'][0],global_index=gi,canonical_row=gi,capture_id=capid)
        v=dict(template['views'][0],global_index=gi,capture_id=capid,group_id=group,n_views_capture=1)
        data['captures'].append(c);data['rows'].append(r);data['views'].append(v)
        data['manifest'].append(dict(global_index=gi,image_uid=f'generated:é:{gi}',source='mapillary_pano'))
        data['members'].append(dict(capture_id=capid,n_views=1,bucket=capid%256))
    for g in range((n+4)//5):
        size=min(5,n-5*g)
        data['groups'].append(dict(template['groups'][0],group_id=g,group_key=f'g:{g}',n_captures=size,n_supported_captures=size,n_sources=1))
    return data


def test_multi_batch_large_integer_operation_and_key_bytes(tmp_path):
    f,o=fixture(tmp_path,repeated_data());r=K.run_generated(f,o);s=r['summary']
    assert s['counts']['captures']==601 and s['counts']['views']==601
    assert s['retained_key_tables']['memberships']['rows']==s['membership_count']
    assert s['retained_key_tables']['refined_keys']['canonical_bytes']>0
    with sqlite3.connect(o/'identity.sqlite') as db:
        assert db.execute('SELECT min(capture_id) FROM captures').fetchone()[0]==(1<<53)+100
        assert db.execute("SELECT type FROM sqlite_master WHERE name='protections'").fetchone()[0]=='view'
        assert db.execute('SELECT count(*) FROM protections').fetchone()[0]==5*601
    assert r['end']['costs']['integrity']['rows']>601


@pytest.mark.parametrize('limit,value,message',[
 ('rows_per_source',4,'row cap'),('row_group_bytes',1,'decoded byte'),('source_bytes',32,'total byte cap'),
 ('cpu_seconds',0,'CPU allowance'),('rchar_bytes',1,'process read allowance'),
])
def test_finite_resource_refusals(tmp_path,monkeypatch,limit,value,message):
    f,o=fixture(tmp_path);monkeypatch.setitem(K.LIMITS,limit,value)
    with pytest.raises(ValueError,match=message):K.run_generated(f,o)


def test_replaced_output_mount_path_is_not_written(tmp_path,monkeypatch):
    f,o=fixture(tmp_path);original=K.source_stage;saved=tmp_path/'preserved-output'
    def move(*args):
        original(*args);o.rename(saved);o.mkdir()
    monkeypatch.setattr(K,'source_stage',move)
    with pytest.raises(RuntimeError,match='mount/device/directory'):K.run_generated(f,o)
    assert list(o.iterdir())==[] and (saved/'attempt_1.json').exists()


def test_reporting_failure_preserves_original_error(tmp_path,monkeypatch):
    f,o=fixture(tmp_path);mutate(f,'rows',lambda r:r[0].update(n_usable=1));old=K.Audit.write_json
    def refuse(self,name,value):
        if name.endswith('_end.json'):raise RuntimeError('reporting failure')
        return old(self,name,value)
    monkeypatch.setattr(K.Audit,'write_json',refuse)
    with pytest.raises(ValueError,match='popcount'):K.run_generated(f,o)


def test_input_output_inode_alias_refused_before_hash(tmp_path,monkeypatch):
    f,o=fixture(tmp_path);K.run_generated(f,o,stop_after='01_sources');p=o/'summary.json'
    os.link(f.parent/'rows.parquet',p)
    monkeypatch.setattr(K,'headers_and_hashes',lambda *a:pytest.fail('body reached'))
    with pytest.raises(ValueError,match='nonregular|alias'):K.run_generated(f,o,resume=True)


def test_interrupted_pending_file_is_preserved(tmp_path):
    f,o=fixture(tmp_path);K.run_generated(f,o,stop_after='01_sources');p=o/'attempt_1_end.json.tmp';p.write_text('preserve')
    with pytest.raises(ValueError,match='stranded receipt'):K.run_generated(f,o,resume=True)
    assert p.read_text()=='preserve'


@pytest.mark.parametrize('name',['summary.json','generation.json'])
def test_required_receipt_deletion_before_end_refuses_completion(tmp_path,monkeypatch,name):
    # Exact independent F1 probes: generic directory checks previously allowed
    # a required immutable receipt to disappear just before end publication.
    f,o=fixture(tmp_path);original=K.Audit.write_json
    def remove(self,n,value):
        if n=='attempt_1_end.json' and value['status']=='complete':(o/name).unlink()
        return original(self,n,value)
    monkeypatch.setattr(K.Audit,'write_json',remove)
    with pytest.raises((OSError,ValueError)):K.run_generated(f,o)
    assert not (o/name).exists() and not (o/'attempt_1_end.json').exists()


def test_final_end_deletion_after_writer_refuses_completion(tmp_path,monkeypatch):
    # Exact independent F1 probe: the writer returning is not final readback.
    f,o=fixture(tmp_path);original=K.Audit.write_json
    def remove(self,n,value):
        result=original(self,n,value)
        if n=='attempt_1_end.json':(o/n).unlink()
        return result
    monkeypatch.setattr(K.Audit,'write_json',remove)
    with pytest.raises((OSError,ValueError)):K.run_generated(f,o)
    assert not (o/'attempt_1_end.json').exists()


def test_prior_attempt_receipts_cannot_disappear_during_resume(tmp_path,monkeypatch):
    # Exact independent F1 probe; a consumed earlier slot remains required.
    f,o=fixture(tmp_path);K.run_generated(f,o,stop_after='01_sources');original=K.headers_and_hashes
    def remove(*args):
        result=original(*args)
        (o/'attempt_1.json').unlink();(o/'attempt_1_end.json').unlink()
        return result
    monkeypatch.setattr(K,'headers_and_hashes',remove)
    with pytest.raises((OSError,ValueError)):K.run_generated(f,o,resume=True)
    assert (o/'attempt_2.json').exists() and not (o/'attempt_2_end.json').exists()


def test_database_inplace_change_after_hash_refuses_completion(tmp_path,monkeypatch):
    # Exact independent F2 probe: same inode, different content at publication.
    f,o=fixture(tmp_path);original=K.Audit.write_json
    def change(self,n,value):
        if n=='attempt_1_end.json' and value['status']=='complete':
            with sqlite3.connect(o/'identity.sqlite') as db:db.execute('UPDATE members SET n_views=n_views+10 WHERE capture_id=10')
        return original(self,n,value)
    monkeypatch.setattr(K.Audit,'write_json',change)
    with pytest.raises(ValueError,match='final database state changed'):K.run_generated(f,o)
    assert not (o/'attempt_1_end.json').exists()


@pytest.mark.parametrize('artifact',['summary.json','identity.sqlite'])
def test_inplace_change_after_end_writer_is_seen_by_final_readback(tmp_path,monkeypatch,artifact):
    f,o=fixture(tmp_path);original=K.Audit.write_json
    def change(self,n,value):
        result=original(self,n,value)
        if n=='attempt_1_end.json':
            if artifact=='identity.sqlite':
                with sqlite3.connect(o/artifact) as db:db.execute('UPDATE members SET n_views=n_views+10 WHERE capture_id=10')
            else:
                p=o/artifact;data=json.loads(p.read_text());data['counts']['captures']+=1;p.write_text(json.dumps(data))
        return result
    monkeypatch.setattr(K.Audit,'write_json',change)
    with pytest.raises(ValueError,match='changed'):K.run_generated(f,o)
    # Retain failed publication evidence; never overwrite its immutable end.
    assert (o/'attempt_1_end.json').exists()


def test_database_changes_during_single_hash_refuse(tmp_path,monkeypatch):
    f,o=fixture(tmp_path);original=K.os.pread;target=[];seal=K.Audit.seal_database;changed=[]
    def remember(self):
        result=seal(self);target.append(self.database_fd);return result
    def change(fd,n,offset):
        data=original(fd,n,offset)
        if target and fd==target[0] and data and not changed:
            changed.append(True)
            with sqlite3.connect(o/'identity.sqlite') as db:db.execute('UPDATE members SET n_views=n_views+10 WHERE capture_id=10')
        return data
    monkeypatch.setattr(K.Audit,'seal_database',remember);monkeypatch.setattr(K.os,'pread',change)
    with pytest.raises(ValueError,match='final database state changed'):K.run_generated(f,o)
    assert changed and not (o/'attempt_1_end.json').exists()


def test_single_database_hash_and_all_receipt_readback_are_charged(tmp_path,monkeypatch):
    f,o=fixture(tmp_path);original=K.os.pread;seal=K.Audit.seal_database;target=[];db_bytes=[];seen=[];read=K.Audit.read_receipt
    def remember(self):
        result=seal(self);target.append(self.database_fd);return result
    def count(fd,n,offset):
        data=original(fd,n,offset)
        if target and fd==target[0]:db_bytes.append(len(data))
        return data
    def record(self,name):
        result=read(self,name);seen.append(name);return result
    monkeypatch.setattr(K.Audit,'seal_database',remember);monkeypatch.setattr(K.os,'pread',count)
    monkeypatch.setattr(K.Audit,'read_receipt',record)
    result=K.run_generated(f,o)
    assert result['status']=='complete' and sum(db_bytes)==(o/'identity.sqlite').stat().st_size
    required={'generation.json','census_generation.json','summary.json','attempt_1.json','attempt_1_end.json'}
    assert required<=set(seen) and seen.count('attempt_1_end.json')==2
    assert result['publication_costs']['hash_bytes']>result['end']['costs']['hash_bytes']
    assert result['publication_costs']['io']['rchar']>=result['end']['costs']['io']['rchar']
    assert result['publication_costs']['projected_passes']=={r:1 for r in K.TYPES}


def test_safe_checkpoint_end_deletion_also_refuses(tmp_path,monkeypatch):
    f,o=fixture(tmp_path);original=K.Audit.write_json
    def remove(self,n,value):
        result=original(self,n,value)
        if n=='attempt_1_end.json':(o/n).unlink()
        return result
    monkeypatch.setattr(K.Audit,'write_json',remove)
    with pytest.raises((OSError,ValueError)):K.run_generated(f,o,stop_after='01_sources')
