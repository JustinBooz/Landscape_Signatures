"""Generated metadata, producer-shaped views and independent header/range oracles."""
from pathlib import Path
import copy
import hashlib
import json
import os
import sqlite3
import struct
import subprocess
import sys
import zipfile
from unittest import mock

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from . import reconstruction_preflight as P
from . import test_visual_exposure as T


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class Fixture:
    def __init__(self,root):
        self.root=Path(root);self.marker='generated:exposure';self.paths={};self.records=[]
        self.primary=[(1<<63)|1,(1<<63)|1,(1<<64)-1,1<<2,(1<<4)|(1<<5),1,1<<63,7,0,3]
        for g in range(10):
            r=T.row(g,track=3 if g==9 else 0,own=g!=8,canonical=g!=8,n=2 if g!=8 else 0,
                    city='biel' if g<4 else 'zurich')
            usable=self.primary[g] & ~(1<<4) if g==4 else self.primary[g]
            source='mapillary_vistas' if g in (4,5) else 'google'
            # Use the exact existing source dictionary, not invented numeric codes.
            if source not in P.A.SOURCE_NAMES:source=P.A.SOURCE_NAMES[2]
            for a in ('r','k'):
                r[a+'__retained_bits']=f'{self.primary[g]:016x}';r[a+'__usable_bits']=f'{usable:016x}';r[a+'__n_usable']=usable.bit_count()
                r[a+'__source_code']=P.A.SOURCE_NAMES.index(source);r[a+'__view_slot']='face'+str(g)
            for a in ('vr','vk'):
                if r[a+'__global_index'] is not None:r[a+'__usable_bits']=f'{usable:016x}';r[a+'__n_usable']=usable.bit_count()
            r['o__source']=r['p__source']=source
            if g==3:
                for a in ('r','k','c','vr','vk'):r[a+'__capture_id']=100
                for a in ('c','g','vr','vk'):r[a+'__group_id']=200
            self.records.append(r)
        self.c0,_,self.counts=T.fixture(self.root,self.records);self.paths['c0']=self.c0
        self.parts=[];self.ptr=[0]
        for g in range(10):
            for cell in range(64):self.ptr.append(self.ptr[-1]+(0 if cell==4 else 1+(g+cell)%3))
        self.ptr=np.array(self.ptr,dtype='<i8');self.invalid=np.array([0,0,1<<63,0,0,0,0,0,(1<<64)-1,0],dtype='<u8')
        roots=[self.root/'drive0',self.root/'drive1']
        for p in roots:p.mkdir()
        self.index={}
        for n,stem in enumerate(('a','b','c','d','e')):
            folder=roots[n%2];self.index[stem]=str(folder)
            p=dict(stem=stem,row_start=n*2,row_end=n*2+2,token_start=n*128,token_end=n*128+128,
                   nnz_start=int(self.ptr[n*128]),nnz_end=int(self.ptr[n*128+128]));self.parts.append(p)
            q=folder/(stem+'.vitl.patch8x8_1024.pt');self.archive(q,1024*(n+1));self.paths['dense:'+stem]=q
            missing=folder/(stem+'.vitl.rows.json');missing.write_text(json.dumps(dict(contract=P.CONTRACT,rows=2,n_done=1 if n==1 else 2,n_missing=int(n==1),missing_rows=[1] if n==1 else [])))
            self.paths['missing:'+stem]=missing
        for key,arr in [('primary',np.array(self.primary,dtype='<u8')),('invalid',self.invalid),('indptr',self.ptr)]:
            path=self.root/(key+'.npy');np.save(path,arr);self.paths[key]=path
        params=self.root/'params.pt';self.archive(params,2048);self.paths['parameters']=params
        layout=self.root/'layout.json';layout.write_text(json.dumps(dict(rows=10,tokens=640,nnz=int(self.ptr[-1]),index_dtype='uint16',value_dtype='float16_bits_uint16',pointer_dtype='int64',parts=self.parts)));self.paths['layout']=layout
        index=self.root/'index.json';index.write_text(json.dumps(self.index));self.paths['index']=index
        complete=self.root/'complete.json';self.paths['complete']=complete;self.complete()
        with sqlite3.connect(self.c0) as db:
            for name,typ in [('embedding_file','TEXT'),('row_index_in_file','INTEGER'),('sample_key','TEXT'),('image_type','TEXT'),('array_row','INTEGER')]:db.execute('ALTER TABLE observations ADD COLUMN '+name+' '+typ)
            db.execute('ALTER TABLE captures ADD COLUMN capture_key TEXT');db.execute('ALTER TABLE groups_native ADD COLUMN group_key TEXT')
            for g in range(10):
                db.execute('UPDATE observations SET embedding_file=?,row_index_in_file=?,sample_key=?,image_type=?,array_row=? WHERE global_index=?',
                           (chr(ord('a')+g//2)+'.pt',g%2,'generated-key-'+str(g),'img',9000+g,g))
            db.execute("UPDATE captures SET capture_key='generated-capture-'||capture_id")
            db.execute("UPDATE groups_native SET group_key='generated-group-'||group_id")
            for name,kind in P.V.PROTECTION_KINDS.items():db.execute('DROP '+kind.upper()+' '+name)
            db.execute('CREATE TABLE match_keys(global_index INTEGER PRIMARY KEY,canonical_global_index INTEGER,coordinate_status TEXT)')
            db.execute("INSERT INTO match_keys SELECT global_index,global_index,'same_500m_block' FROM observations")
            db.execute('CREATE TABLE policies(purpose TEXT PRIMARY KEY,membership_rule TEXT,prior_access TEXT,claims_freeze_sha256 TEXT,feature_access_authorized INTEGER)')
            db.executemany('INSERT INTO policies VALUES (?,?,?,?,?)',[(p,'unknown_closed','no_marker','a'*64,0) for p in P.PURPOSES])
            db.execute('CREATE TABLE biel_links(global_index INTEGER,unit_id TEXT,match_field TEXT,PRIMARY KEY(global_index,unit_id,match_field))')
            db.executemany('INSERT INTO biel_links VALUES (?,?,?)',[(0,'generated-a','native_global_index'),(0,'generated-b','source_capture_group')])
            db.execute("CREATE VIEW geographic_reservations AS SELECT global_index,'not_member_no_access_grant' reservation FROM observations")
            db.execute("CREATE VIEW identity_exposures AS SELECT global_index,unit_id,CASE WHEN unit_id='generated-a' THEN 'train' ELSE 'test' END split FROM biel_links")
            db.execute("CREATE VIEW geographic_exposures AS SELECT global_index,'native' coordinate_basis,'train' split FROM observations UNION ALL SELECT global_index,'capture_raw','test' FROM observations")
            db.execute("CREATE VIEW protected_memberships AS SELECT o.global_index,p.purpose,CASE WHEN p.purpose IN ('source_transfer','language','local_extensions') THEN 'unknown_closed' ELSE 'not_member_no_access_grant' END membership,p.prior_access,p.claims_freeze_sha256,0 feature_access_authorized FROM observations o CROSS JOIN policies p")
        core=self.root/'core_output';T.run(self.c0,core,self.counts)
        self.paths.update(core=core/'exposure.parquet',core_end=core/'attempt_1_end.json',core_summary=core/'summary.json')
        self.receipt=self.root/'pack.json';self.repin()
    def archive(self,path,size,compression=zipfile.ZIP_STORED):
        with zipfile.ZipFile(path,'w',compression=compression) as z:
            z.writestr('archive/data.pkl',b'GENERATED_INVALID_PICKLE_MUST_NEVER_BE_DESERIALIZED')
            z.writestr('archive/byteorder',b'little');z.writestr('archive/version',b'3\n')
            z.writestr('archive/data/0',b'G'*size);z.writestr('archive/data/1',b'Q'*128)
    def complete(self):
        self.paths['complete'].write_text(json.dumps(dict(complete=True,rows=10,tokens=640,nnz=int(self.ptr[-1]),layout_sha256=sha(self.paths['layout']),products={str(self.paths['indptr']):sha(self.paths['indptr'])})))
    def repin(self):
        self.pack=dict(version='c1_generated_metadata_pack_v1',scope='generated_fixture_only',fixture_id=self.marker,counts=self.counts,
                       files={k:dict(stat=P.N.ident(p),parent_mount=P.M.mount_binding(p.parent,True),sha256=sha(p),generated_fixture_id=self.marker) for k,p in self.paths.items()})
        self.receipt.write_text(json.dumps(self.pack));self.receipt_sha=sha(self.receipt)
    def run(self,name='result',**kw):
        return P.run_generated(self.receipt,self.receipt_sha,self.root/name,population_contract='generated_panel_exact_roster',
                               capture_mass_policy='explicit_equal_unit_mass_per_selected_capture',**kw)
    def remake_core(self):
        core=self.root/'core_revised';T.run(self.c0,core,self.counts)
        self.paths.update(core=core/'exposure.parquet',core_end=core/'attempt_1_end.json',core_summary=core/'summary.json');self.repin()


def proposal(f,name='result'):return json.loads((f.root/name/'proposal.json').read_text())


def test_complete_known_answer_metadata_support_ranges(tmp_path):
    f=Fixture(tmp_path);before={k:sha(p) for k,p in f.paths.items()};end=f.run();p=proposal(f)
    assert end['status']=='complete' and end['feature_access_authorized'] is False
    assert [r['global_index'] for r in p['roster']]==[0,1,6,7,4,5,3,2]
    by_g={r['global_index']:r for r in p['roster']}
    assert all(r['compact_array_row']==9000+r['global_index'] for r in p['roster'])
    assert p['selection']['files']==['a.pt','d.pt','c.pt','b.pt'] and p['selection']['repeat_capture_present']
    assert by_g[3]['dense_present'] is False and by_g[5]['dense_present'] is True
    assert by_g[4]['nnz_per_cell'][4]==0 and by_g[4]['primary_bits']&(1<<4)
    assert by_g[6]['primary_bits']==1<<63
    assert len(p['protection_packet']['protected_memberships'])==40
    assert {r['split'] for r in p['protection_packet']['identity_exposures']}=={'train','test'}
    assert len(p['protection_packet']['geographic_exposures'])==16
    assert all(r['purpose_access']=='closed' for r in p['roster'])
    allc=p['censuses']['all_original_cells']['result'];primary=p['censuses']['frozen_primary_mask']['result']
    assert allc['token_counts']==dict(declared=512,observed=448,missing=64)
    expected=sum(x.bit_count() for x in f.primary[:8]);assert primary['token_counts']==dict(declared=expected,observed=expected-1,missing=1)
    assert primary['totals']['requested']==dict(numerator=7,denominator=1)
    assert primary['totals']['missing']==dict(numerator=1,denominator=2)
    assert primary['images'][0]['weights']['capture'][0]==.25 and primary['images'][6]['weights']['capture'][2]==.5
    assert all(p['censuses'][k]['complete_result_sha256']==P.digest(p['censuses'][k]['result']) for k in p['censuses'])
    events=p['range_audit'];ptr=[r for r in events if r['kind']=='selected_image_csr_pointers']
    assert len(ptr)==8 and sum(r['bytes'] for r in ptr)==4160
    assert sum(r['bytes'] for r in events if r['kind']=='selected_mask_uint64')==128
    assert all(not r['tensor_values_interpreted'] and not r['feature_arrays_materialized'] and not r['pickle_deserialized'] for r in p['headers'].values())
    assert end['costs']['core_reconciled_rows']==end['costs']['c0_reconciled_rows']==10
    assert end['costs']['dense_stat_paths']==4
    assert {k:sha(p) for k,p in f.paths.items()}==before


def test_no_tensor_or_pickle_loader(tmp_path):
    f=Fixture(tmp_path)
    import pickle
    with mock.patch.object(pickle,'loads',side_effect=AssertionError('pickle forbidden')),mock.patch.object(np,'load',side_effect=AssertionError('array loader forbidden')):
        assert f.run()['status']=='complete'


def test_exact_metadata_range_allowlist(tmp_path):
    f=Fixture(tmp_path);budget=P.Budget(tmp_path);files=P.Files(f.pack,budget)
    try:
        files.allow('primary',128,8,'selected_mask_uint64')
        assert struct.unpack('<Q',files.read('primary',128,8,'selected_mask_uint64'))[0]==f.primary[0]
        for args in [('primary',136,8,'selected_mask_uint64'),('primary',128,16,'selected_mask_uint64'),('parameters',0,4,'tensor_value')]:
            with pytest.raises(ValueError,match='unapproved'):files.read(*args)
        with pytest.raises(ValueError,match='outside physical'):files.allow('primary',10**12,8,'metadata')
    finally:files.close()


def test_readonly_snapshot_allows_temp_but_no_persistent_writes(tmp_path):
    f=Fixture(tmp_path);plan=P.V.make_plan(f.c0,tmp_path,'generated_fixture',f.counts,sha(f.c0),f.marker);budget=P.Budget(tmp_path)
    with_snapshot=P.V.Snapshot(plan,budget)
    try:
        with_snapshot.db.execute('PRAGMA query_only=OFF');with_snapshot.db.execute('CREATE TEMP TABLE local_test(x INTEGER)')
        with_snapshot.db.execute('INSERT INTO local_test VALUES (1)')
        with pytest.raises(sqlite3.OperationalError,match='readonly'):with_snapshot.db.execute('DELETE FROM observations')
    finally:with_snapshot.close()


@pytest.mark.parametrize('change,match',[
    ('missing_duplicate','incomplete dense'),('missing_truncated','incomplete dense'),('missing_wrong_rows','original row contract'),
    ('wrong_mask','primary/C0'),('bad_pointer','selected CSR'),('bad_boundary','boundary differs'),('wrong_dtype','dtype/shape'),
    ('zip_deflate','unsupported ZIP'),('zip_pickle_missing','single Torch'),('zip_unknown_member','unknown Torch')])
def test_invalid_metadata_refuses_without_proposal(tmp_path,change,match):
    f=Fixture(tmp_path)
    if change.startswith('missing_'):
        path=f.paths['missing:b'];m=json.loads(path.read_text())
        if change=='missing_duplicate':m.update(missing_rows=[1,1],n_missing=2,n_done=0)
        elif change=='missing_truncated':m.update(n_missing=2,n_done=0)
        else:m.update(rows=3,n_done=2)
        path.write_text(json.dumps(m))
    elif change=='wrong_mask':
        a=np.array(f.primary,dtype='<u8');a[0]=2;np.save(f.paths['primary'],a)
    elif change in ('bad_pointer','bad_boundary'):
        a=f.ptr.copy();a[3]=-1 if change=='bad_pointer' else a[3]
        if change=='bad_boundary':a[0]=1
        np.save(f.paths['indptr'],a);f.complete()
    elif change=='wrong_dtype':np.save(f.paths['primary'],np.array(f.primary,dtype='<u8').view('<i8'))
    elif change=='zip_deflate':f.archive(f.paths['dense:a'],1024,zipfile.ZIP_DEFLATED)
    elif change=='zip_pickle_missing':
        with zipfile.ZipFile(f.paths['parameters'],'w') as z:z.writestr('archive/data/0',b'G')
    elif change=='zip_unknown_member':
        with zipfile.ZipFile(f.paths['parameters'],'a') as z:z.writestr('archive/foreign',b'G')
    f.repin()
    with pytest.raises(ValueError,match=match):f.run()
    assert not (tmp_path/'result/proposal.json').exists()
    assert json.loads((tmp_path/'result/attempt_1_end.json').read_text())['status']=='failed_closed'


def test_core_row_tamper_rejected_before_candidates(tmp_path):
    f=Fixture(tmp_path);p=f.paths['core'];data=bytearray(p.read_bytes());data[10]^=1;p.write_bytes(data);f.repin()
    with pytest.raises(ValueError,match='table receipt identity'):f.run()
    assert not (tmp_path/'result/proposal.json').exists()


def test_core_c0_mismatch_before_candidate_filter(tmp_path):
    f=Fixture(tmp_path)
    with sqlite3.connect(f.c0) as db:db.execute("UPDATE captures SET capture_track=3 WHERE capture_id=100")
    f.repin()
    with pytest.raises(ValueError,match='dictionary/source/closure'):f.run()


def test_actual_entry_and_scope_closed_before_reads(tmp_path):
    with mock.patch.object(P.V,'small',side_effect=AssertionError('must not read')):
        with pytest.raises(ValueError,match='disabled'):P.run_actual('/not/a/source')
    f=Fixture(tmp_path);f.pack['scope']='actual_c0_metadata';f.receipt.write_text(json.dumps(f.pack))
    with pytest.raises(ValueError,match='disabled'):P.run_generated(f.receipt,sha(f.receipt),tmp_path/'result',population_contract='x',capture_mass_policy='explicit_equal_unit_mass_per_selected_capture')
    assert not (tmp_path/'result').exists()


@pytest.mark.parametrize('field',['population_contract','capture_mass_policy'])
def test_no_default_population_or_weights(tmp_path,field):
    f=Fixture(tmp_path);kw=dict(population_contract='x',capture_mass_policy='explicit_equal_unit_mass_per_selected_capture');kw[field]=''
    with pytest.raises(ValueError,match='explicit'):P.run_generated(f.receipt,f.receipt_sha,tmp_path/'result',**kw)
    assert not (tmp_path/'result').exists()


def test_exact_generated_marker_and_input_ownership(tmp_path):
    f=Fixture(tmp_path);f.pack['files']['parameters']['generated_fixture_id']='generated:foreign';f.receipt.write_text(json.dumps(f.pack))
    with pytest.raises(ValueError,match='per-source'):P.run_generated(f.receipt,sha(f.receipt),tmp_path/'result',population_contract='x',capture_mass_policy='explicit_equal_unit_mass_per_selected_capture')
    assert not (tmp_path/'result').exists()


def test_source_output_alias_refused_before_write(tmp_path):
    f=Fixture(tmp_path);before=f.c0.read_bytes()
    with pytest.raises(ValueError):P.run_generated(f.receipt,f.receipt_sha,f.c0,population_contract='x',capture_mass_policy='explicit_equal_unit_mass_per_selected_capture')
    assert f.c0.read_bytes()==before


def test_deterministic_nomination_exact_byte_ceiling():
    candidates=[]
    for n in range(5):
        for j in range(2):candidates.append(dict(global_index=2*n+j,capture_id=2*n+j,embedding_file=f'{n}.pt',root_path=str(n%2),city=str(n%2),source=str(n)))
    sizes={'0.pt':1<<30,'1.pt':1<<30,'2.pt':1<<30,'3.pt':3<<30,'4.pt':4<<30}
    rows,info=P.nominate(candidates,sizes)
    assert info['files']==['0.pt','1.pt','2.pt'] and info['dense_bytes']==3<<30 and len(rows)==6
    assert info['omitted_candidate_strata']['source']==['3','4']
    with pytest.raises(ValueError,match='no dense file fits'):P.nominate(candidates,{k:4<<30 for k in sizes})


def test_nomination_coverage_uses_only_two_retained_rows():
    candidates=[dict(global_index=i,capture_id=i,embedding_file='a.pt',root_path='r',city='a' if i<2 else 'b',source='s') for i in range(3)]
    candidates += [dict(global_index=4,capture_id=4,embedding_file='b.pt',root_path='r',city='b',source='s')]
    rows,info=P.nominate(candidates,{'a.pt':1,'b.pt':2})
    assert [r['global_index'] for r in rows]==[0,1,4] and info['covered']['city']==['a','b']


def test_failure_claim_and_retry_preserved(tmp_path):
    f=Fixture(tmp_path)
    with mock.patch.object(P,'zip_header',side_effect=KeyboardInterrupt('generated interruption')):
        with pytest.raises(KeyboardInterrupt):f.run()
    out=tmp_path/'result';assert (out/'attempt_1.json').exists()
    prior={p.name:sha(p) for p in out.iterdir()}
    with pytest.raises(ValueError,match='fresh disjoint'):f.run()
    assert prior=={p.name:sha(p) for p in out.iterdir()}


def test_process_read_ceiling_is_enforced(tmp_path):
    b=P.Budget(tmp_path);fake=dict(b.io,rchar=b.io['rchar']+P.LIMITS['process_rchar']+1)
    with mock.patch.object(P.A.Audit,'io_counters',return_value=fake):
        with pytest.raises(ValueError,match='read-character'):b.guard()


def test_non_nominated_identity_is_validated_before_filter(tmp_path):
    f=Fixture(tmp_path)
    with sqlite3.connect(f.c0) as db:db.execute('UPDATE observations SET row_index_in_file=999 WHERE global_index=9')
    f.remake_core()
    with pytest.raises(ValueError,match='native/global/shard-local'):f.run()
    assert not (tmp_path/'result/proposal.json').exists()


def test_wrong_core_label_with_rebound_hash_still_rejected(tmp_path):
    f=Fixture(tmp_path);p=f.paths['core'];table=pq.read_table(p);rows=table.to_pylist();rows[0]['fit_direct']=0
    pq.write_table(pa.Table.from_pylist(rows,schema=table.schema),p,compression='zstd')
    logical=hashlib.sha256()
    for row in rows:logical.update(P.N.encoded(row))
    bound=dict(stat=P.N.ident(p),sha256=sha(p),logical_rows_sha256=logical.hexdigest())
    for key in ('core_end','core_summary'):
        path=f.paths[key];value=json.loads(path.read_text());value['table']=bound;path.write_text(json.dumps(value))
    f.repin()
    with pytest.raises(ValueError,match='core/native exposure'):f.run()


@pytest.mark.parametrize('sql,match',[
    ("UPDATE observations SET image_uid='uid-0' WHERE global_index=9; UPDATE candidates SET image_uid='uid-0' WHERE global_index=9",'duplicate observation UID'),
    ('UPDATE match_keys SET canonical_global_index=1 WHERE global_index=0','canonical/protection closure'),
    ('DELETE FROM match_keys WHERE global_index=9','canonical/protection closure'),
    ("DROP VIEW geographic_reservations; CREATE VIEW geographic_reservations AS SELECT global_index,'not_member_no_access_grant' reservation FROM observations UNION ALL SELECT global_index,'unknown_closed' FROM observations WHERE global_index=9",'not one row'),
    ("DROP VIEW geographic_reservations; CREATE VIEW geographic_reservations AS SELECT CASE WHEN global_index=9 THEN 999 ELSE global_index END global_index,'not_member_no_access_grant' reservation FROM observations",'not one row'),
    ("DROP VIEW protected_memberships; CREATE TABLE protected_memberships(x INTEGER)",'producer kind')])
def test_protection_and_namespace_joins_before_selection(tmp_path,sql,match):
    f=Fixture(tmp_path)
    with sqlite3.connect(f.c0) as db:db.executescript(sql)
    f.remake_core()
    with pytest.raises(ValueError,match=match):f.run()


def test_output_directory_replacement_refuses_followup_writes(tmp_path):
    f=Fixture(tmp_path);original=P.zip_header;changed=False
    def replace(files,key):
        nonlocal changed
        if not changed:
            changed=True;out=tmp_path/'result';out.rename(tmp_path/'original_result');out.mkdir()
        return original(files,key)
    with mock.patch.object(P,'zip_header',side_effect=replace):
        with pytest.raises(ValueError,match='output path'):f.run()
    assert list((tmp_path/'result').iterdir())==[]


def test_final_receipt_failure_and_failed_generation_reuse(tmp_path):
    f=Fixture(tmp_path);write=P.Output.write
    def fail(owner,name,value,limit=1<<20):
        if name=='attempt_1_end.json':raise OSError('generated final failure')
        return write(owner,name,value,limit)
    with mock.patch.object(P.Output,'write',new=fail):
        with pytest.raises(OSError,match='generated final'):f.run()
    result=tmp_path/'result';assert (result/'proposal.json').exists()
    assert json.loads((result/'attempt_1_end.json').read_text())['status']=='failed_closed'
    old={p.name:sha(p) for p in result.iterdir()}
    with pytest.raises(ValueError,match='fresh disjoint'):f.run()
    assert old=={p.name:sha(p) for p in result.iterdir()}


def test_complete_operation_forecast_prices_metadata_query_work():
    pack=dict(files=dict(c0=dict(stat=dict(bytes=735141888)),core=dict(stat=dict(bytes=48<<20))),counts=dict(observations=243517))
    f=P.operation_forecast(pack)
    assert f['io_allowance_bytes']==4095139840
    assert f['c0_rows_streamed_twice']==487034 and f['candidate_window_sort_input_rows_upper']==243517
    assert f['forecast_with_1_30_seconds']<600 and f['process_rchar_hard_boundary_bytes']==6<<30
    assert f['observed'] is False and f['automatic_retry_or_resume'] is False


def test_full_candidate_window_cardinality_bound():
    db=sqlite3.connect(':memory:');db.row_factory=sqlite3.Row
    db.executescript('''
CREATE TABLE observations(global_index INTEGER PRIMARY KEY,image_uid TEXT,embedding_file TEXT,row_index_in_file INTEGER,sample_key TEXT,image_type TEXT,source TEXT,array_row INTEGER);
CREATE TABLE candidates(global_index INTEGER PRIMARY KEY,city TEXT);
CREATE TABLE native_rows(global_index INTEGER PRIMARY KEY,canonical_row INTEGER,row_role INTEGER,capture_id INTEGER,view_slot TEXT,support_status INTEGER,retained_bits TEXT,usable_bits TEXT,n_usable INTEGER);
CREATE TABLE captures(capture_id INTEGER PRIMARY KEY,capture_key TEXT,group_id INTEGER,capture_track INTEGER,development_only INTEGER);
CREATE TABLE groups_native(group_id INTEGER PRIMARY KEY,group_key TEXT);
CREATE TABLE match_keys(global_index INTEGER PRIMARY KEY,coordinate_status TEXT);
CREATE TABLE reservation_source(global_index INTEGER PRIMARY KEY,reservation TEXT);
CREATE VIEW geographic_reservations AS SELECT * FROM reservation_source;
CREATE TEMP TABLE c1_core(global_index INTEGER PRIMARY KEY,fit_direct INTEGER);
CREATE TEMP TABLE c1_shards(stem TEXT PRIMARY KEY,root_path TEXT);
''')
    g=0
    for city in ('biel','zurich'):
        for source in P.A.SOURCE_NAMES:
            for root in ('r0','r1'):
                for shard in range(3):
                    stem=f'{city}_{source}_{root}_{shard}';db.execute('INSERT INTO c1_shards VALUES (?,?)',(stem,root))
                    for image in range(3):
                        g+=1
                        db.execute('INSERT INTO observations VALUES (?,?,?,?,?,?,?,?)',(g,str(g),stem+'.pt',image,str(g),'img',source,10000+g))
                        db.execute('INSERT INTO candidates VALUES (?,?)',(g,city))
                        db.execute('INSERT INTO native_rows VALUES (?,?,?,?,?,?,?,?,?)',(g,g,0,g,'front',0,'0000000000000001','0000000000000001',1))
                        db.execute('INSERT INTO captures VALUES (?,?,?,?,?)',(g,str(g),g,0,0))
                        db.execute('INSERT INTO groups_native VALUES (?,?)',(g,str(g)))
                        db.execute('INSERT INTO match_keys VALUES (?,?)',(g,'same_500m_block'))
                        db.execute('INSERT INTO reservation_source VALUES (?,?)',(g,'not_member_no_access_grant'))
                        db.execute('INSERT INTO c1_core VALUES (?,?)',(g,1))
    rows=[dict(r) for r in db.execute(P.CANDIDATES)]
    assert len(rows)==128 and len({r['embedding_file'] for r in rows})==64
    assert all(r['compact_array_row']!=r['global_index'] for r in rows)


def test_no_zero_primary_support_row_enters_fit_nomination(tmp_path):
    f=Fixture(tmp_path);f.run();p=proposal(f)
    assert 8 not in {r['global_index'] for r in p['candidates']}
    assert p['nomination_rule']['zero_primary_support_not_in_this_nomination'] is True
    assert p['nomination_rule']['sae_training_exposure_qualified'] is False


def test_source_file_replacement_during_header_is_rejected(tmp_path):
    f=Fixture(tmp_path);original=P.zip_header;changed=False
    def replace(files,key):
        nonlocal changed
        if not changed:
            changed=True;path=f.paths[key];new=path.with_suffix('.replacement');new.write_bytes(path.read_bytes());os.replace(new,path)
        return original(files,key)
    with mock.patch.object(P,'zip_header',side_effect=replace):
        with pytest.raises(ValueError,match='identity/mount'):f.run()


def test_source_hardlink_rejected(tmp_path):
    f=Fixture(tmp_path);os.link(f.paths['primary'],tmp_path/'outside_alias')
    with pytest.raises(ValueError,match='single-link'):f.run()


def test_outside_generated_pack_rejected_before_source_open(tmp_path):
    f=Fixture(tmp_path);f.pack['files']['parameters']['stat']['path']='/outside_generated_pack/params.pt'
    f.receipt.write_text(json.dumps(f.pack))
    with pytest.raises(ValueError,match='outside generated pack'):
        P.run_generated(f.receipt,sha(f.receipt),tmp_path/'result',population_contract='x',capture_mass_policy='explicit_equal_unit_mass_per_selected_capture')
    assert not (tmp_path/'result').exists()


def test_zip_local_header_extent_rejected(tmp_path):
    f=Fixture(tmp_path);path=f.paths['parameters'];raw=bytearray(path.read_bytes());raw[0:4]=b'NOPE';path.write_bytes(raw);f.repin()
    with pytest.raises(ValueError,match='local/central'):f.run()


def test_finite_pack_digest_before_open(tmp_path):
    f=Fixture(tmp_path)
    with pytest.raises(ValueError,match='receipt digest'):
        P.run_generated(f.receipt,'0'*64,tmp_path/'result',population_contract='x',capture_mass_policy='explicit_equal_unit_mass_per_selected_capture')
    assert not (tmp_path/'result').exists()


def test_source_change_during_result_publication_is_rejected(tmp_path):
    f=Fixture(tmp_path);write=P.Output.write
    def change(owner,name,value,limit=1<<20):
        result=write(owner,name,value,limit)
        if name=='proposal.json':
            path=f.paths['primary'];raw=bytearray(path.read_bytes());raw[-1]^=1;path.write_bytes(raw)
        return result
    with mock.patch.object(P.Output,'write',new=change):
        with pytest.raises(ValueError,match='identity/mount'):f.run()
    assert json.loads((tmp_path/'result/attempt_1_end.json').read_text())['status']=='failed_closed'


def test_published_proposal_replacement_before_end_refused(tmp_path):
    f=Fixture(tmp_path);write=P.Output.write
    def change(owner,name,value,limit=1<<20):
        if name=='attempt_1_end.json':
            path=tmp_path/'result/proposal.json';replacement=path.with_suffix('.replacement');replacement.write_bytes(path.read_bytes());os.replace(replacement,path)
        return write(owner,name,value,limit)
    with mock.patch.object(P.Output,'write',new=change):
        with pytest.raises(ValueError,match='proposal identity'):f.run()
    assert not (tmp_path/'result/attempt_1_end.json').exists()


def test_real_process_death_consumes_generation(tmp_path):
    f=Fixture(tmp_path)
    code="""import os,sys
from scripts.landscape_qualification.national import reconstruction_preflight as P
P.zip_header=lambda *a:os._exit(79)
P.run_generated(sys.argv[1],sys.argv[2],sys.argv[3],population_contract='generated_panel',capture_mass_policy='explicit_equal_unit_mass_per_selected_capture')
"""
    run=subprocess.run([sys.executable,'-c',code,str(f.receipt),f.receipt_sha,str(tmp_path/'result')],capture_output=True,timeout=30)
    assert run.returncode==79,run.stderr.decode()
    out=tmp_path/'result';assert (out/'attempt_1.json').exists() and not (out/'attempt_1_end.json').exists()
    before={p.name:sha(p) for p in out.iterdir()}
    with pytest.raises(ValueError,match='fresh disjoint'):f.run()
    assert before=={p.name:sha(p) for p in out.iterdir()}


def test_original_torch_container_headers_without_tensor_loading(tmp_path):
    import torch
    f=Fixture(tmp_path)
    torch.save(dict(W_dec=torch.zeros((7,5),dtype=torch.float32),b_dec=torch.ones(5,dtype=torch.float32)),f.paths['parameters'])
    torch.save(dict(q=torch.zeros((2,64,5),dtype=torch.int8),scale=torch.ones((2,64),dtype=torch.float16),
                    sample_keys=['generated-key-0','generated-key-1'],image_type=['img','img'],contract=P.CONTRACT,
                    row_contract='rows positionally identical to training_data_v2_7b/a.pt'),f.paths['dense:a'])
    f.repin()
    with mock.patch.object(torch,'load',side_effect=AssertionError('tensor loading forbidden')):f.run()
    p=proposal(f)
    assert p['headers']['parameters']['tensor_storages']==2 and p['headers']['dense:a']['tensor_storages']==2
    assert all(not h['pickle_deserialized'] for h in p['headers'].values())


def test_runtime_contract_rejected_before_source_read(tmp_path,monkeypatch):
    monkeypatch.setenv('OMP_NUM_THREADS','2')
    with mock.patch.object(P.V,'small',side_effect=AssertionError('source read forbidden')):
        with pytest.raises(ValueError,match='one-thread/no-GPU'):
            P.run_generated(tmp_path/'absent.json','0'*64,tmp_path/'out',population_contract='generated',
                            capture_mass_policy='explicit_equal_unit_mass_per_selected_capture')
    assert not (tmp_path/'out').exists()


@pytest.mark.parametrize('global_index',[0,3])
def test_selected_all_invalid_contradiction_fails_without_replacement(tmp_path,global_index):
    # Row 0 is present; row 3 is missing. Availability cannot excuse the
    # contradictory native supported/direct-fit identity in either case.
    f=Fixture(tmp_path);f.invalid[global_index]=P.W.ALL_CELLS
    np.save(f.paths['invalid'],f.invalid);f.repin()
    before={k:sha(p) for k,p in f.paths.items()}
    with pytest.raises(ValueError,match='all-invalid mask contradicts native no_patch_data'):
        f.run()
    out=tmp_path/'result'
    assert (out/'attempt_1.json').exists() and not (out/'proposal.json').exists()
    end=json.loads((out/'attempt_1_end.json').read_text())
    assert end['status']=='failed_closed' and end['complete'] is False
    assert all(end[k]==v for k,v in P.CLOSED.items())
    assert before=={k:sha(p) for k,p in f.paths.items()}
    with pytest.raises(ValueError,match='fresh disjoint'):f.run()


@pytest.mark.parametrize('invalid',[0,1<<63,((1<<64)-1)^1])
def test_partial_invalid_and_zero_code_support_remain_admitted(tmp_path,invalid):
    f=Fixture(tmp_path);f.invalid[4]=invalid
    np.save(f.paths['invalid'],f.invalid);f.repin();end=f.run();p=proposal(f)
    assert end['status']=='complete' and p['version']=='c1_metadata_preflight_v2'
    assert [r['global_index'] for r in p['roster']]==[0,1,6,7,4,5,3,2]
    row=next(r for r in p['roster'] if r['global_index']==4)
    assert row['invalid_bits']==invalid and row['support_status']==0 and row['dense_present'] is True
    assert row['primary_bits']==(1<<4)|(1<<5) and row['nnz_per_cell'][4]==0
    for policy,expected in [('all_original_cells',64),('frozen_primary_mask',2)]:
        census=p['censuses'][policy]['result'];image=census['images'][row['ordinal']]
        assert image['support_cells']==expected and image['observed_cells']==expected
        assert image['weights']['token'][4]==1.0 and image['weights']['capture'][4]>0
        assert census['totals']['requested']==dict(numerator=7,denominator=1)
        assert census['totals']['missing']==dict(numerator=1,denominator=2)
    assert len(p['protection_packet']['protected_memberships'])==40
    assert all(p[k]==v for k,v in P.CLOSED.items())


def test_actual_core_footer_envelope_precedes_decode():
    from types import SimpleNamespace
    def metadata(rows,groups):
        return SimpleNamespace(num_rows=rows,num_row_groups=len(groups),
            row_group=lambda i:SimpleNamespace(num_rows=groups[i][0],total_byte_size=groups[i][1]))
    P.core_envelope(metadata(8193,[(4096,700000),(4096,700000),(1,1024)]),8193)
    for m,rows in [(metadata(8193,[(8192,700000),(1,1024)]),8193),
                   (metadata(10,[(10,(1<<20)+1)]),10),
                   (metadata(10,[(5,100),(5,100)]),10),
                   (metadata(9,[(9,100)]),10)]:
        with pytest.raises(ValueError,match='row-group/count'):P.core_envelope(m,rows)
