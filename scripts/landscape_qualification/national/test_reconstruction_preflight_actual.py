"""Generated-only tests of the finite discovery-design validators."""
import copy
from unittest import mock

import pytest

from . import reconstruction_preflight_actual as A


def fixture():
    roots=('/generated/drive0','/generated/drive1');parts=[];index={};candidates=[];records={}
    for i,stem in enumerate(('a','b','c','d')):
        root=roots[i%2];index[stem]=root
        parts.append(dict(stem=stem,row_start=2*i,row_end=2*i+2,token_start=128*i,
                          token_end=128*i+128,nnz_start=128*i,nnz_end=128*i+128))
        for local in range(2):
            g=2*i+local
            candidates.append(dict(global_index=g,image_uid='uid-'+str(g),embedding_file=stem+'.pt',
                row_index_in_file=local,compact_array_row=9000+g,capture_id=100+g,group_id=200+g,
                canonical_global_index=g,city='biel' if i<2 else 'zurich',source='google',
                image_type='img',sample_key='sample-'+str(g),view_slot='face'+str(local),
                capture_key='capture-'+str(g),group_key='group-'+str(g),row_role=0,capture_track=0,
                support_status=0,n_usable=1,retained_bits='8000000000000001',usable_bits='8000000000000000',
                root_path=root,shard_rank=1,image_rank=local+1))
        path=root+'/'+stem+'.vitl.patch8x8_1024.pt'
        records[stem+'.pt']=dict(stat=dict(path=path,resolved=path,device=1+i%2,inode=10+i,
            bytes=1000+i,mtime_ns=1,ctime_ns=1),parent_mount=dict(device=1+i%2,inode=100+i%2,mount_id=10+i%2),regular_single_link=True)
    candidates.sort(key=lambda r:(r['city'],r['source'],r['root_path'],r['shard_rank'],r['image_rank']))
    layout=dict(rows=8,tokens=512,nnz=512,index_dtype='uint16',value_dtype='float16_bits_uint16',pointer_dtype='int64',parts=parts)
    complete=dict(complete=True,layout_sha256='a'*64,rows=8,tokens=512,nnz=512)
    return candidates,layout,complete,index,roots,records


def discovery(f):
    c,l,d,i,r,_=f
    return A.discovery_paths(c,l,d,i,'a'*64,roots=r)


def test_known_answer_has_no_io_and_keeps_scope_closed():
    f=fixture()
    with mock.patch('builtins.open',side_effect=AssertionError('no IO allowed')):
        d=discovery(f);n=A.nominate_bound(f[0],d,f[5]);ranges=A.range_design(n)
    assert d['candidates']==8 and len(d['paths'])==4
    assert n['selection']['files']==['a.pt','d.pt','b.pt','c.pt']
    assert len(n['rows'])==8 and ranges['mask_entry_bytes']==128
    assert ranges['csr_image_span_bytes']==4160 and ranges['csr_boundary_bytes_upper']==80
    assert ranges['reads_authorized'] is False and not ranges['coefficients_q_scale_decoder_pickle_or_norm_reads']
    for obj in (d,n,ranges):
        assert all(obj[k]==v for k,v in A.CLOSED.items())
    assert n['missing_ledger_content_hashes']=='not_observed'


@pytest.mark.parametrize('key,value',[
    ('global_index',True),('global_index',-1),('row_index_in_file',-1),('compact_array_row',None),
    ('capture_id',None),('image_uid',''),('sample_key',1),('view_slot',None),
    ('city','invented'),('source','invented'),('image_type','img3'),
    ('capture_track',False),('capture_track',3),('support_status',2),('row_role',1),
    ('canonical_global_index',1),('n_usable',0),('n_usable',2),('usable_bits','ffffffffffffffff'),
    ('embedding_file','../a.pt'),('embedding_file','other.pt'),('root_path','/unbound'),
    ('shard_rank',3),('image_rank',0)])
def test_invalid_candidate_cannot_derive_new_paths(key,value):
    f=fixture();f[0][0][key]=value
    with pytest.raises(ValueError):discovery(f)


def test_complete_index_and_order_required():
    f=fixture();del f[3]['d']
    with pytest.raises(ValueError,match='complete layout'):discovery(f)
    f=fixture();f[0].reverse()
    with pytest.raises(ValueError,match='query order'):discovery(f)
    f=fixture();f[0].append(copy.deepcopy(f[0][0]))
    with pytest.raises(ValueError,match='duplicate candidate'):discovery(f)


def full_boundary_fixture():
    seed=fixture();roots=seed[4];parts=[];index={};candidates=[];records={}
    for city in ('biel','zurich'):
        for source in A.P.A.SOURCE_NAMES:
            for root in roots:
                for rank in (1,2):
                    n=len(parts);stem=f'shard-{n:03d}';index[stem]=root
                    parts.append(dict(stem=stem,row_start=2*n,row_end=2*n+2,token_start=128*n,
                                      token_end=128*n+128,nnz_start=128*n,nnz_end=128*n+128))
                    for local in (0,1):
                        g=2*n+local;r=copy.deepcopy(seed[0][0]);r.update(global_index=g,
                            canonical_global_index=g,row_index_in_file=local,image_uid=f'uid-{g}',
                            compact_array_row=9000+g,capture_id=100+g,group_id=200+g,
                            capture_key=f'capture-{g}',group_key=f'group-{g}',view_slot=f'face{local}',
                            embedding_file=stem+'.pt',city=city,source=source,root_path=root,
                            shard_rank=rank,image_rank=local+1);candidates.append(r)
                    path=root+'/'+stem+'.vitl.patch8x8_1024.pt';rec=copy.deepcopy(seed[5]['a.pt'])
                    rec['stat'].update(path=path,resolved=path,inode=100+n,bytes=1000+n)
                    records[stem+'.pt']=rec
    candidates.sort(key=lambda r:(r['city'],r['source'],r['root_path'],r['shard_rank'],r['image_rank']))
    layout=dict(rows=128,tokens=8192,nnz=8192,index_dtype='uint16',value_dtype='float16_bits_uint16',pointer_dtype='int64',parts=parts)
    complete=dict(complete=True,layout_sha256='a'*64,rows=128,tokens=8192,nnz=8192)
    return candidates,layout,complete,index,roots,records


def test_exact_128_candidate_64_path_boundary_and_overflow():
    f=full_boundary_fixture();d=discovery(f)
    assert d['candidates']==128 and len(d['paths'])==64
    n=A.nominate_bound(f[0],d,f[5])
    assert len(n['rows'])==8 and len(n['selection']['files'])==4
    f[0].append(copy.deepcopy(f[0][0]))
    with pytest.raises(ValueError,match='finite nonempty candidate'):discovery(f)


def test_65_derived_names_refuse_even_below_128_row_cap():
    f=full_boundary_fixture();f[0][:]=[r for r in f[0] if r['image_rank']==1]
    f[1]['parts'].append(dict(stem='extra',row_start=128,row_end=130,token_start=8192,
                              token_end=8320,nnz_start=8192,nnz_end=8320))
    for d in (f[1],f[2]):d.update(rows=130,tokens=8320,nnz=8320)
    r=copy.deepcopy(f[0][0]);r.update(global_index=128,canonical_global_index=128,
        row_index_in_file=0,image_uid='uid-extra',embedding_file='extra.pt',image_rank=2)
    f[3]['extra']=r['root_path'];f[0].append(r)
    f[0].sort(key=lambda r:(r['city'],r['source'],r['root_path'],r['shard_rank'],r['image_rank']))
    with pytest.raises(ValueError,match='stat path ceiling'):discovery(f)


@pytest.mark.parametrize('change', ['missing','extra','alias_path','duplicate_inode','not_regular','bool_bytes','mount_device'])
def test_stat_binding_refuses_substitution(change):
    f=fixture();d=discovery(f);records=f[5]
    if change=='missing':records.pop('a.pt')
    elif change=='extra':records['e.pt']=copy.deepcopy(records['a.pt'])
    elif change=='alias_path':records['a.pt']['stat']['resolved']='/elsewhere'
    elif change=='duplicate_inode':records['c.pt']['stat']['inode']=records['a.pt']['stat']['inode']
    elif change=='not_regular':records['a.pt']['regular_single_link']=False
    elif change=='bool_bytes':records['a.pt']['stat']['bytes']=True
    else:records['a.pt']['parent_mount']['device']=9
    with pytest.raises(ValueError):A.nominate_bound(f[0],d,records)


def test_whole_file_size_cap_omits_but_never_truncates():
    f=fixture();f[5]['b.pt']['stat']['bytes']=(3<<30)+1
    n=A.nominate_bound(f[0],discovery(f),f[5])
    assert 'b.pt' not in n['selection']['files']
    assert all(r['embedding_file']!='b.pt' for r in n['rows'])
    assert n['selection']['dense_bytes']==1000+1002+1003


def test_candidate_metadata_cannot_change_after_path_derivation():
    f=fixture();d=discovery(f);f[0][0]['global_index']=99
    with pytest.raises(ValueError,match='metadata changed'):
        A.nominate_bound(f[0],d,f[5])


def test_costs_price_reopening_and_reconciliation_twice():
    c=A.cost_design(735141888,3180264)
    assert c['io_allowance_bytes']==3953685688
    assert c['forecast_with_1_30_seconds']==557.0843522262574
    assert c['forecast_fits_600s'] and c['forecast_fits_6gib_rchar']
    twice=A.cost_design(735141888,3180264,full_reconciliations=2)
    assert twice['io_allowance_bytes']==2*c['io_allowance_bytes']
    assert twice['forecast_with_1_30_seconds']==2*c['forecast_with_1_30_seconds']
    assert not twice['forecast_fits_600s'] and not twice['forecast_fits_6gib_rchar']


def test_actual_entry_refuses_before_any_open():
    with mock.patch('builtins.open',side_effect=AssertionError('actual IO forbidden')):
        with pytest.raises(ValueError,match='exact separately approved'):
            A.run_actual('/unread/actual.json',approved=True)

# End-to-end fixtures below use the real visual_exposure producer. No actual
# receipt's scope, marker or acquired flag is relabelled for execution.
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import numpy as np
from . import test_reconstruction_preflight as T


def prepare(f, name='operation'):
    f.repin(); pack=copy.deepcopy(f.pack)
    pack['files']={k:v for k,v in pack['files'].items() if not k.startswith(('dense:','missing:'))}
    core=Path(pack['files']['core']['stat']['path']).parent
    for key,filename in [('core_generation','generation.json'),('core_claim','attempt_1.json')]:
        path=core/filename
        pack['files'][key]=dict(A.V.small(path),parent_mount=A.M.mount_binding(path.parent,True),generated_fixture_id=f.marker)
    pack['roots']=sorted(set(f.index.values()))
    pack['root_bindings']={p:dict(identity=A.N.directory(p),mount=A.M.mount_binding(p,True)) for p in pack['roots']}
    path=f.root/('staged-'+name+'.json');path.write_bytes(A.N.encoded(pack));pb=A.V.small(path)
    admission=dict(version=A.VERSION,approved=True,approved_by='root',one_attempt=True,
        scope='generated_fixture_only',limits=A.cost_design(1,1)['full_operation_limits'],code=A.code_bindings(),
        runtime=A.runtime(),required_environment=A.V.REQUIRED_ENV,population_contract='generated:finite_c1_panel',
        capture_mass_policy='explicit_equal_unit_mass_per_selected_capture',output_name=name,output_parent=str(f.root),
        output_parent_mount=A.M.mount_binding(f.root,True),pack_binding=pb,generated_fixture_id=f.marker,
        actual_metadata_header_access_approved=False,**A.P.CLOSED)
    ap=f.root/('admission-'+name+'.json');ap.write_bytes(A.N.encoded(admission))
    return ap,A.V.small(ap),pack,admission


def local_worker(f, name='local'):
    ap,ab,pack,a=prepare(f,name);parent=f.root/name;parent.mkdir()
    # Generated in-process qualification invokes the identical worker, while
    # production actual entry is only via separately admitted supervisor.
    return A._worker(a,ab,pack,a['pack_binding'],parent/'worker',dict(generated_in_process_test=True))


def test_complete_generated_supervisor_and_unchanged_scientific_outputs(tmp_path):
    f=T.Fixture(tmp_path);old=f.run();oldp=json.loads((tmp_path/'result/proposal.json').read_text())
    ap,ab,_,_=prepare(f);end=A.run_generated(ap,ab['sha256'])
    assert end['status']=='complete' and end['exit_code']==0
    new=json.loads((tmp_path/'operation/worker/proposal.json').read_text())
    for k in ('selection','candidates','roster','protection_packet','complete_missing_ledgers','headers'):
        assert new[k]==oldp[k]
    # Population identifier is intentionally explicit; compare exact weight accounts.
    for policy in new['censuses']:
        x=new['censuses'][policy]['result'];y=oldp['censuses'][policy]['result']
        assert x['captures']==y['captures']
    assert new['actual_metadata_acquired'] is False
    assert end['child_peak_rss_bytes']<4<<30
    assert end['worker_artifacts']['attempt_1_end.json']
    with pytest.raises(ValueError,match='one attempt'):
        A.run_generated(ap,ab['sha256'])


def test_strict_core_wrappers_never_relabel_generated(tmp_path):
    f=T.Fixture(tmp_path);_,_,pack,_=prepare(f)
    objs=[json.loads(Path(pack['files'][k]['stat']['path']).read_text()) for k in ('core_end','core_summary','core_generation','core_claim')]
    A.core_chain(pack,*objs,actual=False)
    with pytest.raises(ValueError,match='scope/acquisition'):
        A.core_chain(pack,*objs,actual=True)
    files=A.Files(pack,A.P.Budget(tmp_path))
    try:
        with pytest.raises(ValueError,match='actual wrapper'):
            A.load_core_actual(files,None,None)
    finally:files.close()


@pytest.mark.parametrize('field',['claim_flattened','wrong_generation','summary_count','wrong_model','runtime','table_stat'])
def test_producer_receipt_schema_not_convenience_bindings(tmp_path,field):
    f=T.Fixture(tmp_path);_,_,pack,_=prepare(f)
    end,summary,generation,claim=[json.loads(Path(pack['files'][k]['stat']['path']).read_text()) for k in ('core_end','core_summary','core_generation','core_claim')]
    if field=='claim_flattened':end['claim']={'path':pack['files']['core_claim']['stat']['path'],'sha256':pack['files']['core_claim']['sha256']}
    elif field=='wrong_generation':claim['generation_sha256']='0'*64
    elif field=='summary_count':summary['rows']+=1
    elif field=='wrong_model':generation['plan']['model_id']='x'
    elif field=='runtime':generation['plan']['runtime']['pyarrow']='invented'
    else:end['table']['stat']['inode']+=1
    with pytest.raises(ValueError):A.core_chain(pack,end,summary,generation,claim,actual=False)


def test_one_snapshot_one_reconciliation_and_binding_precedes_headers(tmp_path):
    f=T.Fixture(tmp_path);events=[]
    original=A.Output.write;parse=A.P.npy_header
    def write(self,name,*args,**kwargs):
        result=original(self,name,*args,**kwargs);events.append(name);return result
    def header(*args,**kwargs):
        assert 'dynamic_sources.json' in events;return parse(*args,**kwargs)
    with mock.patch.object(A.V,'Snapshot',wraps=A.V.Snapshot) as snap, \
         mock.patch.object(A.P,'reconcile_core',wraps=A.P.reconcile_core) as reconcile, \
         mock.patch.object(A.Output,'write',write),mock.patch.object(A.P,'npy_header',header):
        local_worker(f)
    assert snap.call_count==reconcile.call_count==1


def test_dynamic_publication_failure_prevents_all_header_reads(tmp_path):
    f=T.Fixture(tmp_path);original=A.Output.write
    def fail(self,name,*args,**kwargs):
        if name=='dynamic_sources.json':raise OSError('generated publication failure')
        return original(self,name,*args,**kwargs)
    with mock.patch.object(A.Output,'write',fail),mock.patch.object(A.P,'npy_header',side_effect=AssertionError('header read forbidden')):
        with pytest.raises(OSError,match='publication'):local_worker(f)
    assert not (tmp_path/'local/worker/proposal.json').exists()


@pytest.mark.parametrize('key,start,size,kind',[
    ('primary',128,8,'selected_mask_uint64'),('indptr',128,520,'selected_image_csr_pointers'),
    ('parameters',0,30,'zip_local_header'),('core',1,1,'core_metadata_hash'),
    ('c0',0,8,'json_metadata'),('primary',0,10,'npy_header')])
def test_wrong_phase_cannot_self_register_ranges(tmp_path,key,start,size,kind):
    f=T.Fixture(tmp_path);_,_,pack,_=prepare(f);files=A.Files(pack,A.P.Budget(tmp_path))
    try:
        with pytest.raises(ValueError):files.take(key,start,size,kind)
        assert files.budget.metadata_bytes==0
    finally:files.close()


def test_exact_selected_range_cannot_read_other_row_or_payload(tmp_path):
    f=T.Fixture(tmp_path);original=A.P.selected_metadata;probes=[]
    def selected(files,*args,**kwargs):
        # No parsed header yet: both body and made-up ZIP offset are closed.
        for tup in [('primary',128+8*9,8,'selected_mask_uint64'),('dense:a',123,30,'zip_local_header')]:
            with pytest.raises(ValueError,match='unapproved'):files.take(*tup)
            probes.append(tup)
        result=original(files,*args,**kwargs)
        offset=files.offsets['primary']
        for tup in [('primary',offset+8*9,8,'selected_mask_uint64'),('indptr',files.offsets['indptr'],16,'csr_global_part_boundary'),('dense:e',0,10,'zip_footer_raw_window')]:
            with pytest.raises(ValueError,match='unapproved'):files.take(*tup)
            probes.append(tup)
        return result
    with mock.patch.object(A.P,'selected_metadata',selected):local_worker(f)
    assert len(probes)==5


@pytest.mark.parametrize('change',['all_invalid','missing_truncated','missing_drift'])
def test_selected_support_failures_do_not_replace_nomination(tmp_path,change):
    f=T.Fixture(tmp_path)
    if change=='all_invalid':
        bad=f.invalid.copy();bad[0]=(1<<64)-1;np.save(f.paths['invalid'],bad)
    if change=='missing_truncated':f.paths['missing:a'].write_text('{')
    original=A.Files.begin_selected
    def begin(self,*args):
        if change=='missing_drift':f.paths['missing:a'].write_text('{}')
        return original(self,*args)
    with mock.patch.object(A.Files,'begin_selected',begin):
        with pytest.raises((ValueError,json.JSONDecodeError)):local_worker(f)
    assert not (tmp_path/'local/worker/proposal.json').exists()


def test_missing_pinned_receipt_and_failed_reporting_stop(tmp_path):
    f=T.Fixture(tmp_path);original=A.P.selected_metadata
    def remove(files,*args,**kwargs):
        (files.budget.owner.path/'attempt_1.json').unlink()
        return original(files,*args,**kwargs)
    with mock.patch.object(A.P,'selected_metadata',remove),mock.patch.object(A.Output,'failure',side_effect=OSError('report unavailable')):
        with pytest.raises((ValueError,FileNotFoundError)):local_worker(f)
    assert not (tmp_path/'local/worker/proposal.json').exists()


def test_scope_rejection_and_static_inventory_no_dynamic_paths(tmp_path):
    f=T.Fixture(tmp_path);ap,ab,pack,a=prepare(f)
    with pytest.raises(ValueError,match='scope'):
        A.run_actual(ap,ab['sha256'])
    pack['files']['dense:unselected']=copy.deepcopy(pack['files']['parameters'])
    with pytest.raises(ValueError,match='exact static'):
        A.validate_pack(pack,tmp_path/'out',tmp_path,actual=False)


def test_namespace_failure_happens_before_candidate_stat(tmp_path):
    f=T.Fixture(tmp_path)
    with sqlite3.connect(f.c0) as db:db.execute("UPDATE observations SET row_index_in_file=99 WHERE global_index=9")
    f.remake_core()
    with mock.patch.object(A,'dynamic_sources',side_effect=AssertionError('candidate stat before complete namespace check')):
        with pytest.raises(ValueError,match='native/global/shard-local'):local_worker(f)


def test_candidate_overflow_happens_before_candidate_stat(tmp_path):
    f=T.Fixture(tmp_path)
    query='WITH RECURSIVE copies(n) AS (SELECT 0 UNION ALL SELECT n+1 FROM copies WHERE n<128) SELECT base.* FROM ('+A.P.CANDIDATES+') base CROSS JOIN copies LIMIT 129'
    with mock.patch.object(A.P,'CANDIDATES',query),mock.patch.object(A,'dynamic_sources',side_effect=AssertionError('stat after oversized query')):
        with pytest.raises(ValueError,match='candidate query exceeds'):local_worker(f)


def test_unselected_dense_and_missing_paths_are_never_opened(tmp_path):
    f=T.Fixture(tmp_path);opened=[];original=os.open
    forbidden={str(f.paths['dense:e']),str(f.paths['missing:e'])}
    def track(path,*args,**kwargs):
        if str(path) in forbidden:raise AssertionError('unselected source opened')
        opened.append(str(path));return original(path,*args,**kwargs)
    with mock.patch('os.open',track):local_worker(f)
    assert not set(opened)&forbidden


def test_output_replacement_cannot_receive_failure_receipt(tmp_path):
    f=T.Fixture(tmp_path);original=A.P.selected_metadata
    def replace(files,*args,**kwargs):
        p=files.budget.owner.path;p.rename(p.with_name('preserved_worker'));p.mkdir()
        return original(files,*args,**kwargs)
    with mock.patch.object(A.P,'selected_metadata',replace):
        with pytest.raises(ValueError,match='output'):local_worker(f)
    assert list((tmp_path/'local/worker').iterdir())==[]
    assert (tmp_path/'local/preserved_worker/dynamic_sources.json').exists()


def test_stranded_pending_is_preserved_and_never_second_temp(tmp_path):
    f=T.Fixture(tmp_path);original=A.P.selected_metadata
    def strand(files,*args,**kwargs):
        (files.budget.owner.path/'proposal.json.pending').write_text('GENERATED_INTERRUPTION')
        return original(files,*args,**kwargs)
    with mock.patch.object(A.P,'selected_metadata',strand):
        with pytest.raises(ValueError,match='pending'):local_worker(f)
    p=tmp_path/'local/worker'
    assert (p/'proposal.json.pending').read_text()=='GENERATED_INTERRUPTION'
    assert len(list(p.glob('*.pending')))==1 and not (p/'proposal.json').exists()


def test_subprocess_death_is_recorded_and_cannot_restart(tmp_path):
    f=T.Fixture(tmp_path);ap,ab,_,_=prepare(f);original=A.subprocess.Popen
    def killed(*args,**kwargs):
        child=original(*args,**kwargs);os.kill(child.pid,A.signal.SIGKILL);return child
    with mock.patch.object(A.subprocess,'Popen',killed):result=A.run_generated(ap,ab['sha256'])
    assert result['status']=='failed_closed' and result['exit_code']==-9
    assert (tmp_path/'operation/launch.json').exists()
    with pytest.raises(ValueError,match='one attempt'):A.run_generated(ap,ab['sha256'])


def test_supervisor_mount_loss_stops_child_even_when_reporting_fails(tmp_path):
    f=T.Fixture(tmp_path);ap,ab,_,_=prepare(f);original=A.subprocess.Popen;seen=[]
    def move(*args,**kwargs):
        child=original(*args,**kwargs);seen.append(child)
        out=tmp_path/'operation';out.rename(tmp_path/'preserved_operation');out.mkdir()
        return child
    with mock.patch.object(A.subprocess,'Popen',move):
        with pytest.raises(ValueError,match='mount drift'):A.run_generated(ap,ab['sha256'])
    assert seen[0].returncode is not None
    assert list((tmp_path/'operation').iterdir())==[]
    assert (tmp_path/'preserved_operation/launch.json').exists()


def test_derived_npy_and_zip_offsets_refuse_wrong_sequence(tmp_path):
    f=T.Fixture(tmp_path);_,_,pack,_=prepare(f);files=A.Files(pack,A.P.Budget(tmp_path))
    files.phase='selected';files.dynamic_bound=True
    try:
        for args in [('primary',10,128,'npy_header'),('parameters',0,100,'zip_central_directory'),
                     ('parameters',123,30,'zip_local_header'),('parameters',153,10,'zip_local_name_extra')]:
            with pytest.raises(ValueError,match='unapproved'):files.take(*args)
    finally:files.close()


def test_final_required_artifact_readback_detects_removal(tmp_path):
    f=T.Fixture(tmp_path);original=A.Output.write
    def deleted(self,name,*args,**kwargs):
        result=original(self,name,*args,**kwargs)
        if name=='attempt_1_end.json':(self.path/'proposal.json').unlink()
        return result
    with mock.patch.object(A.Output,'write',deleted):
        with pytest.raises((ValueError,FileNotFoundError)):local_worker(f)


def test_failure_reporting_cannot_double_charge_end_pending(tmp_path):
    f=T.Fixture(tmp_path);original=A.Output.write
    def strand(self,name,*args,**kwargs):
        if name=='proposal.json':
            (self.path/'proposal.json.pending').write_text('generated pending')
            raise OSError('generated partial write')
        return original(self,name,*args,**kwargs)
    with mock.patch.object(A.Output,'write',strand):
        with pytest.raises(OSError):local_worker(f)
    p=tmp_path/'local/worker'
    assert (p/'proposal.json.pending').exists() and (p/'attempt_1_end.json').exists()
    assert sum(x.stat().st_size for x in p.iterdir())<32<<20


def test_supervisor_observes_only_exact_publication_link_pair(tmp_path):
    owner=A.LaunchOutput(tmp_path/'outer',{'output_parent_mount':A.M.mount_binding(tmp_path,True)})
    try:
        w=owner.path/'worker';w.mkdir();pending=w/'generation.json.pending';pending.write_text('generated')
        os.link(pending,w/'generation.json')
        assert owner.check()==len('generated')
        (w/'generation.json').unlink();os.link(pending,tmp_path/'outside')
        with pytest.raises(ValueError,match='unowned worker hardlink'):owner.check()
    finally:owner.close()


def test_supervisor_deadline_failure_terminates_child(tmp_path):
    f=T.Fixture(tmp_path);ap,ab,_,_=prepare(f);children=[];original=A.subprocess.Popen
    def launch(*args,**kwargs):
        p=original(*args,**kwargs);children.append(p);return p
    with mock.patch.object(A.subprocess,'Popen',launch), \
         mock.patch.object(A,'process_usage',side_effect=TimeoutError('generated deadline')):
        result=A.run_generated(ap,ab['sha256'])
    assert result['status']=='failed_closed' and children[0].returncode is not None
    assert 'generated deadline' in result['termination_reason']


def test_extra_patch_root_binding_rejects_before_directory_stat(tmp_path):
    f=T.Fixture(tmp_path);_,_,pack,_=prepare(f)
    pack['root_bindings']['/unadmitted']=copy.deepcopy(next(iter(pack['root_bindings'].values())))
    with mock.patch.object(A,'check_roots',side_effect=AssertionError('unexpected path stat')):
        with pytest.raises(ValueError,match='exact patch root'):
            A.validate_pack(pack,tmp_path/'out',tmp_path,actual=False)


def test_supervisor_publication_counterpart_created_after_enumeration(tmp_path):
    owner=A.LaunchOutput(tmp_path/'outer',{'output_parent_mount':A.M.mount_binding(tmp_path,True)})
    original=Path.iterdir
    try:
        w=owner.path/'worker';w.mkdir();pending=w/'generation.json.pending';pending.write_text('generated')
        os.link(pending,w/'generation.json')
        def stale(path):
            if path==w:return iter([pending])
            return original(path)
        with mock.patch.object(Path,'iterdir',stale):assert owner.check()==len('generated')
    finally:owner.close()


def test_supervisor_publication_unlink_between_stat_and_counterpart(tmp_path):
    owner=A.LaunchOutput(tmp_path/'outer',{'output_parent_mount':A.M.mount_binding(tmp_path,True)})
    original=Path.lstat
    try:
        w=owner.path/'worker';w.mkdir();pending=w/'generation.json.pending';pending.write_text('generated')
        final=w/'generation.json';os.link(pending,final);old=final.lstat();pending.unlink();seen=[]
        def raced(path):
            if path==final and not seen:seen.append(True);return old
            return original(path)
        with mock.patch.object(Path,'lstat',raced):assert owner.check()==len('generated')
    finally:owner.close()
