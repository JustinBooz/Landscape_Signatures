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
        with pytest.raises(ValueError,match='staged binding proposal only'):
            A.run_actual('/unread/actual.json',approved=True)
