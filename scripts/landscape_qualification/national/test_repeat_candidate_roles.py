"""Generated metadata only. Production row groups and outcomes are never opened."""
import hashlib

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from scripts.landscape_qualification.national import repeat_candidate_roles as M
from scripts.landscape_qualification.national import repeat_shared_support as U
from scripts.landscape_qualification.national import capture_availability as A


def fixture():
    big=9_007_199_254_740_993
    ids=[big+i for i in (1,2,3,4)]
    def cap(cid,gid,track,panel,dev,dev_sample):
        return dict(capture_id=cid,capture_key=f'mapillary:{cid}',group_id=gid,
                    population=True,capture_supported=True,capture_track=track,
                    development_only=dev,panel=panel,dev_sample=dev_sample,
                    dev_sample_rank=10 if dev_sample else -1,half=0,track_hash=track,
                    identity_stratum=0,source_code=2,coord_basis=0,n_supported_views=1,
                    sequence_id='recorded',creator_id=7)
    captures={ids[0]:cap(ids[0],10,0,False,False,True),
              ids[1]:cap(ids[1],10,0,False,False,False),
              ids[2]:cap(ids[2],20,1,False,False,False),
              ids[3]:cap(ids[3],30,0,True,True,False)}
    territories={ids[0]:dict(capture_id=ids[0],territory=0,role='train'),
                 ids[1]:dict(capture_id=ids[1],territory=0,role='train'),
                 ids[2]:dict(capture_id=ids[2],territory=1,role='validation'),
                 ids[3]:dict(capture_id=ids[3],territory=3,role='train')}
    def group(gid,mask,track,train):
        return dict(group_id=gid,territory_mask=mask,all_in_train=train,
                    unknown_member_coordinate=False,min_dist_reserved_m=100.0,
                    n_territories=1,capture_track=track)
    groups={10:group(10,1,0,True),20:group(20,2,1,False),30:group(30,8,0,True)}
    edges=np.array([(ids[0],ids[1],4.0,0,1,7,0,0,0,0),
                    (ids[0],ids[2],9.0,0,2,7,0,1,0,0),
                    (ids[1],ids[3],20.0,1,3,7,0,0,0,1)],dtype=U.EDGE_DTYPE)
    return edges,captures,territories,groups,['train','validation','challenge','train','train']


def test_exact_int64_join_preserves_all_candidates_and_role_distinctions():
    edges,captures,territories,groups,roles=fixture()
    endpoints,rows,summary=M.join_candidates(edges,captures,territories,groups,roles)
    assert summary['candidate_edges']==3 and summary['unique_endpoints']==4
    assert summary['dependence_group_relation']=={'same':1,'different':2}
    assert summary['capture_track_pairs_chronological']=={'fit|fit':2,'fit|selection':1}
    assert summary['dependence_group_by_capture_track']=={
        'same|fit|fit':1,'different|fit|selection':1,'different|fit|fit':1}
    assert summary['dependence_group_by_dev_sample_flags']=={
        'same|1|0':1,'different|1|0':1,'different|0|0':1}
    assert summary['panel_both']==0 and summary['dev_sample_both']==0
    assert summary['development_only_both']==0
    assert rows[0]['id_a']==edges['id_a'][0] and rows[0]['id_a']>2**53
    assert rows[0]['same_dependence_group'] and not rows[1]['same_dependence_group']
    assert rows[0]['dev_sample_a'] and not rows[0]['panel_a']
    assert rows[2]['panel_b'] and rows[2]['development_only_b']
    assert rows[2]['group_territory_mask_b']==8 and rows[2]['group_all_in_train_b']
    assert endpoints[rows[0]['id_a']]['capture_key']==f"mapillary:{rows[0]['id_a']}"


@pytest.mark.parametrize('change,match',[
    ('missing','missing or extra capture endpoint'),
    ('id_conflict','conflicting capture identity'),
    ('null_group','missing group_id'),
    ('track_conflict','edge/partition track conflict'),
    ('group_conflict','capture/group track conflict'),
    ('territory_conflict','capture territory/role conflict'),
    ('mask_conflict','capture territory absent from group mask'),
    ('panel_conflict','panel/development marker conflict'),
    ('development_conflict','panel/development marker conflict'),
    ('sample_rank_conflict','dev_sample/rank conflict'),
    ('negative_rank','dev_sample/rank conflict'),
])
def test_fail_closed_on_missing_or_conflicting_metadata(change,match):
    edges,captures,territories,groups,roles=fixture()
    cid=int(edges['id_a'][0])
    if change=='missing':del captures[cid]
    elif change=='id_conflict':captures[cid]['capture_id']+=1
    elif change=='null_group':captures[cid]['group_id']=None
    elif change=='track_conflict':
        captures[cid]['capture_track']=1
        captures[cid]['dev_sample']=False
        captures[cid]['dev_sample_rank']=-1
        captures[int(edges['id_b'][0])]['capture_track']=1
        groups[10]['capture_track']=1
    elif change=='group_conflict':groups[10]['capture_track']=1
    elif change=='territory_conflict':territories[cid]['role']='challenge'
    elif change=='mask_conflict':groups[10]['territory_mask']=2;groups[10]['all_in_train']=False
    elif change=='panel_conflict':captures[cid]['panel']=True
    elif change=='development_conflict':captures[cid]['development_only']=True
    elif change=='sample_rank_conflict':captures[cid]['dev_sample_rank']=-1
    elif change=='negative_rank':captures[cid]['dev_sample_rank']=-2
    with pytest.raises(A.Refusal,match=match):M.join_candidates(edges,captures,territories,groups,roles)


def test_generated_pinned_projection_refuses_duplicate_id_and_missing_endpoint(tmp_path):
    # Build the full declared partition schema with primitive generated values.
    fields={}
    for key,typ in M.TYPES['partition'].items():
        if key=='capture_id':values=[0,0]
        elif typ in ('string','large_string'):values=['x','x']
        elif typ=='bool':values=[False,False]
        elif typ.startswith('int'):values=[0,0]
        else:raise AssertionError(typ)
        arrow_type={'int8':pa.int8(),'int64':pa.int64(),'bool':pa.bool_(),
                    'string':pa.string()}[typ]
        fields[key]=pa.array(values,type=arrow_type)
    path=tmp_path/'partition.parquet'
    pq.write_table(pa.Table.from_pydict(fields),path)
    binding={'path':str(path),'bytes':path.stat().st_size,'mtime_ns':path.stat().st_mtime_ns,
             'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'rows':2,
             'columns':list(M.SOURCE['partition'][3])}
    with pytest.raises(A.Refusal,match='ordinal/duplicate conflict'):
        M._read_projected('partition',binding,np.array([0,1],np.int64),A.Guard(M.CAPS))
    fields['capture_id']=pa.array([0,1],type=pa.int64())
    pq.write_table(pa.Table.from_pydict(fields),path)
    binding.update(bytes=path.stat().st_size,mtime_ns=path.stat().st_mtime_ns,
                   sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    with pytest.raises(A.Refusal,match='missing candidate IDs'):
        M._read_projected('partition',binding,np.array([0,2],np.int64),A.Guard(M.CAPS))


def test_nonselected_fit_capture_may_have_nonnegative_development_rank():
    edges,captures,territories,groups,roles=fixture()
    cid=int(edges['id_b'][0])
    captures[cid]['dev_sample_rank']=1_000_000
    endpoints,_,_=M.join_candidates(edges,captures,territories,groups,roles)
    assert not endpoints[cid]['dev_sample']


def test_plan_is_inert(capsys):
    assert M.main(['--plan'])==0
    assert 'root-bound exact admission' in capsys.readouterr().out
    with pytest.raises(A.Refusal,match='root-bound admission required'):
        M.main(['--run'])
