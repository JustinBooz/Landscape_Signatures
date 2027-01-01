"""Small identity/topology fixtures for candidate graph union; no national data."""
import json
from pathlib import Path
import sqlite3

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from pyproj import Transformer
import pytest

from scripts.landscape_qualification.national.bodily_graph_union import build,coord_ok,tags
from scripts.landscape_qualification.national.bodily_network_domain import AllRoadIndex
from scripts.landscape_qualification.national.national_network_graph import NODE_DTYPE, SEGMENT_DTYPE


def fixture(tmp_path, *, coordinate_conflict=False, tag_conflict=False,
            no_shared_segments=False, shared_node_conflict=False, unsorted_old_nodes=False):
    graph=tmp_path/'accepted'; graph.mkdir(parents=True)
    audit=tmp_path/'authority.sqlite'
    admission=tmp_path/'admission.json'
    admission.write_text(json.dumps({'candidate_only':True,
        'audit_segment_selection':'all_authority_segments','field_domain_adopted':False,
        'resource_limits':{'max_process_rss_bytes':10**12,
            'minimum_available_host_bytes':1,'max_new_disk_bytes':10**12,
            'mount_free_floor_bytes':1}}))
    lonlat={1:(8.0,47.0),2:(8.0001,47.0),3:(8.0002,47.0),4:(8.0003,47.0)}
    transformer=Transformer.from_crs(4326,2056,always_xy=True)
    xy={i:transformer.transform(*ll) for i,ll in lonlat.items()}
    nodes=np.zeros(3,dtype=NODE_DTYPE)
    for k,i in enumerate((1,2,4)):
        nodes[k]=(i,*xy[i],0)
    if shared_node_conflict:nodes[0]['x']+=0.1
    if unsorted_old_nodes:nodes=nodes[[1,0,2]]
    np.save(graph/'nodes.npy',nodes)
    segments=np.zeros(2,dtype=SEGMENT_DTYPE)
    for k,(way,u,v) in enumerate(((100,1,2),(400,2,4))):
        x0,y0=xy[u];x1,y1=xy[v]
        segments[k]=(way,0,u,v,(1,2,4).index(u),(1,2,4).index(v),x0,y0,x1,y1,
                     float(np.hypot(x1-x0,y1-y0)),2,0,b'',b'',b'')
    np.save(graph/'segments.npy',segments)
    rows=[]
    for way in (100,400):
        row={'way_id':way,'ordinal':0}
        row.update({k:None for k in ('highway','foot','access','sidewalk','footway','bridge','tunnel','layer','level','crossing')})
        row['highway']='residential'
        rows.append(row)
    pq.write_table(pa.Table.from_pylist(rows),graph/'segments.parquet')
    (graph/'manifest.json').write_text(json.dumps({'status':'complete','schema':'national_pedestrian_compact/2'}))
    db=sqlite3.connect(audit)
    db.executescript('''CREATE TABLE source_progress(source TEXT PRIMARY KEY,ways_done INTEGER,nodes_done INTEGER,stats_json TEXT);
      CREATE TABLE ways(id INTEGER PRIMARY KEY,tags_json TEXT);
      CREATE TABLE nodes(id INTEGER PRIMARY KEY,lon REAL,lat REAL,tags_json TEXT);
      CREATE TABLE segments(id INTEGER PRIMARY KEY,way_id INTEGER,seq INTEGER,u INTEGER,v INTEGER,
                            x0 REAL,y0 REAL,x1 REAL,y1 REAL,length_m REAL);''')
    db.executemany('INSERT INTO source_progress VALUES (?,1,1,\'{}\')',[(str(i),) for i in range(6)])
    for way in (100,200,300):
        t=[['highway','residential']]
        if way==100 and tag_conflict:t.append(['bridge','yes'])
        db.execute('INSERT INTO ways VALUES (?,?)',(way,json.dumps(t)))
    for i in (1,2,3):
        db.execute('INSERT INTO nodes VALUES (?,?,?,?)',(i,*lonlat[i],'[]'))
    selected=((200,1,2),(300,2,3)) if no_shared_segments else ((100,1,2),(200,1,2),(300,2,3))
    for way,u,v in selected:
        x0,y0=xy[u];x1,y1=xy[v]
        if way==100 and coordinate_conflict:x0+=0.1
        db.execute('INSERT INTO segments(way_id,seq,u,v,x0,y0,x1,y1,length_m) VALUES (?,?,?,?,?,?,?,?,?)',
                   (way,0,u,v,x0,y0,x1,y1,float(np.hypot(x1-x0,y1-y0))))
    db.commit();db.close()
    return graph,audit,admission,tmp_path/'union'


def test_union_preserves_old_rows_parallel_ways_and_original_topology(tmp_path):
    graph,audit,admission,out=fixture(tmp_path)
    result=build(graph,audit,admission,out)
    assert result['status']=='complete'
    assert result['domain_status']=='candidate_only'
    assert result['field_domain_adopted'] is False
    assert result['counts']['shared_segments']==1
    assert result['counts']['new_segments']==2
    nodes=np.load(out/'nodes.npy')
    segments=np.load(out/'segments.npy')
    assert nodes['node_id'].tolist()==[1,2,4,3]
    assert np.array_equal(nodes[:3],np.load(graph/'nodes.npy'))
    assert np.array_equal(segments[:2],np.load(graph/'segments.npy'))
    assert segments['way_id'].tolist()==[100,400,200,300]
    assert [(int(s['u_id']),int(s['v_id'])) for s in segments if s['way_id'] in (100,200)]==[(1,2),(1,2)]
    assert segments[-1]['u']==1 and segments[-1]['v']==3
    assert np.load(out/'old_node_remap.npy').tolist()==[0,1,2]
    assert {'cell_keys.npy','cell_ptr.npy','cell_edges.npy'} <= result['outputs'].keys()
    index=AllRoadIndex(out)
    x,y=np.load(out/'nodes.npy')[0][['x','y']]
    assert {0,2} <= set(index.candidates(float(x),float(y),10.0).tolist())
    assert build(graph,audit,admission,out)['counts']==result['counts']


@pytest.mark.parametrize('change,needle',[
    ({'coordinate_conflict':True},'geometry conflict'),
    ({'tag_conflict':True},'grade-tag conflict')])
def test_shared_identity_conflict_fails_closed(tmp_path,change,needle):
    args=fixture(tmp_path,**change)
    with pytest.raises(ValueError,match=needle): build(*args)
    assert not (args[-1]/'manifest.json').exists()


def test_admission_must_be_candidate_only(tmp_path):
    graph,audit,admission,out=fixture(tmp_path)
    admission.write_text(json.dumps({'candidate_only':False,
        'audit_segment_selection':'all_authority_segments','field_domain_adopted':False}))
    with pytest.raises(ValueError,match='candidate-only'):
        build(graph,audit,admission,out)


def test_shared_node_conflict_without_shared_segment_key(tmp_path):
    args=fixture(tmp_path,no_shared_segments=True,shared_node_conflict=True)
    with pytest.raises(ValueError,match='shared node coordinate conflict'):
        build(*args)


def test_old_node_ids_must_be_sorted_and_cache_recovers_own_partial_pair(tmp_path):
    args=fixture(tmp_path,unsorted_old_nodes=True)
    with pytest.raises(ValueError,match='strictly sorted'):
        build(*args)
    args=fixture(tmp_path/'clean')
    build(*args)
    out=args[-1]
    (out/'old_key_index.json').unlink()
    (out/'old_rows.npy').unlink()
    assert build(*args)['counts']['new_segments']==2


def test_source_precision_and_unique_raw_tags():
    assert coord_ok(2_600_000.0,2_600_000.0+1e-8)
    assert not coord_ok(2_600_000.0,2_600_000.0+1e-5)
    with pytest.raises(ValueError,match='duplicate raw OSM tag key'):
        tags('[["highway","path"],["highway","track"]]')


def test_admission_cannot_disable_resource_guards(tmp_path):
    graph,audit,admission,out=fixture(tmp_path)
    d=json.loads(admission.read_text());d.pop('resource_limits')
    admission.write_text(json.dumps(d))
    with pytest.raises(ValueError,match='resource_limits'):
        build(graph,audit,admission,out)
