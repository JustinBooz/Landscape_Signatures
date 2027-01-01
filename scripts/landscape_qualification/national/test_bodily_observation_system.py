import numpy as np
import json
import hashlib
import os
from bodily_observation_system import accumulate, assemble, bind_rows, verify_input_bindings, observation_receipt_labels
import pytest


def test_interval_quadrature_parallel_and_loop():
    # Independent Gauss quadrature: two candidate segments for capture 0,
    # one self-loop for capture 1, with nonuniform candidate masses.
    u=np.array([0,0,2]); v=np.array([1,1,2]); edges=np.array([0,1,2])
    intervals=[(.1,.8,.3),(.2,.9,.7),(0.,1.,1.)]
    nodes, weights=np.polynomial.legendre.leggauss(5)
    seconds=[]; expected=np.zeros((3,3)); g=[.25,.75]
    for j,(lo,hi,mass) in enumerate(intervals):
        tt=(nodes+1)*(hi-lo)/2+lo
        phi=np.stack([1-tt,tt],axis=1)
        sec=(phi.T*(weights/2*mass))@phi
        seconds.append([sec[0,0],sec[0,1],sec[1,1]])
        for k in range(5):
            p=np.zeros(3); p[u[j]]+=1-tt[k]; p[v[j]]+=tt[k]
            expected+=g[0 if j<2 else 1]*mass*weights[k]/2*np.outer(p,p)
    ch=dict(u=u,v=v,source_segment_row=edges,candidate_ptr=np.array([0,2,3]),second=np.array(seconds))
    d=np.zeros(3); o=np.zeros(3); eu=np.full(3,-1); ev=eu.copy()
    accumulate(d,o,eu,ev,ch,g)
    got=assemble(d,o,eu,ev).toarray()
    np.testing.assert_allclose(got,expected,atol=2e-16,rtol=1e-14)
    np.testing.assert_allclose(got.sum(),sum(g),atol=2e-16)


def test_fit_row_binding_keeps_original_order_and_missing():
    ids=np.array([8,2,15]); order=np.argsort(ids)
    np.testing.assert_array_equal(bind_rows(np.array([2,99,8]),ids,order),[1,-1,0])


def test_observation_receipt_labels_follow_unresolved_count():
    assert observation_receipt_labels(0)[0]=='complete_full_observation_system'
    assert observation_receipt_labels(1)[0]=='complete_network_block_only'


def test_new_graph_dimensions_and_operator_are_bound_not_old_defaults(tmp_path):
    graph=tmp_path/'union';graph.mkdir()
    gp=graph/'manifest.json'
    for name in ('nodes.npy','segments.npy'):(graph/name).write_bytes(b'fixture')
    gp.write_text(json.dumps({'status':'complete','nodes':5,'segments':7,
        'outputs':{name:{'bytes':(graph/name).stat().st_size}
                   for name in ('nodes.npy','segments.npy')}}))
    domain=tmp_path/'domain';domain.mkdir()
    moments=tmp_path/'moments';moments.mkdir()
    stat=gp.stat();bound={'path':str(gp),'bytes':stat.st_size,'mtime_ns':stat.st_mtime_ns}
    binding={'graph_manifest':bound}
    (domain/'complete.json').write_text(json.dumps({'status':'complete','binding':binding,
        'rows':9_570_939,'chunks':1}))
    (moments/'complete.json').write_text(json.dumps({'status':'complete','domain_binding':binding,
        'graph_manifest':bound,'rows':9_570_939,'chunks':1,'unresolved_connectors':0}))
    (domain/'chunk_00000.json').write_text(json.dumps({'binding':binding,'sha256':'source'}))
    (moments/'chunk_00000.json').write_text(json.dumps({'graph_manifest':bound,'source_sha256':'source'}))
    metric=tmp_path/'operator.json'
    metric_record={'status':'complete','graph_binding':{
        'manifest_sha256':hashlib.sha256(gp.read_bytes()).hexdigest()},
        'source':str(graph/'segments.npy'),
        'original_node_table':str(graph/'nodes.npy'),'node_count':5,
        'census':{'segments':7}}
    metric.write_text(json.dumps(metric_record))
    got=verify_input_bindings(moments,domain,metric,require_zero_unresolved=True)
    assert (got['metric_nodes'],got['metric_edges'])==(5,7)
    metric_record['status']='failed';metric.write_text(json.dumps(metric_record))
    with pytest.raises(ValueError,match='metric receipt is incomplete'):
        verify_input_bindings(moments,domain,metric)
    metric_record['status']='complete';metric.write_text(json.dumps(metric_record))
    original=gp.read_bytes(); original_stat=gp.stat()
    changed=original.replace(b'"nodes": 5',b'"nodes": 6')
    assert len(changed)==len(original) and changed!=original
    gp.write_bytes(changed);os.utime(gp,ns=(original_stat.st_atime_ns,original_stat.st_mtime_ns))
    with pytest.raises(ValueError,match='metric graph manifest SHA-256 mismatch'):
        verify_input_bindings(moments,domain,metric)
    gp.write_bytes(original);os.utime(gp,ns=(original_stat.st_atime_ns,original_stat.st_mtime_ns))
    with pytest.raises(ValueError,match='dimensions'):
        verify_input_bindings(moments,domain,metric,nodes=17_136_631)
    m=json.loads((moments/'complete.json').read_text());m['unresolved_connectors']=1
    (moments/'complete.json').write_text(json.dumps(m))
    with pytest.raises(ValueError,match='unresolved'):
        verify_input_bindings(moments,domain,metric,require_zero_unresolved=True)
