"""The cloud boundary preserves the scientific problem and rejects corrupt work."""
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest
import torch
from explanatory_axes.multilevel import geo_cloud as C, geo_route as R, geo_refinement as REF
from explanatory_axes.multilevel import geo_local_full as F, geo_heads as H, geographic as G, joint as J
from explanatory_axes.multilevel import geo_multi_fit as MF
from explanatory_axes.multilevel.store import atomic_json,digest,sha,StageRefused
from .test_geographic import problem_of,directions


def test_refinement_preserves_family_and_origin(tmp_path,monkeypatch):
    state,cache,p=problem_of('capture',0,lengths=(1000.,))
    cache.meta['identity']={'fixture':'refinement'}
    for length in (1000.,200.):
        head,rec=R.feature_for_any(None,cache,length,tmp_path/str(length),'cpu',doublings=1,origin=(80.,80.))
        assert rec['identity']['doublings']==1 and rec['identity']['origin']==[80.,80.]
        assert rec['construction']==F.construction(length) and rec['final']['ok']
        assert rec['audit_captures']==int(cache.a['delta'].sum())
        again,rec2=REF.feature_for(cache,length,tmp_path/str(length),'cpu',1,(80.,80.))
        assert H.feature_identity(head)==H.feature_identity(again) and rec==rec2


@pytest.mark.parametrize('Q',[0,2])
def test_joint_refresh_large_matches_original(tmp_path,monkeypatch,Q):
    state,cache,p=problem_of('capture',Q,lengths=(1000.,2000.))
    cache.meta['identity']={'fixture':'joint','Q':Q}
    ranks=[2,2];D=directions(p.K,ranks);L=[torch.zeros(h.m,r,dtype=torch.float64) for h,r in zip(p.feats.heads,ranks)]
    state.heads=H.Heads(p.feats,p.K,L=L,D=D)
    expected=H.fit_rank(p,.01,ranks,D0=D,L0=L,state=tmp_path/'reference')
    def cloud_fit(*args,**kw):
        return MF.head_fit(args[1],args[2],args[3],args[4],args[5],args[6],args[7],initial=kw['initial'],share={})
    monkeypatch.setattr(C,'enabled',lambda:True)
    monkeypatch.setattr(C,'fit',cloud_fit)
    monkeypatch.setattr(R,'find_result',lambda *a:None)
    got=J.fit_joint_heads(None,state,cache,ranks,.01,tmp_path/'routed',5)
    assert got['converged'] and got['verification']['passed']
    assert got['value']==pytest.approx(expected['value'],rel=1e-10,abs=1e-12)
    again=J.fit_joint_heads(None,state,cache,ranks,.01,tmp_path/'routed',5)
    for a,b in zip(got['L'],again['L']):torch.testing.assert_close(a,b,rtol=1e-10,atol=1e-12)


def test_cloud_payload_binds_prior_cache_and_deadline(tmp_path,monkeypatch):
    cfg={'approved':True,'package':'test','local_queue':str(tmp_path/'queue'),'deadline_utc':'2099-01-01T00:00:00+00:00'}
    p=tmp_path/'config.json';atomic_json(p,cfg);monkeypatch.setenv(C.ENV,str(p))
    state,cache,problem=problem_of('capture',0,lengths=(1000.,))
    cache.meta['identity']={'fixture':'payload'}
    root=tmp_path/'queue';a=C.export_cache(cache,root/'caches');b=C.export_cache(cache,root/'caches')
    assert a==b and a['identity']==H.cache_identity(cache)
    for rec in a['arrays'].values():assert sha(rec['local'])==rec['name']
    s=C.export_state(state,root/'states');assert sha(s['local'])==s['name']
    from explanatory_axes.multilevel.resources import BudgetInterrupted
    with pytest.raises(BudgetInterrupted):C.deadline({'deadline_utc':'2000-01-01T00:00:00+00:00'})
    monkeypatch.setenv('MLAXES_GEO_CLOUD_WORKER','1');assert not C.enabled()


def test_cloud_feature_dispatch_and_large_route_failure(tmp_path,monkeypatch):
    monkeypatch.setattr(C,'enabled',lambda:True)
    monkeypatch.setattr(R,'recorded_features',lambda *a:None)
    expected=(object(),{})
    def feature(*a):
        assert a[5:7]==(2,(50.,50.));return expected
    monkeypatch.setattr(C,'features',feature)
    assert R.feature_for_any(None,None,1000,tmp_path,'cpu',doublings=2,origin=(50.,50.))==expected


def test_worker_roundtrip_and_corrupt_input_refusal(tmp_path,monkeypatch):
    import importlib.util
    module_path=Path(__file__).resolve().parents[4]/'scripts/cloud/geography/adaptive_worker.py'
    spec=importlib.util.spec_from_file_location('adaptive_worker_fixture',module_path)
    worker=importlib.util.module_from_spec(spec);spec.loader.exec_module(worker)
    package=tmp_path/'package';package.mkdir();atomic_json(package/'PACKAGE.json',{'package':'fixture','files':{}})
    cfg={'approved':True,'package':'fixture','local_queue':str(tmp_path/'queue'),'deadline_utc':'2099-01-01T00:00:00+00:00'}
    conf=tmp_path/'config.json';atomic_json(conf,cfg);monkeypatch.setenv(C.ENV,str(conf))
    state,cache,p=problem_of('capture',2,lengths=(1000.,2000.));cache.meta['identity']={'fixture':'worker'}
    ranks=[2,2];D=directions(p.K,ranks);L=[torch.zeros(h.m,r,dtype=torch.float64) for h,r in zip(p.feats.heads,ranks)]
    prior=H.Heads(p.feats,p.K,L=L,D=D)
    blobs=tmp_path/'queue/tensors'
    identity=G.fit_identity(cache,cache,p.feats.heads,ranks,.01,H.SVD_PURPOSE,prior)
    c,r=C.prepare('fit',cache,tmp_path/'client',selection=C.export_cache(cache,tmp_path/'queue/caches'),
                  state=C.export_state(state,blobs),features=C.save_tensor(blobs/'features.pt',[x.state_dict() for x in p.feats.heads]),
                  initial=C.save_tensor(blobs/'prior.pt',prior.state_dict()),ranks=ranks,lam=.01,purpose=H.SVD_PURPOSE,
                  expected_identity=identity,generation='mlaxes_smoke')
    r['objects']={k:v['local'] for k,v in C.files_of(r).items()}
    path=tmp_path/'job/request.json';atomic_json(path,r)
    monkeypatch.setattr(H,'dense_plan',lambda *a,**k:{'route':'cg','unknowns':100,'features':80,'bytes':100000,'limit_bytes':1})
    result=worker.run(path,'cpu',package_root=package,ownership_lock=tmp_path/'gpu.lock')
    assert result['status']=='complete'
    rec=json.loads((path.parent/'output/result.json').read_text());assert rec['verification']['passed']
    assert G.fit_identity(cache,cache,p.feats.heads,ranks,.01,H.SVD_PURPOSE,prior)==R._base(rec['identity'])
    for f,meta in result['files'].items():assert sha(path.parent/'output'/f)==meta['sha256']
    # A fresh worker refuses a same-size corrupted input before fitting.
    obj=Path(r['state']['local']);raw=bytearray(obj.read_bytes());raw[len(raw)//2]^=1;obj.write_bytes(raw)
    other=tmp_path/'corrupted/request.json';atomic_json(other,r)
    with pytest.raises(StageRefused,match='SHA256'):worker.run(other,'cpu',package_root=package,ownership_lock=tmp_path/'gpu.lock')
    assert json.loads((other.parent/'response.json').read_text())['status']=='failed'


def test_production_budget_interrupt_never_freezes_claims(tmp_path,monkeypatch):
    from explanatory_axes.multilevel import finalize_production as P
    from explanatory_axes.multilevel.resources import BudgetInterrupted
    closed=[]
    monkeypatch.setattr(P.F,'trials_root',lambda store:tmp_path/'trials')
    monkeypatch.setattr(P,'open_session',lambda *a:SimpleNamespace(close=closed.append))
    def interrupt(*args):raise BudgetInterrupted('fixture',checkpoint='preserved-fit')
    monkeypatch.setattr(P,'_run',interrupt)
    with pytest.raises(SystemExit) as stopped:P.run(SimpleNamespace(out=tmp_path),SimpleNamespace())
    assert stopped.value.code==79 and closed==['budget_interrupted']
    r=json.loads((tmp_path/'production/production_fit_status.json').read_text())
    assert r['resumable'] and not r['receipt_written'] and not (tmp_path/'production/final.json').exists()


def test_cloud_request_resume_key_ignores_deadline_only():
    base=dict(kind='fit',package='sealed',training={'capture':'original'},deadline_utc='today')
    assert C.request_key(base)==C.request_key(dict(base,deadline_utc='tomorrow'))
    assert C.request_key(base)!=C.request_key(dict(base,training={'capture':'changed'}))


def test_screen_gate_refuses_partial_or_rejected_results(tmp_path,monkeypatch):
    path=Path(__file__).resolve().parents[4]/'scripts/cloud/geography/adaptive_gate.py'
    spec=importlib.util.spec_from_file_location('gate_fixture',path);gate=importlib.util.module_from_spec(spec);spec.loader.exec_module(gate)
    assert gate.screen_ready(tmp_path,[4096],[.1,1.]) is None
    p=tmp_path/'status_4096.0_completed.json';atomic_json(p,dict(state='complete',steps=[dict(step='fit',length=4096,lambda_f=.1,key='a')]))
    assert gate.screen_ready(tmp_path,[4096],[.1,1.]) is None
    d=json.loads(p.read_text());d['steps'].append(dict(step='fit',length=4096,lambda_f=1.,key='b'));atomic_json(p,d)
    monkeypatch.setattr(R,'validated_result',lambda d:None)
    assert gate.screen_ready(tmp_path,[4096],[.1,1.]) is None
    monkeypatch.setattr(R,'validated_result',lambda d:dict(identity={'ridge':.1 if d.name=='a' else 1.}))
    assert len(gate.screen_ready(tmp_path,[4096],[.1,1.]))==2
