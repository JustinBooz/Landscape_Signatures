"""Regression checks for execution defects in the 15-issue review."""
from types import SimpleNamespace
import numpy as np
import torch
from explanatory_axes.multilevel import geo_heads as GH,selection as SEL,search as S,evidence as E
from .test_selection_production import rec
from .test_search import FakeResults,spec


def test_partial_fidelity_does_not_drop_configuration_for_stray_content():
    a,b,c=rec(64,.34,Q=0),rec(64,.34,Q=8),rec(128,.22,Q=0)
    rows,rule=SEL.compatible([a,b,c])
    assert {x['config']['Q'] for x in rows}=={0,8}
    assert rule['capacity']==64 and rule['incomplete_capacity_comparisons']==[128]


def test_late_head_convergence_is_not_trace_length(monkeypatch):
    class Rank:
        def __init__(self,p,D):self.D=D;self.ranks=[1];self.i=0
        def operator(self,x,l):return x
        def rhs(self):return [torch.zeros((1,1),dtype=torch.float64)]
        def value(self,*a):return dict(E=100-self.i)
        def step_D(self,*a):
            self.i+=1
            value=100-self.i if self.i<19 else 82.
            return 1,value,value
    monkeypatch.setattr(GH,'RankProblem',Rank)
    monkeypatch.setattr(GH,'cg_blocks',lambda op,rhs,*a: (rhs,dict(converged=True)))
    problem=SimpleNamespace(feats=SimpleNamespace(sizes=[1]),K=2,dev='cpu',passes=0)
    fit=GH.fit_rank(problem,.01,[1],D0=[torch.ones((2,1))],precond=False,cycles=20)
    assert fit['converged'] and fit['cycles']==19 and len(fit['trace'])==20


def test_unapproved_code_goes_to_new_version(tmp_path):
    import json
    base=tmp_path/'trial';base.mkdir();(base/'config.json').write_text(json.dumps(dict(code={'fit':'old'})))
    (base/'state.pt').write_bytes(b'old evidence')
    store=SimpleNamespace(out=tmp_path)
    dest=E.directory(store,base,{'fit':'new'})
    assert dest!=base and (base/'state.pt').read_bytes()==b'old evidence'
    fresh=E.fresh_attempt(store,base,{'fit':'new'})
    assert E.directory(store,base,{'fit':'new'})==fresh


def test_capacity_comparison_precedes_low_rank_grid():
    result=FakeResults();seed=S.cfg_of(8,4);result.run(seed)
    plan=S.Planner(spec(),result,S.PathRule(None,result,reason='test'),S.Budget(10000,{})).run()
    ready=plan.runnable()
    assert ready and all(x['cfg'].H==32 for x in ready)
    assert {x['cfg'].Q for x in ready}=={0,4}
