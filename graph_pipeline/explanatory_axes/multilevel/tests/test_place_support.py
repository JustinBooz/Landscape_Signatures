import numpy as np
import pandas as pd
import pytest
import torch
from dataclasses import replace
from types import SimpleNamespace
from explanatory_axes.multilevel.place_support import SupportIndex
from explanatory_axes.multilevel.store import StageRefused
from .test_fit import lab


def test_exact_group_support_uses_route_points_not_centroids():
    frame=pd.DataFrame(dict(capture_id=range(5),capture_key=list('abcde'),source_code=[0,0,1,1,2],
        season=[0,1,2,3,4],identity_stratum=[0,0,0,0,2],sequence_id=['a','a','b','c',''],
        group_id=[0,0,1,1,2],capture_e=[-10.,10.,1.,2.,.5],capture_n=[0.]*5))
    index=SupportIndex(frame);xy=np.array([[0.,0.],[10.,0.],[np.nan,0.]])
    x,meta=index.predictors(xy,[1.,2.,20.],query_groups=[10,11,12])
    np.testing.assert_array_equal(meta['group_counts'],[[1,1,2],[1,1,2],[0,0,0]])
    np.testing.assert_allclose(meta['nearest_distance'][:2],[1,0])
    assert np.isfinite(x).all()
    # The entire group with points -10,+10 is outside radius 2 about zero,
    # although its centroid is at the query. Two sequences in group 1 count once.
    with pytest.raises(StageRefused):index.predictors(xy[:1],[1.],query_groups=[1])
    rng=np.random.default_rng(92);queries=rng.normal(size=(40,2))*10
    _,actual=index.predictors(queries,[.1,2,9,100],query_groups=np.full(40,99))
    points=frame[['capture_e','capture_n']].to_numpy();expected=[]
    for q in queries:
        expected.append([len(set(frame.loc[(np.linalg.norm(points-q,axis=1)<=r)&frame.identity_stratum.eq(0),'group_id'])) for r in [.1,2,9,100]])
    np.testing.assert_array_equal(actual['group_counts'],expected)


def test_place_dataset_uses_actual_mask_response_and_disjoint_groups(lab,monkeypatch):
    from explanatory_axes.multilevel import place_calibrate as PC,model as M,synth_engine as SE,geo_heads as H,calibrate as C
    state=SE.make_state([lab.sel.batch],H=4,Q=2)
    class Heads:
        heads=[SimpleNamespace(length=2.)]
        def f(self,xy):return torch.ones((len(xy),6),dtype=torch.float64)
    state=replace(state,heads=Heads());V=torch.eye(6,dtype=torch.float64);mean=torch.zeros(6,dtype=torch.float64)
    ids=np.unique(lab.sel.batch.capture)
    frame=pd.DataFrame(dict(capture_id=ids,capture_key=['c'+str(i) for i in ids],group_id=ids+1000,
        identity_stratum=0,sequence_id=['s'+str(i) for i in ids],source_code=0,season=0,
        capture_e=np.arange(len(ids),dtype=float),capture_n=0.))
    frame.to_parquet(lab.store.out/'captures_partition.parquet',index=False)
    donor=frame.iloc[:2].copy();donor['group_id']=[-200,-201];donor['group_id']+=10000
    index=SupportIndex(donor)
    marker=lab.tmp/'state.marker';marker.write_text('synthetic immutable instrument')
    monkeypatch.setattr(PC,'instrument',lambda *a:(state,V,mean,None,{'axes':{'state':str(marker),'axes':str(marker)}}))
    monkeypatch.setattr(PC.E,'stream_source',lambda *a,**kw:lab.sel.source)
    monkeypatch.setattr(PC.F,'trials_root',lambda *a:lab.tmp/'trials')
    record=PC.dataset(lab.store,'synthetic','selection','cpu',index)
    assert record['captures']==len(ids)
    assert record['predictors'] and record['reference']=='footprint'
    mass=0
    for file,b in zip(record['files'],lab.sel.source.batches()):
      with np.load(file['path']) as z:
        batch=M.as_torch(b)
        prediction=H.view_prediction(batch.bits,state,torch.ones((batch.V,6),dtype=torch.float64),V,mean)
        actual=M.view_solve(batch,state)
        np.testing.assert_allclose(z['error'],(actual-prediction).abs().numpy(),rtol=1e-6,atol=1e-6)
        assert not np.allclose(prediction.numpy(),np.ones((batch.V,6)))
        mass+=z['weight'].sum()
    np.testing.assert_allclose(mass,1)
    # The same fitter handles the exact predictor width; no padding/truncation
    # to the mask-calibration dimensions or an arbitrary number of axes.
    fitted,receipt=C.fit_quantile(record,lab.tmp/'place_quantile.npz',tau=.9)
    with np.load(record['files'][0]['path']) as z:
        assert C.predict(fitted,z['common'],z['specific']).shape==z['error'].shape
    assert receipt['all_axes']==6
