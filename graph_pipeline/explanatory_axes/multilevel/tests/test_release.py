"""Small known answers for frozen scores, support evidence and durable reduction."""
from dataclasses import replace
import json
import numpy as np
import pandas as pd
import torch
import pytest
from explanatory_axes.multilevel import score as S,calibrate as C,occasions as O,place as P
from explanatory_axes.multilevel import synth_engine as SE,model as M
from explanatory_axes.multilevel.store import atomic_npz,fast_identity


@pytest.mark.parametrize('device',['cpu',pytest.param('cuda',marks=pytest.mark.skipif(not torch.cuda.is_available(),reason='no CUDA'))])
def test_release_scores_ignore_coordinates_and_preserve_mask_solve(device):
    batch=SE.make_batch(seed=16,n_captures=5,D=16,max_views=2)
    state=SE.make_state([batch],H=4,Q=2,device=device)
    V=torch.eye(6,dtype=torch.float64,device=device);mean=torch.zeros(6,dtype=torch.float64,device=device)
    z,diag=S.score_batch(batch,state,V,mean)
    changed=replace(batch,coords=np.full_like(batch.coords,1e9))
    z2,_=S.score_batch(changed,state,V,mean)
    # CUDA sparse reductions can reorder FP32 additions between identical
    # solves. Test coordinate invariance at their numerical precision.
    tolerance=2*np.finfo(np.float32).eps if device=='cuda' else 0
    torch.testing.assert_close(z,z2,atol=tolerance,rtol=tolerance)
    torch.testing.assert_close(z,M.view_solve(M.as_torch(batch,device),state))
    assert len(diag['rank'])==batch.n_views


def test_capture_reduction_equal_views_resume_and_repair_array(tmp_path):
    raw=tmp_path/'views.npz'
    atomic_npz(raw,capture_id=np.array([0,0,257]),scores=np.array([[1.,2.],[3.,4.],[8.,9.]],np.float16))
    record=dict(identity={'test':'v1'},axes=2,views=3,files=[fast_identity(raw,full=False)])
    out=tmp_path/'captures';paths=S.capture_scores(record,out)
    assert len(paths)==2 and not list((out/'spool').glob('*.bin'))
    cap,mean,var=S.capture_arrays(paths[0]);assert cap.tolist()==[0]
    np.testing.assert_array_equal(mean,[[2,3]]);np.testing.assert_array_equal(var,[[1,1]])
    assert S.capture_scores(record,out)==paths
    paths[0].with_suffix('.mean.npy').write_bytes(b'invalid')
    assert S.capture_scores(record,out)==paths
    np.testing.assert_array_equal(S.capture_arrays(paths[0])[1],[[2,3]])


def frame():
    return pd.DataFrame(dict(capture_id=[0,1,2,3],capture_key=['a','b','c','d'],source_code=[1]*4,
        group_id=[0,0,1,2],
        identity_stratum=[0,0,0,2],sequence_id=['s1','s1','s2',''],
        capture_e=[1.,2.,3.,4.],capture_n=[0.]*4,season=[0,1,0,2],badge_key=[1,1,2,3]))


def test_unknown_acquisition_is_disclosed_not_dropped_or_counted_independent(tmp_path):
    f=frame();r=O.summarize(f,anchor=f.iloc[0])
    assert r['recorded_captures']==2 and r['verified_other_occasions']==1
    assert r['unresolved_acquisition_captures']==1
    raw=tmp_path/'views.npz';atomic_npz(raw,capture_id=f.capture_id.to_numpy(),scores=np.arange(8).reshape(4,2))
    paths=S.capture_scores(dict(identity={'test':2},axes=2,views=4,files=[fast_identity(raw,full=False)]),tmp_path/'caps')
    profile=P.neighborhood(f,paths,0,0,10,anchor_capture=0)
    assert profile['captures']==2 and profile['verified_other_occasions']==1
    assert profile['unresolved_acquisition_captures']==1


def test_linked_sequences_are_one_corroborating_group(tmp_path):
    f=frame();f.loc[1,'sequence_id']='different-but-linked'
    evidence=O.evidence(f)
    assert evidence.occasion_key.iloc[0]!=evidence.occasion_key.iloc[1]
    assert evidence.corroboration_key.iloc[0]==evidence.corroboration_key.iloc[1]
    summary=O.summarize(f,anchor=f.iloc[0])
    assert summary['recorded_captures']==2 and summary['verified_other_groups']==1
    raw=tmp_path/'views.npz';atomic_npz(raw,capture_id=f.capture_id.to_numpy(),scores=np.arange(8).reshape(4,2))
    paths=S.capture_scores(dict(identity={'test':'linked'},axes=2,views=4,
        files=[fast_identity(raw,full=False)]),tmp_path/'caps')
    profile=P.neighborhood(f,paths,0,0,10,anchor_capture=0)
    assert profile['captures']==2 and profile['verified_other_groups']==1
    # Sequence identity alone cannot recover the missing dependence audit.
    assert not O.evidence(f.drop(columns='group_id')).independent_support_eligible.any()


def test_zero_support_ledger_reads_unfiltered_canonical_inventory(tmp_path):
    pd.DataFrame(dict(global_index=[0,1,2,3],capture_id=[0,0,1,2],n_usable=[0,0,64,0],
        row_role=[0,1,0,0],support_status=[1,1,0,1])).to_parquet(tmp_path/'rows.parquet')
    # Eligible views are a separate table and contain no excluded photographs.
    pd.DataFrame(dict(global_index=[2],capture_id=[1],n_usable=[64])).to_parquet(tmp_path/'views.parquet')
    ledger=S.unsupported_views(tmp_path)
    assert ledger['global_index'].to_pylist()==[0,3]


def test_retained_cell_contributions_sum_to_actual_masked_score():
    batch=SE.make_batch(seed=713,n_captures=5,D=16,max_views=2)
    state=SE.make_state([batch],H=4,Q=2)
    V=torch.linalg.qr(torch.arange(36,dtype=torch.float64).reshape(6,6)+torch.eye(6))[0]
    mean=torch.linspace(-.3,.7,6,dtype=torch.float64)
    expected,_=S.score_batch(batch,state,V,mean)
    for axis in (0,3,5):
        actual=S.token_contributions(batch,state,V,mean,axis)
        np.testing.assert_allclose(actual['score'],expected[:,axis].numpy(),rtol=1e-6,atol=1e-7)
        np.testing.assert_array_equal(np.isfinite(actual['cells']).sum(1),batch.n_cells)


def test_capture_calibration_uses_worst_view_and_clipped_nonnegative_envelope(tmp_path):
    model=dict(coefficients=np.zeros((70,2)),common_mean=np.zeros(66),common_scale=np.ones(66),
               specific_mean=np.zeros((2,3)),specific_scale=np.ones((2,3)))
    model['coefficients'][0]=1.
    raw=tmp_path/'error.npz'
    atomic_npz(raw,capture_id=np.array([0,0,1]),treatment=np.array([0,1,0]),
        common=np.zeros((3,66)),specific=np.zeros((3,2,3)),error=np.array([[.2,0],[.7,0],[1.2,.5]]))
    record=dict(files=[fast_identity(raw,full=False)],axes=2)
    ids,maxima=C.residual_maxima(record,model)
    np.testing.assert_allclose(maxima[:,0],[-.3,.2],atol=1e-7)
    assert np.isneginf(maxima[0,1])
    # Clipping a negatively adjusted envelope at zero still covers exact zero.
    assert bool(maxima[0,1]<=-2.)


def test_primary_block_support_is_not_rejected_for_missing_broader_scale():
    from explanatory_axes.multilevel.final_test import supported
    from explanatory_axes.multilevel.evaluate import STATUS_REGISTERED_SCALE
    assert supported(dict(inference_status=STATUS_REGISTERED_SCALE,lo=.01))
    assert not supported(dict(inference_status=STATUS_REGISTERED_SCALE,lo=.01,unqualified_national_claim_prevented=True))
    assert not supported(dict(status='incomplete'))
