"""Language evidence retains population weights, documented words and controls."""
import numpy as np
import pandas as pd
import pytest
import torch
from explanatory_axes.multilevel import naming as N,report as R


def test_logistic_head_recovers_signed_continuous_effect():
    rng=np.random.default_rng(342);z=rng.normal(size=1000);X=np.column_stack([np.ones(len(z)),z])
    y=(rng.random(len(z))<1/(1+np.exp(-2*z))).astype(float)
    fit=N.fit_logistic(X,y,np.ones(len(z)),.001)
    assert fit['converged'] and fit['coefficients'][1]>1
    null=N.fit_logistic(X[:,:1],y,np.ones(len(z)),.001)
    assert N.logloss(fit,X,y).mean()<N.logloss(null,X[:,:1],y).mean()


@pytest.mark.parametrize('device',['cpu',pytest.param('cuda',marks=pytest.mark.skipif(not torch.cuda.is_available(),reason='no CUDA'))])
def test_batched_heads_match_independent_ridge_regressions(device):
    rng=np.random.default_rng(991);X=np.column_stack([np.ones(400),rng.normal(size=(400,3))])
    Y=(rng.random((400,3))<1/(1+np.exp(-(X@rng.normal(size=(4,3)))))).astype(float)
    w=rng.uniform(.5,1.5,size=400)
    joint=N.fit_logistic_many(X,Y,w,.01,device=device)
    for j,fit in enumerate(joint):
        reference=N.fit_logistic(X,Y[:,j],w,.01)
        assert fit['converged'] and reference['converged']
        np.testing.assert_allclose(fit['coefficients'],reference['coefficients'],atol=2e-5,rtol=2e-5)


def test_caption_count_does_not_add_capture_mass():
    f=pd.DataFrame(dict(capture_id=[1,1,1,1,2],global_index=[10,10,10,11,20]))
    w=N.weights(f)
    np.testing.assert_allclose([w[:4].sum(),w[4]], [.5,.5])
    np.testing.assert_allclose([w[:3].sum(),w[3]],[.25,.25])


def test_footprint_is_exact_not_a_location_heuristic():
    assert N._rectangle(dict(top=0,left=0,bottom=2,right=2))==771
    assert N._rectangle(dict(footprint_hex='ffffffffffffffff'))==2**64-1
    assert N._rectangle({}) is None


def test_report_never_turns_an_unreviewed_phrase_into_a_reviewed_label():
    page=R.render(dict(status={'fit':'running'},variance=[2.,1.],language={'claims':[
        dict(axis=0,sign=1,term='<tree>',lang='en',naming='caption-supported candidate')]},remaining={'local':'partial'}))
    assert '&lt;tree&gt;' in page and 'caption-supported candidate' in page
    assert 'Uncharacterized' in page and 'original token variation' in page
