import sys
from pathlib import Path
import numpy as np
import pytest
import torch
from teacher_core import encode_sparse, mask_from_codes, quantize, dequantize, reduce_attention, support33

REPO = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(REPO/'scripts/archive_ingestion'), str(REPO/'scripts/one_off'),
                str(REPO/'graph_pipeline'), str(REPO/'graph_pipeline/attention_lane')]


def test_mask_float16_boundary_unknown_and_role_mass():
    roles = np.array([0, 1, 2, 3, 4])
    ids = np.tile(np.arange(5), (1, 64, 1))
    val = np.zeros((1, 64, 5), np.float16); val[:, :, 0] = 1
    valid = np.ones((1, 64), bool); valid[0, 0] = False
    val[0, 1] = [2, 0, 1, 0, 0]  # float16(2/3) < 2/3: U, matching existing mask
    val[0, 2] = [1, 0, 0, 1, 0]  # tunnel mass is nuisance
    out = mask_from_codes(ids, val, roles, valid)
    assert out['invalid'][0, 0] and not out['E'][0, 0]
    assert out['U'][0, 1] and out['C'][0, 2] and out['eligible'][0]
    assert out['E'].sum() == 61
    with pytest.raises(ValueError): mask_from_codes(ids, -val, roles, valid)


def test_mask_matches_actual_ledger_primitives():
    from scipy import sparse
    import build_exterior_part_evidence_ledger as ledger
    import build_exterior_mask_v1 as mask
    rng = np.random.default_rng(10)
    roles = rng.integers(0, 5, 32768, dtype=np.uint8)
    ids = rng.integers(0, 32768, (2,64,256), dtype=np.int32)
    val = rng.lognormal(0, 1, ids.shape).astype(np.float16)
    valid = rng.random((2,64)) > .1
    out = mask_from_codes(ids, val, roles, valid)
    csr = sparse.csr_matrix((val.astype(np.float32).ravel(), ids.ravel(), np.arange(129)*256), shape=(128,32768))
    expected = ledger.shares(csr, roles, valid.ravel()).reshape(2,64,2).astype(np.float16)
    np.testing.assert_array_equal(out['scores'], expected)
    # The production decide signature is read directly instead of re-encoding thresholds here.
    E, C, U, valid = mask.decide(expected)
    for name, value in zip(('E','C','U','invalid'), (E,C,U,~valid)):
        np.testing.assert_array_equal(out[name], value)


def test_sparse_encoders_match_distinct_original_contracts():
    from interrogation import sae
    g = torch.Generator().manual_seed(1)
    p = dict(W_enc=torch.randn(6,32,generator=g), b_enc=torch.zeros(32),
             b_dec=torch.zeros(6), W_dec=torch.zeros(32,6),
             _meta=dict(k=4,dict_size=32,selector='batchtopk',thresh_ema=.8))
    X = np.random.default_rng(2).normal(size=(7,6)).astype(np.float32)
    ids, val = encode_sparse(p,X,batch=3,mode='national_mask')
    norm = X / np.maximum(np.linalg.norm(X,axis=-1,keepdims=True),1e-6)
    ref = sae.encode_csr(p,iter([norm]),len(X)).toarray().astype(np.float16)
    got = np.zeros_like(ref)
    for r in range(len(X)):
        ok = ids[r]>=0; got[r,ids[r,ok]]=val[r,ok]
    np.testing.assert_array_equal(got,ref)
    ids, val = encode_sparse(p,X,batch=3,mode='biel_native')
    xt=torch.from_numpy(X);xt=xt/xt.norm(dim=1,keepdim=True).clamp(min=1e-9)
    ref=sae.sae_encode(p,xt).numpy().astype(np.float16)
    got[:]=0
    for r in range(len(X)):
        ok = ids[r]>=0; got[r,ids[r,ok]]=val[r,ok]
    np.testing.assert_array_equal(got,ref)


def test_quantization_and_fractional_support_match_reference():
    import extract_vitl_patch_stream as X
    import scene_graph_pass as SG
    x=np.random.default_rng(3).normal(size=(3,64,12)).astype(np.float32)
    x[0,0]=0;x[0,1]=1e-10
    q,s=quantize(x); rq,rs=X.quantize_int8_np(x)
    np.testing.assert_array_equal(q,rq);np.testing.assert_array_equal(s,rs)
    np.testing.assert_array_equal(dequantize(q,s),X.dequantize_np(q,s))
    E=np.random.default_rng(1).random((4,64))>.3
    W,_=SG.overlap_matrix()
    np.testing.assert_array_equal(support33(E),np.stack([W[:,row].sum(1) for row in E]))
    np.testing.assert_allclose(support33(np.ones((1,64),bool)),1,atol=2e-16)


def test_attention_direction_prefix_unknown_and_chunking():
    rng=np.random.default_rng(4)
    q=torch.from_numpy(rng.normal(size=(3,17,4)).astype(np.float32))
    k=torch.from_numpy(rng.normal(size=(3,17,4)).astype(np.float32))
    labels=np.array([0,0,0,1,1,1,2,2,2,-1,-1,-1])
    out=reduce_attention(q,k,.5,labels,query_chunk=3,parts=3)
    A=torch.softmax((q@k.transpose(-1,-2))*.5,-1)
    P=A[:,:,5:]; P=P/P.sum(-1,keepdim=True)
    S=torch.zeros((12,3));S[np.flatnonzero(labels>=0),labels[labels>=0]]=1
    ref=S.T@P[:,5:]@S/3
    torch.testing.assert_close(out['pp_heads'],ref,rtol=1e-6,atol=1e-7)
    torch.testing.assert_close(out['cls_part_heads'],P[:,0]@S)
    torch.testing.assert_close(out['pp_heads'].sum(-1)+out['nonE_heads'],torch.ones((3,3)))
    torch.testing.assert_close(out['pp_sd'],ref.std(0,unbiased=False),rtol=1e-6,atol=1e-7)
    assert not torch.allclose(out['pp'],out['pp'].T)
    for chunk in (1,7,17):
        other=reduce_attention(q,k,.5,labels,query_chunk=chunk,parts=3)
        torch.testing.assert_close(out['pp_heads'],other['pp_heads'],rtol=1e-6,atol=1e-7)
