import numpy as np
from certify_teachers import numeric,vectors,compare,align_parts
from prepare_certification import archive_row


def test_missingness_and_categories_do_not_disappear():
    assert not numeric([np.nan,1],[0,1])['pass_']
    assert not numeric([np.inf],[-np.inf])['pass_']
    assert not numeric(np.array([1]),np.array([2]),exact=True)['pass_']
    assert numeric([np.nan,1],[np.nan,1])['pass_']
    assert not vectors(np.ones((2,3)),np.zeros((2,3)))['pass_']


def test_alignment_preserves_directed_attention_and_detects_rearrangement():
    labels=np.tile(np.arange(8),(4,1)).astype(np.uint8)
    pp=np.arange(4*8*8).reshape(4,8,8).astype(float)
    p=np.array([3,5,1,7,0,6,2,4]);inv=np.argsort(p)
    ref=dict(labels=labels,pp=pp,node_tier=labels.copy())
    cur=dict(labels=p[labels],pp=pp[:,inv][:,:,inv],node_tier=labels[:,inv])
    assert compare(ref,cur,historical=True)['pass_']
    cur['labels']=cur['labels'].copy();cur['labels'][0,0]=cur['labels'][0,1]
    assert not compare(ref,cur,historical=True)['pass_']


def test_archive_slice_exact(tmp_path):
    a=np.arange(3*4*5,dtype=np.float16).reshape(3,4,5);p=tmp_path/'rows.npz';np.savez(p,test=a)
    np.testing.assert_array_equal(archive_row(p,'test',2),a[2])


def test_shape_and_empty_validity_are_explicit():
    assert not numeric([1],[1,2])['pass_']
    r=numeric([np.nan],[np.nan]);assert r['pass_'] and r['compared']==0 and r['rms'] is None


def test_historical_support_storage_units():
    ref=dict(support33=np.array([0,128,255],np.uint8))
    assert compare(ref,dict(support33=np.array([0,.5,1.])),historical=True)['pass_']
    assert not compare(ref,dict(support33=np.array([0,.6,1.])),historical=True)['pass_']


def test_sparse_reordering_preserves_identity_not_dropped_atoms():
    from profile_optimize import semantic_compare
    a=dict(observation_id='a',pixel_sha256='p',status='mask_excluded',mask_atom_ids=np.array([[1,2]]),mask_atom_values=np.array([[.2,.1]]))
    b=dict(a,mask_atom_ids=np.array([[2,1]]),mask_atom_values=np.array([[.1,.2]]))
    r=semantic_compare(a,b);assert not r['strict_pass'] and r['canonical_pass']
    b['mask_atom_ids']=np.array([[3,1]])
    assert not semantic_compare(a,b)['canonical_pass']
