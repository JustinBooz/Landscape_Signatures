"""CPU orchestration fixture; deliberately not a real-model equivalence claim."""
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import numpy as np
import torch
from teacher_engine import TeacherEngine, LAYERS,bind_caches,require_hook_evidence


def test_hook_validation_refuses_unknown_nonfinite_and_large_errors():
    import pytest
    good={L:1e-6 for L in LAYERS}
    require_hook_evidence({'hook_rel_err':good},1e-4)
    for value in (None,np.nan,np.inf,1e-4):
        with pytest.raises(ValueError,match='hook equivalence'):
            require_hook_evidence({'hook_rel_err':{**good,6:value}},1e-4)
    with pytest.raises(ValueError,match='hook equivalence'):require_hook_evidence({},1e-4)


def test_weight_cache_reuses_persistent_bytes_and_preserves_foreign_entries(tmp_path,monkeypatch):
    import os,pytest
    # Restore environment variables modified by the helper after this test.
    for key in ('TORCH_HOME','HF_HOME','TMPDIR','TRITON_CACHE_DIR','TORCHINDUCTOR_CACHE_DIR','FLEX_GEMM_AUTOTUNE_CACHE_PATH'):
        monkeypatch.setenv(key,os.environ.get(key,''))
    root=tmp_path/'teachers';(root/'weights').mkdir(parents=True)
    for name in ('dinotxt.pth','vitl.pth'):(root/'weights'/name).write_bytes(b'weights')
    cache=bind_caches(root)
    dest=cache/'torch/hub/checkpoints/vitl.pth'
    assert dest.is_symlink() and dest.resolve()==root/'weights/vitl.pth'
    assert bind_caches(root)==cache
    dest.unlink();dest.write_bytes(b'foreign')
    with pytest.raises(ValueError,match='foreign'):bind_caches(root)
    assert dest.read_bytes()==b'foreign'


def test_apple_recorded_pose_preserves_reference_frame():
    sys.path.insert(0,str(Path(__file__).resolve().parents[3]/'graph_pipeline/attention_lane'))
    import corpus_pass as reference
    engine=TeacherEngine(torch,reference,None,None,None,None,{},None,'cpu',1)
    meta=dict(resolve='metadata',suffix='0_180',pano_orientation=dict(pitch=.12,roll=-.07))
    # Use the reference's actual face key rather than inventing a rig convention.
    suffix,image_type=next(iter(reference.APPLE_FACE))
    meta['suffix']=suffix
    row=dict(source='apple',stored_hfov_deg=90.,stored_width=518,stored_height=518,
             fov_source='archive_manifest',image_type=image_type,metadata_json=json.dumps(meta))
    expected=reference.apple_recorded_gravity(meta,image_type)
    try:result=engine.frame_geometry(row)
    finally:engine.close()
    assert result['recorded_gravity_face']==expected['face']
    np.testing.assert_array_equal(result['recorded_gravity_up'],expected['up'])


def test_shared_forward_exclusions_and_identity(monkeypatch):
    sys.path[:0]=[str(Path(__file__).resolve().parents[3]/'scripts/archive_ingestion'),
                 str(Path(__file__).resolve().parents[3]/'graph_pipeline/attention_lane')]
    import extract_vitl_patch_stream as X
    import corpus_pass as reference
    calls=[]
    class Tower:
        scale={L-1:.5 for L in LAYERS}
        def forward(self,images,check=False):
            calls.append(('vitl',len(images)))
            token=(images.float().mean((1,2,3))>0).float()[:,None,None].expand(-1,1089,1024).contiguous()
            q=torch.zeros((len(images),2,1094,4))
            return dict(pt_al=token,pt_raw=token,global_=None,
                **{'global':torch.zeros(len(images),2048)},cls_raw=torch.zeros(len(images),1024),
                tokens={L:token for L in LAYERS},qk={L:(q,q) for L in LAYERS})
    tower=Tower();tower.X=X
    def depth(torch,model,DR,chws,fovs,device):
        calls.append(('moge',len(chws)));return [{} for _ in chws],0
    import teacher_engine
    precision={'active':False}
    class Precision:
        def __init__(self,*args):pass
        def __enter__(self):precision['active']=True
        def __exit__(self,*args):precision['active']=False
    attention=teacher_engine.reduce_attention
    def checked_attention(*args,**kwargs):
        assert precision['active'], 'attention must disable the tower TF32 mode'
        return attention(*args,**kwargs)
    monkeypatch.setattr(teacher_engine,'reduce_attention',checked_attention)
    CP=SimpleNamespace(run_moge_batch=depth,frame_geometry=reference.frame_geometry,moge_precision=Precision)
    p=dict(W_enc=torch.ones(1024,8),b_enc=torch.zeros(8),b_dec=torch.zeros(1024),
           _meta=dict(k=2,dict_size=8))
    engine=TeacherEngine(torch,CP,None,None,tower,None,{'national':p,'biel':p},np.zeros(8,np.uint8),'cpu',1)
    engine.cut_and_measure=lambda tokens,support,run,geo:(
        {'labels':np.tile(np.where(np.arange(1089)==0,255,np.arange(1089)*8//1089).astype(np.uint8),(4,1))},geo)
    rows=[dict(observation_id=str(i),pixel_sha256='pixel'+str(i),source='google',
        stored_width=518,stored_height=518,stored_hfov_deg=90.,fov_source='archive_manifest',
        image_type='img1',metadata_json='{}') for i in range(2)]
    rows[0].update(generation='native_corpus',reference_pixel_sha256='pixel0',
        historical_E_bits_hex='fffffffffffffffe',historical_C_bits_hex='0000000000000001',
        historical_U_bits_hex='0',historical_invalid_bits_hex='0')
    images=np.zeros((2,3,518,518),np.uint8);images[0]=1
    try:out=engine.batch(images,rows)
    finally:engine.close()
    assert calls==[('vitl',2),('moge',1)]
    assert [r['observation_id'] for r in out]==['0','1']
    assert [r['status'] for r in out]==['measured','mask_excluded']
    assert out[0]['al_q'].shape==(1089,1024) and out[0]['pp_heads'].shape==(4,2,8,8)
    assert out[0]['biel_atom_ids'].shape==(1089,2)
    assert out[0]['mask_origin']=='historical_pixel_verified' and not out[0]['E'][0]
    assert out[0]['C'][0] and out[0]['recomputed_mask_flag_disagreements']==2
    assert out[1]['invalid'].sum()==64 and 'al_q' not in out[1]
    np.testing.assert_allclose(out[0]['pp_heads'].sum(-1)+out[0]['nonE_heads'],1,atol=1e-6)
