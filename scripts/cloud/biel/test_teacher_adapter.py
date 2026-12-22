import numpy as np
from teacher_adapter import one_tensors


def test_native_geometry_atoms_and_attention():
    labels=np.tile(np.arange(1089)%8,(4,1)).astype(np.uint8)
    pp=np.zeros((4,8,8),np.float32);pp[:,0,1]=.7;pp[:,1,0]=.2
    r=dict(status='measured',support33=np.ones(1089),cell_depth=np.full((33,33),10.),cell_valid=np.ones((33,33)),cell_normals=np.zeros((33,33,3)),camera=dict(crop_hfov_deg=90,level_by_construction=False),biel_atom_ids=np.tile(np.arange(64),(1089,1)),biel_atom_values=np.ones((1089,64)),labels=labels,node_dist=np.full((4,8),10.),node_tier=np.ones((4,8)),pp=pp,al_q=np.zeros((1089,1024),np.int8),al_s=np.ones(1089),fov_known=True)
    r['cell_depth'][0,0]=np.inf;r['cell_valid'][0,0]=0
    r['cell_depth'][0,1]=100.
    t=one_tensors(r,dict(source='apple',fov_variant=None),0)
    assert t['atom_ids_raw'].shape==(1,1089,64)
    assert np.isnan(t['logd'][0,0]) and t['tier'][0,0]==3
    assert np.isclose(t['logd'][0,1],np.log(100))
    a=t['pair_a'][0];b=t['pair_b'][0]
    assert np.isclose(t['pair_attention'][0,(a==0)&(b==1)][0],.7)
    assert np.isclose(t['pair_attention'][0,(a==1)&(b==0)][0],.2)
