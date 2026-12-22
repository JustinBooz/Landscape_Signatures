import json
import numpy as np
from tensor_store import load_tensors


def test_teacher_view_preserves_all_atoms_order_and_mask(tmp_path):
    arrays={}
    for i in range(2):
        arrays[f'{i}/biel_atom_ids']=np.tile(np.arange(64),(1089,1))+i*64
        arrays[f'{i}/biel_atom_values']=np.ones((1089,64),np.float32)*(i+1)
        arrays[f'{i}/support33']=np.r_[0,np.ones(1088)]
    np.savez(tmp_path/'batch.npz',**arrays)
    (tmp_path/'index.json').write_text(json.dumps([dict(file='batch.npz',array_row=i) for i in range(2)]))
    (tmp_path/'tensors.json').write_text(json.dumps({k:dict(kind='teacher_checkpoint_view',index='index.json') for k in ('atom_ids_raw','atom_act')}))
    t=load_tensors(tmp_path)
    ids=t['atom_ids_raw'][[1,0,1]]
    assert ids.shape==(3,1089,64)
    assert np.all(ids[:,0]==-1)
    assert ids[0,1,63]==127 and ids[1,1,63]==63
    assert np.all(t['atom_act'][0][0]==0)
    assert t['atom_act'][1][1,63]==2
