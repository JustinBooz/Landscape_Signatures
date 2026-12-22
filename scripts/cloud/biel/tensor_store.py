"""Lazy access to retained teacher tensors; preserve all 64 atom coefficients."""
import json
from pathlib import Path
import numpy as np

BIG={'al_q':'al_q','al_s':'al_s','atom_ids_raw':'biel_atom_ids','atom_act':'biel_atom_values'}

class TeacherFieldView:
    """Read only requested training rows; group reads by checkpoint archive."""
    def __init__(self,root,index,field):
        self.root=Path(root);self.index=index;self.field=field
        self.shape=(len(index),1089,1024) if field=='al_q' else ((len(index),1089) if field=='al_s' else (len(index),1089,64))
    def __getitem__(self,selection):
        ids=np.arange(len(self.index))[selection];scalar=np.ndim(ids)==0;ids=np.atleast_1d(ids)
        result=[None]*len(ids);groups={}
        for j,i in enumerate(ids):groups.setdefault(self.index[int(i)]['file'],[]).append((j,int(i)))
        for name,positions in groups.items():
            with np.load(self.root/name,allow_pickle=False) as z:
                for j,i in positions:
                    k=str(self.index[i]['array_row'])+'/';x=z[k+BIG[self.field]]
                    if self.field in ('atom_ids_raw','atom_act'):
                        x=x.copy();e=z[k+'support33'].reshape(-1)>=.5
                        if self.field=='atom_ids_raw':x[~e]=-1
                        else:x[~e]=0
                    result[j]=x
        out=np.stack(result)
        return out[0] if scalar else out

def load_tensors(root):
    root=Path(root);spec=json.loads((root/'tensors.json').read_text());index=None;out={}
    for key,entry in spec.items():
        if isinstance(entry,str):out[key]=np.load(root/entry,mmap_mode='r',allow_pickle=False)
        else:
            if entry.get('kind')!='teacher_checkpoint_view':raise ValueError('unknown tensor view')
            if index is None:index=json.loads((root/entry['index']).read_text())
            out[key]=TeacherFieldView(root,index,key)
    return out

