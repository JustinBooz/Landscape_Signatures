#!/usr/bin/env python3
"""Corrected bundle adapter fixture: UID reorder, zero exclusion and source refusal."""
import json,tempfile
from pathlib import Path
import numpy as np
import pandas as pd
import prepare_tunnel_explanatory_bundle as M

def put(p,x):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(x))
def main():
    names=('GP','SOURCE','OUT','RECON','SELECTOR','CELLS','N');old={n:getattr(M,n) for n in names}
    try:
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);M.GP=root/'graph_pipeline';M.SOURCE=M.GP/'outputs_v2_vitl_tunnel';M.OUT=M.SOURCE/'explanatory_axes_20260924'
            M.RECON=M.GP/'recon.json';M.SELECTOR=M.GP/'outputs_v2_7b/interrogation/sae_train_selector.npy';M.CELLS=root/'frame_cell.npy';M.N=6
            M.SOURCE.mkdir(parents=True);M.SELECTOR.parent.mkdir(parents=True)
            uid=[f'u{i}' for i in range(6)];order=np.array([2,0,5,1,4,3])
            xy=np.tile(np.array([2600000.,1200000.]),(6,1));sites={}
            for i in range(20):
                for j in range(20):
                    q=np.array([[2600000.+5000*i,1200000.+5000*j]])
                    sites.setdefault(int(M.A.block_split(q)[0]),q[0])
            assert len(sites)==4
            for row,fold in zip([0,2,3,5],range(4)):xy[row]=sites[fold]
            man=pd.DataFrame(dict(image_uid=np.array(uid)[order],lv95_easting=xy[:,0],lv95_northing=xy[:,1]))
            man.to_parquet(M.SOURCE/'manifest.parquet',index=False)
            pd.DataFrame({'image_uid':uid}).to_parquet(M.GP/'outputs_v2_7b/manifest.parquet',index=False)
            np.save(M.SELECTOR,np.array([1,1,1,1,0,1],bool));put(M.SELECTOR.with_suffix('.provenance.json'),{'fixture':True})
            np.save(M.CELLS,np.arange(6,dtype=np.int64))
            x=np.ones((6,4),np.float16);x[1]=0
            mm=np.memmap(M.SOURCE/'embeddings_normed.mmap',mode='w+',dtype=np.float16,shape=x.shape);mm[:]=x;mm.flush();del mm
            put(M.SOURCE/'embeddings_normed_shape.json',dict(complete=True,variant='vitl_tunnel_v2',shape=[6,4],dtype='float16'))
            put(M.SOURCE/'V2_ALIGNMENT_ATTESTED.marker',{'variant':'vitl_tunnel_v2'})
            put(M.RECON,dict(complete=True,rows=6))
            M.prepare(chunk=2);M.prepare(chunk=2)
            meta,a,_=M.A.load_bundle(M.OUT/'input')
            assert a['rows'].tolist()==[0,2,3,5]
            assert len(a['uids'])==4 and meta['provenance']['excluded_zero_vectors_in_view']==1
            assert (M.OUT/'prepare.done.json').exists()
    finally:
        for n,v in old.items():setattr(M,n,v)
    print('Corrected explanatory bundle fixture PASS')
if __name__=='__main__':main()
