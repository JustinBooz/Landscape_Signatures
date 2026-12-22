"""Freeze the working content baseline and score the existing development panel.
No geography, new fitting, corpus scoring, or geometry replacement.
"""
import json,hashlib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from pilot import OUT,BASE,representation,infer,save

def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(4<<20),b''):h.update(b)
 return h.hexdigest()

def run():
 dest=BASE/'continuation';dest.mkdir(exist_ok=True)
 chosen=json.loads((OUT/'confidence/production_sparse_atoms_expanded_selection.json').read_text())
 checkpoint=OUT/'confidence'/(chosen['tag']+'.npz');z=np.load(checkpoint)
 f=pd.read_parquet(OUT/'frames.parquet');t=pd.read_parquet(OUT/'tokens.parquet');x=representation('production_sparse_atoms')
 # Use all retained observations to provide the visual descriptor for the next
 # developmental step. These are explicitly not the held-out-query test scores.
 q,_=infer(x,t.image.to_numpy(),t.cell.to_numpy(),z['mu'],z['V'],.01,len(f))
 columns=['frame','global_row','uid','source','parent','block5km','lv95_easting','lv95_northing','coverage','split']
 scores=f[columns].copy();scores['observed_token_count']=t.groupby('image').size().reindex(f.index).to_numpy()
 for k in range(q.shape[1]):scores[f'content_{k:03d}']=q[:,k]
 scores.to_parquet(dest/'development_visual_scores.parquet',index=False)
 receipt={'status':'working_content_baseline_frozen','role':'initial content component for the continued multilevel model; not a national instrument or final rank','checkpoint':str(checkpoint),'checkpoint_sha256':sha(checkpoint),'rank':chosen['rank'],'loading_parameters':chosen['loading_parameters'],'target':'normalized complete sparse atom codes with a training position mean and shared full-atom loadings','tokens_retained':True,'positions_retained':True,'scoring':'all observed retained cells, no coordinates or neighbors in inference','panel_images':len(f),'panel_tokens':len(t),'scores_sha256':sha(dest/'development_visual_scores.parquet'),'script_sha256':sha(__file__),'next':['separate incremental configuration capacity','geographic recurrence and distinct visual/place estimates','conditional CLS','measured naming and corpus consumers'],'limitations':['the previous test set is now development evidence','scores are 512 pilot photographs only','these coefficients do not replace the token-field image geometry','support recorded; calibrated posterior uncertainty not yet established','geographic fitting and national scoring have not run']}
 save(dest/'working_baseline.json',receipt);print(json.dumps({'images':len(f),'tokens':len(t),'rank':q.shape[1],'output':str(dest)},indent=2))
if __name__=='__main__':
 with threadpool_limits(limits=4):run()
