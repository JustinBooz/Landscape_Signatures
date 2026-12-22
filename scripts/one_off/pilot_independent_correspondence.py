#!/usr/bin/env python3
import json,hashlib,time
from pathlib import Path
import cv2,numpy as np,pandas as pd,torch,transformers
from PIL import Image
from transformers import AutoImageProcessor,AutoModelForKeypointMatching
import audit_full_capture_photographic_overlap as core
BASE=core.INPUT;OUT=BASE/'efficientloftr_pilot'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
 torch.set_num_threads(2);cv2.setNumThreads(1);torch.manual_seed(20260924)
 source=json.loads((OUT/'model_source.json').read_text());snapshot=Path(source['snapshot'])
 processor=AutoImageProcessor.from_pretrained(snapshot,local_files_only=True)
 model=AutoModelForKeypointMatching.from_pretrained(snapshot,local_files_only=True).eval().to('cuda')
 def match(a,b):
  inputs=processor([Image.fromarray(a),Image.fromarray(b)],return_tensors='pt').to('cuda')
  with torch.inference_mode():y=model(**inputs)
  z=processor.post_process_keypoint_matching(y,[[(518,518),(518,518)]],threshold=0.0)[0]
  return {k:v.detach().cpu().numpy() for k,v in z.items()}
 base=np.asarray(Image.open(core.OUT/'images/9718960.png').convert('RGB'));self_result=match(base,base);shift=cv2.warpAffine(base,np.float32([[1,0,11],[0,1,7]]),(518,518));shift_result=match(base,shift);blank=match(np.zeros_like(base),np.zeros_like(base))
 def err(z,delta):return float(np.median(np.linalg.norm(z['keypoints1']-z['keypoints0']-delta,axis=1))) if len(z['keypoints0']) else None
 checks={'self_matches':len(self_result['keypoints0']),'self_error':err(self_result,[0,0]),'shift_matches':len(shift_result['keypoints0']),'shift_error':err(shift_result,[11,7]),'blank_matches':len(blank['keypoints0'])}
 checks['pass']=bool(checks['self_matches']>=20 and checks['self_error']<1 and checks['shift_matches']>=20 and checks['shift_error']<2 and checks['blank_matches']==0)
 core.write_json(OUT/'implementation_checks.json',checks);print(checks,flush=True)
 assert checks['pass'],'Implementation probes failed; do not interpret comparisons'
 rows=pd.read_parquet(core.OUT/'rectangles.parquet').set_index('rectangle_id');results=[];images={}
 for rid in [16,17]:
  gs=[int(rows.loc[rid,c]) for c in ['global_index_c_p','global_index_d_p','global_index_c_q','global_index_d_q']]
  for g in gs:images[g]=np.asarray(Image.open(core.OUT/'images'/f'{g}.png').convert('RGB'))
  for i,j,role in [(0,1,'same_place_cross_capture'),(2,3,'same_place_cross_capture'),(0,2,'same_capture_different_place'),(1,3,'same_capture_different_place'),(0,3,'cross_capture_different_place'),(1,2,'cross_capture_different_place')]:
   a,b=sorted([gs[i],gs[j]]);t=time.monotonic();z=match(images[a],images[b]);x=z['keypoints0'];y=z['keypoints1'];assert np.isfinite(x).all() and np.isfinite(y).all()
   result={'rectangle_id':rid,'a':a,'b':b,'role':role,'matches':len(x),'seconds':time.monotonic()-t,'source_hashes':[sha(core.OUT/'images'/f'{g}.png') for g in [a,b]],'correspondences':{k:v.tolist() for k,v in z.items()}}
   for kind,minimum in [('homography',4),('fundamental',8)]:
    mat=mask=None;cv2.setRNGSeed((20260924+a+b)%(2**31-1))
    if len(x)>=minimum:
     if kind=='homography':mat,mask=cv2.findHomography(x,y,cv2.RANSAC,3.,maxIters=10000,confidence=.999)
     else:mat,mask=cv2.findFundamentalMat(x,y,cv2.FM_RANSAC,2.,.999,10000)
    good=np.zeros(len(x),bool) if mask is None else mask.ravel().astype(bool)
    result[kind]={'inliers':int(good.sum()),'support_a':core.support(x[good]),'support_b':core.support(y[good]),'matrix':None if mat is None else mat.tolist(),'inlier_mask':good.tolist()}
   results.append(result);core.write_json(OUT/'pairs.json',results);print(rid,role,len(x),result['homography']['inliers'],flush=True)
 core.write_json(OUT/'complete.json',{'complete':True,'source':source,'model_files':{p.name:sha(p) for p in snapshot.iterdir() if p.suffix in ['.json','.safetensors']},'processor':processor.to_dict(),'transformers':transformers.__version__,'torch':torch.__version__,'opencv':cv2.__version__,'script':sha(__file__),'spec':sha(core.REPO/'v2/independent_correspondence_pilot_20260924.md'),'checks':checks,'pairs':len(results),'pairs_sha256':sha(OUT/'pairs.json'),'scope':'Exploratory correspondence feasibility only; no semantic or independence certification'})
if __name__=='__main__':main()
