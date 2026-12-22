#!/usr/bin/env python3
"""Diagnose failed matcher probes; never changes pilot admission or settings."""
import json,hashlib,inspect
from pathlib import Path
import numpy as np,torch,cv2,transformers
from PIL import Image
from transformers import AutoImageProcessor,AutoModelForKeypointMatching
from efficientloftr_diagnostic_patch import install,battery
ROOT=Path(__file__).resolve().parents[2];BASE=ROOT/'graph_pipeline/outputs_v2_7b/landscape_content_separation_20260923/full_capture_crossings_20260924';OUT=BASE/'efficientloftr_pilot/corrected_coordinate_diagnostic'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
 OUT.mkdir(exist_ok=True);torch.set_num_threads(2);cv2.setNumThreads(1);torch.manual_seed(20260924)
 battery();source=json.loads((BASE/'efficientloftr_pilot/model_source.json').read_text());model=install(AutoModelForKeypointMatching.from_pretrained(source['snapshot'],local_files_only=True).eval().cuda())
 a=np.asarray(Image.open(BASE/'photographic_overlap/images/9718960.png').convert('RGB'));shift=cv2.warpAffine(a,np.float32([[1,0,11],[0,1,7]]),(518,518));rows=[]
 for fast in [True,False]:
  processor=AutoImageProcessor.from_pretrained(source['snapshot'],local_files_only=True,use_fast=fast)
  for name,x,y,delta in [('self',a,a,[0,0]),('shift',a,shift,[11,7]),('blank',np.zeros_like(a),np.zeros_like(a),[0,0])]:
   inputs=processor([Image.fromarray(x),Image.fromarray(y)],return_tensors='pt').to('cuda')
   with torch.inference_mode():output=model(**inputs)
   points=output.keypoints[0].detach().cpu().numpy()*518;matches=output.matches[0].detach().cpu().numpy();scores=output.matching_scores[0].detach().cpu().numpy();valid=(matches>=0)&(scores>0)
   p=points[0][valid[0]];q=points[1][valid[1]];assert len(p)==len(q)
   z=processor.post_process_keypoint_matching(output,[[(518,518),(518,518)]],threshold=0)[0]
   pi=z['keypoints0'].cpu().numpy();qi=z['keypoints1'].cpu().numpy()
   path=OUT/f'{fast}_{name}.npz';np.savez_compressed(path,raw_points=points,matches=matches,scores=scores,p=p,q=q,processed_p=pi,processed_q=qi)
   r={'fast_requested':fast,'processor_class':type(processor).__name__,'case':name,'input_tensor_shape':list(inputs['pixel_values'].shape),'matches':len(p),'float_median_error':float(np.median(np.linalg.norm(q-p-delta,axis=1))) if len(p) else None,'integer_median_error':float(np.median(np.linalg.norm(qi-pi-delta,axis=1))) if len(p) else None,'score_quantiles':np.quantile(scores[0][valid[0]],[0,.5,1]).tolist() if len(p) else [],'array_sha256':sha(path)};rows.append(r);print(r,flush=True)
  (OUT/f'processor_{fast}.json').write_text(json.dumps(processor.to_dict(),indent=2)+'\n')
 report={'complete':True,'source':source,'script':sha(__file__),'patch':sha(Path(__file__).with_name('efficientloftr_diagnostic_patch.py')),'transformers':transformers.__version__,'results':rows,'scope':'diagnosis only; failed original pilot remains failed; no real-pair or semantic interpretation'}
 (OUT/'complete.json').write_text(json.dumps(report,indent=2)+'\n')
if __name__=='__main__':main()
