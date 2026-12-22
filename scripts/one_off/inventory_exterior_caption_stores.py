import json
from pathlib import Path
import pandas as pd
root=Path('/home/jubooz/landscape_signatures/v2_data/caption_campaign')
result=[];unique_full=set();unique_crop=set()
for s in [root,*sorted((root/'targeted').iterdir())]:
 if s.name=='exterior_v1' or not (s/'captions').exists():continue
 for p in sorted((s/'captions').glob('arm-empty_*.jsonl')):
  u=set();records=0
  with p.open() as f:
   for line in f:
    r=json.loads(line)
    if r.get('type')=='caption':u.add(r['image_uid']);records+=1
  kind='crop' if s.name=='region_crops' else 'whole'
  (unique_crop if kind=='crop' else unique_full).update(u)
  a=dict(store=str(s),family=p.stem,records=records,unique_uids=len(u),kind=kind,bytes=p.stat().st_size)
  result.append(a);print(a,flush=True)
report=dict(stores=result,unique_whole_image_uids=len(unique_full),unique_crop_uids=len(unique_crop),caption_records=sum(x['records'] for x in result))
out=Path('/home/jubooz/landscape_signatures/graph_pipeline/outputs_v2_vitl_exterior_mask_v1_20260925/caption_inventory.json');out.write_text(json.dumps(report,indent=2)+'\n');print('TOTAL',report['unique_whole_image_uids'],report['unique_crop_uids'],report['caption_records'])
