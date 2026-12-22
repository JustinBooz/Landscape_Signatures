#!/usr/bin/env python3
"""Capture-profile example contact sheets, all axes. No semantic selection."""
# v2 of multilevel_atlas_examples_20261009.py (Claude, New Maps lane, 2026-10-09): identical selection and outputs; only the archive read is sequential (stream mode, one reader) because all remaining archives sit on one USB spinning disk (Data_1).
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','2')
from pathlib import Path
import sys,json,hashlib,io,time
import numpy as np,pandas as pd,pyarrow.parquet as pq
from PIL import Image,ImageDraw
ROOT=Path('/home/jubooz/landscape_signatures');sys.path.insert(0,str(ROOT/'graph_pipeline'))
from corpus_tars import open_tar,member_name
REL=Path('/media/jubooz/EXTERNAL_1/mlaxes_local2048_release_20261007');OUT=Path('/media/jubooz/EXTERNAL_3/multilevel_atlas_20261009');PUB=OUT/'public';PUB.mkdir(exist_ok=True)
CACHE=OUT/'example_work';CACHE.mkdir(exist_ok=True);(PUB/'photos').mkdir(exist_ok=True)
manifest=json.loads((REL/'release/scores.json').read_text())
if not (CACHE/'sample.npz').exists():
 ids=[];scores=[]
 for f in manifest['capture_shards']:
  z=np.load(f);c=z['capture_id'];h=c.astype('uint64')+np.uint64(20261009);h=(h^(h>>np.uint64(30)))*np.uint64(0xbf58476d1ce4e5b9);h=(h^(h>>np.uint64(27)))*np.uint64(0x94d049bb133111eb);h=h^(h>>np.uint64(31));take=(h%np.uint64(512))==0
  if take.any():ids.append(c[take]);scores.append(np.load(str(z['mean_path']),mmap_mode='r')[take].copy())
 np.savez(CACHE/'sample.npz',capture_id=np.concatenate(ids),scores=np.concatenate(scores))
z=np.load(CACHE/'sample.npz');ids=z['capture_id'];x=z['scores'];selected={};allids=set()
for axis in range(x.shape[1]):
 order=np.argsort(x[:,axis],kind='stable');picked=[]
 for name,q in [('low',.02),('high',.98)]:
  j=order[int(q*(len(order)-1))];cid=int(ids[j]);allids.add(cid);picked.append({'capture_id':cid,'band':name,'score':float(x[j,axis]),'image':f'photos/{cid}.jpg','selection_quantile':q})
 selected[str(axis+1)]=picked
meta_path=CACHE/'frames.parquet'
if not meta_path.exists():
 rows=pq.read_table(ROOT/'graph_pipeline/outputs_v2_vitl_multilevel_axes_20261002/rows.parquet',columns=['global_index','capture_id','n_usable','canonical_row'],filters=[('capture_id','in',list(allids))]).to_pandas()
 rows=rows[(rows.n_usable>0)&(rows.global_index==rows.canonical_row)]
 wanted=set(rows.global_index);parts=[]
 for batch in pq.ParquetFile(ROOT/'graph_pipeline/outputs_v2_vitl/manifest.parquet').iter_batches(batch_size=200000,columns=['global_index','embedding_file','image_id','sample_key','image_uid','source','suffix','crop_version','image_type']):
  df=batch.to_pandas();df=df[df.global_index.isin(wanted)]
  if len(df):parts.append(df)
 frames=rows.merge(pd.concat(parts),on='global_index',validate='one_to_one');frames.to_parquet(meta_path,index=False)
frames=pd.read_parquet(meta_path)
for a,examples in selected.items():
 for e in examples:e['global_index']=frames.loc[frames.capture_id==e['capture_id'],'global_index'].astype(int).tolist()
# Extract into a resumable private cache; reuse only exact image identities.
from concurrent.futures import ThreadPoolExecutor

def extract(item):
 ef,g=item;want={member_name(r):r for r in g.itertuples() if not (CACHE/f'{r.global_index}.jpg').exists()};receipt=[]
 if not want:return receipt
 try:
  tf,path,status=open_tar(embedding_file=ef,stream=True)   # v2 (Claude 2026-10-09): sequential stream read; the seek pattern capped the USB spinner at ~50 MB/s
  with tf:
   for member in tf:
    if member.name not in want:continue
    r=want.pop(member.name);raw=tf.extractfile(member).read();im=Image.open(io.BytesIO(raw)).convert('RGB');im.thumbnail((256,256));tmp=CACHE/f'{r.global_index}.tmp.jpg';im.save(tmp,quality=85);tmp.replace(CACHE/f'{r.global_index}.jpg');receipt.append({'global_index':int(r.global_index),'tar':str(path),'identity_status':status,'pixel_sha256':hashlib.sha256(raw).hexdigest()})
    if not want:break
 except Exception as ex:receipt.append({'archive':str(ef),'error':str(ex)})
 return receipt
log=CACHE/'retrieval.jsonl'
with ThreadPoolExecutor(int(os.environ.get('EXAMPLES_READERS','1'))) as pool,log.open('a') as f:   # v2: one sequential reader per spinning disk
 for result in pool.map(extract,list(frames.groupby('embedding_file'))):
  for r in result:f.write(json.dumps(r)+'\n')
  f.flush()
missing=[]
for cid,g in frames.groupby('capture_id'):
 images=[]
 for gi in g.global_index:
  path=CACHE/f'{gi}.jpg'
  if path.exists():images.append(Image.open(path).copy())
 if len(images)!=len(g):missing.append(int(cid))
 if not images:continue
 sheet=Image.new('RGB',(256*len(images),280),'#111111');draw=ImageDraw.Draw(sheet)
 for i,(im,gi) in enumerate(zip(images,g.global_index)):
  sheet.paste(im,(256*i+(256-im.width)//2,(256-im.height)//2));draw.text((256*i+5,260),str(gi),fill='white')
 sheet.save(PUB/'photos'/f'{cid}.jpg',quality=84)
result={'model':manifest['model'],'axes':selected,'sample_captures':len(ids),'sample_rule':'SplitMix64 of capture_id plus 20261009 modulo 512 equals zero; deterministic 1/512 subset, display only','selection':'nearest empirical 2nd/98th percentile capture profile in the display sample; supported canonical views shown together','meaning':'capture-mean score, not each individual view score; unmasked thumbnails retain context','missing_capture_images':missing}
(PUB/'examples.json').write_text(json.dumps(result));(OUT/'examples.done.json').write_text(json.dumps({'axes':len(selected),'captures':len(allids),'missing':len(missing),'finished':time.time()}));print('examples completed',len(allids),'missing',len(missing),flush=True)
