"""Metadata-only exact released-score row plan for the frozen Task2 roster."""
import gzip,hashlib,io,json,resource,struct,time,zipfile
from pathlib import Path
import numpy as np
ROOT=Path('/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex')
T2=ROOT/'task2_panorama_roster_20261229'
OUT=ROOT/'task4_configuration_repeat_20261229'
SOURCE=ROOT/'national_repeat_overlap_20261228/candidate_views_actual_v1_operation/run/candidate_views.jsonl.gz'
RELEASE=Path('/media/jubooz/EXTERNAL_1/mlaxes_local2048_release_20261007')
MODEL='9cccd25cb95570f75faa3edb8a9c27758342b907a4432e4f9a48af210dd1d475'
READ=0

def read(p):
 global READ
 b=p.read_bytes();READ+=len(b);assert READ<=256*2**20;return b

def stat(p):
 s=p.stat();return dict(path=str(p),bytes=s.st_size,mtime_ns=s.st_mtime_ns,inode=s.st_ino,device=s.st_dev)

def npy_metadata(z,name):
 global READ
 b=z.read(name);READ+=len(b);assert READ<=256*2**20
 return np.load(io.BytesIO(b),allow_pickle=False)

def main():
 global READ
 started=time.monotonic();OUT.mkdir(exist_ok=False)
 raw=read(SOURCE);assert hashlib.sha256(raw).hexdigest()=='855b4a9efcbe3a3fcf31b63da2b1a385ec75bc42effd5e209f2cb5b45c10a935'
 common=[json.loads(l) for l in read(T2/'common_view_manifest.jsonl').splitlines()]
 wanted={x['image_uid']:(v['capture_id'],x['view_slot']) for v in common for x in v['views']}
 selected={}
 with gzip.GzipFile(fileobj=io.BytesIO(raw)) as f:
  for line in f:
   READ+=len(line);assert READ<=256*2**20
   x=json.loads(line)
   if x['image_uid'] in wanted:
    cid,slot=wanted[x['image_uid']]
    assert x['capture_id']==cid and x['view_slot']==slot and x['capture_track']==0 and x['support_status']==0
    assert x['image_uid'] not in selected
    selected[x['image_uid']]={k:x[k] for k in ['image_uid','capture_id','global_index','view_slot','usable_bits','n_usable','group_id','capture_track','dev_sample','development_only']}
 assert len(selected)==2680
 mpath=RELEASE/'release/scores.json';raw=read(mpath);manifest=json.loads(raw);manifest_sha=hashlib.sha256(raw).hexdigest()
 assert manifest['model']==MODEL and manifest['axes']==2112
 record=manifest['view_scores'];assert record['dtype']=='float16' and record['identity']['model']==MODEL
 assert record['identity']['axes']=='48af656b81e4d8787be900145a847f69847b7abd48b9c8f0944783d48d2d8528'
 assert hashlib.sha256(read(Path('graph_pipeline/explanatory_axes/multilevel/score.py'))).hexdigest()==record['identity']['score_code']
 files=record['files'];cache={};selected_shards={};plan=[]
 def indices(k):
  if k not in cache:
   e=files[k];p=Path(e['path']);s=stat(p);assert s['bytes']==e['bytes'] and s['mtime_ns']==e['mtime_ns']
   with zipfile.ZipFile(p) as z:a=npy_metadata(z,'global_index.npy')
   assert 0<len(a)<=512 and np.all(np.diff(a)>0)
   cache[k]=a
  return cache[k]
 for uid,row in sorted(selected.items(),key=lambda kv:kv[1]['global_index']):
  g=row['global_index'];lo,hi=0,len(files)
  while lo<hi:
   mid=(lo+hi)//2
   if int(indices(mid)[-1])<g:lo=mid+1
   else:hi=mid
  assert lo<len(files);ind=indices(lo);offset=int(np.searchsorted(ind,g));assert offset<len(ind) and int(ind[offset])==g
  if lo not in selected_shards:
   e=files[lo];p=Path(e['path'])
   with zipfile.ZipFile(p) as z:
    meta={k:npy_metadata(z,k+'.npy') for k in ['capture_id','support_bits','observed_cells']}
    info=z.getinfo('scores.npy');assert info.compress_type==zipfile.ZIP_STORED
    with z.open('scores.npy') as f:
     version=np.lib.format.read_magic(f);shape,fortran,dtype=np.lib.format._read_array_header(f,version);header=f.tell()
    assert shape==(len(ind),2112) and not fortran and dtype==np.dtype('float16')
    with p.open('rb') as f:
     f.seek(info.header_offset);h=f.read(30);name_len,extra_len=struct.unpack_from('<HH',h,26)
    data_offset=info.header_offset+30+name_len+extra_len+header
   selected_shards[lo]={'identity':stat(p),'release_identity':e,'score_data_offset':data_offset,'score_shape':list(shape),'dtype':'float16','zip_member_stored':True,'metadata':meta}
  shard=selected_shards[lo];meta=shard['metadata']
  assert int(meta['capture_id'][offset])==row['capture_id'] and int(meta['support_bits'][offset])==row['usable_bits'] and int(meta['observed_cells'][offset])==row['n_usable']
  plan.append(dict(row,shard_index=lo,row_in_shard=offset,score_byte_offset=shard['score_data_offset']+offset*2112*2))
 for s in selected_shards.values():del s['metadata']
 roster=[json.loads(l) for l in read(T2/'roster.jsonl').splitlines()];components=sorted({p['component_id'] for p in roster if p['paired']})
 fold=[{'held_out_component':c,'test_places':sum(p['component_id']==c and p['paired'] for p in roster),'excluded_places_all':sum(p['component_id']==c for p in roster),'training_places':sum(p['component_id']!=c for p in roster)} for c in components]
 result={'schema':'task4_score_support/1','at':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),'score_values_read':0,'model':MODEL,'score_manifest':dict(stat(mpath),sha256=manifest_sha),'score_producer':record['identity'],'candidate_source':dict(stat(SOURCE),sha256=hashlib.sha256(read(SOURCE)).hexdigest()),'task2_inputs':{n:dict(stat(T2/n),sha256=hashlib.sha256(read(T2/n)).hexdigest()) for n in ['roster.jsonl','common_view_manifest.jsonl','contrast_graph.jsonl']},'selected_rows':plan,'shards':{str(k):v for k,v in selected_shards.items()},'counts':{'places':335,'captures':670,'selected_views':len(plan),'selected_shards':len(selected_shards),'index_shards_inspected':len(cache)},'folds':fold,'forecast_selected_feature_bytes':len(plan)*2112*2,'accounting':{'logical_bytes_read_metered':READ,'wall_seconds':time.monotonic()-started,'cpu_seconds':time.process_time(),'rss_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024},'limits':'metadata only256MiB; small ZIP/header/stat accesses additional, score values zero','source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
 (OUT/'support.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps({k:result[k] for k in ['counts','folds','forecast_selected_feature_bytes','accounting']}))
if __name__=='__main__':main()
