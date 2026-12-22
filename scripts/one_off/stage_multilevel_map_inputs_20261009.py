#!/usr/bin/env python3
"""Single-reader, resumable byte-verified NVMe staging. Never alters sources."""
import hashlib, json, os, time
from pathlib import Path
MANIFEST=Path('/media/jubooz/EXTERNAL_1/mlaxes_local2048_release_20261007/release/places/places.json')
ROOT=Path('/media/jubooz/DISK_4/multilevel_map_input_cache_20261009')
CHUNK=8*1024*1024

def identity(p):
 s=p.stat()
 return dict(size=s.st_size,mtime_ns=s.st_mtime_ns,ctime_ns=s.st_ctime_ns,device=s.st_dev,inode=s.st_ino)

def digest(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  while b:=f.read(CHUNK): h.update(b)
 return h.hexdigest()

def atomic_json(p,obj):
 tmp=p.with_suffix(p.suffix+'.partial')
 with tmp.open('w') as f:
  json.dump(obj,f,indent=2); f.flush(); os.fsync(f.fileno())
 os.replace(tmp,p)

def main():
 ROOT.mkdir(parents=True,exist_ok=True)
 (ROOT/'receipts').mkdir(exist_ok=True)
 manifest_bytes=MANIFEST.read_bytes(); manifest_sha=hashlib.sha256(manifest_bytes).hexdigest()
 m=json.loads(manifest_bytes)
 scope=[(str(MANIFEST),'manifest'),(m['metadata'],'metadata')]+[(p,k) for k in ['observed_shards','place_predictions'] for p in m[k]]
 total=sum(Path(p).stat().st_size for p,k in scope)
 assert __import__('shutil').disk_usage(ROOT).free>total, 'Insufficient disk space'
 entries={}; completed=0
 print(f'START files={len(scope)} bytes={total}',flush=True)
 for i,(source,kind) in enumerate(scope):
  src=Path(source); dst=ROOT/'files'/kind/src.name; dst.parent.mkdir(parents=True,exist_ok=True)
  receipt=ROOT/'receipts'/(hashlib.sha256(source.encode()).hexdigest()+'.json')
  before=identity(src)
  item=None
  if receipt.exists() and dst.exists():
   old=json.loads(receipt.read_text())
   if old['source_identity']==before and old['destination_identity']==identity(dst):
    # Read-back on each resume; a cached stat alone never certifies cached bytes.
    if digest(dst)==old['sha256']: item=old
  if item is None:
   tmp=dst.with_suffix(dst.suffix+'.partial'); h=hashlib.sha256()
   with src.open('rb') as inf,tmp.open('wb') as outf:
    while b:=inf.read(CHUNK): h.update(b); outf.write(b)
    outf.flush(); os.fsync(outf.fileno())
   after=identity(src)
   assert before==after, f'Source changed during copy: {src}'
   sha=h.hexdigest()
   assert tmp.stat().st_size==before['size'] and digest(tmp)==sha, f'Destination readback mismatch: {dst}'
   assert identity(src)==before, f'Source changed during verification: {src}'
   os.replace(tmp,dst)
   item=dict(source=source,source_resolved=str(src.resolve()),destination=str(dst),kind=kind,sha256=sha,source_identity=before,destination_identity=identity(dst),verified_unix=time.time())
   atomic_json(receipt,item)
  item['bytes']=before['size']; item['destination_mtime_ns']=item['destination_identity']['mtime_ns']
  entries[source]=item; completed+=before['size']
  print(f'VERIFIED {i+1}/{len(scope)} bytes={completed}/{total} {kind}/{src.name}',flush=True)
 # Ensure no source or cache changed after verification while later files copied.
 for source,item in entries.items():
  assert identity(Path(source))==item['source_identity'], f'Source changed before ready: {source}'
  assert identity(Path(item['destination']))==item['destination_identity']
 assert digest(MANIFEST)==manifest_sha
 atomic_json(ROOT/'READY.json',dict(schema=1,model=m['model'],manifest=str(MANIFEST),manifest_sha256=manifest_sha,file_count=len(entries),bytes=total,created_unix=time.time(),files=entries,mean_arrays='Not copied; use existing verified DISK_4 human_study_options_20261009/model_cache.'))
 print('READY '+str(ROOT/'READY.json'),flush=True)
if __name__=='__main__': main()
