"""Copy immutable exact Gram caches and verify every completed payload SHA locally."""
import datetime,hashlib,json,shlex,subprocess,time,traceback
from pathlib import Path
B=Path('/home/jubooz/landscape_signatures/v2_data/mlaxes_h200_20261005')
ROOT=Path('/media/jubooz/Data_1/cloud_axis_structure_20261006/exact_grams')
STAGE=B/'learned_stage';STAGE.mkdir(exist_ok=True)
def save(p,x):
 t=p.with_suffix('.tmp');t.write_text(json.dumps(x,indent=2));t.replace(p)
def once():
 receipts=[]
 enabled={p['id'] for p in json.loads((B/'adaptive/cloud_config.json').read_text())['pods'] if p.get('enabled',True)}
 for pod,rel in [('s8eqs9n3jrr63x','transfer/ssh_argv.json'),('7yjvb4hzcgpldn','parallel/ssh_argv.json')]:
  if pod not in enabled:
   receipts.append(dict(pod=pod,state='disabled_preserved'));continue
  argv=json.loads((B/rel).read_text());dest=ROOT/pod;dest.mkdir(parents=True,exist_ok=True)
  exists=subprocess.run(argv+['test -d /workspace/exact_grams'],capture_output=True,timeout=30)
  if exists.returncode==1:receipts.append(dict(pod=pod,state='not_created'));continue
  exists.check_returncode()
  subprocess.run(['rsync','-rt','--partial','--partial-dir=.rsync-partial','--timeout=1800','--exclude=*.partial','--exclude=*.tmp','-e',shlex.join(argv[:-1]),argv[-1]+':/workspace/exact_grams/',str(dest)+'/'],check=True,timeout=1900)
  proofpath=dest/'local_verified.json';old=json.loads(proofpath.read_text()) if proofpath.exists() else {};proof={}
  for meta in dest.glob('*/*.json'):
   if meta.name=='identity.json':continue
   m=json.loads(meta.read_text());p=meta.with_suffix('.bin')
   if not p.exists():continue
   st=p.stat();key=str(p.relative_to(dest));rec=dict(bytes=st.st_size,mtime_ns=st.st_mtime_ns,sha256=m['sha256'])
   assert st.st_size==m['bytes'],str(p)
   if old.get(key)!=rec:
    h=hashlib.sha256()
    with p.open('rb') as f:
     for block in iter(lambda:f.read(8<<20),b''):h.update(block)
    assert h.hexdigest()==m['sha256'],str(p)
   proof[key]=rec
  save(proofpath,proof);receipts.append(dict(pod=pod,state='copied_full_sha_verified',files=len(proof),bytes=sum(x['bytes'] for x in proof.values()),proof=str(proofpath)))
 record=dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),pods=receipts);save(STAGE/'gram_backup_last_success.json',record);return record
while True:
 try:print(json.dumps(once()),flush=True)
 except Exception as e:save(STAGE/'gram_backup_last_error.json',dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),error=str(e),trace=traceback.format_exc()));print(traceback.format_exc(),flush=True)
 time.sleep(120)
