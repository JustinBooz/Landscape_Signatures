import json,pathlib,time,resource,hashlib,os
import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
C=pathlib.Path('/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/bodily_network_field_20270101/solver_revision/model_completion_20270101')
rp=C/'selection_sequence_overlap_registration.json'; reg=json.loads(rp.read_text());out=C/'selection_sequence_overlap.json'
if out.exists():raise RuntimeError('existing result; do not replay')
pa.set_cpu_count(4);pa.set_io_thread_count(4);start=time.monotonic()
def ident(p):
 s=pathlib.Path(p).stat();return dict(bytes=s.st_size,mtime_ns=s.st_mtime_ns,device=s.st_dev,inode=s.st_ino)
paths=[reg['source'],reg['fit_capture_path'],reg['selection_capture_path']];before={p:ident(p) for p in paths}
t=pq.read_table(reg['source'],columns=reg['columns']); assert t.num_rows==reg['population']
ids=t['capture_id'].to_numpy();source=t['source_code'].to_numpy();assert np.all(ids[1:]>ids[:-1])
sets={}
for name in ('fit','selection'):
 a=np.load(reg[name+'_capture_path'],mmap_mode='r');assert a.shape==(reg[name+'_rows'],);assert len(np.unique(a))==len(a)
 index=np.searchsorted(ids,a);assert np.all(index<len(ids)) and np.array_equal(ids[index],a);sets[name]=index
assert not np.intersect1d(sets['fit'],sets['selection'],assume_unique=True).size
seq=t['sequence_id'].combine_chunks().dictionary_encode();code=pc.fill_null(seq.indices,-1).to_numpy().astype(np.int64);dictionary=seq.dictionary
empty=pc.indices_nonzero(pc.equal(dictionary,'' )).to_numpy()
if len(empty):code[np.isin(code,empty)]=-1
known=code>=0;ns=len(dictionary)+1;keys=(source.astype(np.int64)-int(source.min()))*ns+code
fit=sets['fit'];sel=sets['selection'];fitkeys=np.unique(keys[fit][known[fit]])
overlap=known[sel]&np.isin(keys[sel],fitkeys,assume_unique=False)
group=t['group_id'].to_numpy();valid_group=np.isfinite(group)&(group>=0);fitgroup=np.unique(group[fit][valid_group[fit]])
group_overlap=valid_group[sel]&np.isin(group[sel],fitgroup)
by=[]
for s in np.unique(source):
 fs=source[fit]==s; ss=source[sel]==s
 by.append(dict(source_code=int(s),fit_rows=int(fs.sum()),selection_rows=int(ss.sum()),fit_sequence_known=int(known[fit][fs].sum()),selection_sequence_known=int(known[sel][ss].sum()),selection_sequence_shared_with_fit=int(overlap[ss].sum()),selection_sequence_known_unshared=int((known[sel][ss]&~overlap[ss]).sum()),selection_sequence_unknown=int((~known[sel][ss]).sum()),selection_group_shared_with_fit=int(group_overlap[ss].sum())))
assert sum(x['fit_rows'] for x in by)==reg['fit_rows'];assert sum(x['selection_rows'] for x in by)==reg['selection_rows']
for x in by:assert x['selection_sequence_shared_with_fit']+x['selection_sequence_known_unshared']+x['selection_sequence_unknown']==x['selection_rows']
assert all(ident(p)==before[p] for p in paths)
result=dict(status='complete_metadata_only',registration_sha256=hashlib.sha256(rp.read_bytes()).hexdigest(),source_identities=before,source_code_counts=by,selection_sequence_shared_with_fit=int(overlap.sum()),selection_sequence_known_unshared=int((known[sel]&~overlap).sum()),selection_sequence_unknown=int((~known[sel]).sum()),selection_group_shared_with_fit=int(group_overlap.sum()),elapsed_seconds=time.monotonic()-start,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,interpretation='Known source-specific sequence overlap is a stratification diagnostic. Missing or distinct sequence IDs do not certify independent acquisition campaign, season or viewpoint. No outcomes read.',script_sha256=hashlib.sha256(pathlib.Path(__file__).read_bytes()).hexdigest())
tmp=out.with_suffix('.tmp');tmp.write_text(json.dumps(result,indent=2)+'\n');os.replace(tmp,out);print(json.dumps(result,indent=2))
