"""Exact regional CSR NPZ restoration from the immutable flat archive.

The original container bytes outside the four numerical payloads are retained,
so restoration does not depend on a particular NumPy/ZIP writer. Verification
never changes original data. Missing-source access requires a separate ACTIVE
attestation; full verification alone does not activate a migration.
"""
from __future__ import annotations
import argparse
import base64
from contextlib import contextmanager
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import struct
import tempfile
import time
import zipfile
import numpy as np

DEFAULT_SOURCE=Path('/media/jubooz/EXTERNAL_3/v2_patch_vitl/region_sae_codes/lattice8_vitl_m32768_k64_s0_conv')
DEFAULT_FLAT=Path('/media/jubooz/DISK_1/v2_direct_atom_codes_flat_20260925')
DEFAULT_CERT=Path('/media/jubooz/EXTERNAL_2/storage_reclamation_20261223/sparse')
VERSION='regional-csr-exact-transport/v1'
CHUNK=8<<20

class TransportError(ValueError):
    pass

def require(ok, message):
    if not ok: raise TransportError(message)

def file_identity(path):
    p=Path(path);s=p.stat()
    return dict(path=str(p.resolve()),bytes=s.st_size,mtime_ns=s.st_mtime_ns,
                ctime_ns=s.st_ctime_ns,device=s.st_dev,inode=s.st_ino)

def sha_file(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(CHUNK),b''):h.update(b)
    return h.hexdigest()

def dump(path, data):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+'.tmp')
    with open(tmp,'w') as f:
        json.dump(data,f,indent=2,sort_keys=True);f.write('\n');f.flush();os.fsync(f.fileno())
    os.replace(tmp,path)
    fd=os.open(path.parent,os.O_RDONLY)
    try:os.fsync(fd)
    finally:os.close(fd)

def array_chunks(array):
    a=np.asarray(array)
    require(a.flags.c_contiguous,'Non-contiguous payload')
    b=memoryview(a).cast('B')
    for off in range(0,len(b),CHUNK):yield b[off:off+CHUNK]

class FlatBank:
    def __init__(self, root):
        self.root=Path(root)
        self.layout=json.loads((self.root/'layout.json').read_text())
        self.complete=json.loads((self.root/'complete.json').read_text())
        require(self.complete.get('complete') is True,'Flat bank is incomplete')
        require(self.complete['layout_sha256']==sha_file(self.root/'layout.json'),'Flat layout hash mismatch')
        self.parts={p['stem']:p for p in self.layout['parts']}
        require(len(self.parts)==len(self.layout['parts']),'Duplicate flat stems')
        self.paths=[self.root/n for n in ('indptr.npy','indices_uint16.mmap','values_uint16.mmap','token_l2.npy')]
        self.identities=[file_identity(p) for p in self.paths]
        self.ptr=np.load(self.paths[0],mmap_mode='r',allow_pickle=False)
        self.ids=np.memmap(self.paths[1],dtype='<u2',mode='r',shape=(self.layout['nnz'],))
        self.bits=np.memmap(self.paths[2],dtype='<u2',mode='r',shape=(self.layout['nnz'],))
        self.norm=np.load(self.paths[3],mmap_mode='r',allow_pickle=False)
        require(self.ptr.dtype==np.dtype('<i8') and self.ptr.shape==(self.layout['tokens']+1,),'Wrong pointer array')
        require(self.norm.dtype==np.dtype('<f4') and self.norm.shape==(self.layout['tokens'],),'Wrong sparse norms')
        require(int(self.ptr[0])==0 and int(self.ptr[-1])==self.layout['nnz'],'Wrong terminal pointers')
        last=(0,0,0)
        for p in self.layout['parts']:
            require((p['row_start'],p['token_start'],p['nnz_start'])==last,'Non-contiguous layout')
            require(p['token_end']-p['token_start']==64*(p['row_end']-p['row_start']),'Wrong cells/image')
            last=(p['row_end'],p['token_end'],p['nnz_end'])
        require(last==(self.layout['rows'],self.layout['tokens'],self.layout['nnz']),'Wrong final layout ranges')

    def unchanged(self):
        require(self.identities==[file_identity(p) for p in self.paths],'Flat payload changed during access')

    def receipt(self, stem):
        p=self.parts[stem];path=self.root/'parts'/f'{stem}.json'
        r=json.loads(path.read_text())
        require(all(r[k]==p[k] for k in ('token_start','token_end','nnz_start','nnz_end')),'Flat receipt range mismatch')
        return r

    def digest(self, stem):
        p=self.parts[stem];lo,hi,tl,th=(p[k] for k in ('nnz_start','nnz_end','token_start','token_end'))
        require(int(self.ptr[tl])==lo and int(self.ptr[th])==hi,'Part boundary pointer mismatch')
        h=hashlib.sha256()
        for a in (self.ptr[tl:th],self.ids[lo:hi],self.bits[lo:hi],self.norm[tl:th]):
            for b in array_chunks(a):h.update(b)
        return h.hexdigest()

    def payload(self, stem, name):
        p=self.parts[stem];lo,hi,tl,th=(p[k] for k in ('nnz_start','nnz_end','token_start','token_end'))
        if name=='shape':return np.array([th-tl,32768],dtype='<i8')
        if name=='indptr':return np.asarray(self.ptr[tl:th+1])-lo
        if name=='indices':return self.ids[lo:hi].view('<i2')
        if name=='data':return self.bits[lo:hi].view('<f2')
        raise TransportError('Unknown array '+name)

def container_template(path, bank, stem):
    """Store exact ZIP/NPY structure, replacing only independently bound data bytes."""
    path=Path(path); spans=[]
    with zipfile.ZipFile(path) as z,open(path,'rb') as f:
        infos=z.infolist()
        require([i.filename for i in infos]==['shape.npy','indptr.npy','indices.npy','data.npy'],'Unexpected NPZ members/order')
        for i in infos:
            require(i.compress_type==zipfile.ZIP_STORED and not i.flag_bits&1,'Only unencrypted ZIP_STORED supported')
            f.seek(i.header_offset);head=f.read(30)
            require(len(head)==30 and head[:4]==b'PK\x03\x04','Invalid local ZIP header')
            fn,extra=struct.unpack_from('<HH',head,26);start=i.header_offset+30+fn+extra
            f.seek(start);version=np.lib.format.read_magic(f)
            read={(1,0):np.lib.format.read_array_header_1_0,(2,0):np.lib.format.read_array_header_2_0}.get(version)
            require(read is not None,'Unsupported NPY header version')
            shape,fortran,dtype=read(f);offset=f.tell();name=i.filename[:-4]
            expected=bank.payload(stem,name)
            require(not fortran and not dtype.hasobject and shape==expected.shape and dtype==expected.dtype,'Array header differs: '+name)
            nbytes=expected.nbytes
            require(i.file_size==offset-start+nbytes and i.compress_size==i.file_size,'Member length mismatch')
            spans.append((offset,offset+nbytes,name))
        segments=[];position=0
        for start,end,name in spans:
            require(start>=position,'Overlapping payloads')
            f.seek(position);literal=f.read(start-position)
            require(len(literal)==start-position,'Truncated structural bytes')
            segments.extend([dict(literal_b64=base64.b64encode(literal).decode()),dict(array=name,bytes=end-start)])
            position=end
        f.seek(position);segments.append(dict(literal_b64=base64.b64encode(f.read()).decode()))
    return dict(version=VERSION,stem=stem,source_bytes=path.stat().st_size,segments=segments)

def restore(bank, template, destination, expected_sha256):
    """Atomic write and independent full read-back hash; never overwrite a destination."""
    destination=Path(destination)
    require(not destination.exists(),'Restore destination already exists')
    require(template.get('version')==VERSION,'Unknown restoration template')
    destination.parent.mkdir(parents=True,exist_ok=True)
    fd,tmp=tempfile.mkstemp(prefix=destination.name+'.',suffix='.partial',dir=destination.parent)
    try:
        h=hashlib.sha256();size=0
        with os.fdopen(fd,'wb') as out:
            for s in template['segments']:
                if 'literal_b64' in s:chunks=[base64.b64decode(s['literal_b64'],validate=True)]
                else:
                    a=bank.payload(template['stem'],s['array']);require(a.nbytes==s['bytes'],'Array length drift')
                    chunks=array_chunks(a)
                for b in chunks:out.write(b);h.update(b);size+=len(b)
            out.flush();os.fsync(out.fileno())
        require(size==template['source_bytes'],'Restored file length mismatch')
        require(h.hexdigest()==expected_sha256,'Restored stream hash mismatch')
        require(sha_file(tmp)==expected_sha256,'Restored file read-back hash mismatch')
        bank.unchanged()
        # link fails atomically if another writer created the destination.
        os.link(tmp,destination);os.unlink(tmp)
        return dict(bytes=size,sha256=h.hexdigest())
    finally:
        if os.path.exists(tmp):os.unlink(tmp)

def active_accesses(roots):
    """Best-effort process snapshot; absence does not certify future access."""
    roots=[str(Path(r).resolve()) for r in roots];out=[];denied=[]
    for proc in Path('/proc').iterdir():
        if not proc.name.isdigit() or int(proc.name)==os.getpid():continue
        hits=[]
        try:
            for fd in (proc/'fd').iterdir():
                try:
                    target=os.readlink(fd)
                    if any(target.startswith(r+'/') for r in roots):hits.append(dict(kind='fd',target=target))
                except (FileNotFoundError,PermissionError,OSError):pass
            for line in (proc/'maps').read_text().splitlines():
                if any(r+'/' in line for r in roots):hits.append(dict(kind='map',target=line.split()[-1]))
            if hits:
                out.append(dict(pid=int(proc.name),command=(proc/'cmdline').read_bytes().replace(b'\0',b' ').decode(errors='replace'),hits=hits))
        except PermissionError:denied.append(int(proc.name))
        except (FileNotFoundError,ProcessLookupError):pass
    return dict(time=time.time(),processes=out,inaccessible_pids=denied,scope='instantaneous best-effort, not proof of absent future consumers')

def verify(source, flat, out, limit=None):
    source=Path(source).resolve();out=Path(out);out.mkdir(parents=True,exist_ok=True)
    with open(out/'verify.lock','a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        bank=FlatBank(flat)
        contract=dict(version=VERSION,source=str(source),flat=str(Path(flat).resolve()),
            layout_sha256=sha_file(bank.root/'layout.json'),complete_sha256=sha_file(bank.root/'complete.json'),
            flat_identities=bank.identities,implementation_sha256=sha_file(__file__))
        if (out/'contract.json').exists():require(json.loads((out/'contract.json').read_text())==contract,'Verification contract changed; use a new evidence directory')
        else:dump(out/'contract.json',contract)
        dump(out/'active_accesses_start.json',active_accesses([source,flat]))
        t0=time.monotonic();done=[];freshbytes=0
        for i,p in enumerate(bank.layout['parts'],1):
            stem=p['stem'];original=source/f'{stem}.codes.npz';rp=out/'parts'/f'{stem}.json';tp=out/'templates'/f'{stem}.json'
            identity=file_identity(original);receipt=bank.receipt(stem)
            require(identity['bytes']==p['source_bytes'],'Source size changed: '+stem)
            sidecars=[source/f'{stem}.global_index.npy',source/f'{stem}.norms.npy']
            sideids=[file_identity(x) for x in sidecars]
            if rp.exists():
                rec=json.loads(rp.read_text())
                require(rec.get('complete') and rec['source_identity']==identity and rec['sidecar_identities']==sideids,'Verified source/sidecar changed: '+stem)
                require(rec['template_sha256']==sha_file(tp) and rec['flat_receipt_sha256']==sha_file(bank.root/'parts'/f'{stem}.json'),'Verified metadata changed')
                require(rec['source_sha256']==receipt['source_sha256'],'Historical source receipt changed')
                done.append(rec)
            else:
                ts=time.monotonic()
                require(sha_file(original)==receipt['source_sha256'],'Source SHA differs from original flat receipt: '+stem)
                require(bank.digest(stem)==receipt['output_sha256'],'Flat range SHA mismatch: '+stem)
                gi=np.load(sidecars[0],allow_pickle=False)
                require(gi.dtype==np.dtype('<i8') and np.array_equal(gi,np.arange(p['row_start'],p['row_end'],dtype='<i8')),'Global identity mismatch: '+stem)
                norms=np.load(sidecars[1],mmap_mode='r',allow_pickle=False)
                require(norms.dtype==np.dtype('<f2') and norms.shape==(p['token_end']-p['token_start'],),'Distinct raw norm shape mismatch')
                template=container_template(original,bank,stem);dump(tp,template)
                require(shutil.disk_usage(out).free>=p['source_bytes']+(4<<30),'Insufficient temporary restore headroom')
                with tempfile.TemporaryDirectory(prefix='verify-',dir=out) as temp:
                    restored=Path(temp)/original.name
                    restore(bank,template,restored,receipt['source_sha256'])
                require(file_identity(original)==identity and [file_identity(x) for x in sidecars]==sideids,'Input changed while verifying')
                rec=dict(complete=True,version=VERSION,stem=stem,source_identity=identity,source_sha256=receipt['source_sha256'],
                    flat_output_sha256=receipt['output_sha256'],flat_receipt_sha256=sha_file(bank.root/'parts'/f'{stem}.json'),
                    sidecar_identities=sideids,sidecar_sha256={x.name:sha_file(x) for x in sidecars},
                    template_sha256=sha_file(tp),rows=p['row_end']-p['row_start'],tokens=p['token_end']-p['token_start'],nnz=p['nnz_end']-p['nnz_start'],
                    exact_original_file_restored=True,seconds=time.monotonic()-ts)
                dump(rp,rec);done.append(rec);freshbytes+=p['source_bytes']
            if i%25==0 or i==len(bank.parts) or limit and i>=limit:
                elapsed=time.monotonic()-t0
                prog=dict(complete=False,verified_shards=len(done),total_shards=len(bank.parts),source_bytes_verified=sum(r['source_identity']['bytes'] for r in done),
                    elapsed_seconds=elapsed,fresh_source_bytes=freshbytes,latest_stem=stem,latest_seconds=done[-1]['seconds'],
                    remaining_seconds_at_fresh_byte_rate=((sum(x['source_bytes'] for x in bank.layout['parts'])-sum(r['source_identity']['bytes'] for r in done))*elapsed/freshbytes if freshbytes else None))
                dump(out/'progress.json',prog);print(json.dumps(prog),flush=True)
            if limit and i>=limit:break
        bank.unchanged()
        dump(out/'active_accesses_end.json',active_accesses([source,flat]))
        if len(done)==len(bank.parts):
            manifest={r['stem']:dict(receipt_sha256=sha_file(out/'parts'/f"{r['stem']}.json"),source_sha256=r['source_sha256'],template_sha256=r['template_sha256'],bytes=r['source_identity']['bytes']) for r in done}
            dump(out/'manifest.json',manifest)
            dump(out/'COMPLETE.json',dict(complete=True,version=VERSION,shards=len(done),source_bytes=sum(r['source_identity']['bytes'] for r in done),
                contract_sha256=sha_file(out/'contract.json'),manifest_sha256=sha_file(out/'manifest.json'),
                scope='Every source NPZ whole-file SHA equals historical receipt and exact restored file; full flat ranges and global IDs verified. No source retirement or reader migration activated.',
                protected='All raw norms, global identities, masks, dictionaries/biases, panel/progress and all other files remain untouched.',elapsed_seconds=time.monotonic()-t0))

@contextmanager
def exact_source_file(path, *, certificate=None):
    """Yield an existing source, or a bounded verified temporary exact restoration.

    Missing files are refused unless an explicit separately issued ACTIVE.json
    binds the complete certificate. This function never creates a missing source
    in its historical directory and never modifies the scientific manifest.
    """
    path=Path(path)
    if path.is_file():yield path;return
    cert=Path(certificate or os.environ.get('LANDSCAPE_REGION_SPARSE_CERT',DEFAULT_CERT))
    active=json.loads((cert/'ACTIVE.json').read_text())
    require(active.get('active') is True and active.get('complete_sha256')==sha_file(cert/'COMPLETE.json'),'Transport is not activated')
    complete=json.loads((cert/'COMPLETE.json').read_text())
    require(complete.get('complete') and complete['version']==VERSION,'Incomplete transport certificate')
    require(complete['contract_sha256']==sha_file(cert/'contract.json') and complete['manifest_sha256']==sha_file(cert/'manifest.json'),'Certificate metadata changed')
    contract=json.loads((cert/'contract.json').read_text())
    require(path.parent.resolve()==Path(contract['source']).resolve() and path.name.endswith('.codes.npz'),'Source path outside certified generation')
    stem=path.name.removesuffix('.codes.npz');manifest=json.loads((cert/'manifest.json').read_text());m=manifest.get(stem)
    require(m is not None,'Missing shard not in exact-restore manifest')
    rp=cert/'parts'/f'{stem}.json';tp=cert/'templates'/f'{stem}.json'
    require(sha_file(rp)==m['receipt_sha256'] and sha_file(tp)==m['template_sha256'],'Shard attestation changed')
    bank=FlatBank(contract['flat'])
    require(sha_file(bank.root/'layout.json')==contract['layout_sha256'],'Canonical layout changed')
    require(bank.digest(stem)==json.loads(rp.read_text())['flat_output_sha256'],'Canonical range changed')
    cache=cert/'restore_cache';cache.mkdir(exist_ok=True)
    with open(cache/'access.lock','a') as lock:
        # Serialize restored-file lifetimes: at most one temporary shard per root.
        fcntl.flock(lock,fcntl.LOCK_EX)
        require(shutil.disk_usage(cache).free>=m['bytes']+(4<<30),'Insufficient exact-restore workspace')
        with tempfile.TemporaryDirectory(prefix='reader-',dir=cache) as td:
            restored=Path(td)/path.name
            restore(bank,json.loads(tp.read_text()),restored,m['source_sha256'])
            yield restored

def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest='command',required=True)
    v=sub.add_parser('verify');v.add_argument('--source',type=Path,default=DEFAULT_SOURCE);v.add_argument('--flat',type=Path,default=DEFAULT_FLAT);v.add_argument('--out',type=Path,default=DEFAULT_CERT);v.add_argument('--limit',type=int)
    a=sub.add_parser('accesses');a.add_argument('--out',type=Path,default=DEFAULT_CERT/'active_accesses_current.json')
    args=p.parse_args()
    if args.command=='verify':verify(args.source,args.flat,args.out,args.limit)
    else:dump(args.out,active_accesses([DEFAULT_SOURCE,DEFAULT_FLAT]))

if __name__=='__main__':main()
