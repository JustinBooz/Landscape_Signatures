"""Lossless bounded storage of exact symmetric Schwarz Grams, independent of ridge."""
import hashlib,json,os,shutil,time
from pathlib import Path
import numpy as np
import torch
SHA=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()

def digest(x):return hashlib.sha256(json.dumps(x,sort_keys=True,default=str).encode()).hexdigest()
def file_sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(8<<20),b''):h.update(b)
 return h.hexdigest()
def atomic_json(p,x):
 t=p.with_suffix('.tmp');t.write_text(json.dumps(x,indent=2));t.replace(p)
def write_gram(path,G):
 n=len(G);tmp=path.with_suffix('.partial');h=hashlib.sha256()
 # Rectangular host tiles are bounded; packing never builds global triangle indices.
 step=max(1,(32<<20)//max(8*n,1))
 with tmp.open('wb') as f:
  for a in range(0,n,step):
   b=min(n,a+step);v=G[a:b,:b].detach().cpu().numpy()
   for j in range(b-a):
    raw=np.asarray(v[j,:a+j+1],dtype='<f8').tobytes();f.write(raw);h.update(raw)
  f.flush();os.fsync(f.fileno())
 tmp.replace(path);atomic_json(path.with_suffix('.json'),dict(n=n,bytes=n*(n+1)*4,sha256=h.hexdigest()))
def read_gram(path,n,device):
 meta=json.loads(path.with_suffix('.json').read_text())
 assert meta['n']==n and path.stat().st_size==meta['bytes']==n*(n+1)*4,'Gram shape/size mismatch'
 G=torch.empty(n,n,dtype=torch.float64,device=device);h=hashlib.sha256();step=max(1,(32<<20)//max(8*n,1))
 with path.open('rb') as f:
  for a in range(0,n,step):
   b=min(n,a+step);v=np.zeros((b-a,b),dtype=np.float64)
   for j in range(b-a):
    raw=f.read((a+j+1)*8);h.update(raw);v[j,:a+j+1]=np.frombuffer(raw,dtype='<f8')
   t=torch.as_tensor(v,device=device);G[a:b,:b]=t
   if a:G[:a,a:b]=t[:,:a].T
   d=G[a:b,a:b];d.copy_(d+d.T-torch.diag(d.diagonal()))
 assert h.hexdigest()==meta['sha256'],'Gram hash mismatch'
 return G

def install(LG,root,workspace_limit_bytes=None,workspace='/workspace',reserve_bytes=20<<30):
 Original=LG.Schwarz;root=Path(root);root.mkdir(parents=True,exist_ok=True)
 class DiskSchwarz(Original):
  def __init__(self,head,layout,stats,*a,**kw):
   super().__init__(head,layout,stats,*a,**kw)
   ident=dict(kind='exact-schwarz-gram-v1',code=SHA,scientific=LG._CODE_SHA if hasattr(LG,'_CODE_SHA') else LG.VERSION,
      statistics=stats.get('identity'),stats_key=stats.get('key') or stats.get('meta',{}).get('key'),feature=LG.H.feature_identity(head),margin=self.margin,reach=self.reach,b=self.b,
      rows=hashlib.sha256(np.asarray(layout.rows).tobytes()).hexdigest(),subdomains=[hashlib.sha256(np.asarray(x).tobytes()).hexdigest() for x in self.subs])
   # Missing statistics identities are allowed in tiny tests only via explicit fixture keys.
   if stats.get('identity') is None and stats.get('key') is None and stats.get('meta',{}).get('key') is None:raise ValueError('Grams require bound statistics identity')
   self.disk=root/digest(ident);self.disk.mkdir(exist_ok=True)
   manifest=self.disk/'identity.json'
   if manifest.exists():assert json.loads(manifest.read_text())==json.loads(json.dumps(ident,default=str))
   else:atomic_json(manifest,ident)
   self._disk_admission()
  def _disk_admission(self):
   packed=sum(len(x)*(len(x)+1)*4 for x in self.subs)
   already=sum(p.stat().st_size for p in self.disk.glob('*.bin'))
   available=shutil.disk_usage(root).free
   if workspace_limit_bytes is not None:
    used=sum(p.stat().st_size for p in Path(workspace).rglob('*') if p.is_file() and not p.is_symlink())
    available=min(available,max(0,int(workspace_limit_bytes)-used))
   self.disk_enabled=available>=max(0,packed-already)+reserve_bytes
   self.log(f'Exact Gram disk admission: {self.disk_enabled}; packed {packed/2**30:.2f}GiB, available {available/2**30:.2f}GiB, reserve {reserve_bytes/2**30:.2f}GiB')
  def assemble(self,s):
   # Recheck after other heads or output writers may have consumed the allowance.
   self._disk_admission()
   if not self.disk_enabled:return super().assemble(s)
   if hasattr(self,'clear_gpu_cache'):self.clear_gpu_cache()
   hd,lay,dev=self.head,self.lay,self.dev;m=int(hd.m);t=time.time();self.buckets={};self.grams=None
   posF=torch.full((m,),-1,dtype=torch.int64,device=dev);want=torch.zeros(hd.n_windows,dtype=torch.bool,device=dev)
   kmax=int(hd.ksize.max());self._prepare_factor_buckets();reused=0
   for i,(F,rows) in enumerate(zip(self.subs,self.rows)):
    if self.check:self.check()
    n=len(F);path=self.disk/f'{i:06}.bin';Ft=torch.as_tensor(F,device=dev)
    if path.exists() and path.with_suffix('.json').exists():
     G=read_gram(path,n,dev);reused+=1
    else:
     posF[Ft]=torch.arange(n,device=dev);want[:]=False;want[self.win_of[Ft]]=True;ctF=self.ct[Ft]
     G=torch.zeros(n,n,dtype=LG.F64,device=dev);w_in=0.;nnz_row=max(1.,lay.nnz/max(lay.n,1));step=max(1,int(self.block/max(n,nnz_row,kmax)))
     for a in range(0,len(rows),step):
      if self.check:self.check()
      r=torch.as_tensor(rows[a:a+step],device=lay.c.device);c,g=lay.c[r].to(dev),lay.g[r].to(dev)
      prow,pwin,poff,pk,vals=LG.whitened_pairs(hd,c,want,self.block)
      Phi=(-ctF).expand(len(r),n).clone()
      if len(prow):
       er=torch.repeat_interleave(prow,pk);ef=torch.repeat_interleave(hd.off[pwin]-poff,pk)+torch.arange(len(vals),device=dev);pos=posF[ef];ok=pos>=0
       Phi.index_put_((er[ok],pos[ok]),vals[ok],accumulate=True)
      G.addmm_(Phi.T,g[:,None]*Phi);w_in+=float(g.sum())
     G+=(self.W-w_in)*torch.outer(ctF,ctF);G=0.5*(G+G.T);write_gram(path,G);posF[Ft]=-1
    G.diagonal().add_(s);Rf,info=torch.linalg.cholesky_ex(G);del G
    if int(info)!=0:raise torch.linalg.LinAlgError(f'Schwarz subdomain{i}: non-positive matrix')
    self._store_factor(i,Rf);del Rf
   self.reused_grams=reused==len(self.subs);self.seconds_assembly=time.time()-t
   self.log(f'Exact Gram reuse {reused}/{len(self.subs)}; assembly/refactor {self.seconds_assembly:.1f}s')
   return self.seconds_assembly
 LG.Schwarz=DiskSchwarz;return DiskSchwarz
