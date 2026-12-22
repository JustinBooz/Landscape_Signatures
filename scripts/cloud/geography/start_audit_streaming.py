"""Read-only full-data start-product diagnosis with bounded CUDA factor/C staging.
No fit, acceptance record, or scientific checkpoint is written.
"""
import argparse,datetime,gc,json,sys,time,types
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0,'/home/jubooz/landscape_signatures/graph_pipeline')
from explanatory_axes.multilevel import geo_local as GL,geo_heads as H

def load_bounded(path,device):
    path=Path(path);man=json.loads((path/'manifest.json').read_text())
    parts=[]
    for s in man['shards']:
        with np.load(path/s['file']) as z:
            parts.append({k:z[k] for k in ('keys','ksize','n_coords','pool','Z','lm','center_raw')})
    cat=lambda k:np.concatenate([p[k] for p in parts])
    ks=cat('ksize');off=np.concatenate([[0],np.cumsum(ks)]).astype(np.int64)
    factors={int(k):torch.empty(int((ks==k).sum()),int(k),int(k),dtype=torch.float64) for k in np.unique(ks)}
    slots={k:0 for k in factors}
    for s in man['shards']:
        with np.load(path/s['file']) as z:
            ksz=z['ksize'];flat=z['R'];at=0
            for k0 in ksz:
                k=int(k0);factors[k][slots[k]].copy_(torch.from_numpy(flat[at:at+k*k].reshape(k,k)))
                slots[k]+=1;at+=k*k
            assert at==len(flat)
    meta={k:man[k] for k in ('landmarks_start','pool_start','unique_coordinates','coord_decimals','pool_purpose') if k in man}
    hd=GL.LocalHead(man['length'],man['factor'],man['origin'],man['jitter'],cat('keys'),off,cat('Z'),cat('lm'),cat('n_coords'),cat('pool'),'cpu',center_raw=cat('center_raw'),centring_weight=man['centring_weight'],meta=meta,factors=factors)
    for name in ('keys','off','Z','lm','n_coords','pool','ksize','slot','center_raw'):
        setattr(hd,name,getattr(hd,name).to(device))
    hd.buckets={k:(wid.to(device),R) for k,(wid,R) in hd.buckets.items()}
    def blocks(self,X,fn):
        out=torch.empty_like(X)
        for k,(wid,Rs) in self.buckets.items():
            ar=torch.arange(k,device=self.device)
            for i in range(len(wid)):
                ix=self.off[wid[i:i+1]][:,None]+ar
                out[ix]=fn(Rs[i:i+1].to(self.device),X[ix])
        return out
    hd._blocks=types.MethodType(blocks,hd)
    return hd

class StagedC:
    def __init__(self,C,device,rows=4096):self.C=C;self.dev=device;self.rows=rows
    @property
    def shape(self):return self.C.shape
    @property
    def device(self):return torch.device(self.dev)
    @property
    def T(self):
        parent=self
        class Transpose:
            def __matmul__(self,X):return parent.ct(X)
        return Transpose()
    def __matmul__(self,X):return self.cm(X)
    def ct(self,X):
        out=torch.zeros(self.C.shape[1],X.shape[1],device=self.dev,dtype=torch.float64)
        for a in range(0,self.C.shape[0],self.rows):
            out.addmm_(self.C[a:a+self.rows].to(self.dev).T,X[a:a+self.rows])
        return out
    def cm(self,X):
        out=torch.empty(self.C.shape[0],X.shape[1],device=self.dev,dtype=torch.float64)
        for a in range(0,self.C.shape[0],self.rows):
            out[a:a+self.rows]=self.C[a:a+self.rows].to(self.dev)@X
        return out

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--root',default='/workspace/recovery1024');ap.add_argument('--minutes',type=float,default=20);ap.add_argument('--full-start',action='store_true');a=ap.parse_args()
    root=Path(a.root);receipt=json.loads((root/'recovery_verified.json').read_text());assert receipt['state']=='full_sha_verified'
    assert torch.cuda.is_available();torch.set_num_threads(2)
    free,total=torch.cuda.mem_get_info();assert free>12*(1<<30),'Require12GiB free while reserving6GiB for existing fit'
    torch.cuda.set_per_process_memory_fraction(6*(1<<30)/total)
    torch.backends.cuda.preferred_linalg_library('magma')
    headroom=None
    for base,capname,usename,inactive in [('/sys/fs/cgroup','memory.max','memory.current','inactive_file'),('/sys/fs/cgroup/memory','memory.limit_in_bytes','memory.usage_in_bytes','total_inactive_file')]:
        base=Path(base);cap=base/capname
        if cap.exists() and cap.read_text().strip()!='max':
            stat=dict(line.split() for line in (base/'memory.stat').read_text().splitlines())
            # Count only clean inactive file cache as reclaimable, never anonymous/shmem.
            clean=max(0,int(stat.get(inactive,0))-int(stat.get('total_dirty',stat.get('file_dirty',0)))-int(stat.get('total_writeback',stat.get('file_writeback',0))))
            headroom=int(cap.read_text())-int((base/usename).read_text())+clean
            break
    assert headroom is not None and headroom>70*(1<<30),'Require70GiB cgroup headroom including clean inactive file cache'
    print(json.dumps(dict(cgroup_available_including_clean_inactive_file=headroom,gpu_cap_bytes=6*(1<<30))),flush=True)
    end=time.monotonic()+min(a.minutes*60, max(0,datetime.datetime.fromisoformat('2026-10-06T21:37:58.138787+00:00').timestamp()-time.time()))
    last_progress=[time.monotonic()]
    def check():
        if time.monotonic()>end:raise TimeoutError('Bounded product audit deadline')
        if time.monotonic()-last_progress[0]>60:
            print('AUDIT_PROGRESS '+time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),flush=True)
            last_progress[0]=time.monotonic()
    sys.argv=['fine_lengths_run.py','--out',str(root),'--device','cuda:0','--no-ram','--threads','2']
    import importlib.util
    spec=importlib.util.spec_from_file_location('fine_audit_inputs','/home/jubooz/landscape_signatures/scripts/cloud/geography/fine_lengths_run.py');fine=importlib.util.module_from_spec(spec);spec.loader.exec_module(fine)
    state,cache,selection,schedule=fine.load_production(torch.device('cuda:0'),np,torch)
    print('AUDIT_LOADING_BOUNDED_FEATURES',flush=True)
    hd=load_bounded(root/'features/1024.0/features','cuda:0');check()
    print('AUDIT_FEATURES_LOADED',hd.m,flush=True)
    import window_products
    window_products.install(GL,H)
    problem=H.HeadProblem(cache,state,[hd],chunk=2048,row_cache_bytes=0,check=check)
    statpath=root/'large_statistics/1024.0/4c3f3ad8969b4424b1da1969/stats.pt'
    st=torch.load(statpath,map_location='cpu',weights_only=True,mmap=True)
    assert st['C'].shape==(hd.m,problem.K)
    assert st['identity']['features']==[H.feature_identity(hd)],'Feature identity mismatch'
    assert st['identity']['cache']==H.cache_identity(cache),'Training cache identity mismatch'
    C=StagedC(st['C'],'cuda:0');k=16
    if a.full_start:
        from explanatory_axes.multilevel import geo_large as LG,geographic as GEO
        print('FULL_START_STREAMED_BEGIN',flush=True)
        d,i=H.init_D(problem,0,8)
        check()
        print('FULL_START_STATISTICS_BEGIN',flush=True)
        ds,info=LG.init_D_statistics(C,0,8)
        agreement=GEO.start_agreement(([d],[i]),([ds],[info]))
        result=dict(utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),agreement=agreement,streamed=i,statistics=info,fit_resumed=False)
        torch.save(dict(streamed=d.cpu(),statistics=ds.cpu()),root/'full_start_diagnostic.pt')
        (root/'full_start_diagnostic.json').write_text(json.dumps(result,indent=2))
        print(json.dumps(result),flush=True)
        return
    Om=torch.as_tensor(H.gaussian(f'geo-output-rank-svd|head=0|m={hd.m}|k={k}|excl=0',(hd.m,k)),device='cuda:0',dtype=torch.float64)
    beta=hd.to_beta(Om);target=C.ct(Om)
    records=[]
    def record(label,Y,T):
        x=dict(label=label,utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),relative_gap=float((Y-T).abs().max()/T.abs().max().clamp(min=1e-300)),norm=float(Y.norm()),target_norm=float(T.norm()),gpu_peak_bytes=torch.cuda.max_memory_allocated())
        records.append(x);p=root/'start_product_audit.json';p.write_text(json.dumps(records,indent=2));print(json.dumps(x),flush=True)
        torch.save(dict(actual=Y.cpu(),expected=T.cpu()),root/(label+'.pt'))
    for repeat in range(2):
        Y=torch.zeros(problem.K,k,device='cuda:0',dtype=torch.float64)
        for rows,blk in problem.chunks(need_h=True):Y+=blk['h'].T@(blk['g'][:,None]*H.G.fmm(rows[0],beta))
        record('Ct_'+str(repeat),Y,target)
    Q=torch.linalg.qr(target)[0];acc=torch.zeros(hd.m,k,device='cuda:0',dtype=torch.float64)
    for rows,blk in problem.chunks(need_h=True):acc+=H.G.ftmm(rows[0],blk['g'][:,None]*(blk['h']@Q))
    record('Cm',hd.from_rows(acc),C.cm(Q))
    print('PRODUCT_AUDIT_FINISHED_NO_FIT_ACCEPTED',flush=True)

if __name__=='__main__':main()
