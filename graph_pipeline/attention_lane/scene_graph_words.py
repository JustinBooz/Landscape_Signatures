#!/usr/bin/env python3
"""DINO.txt semantic layer of the attention scene-graph campaign (Goal 8, launch gate 2): a checkpointed, exact, streaming
reference over ALL successfully extracted nodes of the eligible population (no sampled discovery reference), then CSLS
scores with the registered vocabularies and both matched nulls for every node (14 per layer: depths 1, 2, 3) of every
frame. Statistics mirror corpus_pass.Reference / score_nodes exactly: strata (layer, depth, size band) resolved finest
first at >= min_ref nodes; mu_img = mean of L2-normalized node vectors; CSLS r_t = mean of the k largest cosines of each
centred term to the centred reference nodes (streamed as an exact running top-k); the node null = Gaussian draws with the
reference's mean / covariance and norms; the vocabulary null = the family's random dictionary. Two passes over the store:
`reference` (moments, then top-k) and `words` (scores). Batteries: streaming exactness, shard-order invariance, resume,
held-out brute force against corpus_pass.Reference. Modes: battery | reference --root | words --root --shard-range a:b
"""
import argparse,json,os,sys,time,hashlib
from pathlib import Path
import numpy as np,pandas as pd
ROOT=Path('/home/jubooz/landscape_signatures');sys.path[:0]=[str(ROOT/'graph_pipeline/attention_lane'),str(ROOT/'graph_pipeline'),str(ROOT/'scripts/archive_ingestion'),str(ROOT/'scripts/one_off')]
CAMP=ROOT/'graph_pipeline/outputs_v2_vitl/attention_lane/scene_graph_campaign';LAYERS=[6,12,18,24];DEPTHS=np.array([1,1,2,2,2,2,3,3,3,3,3,3,3,3]);NORM_RESERVOIR=20000;VERSION='sg_words_v2_d3only_20260928'
FAMILIES=[('measured','templated'),('open','bare')]
from scene_graph_contract import SCHEMA,require_current,resume_matches,code_hashes,digest,sha_file
def save_json(p,d):Path(p).parent.mkdir(parents=True,exist_ok=True);tmp=str(p)+'.tmp';Path(tmp).write_text(json.dumps(d,indent=1,default=str));os.replace(tmp,p)

# ----------------------------------------------------------------------------------------------- nodes of a shard
def shard_nodes(npz):
    """(X (m,1024) float32 raw aligned node vectors, layer, depth (= 3), n_patches, row, slot) for every existing depth-3
    part: 8 nodes per layer (user 2026-09-28: the graph holds the eight stored parts per layer, no depth-1/2 parent nodes)."""
    import corpus_pass as CP
    al=CP.dequant8(npz['al_q'],npz['al_s']);cnt=npz['cnt'].astype(np.int64);n=al.shape[0];X=[];L=[];D=[];N=[];Rw=[];H=[]
    for li,Lr in enumerate(LAYERS):
        V=al[:,li];C=cnt[:,li];ok=(C>0)&npz['row_ok'][:,None]
        X.append(V[ok]);L.append(np.full(int(ok.sum()),Lr));D.append(np.full(int(ok.sum()),3));N.append(C[ok]);Rw.append(np.repeat(np.arange(n),8).reshape(n,8)[ok]);H.append(np.tile(np.arange(8),(n,1))[ok])
    return np.concatenate(X).astype(np.float32),np.concatenate(L),np.concatenate(D),np.concatenate(N),np.concatenate(Rw),np.concatenate(H)

# ----------------------------------------------------------------------------------------------- streaming reference
class StreamRef:
    """Exact streaming reference statistics per stratum key (the chain of corpus_pass.stratum_keys)."""
    def __init__(self,torch,ffs,dev):
        self.torch,self.ffs,self.dev=torch,ffs,dev;self.n={};self.sum_n={};self.sum_raw={};self.outer={};self.norms={};self.topk={};self.mu={};self._cache={}
    def keys_of(self,layer,depth,n):
        import corpus_pass as CP
        band=CP.size_band(np.asarray([n]))[0];return CP.stratum_keys(int(layer),int(depth),int(band))
    def _init_key(self,key):
        self.n[key]=0;self.sum_n[key]=np.zeros(1024,np.float64);self.sum_raw[key]=np.zeros(1024,np.float64);self.outer[key]=np.zeros((1024,1024),np.float64);self.norms[key]=[]
    def pass1(self,X,L,D,N,rng):
        """Moments per key: n, Σ l2n(x), Σ x, Σ x xᵀ, a reservoir of norms."""
        import corpus_pass as CP
        keys=[self.keys_of(l,d,n) for l,d,n in zip(L,D,N)];groups={}
        for i,ks in enumerate(keys):
            for k in ks:groups.setdefault(k,[]).append(i)
        Xn=X/np.maximum(np.linalg.norm(X,axis=1,keepdims=True),1e-6)
        for k,ii in groups.items():
            if k not in self.n:self._init_key(k)
            ii=np.asarray(ii);self.n[k]+=len(ii);self.sum_n[k]+=Xn[ii].sum(0);self.sum_raw[k]+=X[ii].astype(np.float64).sum(0);self.outer[k]+=X[ii].astype(np.float64).T@X[ii].astype(np.float64)
            nr=np.linalg.norm(X[ii].astype(np.float64),axis=1);res=self.norms[k]
            # Algorithm R: count each arriving node, including the batch crossing
            # capacity. Save the generator state with the committed checkpoint.
            before=self.n[k]-len(nr)
            for offset,v in enumerate(nr):
                seen=before+offset+1
                if len(res)<NORM_RESERVOIR:res.append(float(v))
                else:
                    j=int(rng.integers(0,seen))
                    if j<NORM_RESERVOIR:res[j]=float(v)
    def finish_pass1(self):
        for k in self.n:self.mu[k]=(self.sum_n[k]/max(self.n[k],1)).astype(np.float32)
    def pass2(self,X,L,D,N):
        """Running exact top-k of term-node cosines per key and family (real vocabulary and its null dictionary)."""
        torch=self.torch;W=__import__('corpus_pass').CFG['words'];k_=W['csls_k']
        keys=[self.keys_of(l,d,n) for l,d,n in zip(L,D,N)];groups={}
        for i,ks in enumerate(keys):
            for k in ks:groups.setdefault(k,[]).append(i)
        for key,ii in groups.items():
            mu=torch.from_numpy(self.mu[key]).to(self.dev);Xn=torch.from_numpy(X[np.asarray(ii)]).to(self.dev);Xn=Xn/Xn.norm(dim=-1,keepdim=True).clamp_min(1e-6);Xc=Xn-mu;Xc=Xc/Xc.norm(dim=-1,keepdim=True).clamp_min(1e-6)
            for ff in self.ffs:
                for name,T in (('real',ff.Tc),('null',ff.Rc)):
                    tk=self.topk.get((key,ff.name,name))
                    for a in range(0,len(Xc),4096):
                        C=(T@Xc[a:a+4096].T)                                   # (V, chunk)
                        cur=C.topk(min(k_,C.shape[1]),dim=1).values
                        tk=cur if tk is None else torch.cat([tk,cur],1).topk(min(k_,tk.shape[1]+cur.shape[1]),dim=1).values
                    self.topk[(key,ff.name,name)]=tk
    def checkpoint(self,path):
        st={'n':self.n,'sum_n':{k:v.tolist() for k,v in self.sum_n.items()}}
        np.savez(str(path)+'.moments.npz',keys=np.array([json.dumps(k) for k in self.n],dtype=object),n=np.array([self.n[k] for k in self.n]),sum_n=np.stack([self.sum_n[k] for k in self.n]) if self.n else np.zeros((0,1024)),sum_raw=np.stack([self.sum_raw[k] for k in self.n]) if self.n else np.zeros((0,1024)),outer=np.stack([self.outer[k] for k in self.n]) if self.n else np.zeros((0,1024,1024)),norms=np.array([np.array(self.norms[k]) for k in self.n],dtype=object))
        if self.topk:np.savez(str(path)+'.topk.npz',keys=np.array([json.dumps([json.dumps(k[0]),k[1],k[2]]) for k in self.topk],dtype=object),**{f'tk{i}':v.cpu().numpy() for i,v in enumerate(self.topk.values())})
    def load(self,path):
        z=np.load(str(path)+'.moments.npz',allow_pickle=True)
        for i,kj in enumerate(z['keys']):
            k=tuple(json.loads(kj));k=tuple(tuple(x) if isinstance(x,list) else x for x in k) if isinstance(k,tuple) else k;self.n[k]=int(z['n'][i]);self.sum_n[k]=z['sum_n'][i];self.sum_raw[k]=z['sum_raw'][i];self.outer[k]=z['outer'][i];self.norms[k]=list(z['norms'][i])
        if os.path.exists(str(path)+'.topk.npz'):
            t=np.load(str(path)+'.topk.npz',allow_pickle=True)
            for i,kj in enumerate(t['keys']):
                a,b,c=json.loads(kj);k=tuple(json.loads(a));self.topk[(k,b,c)]=self.torch.from_numpy(t[f'tk{i}']).to(self.dev)
    def resolve(self,layer,depth,n):
        import corpus_pass as CP
        keys=self.keys_of(layer,depth,n)
        for key in keys:
            if self.n.get(key,0)>=CP.CFG['words']['min_ref']:return key,False
        return keys[-1],True
    def stats(self,key,rng_seed):
        """The per-key statistics in corpus_pass.Reference.get's layout, from the streamed moments (node null drawn from the full-population mean / covariance)."""
        if key in self._cache:return self._cache[key]
        import corpus_pass as CP;torch=self.torch;W=CP.CFG['words'];n=self.n[key];mu=torch.from_numpy(self.mu[key]).to(self.dev)
        mean=self.sum_raw[key]/n;cov=self.outer[key]/n-np.outer(mean,mean);cov=(cov+cov.T)/2+1e-8*np.eye(1024)
        krng=np.random.default_rng(int(hashlib.sha1(f'{key}|{rng_seed}'.encode()).hexdigest()[:12],16));Y=krng.multivariate_normal(mean,cov,size=W['node_null']['n'],method='cholesky');norms=np.asarray(self.norms[key]);Y=Y/np.maximum(np.linalg.norm(Y,axis=1,keepdims=True),1e-9)*krng.choice(norms,len(Y))[:,None]
        Yn=torch.from_numpy(Y.astype(np.float32)).to(self.dev);Yn=Yn/Yn.norm(dim=-1,keepdim=True).clamp_min(1e-6);Yc=Yn-mu;Yc=Yc/Yc.norm(dim=-1,keepdim=True).clamp_min(1e-6)
        st={'n_ref':int(n),'mu_img':mu,'ff':{}}
        for ff in self.ffs:
            rt=self.topk[(key,ff.name,'real')].mean(1);rn=self.topk[(key,ff.name,'null')].mean(1);s={'real':(rt,None),'null_dict':(rn,None)}
            tops=[]
            for i in range(0,len(Yc),512):tops.append(CP.score_matrix(Yc[i:i+512],ff.Tc,s['real']).topk(W['top_k'],dim=1).values)
            s['node_null_rank']=torch.cat(tops);st['ff'][ff.name]=s
        self._cache[key]=st;return st

def roots_of(root):return [Path(r) for r in str(root).split(',') if r]
def shard_files(root):
    """{stem: (root, store npz path)} over every root's store (a stem lives in exactly one root)."""
    out={}
    for r in roots_of(root):
        for p in (r/'store').glob('*.npz'):
            if p.name.endswith('.tmp.npz'):continue
            stem=p.name[:-4]
            if stem in out:raise ValueError(f'duplicate shard across roots: {stem}')
            rec=json.loads((r/'store'/f'{stem}.receipt.json').read_text());require_current(rec)
            if sha_file(p)!=rec['npz_sha256']:raise ValueError(f'store hash mismatch: {stem}')
            out[stem]=(r,p)
    return out

def reference_dependencies(files):
    import corpus_pass as CP
    vocab={}
    for fam,form in FAMILIES:
        terms=CP.load_terms(fam);path=CP.textvec_path(fam,form,CP.vocab_sha1(terms))
        vocab[fam+'.'+form]=dict(terms=digest(terms),matrix_sha256=sha_file(path))
    return dict(code=code_hashes(),stores={s:sha_file(p) for s,(_,p) in sorted(files.items())},vocabulary=vocab,word_config=CP.CFG['words'])
def reference(root):
    """Two checkpointed passes over every shard store (all roots); receipts per pass; resumable per shard."""
    import torch,corpus_pass as CP
    dev='cuda:0';rng=np.random.default_rng(CP.CFG['words']['seed']);out=roots_of(root)[0]/'reference';out.mkdir(parents=True,exist_ok=True);files=shard_files(root);ffs=[CP.FamilyForm(torch,f,form,rng,dev) for f,form in FAMILIES]
    deps=reference_dependencies(files)
    dp=out/'dependencies.json'
    if dp.exists() and json.loads(dp.read_text())!=deps:raise ValueError('stale reference; use a new generation root')
    if not dp.exists() and (out/'progress.json').exists():raise ValueError('legacy reference checkpoint; use a new root')
    save_json(dp,deps)
    done=out/'reference_complete.json'
    if done.exists():
        receipt=json.loads(done.read_text());require_current(receipt)
        if receipt['dependencies']!=deps:raise ValueError('reference dependency mismatch')
        if any(sha_file(out/name)!=sha for name,sha in receipt['checkpoint_shas'].items()):raise ValueError('reference checkpoint corrupt')
        print('reference already complete (unchanged fingerprint)',flush=True);return
    ref=StreamRef(torch,ffs,dev);prog=out/'progress.json';st=json.loads(prog.read_text()) if prog.exists() else {'pass1':[],'pass2':[]}
    stems=sorted(files);t0=time.time()
    if st['pass1']:
        ref.load(out/st['checkpoint'])
        rng.bit_generator.state=st['rng_state']
    def commit():
        # Two alternating slots: write only the inactive slot, then atomically
        # switch the progress pointer. A crash cannot double-count shard moments.
        target='ckpt.b' if st.get('checkpoint')=='ckpt.a' else 'ckpt.a'
        ref.checkpoint(out/target)
        stale=out/(target+'.topk.npz')
        if not ref.topk and stale.exists():stale.unlink()
        st['checkpoint']=target;st['rng_state']=rng.bit_generator.state
        save_json(prog,st)
    for s_ in stems:
        if s_ in st['pass1']:continue
        z=np.load(files[s_][1]);X,L,D,N,_,_=shard_nodes(z);ref.pass1(X,L,D,N,rng);st['pass1'].append(s_)
        if len(st['pass1'])%50==0:commit();print('reference pass 1',len(st['pass1']),f'{time.time()-t0:.0f}s',flush=True)
    ref.finish_pass1();commit()
    for s_ in stems:
        if s_ in st['pass2']:continue
        z=np.load(files[s_][1]);X,L,D,N,_,_=shard_nodes(z);ref.pass2(X,L,D,N);st['pass2'].append(s_)
        if len(st['pass2'])%50==0:commit();print('reference pass 2',len(st['pass2']),f'{time.time()-t0:.0f}s',flush=True)
    commit()
    save_json(out/'reference_complete.json',dict(complete=True,shards=len(stems),keys=len(ref.n),nodes_root=int(ref.n.get((),0)),families=[ff.name for ff in ffs],vocab={ff.name:len(ff.terms) for ff in ffs},min_ref=CP.CFG['words']['min_ref'],csls_k=CP.CFG['words']['csls_k'],version=VERSION,seconds=time.time()-t0,script_sha256=sha_file(__file__)))
    rp=out/'reference_complete.json';rec=json.loads(rp.read_text());rec.update(schema=SCHEMA,dependencies=deps,checkpoint=st['checkpoint'],checkpoint_shas={p.name:sha_file(p) for p in out.glob(st['checkpoint']+'.*.npz')});save_json(rp,rec)
    print('reference complete',len(stems),'shards',len(ref.n),'keys',f'{time.time()-t0:.0f}s',flush=True)

def load_reference(torch,root,ffs,dev):
    rp=roots_of(root)[0]/'reference'/'reference_complete.json';rec=json.loads(rp.read_text());require_current(rec)
    if rec['dependencies']!=reference_dependencies(shard_files(root)):raise ValueError('reference dependencies changed')
    for name,sha in rec['checkpoint_shas'].items():
        if sha_file(rp.parent/name)!=sha:raise ValueError('reference checkpoint hash mismatch')
    ref=StreamRef(torch,ffs,dev);ref.load(roots_of(root)[0]/'reference'/rec['checkpoint']);ref.finish_pass1();return ref

def score_shard(torch,ref,ffs,X,L,D,N,seed):
    import corpus_pass as CP
    keys=[ref.resolve(l,d,n)[0] for l,d,n in zip(L,D,N)]
    class R:   # adapter with corpus_pass.score_nodes' interface
        def get(self_,key):return ref.stats(key,seed)
    return CP.score_nodes(torch,X,keys,ffs,R()),keys

def words(root,shard_range):
    import torch,corpus_pass as CP
    dev='cuda:0';W=CP.CFG['words'];rng=np.random.default_rng(W['seed']);ffs=[CP.FamilyForm(torch,f,form,rng,dev) for f,form in FAMILIES];ref=load_reference(torch,root,ffs,dev)
    files=shard_files(root);stems=sorted(files);a,b=[int(v) for v in shard_range.split(':')];t0=time.time()
    for s_ in stems[a:b]:
        outd=files[s_][0]/'words';outd.mkdir(parents=True,exist_ok=True);rec=outd/f'{s_}.receipt.json'
        deps=dict(code=code_hashes(),store_sha256=sha_file(files[s_][1]),reference_sha256=sha_file(roots_of(root)[0]/'reference'/'reference_complete.json'))
        if resume_matches(rec,deps,{'npz_sha256':outd/f'{s_}.npz'}):continue
        z=np.load(files[s_][1]);X,L,D,N,Rw,H=shard_nodes(z);sc,keys=score_shard(torch,ref,ffs,X,L,D,N,W['seed']);n=z['al_q'].shape[0];K=W['top_k']
        arrays={};flag=np.zeros(len(X),bool)
        for ff in ffs:
            ids=np.full((n,4,8,K),-1,np.int32);score=np.full((n,4,8,K),np.nan,np.float16);pn=np.full((n,4,8,K),np.nan,np.float16);sv=np.full((n,4,8,K),np.nan,np.float16);li=np.searchsorted(np.array(LAYERS),L)
            ids[Rw,li,H]=sc[ff.name]['ids'];score[Rw,li,H]=sc[ff.name]['score'];pn[Rw,li,H]=sc[ff.name]['p_node'];sv[Rw,li,H]=sc[ff.name]['share_vocab']
            arrays.update({f'{ff.name}/ids':ids,f'{ff.name}/score':score,f'{ff.name}/p_node':pn,f'{ff.name}/share_vocab':sv})
        arrays['stratum_key']=np.array([json.dumps(k) for k in keys],dtype=object);arrays['node_row']=Rw;arrays['node_layer']=L;arrays['node_heap']=H;arrays['global_index']=z['global_index']
        arrays['reference_count']=np.array([ref.n[k] for k in keys],np.int64)
        arrays['reference_underpowered']=arrays['reference_count']<W['min_ref']
        tmp=outd/f'{s_}.tmp.npz';np.savez(tmp,**arrays);os.replace(tmp,outd/f'{s_}.npz')
        save_json(rec,dict(complete=True,schema=SCHEMA,dependencies=deps,stem=s_,rows=int(n),nodes=int(len(X)),families=[ff.name for ff in ffs],npz_sha256=sha_file(outd/f'{s_}.npz'),version=VERSION,written=time.strftime('%Y-%m-%dT%H:%M:%S')))
        print('words',s_,len(X),'nodes',f'{time.time()-t0:.0f}s',flush=True)

# ----------------------------------------------------------------------------------------------- battery
def battery():
    """Synthetic: streaming exactness vs brute force; shard-order invariance; resume; held-out brute force against corpus_pass.Reference."""
    import torch,corpus_pass as CP,tempfile
    dev='cuda:0' if torch.cuda.is_available() else 'cpu';rng=np.random.default_rng(0);W=CP.CFG['words']
    class FF:   # small synthetic vocabulary families with the FamilyForm interface
        def __init__(self,name,V):
            self.name=name;T=torch.from_numpy(rng.normal(size=(V,1024)).astype(np.float32)).to(dev);self.mu_txt=T.mean(0);self.Tc=CP.l2n(T-self.mu_txt);R=torch.from_numpy(rng.normal(size=(600,1024)).astype(np.float32)).to(dev);self.Rc=CP.l2n(CP.l2n(R)-self.mu_txt);self.terms=[str(i) for i in range(V)]
    ffs=[FF('fam.a',900)]
    # synthetic reference nodes in two strata (layer 12 depth 3 band 2, layer 18 depth 3 band 2), 3 shards
    def make(n,seed):
        r=np.random.default_rng(seed);X=(r.normal(size=(n,1024))*np.linspace(0.5,1.5,1024)).astype(np.float32);L=r.choice([12,18],n);D=np.full(n,3);N=np.full(n,40);return X,L,D,N
    shards=[make(700,s) for s in (1,2,3)]
    def stream(order,ckpt_after=None):
        ref=StreamRef(torch,ffs,dev);r=np.random.default_rng(0)
        for i in order:ref.pass1(*shards[i],r)
        ref.finish_pass1()
        for j,i in enumerate(order):
            ref.pass2(*shards[i])
            if ckpt_after is not None and j==ckpt_after:
                d=tempfile.mkdtemp();ref.checkpoint(Path(d)/'c');ref2=StreamRef(torch,ffs,dev);ref2.load(Path(d)/'c');ref2.finish_pass1();
                for i2 in order[j+1:]:ref2.pass2(*shards[i2])
                return ref2
        return ref
    A=stream([0,1,2]);B=stream([2,0,1]);Cr=stream([0,1,2],ckpt_after=0)
    key=(12,3,2);assert key in A.n and A.n[key]==B.n[key]
    rtA=A.topk[(key,'fam.a','real')].mean(1);rtB=B.topk[(key,'fam.a','real')].mean(1);rtC=Cr.topk[(key,'fam.a','real')].mean(1)
    assert float((rtA-rtB).abs().max())<1e-5 and float((rtA-rtC).abs().max())<1e-5 and np.abs(A.mu[key]-B.mu[key]).max()<1e-6,'order / resume invariance'
    # brute force on the same nodes
    Xall=np.concatenate([s[0] for s in shards]);Lall=np.concatenate([s[1] for s in shards]);m=Lall==12;Xn=torch.from_numpy(Xall[m]).to(dev);Xn=CP.l2n(Xn);mu=Xn.mean(0);Xc=CP.l2n(Xn-mu);rt_bf=(ffs[0].Tc@Xc.T).topk(W['csls_k'],dim=1).values.mean(1)
    assert float((rtA-rt_bf).abs().max())<1e-4,'streaming exactness'
    # held-out: corpus_pass.Reference on the same reference set (below n_ref_max so no subsample) scores a held-out shard; compare r_t and mu (the node null differs by construction: population vs sample moments)
    ref_cp=CP.Reference(torch,Xall[m].astype(np.float16),Lall[m],np.full(int(m.sum()),3),np.full(int(m.sum()),40),ffs,np.random.default_rng(0),dev);st_cp=ref_cp.get(key)
    assert float((st_cp['ff']['fam.a']['real'][0]-rtA).abs().max())<2e-3 and float((st_cp['mu_img']-torch.from_numpy(A.mu[key]).to(dev)).abs().max())<2e-3,'held-out parity with corpus_pass.Reference (fp16 reference storage)'
    Xh,Lh,Dh,Nh=make(50,9);Lh[:]=12;sc,_=score_shard(torch,A,ffs,Xh,Lh,Dh,Nh,W['seed']);sc_cp=CP.score_nodes(torch,Xh,[key]*50,ffs,ref_cp)
    assert (sc['fam.a']['ids'][:,0]==sc_cp['fam.a']['ids'][:,0]).mean()>0.95 and np.abs(sc['fam.a']['score']-sc_cp['fam.a']['score']).max()<5e-3,'held-out node scores'
    save_json(CAMP/'words_battery.json',dict(complete=True,checks=4,version=VERSION,script_sha256=sha_file(__file__)));print('scene-graph words battery PASS 4',flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('mode',choices=['battery','reference','words']);ap.add_argument('--root',default=str(CAMP));ap.add_argument('--shard-range',default='0:1000000');a=ap.parse_args()
    if a.mode=='battery':battery()
    elif a.mode=='reference':reference(a.root)
    else:words(a.root,a.shard_range)
