"""Known-answer certification, including production-stage end-to-end fixtures."""
from __future__ import annotations
import json
import tempfile
from pathlib import Path
from types import SimpleNamespace
import time

import numpy as np
from scipy import sparse
from scipy.optimize import linear_sum_assignment
from . import core as C


def run():
    from . import cli as A
    checks=[];rng=np.random.default_rng(20260923);start=time.perf_counter()
    def check(name,ok,detail=None):
        checks.append({'name':name,'pass':bool(ok),'detail':A.clean(detail)})
        print(f"[battery] {'PASS' if ok else 'FAIL'} {name}: {detail if detail is not None else ''}",flush=True)
    def rejects(name,fn):
        try:fn()
        except (ValueError,RuntimeError,FileNotFoundError):check(name,True)
        else:check(name,False)
    marker=A.BATTERY/'CERTIFIED.json';A.BATTERY.mkdir(parents=True,exist_ok=True)
    # Do not leave an old all-pass marker if this run fails or is interrupted.
    if marker.exists():marker.unlink()
    try:
        x=rng.normal(size=(1024,13))+100;w=rng.uniform(.1,2,size=len(x))
        m=C.Moments(13)
        for sl in np.array_split(np.arange(len(x)),17):m.update(x[sl],w[sl])
        mu=np.average(x,axis=0,weights=w);z=x-mu;direct=(z*w[:,None]).T@z/w.sum()
        check('weighted covariance direct reference',np.allclose(m.mean,mu,atol=1e-12) and np.allclose(m.covariance(),direct,atol=1e-12))
        a=C.Moments(13);a.update(x[:400],w[:400]);b=C.Moments(13);b.update(x[400:],w[400:]);a.merge(b)
        check('merge and chunk invariance',np.allclose(a.covariance(),m.covariance(),atol=1e-12))
        rr=C.Moments.restore(m.arrays('x_'),'x_')
        check('moment serialization identity',np.array_equal(rr.m2,m.m2) and rr.count==m.count)
        rejects('negative weight refusal',lambda:C.Moments(13).update(x,-w))
        bad=x.copy();bad[0,0]=np.nan
        rejects('nonfinite vector refusal',lambda:C.Moments(13).update(bad,w))
        # Exactly known spectrum from orthonormal centred sample columns.
        raw=rng.normal(size=(256,8));raw-=raw.mean(0);u=np.linalg.qr(raw)[0];mix=np.linalg.qr(rng.normal(size=(8,8)))[0]
        truth=np.array([16.,9.,4.,1.,.5,.2,.1,.01]);xx=(u*np.sqrt(256*truth))@mix.T
        known=C.Moments(8);known.update(xx,np.ones(len(xx)));lam,q=C.eigensystem(known)
        check('known spectrum',np.allclose(lam,truth,atol=1e-10),lam)
        yy=rng.normal(size=(700,8))+3;test=C.Moments(8);test.update(yy,np.ones(len(yy)))
        curve=C.coverage_curve(known.mean,q,test);pred=(yy-known.mean)@q[:,:3]@q[:,:3].T+known.mean
        actual=1-np.sum((yy-pred)**2)/np.sum((yy-known.mean)**2)
        check('held-out reconstruction includes mean shift',abs(curve['reconstruction'][2]-actual)<1e-12,actual)
        check('centred coverage distinct from mean-shift coverage',abs(curve['centred'][2]-actual)>.01)
        check('unreachable target stays null',C.ranks_at([.1,.2,.3])['0.5'] is None)
        constant=C.Moments(8);constant.update(np.ones((30,8)),np.ones(30));lc,qc=C.eigensystem(constant)
        check('constant covariance has no invented coverage',lc.max()==0 and C.ranks_at(C.coverage_curve(constant.mean,qc,constant)['centred'])['0.5'] is None)
        rankdef=C.Moments(8);rankdef.update(np.tile(np.arange(20.)[:,None],(1,8)),np.ones(20));lr,_=C.eigensystem(rankdef)
        check('rank-deficient spectrum',np.sum(lr>1e-9)==1)
        # Duplicate a scene's whole image set; scene weights must compensate exactly.
        values=rng.normal(size=(40,8));scene=np.repeat(np.arange(20),2)
        m0=C.Moments(8);m0.update(values,C.group_weights(scene))
        reps=np.where(scene<4,3,1);xd=np.repeat(values,reps,axis=0);gd=np.repeat(scene,reps)
        md=C.Moments(8);md.update(xd,C.group_weights(gd))
        check('scene duplication invariance',np.allclose(m0.mean,md.mean) and np.allclose(m0.covariance(),md.covariance()))
        xy=np.c_[2600000+rng.integers(0,400000,2000),1100000+rng.integers(0,200000,2000)]
        fold=C.block_split(xy);order=rng.permutation(len(xy))
        check('spatial split permutation invariance',np.array_equal(C.block_split(xy[order]),fold[order]))
        same=np.repeat(xy[:20]//5000*5000+50,3,axis=0)
        check('same spatial block never crosses folds',np.all(C.block_split(same).reshape(-1,3)==C.block_split(same).reshape(-1,3)[:,:1]))
        # Planted semantic directions, independent train/test realizations.
        n=8000;d=12;k=3;latent=rng.laplace(size=(n,k));qtrue=np.linalg.qr(rng.normal(size=(d,k)))[0]
        signal=latent@qtrue.T+rng.normal(scale=.03,size=(n,d));fold=np.tile(np.arange(4),n//4);tr=fold<2
        presence=np.column_stack([latent[:,j]>0 for j in range(k)]+[latent[:,j]<0 for j in range(k)]+[rng.random(n)>.5])
        terms=np.array(['bright','open','rocky','dark','enclosed','vegetated','decoy'])
        train=C.Moments(d);train.update(signal[tr],np.ones(tr.sum()));_,q=C.eigensystem(train)
        scores=(signal-train.mean)@q[:,:k]
        load,eligible=C.term_loadings(scores[tr],sparse.csr_matrix(presence[tr]),np.ones(tr.sum()),50)
        rot,report=C.varimax(load,starts=4);basis=q[:,:k]@rot
        cos=np.abs(qtrue.T@basis);ii,jj=linear_sum_assignment(-cos)
        check('planted bipolar direction recovery',cos[ii,jj].min()>.95,cos[ii,jj])
        check('orthogonal native basis',np.allclose(basis.T@basis,np.eye(k),atol=1e-10))
        pca_recon=scores@q[:,:k].T;rot_recon=(scores@rot)@basis.T
        check('per-image reconstruction preserved',np.max(np.abs(pca_recon-rot_recon))<1e-10)
        check('rotation energy preserved',np.allclose(np.sum(scores**2,axis=1),np.sum((scores@rot)**2,axis=1)))
        a0=scores[:,:1]@q[:,:1].T;a1=(scores@rot)[:,:1]@basis[:,:1].T
        check('rotated prefixes not claimed nested',np.linalg.norm(a0-a1)>1.)
        counts=np.ones(n);p=sparse.csr_matrix(presence);z=scores@rot
        th=C.weighted_quantile(z[tr],counts[tr]);uids=np.array([f'u{i}' for i in range(n)])
        poles=C.pole_reading(z[fold==3],p[fold==3],terms,th,counts[fold==3],uids[fold==3])
        recovered={t['term'] for a in poles for s in a['poles'].values() for t in s['terms'][:1]}
        check('held-out pole terms recover all six planted qualities',recovered==set(terms[:6]),sorted(recovered))
        unrelated=rng.integers(0,2,(n,len(terms))).astype(bool)
        nullp=C.pole_reading(z[fold==3],sparse.csr_matrix(unrelated[fold==3]),terms,th,counts[fold==3],uids[fold==3])
        peak=max(t['contrast'] for a in nullp for s in a['poles'].values() for t in s['terms'])
        check('unrelated test terms have small descriptive effects',peak<.2,peak)
        altered=presence.copy();altered[~tr]=~altered[~tr]
        al,ae=C.term_loadings(scores[tr],sparse.csr_matrix(altered[tr]),counts[tr],50);ar,_=C.varimax(al,starts=4)
        check('held-out terms cannot affect rotation or vocabulary',np.array_equal(eligible,ae) and np.array_equal(rot,ar))
        tail=signal.copy();tail[~tr]*=1e6
        mt=C.Moments(d);mt.update(tail[tr],counts[tr]);_,qt=C.eigensystem(mt)
        check('held-out vectors cannot affect geometry',np.array_equal(qt,q))
        group=rng.integers(0,80,n);gm=C.GroupMoments(80,k)
        for ix in np.array_split(np.arange(n),19):gm.update(z[ix],counts[ix],group[ix])
        gr=gm.report();check('between within variance conservation',np.allclose(gr['total'],gr['between']+gr['within'],atol=1e-12))
        global_g=C.GroupMoments(1,k);global_g.update(z,counts,np.zeros(n,int));gg=global_g.report()
        check('one group has zero between variance',np.max(np.abs(gg['between']))<1e-12)
        single=C.GroupMoments(n,k);single.update(z,counts,np.arange(n));sg=single.report()
        check('one image per group has zero within variance',np.max(np.abs(sg['within']))<1e-12)
        order=rng.permutation(n);joined=C.uid_join(uids,uids[order]);check('UID join survives peer permutation',np.array_equal(order[joined],np.arange(n)))
        rejects('duplicate peer UID refusal',lambda:C.uid_join(['a'],['a','a']))
        peer=latent@rng.normal(size=(k,7))+rng.normal(scale=.01,size=(n,7))
        good=C.ridge_peer(peer,z,fold,counts);bad=C.ridge_peer(peer[rng.permutation(n)],z,fold,counts)
        check('held-out peer prediction recovers signal',np.nanmin(good['r2'])>.95,good['r2'])
        check('shuffled peer does not validate',np.nanmax(bad['r2'])<.05,bad['r2'])
        zbad=z.copy();zbad[fold==3]*=100
        again=C.ridge_peer(peer,zbad,fold,counts)
        check('test cannot select ridge regularization',again['alpha']==good['alpha'])
        # Native-width path: no full pairwise matrices, bounded sample at D=4096.
        native=rng.normal(size=(24,4096)).astype(np.float32);native/=np.linalg.norm(native,axis=1,keepdims=True)
        nm=C.Moments(4096);nm.update(native[:11],np.ones(11));nm.update(native[11:],np.ones(13))
        ref=native.astype(float)-native.astype(float).mean(0)
        check('native4096 streamed covariance trace',abs(np.trace(nm.covariance())-np.sum(ref*ref)/len(ref))<1e-12)
        nq=np.linalg.qr(rng.normal(size=(4096,8)))[0];nr=np.linalg.qr(rng.normal(size=(8,8)))[0]
        check('native4096 projection rotation identity',np.allclose((ref@nq)@nq.T,((ref@nq)@nr)@(nq@nr).T,atol=1e-12))
        del nm,ref,native
        # Full production command bodies on portable fixtures, including stale outputs.
        import pandas as pd
        with tempfile.TemporaryDirectory(prefix='axis-battery-') as td:
            out=Path(td);xs=signal[:2000].astype(np.float32);np.save(out/'source.npy',xs)
            xy=np.c_[2600000+(np.arange(2000)%100)*5000,1100000+(np.arange(2000)//100)*5000]
            source={'path':str(out/'source.npy'),'shape':list(xs.shape),'dtype':'float32','format':'npy','variant':'synthetic'}
            A.write_bundle(out/'input',source,np.arange(len(xs)),uids[:len(xs)],xy,np.arange(len(xs))//4,'scene')
            args=SimpleNamespace(out=out,chunk=127,checkpoint_chunks=3,ranks='3',min_count=30,starts=2,rank=3,supports='1000,5000,10000')
            A.stats(args);A.fit(args)
            mfinal=out/'moments.npz';first=A.identity(mfinal);A.stats(args)
            check('stats idempotent receipt',A.identity(mfinal)==first)
            # Overwrite checkpoint with a valid prefix, discard only fixture final receipts.
            bm,ba,bx=A.load_bundle(out/'input')
            key=A.digest({'instrument':A.instrument_identity(),'bundle':bm,'chunk':args.chunk})
            ms=[C.Moments(d) for _ in range(4)];end=254
            for s in range(0,end,args.chunk):
                for j in range(4):
                    mask=ba['folds'][s:s+args.chunk]==j
                    if mask.any():ms[j].update(bx[s:s+args.chunk][mask],ba['weights'][s:s+args.chunk][mask])
            vals={'key':np.array(key),'cursor':np.array(end)}
            for j,m in enumerate(ms):vals.update(m.arrays(f'f{j}_'))
            A.atomic_npz(out/'moments.checkpoint.npz',**vals)
            with np.load(mfinal) as f:expected={n:f[n].copy() for n in f.files}
            (out/'stats.done.json').unlink();A.stats(args)
            with np.load(mfinal) as f:identical=all(np.array_equal(f[n],v) for n,v in expected.items())
            check('resume is bit-identical to uninterrupted',identical)
            # Source identity changed mtime on final file; fit receipt must catch it.
            rejects('upstream mutation refuses stale fit',lambda:A.fit(args))
            (out/'fit.done.json').unlink();A.fit(args)
            cache=out/'cache.parquet';pd.DataFrame({'image_uid':uids[:2000],'model':'synthetic-captioner',
                'terms':[[terms[j] for j in np.flatnonzero(presence[i])] for i in range(2000)]}).to_parquet(cache)
            args.cache=cache;A.snapshot(args);A.semantic(args);A.scales(args)
            report=json.loads((out/'axes_k3.json').read_text());sr=json.loads((out/'scales_k3.json').read_text())
            check('production pole and scale artifacts',len(report['frames']['semantic']['poles']['test'])==3 and len(sr['scales'])==4)
            # Stop after the first scale checkpoint, then resume the production loop.
            (out/'scales_k3.done.json').unlink();(out/'scales_k3.checkpoint.npz').unlink()
            original_atomic=A.atomic_npz
            def interrupt_scale(path,**arrays):
                original_atomic(path,**arrays)
                if Path(path).name=='scales_k3.checkpoint.npz':raise RuntimeError('fixture interruption')
            try:
                A.atomic_npz=interrupt_scale
                rejects('scale interruption leaves checkpoint',lambda:A.scales(args))
            finally:A.atomic_npz=original_atomic
            A.scales(args)
            check('scale resume equals uninterrupted',json.loads((out/'scales_k3.json').read_text())==sr)
            # Exercise the attested peer adapter, with intentionally permuted rows.
            proot=out/'peer';proot.mkdir();perm=rng.permutation(len(xs))
            xs[perm].astype(np.float32).tofile(proot/'embeddings_normed.mmap')
            A.atomic_json(proot/'embeddings_normed_shape.json',{'complete':True,'shape':list(xs.shape),'dtype':'float32'})
            (proot/'V2_ALIGNMENT_ATTESTED.marker').write_text('synthetic fixture')
            pd.DataFrame({'image_uid':uids[:len(xs)][perm]}).to_parquet(proot/'manifest.parquet')
            args.peer_root=proot;args.peer='vitl_v2';args.peer_rows=len(xs);A.peer(args)
            pr=json.loads((out/'peer_vitl_v2_k3.json').read_text())
            check('production peer UID adapter recovers permuted signal',min(pr['r2'])>.99 and pr['n_joined']==len(xs))
            old=A.identity(out/'axes_k3.npz');A.semantic(args);check('semantic idempotence',old==A.identity(out/'axes_k3.npz'))
            parent=out/'stats.done.json';parent_text=parent.read_text();parent.unlink()
            rejects('missing parent receipt blocks fit',lambda:A.fit(args));parent.write_text(parent_text)
            parent_obj=json.loads(parent_text);parent_obj['completed']+=1;A.atomic_json(parent,parent_obj)
            rejects('replaced ancestor generation blocks unchanged geometry',lambda:A.semantic(args));parent.write_text(parent_text)
            parent_obj=json.loads(parent_text);parent_obj['instrument']='stale';A.atomic_json(parent,parent_obj)
            rejects('changed parent instrument blocks semantics',lambda:A.semantic(args));parent.write_text(parent_text)
            # Content edits to bundle arrays cannot silently reuse a generation.
            wp=out/'input/weights.npy';weights=np.load(wp);weights[0]*=2;np.save(wp,weights)
            rejects('prepared input drift refused',lambda:A.load_bundle(out/'input'))
            key='old';A.receipt(out,'fake',key,[cache]);rejects('changed stage settings refused',lambda:A.receipt(out,'fake','new'))
            cache.write_bytes(b'changed');rejects('changed product refused',lambda:A.receipt(out,'fake',key))
            truncated=dict(source);truncated['format']='raw';rejects('truncated raw source refused',lambda:A.open_embeddings(truncated))
            rejects('duplicate selected row refused',lambda:A.write_bundle(out/'bad',source,[0,0],['a','b'],xy[:2],[0,1]))
        # Explicit stale certificate tests before the final all-pass write.
        A.atomic_json(marker,{'instrument':'wrong','passed':True});rejects('stale code certificate refused',A.certificate);marker.unlink()
        A.atomic_json(marker,{'instrument':A.instrument_identity(),'passed':False});rejects('failed certificate refused',A.certificate);marker.unlink()
    except Exception as e:
        check('unexpected battery exception',False,repr(e))
        import traceback;traceback.print_exc()
    passed=all(c['pass'] for c in checks)
    result={'passed':passed,'instrument':A.instrument_identity(),'checks':checks,'n_checks':len(checks),
            'runtime':A.runtime_identity(),'seconds':time.perf_counter()-start,
            'scope':'software primitives and synthetic stage integration; no Swiss-data semantic validity claim'}
    A.atomic_json(A.BATTERY/'battery_report.json',result)
    if passed:A.atomic_json(marker,result)
    print(f'BATTERY {"PASS" if passed else "FAIL"}: {sum(c["pass"] for c in checks)}/{len(checks)}',flush=True)
    if not passed:raise SystemExit(1)
