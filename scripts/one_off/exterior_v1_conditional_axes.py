#!/usr/bin/env python3
"""Full selected-image residual PCA within masked ViT-L geographic regions."""
import hashlib,json,os,sys
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.linalg import eigh
from scipy import sparse
ROOT=Path(__file__).resolve().parents[2];GP=ROOT/'graph_pipeline'
sys.path.insert(0,str(GP));sys.path.insert(0,str(ROOT/'scripts/one_off'))
from explanatory_axes.core import block_split,term_loadings,varimax,canonicalize,pole_reading,weighted_quantile
import build_exterior_mask_v1 as M
SOURCE=GP/'outputs_v2_vitl_exterior_v1_geometry';AX=SOURCE/'explanatory_axes_20260925'
REG=SOURCE/'content_regions_native_P_20260925/VITL_NATIVE1024'
LANG=ROOT/'v2_data/caption_campaign/targeted/exterior_v1/combined_parent_terms'
OUT=SOURCE/'conditional_axes_20260925'
SPEC=ROOT/'v2/exterior_v1_conditional_axes_prereg_20260925.md'
D=1024;G=128;L=16;N=16_576_564

def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(8<<20),b''):h.update(b)
    return h.hexdigest()

def save(path,d):
    path.parent.mkdir(exist_ok=True,parents=True);tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(json.dumps(d,indent=2)+'\n');os.replace(tmp,path)

def assign(keys,values,query):
    order=np.argsort(keys);k=np.asarray(keys[order],np.int64);v=np.asarray(values[order],np.int16)
    ix=np.searchsorted(k,query);ok=(ix<len(k))&(k[np.minimum(ix,len(k)-1)]==query)
    out=np.full(len(query),-1,np.int16);out[ok]=v[ix[ok]];return out

def stats(z):
    n,s,c=z
    m=s/n;cov=c/n-np.outer(m,m);cov=(cov+cov.T)/2
    return m,cov

def gain(tr,te,basis):
    n,s,c=te;mean,cov=stats(tr);mt=s/n
    centered=c/n-np.outer(mean,mt)-np.outer(mt,mean)+np.outer(mean,mean)
    total=float(np.trace(c)/n)
    mean_only=total-float(2*mean@mt)+float(mean@mean)
    captured=float(np.sum(basis*(centered@basis)))
    return total,mean_only,captured

def battery():
    rng=np.random.default_rng(17);q=np.linalg.qr(rng.normal(size=(6,2)))[0]
    assert np.allclose(q.T@q,np.eye(2))
    x=np.array([[1.,0,0,0,0,0],[2,0,0,0,0,0],[-1,0,0,0,0,0],[0,1,0,0,0,0],[0,2,0,0,0,0]])
    national=np.eye(6)[:,:1];r=x-(x@national)@national.T
    assert np.allclose(r[:3],0) and np.allclose(r[3:,1],[1,2])
    train=np.array([[0.,1],[0,2]]);test=np.array([[0.,3],[0,4]])
    tr=(len(train),train.sum(0),train.T@train);te=(len(test),test.sum(0),test.T@test)
    total,meanerr,captured=gain(tr,te,np.eye(2)[:,1:])
    assert np.isclose(total,12.5) and np.isclose(meanerr,4.25) and np.isclose(captured,4.25)
    keys=np.array([9,2,7],np.int64);values=np.array([1,0,2]);assert assign(keys,values,np.array([7,2,8,9])).tolist()==[2,0,-1,1]
    v=np.arange(40).reshape(10,4);first=(v[:6].sum(0),v[:6].T@v[:6]);second=(v[:3].sum(0)+v[3:6].sum(0),v[:3].T@v[:3]+v[3:6].T@v[3:6]);assert all(np.array_equal(a,b) for a,b in zip(first,second))
    OUT.mkdir(exist_ok=True,parents=True);save(OUT/'battery.json',dict(complete=True,checks=6,inputs={str(p):sha(p) for p in [SPEC,Path(__file__)]}))
    print('conditional axis battery PASS 6',flush=True)

def inputs():
    cert=json.loads((OUT/'battery.json').read_text());assert cert['inputs']=={str(p):sha(p) for p in [SPEC,Path(__file__)]}
    assert json.loads((SOURCE/'audit.json').read_text())['ok']
    assert json.loads((REG.parent/'regions.done.json').read_text())['outputs']
    meta=json.loads((REG/'meta.json').read_text());k=meta['working_rung'];assert k in (6,8,12,16,24,32,48,64,96)
    with np.load(AX/'geometry.npz') as z:mu=z['mean'].astype(np.float64);q=z['basis'][:,:G].astype(np.float64)
    assert q.shape==(D,G) and np.allclose(q.T@q,np.eye(G),atol=1e-7)
    geom=json.loads((SOURCE/'embeddings_normed_shape.json').read_text());n=geom['shape'][0];assert geom['shape'][1]==D
    original=np.load(SOURCE/'original_row.npy',mmap_mode='r');assert len(original)==n
    cells=pd.read_parquet(REG/'cells.parquet',columns=['cell',f'region_k{k}'])
    assert cells.cell.is_unique
    mask=json.loads((M.OUT/'complete.json').read_text());assert mask['rows']==N
    paths=[SPEC,Path(__file__),SOURCE/'audit.json',SOURCE/'complete.json',SOURCE/'original_row.npy',AX/'geometry.npz',REG/'meta.json',REG/'cells.parquet',REG.parent/'regions.done.json',ROOT/'v2/partition/frame_cell.npy',M.OUT/'complete.json']
    return dict(k=k,n=n,mu=mu,q=q,original=original,cells=cells,paths=paths)

def moments():
    inp=inputs();k=inp['k'];n=inp['n'];mf=pq.ParquetFile(SOURCE/'manifest.parquet');assert mf.metadata.num_rows==n
    key={str(p):sha(p) for p in inp['paths']}
    contract=OUT/'moments_contract.json'
    if contract.exists():assert json.loads(contract.read_text())==key
    else:save(contract,key)
    xx=np.zeros((k,4,D,D),np.float64);ss=np.zeros((k,4,D),np.float64);nn=np.zeros((k,4),np.int64)
    test_total=0.;test_n=0;unmapped=0;cursor=0
    cellbyframe=np.load(ROOT/'v2/partition/frame_cell.npy',mmap_mode='r')
    vectors=np.memmap(SOURCE/'embeddings_normed.mmap',dtype=np.float16,mode='r',shape=(n,D))
    keys=inp['cells'].cell.to_numpy(np.int64);values=inp['cells'][f'region_k{k}'].to_numpy(np.int16)
    for part in range(mf.num_row_groups):
        cp=OUT/'moments_parts'/f'{part:03d}.npz';cp.parent.mkdir(parents=True,exist_ok=True)
        m=mf.read_row_group(part,columns=['original_global_index','lv95_easting','lv95_northing'])
        nr=len(m);old=m['original_global_index'].to_numpy();assert np.array_equal(old,inp['original'][cursor:cursor+nr])
        xy=np.column_stack((m['lv95_easting'].to_numpy(),m['lv95_northing'].to_numpy()))
        valid=np.isfinite(xy).all(1);folds=np.full(nr,-1,np.int8);folds[valid]=block_split(xy[valid])
        labs=assign(keys,values,cellbyframe[old]);labs[~valid]=-1
        if cp.exists():
            z=np.load(cp);assert z['start']==cursor and z['rows']==nr and str(z['key'])==sha(contract)
            xx+=z['xx'];ss+=z['ss'];nn+=z['nn'];test_total+=float(z['test_total']);test_n+=int(z['test_n']);unmapped+=int(z['unmapped'])
        else:
            px=np.zeros_like(xx);ps=np.zeros_like(ss);pn=np.zeros_like(nn);pt=0.;ptn=0;pu=0
            for start in range(0,nr,32768):
                sl=slice(start,min(start+32768,nr));x=np.asarray(vectors[cursor+sl.start:cursor+sl.stop],np.float64)
                x-=inp['mu'];norm=np.einsum('ij,ij->i',x,x)
                te=folds[sl]==3;pt+=float(norm[te].sum());ptn+=int(te.sum())
                x-=((x@inp['q'])@inp['q'].T)
                rid=labs[sl];f=folds[sl];pu+=int((rid<0).sum())
                for region in np.unique(rid[rid>=0]):
                    for fold in (0,1,2,3):
                        take=(rid==region)&(f==fold)
                        if not take.any():continue
                        a=x[take];pn[region,fold]+=len(a);ps[region,fold]+=a.sum(0);px[region,fold]+=a.T@a
            tmp=cp.with_suffix('.tmp.npz');np.savez(tmp,start=cursor,rows=nr,key=sha(contract),xx=px,ss=ps,nn=pn,test_total=pt,test_n=ptn,unmapped=pu);os.replace(tmp,cp)
            xx+=px;ss+=ps;nn+=pn;test_total+=pt;test_n+=ptn;unmapped+=pu
        cursor+=nr;print('conditional moments',part+1,'/',mf.num_row_groups,'frames',cursor,flush=True)
    assert cursor==n and nn.sum()+unmapped==n
    np.savez(OUT/'moments.npz',xx=xx,ss=ss,nn=nn,test_total=test_total,test_n=test_n,unmapped=unmapped)
    save(OUT/'moments_complete.json',dict(complete=True,rows=n,working_rung=k,counts=nn.sum(axis=1).tolist(),unmapped=unmapped,test_n=test_n,contract_sha256=sha(contract),moments_sha256=sha(OUT/'moments.npz')))

def fit():
    inp=inputs();receipt=json.loads((OUT/'moments_complete.json').read_text());assert receipt['complete'] and receipt['moments_sha256']==sha(OUT/'moments.npz')
    z=np.load(OUT/'moments.npz');xx=z['xx'];ss=z['ss'];nn=z['nn'];qglobal=inp['q'];nregions=inp['k']
    rows=[];bases=np.zeros((nregions,D,L),np.float32);means=np.zeros((nregions,D),np.float32)
    residual_total=0.;mean_gain=0.;axis_gain=0.
    for region in range(nregions):
        ntr=int(nn[region,:2].sum());nte=int(nn[region,3]);
        if ntr<500 or nte<100:
            rows.append(dict(region=region,train_n=ntr,test_n=nte,status='underpowered'));continue
        tr=(ntr,ss[region,:2].sum(0),xx[region,:2].sum(0));te=(nte,ss[region,3],xx[region,3])
        m,cov=stats(tr);lam,basis=eigh(cov,subset_by_index=[D-L,D-1],check_finite=False);order=np.argsort(lam)[::-1];lam=lam[order];basis=basis[:,order]
        assert lam[-1]>-1e-8 and np.allclose(basis.T@basis,np.eye(L),atol=1e-6)
        assert np.max(np.abs(qglobal.T@basis))<3e-3
        total,meanerr,captured=gain(tr,te,basis)
        residual_total+=total*nte;mean_gain+=(total-meanerr)*nte;axis_gain+=captured*nte
        bases[region]=basis.astype(np.float32);means[region]=m.astype(np.float32)
        rows.append(dict(region=region,train_n=ntr,test_n=nte,status='fit',local_eigenvalues=lam.tolist(),test_residual_energy=total,test_after_region_mean=meanerr,test_local_axis_gain=captured,test_region_mean_gain=total-meanerr,test_local_gain_fraction=captured/total))
        print('conditional fit region',region+1,'/',nregions,flush=True)
    all_total=float(z['test_total']);
    report=dict(complete=True,rank=L,global_residual_rank=G,working_rung=nregions,test_rows=int(z['test_n']),
                mapped_test_rows=int(nn[:,3].sum()),unmapped_rows=int(z['unmapped']),
                test_energy_about_global_train_mean=all_total,
                test_residual_energy_in_mapped_regions=residual_total,
                mean_gain_over_total=mean_gain/all_total,
                local_axes_gain_over_total=axis_gain/all_total,
                combined_extra_gain_over_total=(mean_gain+axis_gain)/all_total,
                regions=rows,source_moments_sha256=sha(OUT/'moments.npz'))
    np.savez(OUT/'local_bases.npz',basis=bases,means=means)
    save(OUT/'fit.json',report)
    print('conditional fit complete',report['combined_extra_gain_over_total'],flush=True)
if __name__=='__main__':
    stage=sys.argv[1];{'battery':battery,'moments':moments,'fit':fit}[stage]()
