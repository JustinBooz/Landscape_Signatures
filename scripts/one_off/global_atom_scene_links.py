#!/usr/bin/env python
"""Bounded all-region-atom scene correspondence on the frozen review pool."""
import argparse
import json
from pathlib import Path
import sys
import time
import numpy as np
import pandas as pd
from scipy import sparse
import index_landscape_signal as I
import global_atom_landscape as G
import link_stl_region_scene as L
sys.path.insert(0,str(I.REPO/'graph_pipeline'))
import stl_visual_features as S

OUT=G.ROOT/'scene_links'


def key():return I.digest([I.ident(__file__,True),I.ident(G.SPEC,True),I.ident(Path(L.__file__),True),I.ident(Path(S.__file__),True)])


def paired(x,y,ii,jj,batch=1024):
    x=sparse.csc_matrix(x,dtype=np.float64);y=sparse.csc_matrix(y,dtype=np.float64);n=x.shape[0]
    if n<10:return np.full(len(ii),np.nan)
    mx=np.asarray(x.mean(axis=0)).ravel();my=np.asarray(y.mean(axis=0)).ravel()
    vx=np.asarray(x.multiply(x).mean(axis=0)).ravel()-mx**2;vy=np.asarray(y.multiply(y).mean(axis=0)).ravel()-my**2
    den=np.sqrt(np.maximum(vx,0))[ii]*np.sqrt(np.maximum(vy,0))[jj];out=np.full(len(ii),np.nan)
    for a in range(0,len(ii),batch):
        b=min(a+batch,len(ii));xy=np.asarray(x[:,ii[a:b]].multiply(y[:,jj[a:b]]).mean(axis=0)).ravel()
        out[a:b]=np.divide(xy-mx[ii[a:b]]*my[jj[a:b]],den[a:b],out=np.full(b-a,np.nan),where=den[a:b]>1e-20)
    return np.clip(out,-1,1)


def battery():
    rng=np.random.default_rng(93);x=sparse.csr_matrix(rng.random((60,13))*(rng.random((60,13))>.6));y=sparse.csr_matrix(rng.random((60,9)))
    ii=np.array([2,2,6,12,1]);jj=np.array([5,4,2,0,7]);full=L.correlation(x,y)
    assert np.allclose(paired(x,y,ii,jj,2),full[ii,jj]);assert np.allclose(paired(x,y,ii,jj,1),paired(x,y,ii,jj,5))
    for a in range(0,13,4):assert np.allclose(L.correlation(x[:,a:a+4],y),full[a:a+4])
    assert np.isnan(paired(sparse.csr_matrix(np.ones((60,1))),y,np.array([0]),np.array([0]))).all()
    z=y.toarray();z[:,7]=x.toarray()[:,2];p=L.select_partners(L.correlation(x,z),1);assert dict((i,j) for i,j,_ in p)[2]==7
    OUT.mkdir(parents=True,exist_ok=True);I.atomic_json(OUT/'certificate.json',{'key':key(),'status':'PASS','checks':5});print('Scene companion battery PASS 5',flush=True)


def run():
    assert json.loads((OUT/'certificate.json').read_text())['key']==key()
    paths=[I.PILOT/f for f in ['pool.parquet','region_codes.npz','scene_codes.npz','prepare.done.json','score.done.json']]
    inputs={str(p):I.ident(p,True) for p in paths};rootkey=I.digest([key(),inputs]);done=OUT/'complete.json'
    if I.check_receipt(done,rootkey):return
    start=time.perf_counter();pool=pd.read_parquet(I.PILOT/'pool.parquet');pool['stl_type']=0
    rx=sparse.load_npz(I.PILOT/'region_codes.npz');sy=sparse.load_npz(I.PILOT/'scene_codes.npz');assert rx.shape==sy.shape==(len(pool),I.M)
    together=sparse.hstack([rx,sy],format='csr')
    cells,values=S.place_means(pool,together,pool.spatial_discovery.to_numpy(bool));x=values[:,:I.M].tocsc();y=values[:,I.M:].tocsc()
    blocks=OUT/'blocks';blocks.mkdir(exist_ok=True);rows=[]
    for a in range(0,I.M,256):
        b=min(I.M,a+256);path=blocks/f'{a:05d}.parquet';rpath=blocks/f'{a:05d}.done.json';bkey=I.digest([rootkey,a,b])
        if not I.check_receipt(rpath,bkey):
            corr=L.correlation(x[:,a:b],y,min_firing=10)
            rec=[{'region_atom':a+i,'scene_atom':j,'rank':rank,'spatial_discovery_r':float(corr[i,j])} for i,j,rank in L.select_partners(corr)]
            df=pd.DataFrame(rec,columns=['region_atom','scene_atom','rank','spatial_discovery_r']);df.to_parquet(path,index=False);I.receipt(rpath,bkey,[path])
        rows.append(pd.read_parquet(path))
        if a%2048==0:print(json.dumps({'atoms_searched':b,'total':I.M,'seconds':time.perf_counter()-start}),flush=True)
    result=pd.concat(rows,ignore_index=True);ii=result.region_atom.to_numpy(int);jj=result.scene_atom.to_numpy(int)
    result['spatial_discovery_n_places']=len(cells)
    assert np.allclose(paired(x,y,ii,jj),result.spatial_discovery_r,atol=1e-10)
    del x,y,values
    for arm in ['spatial','strict']:
        for split in ['discovery','validation','test']:
            if (arm,split)==('spatial','discovery'):continue
            cells,v=S.place_means(pool,together,pool[arm+'_'+split].to_numpy(bool))
            result[arm+'_'+split+'_r']=paired(v[:,:I.M],v[:,I.M:],ii,jj);result[arm+'_'+split+'_n_places']=len(cells)
    result['region_config']=I.DICT.name;result['scene_tag']='native4096conv';result['region_epoch']=149;result['scene_epoch']=145
    p=OUT/'links.parquet';result.to_parquet(p,index=False)
    status=pd.DataFrame({'region_atom':np.arange(I.M)}).merge(result.groupby('region_atom').size().rename('partners').reset_index(),how='left',on='region_atom').fillna({'partners':0})
    status['status']=np.where(status.partners>0,'descriptive partner available','unsupported in selected pool; not landscape absence');sp=OUT/'atom_status.parquet';status.to_parquet(sp,index=False)
    summary={'all_region_atoms_searched':I.M,'all_scene_atoms_searched':I.M,'pool_images':len(pool),'links':len(result),'atoms_with_links':int((status.partners>0).sum()),'seconds':time.perf_counter()-start,'scope':'descriptive selected-pool correspondence, not full-corpus link measurement or semantic admission; strict contrasts are sensitivities'}
    I.atomic_json(OUT/'summary.json',summary);I.receipt(done,rootkey,[p,sp,OUT/'summary.json']);print(json.dumps(summary),flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('stage',choices=['battery','run']);a=ap.parse_args();OUT.mkdir(parents=True,exist_ok=True)
    battery() if a.stage=='battery' else run()
