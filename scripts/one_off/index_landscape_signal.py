#!/usr/bin/env python
"""Certified, resumable full-corpus region/scene/STL evidence index; no semantic gate."""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import time
import zipfile
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from numba import njit

REPO = Path(__file__).resolve().parents[2]
OUT = REPO/'graph_pipeline/outputs_v2_7b/landscape_signal_index_20260923'
PILOT = REPO/'graph_pipeline/outputs_v2_7b/stl_visual_features_20260923'
VITL = REPO/'graph_pipeline/outputs_v2_vitl'
DICT = VITL/'region_sae/lattice8_vitl_m32768_k64_s0_conv'
CODES = DICT/'codes'
BASE = REPO/'graph_pipeline/outputs_v2_7b'
SCENE = BASE/'interrogation/sae_native4096conv_m32768_k64_codes.npz'
SPEC = REPO/'v2/landscape_signal_index_prereg.md'
N = 16576564
M = 32768


def ident(path, full=False):
    path=Path(path); st=path.stat()
    result={'path':str(path.resolve()), 'bytes':st.st_size, 'mtime_ns':st.st_mtime_ns}
    if full:
        h=hashlib.sha256()
        with path.open('rb') as f:
            for chunk in iter(lambda:f.read(8<<20),b''): h.update(chunk)
        result['sha256']=h.hexdigest()
    return result


def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True).encode()).hexdigest()


def atomic_json(path, value):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(json.dumps(value,indent=2));os.replace(tmp,path)


def atomic_npz(path, **arrays):
    path=Path(path);tmp=path.with_suffix('.tmp.npz');np.savez_compressed(tmp,**arrays);os.replace(tmp,path)


def atomic_parquet(path, table):
    path=Path(path);tmp=path.with_suffix('.tmp.parquet');pq.write_table(table,tmp,compression='zstd');os.replace(tmp,path)


def code_key():
    return digest([ident(__file__,True),ident(SPEC,True)])


def check_receipt(path, key):
    path=Path(path)
    if not path.exists(): return False
    r=json.loads(path.read_text())
    assert r['key']==key, f'stale receipt {path}'
    for p,i in r['products'].items(): assert ident(p,True)==i,f'corrupted output {p}'
    return True


def receipt(path,key,products,**fields):
    atomic_json(path,dict(key=key,products={str(p):ident(p,True) for p in products},**fields))


def check_rows(gi,expected_shard,expected_local,shard):
    assert np.all((gi>=0)&(gi<len(expected_shard))), 'native row bounds'
    assert len(np.unique(gi))==len(gi), 'duplicate native rows'
    assert np.all(expected_shard[gi]==shard), 'shard/native identity'
    assert np.array_equal(expected_local[gi],np.arange(len(gi))), 'local/native identity'


def decode_mask(info,n):
    assert info['rows']==n and len(info['missing_rows'])==info['n_missing']
    missing=np.asarray(info['missing_rows'],dtype=np.int64)
    assert len(np.unique(missing))==len(missing) and np.all((missing>=0)&(missing<n))
    valid=np.ones(n,np.bool_);valid[missing]=False
    return valid


@njit(cache=True)
def region_chunk(ip, ix, val, norms, selected_map, nuisance, f0, f1, nsel):
    n=f1-f0
    maxima=np.zeros((n,nsel),np.float32)
    bits=np.zeros((n,nsel),np.uint64)
    peaks=np.zeros((n,nsel),np.uint8)
    valid=np.zeros(n,np.uint8)
    # best atom id, region, amplitude: all atoms and flagged diagnostic, independently
    best=np.full((n,2),-1,np.int32)
    best_region=np.full((n,2),-1,np.int16)
    best_value=np.zeros((n,2),np.float32)
    for f in range(f0,f1):
        j=f-f0
        for r in range(64):
            rr=f*64+r
            if not np.isfinite(norms[rr]) or norms[rr]<=0: continue
            valid[j]+=1
            for q in range(ip[rr],ip[rr+1]):
                a=int(ix[q]);v=val[q]
                if v<=0: continue
                c=selected_map[a]
                if c>=0:
                    bits[j,c] |= np.uint64(1)<<np.uint64(r)
                    if v>maxima[j,c]: maxima[j,c]=v;peaks[j,c]=r
                for kind in range(2):
                    if kind==1 and not nuisance[a]: continue
                    if v>best_value[j,kind] or (v==best_value[j,kind] and (best[j,kind]<0 or a<best[j,kind])):
                        best[j,kind]=a;best_region[j,kind]=r;best_value[j,kind]=v
    return maxima,bits,peaks,valid,best,best_region,best_value


@njit(cache=True)
def select_scene(ip,ix,data,gi,wanted):
    total=0
    for g in gi:
        for q in range(ip[g],ip[g+1]):
            if wanted[ix[q]]: total+=1
    ptr=np.zeros(len(gi)+1,np.int64)
    atoms=np.empty(total,np.uint16);values=np.empty(total,np.float32)
    k=0
    for i in range(len(gi)):
        g=gi[i]
        for q in range(ip[g],ip[g+1]):
            if wanted[ix[q]]:
                atoms[k]=ix[q];values[k]=data[q];k+=1
        ptr[i+1]=k
    return ptr,atoms,values


def battery(out):
    import tempfile
    tests=[]
    def yes(name, value):
        assert value,name
        tests.append(name)
    def refused(name,fn):
        try: fn()
        except AssertionError: tests.append(name);return
        raise AssertionError(name)
    # Three frames, unsorted atom ids, ties at opposite corners, invalid-input bias.
    entries={0:[(5,2.),(1,1.)],7:[(1,3.)],56:[(5,4.)],63:[(1,3.)],64:[(1,9.)],65:[(7,8.)]}
    ptr=[0];inds=[];values=[]
    for r in range(192):
        for a,v in entries.get(r,[]):inds.append(a);values.append(v)
        ptr.append(len(inds))
    ip=np.array(ptr);ix=np.array(inds,np.int16);vv=np.array(values,np.float32)
    norms=np.ones(192,np.float32);norms[64]=0;norms[128:]=0
    sm=np.full(M,-1,np.int32);sm[[1,5]]=np.arange(2)
    nu=np.zeros(M,np.bool_);nu[5]=True
    res=region_chunk(ip,ix,vv,norms,sm,nu,0,3,2)
    mx,bit,pk,valid,best,br,bv=res
    yes('unsorted atom maximum',np.array_equal(mx[0],[3,4]))
    yes('lowest region breaks tied peaks',pk[0,0]==7)
    yes('64 bit corner orientation',int(bit[0,0])==(1<<0)+(1<<7)+(1<<63) and int(bit[0,1])==(1<<0)+(1<<56))
    yes('invalid input is not activity',mx[1,0]==0 and valid[1]==63)
    yes('unselected active atom retained',best[1,0]==7 and bv[1,0]==8 and br[1,0]==1)
    yes('nuisance is separate',best[1,1]==-1 and best[0,1]==5)
    yes('empty frame explicit',valid[2]==0 and best[2,0]==-1 and not bit[2].any())
    chunks=[region_chunk(ip,ix,vv,norms,sm,nu,0,1,2),region_chunk(ip,ix,vv,norms,sm,nu,1,3,2)]
    yes('chunk invariance',all(np.array_equal(x,np.concatenate([c[k] for c in chunks])) for k,x in enumerate(res)))
    n2=norms.copy();n2[7]=np.nan
    yes('nonfinite norm excluded',region_chunk(ip,ix,vv,n2,sm,nu,0,3,2)[2][0,0]==63)
    sip=np.array([0,2,3]);six=np.array([5,1,7]);sv=np.array([.4,.8,.9],np.float32)
    wanted=np.zeros(M,np.bool_);wanted[[1,7]]=True
    sp,sa,sval=select_scene(sip,six,sv,np.array([1,0]),wanted)
    yes('scene row permutation and partners',np.array_equal(sp,[0,1,2]) and np.array_equal(sa,[7,1]))
    yes('region and scene namespace separation',np.allclose(sval,[.9,.8]) and sval[1]!=mx[0,0])
    check_rows(np.array([2,0]),np.array([1,0,1]),np.array([1,0,0]),1);tests.append('noncontiguous global rows')
    refused('duplicate native row refusal',lambda:check_rows(np.array([2,2]),np.array([1,0,1]),np.array([1,0,0]),1))
    refused('shard identity refusal',lambda:check_rows(np.array([1]),np.array([1,0,1]),np.array([1,0,0]),1))
    refused('local row refusal',lambda:check_rows(np.array([0,2]),np.array([1,0,1]),np.array([1,0,0]),1))
    yes('exact decode mask',np.array_equal(decode_mask({'rows':3,'missing_rows':[1],'n_missing':1},3),[True,False,True]))
    refused('truncated missing-row list refusal',lambda:decode_mask({'rows':3,'missing_rows':[1],'n_missing':2},3))
    refused('bad missing-row bounds refusal',lambda:decode_mask({'rows':3,'missing_rows':[3],'n_missing':1},3))
    with tempfile.TemporaryDirectory() as d:
        p=Path(d)/'a.npz';r=Path(d)/'done.json';atomic_npz(p,x=bit)
        yes('bitset serialization lossless',np.array_equal(np.load(p)['x'],bit))
        receipt(r,'a',[p]);yes('resume verified',check_receipt(r,'a'))
        refused('catalog/code drift refusal',lambda:check_receipt(r,'b'))
        p.write_bytes(b'bad');refused('corrupt checkpoint refusal',lambda:check_receipt(r,'a'))
    out.mkdir(parents=True,exist_ok=True)
    atomic_json(out/'certificate.json',{'key':code_key(),'tests':tests,'passed':len(tests),'status':'PASS'})
    print(json.dumps({'battery':'PASS','checks':len(tests)}),flush=True)


def inputs():
    small=[DICT/'score_meta.json',DICT/'atoms.parquet',VITL/'region_terms/atom_terms_channel_b.parquet',
           VITL/'region_terms/channel_b_meta.json',PILOT/'evidence.parquet',PILOT/'region_scene_link/links.parquet',
           PILOT/'signal_index/index.json',VITL/'patch_stream_index.json']
    large=[BASE/'manifest.parquet',BASE/'stl_point_validation.parquet',REPO/'v2/partition/frame_cell.npy',SCENE]
    return {str(p):ident(p,p in small) for p in small+large}


def prepare(out):
    inp=inputs();key=digest([code_key(),inp]);r=out/'prepare.done.json'
    if check_receipt(r,key): print('prepare verified',flush=True);return
    assert json.loads((DICT/'score_meta.json').read_text())['complete']
    termmeta=json.loads((VITL/'region_terms/channel_b_meta.json').read_text())
    assert termmeta['config']==DICT.name and not termmeta['partial']
    evidence=pd.read_parquet(PILOT/'evidence.parquet')
    chosen=np.sort(evidence.loc[evidence.family=='region_atom','axis_or_atom_index'].unique()).astype(np.int32)
    assert len(chosen)==188
    terms=pd.read_parquet(VITL/'region_terms/atom_terms_channel_b.parquet',columns=['atom','ranked_terms'])
    atoms=pd.read_parquet(DICT/'atoms.parquet',columns=['atom','nuisance_suspect','nuisance_var','layout','consensus_mutual_best','consensus_transitive'])
    assert len(atoms)==M and atoms.atom.is_unique
    catalog=terms.merge(atoms,on='atom',validate='one_to_one');catalog['localized_in_this_generation']=catalog.atom.isin(chosen)
    catalog['word_status']='measured ranking; not validated name'
    cp=out/'region_catalog.parquet';atomic_parquet(cp,pa.Table.from_pandas(catalog,preserve_index=False))
    links=pd.read_parquet(PILOT/'region_scene_link/links.parquet')
    assert set(links.region_atom)==set(chosen) and (links.region_epoch==149).all() and (links.scene_epoch==145).all()
    lp=out/'scene_links.parquet';atomic_parquet(lp,pa.Table.from_pandas(links,preserve_index=False))
    products=[cp,lp]
    stems=sorted(p.name.removesuffix('.codes.npz') for p in CODES.glob('*.codes.npz'))
    assert len(stems)==2028
    stemmap={s:i for i,s in enumerate(stems)}
    shard_ids=np.empty(N,np.int32);local_ids=np.empty(N,np.int32)
    cell=np.load(REPO/'v2/partition/frame_cell.npy',mmap_mode='r');assert len(cell)==N
    cols=['global_index','image_uid','embedding_file','row_index_in_file','sample_key','image_type','source','capture_date',
          'camera_make','camera_model','fov','fov_variant','lv95_easting','lv95_northing']
    mp=pq.ParquetFile(BASE/'manifest.parquet');st=pq.ParquetFile(BASE/'stl_point_validation.parquet')
    assert mp.metadata.num_rows==st.metadata.num_rows==N
    (out/'metadata').mkdir(exist_ok=True)
    offset=0
    for j,(mb,sb) in enumerate(zip(mp.iter_batches(batch_size=131072,columns=cols),st.iter_batches(batch_size=131072,columns=['image_uid','TYP_NR']))):
        assert mb.num_rows==sb.num_rows
        md=mb.to_pandas();sd=sb.to_pandas();n=len(md)
        assert np.array_equal(md.global_index,np.arange(offset,offset+n))
        assert np.array_equal(md.image_uid,sd.image_uid),'STL UID mismatch'
        ids=md.embedding_file.str.removesuffix('.pt').map(stemmap);assert ids.notna().all()
        shard_ids[offset:offset+n]=ids.to_numpy();local_ids[offset:offset+n]=md.row_index_in_file.to_numpy()
        md['stl_type']=sd.TYP_NR.fillna(-1).astype(np.int16).to_numpy();md['cell_id']=cell[offset:offset+n]
        p=out/'metadata'/f'{j:04d}.parquet';atomic_parquet(p,pa.Table.from_pandas(md,preserve_index=False));products.append(p);offset+=n
    assert offset==N
    sh=out/'native_shard.npy';lo=out/'native_local.npy';np.save(sh,shard_ids);np.save(lo,local_ids);products += [sh,lo]
    seen=np.zeros(N,np.bool_);inventory=[]
    patch_index=json.loads((VITL/'patch_stream_index.json').read_text())
    decoded=np.ones(N,np.bool_)
    for i,stem in enumerate(stems):
        gp=CODES/(stem+'.global_index.npy');gi=np.load(gp)
        check_rows(gi,shard_ids,local_ids,i);assert not seen[gi].any();seen[gi]=True
        validity=Path(patch_index[stem])/(stem+'.vitl.rows.json')
        decoded[gi]=decode_mask(json.loads(validity.read_text()),len(gi))
        paths=[CODES/(stem+'.codes.npz'),gp,CODES/(stem+'.norms.npy'),validity]
        inventory.append({'stem':stem,'shard':i,'frames':len(gi),'inputs':{str(p):ident(p,p==gp or p==validity) for p in paths}})
    assert seen.all(),'not every manifest row has a shard'
    dp=out/'patch_decode_valid.npy';np.save(dp,decoded);products.append(dp)
    iv=out/'inventory.json';atomic_json(iv,inventory);products.append(iv)
    # Stream-decompress the existing full scene CSR once for bounded random row access.
    scene_dir=out/'scene_csr';scene_dir.mkdir(exist_ok=True)
    with zipfile.ZipFile(SCENE) as z:
        for name in ['indptr.npy','indices.npy','data.npy','shape.npy']:
            p=scene_dir/name;tmp=p.with_suffix('.tmp.npy')
            with z.open(name) as src,tmp.open('wb') as dst: shutil.copyfileobj(src,dst,8<<20)
            os.replace(tmp,p);products.append(p)
    shape=np.load(scene_dir/'shape.npy');assert np.array_equal(shape,[N,M])
    ptr=np.load(scene_dir/'indptr.npy',mmap_mode='r');ind=np.load(scene_dir/'indices.npy',mmap_mode='r');dat=np.load(scene_dir/'data.npy',mmap_mode='r')
    assert len(ptr)==N+1 and ptr[0]==0 and ptr[-1]==len(ind)==len(dat) and (np.diff(ptr)>=0).all()
    assert ind.min()>=0 and ind.max()<M and np.isfinite(dat).all() and (dat>=0).all()
    receipt(r,key,products,inputs=inp,frames=N,patch_missing=int((~decoded).sum()),shards=len(inventory),region_atoms=len(chosen),scene_atoms=int(links.scene_atom.nunique()))
    print(json.dumps({'prepared_frames':N,'shards':len(inventory),'region_atoms':len(chosen),'scene_atoms':int(links.scene_atom.nunique())}),flush=True)


def scan(out,limit=None,chunk_frames=1024):
    prepare(out)
    prep=json.loads((out/'prepare.done.json').read_text());rootkey=digest([code_key(),prep['key']])
    catalog=pd.read_parquet(out/'region_catalog.parquet').sort_values('atom')
    assert np.array_equal(catalog.atom,np.arange(M))
    chosen=catalog.loc[catalog.localized_in_this_generation,'atom'].to_numpy(np.int32)
    sm=np.full(M,-1,np.int32);sm[chosen]=np.arange(len(chosen))
    nu=catalog.nuisance_suspect.fillna(False).to_numpy(np.bool_)
    links=pd.read_parquet(out/'scene_links.parquet');wanted=np.zeros(M,np.bool_);wanted[links.scene_atom.unique()]=True
    sip,six,sv=[np.load(out/'scene_csr'/f'{k}.npy',mmap_mode='r') for k in ['indptr','indices','data']]
    expected_shard=np.load(out/'native_shard.npy',mmap_mode='r');expected_local=np.load(out/'native_local.npy',mmap_mode='r')
    decoded=np.load(out/'patch_decode_valid.npy',mmap_mode='r')
    inventory=json.loads((out/'inventory.json').read_text());(out/'parts').mkdir(exist_ok=True)
    # Pilot overlap identity check against original untruncated codes.
    from scipy import sparse
    pilot_pool=pd.read_parquet(PILOT/'pool.parquet',columns=['native_7b_row'])
    pilot_codes=sparse.load_npz(PILOT/'region_codes.npz')[:,chosen].toarray()
    pilot_row=np.full(N,-1,np.int32);pilot_row[pilot_pool.native_7b_row]=np.arange(len(pilot_pool))
    totals={'frames':0,'valid_frames':0,'candidate_frames':0,'region_pairs':0,'scene_pairs':0,'pilot_checks':0,'shards':0,'seconds':0.}
    t0=time.perf_counter();new=0
    for inv in inventory:
        stem=inv['stem'];key=digest([rootkey,inv]);done=out/'parts'/(stem+'.done.json')
        for p,i in inv['inputs'].items(): assert ident(p,'sha256' in i)==i,f'input drift {p}'
        if check_receipt(done,key):
            d=json.loads(done.read_text())['counts']
        else:
            if limit is not None and new>=limit: break
            start=time.perf_counter();gi=np.load(CODES/(stem+'.global_index.npy'))
            check_rows(gi,expected_shard,expected_local,inv['shard'])
            with np.load(CODES/(stem+'.codes.npz')) as z:
                ip=z['indptr'];ix=z['indices'];v=z['data'].astype(np.float32);shape=z['shape']
            norms=np.load(CODES/(stem+'.norms.npy')).astype(np.float32)
            assert np.array_equal(shape,[len(gi)*64,M]) and len(norms)==shape[0]
            norms.reshape(-1,64)[~decoded[gi]]=0
            assert len(ip)==shape[0]+1 and ip[0]==0 and ip[-1]==len(ix)==len(v) and (np.diff(ip)>=0).all()
            assert not len(ix) or (ix.min()>=0 and ix.max()<M and np.isfinite(v).all() and (v>=0).all())
            frames=[];cols=[];values=[];masks=[];peaks=[];summaries=[];checks=0
            for f0 in range(0,len(gi),chunk_frames):
                f1=min(len(gi),f0+chunk_frames)
                mx,bit,peak,valid,best,br,bv=region_chunk(ip,ix,v,norms,sm,nu,f0,f1,len(chosen))
                rr,cc=np.nonzero(mx);frames.append((rr+f0).astype(np.uint32));cols.append(chosen[cc].astype(np.uint16))
                values.append(mx[rr,cc].astype(np.float16));masks.append(bit[rr,cc]);peaks.append(peak[rr,cc])
                pr=pilot_row[gi[f0:f1]];hit=(pr>=0)&(valid==64)
                assert np.array_equal(mx[hit],pilot_codes[pr[hit]]),'pilot cache maximum mismatch'
                checks+=int(hit.sum())
                summaries.append(pd.DataFrame({'global_index':gi[f0:f1],'patch_decode_valid':decoded[gi[f0:f1]],'valid_regions':valid,
                    'candidate_atoms_present':(mx>0).sum(axis=1).astype(np.uint16),
                    'dominant_region_atom':best[:,0],'dominant_region_peak':br[:,0],'dominant_region_value':bv[:,0],
                    'flagged_region_atom':best[:,1],'flagged_region_peak':br[:,1],'flagged_region_value':bv[:,1]}))
            rp=out/'parts'/(stem+'.regions.npz')
            atomic_npz(rp,global_index=gi,frame=np.concatenate(frames),atom=np.concatenate(cols),maximum=np.concatenate(values),region_bits=np.concatenate(masks),peak=np.concatenate(peaks))
            fp=out/'parts'/(stem+'.frames.parquet');sf=pd.concat(summaries,ignore_index=True);atomic_parquet(fp,pa.Table.from_pandas(sf,preserve_index=False))
            sp,sa,sd=select_scene(sip,six,sv,gi,wanted)
            spath=out/'parts'/(stem+'.scenes.npz');atomic_npz(spath,global_index=gi,indptr=sp,atom=sa,value=sd)
            d={'frames':len(gi),'valid_frames':int((sf.valid_regions>0).sum()),'candidate_frames':int((sf.candidate_atoms_present>0).sum()),
               'region_pairs':int(sum(map(len,frames))),'scene_pairs':len(sa),'pilot_checks':checks,'shards':1,'seconds':time.perf_counter()-start}
            receipt(done,key,[rp,fp,spath],counts=d);new+=1
            print(json.dumps(dict(shard=stem,**d)),flush=True)
        for k in totals:totals[k]+=d[k]
        atomic_json(out/'progress.json',dict(complete=False,total_shards=len(inventory),counts=totals,wall_seconds=time.perf_counter()-t0))
    complete=totals['shards']==len(inventory)
    if complete:
        assert totals['frames']==N
        receipt(out/'complete.json',rootkey,[out/'parts'/(i['stem']+'.done.json') for i in inventory],counts=totals,complete=True)
    atomic_json(out/'progress.json',dict(complete=complete,total_shards=len(inventory),counts=totals,wall_seconds=time.perf_counter()-t0))
    print(json.dumps(dict(complete=complete,counts=totals)),flush=True)


def main():
    ap=argparse.ArgumentParser();ap.add_argument('stage',choices=['battery','prepare','scan']);ap.add_argument('--out',type=Path,default=OUT);ap.add_argument('--max-new-shards',type=int);a=ap.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    if a.stage=='battery': battery(a.out);return
    cert=json.loads((a.out/'certificate.json').read_text());assert cert['status']=='PASS' and cert['key']==code_key(),'stale certificate'
    if a.stage=='prepare':prepare(a.out)
    else:scan(a.out,a.max_new_shards)

if __name__=='__main__':main()
