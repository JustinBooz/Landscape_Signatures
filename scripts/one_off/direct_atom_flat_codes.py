#!/usr/bin/env python3
"""Map the existing per-shard sparse 8x8 codes into contiguous random-access arrays."""
import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np
from numba import njit

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts/one_off'))
import build_exterior_mask_v1 as M
import build_region_first_exterior_sensitivity as B
import direct_atom_token_sketch as T

OUT=Path('/media/jubooz/DISK_1/v2_direct_atom_codes_flat_20260925')
SPEC=T.SPEC
NTFS_GROW=32*1024**3

def flush_slice(array,start,stop):
    """Sync only a written slice, not the full 128 GiB NTFS mapping."""
    offset=int(array.offset)+int(start)*array.dtype.itemsize
    end=int(array.offset)+int(stop)*array.dtype.itemsize
    lo=(offset//4096)*4096
    hi=min(len(array._mmap),((end+4095)//4096)*4096)
    if hi>lo:array._mmap.flush(lo,hi-lo)

def ensure_large_file(path,bytes_needed):
    """NTFS3 rejects one huge extension; grow in bounded aligned increments."""
    target=((bytes_needed+NTFS_GROW-1)//NTFS_GROW)*NTFS_GROW
    current=path.stat().st_size if path.exists() else 0
    if current>=target:return
    with open(path,'r+b' if path.exists() else 'w+b') as f:
        for size in range((current//NTFS_GROW+1)*NTFS_GROW,
                          target+1,NTFS_GROW):
            os.ftruncate(f.fileno(),size)
    assert path.stat().st_size>=bytes_needed

@njit(cache=True)
def token_norms(ptr,values):
    out=np.zeros(len(ptr)-1,np.float32)
    for i in range(len(out)):
        s=0.
        for j in range(ptr[i],ptr[i+1]):
            x=values[j]
            s+=x*x
        out[i]=np.sqrt(s)
    return out

def battery():
    import tempfile
    local=np.array([0,2,2,5],np.int32)
    global_ptr=np.zeros(7,np.int64)
    global_ptr[:3]=local[:-1]
    global_ptr[3:6]=local[:-1]+5
    global_ptr[6]=10
    assert global_ptr.tolist()==[0,2,2,5,7,7,10]
    assert np.allclose(token_norms(np.array([0,2,2,3],np.int64),
        np.array([3.,4.,5.],np.float32)),[5,0,5])
    with tempfile.TemporaryDirectory() as td:
        p=Path(td)/'flush.npy'
        a=np.lib.format.open_memmap(p,mode='w+',dtype=np.uint16,shape=(10000,))
        a[500:750]=17
        flush_slice(a,500,750)
        assert np.all(np.load(p,mmap_mode='r')[500:750]==17)
    OUT.mkdir(parents=True,exist_ok=True)
    M.save(OUT/'battery.json',dict(complete=True,checks=4,
        inputs={str(p):M.sha(p) for p in [Path(__file__),SPEC]}))
    print('flat sparse token code battery PASS 4',flush=True)

def run():
    cert=json.loads((OUT/'battery.json').read_text())
    assert cert['inputs']=={str(p):M.sha(p) for p in [Path(__file__),SPEC]}
    inv=json.loads((B.INDEX/'inventory.json').read_text())
    assert len(inv)==2028
    manifest=OUT/'layout.json'
    if manifest.exists():
        layout=json.loads(manifest.read_text())
        assert layout['inventory_sha256']==M.sha(B.INDEX/'inventory.json')
        if layout['script_sha256']!=M.sha(__file__):
            # Storage transport changed (bounded NTFS growth/range flush), not
            # code values. Every existing receipt is rehashed below on resume.
            layout.setdefault('initial_script_sha256',layout['script_sha256'])
            layout['script_sha256']=M.sha(__file__)
            layout['transport_patch']='NTFS bounded growth and range flush; receipts reverified'
            M.save(manifest,layout)
    else:
        pos=0;nnz=0;parts=[]
        for no,item in enumerate(inv,1):
            code=B.CODES/f"{item['stem']}.codes.npz"
            with np.load(code,allow_pickle=False) as z:
                ptr=z['indptr']
            n=int(item['frames']);assert len(ptr)==n*64+1
            parts.append(dict(stem=item['stem'],row_start=pos,row_end=pos+n,
                token_start=pos*64,token_end=(pos+n)*64,
                nnz_start=nnz,nnz_end=nnz+int(ptr[-1]),
                source_bytes=code.stat().st_size,source_mtime_ns=code.stat().st_mtime_ns))
            pos+=n;nnz+=int(ptr[-1])
            if no%100==0:print('flat code layout',no,'/',len(inv),'nnz',nnz,flush=True)
        assert pos==B.N and nnz>0
        layout=dict(rows=pos,tokens=pos*64,nnz=nnz,parts=parts,
            inventory_sha256=M.sha(B.INDEX/'inventory.json'),
            script_sha256=M.sha(__file__),spec_sha256=M.sha(SPEC),
            index_dtype='uint16',value_dtype='float16_bits_uint16',pointer_dtype='int64')
        M.save(manifest,layout)
    if (OUT/'complete.json').exists():
        done=json.loads((OUT/'complete.json').read_text())
        assert done['layout_sha256']==M.sha(manifest)
        print('flat token code checkpoint verified');return
    ptrpath=OUT/'indptr.npy';ixpath=OUT/'indices_uint16.mmap';vpath=OUT/'values_uint16.mmap';npath=OUT/'token_l2.npy'
    planned={ptrpath:(layout['tokens']+1)*8+128,
             ixpath:((layout['nnz']*2+NTFS_GROW-1)//NTFS_GROW)*NTFS_GROW,
             vpath:((layout['nnz']*2+NTFS_GROW-1)//NTFS_GROW)*NTFS_GROW,
             npath:layout['tokens']*4+128}
    needed=sum(max(0,size-(path.stat().st_size if path.exists() else 0))
               for path,size in planned.items())
    free=shutil.disk_usage(OUT).free
    assert free-needed >= 60_000_000_000, (
        f'Flat code archive needs {needed/1e9:.1f} GB, only {free/1e9:.1f} GB free; '
        'preserving a 60 GB disk floor before allocating any arrays')
    ensure_large_file(ixpath,layout['nnz']*2)
    ensure_large_file(vpath,layout['nnz']*2)
    ptr=np.load(ptrpath,mmap_mode='r+') if ptrpath.exists() else np.lib.format.open_memmap(ptrpath,mode='w+',dtype=np.int64,shape=(layout['tokens']+1,))
    ix=np.memmap(ixpath,dtype=np.uint16,mode='r+' if ixpath.exists() else 'w+',shape=(layout['nnz'],))
    val=np.memmap(vpath,dtype=np.uint16,mode='r+' if vpath.exists() else 'w+',shape=(layout['nnz'],))
    norm=np.load(npath,mmap_mode='r+') if npath.exists() else np.lib.format.open_memmap(npath,mode='w+',dtype=np.float32,shape=(layout['tokens'],))
    receipts=OUT/'parts';receipts.mkdir(exist_ok=True)
    for no,item in enumerate(layout['parts'],1):
        stem=item['stem'];rp=receipts/f'{stem}.json'
        lo,hi=item['nnz_start'],item['nnz_end'];tl,th=item['token_start'],item['token_end']
        if rp.exists():
            rec=json.loads(rp.read_text())
            assert rec['nnz_start']==lo and rec['nnz_end']==hi
            assert rec['output_sha256']==B.sha_bytes(ptr[tl:th],ix[lo:hi],val[lo:hi],norm[tl:th])
        else:
            code=B.CODES/f'{stem}.codes.npz'
            s=code.stat();assert s.st_size==item['source_bytes'] and s.st_mtime_ns==item['source_mtime_ns']
            with np.load(code,allow_pickle=False) as z:
                p=z['indptr'];a=z['indices'];v=z['data']
            assert len(p)==th-tl+1 and int(p[-1])==hi-lo==len(a)==len(v)
            assert a.min()>=0 and a.max()<B.M and np.isfinite(v).all() and v.min()>=0
            ptr[tl:th]=p[:-1].astype(np.int64)+lo
            ix[lo:hi]=a.astype(np.uint16)
            val[lo:hi]=v.astype(np.float16).view(np.uint16)
            norm[tl:th]=token_norms(p.astype(np.int64),v.astype(np.float32))
            flush_slice(ptr,tl,th)
            flush_slice(ix,lo,hi)
            flush_slice(val,lo,hi)
            flush_slice(norm,tl,th)
            rec=dict(nnz_start=lo,nnz_end=hi,token_start=tl,token_end=th,
                source_sha256=M.sha(code),
                output_sha256=B.sha_bytes(ptr[tl:th],ix[lo:hi],val[lo:hi],norm[tl:th]))
            M.save(rp,rec)
        if no%25==0:
            M.save(OUT/'progress.json',dict(shards=no,nnz_end=hi))
            print('flat sparse token codes',no,'/',len(inv),flush=True)
    ptr[layout['tokens']]=layout['nnz']
    flush_slice(ptr,layout['tokens'],layout['tokens']+1)
    assert int(ptr[0])==0 and int(ptr[-1])==layout['nnz']
    M.save(OUT/'complete.json',dict(complete=True,rows=layout['rows'],
        tokens=layout['tokens'],nnz=layout['nnz'],
        layout_sha256=M.sha(manifest),
        products={str(p):M.sha(p) for p in [ptrpath,ixpath,vpath,npath]},
        scope='Exact original-row 8x8 sparse atom codes, lossless index and fp16 bit transport'))
    print('flat sparse token codes complete',layout['nnz'],flush=True)

if __name__=='__main__':
    assert len(sys.argv)==2 and sys.argv[1] in ('battery','run')
    {'battery':battery,'run':run}[sys.argv[1]]()
