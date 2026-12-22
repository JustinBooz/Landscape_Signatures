"""Checkpointed 32-coordinate point display payload from exact capture scores.

No 500 m values are assigned to individual captures. The 32-coordinate display
sketch is the first 32 components of the verified 128D cell-profile PCA; it
retains 82.1% of geographic-cell variance and permits a locally refitted colour
basis. Analytical axes and regions continue to use their own measured scores.
"""
from __future__ import annotations

import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

RELEASE=Path('/media/jubooz/EXTERNAL_1/mlaxes_local2048_release_20261007')
CACHE=Path('/media/jubooz/DISK_4/human_study_options_20261009/model_cache')
BASIS=Path('/media/jubooz/DISK_4/multilevel_point_gradient_20261009/display_basis_128.npz')
OUT=Path('/media/jubooz/DISK_4/multilevel_point_field32_20261009')
WEST,EAST,STRIP=2480000,2840000,2500
N=(EAST-WEST)//STRIP
DTYPE=np.dtype([('e','<f4'),('n','<f4'),('scores','<f2',(32,))])


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as stream:
        while block:=stream.read(4<<20):h.update(block)
    return h.hexdigest()


def save_state(state):
    target=OUT/'checkpoint.json';temp=OUT/'checkpoint.tmp'
    temp.write_text(json.dumps(state,separators=(',',':')));temp.replace(target)


def main():
    OUT.mkdir(exist_ok=True,parents=True)
    strips=OUT/'strips';strips.mkdir(exist_ok=True)
    manifest=json.loads((RELEASE/'release/places/places.json').read_text())
    assert manifest['observed_captures']==9570939 and len(manifest['observed_shards'])==256
    basis=np.load(BASIS)
    means=basis['mean'].astype(np.float32)
    components=basis['components'][:32].astype(np.float32)
    original=np.load('/media/jubooz/DISK_4/multilevel_point_gradient_20261009/display_basis.npz')
    assert np.array_equal(components[:3],original['components'])
    assert np.array_equal(means,original['mean'])
    metadata=pd.read_parquet('/media/jubooz/DISK_4/multilevel_map_input_cache_20261009/files/metadata/capture_locations.parquet',columns=['capture_id','capture_e','capture_n','capture_supported'])
    assert metadata.capture_id.is_unique and metadata.capture_supported.all()
    assert len(metadata)==manifest['observed_captures']
    size=int(metadata.capture_id.max())+1
    east=np.full(size,np.nan,np.float32);north=np.full(size,np.nan,np.float32)
    ids=metadata.capture_id.to_numpy();east[ids]=metadata.capture_e.to_numpy('float32');north[ids]=metadata.capture_n.to_numpy('float32')
    del metadata
    state_path=OUT/'checkpoint.json'
    state=json.loads(state_path.read_text()) if state_path.exists() else {'next':0,'counts':[0]*N,'bytes':[0]*N,'model':manifest['model']}
    assert state['model']==manifest['model']
    for j in range(N):
        with (strips/f'{j:03}.bin').open('ab') as stream:stream.truncate(state['bytes'][j])
    device='cuda:0' if torch.cuda.is_available() else 'cpu'
    torch.backends.cuda.matmul.allow_tf32=False
    component_tensor=torch.from_numpy(components.T.copy()).to(device)
    offset_tensor=torch.from_numpy(means@components.T).to(device)
    for shard in range(state['next'],len(manifest['observed_shards'])):
        z=np.load(manifest['observed_shards'][shard]);capture_id=z['capture_id'];source=Path(str(z['mean_path']))
        cached=CACHE/source.name;receipt=json.loads(cached.with_suffix('.json').read_text())
        assert source.resolve()==Path(receipt['source']['path']).resolve()
        assert source.stat().st_size==cached.stat().st_size==receipt['source']['bytes']
        x=np.load(cached,mmap_mode='r')
        assert x.shape==(len(capture_id),2112)
        e=east[capture_id];n=north[capture_id]
        assert np.isfinite(e).all() and np.isfinite(n).all()
        with torch.no_grad():
            tensor=torch.from_numpy(np.asarray(x,dtype=np.float32)).to(device)
            projected=(tensor@component_tensor-offset_tensor).cpu().numpy().astype('<f2')
        block=np.empty(len(capture_id),DTYPE);block['e']=e;block['n']=n;block['scores']=projected
        index=np.floor((e-WEST)/STRIP).astype(np.int16)
        assert (index>=0).all() and (index<N).all()
        order=np.argsort(index,kind='stable');sorted_index=index[order]
        starts=np.searchsorted(sorted_index,np.arange(N+1),side='left')
        for j in range(N):
            if starts[j]==starts[j+1]:continue
            with (strips/f'{j:03}.bin').open('ab') as stream:
                stream.write(block[order[starts[j]:starts[j+1]]].tobytes())
            state['counts'][j]+=int(starts[j+1]-starts[j])
        state['next']=shard+1
        state['bytes']=[(strips/f'{j:03}.bin').stat().st_size for j in range(N)]
        save_state(state)
        if (shard+1)%16==0:print('projected',shard+1,'/256',flush=True)
    assert sum(state['counts'])==manifest['observed_captures']
    files=[]
    for j in range(N):
        raw=strips/f'{j:03}.bin'
        records=np.memmap(raw,dtype=DTYPE,mode='r') if raw.stat().st_size else np.empty(0,dtype=DTYPE)
        assert len(records)==state['counts'][j]
        order=np.argsort(records['n'],kind='stable') if len(records)>250000 else None
        parts=[]
        for piece,start in enumerate(range(0,len(records),250000)):
            stop=min(len(records),start+250000)
            out=OUT/f'field_{j:03}_{piece:02}.bin.gz'
            if not out.exists() or out.stat().st_mtime<raw.stat().st_mtime:
                with out.open('wb') as dest:
                    with gzip.GzipFile(filename='',fileobj=dest,mode='wb',compresslevel=5,mtime=0) as compressed:
                        chunk=records[order[start:stop]] if order is not None else records[start:stop]
                        compressed.write(chunk.tobytes())
            assert out.stat().st_size<25*1024*1024,(out,out.stat().st_size)
            chunk=records[order[start:stop]] if order is not None else records[start:stop]
            parts.append({'file':out.name,'points':stop-start,'bytes':out.stat().st_size,'sha256':sha(out),
                          'south':float(chunk['n'].min()),'north':float(chunk['n'].max())})
        files.append({'west':WEST+j*STRIP,'parts':parts,'points':state['counts'][j]})
    receipt={'model':manifest['model'],'captures':sum(state['counts']),'source':'exact frozen observed capture scores and canonical capture coordinates',
             'basis':str(BASIS),'dimensions':32,'basis_variance_fraction_500m_cells':float(basis['explained'][:32].sum()),
             'basis_first3_equal_prior':True,'dtype':'little-endian float32 e,n; float16 scores[32]',
             'record_bytes':DTYPE.itemsize,'strip_west':WEST,'strip_width_m':STRIP,'strips':files,
             'limitations':'display projection only; local 3D colours need refitting and cannot encode all 2112 score distances'}
    (OUT/'POINT_FIELD32.json').write_text(json.dumps(receipt,separators=(',',':')))
    print('finished',sum(state['counts']),'points',flush=True)


if __name__=='__main__':main()
