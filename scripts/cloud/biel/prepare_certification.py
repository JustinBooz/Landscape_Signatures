"""Freeze small original-output fixtures and outcome-blind H100 benchmark panels."""
import argparse,json,zipfile
from pathlib import Path
import numpy as np
import pandas as pd
from common import sha,save_json


def archive_row(path,key,row):
    # Stored NPZ members permit a bounded row read without materializing a shard.
    with zipfile.ZipFile(path) as z, z.open(key+'.npy') as f:
        version=np.lib.format.read_magic(f)
        shape,fortran,dtype=np.lib.format._read_array_header(f,version)
        if fortran or dtype.hasobject:raise ValueError('unsupported archive layout')
        size=int(np.prod(shape[1:]))*dtype.itemsize
        f.seek(row*size,1)
        value=np.frombuffer(f.read(size),dtype=dtype).reshape(shape[1:]).copy()
        return value


def main(a):
    a.out.mkdir(parents=True,exist_ok=True)
    if (a.out/'fixtures.json').exists():raise ValueError('preserve frozen fixtures')
    d=pd.read_parquet(a.images/'images.parquet').sort_values('observation_id')
    native=d[d.generation.eq('native_corpus')].groupby('source',sort=True).head(2).copy()
    fresh=d[d.generation.ne('native_corpus')].copy();fresh['rank']=fresh.groupby('source').cumcount()
    fresh=fresh.sort_values(['rank','source']).head(16).drop(columns='rank')
    parity=pd.concat([native,fresh]).reset_index(drop=True)
    parity.to_parquet(a.out/'parity.parquet',index=False)
    # Stable hashes already order observations uniformly; disjoint from parity/startup prefix.
    remainder=d[~d.observation_id.isin(parity.observation_id)].copy()
    natural=remainder.iloc[128:128+768].copy()
    remainder=remainder[~remainder.observation_id.isin(natural.observation_id)]
    remainder['rank']=remainder.groupby(['generation','source']).cumcount()
    balanced=remainder.sort_values(['rank','generation','source','observation_id']).head(256).drop(columns='rank')
    natural.to_parquet(a.out/'natural.parquet',index=False);balanced.to_parquet(a.out/'balanced.parquet',index=False)
    # Resolve native crop and graph row identities independently.
    crop=pd.concat([pd.read_parquet(p) for p in sorted((a.native/'crops').glob('*.index.parquet'))]).set_index('global_index')
    scene=a.repo/'graph_pipeline/outputs_v2_vitl/attention_lane/scene_graph_campaign/scene_graph_cities_U8E8_20260929'
    ver=json.loads((scene/'verify_complete.json').read_text())
    if not ver['complete'] or ver.get('bad_count',0):raise ValueError('original scene verification failed')
    reference={};provenance=[]
    fields=['labels','al_q','al_s','raw_q','raw_s','cls_part','pp','pp_sd','nonE_share','cnt','cell_depth','cell_valid','node_dist','node_logdepth_mad','node_logdepth_iqr','node_tier','node_valid_share','node_normal_valid_share','node_ground_geometry_m','node_ground_moge_m','node_orientation_shares','node_orientation','node_horizon','cell_normals','cls_removed','patch_removed']
    for i,r in native.reset_index(drop=True).iterrows():
        stem=Path(r.embedding_file).stem;sp=scene/'store'/f'{stem}.sidecar.parquet'
        side=pd.read_parquet(sp);side=side[side.global_index.eq(r.global_index)]
        if len(side)!=1 or side.iloc[0].pixel_sha256!=r.pixel_sha256 or side.iloc[0].status!='ok':raise ValueError('scene identity mismatch')
        j=int(side.iloc[0].array_row);npz=sp.with_name(stem+'.npz');receipt=sp.with_name(stem+'.receipt.json')
        rr=json.loads(receipt.read_text())
        if sha(sp)!=rr['sidecar_sha256'] or sha(npz)!=rr['npz_sha256']:raise ValueError('original scene bytes changed')
        for key in fields:reference[f'{i}/scene/{key}']=archive_row(npz,key,j)
        c=crop.loc[r.global_index];tp=a.native/'tokens'/Path(c.cache_shard).with_suffix('.npz')
        indices=np.load(tp)['global_index'];ii=np.flatnonzero(indices==r.global_index)
        if len(ii)!=1:raise ValueError('token identity missing or ambiguous')
        ix=int(ii[0]);pixel=archive_row(tp,'pixel_sha256',ix).item()
        if isinstance(pixel,bytes):pixel=pixel.decode()
        if pixel!=r.pixel_sha256:raise ValueError('token pixel mismatch')
        for key in ['al_q','al_s','glob','cls_raw','support33']:
            reference[f'{i}/token/{key}']=archive_row(tp,key,ix)
        provenance.append(dict(observation_id=r.observation_id,scene=str(npz),scene_sha256=rr['npz_sha256'],scene_receipt_sha256=sha(receipt),token_archive=str(tp),token_archive_stat=[tp.stat().st_size,tp.stat().st_mtime_ns],token_receipt_sha256=sha(tp.with_suffix('.rows.json')),token_row=ix,token_integrity='selected slices hashed in fixture; full original token archive not rehashed'))
        print(f'fixture {i+1}/{len(native)}',flush=True)
    np.savez(a.out/'references.npz',**reference)
    save_json(a.out/'fixtures.json',dict(status='fixtures_frozen',images_sha256=sha(a.images/'images.json'),native_count=len(native),parity_count=len(parity),benchmark_counts={'natural':len(natural),'balanced':len(balanced)},files={p.name:sha(p) for p in a.out.glob('*') if p.is_file()},provenance=provenance,scene_verification_sha256=sha(scene/'verify_complete.json')))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--images',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--repo',type=Path,default=Path(__file__).resolve().parents[3]);p.add_argument('--native',type=Path,default=Path('/media/jubooz/DISK_3/biel_native33'));main(p.parse_args())
