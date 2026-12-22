#!/usr/bin/env python3
"""Prepare exact canonical photographs and scores for environmental nominations."""
import argparse,concurrent.futures as cf,json,sys,time
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'scripts/one_off'))
import build_study_model_options_20261009 as B
from build_study_environment_contrasts_20261009 import OUT,OLD,setup

def prepare():
    r,s=setup();assert (OUT/'NOMINATED.json').exists()
    opts=pd.read_parquet(OUT/'nominations.parquet');opts.to_parquet(OUT/'review_options.parquet',index=False)
    for radius in [512,1024,2048]:
        link=OUT/f'metadata_r{radius}'
        if not link.exists():link.symlink_to(OLD/f'metadata_r{radius}',target_is_directory=True)
    import collect_study_review_options_20261009 as C
    c,_,_,_=B.load();C.load=lambda:(c,r,OUT,s)
    if not (OUT/'option_metadata_receipt.json').exists():C.metadata()
    import package_study_options_20261009 as P
    P.OUT=OUT;P.WEB=OLD/'review'
    if not (OUT/'single_photo_receipt.json').exists():P.photos()

def scores():
    r,s=setup();frames=pd.read_parquet(OUT/'option_frames.parquet').set_index('global_index');wanted=set(map(int,frames.index));means=np.load(OUT/'model_contrasts.npz')['means'];found={};vectors={};began=time.time()
    def read(entry):
        p=Path(entry['path']);st=p.stat();assert st.st_size==entry['bytes'] and st.st_mtime_ns==entry['mtime_ns']
        with np.load(p) as z:
            at=np.flatnonzero(np.isin(z['global_index'],list(wanted)))
            return ({k:z[k][at] for k in z.files},entry) if len(at) else None
    with cf.ThreadPoolExecutor(max_workers=4) as pool:
        for z in pool.map(read,s['view_scores']['files']):
            if z is None:continue
            values,entry=z
            for k,g in enumerate(values['global_index']):
                gid=int(g);assert gid not in vectors
                assert int(values['capture_id'][k])==int(frames.at[gid,'capture_id'])
                assert int(values['support_bits'][k])==int(frames.at[gid,'usable_bits']) and int(values['observed_cells'][k])==int(frames.at[gid,'n_usable'])
                x=values['scores'][k].astype(np.float32);assert len(x)==2112 and np.isfinite(x).all();vectors[gid]=x
                found[str(gid)]=dict(capture_id=int(values['capture_id'][k]),observed_cells=int(values['observed_cells'][k]),distances_to_metadata_means=np.linalg.norm(x[None,:].astype(np.float64)-means,axis=1).tolist(),source_score_file=entry)
    missing=sorted(wanted-set(vectors));assert all(int(frames.at[g,'n_usable'])==0 for g in missing)
    order=sorted(vectors);np.savez_compressed(OUT/'option_view_coordinates.npz',global_index=np.array(order),scores=np.stack([vectors[g] for g in order]))
    B.dump(OUT/'option_view_diagnostics.json',found);B.dump(OUT/'option_view_receipt.json',dict(complete=True,model=s['model'],canonical_views=len(wanted),scored_views=len(vectors),unsupported_global_indices=missing,all_score_identities_and_support_verified=True,seconds=time.time()-began))

def sheets():
    from PIL import Image,ImageDraw
    f=pd.read_parquet(OUT/'option_frames.parquet').sort_values('global_index');folder=OUT/'enclosure_review';folder.mkdir(exist_ok=True);rows=f.to_dict('records');index=[]
    for start in range(0,len(rows),30):
        batch=rows[start:start+30];canvas=Image.new('RGB',(1500,6*280),'#202020');draw=ImageDraw.Draw(canvas)
        for j,r in enumerate(batch):
            col=j%5;row=j//5;gid=int(r['global_index']);p=OLD/'review/images'/f'{gid}.png'
            with Image.open(p) as im:im.thumbnail((260,250));canvas.paste(im,(col*300+(300-im.width)//2,row*280+24))
            draw.text((col*300+8,row*280+4),f'{j+1}: {gid}',fill='white');index.append(dict(sheet=start//30+1,position=j+1,global_index=gid,capture_id=int(r['capture_id']),image_sha256=B.sha(p)))
        canvas.save(folder/f'sheet_{start//30+1:02d}.jpg',quality=93)
    pd.DataFrame(index).to_parquet(folder/'index.parquet',index=False);print('Enclosure review sheets:',len(index),'images',flush=True)
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('stage',choices=['prepare','scores','sheets','all']);z=a.parse_args()
    if z.stage in ['prepare','all']:prepare()
    if z.stage in ['scores','all']:scores()
    if z.stage in ['sheets','all']:sheets()
