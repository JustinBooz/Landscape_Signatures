#!/usr/bin/env python3
"""Source-preserving Apple panorama reprojection into a common geographic frame.

Inverse-map the same spherical face geometry and YXZ sphere correction used by
sk-zk/lookaround-map's LookAroundAdapter and Photo Sphere Viewer's Renderer.
No inferred pixels, registration warp, exposure alteration or GPU computation.
"""
import argparse,concurrent.futures as cf,gzip,json,math,os,shutil,sys,threading,time
from dataclasses import asdict
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
from PIL import Image
import pillow_heif
from scipy.spatial.transform import Rotation
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'scripts/one_off'))
from prepare_study_temporal_crops_20261009 import OUT,OLD,SOURCE,fetch,LOCAL,lookaround,Session
from study_apple_2021_2026_20261008 import decode
from build_study_model_options_20261009 import sha,dump
PARENT=OUT.parent;MENU=PARENT/'temporal_places'
DEST=Path('/media/jubooz/DISK_4/human_study_options_20261009/panoramas')
WIDTH=4096;HEIGHT=2048
cv2.setNumThreads(1)


def ray_map(camera,world_to_rig,bearings,elevations,shape,index):
    # Photo Sphere Viewer world convention: yaw zero points along +Z;
    # increasing compass bearing moves toward -X. Y points up.
    co=np.cos(elevations);v=np.stack(np.broadcast_arrays(-np.sin(bearings)*co,np.sin(elevations),np.cos(bearings)*co),axis=-1)
    v=v@world_to_rig.T
    if index>=4:
        c=Rotation.from_euler('z',-camera.position.roll).as_matrix()@Rotation.from_euler('x',-camera.position.pitch).as_matrix()
        v=v@c
    f=camera.lens_projection;p=camera.position
    phi_start=p.yaw-f.fov_s/2-math.pi/2
    theta_start=math.pi/2-f.fov_h/2-f.cy
    phi=(np.arctan2(v[...,2],v[...,0])-phi_start)%(2*math.pi)
    theta=np.arccos(np.clip(v[...,1],-1,1))-theta_start
    valid=(phi<=f.fov_s)&(theta>=0)&(theta<=f.fov_h)
    mx=(phi/f.fov_s*shape[1]-.5).astype(np.float32);my=(theta/f.fov_h*shape[0]-.5).astype(np.float32)
    return mx,my,valid


def project(faces,cameras,heading,pitch,roll,width=WIDTH):
    height=width//2;result=np.zeros((height,width,3),np.uint8);coverage=np.zeros((height,width),bool)
    rig_to_world=Rotation.from_euler('YXZ',[heading,pitch,roll]).as_matrix()
    bearings=((np.arange(width,dtype=float)+.5)/width-.5)*2*math.pi
    for row in range(0,height,128):
        elev=(.5-(np.arange(row,min(row+128,height),dtype=float)+.5)/height)*math.pi
        for index in [5,4,3,2,1,0]:
            f=cameras[index].lens_projection
            assert abs(f.cx)<1e-6 and all(abs(getattr(f,k))<1e-6 for k in ['k2','k3','k4','lx','ly']),'Unregistered nonzero lens distortion'
            mx,my,ok=ray_map(cameras[index],rig_to_world.T,bearings[None,:],elev[:,None],faces[index].shape,index)
            pixels=cv2.remap(faces[index],mx,my,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
            result[row:row+len(elev)][ok]=pixels[ok];coverage[row:row+len(elev)]|=ok
    return result,coverage


def tests():
    from streetlevel.lookaround.panorama import CameraMetadata,LensProjection,OrientedPosition
    camera=CameraMetadata(LensProjection(math.pi/2,math.pi/2,0,0,0,0,0,0,0),OrientedPosition(0,0,0,0,0,0))
    # Back face is centered south at zero pose; front/back convention agrees
    # with the upstream sphere mesh, independently of interpolation.
    x,y,ok=ray_map(camera,np.eye(3),np.array([[math.pi]]),np.array([[0.]]),(100,100,3),0)
    assert ok.item() and abs(x.item()-49.5)<1e-5 and abs(y.item()-49.5)<1e-5
    for heading,pitch,roll in [(.7,.08,-.04),(-1.2,-.1,.1),(0.,0.,0.)]:
        R=Rotation.from_euler('YXZ',[heading,pitch,roll]).as_matrix()
        for u,v in [(20.,30.),(50.,50.),(80.,65.)]:
            phi=-math.pi/2-camera.lens_projection.fov_s/2+(u+.5)/100*camera.lens_projection.fov_s
            theta=math.pi/2-camera.lens_projection.fov_h/2+(v+.5)/100*camera.lens_projection.fov_h
            local=np.array([math.cos(phi)*math.sin(theta),math.cos(theta),math.sin(phi)*math.sin(theta)])
            world=R@local;b=math.atan2(-world[0],world[2]);e=math.asin(world[1])
            xx,yy,ok=ray_map(camera,R.T,np.array([[b]]),np.array([[e]]),(100,100,3),0)
            assert ok.item() and abs(xx.item()-u)<1e-4 and abs(yy.item()-v)<1e-4
    print('PASS: independent forward/inverse spherical camera geometry, heading, pitch and roll',flush=True)


def work(r):
    start=time.time();key=r['asset_key'];receipt=DEST/f'{key}.json';image_path=DEST/f'{key}.jpg'
    if receipt.exists():
        rec=json.loads(receipt.read_text());assert rec['endpoint_id']==r['endpoint_id'] and rec['code_sha256']==sha(__file__) and sha(image_path)==rec['image_sha256'];return rec
    # exFAT cannot hardlink: verified copies preserve the original source bytes.
    for f in range(4):
        raw=OUT/'raw'/f'{key}-{f}.heic';old=OLD/'raw'/raw.name
        if not raw.exists() and old.exists():
            rec=json.loads((OLD/'images_receipts'/f'{key}.json').read_text());assert rec['endpoint_id']==r['endpoint_id'];expected=next(x for x in rec['images'] if x['face']==f)['raw_sha256'];assert sha(old)==expected;shutil.copyfile(old,raw);assert sha(raw)==expected
    success,error=fetch(r)
    if not success:raise RuntimeError(str(error))
    if not hasattr(LOCAL,'session'):LOCAL.session=Session();LOCAL.auth=lookaround.Authenticator()
    rawtile=Path(r['source_root'])/r['source_raw_tile'];panos=decode(gzip.decompress(rawtile.read_bytes()));p=next(p for p in panos if str(p.id)==r['pano_id'] and str(p.build_id)==r['build_id'])
    assert len(p.camera_metadata)==6 and abs(p.heading-r['heading_rad'])<1e-10
    faces=[];sources=[]
    for f in range(6):
        raw=(OUT/'raw' if f<4 else DEST/'raw')/f'{key}-{f}.heic'
        if not raw.exists():
            for attempt in range(4):
                try:
                    payload=lookaround.get_panorama_face((int(r['pano_id']),int(r['build_id'])),f,3,LOCAL.auth,session=LOCAL.session);tmp=raw.with_suffix('.tmp');tmp.write_bytes(payload)
                    with Image.open(tmp) as im:im.load()
                    tmp.replace(raw);break
                except Exception:
                    if attempt==3:raise
                    time.sleep(2**attempt)
        with Image.open(raw) as im:faces.append(np.asarray(im.convert('RGB')))
        sources.append(dict(face=f,path=str(raw),sha256=sha(raw),size=list(faces[-1].shape[:2][::-1])))
    pixels,covered=project(faces,p.camera_metadata,p.heading,p.pitch,p.roll)
    tmp=image_path.with_suffix('.tmp');Image.fromarray(pixels).save(tmp,format='JPEG',quality=92,subsampling=0);tmp.replace(image_path)
    rec=dict(endpoint_id=r['endpoint_id'],image=str(image_path),image_sha256=sha(image_path),width=WIDTH,height=HEIGHT,source_zoom=3,sources=sources,calibration=[asdict(c) for c in p.camera_metadata],heading_rad=p.heading,pitch_rad=p.pitch,roll_rad=p.roll,north_centered=True,metadata_level_correction=True,pixel_coverage=float(covered.mean()),uncovered_pixels=int((~covered).sum()),uncovered_policy='black; no invented pixels',code_sha256=sha(__file__),source_tile_sha256=sha(rawtile),geometry='Inverse of upstream LookAroundAdapter spherical face mesh and Photo Sphere Viewer YXZ sphere correction; bilinear source sampling; deterministic overlap priority 5,4,3,2,1,0',seconds=time.time()-start)
    dump(receipt,rec);return rec


def main(limit,workers):
    tests();pillow_heif.register_heif_opener();DEST.mkdir(parents=True,exist_ok=True);(DEST/'raw').mkdir(exist_ok=True)
    dump(OUT/'PANORAMA_LOCATION.json',dict(path=str(DEST),filesystem_note='Explicit location manifest because source volume does not support symlinks'))
    options=pd.read_parquet(MENU/'review_options.parquet');pairs=pd.read_parquet(SOURCE/'pairs.parquet');pairs=pairs[pairs.before_endpoint_id.isin(options.endpoint_id)];pairs.to_parquet(MENU/'review_pairs.parquet',index=False)
    ids=set(pairs.before_endpoint_id)|set(pairs.after_endpoint_id);rows=pd.read_parquet(OUT/'endpoints.parquet');rows=rows[rows.endpoint_id.isin(ids)].sort_values('endpoint_id')
    assert set(rows.endpoint_id)==ids
    if limit:rows=rows.head(limit)
    done=[];fail=[];start=time.time()
    with cf.ThreadPoolExecutor(max_workers=workers) as pool:
        futures={pool.submit(work,r):r['endpoint_id'] for r in rows.to_dict('records')}
        for f in cf.as_completed(futures):
            try:done.append(f.result())
            except Exception as e:fail.append(dict(endpoint_id=futures[f],error=repr(e)))
            if (len(done)+len(fail))%10==0:print(json.dumps(dict(stage='stitched_panoramas',done=len(done),total=len(rows),failures=len(fail),seconds=time.time()-start)),flush=True)
    rec=dict(complete=not fail,endpoints=len(done),pairs=len(pairs),locations=int(options.endpoint_id.nunique()),failures=fail,heading_and_level_from_provider=True,final_stimulus_matching=False,source_images_only=True,seconds=time.time()-start,code_sha256=sha(__file__),minimum_pixel_coverage=min(x['pixel_coverage'] for x in done) if done else None)
    dump(MENU/('PANORAMA_PILOT.json' if limit else 'PANORAMAS_COMPLETE.json'),rec)
    if not limit and not fail:dump(MENU/'review_photos.json',dict(complete=True,endpoints=len(done),failures=[],source='expanded panorama acquisition; original four crops retained'))
    print(json.dumps(rec),flush=True)
    if fail:raise RuntimeError('Some panorama sources are incomplete; resume')
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--limit',type=int);a.add_argument('--workers',type=int,default=4);z=a.parse_args();main(z.limit,z.workers)
