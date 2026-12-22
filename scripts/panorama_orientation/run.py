"""Local, resumable Biel orientation pilot. One CPU worker; shared geometry cache."""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
os.environ.setdefault('OMP_NUM_THREADS','1')
os.environ['CUDA_VISIBLE_DEVICES']=''
import argparse, datetime, fcntl, hashlib, json, math, time, traceback
from pathlib import Path
import cv2
import numpy as np
from PIL import Image
from orientation import fit, overlay, DEFAULTS, circular_error
from geometry import fetch_patch


def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
    return h.hexdigest()


def atomic(path,data):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.tmp')
    with open(tmp,'w') as f:
        json.dump(data,f,indent=2,allow_nan=False);f.write('\n');f.flush();os.fsync(f.fileno())
    tmp.replace(path)


def stamp():return datetime.datetime.now(datetime.timezone.utc).isoformat()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--geometry-root',type=Path,help='Bulk point/source cache; defaults to output/geometry')
    p.add_argument('--max-captures',type=int,default=128)
    p.add_argument('--max-seconds',type=int,default=1200)
    p.add_argument('--byte-cap',type=int,default=1_000_000_000)
    p.add_argument('--request-cap',type=int,default=4096)
    p.add_argument('--bbox',type=float,nargs=4,default=[2579152.75,1213866.125,2594152.75,1228866.125],
                   metavar=('E_MIN','N_MIN','E_MAX','N_MAX'),help='Camera scope in EPSG:2056; default existing15km Biel frame')
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    geometry_root=(a.geometry_root or a.out/'geometry').resolve()
    lock=open(a.out/'runner.lock','a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    cv2.setNumThreads(2)
    raw=json.loads(a.manifest.read_text());rows=raw if isinstance(raw,list) else raw['records']
    if len({r['capture_id'] for r in rows}) != len(rows):raise ValueError('duplicate capture IDs')
    for r in rows:
        if not (a.bbox[0]<=float(r['e'])<=a.bbox[2] and a.bbox[1]<=float(r['n'])<=a.bbox[3]):
            raise ValueError('Camera outside configured geographic scope')
        if r.get('crs')!='EPSG:2056':raise ValueError('Expected explicit EPSG:2056 camera coordinates')
    code={n:sha(Path(__file__).parent/n) for n in ['run.py','orientation.py','geometry.py']}
    contract=dict(schema=1,manifest_sha256=sha(a.manifest),code_sha256=code,
                  configuration=dict(fit=DEFAULTS,grid_m=250,patch_radius_m=300,patch_resolution_m=.30,max_points=20_000_000,geometry_root=str(geometry_root),
                                     byte_cap=a.byte_cap,request_cap=a.request_cap,max_captures=a.max_captures,bbox_lv95=a.bbox),
                  scope='New orientation development only; no training, sealed outcomes, public service integration or prior workflow restart')
    identity=hashlib.sha256(json.dumps(contract,sort_keys=True).encode()).hexdigest()
    contract['identity']=identity
    cp=a.out/'contract.json'
    if cp.exists() and json.loads(cp.read_text()) != contract:
        raise RuntimeError('Inputs/code/config changed; use a new output generation')
    atomic(cp,contract)
    start=time.monotonic();done=[];stopped=None
    def summary():
        counts={}
        for r in done: counts[r['status']]=counts.get(r['status'],0)+1
        atomic(a.out/'status.json',dict(updated_at=stamp(),identity=identity,total_candidates=len(rows),
              completed=len(done),remaining=len(rows)-len(done),counts=counts,stop_reason=stopped,
              elapsed_this_invocation_s=time.monotonic()-start,
              records=done,readiness='Exploratory orientation estimates; no qualified training pairs or 3D scene-graph positions'))
    for row in rows:
        safe=hashlib.sha256(row['capture_id'].encode()).hexdigest()[:20]
        dest=a.out/'captures'/safe;resultfile=dest/'result.json'
        imagepath=Path(row['image_path'])
        if not imagepath.is_file(): raise RuntimeError(f'Missing input image: {imagepath}')
        imagehash=sha(imagepath)
        if row.get('image_sha256') and row['image_sha256']!=imagehash:
            raise RuntimeError(f'Input image changed: {row["capture_id"]}')
        if resultfile.exists():
            rec=json.loads(resultfile.read_text())
            if rec['identity']!=identity or rec['image_sha256']!=imagehash:
                raise RuntimeError('Cached result input identity mismatch')
            for key,expected in rec.get('artifacts',{}).items():
                if not (dest/key).is_file() or sha(dest/key)!=expected:
                    raise RuntimeError(f'Corrupted or missing cached artifact: {dest/key}')
            gp=Path(rec['geometry_path'])
            if not gp.is_file() or sha(gp)!=rec['geometry_sha256']:
                raise RuntimeError(f'Corrupted or missing cached geometry: {gp}')
            receipt=gp.with_suffix('.json')
            if not receipt.is_file() or sha(receipt)!=rec['geometry_receipt_sha256']:
                raise RuntimeError(f'Corrupted or missing cached geometry receipt: {receipt}')
            done.append(rec);continue
        if len(done)>=a.max_captures or time.monotonic()-start>a.max_seconds:
            stopped='finite_batch_or_wall_time_limit';break
        e=float(row['e']);n=float(row['n'])
        if not (math.isfinite(e) and math.isfinite(n)):raise ValueError('invalid camera location')
        ce=(math.floor(e/250)+.5)*250;cn=(math.floor(n/250)+.5)*250
        patchpath=geometry_root/f'{int(ce)}_{int(cn)}.npz'
        dest.mkdir(parents=True,exist_ok=True)
        tick=time.monotonic()
        try:
            patch=fetch_patch(ce,cn,patchpath,a.out/'transfer_ledger.json',byte_cap=a.byte_cap,
                              radius_m=300,resolution_m=.30,max_requests=a.request_cap,
                              total_network_s=1800,max_points=20_000_000,source_cache_dir=geometry_root/'sources')
        except Exception as ex:
            # Retain an attempt, but do not permanently mark an unfetched camera
            # complete. A later invocation resumes it under the same contract.
            stopped=f'geometry_fetch_stopped: {type(ex).__name__}: {ex}'
            atomic(a.out/'last_fetch_error.json',dict(time=stamp(),capture_id=row['capture_id'],
                   grid_centre=[ce,cn],error=stopped,traceback=traceback.format_exc()))
            print(stopped,flush=True);break
        with Image.open(imagepath) as im:
            im.load();rgb=np.asarray(im.convert('RGB'))
        if len(patch['xyz'])==0:
            result,diagnostic=dict(status='missing_geometry',reason='No compatible source point geometry in requested patch'),None
        else:
            result,diagnostic=fit(rgb,patch['xyz'],patch['classification'],e,n)
        # Missing neighbouring tiles outside this camera's150m support do not
        # invalidate it. Intersecting holes remain visible and downgrade support.
        missing=[]
        for hole in patch['missing_coverage']:
            tx,ty=hole['tile'];xmin,xmax=tx*1000,(tx+1)*1000;ymin,ymax=ty*1000,(ty+1)*1000
            dx=max(xmin-e,0,e-xmax);dy=max(ymin-n,0,n-ymax)
            if math.hypot(dx,dy)<DEFAULTS['radius_m']:missing.append(hole)
        result['missing_geometry_in_camera_radius']=missing
        if missing and result['status']=='candidate_supported':
            result['status']='ambiguous';result['reasons'].append('incomplete_geometry_coverage')
        result.update(identity=identity,capture_id=row['capture_id'],provider=row.get('provider'),
                      e=e,n=n,image_path=str(imagepath),image_sha256=imagehash,
                      source_metadata=row.get('metadata_path'),source_record=row,
                      geometry_path=str(patchpath),geometry_sha256=sha(patchpath),
                      geometry_receipt_sha256=sha(patchpath.with_suffix('.json')),
                      geometry_provenance=patch['provenance'],finished_at=stamp(),
                      seconds=time.monotonic()-tick,artifacts={})
        # Reference compass is deliberately consumed only AFTER estimation.
        reference=row.get('recorded_orientation',{})
        heading=row.get('recorded_heading_deg',reference.get('yaw_degrees',reference.get('expected_image_centre_bearing_degrees')))
        result['reference_heading_deg']=heading
        result['reference_heading_role']='Source metadata comparison only; not surveyed truth and not an estimator input'
        if heading is not None and result.get('centre_heading_deg') is not None:
            result['difference_from_reference_deg']=circular_error(result['centre_heading_deg'],float(heading))
        if diagnostic is not None:
            jpg=dest/'overlay.jpg';tmp=dest/'overlay.tmp.jpg'
            Image.fromarray(overlay(diagnostic,result)).save(tmp,quality=88);tmp.replace(jpg)
            result['artifacts']['overlay.jpg']=sha(jpg)
            curve=dest/'yaw_scores.npz';temp=dest/'yaw_scores.tmp.npz'
            np.savez_compressed(temp,fit=diagnostic['fit_curve'],check=diagnostic['check_curve'])
            temp.replace(curve);result['artifacts']['yaw_scores.npz']=sha(curve)
        atomic(resultfile,result);done.append(result);summary()
        print(json.dumps({k:result.get(k) for k in ['capture_id','status','centre_heading_deg','difference_from_reference_deg','seconds']}),flush=True)
    summary()
    print(json.dumps(dict(completed=len(done),remaining=len(rows)-len(done),stop_reason=stopped)),flush=True)


if __name__=='__main__':main()
