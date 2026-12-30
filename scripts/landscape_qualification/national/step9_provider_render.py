#!/usr/bin/env python3
"""Six-face Apple geometry qualification for the frozen Step 9 second-provider set.

No embeddings or effect estimates. All output is isolated under geometry/.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import os
import time
from pathlib import Path

# The installed polar-face projector selects CUDA at import. Geometry shares a
# workstation with model extraction, so force its deterministic CPU route.
os.environ['CUDA_VISIBLE_DEVICES'] = ''

import numpy as np
from PIL import Image, ImageDraw
import pillow_heif
from streetlevel.lookaround import reproject
from streetlevel.lookaround.panorama import CameraMetadata, LensProjection, OrientedPosition
from scripts.landscape_qualification.national.broadening_b_projection import render

pillow_heif.register_heif_opener()
BASE = Path('/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/step9_second_provider_20261230')
CAPTURES = BASE / 'population/captures.json'
ACQUISITION = BASE / 'acquisition/panoramas'
OUT = BASE / 'geometry'
ERP_W, ERP_H = 1024, 512
HI_W, HI_H = 2048, 1024
SIDE = 518
BAND_DEG = math.degrees(math.atan(1 / math.sqrt(2)))


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def write_new(path: Path, data: bytes) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    digest = sha(data)
    if path.exists():
        if sha(path.read_bytes()) != digest:
            raise RuntimeError(f'Existing output differs: {path}')
        return digest
    tmp = path.with_name(path.name + '.part')
    if tmp.exists():
        tmp.unlink()
    tmp.write_bytes(data)
    os.replace(tmp, path)
    return digest


def png_bytes(arr: np.ndarray, mode: str) -> bytes:
    im = Image.fromarray(arr, mode=mode)
    buf = io.BytesIO()
    im.save(buf, format='PNG', optimize=False)
    return buf.getvalue()


def face_metadata(rec: dict) -> CameraMetadata:
    return CameraMetadata(LensProjection(**rec['lens_projection']), OrientedPosition(**rec['position']))


def paste_side(rgb: Image.Image, support: Image.Image, contributor: Image.Image,
               face: Image.Image, camera: CameraMetadata, face_idx: int):
    lens, pos = camera.lens_projection, camera.position
    phi = math.pi + pos.yaw - lens.fov_s / 2
    if phi < 0:
        phi += 2 * math.pi
    theta = math.pi / 2 - lens.fov_h / 2 - lens.cy
    scale = HI_H / math.pi
    fw, fh = math.ceil(lens.fov_s * scale), math.ceil(lens.fov_h * scale)
    x, y = math.ceil(phi * scale), math.ceil(theta * scale)
    scaled = face.resize((fw, fh), Image.Resampling.BICUBIC)
    mask = Image.new('L', (fw, fh), 255)
    index = Image.new('L', (fw, fh), face_idx + 1)
    for px in (x, x - HI_W):
        if px == x or x + fw > HI_W:
            rgb.paste(scaled, (px, y))
            support.paste(mask, (px, y))
            contributor.paste(index, (px, y))


def polar_float_support(camera: CameraMetadata):
    """Project a full-precision 0/1 source footprint through the same pose path."""
    lens, pos = camera.lens_projection, camera.position
    mask = Image.new('L', (HI_W, HI_H), 0)
    scale = HI_H / math.pi
    fw, fh = math.ceil(lens.fov_s * scale), math.ceil(lens.fov_h * scale)
    x, y = math.ceil((HI_W - lens.fov_s * scale) / 2), math.ceil((HI_H - lens.fov_h * scale) / 2)
    mask.paste(Image.new('L', (fw, fh), 255), (x, y))
    tensor = reproject._to_tensor(mask).to(reproject._device)
    projected = reproject._equi2equi(tensor, {'yaw':-pos.yaw,'pitch':pos.pitch,'roll':pos.roll})
    return projected[0].to('cpu').numpy()


def compose(faces: list[Image.Image], cameras: list[CameraMetadata]):
    rgb = Image.new('RGB', (HI_W, HI_H), (0, 0, 0))
    support = Image.new('L', (HI_W, HI_H), 0)
    contributor = Image.new('L', (HI_W, HI_H), 0)
    polar_audit=[]
    for idx in range(5, -1, -1):
        if idx > 3:
            projected = reproject._project_top_or_bottom_face(faces[idx], cameras[idx], HI_W, HI_H)
            alpha = projected.getchannel('A')
            rgb.paste(projected.convert('RGB'), (0, 0), alpha)
            a = np.asarray(alpha)
            float_mask=polar_float_support(cameras[idx])
            full=float_mask >= 1-1e-6
            polar_audit.append({'face':idx,'byte_alpha_254':int((a==254).sum()),
                                'byte_254_float_full':int(((a==254)&full).sum()),
                                'byte_254_float_partial':int(((a==254)&~full).sum()),
                                'float_partial_positive':int(((float_mask>0)&~full).sum())})
            valid = Image.fromarray(np.where(full, 255, 0).astype(np.uint8), 'L')
            index = Image.new('L', (HI_W, HI_H), idx + 1)
            support.paste(valid, (0, 0), valid)
            contributor.paste(index, (0, 0), valid)
        else:
            paste_side(rgb, support, contributor, faces[idx], cameras[idx], idx)
    raw_rgb = np.asarray(rgb)
    raw_support = np.asarray(support) == 255
    raw_contrib = np.asarray(contributor)
    # BOX uses exactly the 2x2 high-resolution footprint for each target sample.
    lo_rgb = np.asarray(rgb.resize((ERP_W, ERP_H), Image.Resampling.BOX))
    lo_support = raw_support.reshape(ERP_H, 2, ERP_W, 2).all(axis=(1, 3))
    # Contributor at target centre; mixed contributor blocks are reported as seams.
    c4 = raw_contrib.reshape(ERP_H, 2, ERP_W, 2)
    lo_contrib = c4[:, 0, :, 0]
    mixed = np.any(c4 != lo_contrib[:, None, :, None], axis=(1, 3))
    return lo_rgb, lo_support, lo_contrib, mixed, raw_support, polar_audit


def load_faces(capture: dict):
    ident = f"{capture['pano_id']}_{capture['build_id']}"
    receipt_path = ACQUISITION / f'{ident}.json'
    raw = receipt_path.read_bytes()
    receipt = json.loads(raw)
    if not receipt.get('complete') or len(receipt['assets']) != 6:
        raise ValueError(f'Incomplete six-face receipt: {ident}')
    assets = sorted(receipt['assets'], key=lambda x: x['face'])
    if [x['face'] for x in assets] != list(range(6)):
        raise ValueError(f'Face index mismatch: {ident}')
    faces = []
    for asset in assets:
        b = Path(asset['path']).read_bytes()
        if len(b) != asset['bytes'] or sha(b) != asset['sha256']:
            raise ValueError(f'Face source mismatch: {ident} face {asset["face"]}')
        with Image.open(io.BytesIO(b)) as image:
            if image.size != (asset['width'], asset['height']):
                raise ValueError(f'Face dimension mismatch: {ident} face {asset["face"]}')
            faces.append(image.convert('RGB'))
    records = sorted(capture['all_camera_calibration_metadata'], key=lambda x: x['face'])
    if [x['face'] for x in records] != list(range(6)):
        raise ValueError(f'Calibration mismatch: {ident}')
    for rec in records:
        if any(rec['lens_projection'][k] != 0 for k in ('k2','k3','k4','cx','lx','ly')):
            raise ValueError(f'Unsupported nonzero lens coefficient: {ident}')
    return faces, [face_metadata(x) for x in records], sha(raw), assets


def known_ray_checks():
    # Independent side-centre equations from raw calibration; no producer map used.
    records = json.loads(CAPTURES.read_bytes())['captures'][0]['all_camera_calibration_metadata']
    out = []
    for r in records[:4]:
        yaw = r['position']['yaw']
        cy = r['lens_projection']['cy']
        lon = (math.pi + yaw - r['lens_projection']['fov_s']/2 + r['lens_projection']['fov_s']/2 - math.pi)
        lat = math.pi/2 - (math.pi/2 - r['lens_projection']['fov_h']/2 - cy + r['lens_projection']['fov_h']/2)
        if abs(lon - yaw) > 1e-12 or abs(lat - cy) > 1e-12:
            raise AssertionError('Independent side-centre equation failed')
        out.append({'face':r['face'],'local_lon_deg':math.degrees(lon),'elevation_deg':math.degrees(lat)})
    return out


def contact_sheet(erp: np.ndarray, views: list[np.ndarray]) -> bytes:
    # Downscaled overview plus all eight faces for seam/zenith/nadir inspection.
    canvas = Image.new('RGB', (1024, 512 + 2*260), (245,245,245))
    canvas.paste(Image.fromarray(erp), (0, 0))
    draw = ImageDraw.Draw(canvas)
    for j, arr in enumerate(views):
        thumb = Image.fromarray(arr).resize((256,256), Image.Resampling.BOX)
        canvas.paste(thumb, ((j%4)*256, 512+(j//4)*260))
        draw.text(((j%4)*256+4, 512+(j//4)*260+4), f'p{0 if j<4 else 45} s{j%4}', fill=(255,0,0))
    buf=io.BytesIO(); canvas.save(buf,format='PNG'); return buf.getvalue()


def process(capture: dict):
    key = capture['key']
    ident = f"{capture['pano_id']}_{capture['build_id']}"
    cdir=OUT/'captures'/ident
    receipt_path=cdir/'geometry_receipt.json'
    if receipt_path.exists():
        prior=json.loads(receipt_path.read_bytes())
        expected_source=ACQUISITION/f'{ident}.json'
        if prior['capture_key'] != key or prior['source_receipt_sha256'] != sha(expected_source.read_bytes()):
            raise RuntimeError(f'Completed capture binding changed: {ident}')
        for label in ('erp','support','contributor','mixed_contributor','contact_sheet'):
            if sha(Path(prior[f'{label}_path']).read_bytes()) != prior[f'{label}_sha256']:
                raise RuntimeError(f'Completed output changed: {ident}/{label}')
        for v in prior['views']:
            if sha(Path(v['path']).read_bytes()) != v['sha256']:
                raise RuntimeError(f'Completed view changed: {ident}/{v["phase_deg"]}/{v["slot"]}')
        prior['geometry_receipt_path']=str(receipt_path)
        return prior
    faces, cameras, receipt_sha, assets = load_faces(capture)
    start=time.monotonic()
    erp, supported, contributor, seam, hi_support, polar_audit = compose(faces,cameras)
    erp_path=cdir/'erp_1024x512.png'
    support_path=cdir/'erp_support.png'
    contrib_path=cdir/'erp_contributor.png'
    seam_path=cdir/'erp_mixed_contributor.png'
    hashes={
        'erp':write_new(erp_path,png_bytes(erp,'RGB')),
        'support':write_new(support_path,png_bytes((supported*255).astype(np.uint8),'L')),
        'contributor':write_new(contrib_path,png_bytes(contributor.astype(np.uint8),'L')),
        'mixed_contributor':write_new(seam_path,png_bytes((seam*255).astype(np.uint8),'L')),
    }
    views=[]; view_arrays=[]
    for phase in (0,45):
        for slot in range(4):
            yaw=phase+90*slot
            image,valid,(_,_,_,lat)=render(erp,supported,SIDE,yaw)
            band=np.abs(np.degrees(lat))<=BAND_DEG+1e-10
            path=cdir/f'p{phase:03d}_f{slot}.png'
            vsha=write_new(path,png_bytes(image,'RGB'))
            views.append({'capture_key':key,'phase_deg':phase,'slot':slot,'yaw_deg':yaw,
                          'path':str(path),'sha256':vsha,'width':SIDE,'height':SIDE,
                          'full_supported_pixels':int(valid.sum()),'full_pixels':SIDE*SIDE,
                          'full_support':bool(valid.all()),'common_band_supported_pixels':int((valid&band).sum()),
                          'common_band_pixels':int(band.sum()),'common_band_support':bool(valid[band].all())})
            view_arrays.append(image)
    sheet_path=cdir/'contact_sheet.png'
    sheet_sha=write_new(sheet_path,contact_sheet(erp,view_arrays))
    counts=np.bincount(contributor.ravel(),minlength=7).tolist()
    geometry={'capture_key':key,'id':ident,'source_receipt_path':str(ACQUISITION/f'{ident}.json'),
              'source_receipt_sha256':receipt_sha,
              'assets':[{'face':a['face'],'path':a['path'],'sha256':a['sha256'],'bytes':a['bytes']} for a in assets],
              'calibration_sha256':sha(json.dumps(capture['all_camera_calibration_metadata'],sort_keys=True,separators=(',',':')).encode()),
              'max_side_abs_pitch_roll_rad':max(abs(getattr(cameras[j].position,k)) for j in range(4) for k in ('pitch','roll')),
              'side_pitch_roll_disposition':'bounded subpixel approximated by zero in installed side-face renderer',
              'polar_support_rule':'float32 projected binary footprint >= 1-1e-6 before uint8 quantization',
              'polar_alpha_audit':polar_audit,
              'erp_path':str(erp_path),'erp_sha256':hashes['erp'],
              'support_path':str(support_path),'support_sha256':hashes['support'],
              'contributor_path':str(contrib_path),'contributor_sha256':hashes['contributor'],
              'mixed_contributor_path':str(seam_path),'mixed_contributor_sha256':hashes['mixed_contributor'],
              'contact_sheet_path':str(sheet_path),'contact_sheet_sha256':sheet_sha,
              'erp_supported_pixels':int(supported.sum()),'erp_pixels':ERP_W*ERP_H,
              'highres_supported_pixels':int(hi_support.sum()),'highres_pixels':HI_W*HI_H,
              'erp_contributor_counts':counts,'erp_mixed_contributor_pixels':int(seam.sum()),
              'views':views,'all_eight_full_support':all(v['full_support'] for v in views),
              'elapsed_seconds':time.monotonic()-start}
    write_new(receipt_path,(json.dumps(geometry,sort_keys=True,indent=2)+'\n').encode())
    geometry['geometry_receipt_path']=str(receipt_path)
    return geometry


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--limit',type=int,default=15)
    args=ap.parse_args()
    if sha(CAPTURES.read_bytes())!='b3fae37ffbe4379f14aa1e3da57bcf504a58275983a8e0e961457d4703370c49':
        raise RuntimeError('Frozen calibration source changed')
    captures=sorted(json.loads(CAPTURES.read_bytes())['captures'],key=lambda x:x['key'])
    if len(captures)!=15 or not (1<=args.limit<=15):
        raise ValueError('Unexpected population/limit')
    OUT.mkdir(parents=True,exist_ok=True)
    checks=known_ray_checks()
    write_new(OUT/'known_ray_checks.json',(json.dumps(checks,sort_keys=True,indent=2)+'\n').encode())
    records=[]
    for i,capture in enumerate(captures[:args.limit],1):
        rec=process(capture); records.append(rec)
        print(json.dumps({'done':i,'key':rec['capture_key'],'full':rec['all_eight_full_support'],
                          'erp_supported':rec['erp_supported_pixels'],'seconds':rec['elapsed_seconds']}),flush=True)
    if args.limit==15:
        manifest={'schema':'step9_apple_six_face_geometry_v1','capture_count':len(records),'view_count':sum(len(r['views']) for r in records),
                  'source_population_path':str(CAPTURES),'source_population_sha256':sha(CAPTURES.read_bytes()),
                  'projector_sha256':'c0b7bd134f924397c2c4b494597be3e95b09da329d04f1366d156ec81254e7af',
                  'perspective_renderer_sha256':'81ed160dfcd4cab165993685220a48f6bd64737132138043b22ef130b0fc3b15',
                  'erp_size':[ERP_W,ERP_H],'composite_size':[HI_W,HI_H],'perspective_size':[SIDE,SIDE],
                  'capture_rows':records,'view_rows':[v for r in records for v in r['views']],
                  'all_full_support_count':sum(r['all_eight_full_support'] for r in records),
                  'interpretation':'Geometry and source support only; seam/photographic review required before features.'}
        write_new(OUT/'manifest.json',(json.dumps(manifest,sort_keys=True,indent=2)+'\n').encode())
        receipt={'schema':'step9_apple_geometry_qualification_receipt_v1',
                 'capture_count':15,'view_count':120,
                 'all_eight_full_support_captures':manifest['all_full_support_count'],
                 'manifest_path':str(OUT/'manifest.json'),
                 'manifest_sha256':sha((OUT/'manifest.json').read_bytes()),
                 'known_ray_checks':'producer algebra sanity only; independent geometry review separate',
                 'status':'geometry_rendered_pending_independent_and_seam_review'}
        write_new(OUT/'receipt.json',(json.dumps(receipt,sort_keys=True,indent=2)+'\n').encode())

if __name__=='__main__':
    main()
