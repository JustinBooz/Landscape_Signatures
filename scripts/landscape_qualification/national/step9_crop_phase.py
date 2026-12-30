#!/usr/bin/env python3
"""Finite Step 9 physical four-face crop-phase fixture (48 exposed Google panoramas).

`prepare` and `analyze` are CPU operations. `run` requires the frozen
attention_pass teacher runtime and an admitted local GPU. No command is an
unattended successor: every invocation stays inside the fixed 12-quartet grid.
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import os
import resource
import shutil
import sys
import time
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import sparse

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / 'scripts/landscape_qualification/national'))
from broadening_b_projection import MANIFEST, render, projection_map
from panorama_geometry import spherical_moments

EVIDENCE = Path('/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/step9_crop_phase_20261230')
OUT = EVIDENCE / 'run'
IMPLEMENTATION = EVIDENCE / 'implementation'
PROTOCOL = EVIDENCE / 'protocol.json'
PHASES = (0.0, 22.5, 45.0)
FACE_YAWS = (0.0, 90.0, 180.0, 270.0)
SOURCE_WH = ((1024, 512), (512, 256))
SIDE = 518
BAND = math.atan(1 / math.sqrt(2))
DECLARED_AREA = 4 * math.pi / math.sqrt(3)
SENSITIVITY_BAND = math.radians(25)
OUTPUT_FORECAST = 8 * 1024**3
RSS_FORECAST_KIB = 24 * 1024**2
MAX_OUTPUT = 32 * 1024**3
MAX_RSS_KIB = 48 * 1024**2
MIN_DISK_FREE = 40 * 1024**3
MIN_MEM_AVAILABLE_KIB = 24 * 1024**2


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def atomic_json(path: Path, obj: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + '\n')
    os.replace(tmp, path)


def source_manifest() -> tuple[dict, list[tuple[dict, list[dict]]], str]:
    if MANIFEST.stat().st_size > 1_048_576:
        raise ValueError('Fixed source manifest exceeds 1 MiB preflight')
    data = MANIFEST.read_bytes()
    manifest = json.loads(data)
    if PROTOCOL.stat().st_size > 1_048_576:
        raise ValueError('Frozen protocol exceeds 1 MiB preflight')
    protocol=json.loads(PROTOCOL.read_text())
    if (protocol['source_manifest']['sha256'] != sha(data)
            or protocol['conditions']['phase_degrees'] != [0,22.5,45]
            or protocol['conditions']['total_primary_views'] != 1152):
        raise ValueError('Frozen protocol/source binding changed')
    quartets = manifest['first_12_quartets_lexical']
    if len(quartets) != 12 or len({q['quartet_id'] for q in quartets}) != 12:
        raise ValueError('Expected twelve distinct exposed quartets')
    by_key = {}
    for item in manifest['items']:
        if item['roll_px'] == 0:
            if item['capture_key'] in by_key:
                raise ValueError('Duplicate unrolled capture key')
            by_key[item['capture_key']] = item
    groups = []
    for q in quartets:
        if len(q['keys']) != 4 or q['matched_width'] not in (1024,1664):
            raise ValueError('Quartet geometry/size changed')
        items = [by_key[k] for k in q['keys']]
        if any(i['quartet_id'] != q['quartet_id'] or i['source_wh'] != [q['matched_width'], q['matched_width']//2]
               or not i['capture_key'].startswith('google:') for i in items):
            raise ValueError('Fixture is not the retained full Google panel')
        groups.append((q, items))
    if len({i['capture_key'] for _, items in groups for i in items}) != 48:
        raise ValueError('Expected 48 distinct unrolled captures')
    if [i['capture_key'] for _,items in groups for i in items] != protocol['capture_order']:
        raise ValueError('Frozen capture order changed')
    return manifest, groups, sha(data)


def set_id(qi: int, width: int, phase: float) -> str:
    return f'q{qi:02d}_w{width}_p{int(round(phase * 10)):03d}'


def fixture_sets(groups):
    for qi, (quartet, items) in enumerate(groups):
        for width, height in SOURCE_WH:
            for phase in PHASES:
                yield qi, quartet, items, width, height, phase, set_id(qi, width, phase)


@lru_cache(maxsize=24)
def ray_grid(n: int, phase: float = 0.0, band: float = BAND) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Renderer's +Y-right rays at actual grid centers, no Equilib offset.

    The continuous bin footprints are integrated over the level-camera band.
    The network's 8x8/33x33 features are summaries of larger receptive fields;
    these rays index them and do not undo pooling or attention context.
    """
    if n < 1 or phase not in PHASES or band not in (BAND, SENSITIVITY_BAND):
        raise ValueError('Unregistered grid/phase')
    centers = 2 * (np.arange(n, dtype=np.float64) + .5) / n - 1
    u, v = np.meshgrid(centers, -centers)
    local_lon = np.arctan(u.ravel())
    lat = np.arctan2(v.ravel(), np.sqrt(1 + u.ravel()**2))
    area = np.empty(n*n, np.float64)
    nodes, weights = np.polynomial.legendre.leggauss(24)
    t = math.tan(band)
    for row in range(n):
        for col in range(n):
            u0, u1 = -1+2*col/n, -1+2*(col+1)/n
            v0, v1 = 1-2*(row+1)/n, 1-2*row/n
            us = (u0+u1)/2 + (u1-u0)*nodes/2
            cap = t*np.sqrt(1+us**2)
            lo, hi = np.maximum(v0, -cap), np.minimum(v1, cap)
            primitive = lambda z: z / ((1+us**2)*np.sqrt(1+us**2+z**2))
            area[row*n+col] = (u1-u0)/2 * np.dot(weights, np.where(hi > lo, primitive(hi)-primitive(lo), 0))
    lon = np.concatenate([local_lon + math.radians(phase + yaw) for yaw in FACE_YAWS])
    return lon, np.tile(lat, 4), np.tile(area, 4)


def output_bytes() -> int:
    return sum(p.stat().st_size for p in OUT.rglob('*') if p.is_file())


def check_resources() -> None:
    if resource.getrusage(resource.RUSAGE_SELF).ru_maxrss > MAX_RSS_KIB:
        raise RuntimeError('48 GiB RSS physical safeguard exceeded')
    if output_bytes() > MAX_OUTPUT:
        raise RuntimeError('32 GiB output physical safeguard exceeded')
    if shutil.disk_usage(OUT).free < MIN_DISK_FREE:
        raise RuntimeError('Evidence disk has less than 40 GiB free')
    for line in Path('/proc/meminfo').read_text().splitlines():
        if line.startswith('MemAvailable:'):
            if int(line.split()[1]) < MIN_MEM_AVAILABLE_KIB:
                raise RuntimeError('Host MemAvailable below 24 GiB reserve')
            break


def prepare() -> None:
    started=time.monotonic()
    _, groups, manifest_sha = source_manifest()
    OUT.mkdir(parents=True, exist_ok=True)
    source_cache = {}
    generated_sets=0
    reused_sets=0
    for qi, quartet, items, width, height, phase, sid in fixture_sets(groups):
        dest = OUT / 'sets' / sid
        receipt = dest / 'input.json'
        if receipt.exists():
            old = json.loads(receipt.read_text())
            if (old.get('manifest_sha256') != manifest_sha or old.get('set_id') != sid
                    or len(old.get('captures', [])) != 4
                    or any(not Path(f['path']).exists() for c in old['captures'] for f in c['faces'])):
                raise RuntimeError(f'Existing set checkpoint differs: {sid}')
            reused_sets+=1
            continue
        dest.mkdir(parents=True, exist_ok=True)
        captures = []
        for ci, item in enumerate(items):
            key = item['capture_key']
            if key not in source_cache:
                src = item['source_file']
                path = Path(src['path'])
                if path.stat().st_size != src['bytes'] or src['bytes'] > 64*1024**2:
                    raise ValueError('Retained source size binding failed')
                with Image.open(path) as im:
                    rgb = np.asarray(im.convert('RGB'), np.uint8).copy()
                source_width,source_height=item['source_wh']
                if rgb.shape != (source_height, source_width, 3) or sha(path.read_bytes()) != src['sha256']:
                    raise ValueError('Retained source pixel/hash binding failed')
                if source_width != 1024:
                    rgb = np.asarray(Image.fromarray(rgb).resize((1024,512),Image.Resampling.BOX),np.uint8)
                source_cache[key] = rgb
            high = source_cache[key]
            rgb = high if width == 1024 else np.asarray(Image.fromarray(high).resize((width, height), Image.Resampling.BOX), np.uint8)
            faces = []
            for slot, base_yaw in enumerate(FACE_YAWS):
                yaw = base_yaw + phase
                pixels, support, _ = render(rgb, np.ones((height, width), bool), SIDE, yaw)
                if not support.all():
                    raise ValueError('Complete retained panorama unexpectedly lacks rendered support')
                path = dest / f'c{ci}_f{slot}.png'
                Image.fromarray(pixels).save(path)
                faces.append({'slot':slot,'yaw_deg':yaw,'path':str(path),'rgb_sha256':sha(pixels.tobytes()),
                              'support_pixels':int(support.sum()),'source_width':width})
            captures.append({'capture_key':key,'source_path':item['source_file']['path'],
                             'source_sha256':item['source_file']['sha256'],
                             'angular_source_rgb_sha256':sha(rgb.tobytes()),'faces':faces})
        atomic_json(receipt, {'schema':'step9_crop_phase_input/1','set_id':sid,
                              'manifest_sha256':manifest_sha,'quartet_id':quartet['quartet_id'],
                              'width_height':[width,height],'phase_deg':phase,
                              'projection':'broadening_b_projection.render, 518-square direct bilinear, +Y right, top up',
                              'source_reduction':'Pillow BOX original to 1024x512 where needed; then BOX 1024x512 to 512x256 for low arm' if width==512 else 'Pillow BOX original to 1024x512 where needed',
                              'captures':captures})
        generated_sets+=1
        check_resources()
    atomic_json(OUT / 'input_index.json', {'schema':'step9_crop_phase_input_index/1',
                                           'manifest_path':str(MANIFEST),'manifest_sha256':manifest_sha,
                                           'sets':len(groups)*len(SOURCE_WH)*len(PHASES),'captures':48,
                                           'face_inputs':len(groups)*len(SOURCE_WH)*len(PHASES)*16,
                                           'phase_degrees':PHASES,'source_wh':SOURCE_WH,
                                           'last_prepare_invocation_elapsed_seconds':time.monotonic()-started,
                                           'generated_sets_this_invocation':generated_sets,
                                           'reused_sets_this_invocation':reused_sets,
                                           'peak_rss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                                           'output_bytes':output_bytes(),
                                           'forecasts':{'output_bytes':OUTPUT_FORECAST,'peak_rss_kib':RSS_FORECAST_KIB},
                                           'physical_safeguards':{'output_bytes':MAX_OUTPUT,'peak_rss_kib':MAX_RSS_KIB,
                                                                  'min_disk_free_bytes':MIN_DISK_FREE,
                                                                  'min_host_mem_available_kib':MIN_MEM_AVAILABLE_KIB}})
    IMPLEMENTATION.mkdir(parents=True,exist_ok=True)
    atomic_json(IMPLEMENTATION/'analytic_controls.json',analytic_controls())


def load_four(capture: dict):
    chws, rows = [], []
    for f in capture['faces']:
        path = Path(f['path'])
        with Image.open(path) as im:
            pixels = np.asarray(im.convert('RGB'), np.uint8)
        if pixels.shape != (SIDE,SIDE,3) or sha(pixels.tobytes()) != f['rgb_sha256']:
            raise ValueError('Rendered face binding changed')
        chws.append(np.ascontiguousarray(pixels.transpose(2,0,1)))
        rows.append({'observation_id':f"crop_phase:{capture['capture_key']}:yaw{f['yaw_deg']:05.1f}:w{f['source_width']}",
                     'pixel_sha256':f['rgb_sha256'],'generation':'qualification_new',
                     'source':'google','fov_source':'archive_manifest',
                     'stored_hfov_deg':90.0,'stored_width':SIDE,'stored_height':SIDE,
                     'metadata_json':'{}','image_type':'perspective_render',
                     'reference_camera_json':None,'reference_pixel_sha256':None})
    return np.stack(chws), rows


def cls_patch_attention(fw: dict, engine, layer: int) -> tuple[np.ndarray,np.ndarray]:
    """Raw and patch-conditional CLS mass, including mask-excluded views."""
    torch = engine.torch
    q,k = fw['qk'][layer]
    logits = (q[:,:,0:1,:].float() @ k.float().transpose(-1,-2))*engine.tower.scale[layer-1]
    probs = torch.softmax(logits,-1)[...,5:]
    raw=probs.mean(1)[:,0].cpu().numpy().astype(np.float32)
    conditional=(probs/probs.sum(-1,keepdim=True).clamp(min=1e-12)).mean(1)[:,0].cpu().numpy().astype(np.float32)
    return raw,conditional


def visual_four(engine, chws: np.ndarray) -> dict[str,np.ndarray]:
    """Frozen tower and dictionaries; all four views regardless of mask admission."""
    from teacher_core import quantize, dequantize, encode_sparse, mask_from_codes, support33
    torch = engine.torch
    fw = engine.tower.forward(torch.from_numpy(chws),check=False)
    P = torch.from_numpy(engine.tower.X.pool_operator()).to(engine.device)
    pooled = engine.tower.X.pool_regions(fw['pt_al'],P).cpu().numpy()
    q,s = quantize(pooled)
    vectors = dequantize(q,s)
    with engine.CP.moge_precision(torch,engine.device):
        national_ids,national_values = encode_sparse(engine.params['national'],vectors,engine.device,batch=4096,mode='national_mask')
    norms = np.linalg.norm(vectors,axis=-1).astype(np.float16)
    masks = mask_from_codes(national_ids,national_values,engine.roles,np.isfinite(norms)&(norms>0))
    raw12,cond12=cls_patch_attention(fw,engine,12)
    raw18,cond18=cls_patch_attention(fw,engine,18)
    return {'regional_dense':vectors.astype(np.float32),
            'national_ids':national_ids,'national_values':national_values,
            'E':masks['E'],'C':masks['C'],'U':masks['U'],'invalid':masks['invalid'],
            'mask_scores':masks['scores'],'eligible':masks['eligible'],
            'support33':support33(masks['E']).astype(np.float32),
            'global_dense':fw['global'].cpu().numpy().astype(np.float16),
            'cls_raw_L12':raw12,'cls_conditional_L12':cond12,
            'cls_raw_L18':raw18,'cls_conditional_L18':cond18}


def compare_array_fields(first: dict, second: dict) -> dict:
    """One prespecified repeat: exact masks/identities, numerical and NaN evidence."""
    if set(first)!=set(second):
        raise ValueError('Repeated field set changed')
    result={}
    for name in first:
        a,b=first[name],second[name]
        if isinstance(a,np.ndarray):
            if not isinstance(b,np.ndarray) or a.shape!=b.shape or a.dtype!=b.dtype:
                raise ValueError(f'Repeated array shape/dtype changed: {name}')
            if a.dtype.kind=='f':
                af,bf=a.astype(np.float64),b.astype(np.float64)
                finite=np.isfinite(af)&np.isfinite(bf)
                result[name]={'finite_pattern_equal':bool(np.array_equal(np.isfinite(af),np.isfinite(bf))),
                              'max_abs_finite':float(np.max(np.abs(af[finite]-bf[finite]))) if finite.any() else None,
                              'exact_equal_nan':bool(np.array_equal(a,b,equal_nan=True))}
            else:
                result[name]={'exact_equal':bool(np.array_equal(a,b))}
    return result


def run(card: int) -> None:
    if not (OUT / 'input_index.json').exists():
        raise RuntimeError('Run CPU prepare first')
    _, groups, manifest_sha = source_manifest()
    index = json.loads((OUT / 'input_index.json').read_text())
    if index['manifest_sha256'] != manifest_sha:
        raise ValueError('Prepared fixture manifest changed')
    teacher = REPO / 'scripts/biel_visual_graph'
    sys.path.insert(0,str(teacher))
    import teacher_local as TL
    from teacher_worker import assets_root, write_result
    from graph_from_saved_measurements import graph_from_saved_measurements
    lock, admission = TL.admit(card)
    engine = None
    started = time.monotonic()
    try:
        os.environ['CUDA_VISIBLE_DEVICES'] = admission['uuid']
        import torch
        torch.set_num_threads(4)
        assets, receipt, cache = assets_root()
        engine = TL.load_assets(assets,device='cuda:0',cpu_workers=4,
                                cache_root=cache,assets_receipt=receipt,admission=admission)
        for qi, quartet, items, width, height, phase, sid in fixture_sets(groups):
            dest = OUT / 'sets' / sid
            inp = json.loads((dest/'input.json').read_text())
            if inp['manifest_sha256'] != manifest_sha or inp['quartet_id'] != quartet['quartet_id']:
                raise ValueError('Set input binding changed')
            for ci,capture in enumerate(inp['captures']):
                row_dir = dest / f'c{ci}'
                done = row_dir / 'receipt.json'
                if done.exists():
                    saved = json.loads(done.read_text())
                    if saved.get('status') != 'complete' or saved.get('input_sha256') != sha((dest/'input.json').read_bytes()):
                        raise ValueError('Existing capture checkpoint differs')
                    continue
                row_dir.mkdir(exist_ok=True)
                chws,rows = load_four(capture)
                t0=time.monotonic()
                visual = visual_four(engine,chws)
                tmp=row_dir/'visual.tmp.npz'
                np.savez_compressed(tmp,**visual)
                os.replace(tmp,row_dir/'visual.npz')
                torch.cuda.synchronize()
                full = engine.batch(chws,rows,check_hooks=False)
                if len(full)!=4:
                    raise ValueError('Frozen full teacher did not return four faces')
                statuses=[]; graphs=[]; graph_records=[]; mask_agreement=[]
                for slot,result in enumerate(full):
                    if (result['observation_id'] != rows[slot]['observation_id'] or
                            result['pixel_sha256'] != rows[slot]['pixel_sha256'] or
                            result['status'] not in ('measured','mask_excluded')):
                        raise ValueError('Frozen teacher identity/status differs')
                    for name in ('E','C','U','invalid'):
                        if not np.array_equal(result[name],visual[name][slot]):
                            raise ValueError(f'Visual/full mask disagreement in {name}')
                    mask_agreement.append(True)
                    face_dir=row_dir/f'f{slot}'
                    write_result(face_dir,result,{'input_face':capture['faces'][slot],
                                                  'card':admission,'set_id':sid})
                    if result['status']=='measured':
                        g=graph_from_saved_measurements(result,result)
                    else:
                        g={'graph_status':'unavailable: saved teacher status mask_excluded',
                           'observation_id':result['observation_id']}
                    atomic_json(face_dir/'graph.json',g)
                    statuses.append(result['status']);graphs.append(g['graph_status']);graph_records.append(g)
                if qi==0 and width==1024 and phase==0 and ci==0:
                    repeat_visual=visual_four(engine,chws)
                    tmp=row_dir/'repeat_visual.tmp.npz'
                    np.savez_compressed(tmp,**repeat_visual)
                    os.replace(tmp,row_dir/'repeat_visual.npz')
                    repeat_full=engine.batch(chws,rows,check_hooks=False)
                    if len(repeat_full)!=4:
                        raise ValueError('Prespecified repeat returned wrong face count')
                    visual_comparison=compare_array_fields(visual,repeat_visual)
                    full_comparisons=[]
                    for slot,(a,b) in enumerate(zip(full,repeat_full)):
                        if (a['observation_id']!=b['observation_id'] or a['pixel_sha256']!=b['pixel_sha256']
                                or a['status']!=b['status']):
                            raise ValueError('Prespecified repeat identity/status changed')
                        write_result(row_dir/'repeat_full'/f'f{slot}',b,
                                     {'input_face':capture['faces'][slot],'repeat':True,'set_id':sid})
                        full_comparisons.append(compare_array_fields(a,b))
                    if not all(visual_comparison[name]['exact_equal'] for name in ('E','C','U','invalid','eligible')):
                        raise ValueError('Prespecified repeat visual masks differ')
                    if not all(c[name]['exact_equal'] for c in full_comparisons for name in ('E','C','U','invalid')):
                        raise ValueError('Prespecified repeat full masks differ')
                    atomic_json(row_dir/'repeat_receipt.json',{
                        'schema':'step9_crop_phase_fixed_repeat/1',
                        'selection':'first quartet, native angular resolution, phase0, first capture; fixed before outcomes',
                        'face_statuses':statuses,'visual_fields':visual_comparison,
                        'full_fields_by_face':full_comparisons})
                if all(s=='measured' for s in statuses):
                    ring_faces=[]
                    for slot,g in enumerate(graph_records):
                        graph=g['graph']
                        relations=graph['part_relations']['items']
                        ring_faces.append({'slot':slot,'counts':graph['counts'],
                                           'edge_count':len(graph['edges']['items']),
                                           'relations_total':len(relations),
                                           'relative_depth_observed':sum(r['relative_depth'] is not None for r in relations),
                                           'occlusion_observed':sum(r['occlusion'] is not None for r in relations)})
                    ring={'status':'complete_four_view_ring','faces':ring_faces,
                          'cross_face_relations':'unmeasured',
                          'scope':'within-face support counts only; no ring configuration distance or stitched relation'}
                else:
                    ring={'status':'producer_limited_incomplete_ring','face_statuses':statuses,
                          'cross_face_relations':'unmeasured',
                          'scope':'within-face support only; no ring configuration distance or stitched relation'}
                atomic_json(row_dir/'ring.json',ring)
                atomic_json(done,{'schema':'step9_crop_phase_capture/1','status':'complete',
                                  'input_sha256':sha((dest/'input.json').read_bytes()),
                                  'capture_key':capture['capture_key'],'set_id':sid,
                                  'statuses':statuses,'graph_statuses':graphs,
                                  'ring_status':ring['status'],
                                  'visual_full_masks_equal':all(mask_agreement),
                                  'elapsed_seconds':time.monotonic()-t0,
                                  'peak_rss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                                  'peak_cuda_allocated_bytes':int(torch.cuda.max_memory_allocated())})
                check_resources()
        atomic_json(OUT/'run_receipt.json',{'schema':'step9_crop_phase_run/1','status':'complete',
                                           'manifest_sha256':manifest_sha,
                                           'set_count':len(groups)*len(SOURCE_WH)*len(PHASES),
                                           'capture_sets':len(groups)*len(SOURCE_WH)*len(PHASES)*4,
                                           'face_inputs':len(groups)*len(SOURCE_WH)*len(PHASES)*16,
                                           'card':admission,'elapsed_seconds':time.monotonic()-started,
                                           'peak_rss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                                           'output_bytes':output_bytes(),
                                           'forecasts':{'output_bytes':OUTPUT_FORECAST,'peak_rss_kib':RSS_FORECAST_KIB},
                                           'physical_safeguards':{'output_bytes':MAX_OUTPUT,'peak_rss_kib':MAX_RSS_KIB,
                                                                  'min_disk_free_bytes':MIN_DISK_FREE,
                                                                  'min_host_mem_available_kib':MIN_MEM_AVAILABLE_KIB}})
    finally:
        if engine is not None:engine.close()
        lock.close()


def band_area(band: float) -> float:
    return 4*math.pi*math.sin(band)


def dense_moments(field: np.ndarray, mask: np.ndarray, n: int, phase: float,
                  band: float = BAND) -> np.ndarray:
    lon,lat,area=ray_grid(n,phase,band)
    return spherical_moments(lon,lat,area,field,max_elevation_order=2,
                             max_azimuth_order=2,observed=mask,
                             declared_area=band_area(band)).values


def sparse_moments(ids: np.ndarray, values: np.ndarray, mask: np.ndarray, phase: float,
                   channels: int = 32768, band: float = BAND) -> np.ndarray:
    lon,lat,area=ray_grid(8,phase,band)
    ids=np.asarray(ids).reshape(256,-1)
    values=np.asarray(values).reshape(256,-1)
    if ids.shape != values.shape or np.any((ids<0)&(values>0)):
        raise ValueError('Sparse input identity/shape invalid')
    cap=ids.shape[1]
    field=sparse.csr_matrix((values.ravel().astype(np.float64),np.maximum(ids,0).ravel(),
                             np.arange(257)*cap),shape=(256,channels))
    observed_area=float(area[mask].sum())
    if observed_area<=0:raise ValueError('No sparse observed area')
    z=np.sin(lat[mask]); xy=np.cos(lat[mask])*np.exp(-1j*lon[mask])
    selected=field[mask]
    out=np.zeros((channels,3,3),np.complex128)
    for ell in range(3):
        p=np.polynomial.legendre.Legendre.basis(ell)(z)
        for m in range(3):
            out[:,ell,m]=np.asarray(selected.T @ (area[mask]*p*xy**m/observed_area)).ravel()
    return out


def gram_distances(a: np.ndarray,b: np.ndarray) -> dict:
    if a.shape != b.shape:raise ValueError('Moment shapes differ')
    z1a,z1b=a[:,:,1].ravel(),b[:,:,1].ravel()
    z2a,z2b=a[:,:,2].ravel(),b[:,:,2].ravel()
    def k2(x,y):return abs(np.vdot(x[:,:,1].ravel(),y[:,:,1].ravel()))**2+abs(np.vdot(x[:,:,2].ravel(),y[:,:,2].ravel()))**2
    def k3(x,y):
        c1=np.vdot(x[:,:,1].ravel(),y[:,:,1].ravel())
        c2=np.vdot(x[:,:,2].ravel(),y[:,:,2].ravel())
        return float(np.real(c1*c1*np.conj(c2)))
    out={}
    for name,k in [('K2',k2),('K3',k3)]:
        aa,bb,ab=float(k(a,a)),float(k(b,b)),float(k(a,b))
        d=aa+bb-2*ab
        tol=1e-10*max(1,abs(aa),abs(bb),abs(ab))
        if d < -tol:raise ValueError(f'{name} induced squared distance is negative')
        out[name]={'distance_squared':max(0.0,d),'self_a':aa,'self_b':bb,'cross':ab,
                   'unit_feature_distance_squared':(max(0.0,2-2*ab/math.sqrt(aa*bb)) if aa>0 and bb>0 else None)}
    return out


def separate_blocks(a: np.ndarray,b: np.ndarray) -> dict:
    def unit_distance(x: np.ndarray,y: np.ndarray) -> float | None:
        # Scale before taking norms so tiny, nonzero support moments remain defined.
        sx,sy=float(np.max(np.abs(x))),float(np.max(np.abs(y)))
        if sx==0 or sy==0:return None
        ux=(x/sx)/np.linalg.norm(x/sx)
        uy=(y/sy)/np.linalg.norm(y/sy)
        delta=ux-uy
        return float(np.vdot(delta,delta).real)
    return {'content_l0_m0_squared':float(np.vdot(a[:,0,0]-b[:,0,0],a[:,0,0]-b[:,0,0]).real),
            'vertical_l1_m0_squared':float(np.vdot(a[:,1,0]-b[:,1,0],a[:,1,0]-b[:,1,0]).real),
            'vertical_l2_m0_squared':float(np.vdot(a[:,2,0]-b[:,2,0],a[:,2,0]-b[:,2,0]).real),
            'norms':{'content':[float(np.linalg.norm(a[:,0,0])),float(np.linalg.norm(b[:,0,0]))],
                     'vertical_l1':[float(np.linalg.norm(a[:,1,0])),float(np.linalg.norm(b[:,1,0]))],
                     'vertical_l2':[float(np.linalg.norm(a[:,2,0])),float(np.linalg.norm(b[:,2,0]))]},
            'unit_features':{'content':unit_distance(a[:,0,0],b[:,0,0]),
                             'vertical_l1':unit_distance(a[:,1,0],b[:,1,0]),
                             'vertical_l2':unit_distance(a[:,2,0],b[:,2,0])},
            'configuration':gram_distances(a,b)}


def analytic_controls() -> dict:
    """Point-sample/quadrature diagnostics only, never an encoder-error floor."""
    result={'schema':'step9_crop_phase_analytic_controls/1','fields':{},
            'interpretation':'Diagnostic discretization responses; do not subtract from learned-feature distances.'}
    for n in (8,33):
        for name,band in (('primary',BAND),('inner25',SENSITIVITY_BAND)):
            samples={}
            for phase in PHASES:
                lon,lat,area=ray_grid(n,phase,band)
                smooth=np.sin(lat)+0.4*np.cos(lon)*np.cos(lat)
                sharp=((np.cos(lon)>0.3)&(lat>-.1)).astype(np.float64)
                samples[phase]={field:dense_moments(values[:,None],np.ones(len(lon),bool),n,phase,band)
                                for field,values in (('smooth',smooth),('sharp',sharp))}
            result['fields'][f'n{n}_{name}']={
                field:{f'{a:g}_{b:g}':separate_blocks(samples[a][field],samples[b][field])
                       for a,b in itertools.combinations(PHASES,2)}
                for field in ('smooth','sharp')}
    return result


def analyze() -> None:
    """Saved-array summary only. Retains per-capture and reference terms; no global score."""
    _,groups,manifest_sha=source_manifest()
    if not (OUT/'run_receipt.json').exists():raise RuntimeError('No complete model run receipt')
    if json.loads((OUT/'run_receipt.json').read_text())['manifest_sha256'] != manifest_sha:
        raise ValueError('Run/input identity differs')
    summaries={}
    for qi,quartet,items,width,height,phase,sid in fixture_sets(groups):
        dest=OUT/'sets'/sid
        inp=json.loads((dest/'input.json').read_text())
        for ci,capture in enumerate(inp['captures']):
            row_dir=dest/f'c{ci}'
            if not (row_dir/'receipt.json').exists():raise RuntimeError(f'Missing capture receipt {sid} c{ci}')
            with np.load(row_dir/'visual.npz',allow_pickle=False) as z:
                v={name:z[name] for name in z.files}
            mask=v['E'].reshape(256)
            all_cells=np.ones(256,bool)
            supports=v['support33'].reshape(4*1089)>=.5
            readouts={}
            moment_arrays={}
            for label,band in (('primary',BAND),('inner25',SENSITIVITY_BAND)):
                variants={}
                support_moment=dense_moments(supports.astype(np.float64)[:,None],
                                             np.ones(4*1089,bool),33,phase,band)
                moment_arrays[f'{label}_support_indicator']=support_moment
                for mask_name,regional_mask,patch_mask in (
                        ('exterior',mask,supports),
                        ('unmasked_geometry',all_cells,np.ones(4*1089,bool))):
                    regional_area=float(ray_grid(8,phase,band)[2][regional_mask].sum())
                    patch_area=float(ray_grid(33,phase,band)[2][patch_mask].sum())
                    if regional_area > 0:
                        dense=dense_moments(v['regional_dense'].reshape(256,1024),regional_mask,8,phase,band)
                        national=sparse_moments(v['national_ids'],v['national_values'],regional_mask,phase,band=band)
                    else:
                        dense=national=None
                    attention={}
                    for layer in (12,18):
                        attention[str(layer)]={}
                        for form in ('raw','conditional'):
                            field=v[f'cls_{form}_L{layer}'].reshape(4*1089,1)
                            moment=(dense_moments(field,patch_mask,33,phase,band)
                                    if patch_area>0 else None)
                            attention[str(layer)][form]=moment
                            if moment is not None:
                                moment_arrays[f'{label}_{mask_name}_cls_{form}_L{layer}']=moment
                    variants[mask_name]={'dense':dense,'national_sparse':national,'attention':attention,
                                         'observed_regional_area':regional_area,
                                         'observed_attention_area':patch_area,
                                         'declared_band_area':band_area(band)}
                    if dense is not None:moment_arrays[f'{label}_{mask_name}_dense']=dense
                    if national is not None:moment_arrays[f'{label}_{mask_name}_national_sparse']=national
                readouts[label]={'variants':variants,'support_indicator':support_moment}
            moments_path=row_dir/'moments.npz'
            if not moments_path.exists():
                tmp=row_dir/'moments.tmp.npz'
                np.savez_compressed(tmp,**moment_arrays)
                os.replace(tmp,moments_path)
            key=(qi,width,phase,ci)
            summaries[key]={'capture_key':capture['capture_key'],'readouts':readouts,
                            'global_vitl':v['global_dense'].astype(np.float64).mean(0),
                            'E_cells':int(mask.sum()),
                            'support33_patches':int(supports.sum()),
                            'cls_mass_on_support':{str(layer):{
                                form:float(v[f'cls_{form}_L{layer}'].reshape(-1)[supports].sum())
                                for form in ('raw','conditional')} for layer in (12,18)},
                            'status':json.loads((row_dir/'receipt.json').read_text())['statuses']}
    def compare(x,y):
        blocks={}
        for band_name in ('primary','inner25'):
            blocks[band_name]={}
            for mask_name in ('exterior','unmasked_geometry'):
                a=x['readouts'][band_name]['variants'][mask_name]
                b=y['readouts'][band_name]['variants'][mask_name]
                blocks[band_name][mask_name]={
                    'regional_dense':(separate_blocks(a['dense'],b['dense']) if a['dense'] is not None and b['dense'] is not None else None),
                    'national_sparse_all_channels':(separate_blocks(a['national_sparse'],b['national_sparse']) if a['national_sparse'] is not None and b['national_sparse'] is not None else None),
                    'cls_attention_by_layer':{layer:{form:(separate_blocks(a['attention'][layer][form],b['attention'][layer][form])
                                                          if a['attention'][layer][form] is not None and b['attention'][layer][form] is not None else None)
                                                     for form in ('raw','conditional')}
                                              for layer in ('12','18')},
                    'area':{'observed_regional':[a['observed_regional_area'],b['observed_regional_area']],
                            'observed_attention':[a['observed_attention_area'],b['observed_attention_area']],
                            'declared':a['declared_band_area']},
                }
            blocks[band_name]['support_indicator']=separate_blocks(
                x['readouts'][band_name]['support_indicator'],
                y['readouts'][band_name]['support_indicator'])
        blocks['four_face_global_vitl_secondary_squared']=float(np.sum((x['global_vitl']-y['global_vitl'])**2))
        return {'blocks':blocks,
                'support':{'E_cells':[x['E_cells'],y['E_cells']],
                           'support33_patches':[x['support33_patches'],y['support33_patches']],
                           'cls_mass_on_support':[x['cls_mass_on_support'],y['cls_mass_on_support']],
                           'face_statuses':[x['status'],y['status']]}}
    rows=[]
    for qi,(_,items) in enumerate(groups):
        for width,_ in SOURCE_WH:
            for pa in PHASES:
                for pb in PHASES:
                    # All nine cross-phase combinations; fixed same-month roles.
                    for a,b in ((0,2),(1,3)):
                        x,y=summaries[qi,width,pa,a],summaries[qi,width,pb,b]
                        terms=compare(x,y)
                        rows.append({'kind':'between_place_cross_phase_reference','quartet':qi,'width':width,
                                     'phase_a':pa,'phase_b':pb,'capture_a':a,'capture_b':b,**terms})
            for pa,pb in ((0.0,22.5),(0.0,45.0),(22.5,45.0)):
                for ci in range(4):
                    x,y=summaries[qi,width,pa,ci],summaries[qi,width,pb,ci]
                    terms=compare(x,y)
                    rows.append({'kind':'same_image_physical_phase','quartet':qi,'width':width,
                                 'phase_a':pa,'phase_b':pb,'capture_a':ci,'capture_b':ci,**terms})
        for phase in PHASES:
            for ci in range(4):
                x,y=summaries[qi,1024,phase,ci],summaries[qi,512,phase,ci]
                rows.append({'kind':'same_image_resolution','quartet':qi,'width_a':1024,'width_b':512,
                             'phase_a':phase,'phase_b':phase,'capture_a':ci,'capture_b':ci,
                             **compare(x,y)})
    atomic_json(OUT/'analysis.json',{'schema':'step9_crop_phase_analysis/1',
                                     'scope':'exposed development panel; no inference or aggregate family score',
                                     'rows':rows,'row_count':len(rows)})


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('operation',choices=('prepare','run','analyze'))
    p.add_argument('--card',type=int,default=1)
    a=p.parse_args()
    {'prepare':prepare,'run':lambda:run(a.card),'analyze':analyze}[a.operation]()


if __name__=='__main__':main()
