#!/usr/bin/env python3
"""Frozen Step 9 native 7B saved-face extraction. plan -> run; receipt per face.

This is an encoder replication on existing perspective PNGs, not a new
representation family. It makes no geographic contrasts or spherical moments.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import resource
import shutil
import sys
import time
import traceback
from pathlib import Path

import numpy as np
from PIL import Image

REPO = Path('/home/jubooz/landscape_signatures')
OLD = Path('/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/step9_repeat_validation_20261230')
OUT = Path('/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/step9_native7b_replication_20261230/extraction')
CANARY = Path('/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/step9_transfer_readiness_20261230/encoder_canary')
MANIFEST = OLD/'images/eligibility_manifest.json'
OLD_PLAN = OLD/'measurement/plan.json'
LOADER_DIR = REPO/'v2_data/geographic_predictor_improvement_20261021/tool_preview/modal_serving_source_20261022'
WEIGHT = REPO/'models/weights/dinov3_vit7b16_pretrain_lvd1689m-a955f4ea.pth'
EXTRACTOR = Path(__file__).resolve()
POOL_SOURCE = REPO/'scripts/archive_ingestion/extract_vitl_patch_stream.py'
EXPECTED_MANIFEST = '483560a359e595ec3133e9b59ef60de923b20ae6749eba6703e71627c3a4e98c'
UUID = 'GPU-61309012-c7a0-80d7-a6cf-9e2fdc232bef'
MIN_FREE = 40*1024**3
MIN_MEM_AVAILABLE = 24*1024**3
MAX_RSS = 48*1024**3
MAX_VRAM = 18*1024**3


def sha_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open('rb') as f:
        for chunk in iter(lambda: f.read(16*1024**2), b''):
            h.update(chunk)
    return h.hexdigest()


def atomic_json(p: Path, obj: dict) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix+'.tmp')
    tmp.write_text(json.dumps(obj, sort_keys=True, indent=2)+'\n')
    os.replace(tmp, p)


def source_hashes() -> dict:
    paths = [EXTRACTOR, POOL_SOURCE, LOADER_DIR/'native7b_query.py',
             LOADER_DIR/'gpu_admission.py', REPO/'tools/dinov3/dinov3/hub/backbones.py',
             REPO/'tools/dinov3/dinov3/models/vision_transformer.py']
    return {str(p): sha_file(p) for p in paths}


def area_weights_1d(g: int = 33, lout: int = 8) -> np.ndarray:
    # Exact old X.area_weights_1d operator, copied to keep this adapter isolated.
    w = np.zeros((lout, g), np.float64)
    for i in range(lout):
        a0, a1 = i/lout, (i+1)/lout
        for j in range(g):
            b0, b1 = j/g, (j+1)/g
            ov = min(a1, b1)-max(a0, b0)
            if ov > 0: w[i,j] = ov
    w /= w.sum(1, keepdims=True)
    return w


def pool_operator() -> np.ndarray:
    return np.kron(area_weights_1d(), area_weights_1d()).astype(np.float32)


def pressure() -> dict:
    avail = next(int(s.split()[1])*1024 for s in Path('/proc/meminfo').read_text().splitlines()
                 if s.startswith('MemAvailable:'))
    free = shutil.disk_usage(OUT).free
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024
    if avail < MIN_MEM_AVAILABLE or free < MIN_FREE or peak > MAX_RSS:
        raise RuntimeError(f'physical headroom guard: avail={avail} disk_free={free} peak_rss={peak}')
    return {'mem_available_bytes': avail, 'disk_free_bytes': free, 'peak_rss_bytes': peak}


def enumerate_frozen_faces() -> list[dict]:
    if sha_file(MANIFEST) != EXPECTED_MANIFEST:
        raise RuntimeError('frozen manifest SHA mismatch')
    m = json.loads(MANIFEST.read_bytes())
    op = json.loads(OLD_PLAN.read_bytes())
    if (op['manifest_sha256'] != EXPECTED_MANIFEST or
            op['accepted_capture_count'] != 414 or op['face_count'] != 3312):
        raise RuntimeError('frozen repeat population mismatch')
    captures = sorted((r for r in m['captures'] if r['eligibility']['status']=='accepted'),
                      key=lambda r:r['key'])
    if len(captures) != 414: raise RuntimeError('accepted capture count mismatch')
    rows = []
    for capture in captures:
        key = capture['key']
        keysha = sha_bytes(key.encode())
        if capture['needed_widths'] != [1024]: raise RuntimeError(f'width tier changed: {key}')
        for phase in (0,45):
            unit = OLD/'measurement/units'/keysha/'w1024'/f'p{phase:03d}'
            ip, rp = unit/'input.json', unit/'receipt.json'
            ib = ip.read_bytes(); inp = json.loads(ib); rec = json.loads(rp.read_bytes())
            if (inp['capture_key'] != key or inp['phase_deg'] != phase or
                    rec['capture_key'] != key or rec['input_sha256'] != sha_bytes(ib) or
                    rec['status'] != 'complete' or len(inp['faces']) != 4):
                raise RuntimeError(f'old unit binding mismatch: {unit}')
            for slot, face in enumerate(inp['faces']):
                p = unit/f'f{slot}.png'
                if (face['slot'] != slot or face['path'] != str(p) or
                        not p.is_file() or p.stat().st_size <= 0):
                    raise RuntimeError(f'face binding mismatch: {p}')
                rows.append({'capture_key':key, 'key_sha256':keysha, 'phase_deg':phase,
                             'slot':slot, 'path':str(p), 'bytes_stat':p.stat().st_size,
                             'rgb_sha256':face['rgb_sha256'], 'old_input_sha256':sha_bytes(ib),
                             'old_receipt_sha256':sha_file(rp)})
    if len(rows) != 3312 or len({r['path'] for r in rows}) != 3312:
        raise RuntimeError('face population identity mismatch')
    return rows


def plan() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for p in (OUT/'interface.json', OUT/'manifest.json'):
        if p.exists(): raise RuntimeError(f'refuse overwrite of frozen plan: {p}')
    pressure()
    rows = enumerate_frozen_faces()
    canary = json.loads((CANARY/'receipt.json').read_bytes())
    if (canary['status'] != 'passed' or canary['source']['face_path'] != rows[0]['path'] or
            canary['source']['face_rgb_sha256'] != rows[0]['rgb_sha256'] or
            sha_file(CANARY/'patch_tokens.pt') != canary['output']['sha256']):
        raise RuntimeError('canary identity mismatch')
    if WEIGHT.stat().st_size != 26864407683: raise RuntimeError('checkpoint size mismatch')
    hashes = source_hashes()
    for k in ('native7b_query.py','vision_transformer.py','backbones.py'):
        oldsha = canary['model'][{'native7b_query.py':'loader_sha256',
                                   'vision_transformer.py':'vision_transformer_sha256',
                                   'backbones.py':'backbones_sha256'}[k]]
        current = next(v for p,v in hashes.items() if p.endswith('/'+k))
        if oldsha != current: raise RuntimeError(f'canary model source changed: {k}')
    # One full weight hash binds all later resumed segments; no copy of the checkpoint.
    weight_sha = sha_file(WEIGHT)
    p = pool_operator()
    if p.shape != (64,1089) or not np.allclose(p.sum(1),1,atol=1e-7):
        raise RuntimeError('pool operator invalid')
    from importlib.util import spec_from_file_location, module_from_spec
    spec=spec_from_file_location('old_patch_stream_pool',POOL_SOURCE)
    mod=module_from_spec(spec); spec.loader.exec_module(mod)
    if not np.array_equal(p, mod.pool_operator(33,8)):
        raise RuntimeError('pool operator differs from old X.pool_operator')
    operator_sha=sha_bytes(p.tobytes())
    rows_path=OUT/'manifest.json'
    atomic_json(rows_path,{'schema':'step9_native7b_face_index/1','rows':rows})
    interface={'schema':'step9_native7b_extraction_interface/1','status':'planned_unrun',
       'population':{'capture_count':414,'face_count':3312,'width':1024,'phases':[0,45],
                     'slots':[0,1,2,3],'old_manifest_sha256':EXPECTED_MANIFEST,
                     'old_plan_sha256':sha_file(OLD_PLAN),'rows_sha256':sha_file(rows_path)},
       'model':{'weight_path':str(WEIGHT),'weight_size_bytes':WEIGHT.stat().st_size,
                'weight_stat':{'device':WEIGHT.stat().st_dev,'inode':WEIGHT.stat().st_ino,
                               'mtime_ns':WEIGHT.stat().st_mtime_ns},
                'weight_sha256':weight_sha,'source_sha256':hashes,'gpu_uuid':UUID,
                'model_dtype':'bfloat16','batch_size':1},
       'preprocess':{'input':'saved 518x518 RGB perspective PNG','to_dtype':'float32 scaled',
         'resize':'torchvision v2 bicubic antialias 528x528','mean':[.485,.456,.406],
         'std':[.229,.224,.225],'forward_input_dtype':'bfloat16'},
       'native':{'field':'forward_features.x_norm_patchtokens','shape':[1,1089,4096],
         'grid':[33,33],'prefix_removed':5,'saved_dtype':'torch.bfloat16',
         'checkpoint':'face/patch_tokens.pt; exact native bf16, no precision reduction'},
       'ancillary_cls':{'field':'forward_features.x_norm_clstoken','shape':[1,4096],
          'saved_dtype':'torch.bfloat16','checkpoint':'face/cls_token.pt',
          'role':'retained native token only; no CLS analysis in this extraction'},
       'regional':{'shape':[64,4096],'dtype':'float32',
         'operator':'row-major kron of old fractional 33-to-8 area weights on perspective view',
         'operator_sha256':operator_sha,'compute':'float32 GPU matrix multiply P @ native patches.float()',
         'checkpoint':'face/regional.npy; unquantized, no per-cell L2 normalization',
         'matmul_precision':'torch.set_float32_matmul_precision(highest); torch.backends.cuda.matmul.allow_tf32=False',
         'difference_from_old':'old ViT-L storage int8 max-abs quantize/dequantize per region; this output retains float32 precision and must not be compared across encoders by raw scale'},
       'old_field_lineage':{'head_output_source':'graph_pipeline/attention_lane/corpus_pass.py:1360-1366',
          'old_visual_pool_source':'scripts/landscape_qualification/national/step9_crop_phase.py:269-279',
          'old_pool_operator_source':'scripts/archive_ingestion/extract_vitl_patch_stream.py:91-115',
          'meaning':'old pt_al is the DINO.txt head-aligned ViT-L patch output; native 7B x_norm_patchtokens is final-normalized backbone output. Encoder, head, and stored precision differ jointly; no mapping or new head is fitted'},
       'canary':{'receipt_path':str(CANARY/'receipt.json'),
          'receipt_sha256':sha_file(CANARY/'receipt.json'),
          'patch_sha256':canary['output']['sha256'],
          'reuse':'first saved face symlinked to unchanged canary patch tensor; weight path/size and model source bindings match, while newly computed full checkpoint SHA binds this run'},
       'runtime':{'host_mem_reserve_bytes':MIN_MEM_AVAILABLE,'disk_free_reserve_bytes':MIN_FREE,
                  'peak_rss_guard_bytes':MAX_RSS,'peak_vram_guard_bytes':MAX_VRAM,
                  'admission':'gpu_admission.admit 5090 before torch CUDA; shared _gated_run.sh externally',
                  'checkpoint':'one receipt per face last; complete outputs verified before skip; no overwrite',
                  'canary_replay':'at end of every run/resume, same saved first face is re-forwarded and bf16 patches compared exactly with canary tensor'},
       'scope':'encoder dense extraction only; no 8x8 spherical moments, K2, geographic contrast or second encoder'}
    atomic_json(OUT/'interface.json',interface)
    print(json.dumps({'status':'planned','face_count':len(rows),'weight_sha256':weight_sha,
                      'rows_bytes':rows_path.stat().st_size}))


def check_done(dest: Path, row: dict, interface_sha: str) -> bool:
    receipt = dest/'receipt.json'
    if not receipt.exists():
        if any((dest/x).exists() for x in ('patch_tokens.pt','regional.npy','cls_token.pt')):
            raise RuntimeError(f'partial face output requires diagnosed cleanup: {dest}')
        return False
    rec = json.loads(receipt.read_bytes())
    if (rec.get('status') != 'complete' or rec.get('interface_sha256') != interface_sha or
            rec.get('source',{}).get('rgb_sha256') != row['rgb_sha256']):
        raise RuntimeError(f'completed face binding changed: {dest}')
    for name,field in [('patch_tokens.pt','patch_sha256'),('regional.npy','regional_sha256'),
                       ('cls_token.pt','cls_sha256')]:
        if sha_file(dest/name) != rec[field]: raise RuntimeError(f'completed hash mismatch: {dest/name}')
    return True


def run() -> None:
    interface_path=OUT/'interface.json'; rows_path=OUT/'manifest.json'
    if (OUT/'run_receipt.json').exists():
        raise RuntimeError('completed run receipt exists; refuse duplicate extraction')
    interface=json.loads(interface_path.read_bytes()); interface_sha=sha_file(interface_path)
    if interface['schema']!='step9_native7b_extraction_interface/1' or sha_file(rows_path)!=interface['population']['rows_sha256']:
        raise RuntimeError('frozen interface/index mismatch')
    st=WEIGHT.stat()
    stat_binding={'device':st.st_dev,'inode':st.st_ino,'mtime_ns':st.st_mtime_ns}
    if (source_hashes()!=interface['model']['source_sha256'] or
            st.st_size!=interface['model']['weight_size_bytes'] or
            stat_binding!=interface['model']['weight_stat']):
        raise RuntimeError('source/model file binding changed since planning; checkpoint SHA was recorded once at plan')
    rows=json.loads(rows_path.read_bytes())['rows']
    if len(rows)!=3312 or sha_file(MANIFEST)!=EXPECTED_MANIFEST: raise RuntimeError('frozen population changed')
    if os.environ.get('CUDA_VISIBLE_DEVICES') not in (None,'',UUID): raise RuntimeError('foreign visible GPU')
    pressure()
    sys.path.insert(0,str(LOADER_DIR))
    import gpu_admission
    admission_fh, admission_rec = gpu_admission.admit('step9 native 7B fixed 414 saved-face extraction', card='5090')
    import torch
    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32=False
    from torchvision.transforms import v2 as T
    import native7b_query
    gpu_admission.verify_torch_device('5090')
    model,load_info=native7b_query.load(threads=4,device='cuda')
    P=torch.from_numpy(pool_operator()).to('cuda')
    pre=T.Compose([T.ToImage(),T.ToDtype(torch.float32,scale=True),
       T.Resize((528,528),interpolation=T.InterpolationMode.BICUBIC,antialias=True),
       T.Normalize(mean=[.485,.456,.406],std=[.229,.224,.225])])
    torch.cuda.reset_peak_memory_stats()
    start=time.monotonic(); n_new=0; n_skip=0; image_bytes=0; out_bytes=0
    for idx,row in enumerate(rows):
        dest=OUT/'faces'/row['key_sha256']/f"p{row['phase_deg']:03d}"/f"f{row['slot']}"
        if check_done(dest,row,interface_sha): n_skip+=1; continue
        if idx%32==0: pressure()
        if torch.cuda.max_memory_allocated()>MAX_VRAM: raise RuntimeError('physical 5090 VRAM guard exceeded')
        raw=Path(row['path']).read_bytes(); image_bytes+=len(raw)
        im=Image.open(io.BytesIO(raw)).convert('RGB')
        rgbsha=sha_bytes(im.tobytes())
        if (len(raw)!=row['bytes_stat'] or im.size!=(518,518) or rgbsha!=row['rgb_sha256']):
            raise RuntimeError(f'saved face changed: {row["path"]}')
        x=pre(im)
        if tuple(x.shape)!=(3,528,528) or x.dtype!=torch.float32: raise RuntimeError('preprocess shape changed')
        t=time.monotonic()
        with torch.inference_mode():
            ff=model.forward_features(x.unsqueeze(0).to(device='cuda',dtype=torch.bfloat16))
            patch=ff['x_norm_patchtokens']
            if (tuple(patch.shape)!=(1,1089,4096) or tuple(ff['x_prenorm'].shape)!=(1,1094,4096)
                    or model.n_storage_tokens!=4 or not bool(torch.isfinite(patch).all())):
                raise RuntimeError(f'native token contract changed: {row["path"]}')
            regional=(P@patch.float()).squeeze(0).cpu().numpy()
            native=patch.cpu().contiguous()
            cls=ff['x_norm_clstoken'].cpu().contiguous()
            torch.cuda.synchronize()
        if (regional.shape!=(64,4096) or regional.dtype!=np.float32 or not np.isfinite(regional).all()
                or tuple(cls.shape)!=(1,4096) or cls.dtype!=torch.bfloat16
                or not bool(torch.isfinite(cls).all())):
            raise RuntimeError('pooled regional field invalid')
        dest.mkdir(parents=True,exist_ok=True)
        patch_path=dest/'patch_tokens.pt'; regional_path=dest/'regional.npy'; cls_path=dest/'cls_token.pt'
        if patch_path.exists() or regional_path.exists() or cls_path.exists(): raise RuntimeError(f'partial output: {dest}')
        # The first frozen face is the canary source. Keep one authoritative native tensor copy.
        if idx==0:
            can=json.loads((CANARY/'receipt.json').read_bytes())
            if (can['source']['face_sha256']!=sha_bytes(raw) or
                    can['output']['sha256']!=interface['canary']['patch_sha256'] or
                    sha_file(CANARY/'patch_tokens.pt')!=can['output']['sha256'] or
                    not torch.equal(native,torch.load(CANARY/'patch_tokens.pt',map_location='cpu',weights_only=True))):
                raise RuntimeError('canary reuse tensor mismatch')
            patch_path.symlink_to(CANARY/'patch_tokens.pt')
            reused=True
        else:
            tmp=dest/'patch_tokens.tmp.pt'; torch.save(native,tmp); os.replace(tmp,patch_path)
            reused=False
        tmp=dest/'regional.tmp.npy'; np.save(tmp,regional,allow_pickle=False); os.replace(tmp,regional_path)
        tmp=dest/'cls_token.tmp.pt'; torch.save(cls,tmp); os.replace(tmp,cls_path)
        rec={'schema':'step9_native7b_face_extract/1','status':'complete','interface_sha256':interface_sha,
             'source':{'path':row['path'],'bytes':len(raw),'sha256':sha_bytes(raw),'rgb_sha256':rgbsha,
                       'old_input_sha256':row['old_input_sha256'],'old_receipt_sha256':row['old_receipt_sha256']},
             'capture_key':row['capture_key'],'phase_deg':row['phase_deg'],'slot':row['slot'],
             'patch_shape':[1,1089,4096],'patch_dtype':'bfloat16','patch_sha256':sha_file(patch_path),
             'patch_reused_canary':reused,'regional_shape':[64,4096],'regional_dtype':'float32',
             'regional_sha256':sha_file(regional_path),'forward_pool_transfer_seconds':time.monotonic()-t,
             'cls_shape':[1,4096],'cls_dtype':'bfloat16','cls_sha256':sha_file(cls_path),
             'peak_rss_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
             'peak_vram_allocated_bytes':torch.cuda.max_memory_allocated()}
        atomic_json(dest/'receipt.json',rec)
        n_new+=1; out_bytes+=patch_path.stat().st_size+regional_path.stat().st_size+cls_path.stat().st_size+(dest/'receipt.json').stat().st_size
        if n_new%64==0:
            atomic_json(OUT/'progress.json',{'complete_this_run':n_new,'skipped':n_skip,'last_index':idx,
               'elapsed_seconds':time.monotonic()-start,'input_image_bytes':image_bytes,
               'output_bytes_this_run':out_bytes,'peak_rss_bytes':rec['peak_rss_bytes'],
               'peak_vram_allocated_bytes':rec['peak_vram_allocated_bytes']})
            print(f'[7b-extract] {idx+1}/3312 new={n_new} skip={n_skip} elapsed={time.monotonic()-start:.1f}s',flush=True)
    # Fixed canary replay also runs when all face receipts were skipped on resume.
    can=json.loads((CANARY/'receipt.json').read_bytes())
    first=rows[0]
    raw=Path(first['path']).read_bytes()
    if sha_bytes(raw)!=can['source']['face_sha256'] or sha_file(CANARY/'patch_tokens.pt')!=can['output']['sha256']:
        raise RuntimeError('fixed canary replay source/output binding changed')
    x=pre(Image.open(io.BytesIO(raw)).convert('RGB'))
    t=time.monotonic()
    with torch.inference_mode():
        replay=model.forward_features(x.unsqueeze(0).to(device='cuda',dtype=torch.bfloat16))['x_norm_patchtokens'].cpu()
        torch.cuda.synchronize()
    saved=torch.load(CANARY/'patch_tokens.pt',map_location='cpu',weights_only=True)
    replay_exact=bool(torch.equal(replay,saved))
    replay_maxdiff=float((replay.float()-saved.float()).abs().max())
    canary_replay={'face_path':first['path'],'face_sha256':sha_bytes(raw),
                   'saved_patch_sha256':can['output']['sha256'],
                   'exact_equal':replay_exact,'max_abs_difference':replay_maxdiff,
                   'elapsed_seconds_including_cpu_transfer':time.monotonic()-t}
    if not replay_exact: raise RuntimeError(f'fixed canary replay mismatch: {canary_replay}')
    atomic_json(OUT/'run_receipt.json',{'schema':'step9_native7b_extraction_run/1','status':'complete',
       'interface_sha256':interface_sha,'faces_new':n_new,'faces_skipped':n_skip,
       'elapsed_seconds':time.monotonic()-start,'input_image_bytes':image_bytes,
       'output_bytes_this_run':out_bytes,'load':load_info,'admission':admission_rec,
       'canary_replay':canary_replay,
       'peak_rss_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
       'peak_vram_allocated_bytes':torch.cuda.max_memory_allocated()})
    print(json.dumps({'status':'complete','new':n_new,'skipped':n_skip,'elapsed_seconds':time.monotonic()-start}))


def main() -> None:
    ap=argparse.ArgumentParser(); ap.add_argument('command',choices=['plan','run']); args=ap.parse_args()
    if args.command=='plan': plan()
    else:
        try: run()
        except BaseException as e:
            OUT.mkdir(parents=True,exist_ok=True)
            p=OUT/f'failure_{int(time.time())}_{os.getpid()}.json'
            atomic_json(p,{'status':'failed','error':repr(e),'traceback':traceback.format_exc()})
            raise


if __name__=='__main__': main()
