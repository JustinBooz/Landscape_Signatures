#!/usr/bin/env python3
"""Bounded, resumable common-panorama measurements for the fixed ten endpoints.

All pixels enter one aspect-preserving 2:1 model pass. Four circular seam
positions are sensitivities, not independent photographs. No model is fitted.
"""
from pathlib import Path
import argparse
import hashlib
import json
import os
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
OUT = Path('/media/jubooz/EXTERNAL_2/human_study_joint_audit_20261202')
PUBLIC = Path('/media/jubooz/EXTERNAL_2/human_study_copy_clarity_20261202/production_stage')
CACHE = Path('/media/jubooz/EXTERNAL_2/human_study_geographic_options_20261018')
IDS = [312384, 404345, 7586, 416675, 476698, 350834]
YAWS = [0, 90, 180, 270]
for directory in ['scripts/landscape_index', 'scripts/one_off', 'scripts/biel_visual_graph']:
    sys.path.insert(0, str(ROOT / directory))


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(8 << 20), b''):
            h.update(b)
    return h.hexdigest()


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n')
    tmp.replace(path)


def prepare():
    import numpy as np
    from PIL import Image
    evidence = json.loads((PUBLIC / 'tool/evidence.json').read_text())
    endpoints = []
    for cid in IDS:
        s = evidence['scenes'][str(cid)]
        path = PUBLIC / s['media']['files'][0]['file'].lstrip('/')
        assert path.is_file() and Image.open(path).size[0] == 2 * Image.open(path).size[1]
        endpoints.append(dict(endpoint_id=str(cid), place_id=str(cid), label=s['name'],
            capture_id=cid, provider='Apple', source_code=0, year=int(s['date'][:4]),
            date=s['date'], e=s['e'], n=s['n'], kind='single', phase='single',
            image_file=str(path), image_sha256=sha(path), pano_id=s['pano_id']))
    for pair_id in ['T03', 'T04']:
        pair = next(p for p in evidence['pairs'] if p['id'] == pair_id)
        for phase in ['before', 'after']:
            p = pair[phase]
            source = PUBLIC / p['file'].lstrip('/')
            endpoints.append(dict(endpoint_id=f'{pair_id}_{phase}', place_id=pair_id,
                label=f"{pair['name']} {phase}", capture_id=None,
                provider='Google' if phase == 'before' else 'Apple',
                source_code=1 if phase == 'before' else 0,
                year=int(p['date'][:4]), date=p['date'], e=p['e'], n=p['n'],
                kind='temporal', phase=phase, pano_id=p['pano_id'],
                image_file=str(OUT / 'alignment' / f'{pair_id}_{phase}.png'),
                original_image_file=str(source), original_image_sha256=sha(source)))
    indices = np.array([int(np.flatnonzero(np.load(CACHE/'ids.npy', mmap_mode='r') == c)[0]) for c in IDS])
    out = OUT/'images'; out.mkdir(parents=True, exist_ok=True)
    np.save(out/'original_six_profiles.npy', np.load(CACHE/'p.npy', mmap_mode='r')[indices])
    manifest = dict(schema='human-study-joint-audit-v1', endpoints=endpoints,
        distance_scales=evidence['distance_scales'],
        arrays=dict(panorama_profiles=str(out/'panorama_profiles.npy'),
            original_six_profiles=str(out/'original_six_profiles.npy'),
            environment_rank10=str(OUT/'context/environment_rank10.npy'),
            geographic8=str(OUT/'context/geographic8.npy'),
            axes_npz='/media/jubooz/EXTERNAL_1/mlaxes_local2048_release_20261007/production/axes/9cccd25cb95570f75faa3edb8a9c27758342b907a4432e4f9a48af210dd1d475/axes.npz'),
        recipes={f'yaw{y}':str(out/f'panorama_profiles_yaw{y}.npy') for y in YAWS},
        provenance=dict(source_evidence=str(PUBLIC/'tool/evidence.json'),
            source_evidence_sha256=sha(PUBLIC/'tool/evidence.json'),
            recipe='Mean frozen profile of four whole 2:1 panoramas with circular seam shifts of 0,90,180,270 degrees. Uniform 1056x528 resize; native33x66 tokens area-pooled into8x8 regions after image inference. Natural support mask unchanged.',
            compatibility='Exploratory rectangular input geometry. Common to all ten endpoints; not interchangeable with original camera-view means, not human validation.',
            seam_sensitivity='Four variants are dependent preprocessing sensitivities, not replication. Four-shift averaging does not establish arbitrary-rotation invariance.'))
    path = OUT/'INPUTS.json'
    if path.exists():
        old=json.loads(path.read_text())
        assert old == manifest, 'Input generation already exists with different configuration'
    else:
        write(path, manifest)
    print('Prepared ten fixed endpoint identities', flush=True)


def features():
    from teacher_local import admit
    lock, admission = admit(1, reserve_gib=32)
    os.environ['CUDA_VISIBLE_DEVICES'] = admission['uuid']
    import numpy as np
    import torch
    from PIL import Image
    import unseen as U
    from extract_vitl_patch_stream import area_weights_1d, quantize_int8_np, dequantize_np
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision('high')
    torch.cuda.set_per_process_memory_fraction(.75)
    manifest = json.loads((OUT/'INPUTS.json').read_text())
    prov = U.provenance(); bound = prov['assets']
    target = OUT/'images'; target.mkdir(exist_ok=True)
    recipe = dict(model=U.MODEL, assets=bound, code_sha256=sha(__file__),
        geometry=[1056,528], patch_grid=[33,66], region_grid=[8,8],
        precision='float32 CUDA visual tower with TF32 enabled; fp16 native-token storage roundtrip; fp32 area pooling; int8 region roundtrip',
        whole_image=True, crop=False, stretch=False)
    record = target/'FEATURE_BINDING.json'
    if record.exists():
        assert json.loads(record.read_text()) == recipe
    else:
        write(record, recipe)
    write(target/'GPU_ADMISSION.json', admission)
    vm = U._visual_tower(bound).cuda()
    pool = np.kron(area_weights_1d(33,8), area_weights_1d(66,8)).astype(np.float32)
    assert pool.shape == (64,2178) and np.allclose(pool.sum(1),1)
    mean=torch.tensor([.485,.456,.406],device='cuda').reshape(1,3,1,1)
    std=torch.tensor([.229,.224,.225],device='cuda').reshape(1,3,1,1)
    done=[]; pending=[]; started=time.time()
    for e in manifest['endpoints']:
        path=Path(e['image_file'])
        if not path.exists():
            pending.append(e['endpoint_id']); continue
        digest=sha(path)
        if e.get('image_sha256'): assert digest == e['image_sha256']
        with Image.open(path) as im:
            assert im.width == 2*im.height
            base=np.asarray(im.convert('RGB').resize((1056,528),Image.Resampling.BICUBIC))
        for yaw in YAWS:
            key=f"{e['endpoint_id']}_yaw{yaw}"
            dest=target/f'{key}.npz'; receipt=dest.with_suffix('.json')
            if receipt.exists():
                r=json.loads(receipt.read_text())
                assert r['source_sha256']==digest and r['binding_sha256']==sha(record) and r['array_sha256']==sha(dest)
                done.append(key); continue
            chw=np.ascontiguousarray(np.roll(base,1056*yaw//360,axis=1).transpose(2,0,1))
            x=torch.from_numpy(chw[None]).to('cuda').float()/255
            with torch.inference_mode():
                _, aligned, _=vm((x-mean)/std)
                assert tuple(aligned.shape)==(1,2178,1024)
                native=aligned[0].half().cpu().numpy()
            region=pool @ native.astype(np.float32)
            q,scale=quantize_int8_np(region); tokens=dequantize_np(q,scale)
            norms=np.linalg.norm(tokens,axis=1).astype(np.float16)
            tmp=dest.with_suffix('.tmp')
            with tmp.open('wb') as f:
                np.savez(f,aligned=native,region=region,q=q,scale=scale,norms=norms)
            tmp.replace(dest)
            write(receipt,dict(endpoint_id=e['endpoint_id'],yaw=yaw,source=str(path),source_sha256=digest,
                rgb_sha256=hashlib.sha256(chw.tobytes()).hexdigest(),binding_sha256=sha(record),
                array_sha256=sha(dest),tensor_shape=list(x.shape),native_shape=list(native.shape)))
            done.append(key); print('Features',key,flush=True)
    del vm
    torch.cuda.empty_cache(); lock.close()
    write(target/'FEATURE_COMPLETE.json',dict(complete=len(done)==40,done=done,pending=pending,seconds=time.time()-started))
    print('Feature pass complete; pending endpoints:',pending,flush=True)


def score():
    os.environ['CUDA_VISIBLE_DEVICES']=''
    import numpy as np
    import torch
    import pandas as pd
    from scipy import sparse
    import unseen as U
    from extract_vitl_patch_stream import dequantize_np
    from interrogation.sae import encode_csr
    from score_study_temporal_images_20261009 import make_batch
    from explanatory_axes.multilevel import model as M
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision('highest')
    target=OUT/'images'; manifest=json.loads((OUT/'INPUTS.json').read_text())
    assert json.loads((target/'FEATURE_COMPLETE.json').read_text())['complete']
    prov=U.provenance(); bound=prov['assets']
    params=torch.load(bound['dictionary']['path'],map_location='cpu',weights_only=True,mmap=True)
    codes=[]; norms=[]; records=[]
    for e in manifest['endpoints']:
        for yaw in YAWS:
            key=f"{e['endpoint_id']}_yaw{yaw}"; path=target/f'{key}.npz'
            assert sha(path)==json.loads(path.with_suffix('.json').read_text())['array_sha256']
            z=np.load(path); token=dequantize_np(z['q'],z['scale'])
            unit=token/np.maximum(np.linalg.norm(token,axis=1,keepdims=True),1e-6)
            code=encode_csr(params,iter([unit]),64); code.data=code.data.astype(np.float16).astype(np.float32)
            codes.append(code); norms.append(z['norms']); records.append(dict(endpoint_id=e['endpoint_id'],yaw=yaw))
    role_names=('landscape-consistent','capture-consistent','mixed','tunnel-associated','weak or uncertain')
    roles=pd.read_parquet(bound['roles']['path']).sort_values('atom')
    role=np.asarray([role_names.index(v) for v in roles.corrected_role],np.uint8)
    batch,supported,bits,evidence=make_batch(sparse.vstack(codes),role,np.concatenate(norms))
    assert np.array_equal(supported,np.arange(40)), 'Unsupported endpoint/seam; do not silently replace'
    blob=torch.load(bound['state']['path'],map_location='cpu',weights_only=True,mmap=True)
    assert blob['extra']['trial_hash']==U.MODEL
    state=M.state_from_dict(blob['state'],device='cpu')
    with np.load(bound['axes']['path']) as z:
        V=torch.as_tensor(np.asarray(z['scene_V'],np.float64)); mean=torch.as_tensor(np.asarray(z['scene_mean'],np.float64))
    with torch.inference_mode():
        profiles=((M.view_solve(batch,state,gemm=torch.float64)-mean)@V).numpy()
    assert profiles.shape==(40,2112) and np.isfinite(profiles).all()
    reference=U.score_codes(codes[0],norms[0],bound)
    err=float(np.max(abs(profiles[0]-reference['scores'])))
    assert err<1e-8 and reference['n_usable']==int(batch.n_cells[0]),err
    np.save(target/'all_profiles.npy',profiles)
    for yi,yaw in enumerate(YAWS): np.save(target/f'panorama_profiles_yaw{yaw}.npy',profiles.reshape(10,4,2112)[:,yi])
    np.save(target/'panorama_profiles.npy',profiles.reshape(10,4,2112).mean(1))
    for i,r in enumerate(records):r.update(n_usable=int(batch.n_cells[i]),usable_bits_hex=f'{int(bits[i]):016x}')
    write(target/'SCORE_COMPLETE.json',dict(complete=True,model=U.MODEL,records=records,
        reference_service_max_abs_error=err,source_provenance=prov,
        feature_binding_sha256=sha(target/'FEATURE_BINDING.json'),input_sha256=sha(OUT/'INPUTS.json'),
        outputs={p.name:sha(p) for p in target.glob('*profiles*.npy')},
        natural_mask_retained=True,coordinates_used=False,scoring='CPU float64 frozen solve; CPU float32 frozen SAE; original mask and quantization roundtrips'))
    print('All40 profiles scored; independent service parity',err,flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('stage',choices=['prepare','features','score']);args=ap.parse_args()
    globals()[args.stage]()
