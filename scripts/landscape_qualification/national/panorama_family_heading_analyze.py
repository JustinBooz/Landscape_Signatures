#!/usr/bin/env python3
"""Bound CPU heading diagnostics for the frozen rectangular extra-family panel.

This is a within-image seam-origin diagnostic. It does not select a heading or
estimate an independent-population effect. The 180-degree native grid roll is
an exact 33-column transport; the legacy Biel paired grid is not transported.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import resource
import sys
import time
from pathlib import Path

import numpy as np


ROOT = Path('/home/jubooz/landscape_signatures')
MANIFEST = Path('/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/panorama_repeat_expansion_20261229/whole_panorama_fallback/family_heading_panel/closeout_attempt/input_manifest.json')
ROLLS = (0, 38, 132, 264, 528)
LAYERS = (6, 12, 18, 24)
ATOM_COUNT = 32768


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for part in iter(lambda: f.read(4 << 20), b''):
            h.update(part)
    return h.hexdigest()


def bound(path: Path, spec: dict) -> None:
    if not path.is_file() or str(path) != spec.get('path') or path.stat().st_size != spec.get('bytes') or digest(path) != spec.get('sha256'):
        raise ValueError(f'Changed or missing bound file: {path}')


def write_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(obj, sort_keys=True, indent=2, allow_nan=False) + '\n')
    os.replace(tmp, path)


def sim(a: np.ndarray, b: np.ndarray) -> dict:
    a = np.asarray(a, np.float64).ravel()
    b = np.asarray(b, np.float64).ravel()
    if a.shape != b.shape or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError('Invalid paired vector')
    na = float(np.linalg.norm(a)); nb = float(np.linalg.norm(b))
    if na == 0 or nb == 0:
        delta = float(np.linalg.norm(a-b))
        return {'cosine': None, 'cosine_distance': None, 'euclidean': delta,
                'relative_l2_change': delta/na if na else None,
                'norm0': na, 'norm_shift': nb, 'reason': 'zero_norm'}
    c = float(np.clip(np.dot(a, b)/(na*nb), -1, 1))
    delta = float(np.linalg.norm(a-b))
    return {'cosine': c, 'cosine_distance': 1-c,
            'euclidean': delta, 'relative_l2_change': delta/na, 'norm0': na, 'norm_shift': nb}


def recovered_blocks(score: dict):
    """Invert the bound full FP64 rotation by the established HQ interface."""
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    hq_source = ROOT/'scripts/landscape_qualification/national/hq.py'
    hq_source_hash = digest(hq_source)
    from scripts.landscape_qualification.national.hq import (FrozenHQTransform,
        TransformBinding, arrays_digest)
    from threadpoolctl import threadpool_limits
    provenance = score['national_provenance']; assets = provenance['assets']
    axes_record, state_record = assets['axes'], assets['state']
    axes, state = Path(axes_record['path']), Path(state_record['path'])
    if axes_record['algorithm'] != 'sha256' or state_record['algorithm'] != 'sha256':
        raise ValueError('Axes/state must be SHA256-bound')
    if not state.is_file() or [x for x in (state.stat().st_dev, state.stat().st_ino,
         state.stat().st_size, state.stat().st_mtime_ns)] != state_record['signature']:
        raise ValueError('Frozen visual state identity changed since national scoring')
    if not axes.is_file() or [x for x in (axes.stat().st_dev, axes.stat().st_ino,
         axes.stat().st_size, axes.stat().st_mtime_ns)] != axes_record['signature']:
        raise ValueError('Frozen axes identity changed since national scoring')
    if digest(axes) != axes_record['digest']:
        raise ValueError('Frozen axes SHA256 changed')
    with np.load(axes, allow_pickle=False) as archive:
        V = np.asarray(archive['scene_V'])
        mean = np.asarray(archive['scene_mean'])
    if V.dtype != np.float64 or mean.dtype != np.float64:
        raise ValueError('HQ axes lost FP64 source precision')
    binding = TransformBinding(generation='family_heading_frozen_national_visual_scores_v1',
        model_id=provenance['model'], visual_state_sha256=state_record['digest'],
        axes_file_sha256=axes_record['digest'], arrays_sha256=arrays_digest(V, mean),
        h=2048, q=64)
    selected = []
    identity = []
    for capture, rows in score['captures'].items():
        for i, row in enumerate(rows):
            if row['status'] == 'complete':
                selected.append(np.asarray(row['scores'], np.float64))
                identity.append((capture, i))
    if not selected:
        raise ValueError('No complete national scores for block recovery')
    z = np.stack(selected)
    if z.ndim != 2 or z.shape[1] != 2112 or not np.isfinite(z).all():
        raise ValueError('Full national scores required for HQ inverse')
    with threadpool_limits(limits=1):
        transform = FrozenHQTransform.from_npz(axes, binding, max_batch_rows=4096)
        recovered = transform.recover(z, binding=binding, storage_kind='inference_float64')
        theta = np.concatenate((recovered.h, recovered.q), axis=1)
        replay = (theta-mean) @ V
    err = float(np.max(np.abs(replay-z)))
    relative = err / max(1.0, float(np.max(np.abs(z))))
    if not np.isfinite(err) or relative > 1e-9 or err > 1e-7:
        raise ValueError('HQ inverse roundtrip residual exceeds FP64 tolerance')
    if digest(hq_source) != hq_source_hash:
        raise ValueError('HQ inverse source changed during analysis')
    recovered_map = {identity[i]: (recovered.h[i], recovered.q[i]) for i in range(len(identity))}
    receipt = {'method': 'theta = full_2112_rotated_score @ scene_V.T + scene_mean; FP64, no truncation',
               'axes_path': str(axes), 'axes_sha256': axes_record['digest'],
               'state_path': str(state), 'state_sha256': state_record['digest'],
               'state_identity_checked_without_rehash': True,
               'arrays_sha256': binding.arrays_sha256,
               'hq_source_path':str(hq_source), 'hq_source_sha256':hq_source_hash,
               'binding': binding.__dict__, 'orthogonality_inf_error':transform.orthogonality_inf_error,
               'roundtrip_max_abs_error':err, 'roundtrip_relative_max_error':relative,
               'recovered_rows':len(identity), 'storage_kind':'inference_float64'}
    return recovered_map, receipt


def patch_sim(a: np.ndarray, b: np.ndarray, transport: bool) -> dict:
    a = np.asarray(a, np.float64).reshape(33, 66, -1)
    b = np.asarray(b, np.float64).reshape(33, 66, -1)
    if a.shape != b.shape or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError('Invalid native patch arrays')
    if transport:
        a = np.roll(a, 33, axis=1)
    dot = np.sum(a*b, axis=2)
    den = np.linalg.norm(a, axis=2)*np.linalg.norm(b, axis=2)
    valid = den > 1e-12
    if not valid.all():
        raise ValueError('Zero native patch vector')
    c = np.clip(dot/den, -1, 1)
    return {'mean_patch_cosine': float(c.mean()), 'mean_patch_cosine_distance': float(1-c.mean()),
            'patches': int(c.size)}


def mass_sim(a: np.ndarray, b: np.ndarray, transport: bool) -> dict:
    a = np.asarray(a, np.float64).reshape(33, 66)
    b = np.asarray(b, np.float64).reshape(33, 66)
    if transport:
        a = np.roll(a, 33, axis=1)
    if not np.isfinite(a).all() or not np.isfinite(b).all() or a.min() < -1e-7 or b.min() < -1e-7:
        raise ValueError('Invalid attention key mass')
    return {'cosine': sim(a, b)['cosine'], 'l1_distance': float(np.abs(a-b).sum()),
            'mass0': float(a.sum()), 'mass180': float(b.sum())}


def atom_aggregate(ids: np.ndarray, vals: np.ndarray) -> np.ndarray:
    ix = np.asarray(ids).ravel().astype(np.int64)
    v = np.asarray(vals, np.float64).ravel()
    if ix.size != v.size or not np.isfinite(v).all() or np.any((ix >= ATOM_COUNT) | (ix < -1)):
        raise ValueError('Invalid Biel sparse codes')
    keep = (ix >= 0) & (v > 0)
    return np.bincount(ix[keep], weights=v[keep], minlength=ATOM_COUNT).astype(np.float64)


def national_atom_aggregate(row: dict, usable_only: bool) -> np.ndarray:
    csr = row['code_csr']; ptr = np.asarray(csr['indptr'], np.int64)
    ix = np.asarray(csr['indices'], np.int64); val = np.asarray(csr['data'], np.float64)
    if ptr.shape != (65,) or ptr[0] != 0 or ptr[-1] != len(ix) or np.any(np.diff(ptr) < 0) or len(ix) != len(val):
        raise ValueError('Invalid national code CSR')
    if np.any((ix < 0) | (ix >= ATOM_COUNT)) or not np.isfinite(val).all():
        raise ValueError('Invalid national atom values')
    if usable_only:
        bits = int(row['support']['usable_bits_hex'], 16)
        if bits.bit_count() != row['n_usable']:
            raise ValueError('National support bit count mismatch')
        ranges = [np.arange(ptr[i], ptr[i+1]) for i in range(64) if bits & (1 << i)]
        selected = np.concatenate(ranges) if ranges else np.empty(0, np.int64)
        ix = ix[selected]; val = val[selected]
    return np.bincount(ix, weights=val, minlength=ATOM_COUNT).astype(np.float64)


def support_pair(a: dict, b: dict) -> dict:
    sa, sb = a['support'], b['support']
    aa, bb = int(sa['usable_bits_hex'], 16), int(sb['usable_bits_hex'], 16)
    if aa.bit_count() != a['n_usable'] or bb.bit_count() != b['n_usable']:
        raise ValueError('Usable mask and count disagree')
    for row in (a, b):
        if len(row['support']['cell_status']) != 64:
            raise ValueError('National cell status length')
    return {'status0': a['status'], 'status_shift': b['status'],
            'usable0': a['n_usable'], 'usable_shift': b['n_usable'],
            'usable_delta': b['n_usable']-a['n_usable'],
            'usable_intersection': (aa & bb).bit_count(),
            'usable_union': (aa | bb).bit_count(),
            'usable_symmetric_difference': (aa ^ bb).bit_count(),
            'mask0_hex': sa['usable_bits_hex'], 'mask_shift_hex': sb['usable_bits_hex'],
            'cell_status0': sa['cell_status'], 'cell_status_shift': sb['cell_status']}


def summarize(captures: list[dict]) -> dict:
    # Descriptive within-image distributions only, with no CI or independence claim.
    out = {}
    for shift in ROLLS[1:]:
        rows = [c['roll_comparisons'][str(shift)] for c in captures]
        def stat(path):
            vals = []
            for r in rows:
                v = r
                for key in path:
                    v = v.get(key) if isinstance(v, dict) else None
                if isinstance(v, (int, float)) and np.isfinite(v): vals.append(float(v))
            return {'n': len(vals), 'median': float(np.median(vals)) if vals else None,
                    'min': min(vals) if vals else None, 'max': max(vals) if vals else None}
        out[str(shift)] = {'global_biel_atom_aggregate_cosine': stat(('biel_global_atom_aggregate', 'cosine')),
                           'national_profile_cosine': stat(('national_2112_profile', 'cosine')),
                           'national_usable_mask_difference': stat(('national_support', 'usable_symmetric_difference')),
                           'global_teacher_cosine': stat(('global_teacher', 'cosine'))}
    return out


def visual_only_analyze(args):
    """Close out the completed visual panel when frozen national scoring is incomplete."""
    started = time.monotonic()
    manifest = json.loads(MANIFEST.read_text())
    run_path = args.input/'run.json'
    run = json.loads(run_path.read_text())
    if run.get('schema') != 'family_heading_rectangular_run_v1' or run.get('status') != 'complete' or run.get('completed_captures') != 48:
        raise ValueError('Full 48-capture visual run required')
    bound(MANIFEST, run['input_manifest'])
    if run['source_bindings'] != manifest['sources'] or run['teacher_assets'] != manifest['frozen_teacher_assets']:
        raise ValueError('Visual source or frozen asset provenance changed')
    for spec in manifest['sources']:
        bound(Path(spec['path']), spec)
    records = []
    for key in manifest['capture_order']:
        if time.monotonic()-started > args.max_wall_seconds:
            raise TimeoutError('Visual-only analysis exceeded its wall budget')
        stem = hashlib.sha256(key.encode()).hexdigest()[:24]
        feat = args.input/(stem+'.npz')
        sidepath = args.input/(stem+'.json')
        side = json.loads(sidepath.read_text())
        if side.get('capture_key') != key or side.get('version_key') != run['version_key']:
            raise ValueError('Visual capture identity mismatch')
        if side['feature_sha256'] != digest(feat) or side['feature_bytes'] != feat.stat().st_size:
            raise ValueError('Visual feature checksum mismatch')
        if side['rgb_sha256_rows'] != [r['rgb_sha256'] for r in manifest['items'] if r['capture_key']==key]:
            raise ValueError('Visual RGB identity mismatch')
        with np.load(feat, allow_pickle=False) as z:
            glob = z['global']; layer = z['layer_mean']
            ids = z['biel_atom_ids']; val = z['biel_atom_values']
            att = z['attention_patch_key_mass']; cls = z['attention_cls_key_mass']
            if glob.shape != (5,2048) or layer.shape != (5,4,1024) or att.shape != (5,4,2178) or cls.shape != att.shape or ids.shape != val.shape or ids.shape[0] != 5:
                raise ValueError('Visual array shape mismatch')
            if any(not np.isfinite(v).all() for v in (glob,layer,val,att,cls)):
                raise ValueError('Nonfinite visual array')
            if max(float(np.abs(att.sum(-1)-1).max()),float(np.abs(cls.sum(-1)-1).max())) > 1e-5:
                raise ValueError('Attention key mass not normalized')
            atom = [atom_aggregate(ids[i],val[i]) for i in range(5)]
            shifts = {}
            for i, shift in enumerate(ROLLS[1:],1):
                shifts[str(shift)] = {
                    'global_teacher':sim(glob[0],glob[i]),
                    'biel_global_atom_aggregate':sim(atom[0],atom[i]),
                    'layer_global_means':{str(L):sim(layer[0,j],layer[i,j]) for j,L in enumerate(LAYERS)}}
            a0,a1=z['aligned_native_roll0'],z['aligned_native_roll180']
            exact={'aligned_native':{'transported':patch_sim(a0,a1,True),
                                     'untransported':patch_sim(a0,a1,False)},
                   'true_layers':{},'attention_patch_key_mass':{},'attention_cls_key_mass':{}}
            if abs(exact['aligned_native']['transported']['mean_patch_cosine']-
                   side['equivariance']['aligned_native_180_mean_patch_cos'])>3e-6:
                raise ValueError('Native transport sidecar replay mismatch')
            for j,L in enumerate(LAYERS):
                a,b=z[f'layer{L}_native_roll0'],z[f'layer{L}_native_roll180']
                exact['true_layers'][str(L)]={'transported':patch_sim(a,b,True),
                                               'untransported':patch_sim(a,b,False)}
                if abs(exact['true_layers'][str(L)]['transported']['mean_patch_cosine']-
                       side['equivariance']['true_layers_180_mean_patch_cos'][str(L)])>3e-6:
                    raise ValueError('Layer transport sidecar replay mismatch')
                exact['attention_patch_key_mass'][str(L)]={
                    'transported':mass_sim(att[0,j],att[4,j],True),
                    'untransported':mass_sim(att[0,j],att[4,j],False)}
                exact['attention_cls_key_mass'][str(L)]={
                    'transported':mass_sim(cls[0,j],cls[4,j],True),
                    'untransported':mass_sim(cls[0,j],cls[4,j],False)}
        records.append({'capture_key':key,'feature_sha256':side['feature_sha256'],
                        'sidecar_sha256':digest(sidepath),'roll_comparisons':shifts,
                        'exact_180_native_patch_transport':exact})
    def distribution(values):
        a=np.asarray(values,np.float64)
        if len(a)!=48 or not np.isfinite(a).all():
            raise ValueError('Visual summary population incomplete')
        return {'n':48,'median':float(np.median(a)),'min':float(a.min()),'max':float(a.max())}
    summary={}
    for shift in ROLLS[1:]:
        k=str(shift)
        summary[k]={'global_teacher_cosine':distribution([r['roll_comparisons'][k]['global_teacher']['cosine'] for r in records]),
                    'biel_global_atom_aggregate_cosine':distribution([r['roll_comparisons'][k]['biel_global_atom_aggregate']['cosine'] for r in records]),
                    'layer_mean_cosine':{str(L):distribution([r['roll_comparisons'][k]['layer_global_means'][str(L)]['cosine'] for r in records]) for L in LAYERS}}
    exact_summary={}
    for family in ('aligned_native','true_layers','attention_patch_key_mass','attention_cls_key_mass'):
        layers = ('all',) if family=='aligned_native' else tuple(map(str,LAYERS))
        exact_summary[family]={}
        for L in layers:
            def item(r):
                x=r['exact_180_native_patch_transport'][family]
                return x if L=='all' else x[L]
            metric='mean_patch_cosine' if family in ('aligned_native','true_layers') else 'cosine'
            exact_summary[family][L]={t:distribution([item(r)[t][metric] for r in records]) for t in ('transported','untransported')}
    partial=None
    if args.score and args.score.is_file():
        s=json.loads(args.score.read_text())
        partial={'path':str(args.score),'sha256':digest(args.score),
                 'captured_scored':len(s.get('captures',{})),
                 'status':'incomplete; H/Q, national masked scores and unsupported-mask distribution not reported'}
    result={'schema':'family_heading_visual_only_closeout_v1','status':'complete',
            'capture_count':48,'rolls_px':list(ROLLS),
            'source_run':{'path':str(run_path),'sha256':digest(run_path)},
            'source_manifest':{'path':str(MANIFEST),'sha256':digest(MANIFEST)},
            'analysis_source':{'path':str(Path(__file__).resolve()),'sha256':digest(Path(__file__).resolve())},
            'partial_national_score':partial,
            'scope':'within-image visual seam-origin response; no independent-place effect or panorama validity claim',
            'raw_global_configuration_caveat':'Position-dependent Q may change with seam origin without new scene content or failure of relative geometry; Q itself unscored here.',
            'exact_transport':'Only 528px = 180 degrees = 33 native patch columns. Legacy horizontally paired Biel grid has no exact 180 transport.',
            'summary':summary,'exact_180_summary':exact_summary,'captures':records,
            'wall_seconds':time.monotonic()-started,
            'peak_rss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}
    write_json(args.output,result)
    print(json.dumps({'status':'complete','capture_count':48,'wall_seconds':result['wall_seconds'],'output':str(args.output)}))


def analyze(args):
    started = time.monotonic()
    manifest = json.loads(MANIFEST.read_text()); run_path = args.input/'run.json'
    run = json.loads(run_path.read_text()); score = json.loads(args.score.read_text())
    if run.get('schema') != 'family_heading_rectangular_run_v1' or run.get('status') != 'complete':
        raise ValueError('GPU run is not complete')
    if score.get('schema') != 'family_heading_national_scores_v1':
        raise ValueError('Wrong national score schema')
    bound(MANIFEST, run['input_manifest'])
    bound(MANIFEST, score['source_manifest'])
    bound(run_path, score['source_run'])
    if run['source_bindings'] != manifest['sources'] or run['teacher_assets'] != manifest['frozen_teacher_assets']:
        raise ValueError('Run source/asset provenance differs from frozen manifest')
    for row in manifest['sources']:
        bound(Path(row['path']), row)
    # The score stage itself verifies frozen national assets before computing.
    # Retain its full provenance, but do not re-read multi-GB checkpoints here.
    if not isinstance(score.get('national_provenance'), dict) or not score['national_provenance'].get('assets'):
        raise ValueError('Missing national scorer provenance')
    for relative, expected in score['national_provenance'].get('source_modules', {}).items():
        p = ROOT/relative
        if not p.is_file() or digest(p) != expected:
            raise ValueError(f'Frozen national scoring source changed: {p}')
    chosen = manifest['capture_order'][:run['selected_captures']]
    if run['completed_captures'] != len(chosen) or len(score['captures']) != len(chosen) or set(score['captures']) != set(chosen):
        raise ValueError('Incomplete or changed capture/score population')
    rgb = {k:[r['rgb_sha256'] for r in manifest['items'] if r['capture_key']==k] for k in chosen}
    blocks, block_receipt = recovered_blocks(score)
    if time.monotonic()-started > args.max_wall_seconds:
        raise TimeoutError('HQ recovery exceeded cumulative analysis wall budget')
    captures = []
    for key in chosen:
        if time.monotonic()-started > args.max_wall_seconds:
            raise TimeoutError('Cumulative analysis wall budget exceeded; no partial result published')
        ident = hashlib.sha256(key.encode()).hexdigest()[:24]
        feat = args.input/(ident+'.npz'); sidepath = args.input/(ident+'.json')
        side = json.loads(sidepath.read_text()); rows = score['captures'][key]
        if side.get('schema') != 'family_heading_capture_v1' or side.get('capture_key') != key or side.get('version_key') != run['version_key']:
            raise ValueError('Capture sidecar mismatch')
        if side.get('roll_px') != list(ROLLS) or side.get('rgb_sha256_rows') != rgb[key] or len(rows) != 5:
            raise ValueError('Capture roll/source mismatch')
        if feat.stat().st_size != side['feature_bytes'] or digest(feat) != side['feature_sha256']:
            raise ValueError('Feature file changed')
        for i, row in enumerate(rows):
            if row['roll_px'] != ROLLS[i] or row['source_feature_sha256'] != side['feature_sha256'] or row['status'] not in ('complete', 'unsupported'):
                raise ValueError('National score row mismatch')
            if row['status'] == 'complete' and (row.get('scores') is None or len(row['scores']) != 2112):
                raise ValueError('Missing national profile')
            if row['status'] == 'unsupported' and row.get('scores') is not None:
                raise ValueError('Unsupported row has profile')
        with np.load(feat, allow_pickle=False) as z:
            glob = z['global']; layer = z['layer_mean']; bids = z['biel_atom_ids']; bvals = z['biel_atom_values']
            if glob.shape[0] != 5 or layer.shape[:2] != (5,4) or bids.shape[0] != 5 or bvals.shape != bids.shape:
                raise ValueError('Feature dimensions mismatch')
            if z['attention_patch_key_mass'].shape != (5,4,2178):
                raise ValueError('Attention key map shape mismatch')
            biel = [atom_aggregate(bids[i], bvals[i]) for i in range(5)]
            national = [national_atom_aggregate(row, True) for row in rows]
            comparisons = {}
            for i, shift in enumerate(ROLLS[1:], 1):
                base, target = rows[0], rows[i]
                score_sim = sim(np.asarray(base['scores']), np.asarray(target['scores'])) if base['status']==target['status']=='complete' else None
                hq = None
                if base['status']==target['status']=='complete':
                    h0,q0=blocks[(key,0)]; h1,q1=blocks[(key,i)]
                    hq={'content_2048':sim(h0,h1), 'configuration_64':sim(q0,q1)}
                comparisons[str(shift)] = {
                    'degrees': 360*shift/1056,
                    'global_teacher': sim(glob[0], glob[i]),
                    'biel_global_atom_aggregate': sim(biel[0], biel[i]),
                    'national_raw_atom_aggregate_usable_cells_descriptive': sim(national[0], national[i]),
                    'national_2112_profile': score_sim,
                    'recovered_national_blocks': hq,
                    'national_support': support_pair(base, target),
                    'layer_global_means': {str(L): sim(layer[0,j], layer[i,j]) for j,L in enumerate(LAYERS)},
                    'attention_intermediate_shift': 'omitted: fractional native-patch transport' if shift != 528 else None,
                }
            al0=z['aligned_native_roll0']; al1=z['aligned_native_roll180']
            if al0.shape != (2178,1024) or al1.shape != al0.shape:
                raise ValueError('Native aligned patch shape mismatch')
            exact = {'aligned_native': {'transported': patch_sim(al0,al1,True),
                                        'untransported': patch_sim(al0,al1,False)},
                     'true_layers': {}, 'attention_patch_key_mass': {}}
            reported = side['equivariance']['aligned_native_180_mean_patch_cos']
            if abs(exact['aligned_native']['transported']['mean_patch_cosine']-reported) > 3e-6:
                raise ValueError('Independent native transport differs from GPU sidecar')
            for j,L in enumerate(LAYERS):
                p0=z[f'layer{L}_native_roll0']; p1=z[f'layer{L}_native_roll180']
                exact['true_layers'][str(L)] = {'transported': patch_sim(p0,p1,True),
                                                'untransported': patch_sim(p0,p1,False)}
                if abs(exact['true_layers'][str(L)]['transported']['mean_patch_cosine']-
                       side['equivariance']['true_layers_180_mean_patch_cos'][str(L)]) > 3e-6:
                    raise ValueError('Independent layer transport differs from GPU sidecar')
                att=z['attention_patch_key_mass']
                exact['attention_patch_key_mass'][str(L)] = {
                    'transported': mass_sim(att[0,j],att[4,j],True),
                    'untransported': mass_sim(att[0,j],att[4,j],False)}
        captures.append({'capture_key': key, 'feature_file': str(feat), 'feature_sha256': side['feature_sha256'],
                         'sidecar_sha256': digest(sidepath), 'roll_comparisons': comparisons,
                         'exact_180_native_patch_transport': exact,
                         'biel_localized_transport': 'not computed: legacy 33x33 horizontal pairing changes phase at native 33-column roll'})
    result = {'schema': 'family_heading_cpu_analysis_v1', 'status':'complete',
              'interpretation': 'Within-image seam-origin diagnostics only; captures/quartets are not independent units.',
              'native_exact_transport': '180 degrees is 528 pixels = 33 native patch columns; compare with and without 33-column transport.',
              'offgrid_transport': '38, 132 and 264 pixel rolls have fractional 16-pixel patch displacement; no attention transport claim.',
              'national_profile': 'Frozen visual-only rotated 2112 coordinates; original 2048 content and 64 configuration recovered by bound full FP64 inverse, with each shift own operational mask retained.',
              'national_hq_inverse': block_receipt,
              'national_raw_atom_aggregate': 'Descriptive sum of national SAE activations in each roll own usable cells, not a frozen national score.',
              'source_run': {'path':str(run_path),'sha256':digest(run_path)},
              'source_score': {'path':str(args.score),'sha256':digest(args.score)},
              'source_manifest': {'path':str(MANIFEST),'sha256':digest(MANIFEST)},
              'analysis_source': {'path':str(Path(__file__).resolve()), 'sha256':digest(Path(__file__).resolve())},
              'national_provenance': score['national_provenance'],
              'capture_count':len(captures),'summary':summarize(captures), 'captures':captures,
              'wall_seconds':time.monotonic()-started,
              'peak_rss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}
    write_json(args.output, result)
    print(json.dumps({'status':'complete','capture_count':len(captures),'output':str(args.output)}))


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--input',type=Path,required=True)
    ap.add_argument('--score',type=Path)
    ap.add_argument('--visual-only',action='store_true')
    ap.add_argument('--output',type=Path,required=True)
    ap.add_argument('--max-wall-seconds',type=float,default=180)
    args=ap.parse_args()
    if args.max_wall_seconds > 180 or args.max_wall_seconds <= 0:
        raise ValueError('Analysis wall budget must be in (0,180] seconds')
    resource.setrlimit(resource.RLIMIT_CPU,(180,190))
    if args.visual_only:
        visual_only_analyze(args)
    else:
        if args.score is None:
            raise ValueError('Full national analysis requires --score')
        analyze(args)


if __name__=='__main__': main()
