"""Stage `crop_provenance` (m4 handoff, v2_data/predictive_landscape_metadata_recovery_20261027/reviews/m4/handoff.md).

Inputs, all authenticated before use (changed input refuses): the accepted m3 generation (source manifest pinned) and the m3 tables this stage reads
(per-crop intake, Apple outcome ledger, selected panoramas / cameras / builds, m3 missing inputs); the producer sources and launch scripts of the
Biel Apple crop run (reproject_fix.py, _run_apple_pipeline.sh / _v2.sh, fetch_async.py, worklists.py); the producer's contemporaneous status shards,
done ledger, worklist and pipeline log; and the installed reference libraries (streetlevel look-around parser, equilib Equi2Pers numpy path, Pillow,
numpy). Every file is pinned by sha256 in the recipe.

Identity classes (m4 scope note): the producer sources and libraries are REFERENCE implementations: present files, bound by digest. No contemporaneous
receipt records which versions or hashes ran on 2026-09-30, so the historical producer / sampler identity stays UNRESOLVED; file mtimes are not used as
proof. Likewise the cropper did not persist the camera object it used: an association between a crop and a recovered m2 camera record is CODE-DERIVED
(producer APPLE_FACES -> pano.camera_metadata[face], and streetlevel builds pano.camera_metadata in camera_metadata_idx order, which m2 preserved as
camera_order), and FOV agreement is CURRENT-METADATA CONSISTENCY, not proof that the historical camera bytes were these.

Per crop (all 9,956 supplied rows kept, explicit state): face = APPLE_FACES[suffix][img1 -> 0, img2 -> 1], which must equal the supplied face; the
recovered camera is the record at camera_order == face of the exact recovered (pano, build, millisecond) panorama, whose camera_table_index must equal
camera_metadata_idx[face] (never the tile table index, never camera_number); missing / ambiguous / duplicate / mismatched identities fail closed into
explicit states. A crop whose producer used a donor panorama's metadata (resolve metadata_nearest, donor id from the producer's status shard) keeps
that donor as the metadata actually used: the recovered own-capture camera is recorded beside it and never replaces it. The achieved FOV is recomputed
from the recovered fov_s / fov_h / cy (unrounded and rounded kept separately) and compared with the stored rounded value. All qualification flags are
copied unchanged; camera_qualified stays false.

The reference crop-sampling model (rays.py) is checked here against the reference producer function itself on synthetic faces (closed deterministic
implementation claims, distinct from physical calibration). Recovered side-camera oriented-position values are compared with the nominal face
convention and with the accepted d2 yaw / tilt findings without fitting anything on the inspected holdout."""
import ast, base64, hashlib, importlib.util, json, math, os, shutil, time
from pathlib import Path
import numpy as np, pandas as pd
from metadata_intake import common as MC
from . import rays as R

STAGE = 'crop_provenance'; HERE = Path(__file__).resolve().parent
CODE = {'crop_provenance/__init__.py': HERE / '__init__.py', 'crop_provenance/rays.py': HERE / 'rays.py', 'crop_provenance/stage.py': HERE / 'stage.py',
        'metadata_intake/__init__.py': HERE.parent / 'metadata_intake/__init__.py', 'metadata_intake/common.py': HERE.parent / 'metadata_intake/common.py',
        'scripts/crop_provenance/run_crop_provenance.py': MC.REPO / 'scripts/crop_provenance/run_crop_provenance.py'}
OUTPUTS = dict(association='crop_camera_association.parquet', reference='reference_implementation.json', side_cameras='side_camera_convention.json',
               synthetic='synthetic_checks.json', missing_inputs='missing_inputs.json', preflight='preflight.json')
ASSOCIATION_BASIS = 'code-derived: producer APPLE_FACES[suffix][img] -> pano.camera_metadata[face]; streetlevel builds pano.camera_metadata in camera_metadata_idx order (m2 camera_order); the historical camera object was not persisted'
REFERENCE_CLASS = 'reference implementation: present file bound by sha256; historical identity unresolved (no contemporaneous receipt records versions or hashes; mtimes are not proof)'


def sha(p): return MC.sha_file(p)
def code_hashes(): return {k: sha(p) for k, p in CODE.items()}


# ------------------------------------------------------------------------------------------------------------------------ inputs
def authenticate_m3(recipe):
    """{key: path} of the consumed m3 files, each attested by the pinned m3 source manifest."""
    spec = recipe['m3']; G = Path(spec['generation']); mp = G / 'source_manifest.json'
    if not mp.exists() or sha(mp) != spec['source_manifest_sha256']: raise RuntimeError('m3 source manifest differs from the pinned digest: refused')
    man = MC.load_json(mp); paths = {}
    for k, rel in spec['consume'].items():
        if man['files'].get(rel) is None or sha(G / rel) != man['files'][rel]: raise RuntimeError(f'm3 file {rel} is not attested by its manifest: refused')
        paths[k] = G / rel
    return paths, {k: man['files'][rel] for k, rel in spec['consume'].items()}


def authenticate_reference(recipe):
    """Every pinned reference / producer / contemporaneous-record file must have its pinned digest; returns {group: {name: {path, sha256}}}."""
    out, bad = {}, []
    for group, files in recipe['reference'].items():
        out[group] = {}
        for name, ent in files.items():
            p = Path(ent['path'])
            if not p.exists(): bad.append(f'{group}/{name}: missing'); continue
            h = sha(p)
            if h != ent['sha256']: bad.append(f'{group}/{name}: digest differs')
            out[group][name] = dict(path=str(p), sha256=h)
    if bad: raise RuntimeError(f'reference inputs changed: {bad}: refused')
    return out


def producer_face_map(path):
    """APPLE_FACES literal read from the producer source (AST), plus presence of the selection statements the association rule is derived from."""
    src = Path(path).read_text(); tree = ast.parse(src); faces = None
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == 'APPLE_FACES' for t in node.targets): faces = ast.literal_eval(node.value)
    if faces is None: raise RuntimeError('producer source defines no APPLE_FACES: refused')
    need = ['fa, fb = APPLE_FACES.get(suf, (0, 2))', 'cma = pano.camera_metadata[fa]; cmb = pano.camera_metadata[fb]', 'f1, why1 = face_getter(ef, sk, "img1"); f2, why2 = face_getter(ef, sk, "img2")',
            '(f1, None) + _apple_lens_params(cma)', '(f2, None) + _apple_lens_params(cmb)', 'fov_deg={"img1": round(fov1, 2), "img2": round(fov2, 2)}']
    missing = [s for s in need if s not in src]
    if missing: raise RuntimeError(f'producer source lacks the statements the association is derived from: {missing}: refused')
    return {k: list(v) for k, v in faces.items()}, need


def parser_order_statement(path):
    s = 'camera_metadata=[camera_metadatas[i] for i in pano_pb.camera_metadata_idx]'
    if s not in Path(path).read_text(): raise RuntimeError('reference streetlevel parser does not build camera_metadata in camera_metadata_idx order: refused')
    return s


def load_status(files):
    """Producer status shards: per (pano, suffix) resolve and donor identity; inconsistent duplicates are flagged, never resolved by precedence."""
    S = pd.concat([pd.read_parquet(p).assign(status_shard=Path(p).name) for p in files], ignore_index=True)
    S = S[S.suffix.notna()].copy(); S['pano_id'] = S.pano_id.astype(str)
    S['metadata_donor_id'] = [None if x is None or (isinstance(x, float) and x != x) or str(x).strip() in ('', 'nan', 'None', '<NA>') else str(x).strip() for x in S.metadata_donor_id.astype(object)]   # identifiers kept verbatim (never through float)
    g = S.groupby(['pano_id', 'suffix']); out = {}
    for (p, s), d in g:
        vals = {(r, x) for r, x in zip(d.resolve, d.metadata_donor_id)}
        out[(p, s)] = dict(n=len(d), consistent=len(vals) == 1, resolve=sorted(v[0] for v in vals)[0] if len(vals) == 1 else '|'.join(sorted(str(v) for v in vals)),
                           donor_id=next(iter(vals))[1] if len(vals) == 1 else None, donor_dist_m=float(d.metadata_donor_dist_m.dropna().iloc[0]) if d.metadata_donor_dist_m.notna().any() else None, shards=sorted(set(d.status_shard)))
    return out


# ------------------------------------------------------------------------------------------------------------------------ association
def _b64sha(s): return hashlib.sha256(base64.b64decode(s)).hexdigest() if isinstance(s, str) and s else None


def associate(A, O, P, C, B, status, faces):
    """One row per supplied crop row (never dropped), with an explicit association state and the code-derived camera identity."""
    O = O.astype({'pano_id': str, 'build_id': str}); P = P.astype({'pano_id': str, 'build_id': str}); C = C.astype({'pano_id': str, 'build_id': str}); B = B.astype({'pano_id': str, 'build_id': str})
    outc = {(p, b): s for p, b, s in zip(O.pano_id, O.build_id, O.state)}; pan = {p: d for p, d in P.groupby('pano_id')}; cams = {p: d for p, d in C.groupby('pano_id')}; bld = {p: d for p, d in B.groupby('pano_id')}
    dup = A.duplicated(['pano_id', 'suffix', 'image_type'], keep=False).values; rows = []
    for i, r in enumerate(A.itertuples(index=False)):
        pid, bid = str(r.pano_id), str(r.build_id)
        d = dict(row_identity=r.row_identity, observation_id=r.observation_id, source_id=r.source_id, pano_id=pid, build_id=bid, suffix=r.suffix, image_type=r.image_type, supplied_face=int(r.face), face_name=r.face_name,
                 archive_path=r.archive_path, member=r.member, source_sidecar_member=r.source_sidecar_member, sample_key=r.sample_key, resolve=r.resolve, stored_fov_deg=float(r.fov_deg) if pd.notna(r.fov_deg) else None,
                 query_state=r.query_state, pose_qualification=r.pose_qualification, yaw_verified=bool(r.yaw_verified), tilt_verified=bool(r.tilt_verified), calibration_verified=bool(r.calibration_verified), camera_qualified=False,
                 association_basis=ASSOCIATION_BASIS)
        st = status.get((pid, r.suffix)); d.update(producer_status_resolve=st['resolve'] if st else None, producer_status_consistent=st['consistent'] if st else None, metadata_donor_id=st['donor_id'] if st else None, metadata_donor_dist_m=st['donor_dist_m'] if st else None)
        state = None
        if r.suffix not in faces or r.image_type not in ('img1', 'img2'): state = 'invalid_face_reference'
        elif faces[r.suffix][0 if r.image_type == 'img1' else 1] != int(r.face): state = 'face_mismatch'
        elif dup[i]: state = 'duplicate_source_row'
        elif st is None or not st['consistent']: state = 'producer_status_missing_or_inconsistent'
        elif st['resolve'] != r.resolve: state = 'resolve_conflict_with_producer_status'
        face = faces[r.suffix][0 if r.image_type == 'img1' else 1] if r.suffix in faces and r.image_type in ('img1', 'img2') else None; d['face'] = face
        ps = outc.get((pid, bid)); d['provider_state'] = ps
        cam = None
        if state is None:
            if ps is None: state = 'no_provider_outcome'
            elif ps != 'selected': state = 'camera_record_not_recovered'
        if state is None:
            pp = pan.get(pid)
            if pp is None or len(pp) != 1: state = 'recovered_pano_missing_or_ambiguous'
            else:
                pr = pp.iloc[0]; d.update(recovered_timestamp_ms=int(pr.timestamp_ms), raw_pano_sha256=pr.raw_pano_sha256, recovered_revision=int(pr.revision))
                try: ms = int(MC.iso_ms([r.captured_at])[0])
                except Exception: ms = None
                idx = json.loads(pr.camera_metadata_idx) if isinstance(pr.camera_metadata_idx, str) else None
                cc = cams.get(pid); bb = bld.get(pid)
                if pr.build_id != bid: state = 'build_mismatch'
                elif ms is None or int(pr.timestamp_ms) != ms: state = 'time_mismatch'
                elif not isinstance(idx, list) or not (0 <= face < len(idx)): state = 'camera_index_missing'
                elif cc is None or sorted(cc.camera_order.tolist()) != list(range(len(idx))) or [int(t) for t in cc.sort_values('camera_order').camera_table_index] != [int(t) for t in idx] or (cc.build_id != bid).any(): state = 'camera_table_inconsistent'
                else:
                    m = cc[cc.camera_order == face]
                    if len(m) != 1: state = 'camera_record_missing_or_duplicate'
                    else:
                        cam = m.iloc[0]; d.update(camera_order=int(cam.camera_order), camera_table_index=int(cam.camera_table_index), camera_number=int(cam.camera_number), texture_id=int(cam.texture_id), raw_camera_sha256=_b64sha(cam.raw_camera_b64),
                                                  raw_build_sha256=_b64sha(bb.iloc[0].raw_build_b64) if bb is not None and len(bb) == 1 else None, **{c: float(cam[c]) for c in cam.index if c.startswith(('lens_', 'position_')) and c != 'lens_type'}, lens_type=int(cam.lens_type))
                        if r.resolve == 'metadata': state = 'linked_own_capture_camera'
                        elif r.resolve == 'metadata_nearest': state = 'donor_metadata_used_own_camera_recorded_beside'
                        elif r.resolve == 'fallback_fov': state = 'fallback_constants_used_own_camera_recorded_beside'
                        else: state = 'unknown_resolve'
        d['association_state'] = state
        if cam is not None:
            fu = R.achieved_fov(d['lens_fov_s'], d['lens_fov_h'], d['lens_cy']); d.update(recovered_fov_unrounded=fu, recovered_fov_rounded=round(fu, 2))
            if state == 'linked_own_capture_camera':
                d['fov_state'] = 'equal_to_stored' if d['stored_fov_deg'] is not None and round(d['stored_fov_deg'], 2) == round(fu, 2) else 'differs_from_stored'
                u, v = R.principal_ray_face_point(d['lens_fov_s'], d['lens_fov_h'], d['lens_cy'], d['stored_fov_deg']); d.update(principal_face_u=u, principal_face_v=v)
            else: d['fov_state'] = 'not_applicable_crop_used_other_metadata'
        else: d['fov_state'] = 'no_recovered_camera'
        rows.append(d)
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------------------------------------------------ side cameras / old failure
def side_camera_report(C, A, camera):
    C = C.copy(); out = dict(panoramas=int(C.pano_id.nunique()), per_camera_order={})
    face_name = {int(f): n for f, n in zip(A.face, A.face_name)}
    nominal = {0: 0.0, 1: math.pi / 2, 2: math.pi, 3: -math.pi / 2}   # streetlevel side-face convention: phi_centre = pi + yaw, image centre = backwards
    TOL = 1e-6   # rad; the stored values jitter at ~1e-9 rad (float storage), not by capture
    def spread(a): z = np.exp(1j * np.asarray(a, float)); m = np.angle(z.mean()); return float(np.abs(np.angle(z * np.exp(-1j * m))).max())   # angle-aware (+pi == -pi, +0 == -0)
    for o, d in C.groupby('camera_order'):
        sp = {k: spread(d[f'position_{k}']) for k in ('yaw', 'pitch', 'roll')}; lsp = {c: float(d[c].max() - d[c].min()) for c in d.columns if c.startswith('lens_')}
        e = dict(cameras=int(len(d)), position_spread_rad=sp, lens_spread=lsp, constant_within_tolerance=bool(max(sp.values()) <= TOL and max(lsp.values()) <= TOL), tolerance_rad=TOL,
                 yaw=dict(min=float(d.position_yaw.min()), max=float(d.position_yaw.max())), pitch=dict(min=float(d.position_pitch.min()), max=float(d.position_pitch.max())), roll=dict(min=float(d.position_roll.min()), max=float(d.position_roll.max())),
                 fov_s_deg=sorted({round(math.degrees(x), 6) for x in d.lens_fov_s}), fov_h_deg=sorted({round(math.degrees(x), 6) for x in d.lens_fov_h}), cy_deg=sorted({round(math.degrees(x), 6) for x in d.lens_cy}))
        if int(o) in nominal:
            dev = np.abs(np.angle(np.exp(1j * (d.position_yaw.values - nominal[int(o)]))))
            e.update(face_name=face_name.get(int(o)), nominal_yaw=nominal[int(o)], max_abs_yaw_deviation_deg=float(np.degrees(dev.max())), max_abs_pitch_deg=float(np.degrees(np.abs(d.position_pitch).max())), max_abs_roll_deg=float(np.degrees(np.abs(d.position_roll).max())))
        out['per_camera_order'][int(o)] = e
    hold = camera.get('convention', {}).get('holdout', {}); te = camera.get('TE_tilt', {}).get('validation', {})
    sides = [out['per_camera_order'][o] for o in (0, 1, 2, 3) if o in out['per_camera_order']]
    out['old_findings'] = dict(source='accepted d2 camera record (camera.json)', holdout_per_face_supported=hold.get('per_face_supported'), tilt_map_supported=hold.get('tilt_map_supported'), validation_tilt=dict(recorded_tilt_median_deg=te.get('recorded_tilt_median_deg'), median_abs_pitch_residual_deg=te.get('median_abs_pitch_residual_deg'), median_abs_roll_residual_deg=te.get('median_abs_roll_residual_deg')))
    max_yaw = max(s['max_abs_yaw_deviation_deg'] for s in sides); max_tilt = max(max(s['max_abs_pitch_deg'], s['max_abs_roll_deg']) for s in sides); constant = all(s['constant_within_tolerance'] for s in sides)
    out['comparison'] = dict(side_yaw_equals_nominal_within_deg=max_yaw, side_pitch_roll_max_abs_deg=max_tilt, side_records_constant_across_panoramas=constant,
                             explains_old_left_right_yaw_failure=False if max_yaw < 0.01 else None, explains_old_tilt_failure=False if max_tilt < 0.01 else None,
                             reading=('the recovered side-camera oriented positions are one nominal template: yaw exactly 0 / +90 / 180 / -90 deg for faces 0..3, pitch and roll exactly 0, identical for every recovered panorama. They add no per-capture or per-camera offset, so they cannot materially explain the left / right yaw holdout failure or the failed tilt map; they are layout constants, not calibration. The producer centred each crop on its own face (position.yaw omitted by design; the face azimuth relative to the rig is that yaw), applied cy as the face-centre elevation and ignored pitch / roll (zero here) and k2 / k3 / k4. The unresolved part remains the rig-to-world orientation and physical calibration; nothing was fitted on the inspected holdout.'
                                      if constant and max_yaw < 0.01 and max_tilt < 0.01 else 'recovered side-camera positions are not a constant nominal template: no conclusion drawn'))
    return out


# ------------------------------------------------------------------------------------------------------------------------ synthetic checks (reference implementation)
def load_producer(path):
    spec = importlib.util.spec_from_file_location('reproject_fix_reference', str(path)); mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod); return mod


def _blob_face(W, H, pts, sigma=6.0):
    from PIL import Image
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32); img = np.zeros((H, W), np.float32)
    for u, v in pts: img += 250 * np.exp(-((xx - (u * W - 0.5)) ** 2 + (yy - (v * H - 0.5)) ** 2) / (2 * sigma ** 2))
    a = np.clip(img, 0, 255).astype(np.uint8); return Image.fromarray(np.stack([a] * 3, -1))


def synthetic_checks(RF, cameras):
    """Closed deterministic implementation claims of the REFERENCE producer: achieved FOV formula on branch-forcing cases, and the analytic crop ray /
    pixel-centre model against blob positions rendered by the reference producer function itself."""
    from PIL import Image
    res = dict(scope='synthetic faces through the reference producer function _apple_face_to_rect_p (reference implementation, not the historical run); not physical calibration', fov=[], rays=[], streetlevel_offset=[])
    fov_cases = [('template_front_back', *cameras['front_back']), ('template_side', *cameras['side']), ('cap_72', 2.4, 2.2, 0.05), ('fov_s_bound', 1.0, 2.2, 0.0), ('below_bound', 2.0, 1.2, 0.3)]
    for name, fs, fh, cy in fov_cases:
        _, got = RF._apple_face_to_rect_p(Image.new('RGB', (64, 64)), fs, fh, cy); ref = R.achieved_fov(fs, fh, cy)
        res['fov'].append(dict(case=name, fov_s=fs, fov_h=fh, cy=cy, reference_returned=got, model=ref, equal=got == ref, branch=['below', 'fov_s', 'cap_72'][int(np.argmin([2 * math.degrees(fh / 2 - cy) * 0.95, math.degrees(fs) * 0.95, 72.0]))]))
    for name, fs, fh, cy in [('template_front_back', *cameras['front_back']), ('template_side', *cameras['side']), ('off_template', 1.6, 1.4, 0.1)]:
        fov = R.achieved_fov(fs, fh, cy); W, H = 2 * math.ceil(fs * R.EH / math.pi) + 3, 2 * math.ceil(fh * R.EH / math.pi) + 1
        cand = [(u, v) for u in np.linspace(0.2, 0.8, 5) for v in np.linspace(0.3, 0.95, 6)]
        keep = [(u, v) for u, v in cand if all(20 < c < R.OUT - 20 for c in map(float, R.face_to_crop(u, v, fs, fh, cy, fov)))]
        im, _ = RF._apple_face_to_rect_p(_blob_face(W, H, keep), fs, fh, cy); a = np.asarray(im.convert('L'), np.float64); errs = []
        for u, v in keep:
            px, py = map(float, R.face_to_crop(u, v, fs, fh, cy, fov)); x0, y0 = int(round(px)), int(round(py)); k = 9
            w = np.clip(a[y0 - k:y0 + k + 1, x0 - k:x0 + k + 1] - 5, 0, None); ys, xs = np.mgrid[y0 - k:y0 + k + 1, x0 - k:x0 + k + 1]
            errs.append(((w * xs).sum() / w.sum() - px, (w * ys).sum() / w.sum() - py))
        e = np.array(errs); res['rays'].append(dict(case=name, fov_s=fs, fov_h=fh, cy=cy, face_size=[W, H], blobs=len(keep), mean_dx=float(e[:, 0].mean()), mean_dy=float(e[:, 1].mean()), max_abs_px=float(np.abs(e).max()),
                                                     principal_face_point=R.principal_ray_face_point(fs, fh, cy), within_tolerance=bool(np.abs(e).max() <= 0.1)))
    for name, fs, fh, cy, yaw in [('front_back_yaw_0', *cameras['front_back'], 0.0), ('side_yaw_+90', *cameras['side'], math.pi / 2), ('front_back_yaw_180', *cameras['front_back'], math.pi), ('side_yaw_-90', *cameras['side'], -math.pi / 2)]:
        W, H, ox, oy = R.placement(fs, fh, cy); sx, sy = R.streetlevel_side_offset(fs, fh, cy, yaw)
        res['streetlevel_offset'].append(dict(case=name, producer_col=ox, streetlevel_col=sx, column_shift=sx - ox, shift_deg=(sx - ox) * 180.0 / R.EH, row_equal=oy == sy))
    res['all_pass'] = all(c['equal'] for c in res['fov']) and all(c['within_tolerance'] for c in res['rays']) and all(c['row_equal'] for c in res['streetlevel_offset'])
    return res


# ------------------------------------------------------------------------------------------------------------------------ missing inputs / preflight
def missing_inputs(m3_missing, D, syn):
    n = D.association_state.value_counts().to_dict(); own = D[D.association_state == 'linked_own_capture_camera']
    closed = [dict(id='apple_crop_camera_association', state='closed as a code-derived association', detail=f'{n.get("linked_own_capture_camera", 0)} own-capture crops linked to the exact recovered camera record at camera_order == face; {n.get("donor_metadata_used_own_camera_recorded_beside", 0)} donor-metadata crops keep the donor as the metadata used; {int((D.provider_state != "selected").sum())} crops have no recovered camera record', caveat='the historical camera object was not persisted: equality of the recovered record with the object the cropper used is not proven'),
              dict(id='apple_crop_fov_recomputation', state='closed as current-metadata consistency', detail=f'{int((own.fov_state == "equal_to_stored").sum())} of {len(own)} linked crops: recomputed rounded FOV equals the stored value'),
              dict(id='apple_crop_sampling_reference_model', state='closed for the reference implementation' if syn['all_pass'] else 'open: synthetic checks failed', detail='analytic crop pixel -> face-normalised point / face-frame ray model reproduces the reference producer on synthetic faces (rays.py; synthetic_checks.json)', caveat='reference implementation only; historical sampler identity unresolved')]
    unresolved = [dict(id='historical_producer_and_sampler_identity', affects=['camera'], state='unresolved', needed='a contemporaneous producer receipt / log recording the code and library versions or hashes that ran (none was written); current files bind a reference implementation only'),
                  dict(id='historical_camera_object_identity', affects=['camera'], state='unresolved', needed='the camera records / tile revision the cropper used (not persisted); m2 records are exact pano / build / millisecond matches retrieved later'),
                  dict(id='face_texture_projection_and_distortion_semantics', affects=['camera'], state='unresolved', needed='documented projection of the Apple face texture (both the producer and streetlevel treat it as an angle-linear fov_s x fov_h segment with vertical offset cy and ignore k2 / k3 / k4 / cx / lx / ly; not verified)'),
                  dict(id='camera_to_rig_mounting', affects=['camera'], state='unresolved', needed='documented semantics of position.yaw / pitch / roll (the recovered side values are a constant nominal template, used here only as the code convention of streetlevel)'),
                  dict(id='rig_to_world_orientation', affects=['camera'], state='unresolved', needed='a verified conversion of the panorama orientation (heading / pitch / roll from raw tile codes) to world gravity and azimuth; the d2 tilt map failed validation and is not refit')]
    keep = [dict(e) for e in m3_missing if e['id'] not in {c['id'] for c in closed}]
    for e in keep:
        if e['id'] == 'apple_full_camera_calibration': e['m4'] = 'association and FOV implementation closed (code-derived / consistency only); physical calibration, face-texture semantics, mounting and rig-to-world orientation remain unresolved'
    return dict(schema='crop-provenance-missing-inputs-v1', closed=closed, unresolved=unresolved, carried_from_m3=keep)


def preflight(D, syn, side, rsha):
    n = D.association_state.value_counts().astype(int).to_dict()
    return dict(recipe_sha256=rsha, crops=int(len(D)), association_states=n, fov_states=D.fov_state.value_counts().astype(int).to_dict(), recovered_crops=int((D.provider_state == 'selected').sum()),
                donor_rows_among_recovered=int(((D.provider_state == 'selected') & (D.resolve == 'metadata_nearest')).sum()), synthetic_checks_pass=syn['all_pass'], side_camera_comparison=side['comparison'],
                qualifications=dict(yaw_verified=int(D.yaw_verified.sum()), tilt_verified=int(D.tilt_verified.sum()), calibration_verified=int(D.calibration_verified.sum()), camera_qualified=0, unchanged_from_m3=True),
                camera_ready=False, verified_campaigns=0, protected_cohort_ready=False, experiment_ready=False, experiment_authorized=False,
                identity_classes=dict(association=ASSOCIATION_BASIS, fov='current-metadata consistency', reference=REFERENCE_CLASS))


# ------------------------------------------------------------------------------------------------------------------------ receipt / reuse
def _receipt(rsha, inputs, outs, root):
    if set(outs) != set(OUTPUTS) or any(Path(p).resolve() != (Path(root) / OUTPUTS[k]).resolve() for k, p in outs.items()): raise RuntimeError('outputs differ from the registered outputs: refused')
    return dict(stage=STAGE, written=MC.now(), recipe_sha256=rsha, code=code_hashes(), inputs=inputs, outputs={k: dict(path=OUTPUTS[k], sha256=sha(p), bytes=Path(p).stat().st_size) for k, p in outs.items()})


def complete(sd, rsha, inputs, log=print):
    p = Path(sd) / f'{STAGE}.json'
    if not p.exists(): return None
    r = MC.load_json(p).get('receipt') or {}
    if r.get('recipe_sha256') != rsha: raise RuntimeError('completed under another recipe: refused')
    if r.get('inputs') != inputs: raise RuntimeError('completed from other input identities: refused')
    if r.get('code') != code_hashes(): raise RuntimeError('completed under another code identity: refused')
    if set(r.get('outputs', {})) != set(OUTPUTS) or any(e.get('path') != OUTPUTS[k] for k, e in r['outputs'].items()): raise RuntimeError('receipt outputs differ from the registered outputs: refused')
    for k, e in r['outputs'].items():
        q = Path(sd) / e['path']
        if not q.exists() or sha(q) != e['sha256']: raise RuntimeError(f'output {k} is missing or differs from its receipt: refused')
    log(f'{STAGE}: complete (authenticated reuse: recipe, inputs, {len(r["code"])} code files, {len(r["outputs"])} outputs)'); return MC.load_json(p)


def run(recipe, rsha, out, log=print):
    out = Path(out); sd = out / STAGE; sd.mkdir(parents=True, exist_ok=True); t0 = time.time()
    paths, m3 = authenticate_m3(recipe); ref = authenticate_reference(recipe)
    faces, statements = producer_face_map(ref['producer']['reproject_fix']['path'])
    if faces != recipe['apple_faces']: raise RuntimeError('producer APPLE_FACES differs from the recipe: refused')
    order_stmt = parser_order_statement(ref['streetlevel_installed']['parse']['path'])
    inputs = dict(m3=dict(source_manifest_sha256=recipe['m3']['source_manifest_sha256'], consumed=m3), reference=MC.digest(ref))
    rec = complete(sd, rsha, inputs, log)
    if rec is not None: return rec
    A = pd.read_parquet(paths['intake_apple']); O = pd.read_parquet(paths['apple_outcomes']); P = pd.read_parquet(paths['selected_panos']); C = pd.read_parquet(paths['selected_cameras']); B = pd.read_parquet(paths['selected_builds'])
    status = load_status([v['path'] for k, v in sorted(ref['contemporaneous'].items()) if k.startswith('status_')])
    D = associate(A, O, P, C, B, status, faces); camera = MC.load_json(ref['d2_camera']['camera_json']['path'])
    J = pd.read_parquet(paths['apple_provider_join'], columns=['row_identity', 'provider_state']); js = dict(zip(J.row_identity, J.provider_state))
    if len(J) != len(D) or any(js.get(i) != s for i, s in zip(D.row_identity, D.provider_state)): raise RuntimeError('per-crop provider states differ from the accepted m3 Apple join: refused')
    if sorted(set(A.camera_receipt_sha256)) != [ref['d2_camera']['camera_json']['sha256']]: raise RuntimeError('the d2 camera record differs from the one the supplied crop rows bind: refused')
    side = side_camera_report(C, A, camera)
    tmpl = lambda o: tuple(float(C[C.camera_order == o].iloc[0][c]) for c in ('lens_fov_s', 'lens_fov_h', 'lens_cy'))
    syn = synthetic_checks(load_producer(ref['producer']['reproject_fix']['path']), dict(front_back=tmpl(0), side=tmpl(1)))
    miss = missing_inputs(MC.load_json(paths['m3_missing_inputs'])['missing'], D, syn); pf = preflight(D, syn, side, rsha)
    streq = {n: ref['streetlevel_installed'][n]['sha256'] == ref['streetlevel_pinned_m2'][n]['sha256'] for n in ref['streetlevel_installed'] if n in ref['streetlevel_pinned_m2'] and n != 'metadata'}
    refdoc = dict(schema='crop-provenance-reference-v1', identity_class=REFERENCE_CLASS, files=ref, producer_face_map=faces, producer_statements=statements, parser_order_statement=order_stmt,
                  streetlevel_installed_equals_m2_pinned_parser=streq, contemporaneous_records='status shards / done ledger / worklist / pipeline log of the 2026-09-30 run: bound by digest; they record per-crop resolve and donor identity, not code or library versions',
                  historical_identity='unresolved: no contemporaneous producer receipt records code or library versions / hashes; file mtimes are not used as proof')
    outs = {k: sd / v for k, v in OUTPUTS.items()}
    MC.save_parquet(D, outs['association']); MC.save_json(outs['reference'], refdoc); MC.save_json(outs['side_cameras'], side); MC.save_json(outs['synthetic'], syn); MC.save_json(outs['missing_inputs'], miss); MC.save_json(outs['preflight'], pf)
    rec = dict(stage=STAGE, written=MC.now(), recipe_sha256=rsha, association_states=pf['association_states'], fov_states=pf['fov_states'], recovered_crops=pf['recovered_crops'], donor_rows_among_recovered=pf['donor_rows_among_recovered'],
               synthetic_checks_pass=syn['all_pass'], side_camera_comparison=side['comparison'], seconds=round(time.time() - t0, 1))
    rec['receipt'] = _receipt(rsha, inputs, outs, sd); MC.save_json(sd / f'{STAGE}.json', rec)
    log(json.dumps({k: rec[k] for k in ('association_states', 'fov_states', 'recovered_crops', 'donor_rows_among_recovered', 'synthetic_checks_pass')}, default=str)); return rec
