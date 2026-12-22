"""a7: the a6 image pilot's 20 diagnostic crops on the accepted d3 frozen-teacher route, namespace `a6_pilot_v1` (Codex a6 output review: CPU work
released; GPU parity / extraction NOT released until this input adapter has been reviewed).

Stages (recipe pilot_teacher.stage):
  bind               CPU. Authenticate the a6 pilot outputs:
                       * the a6 generation manifest pin;
                       * the pilot_fetch receipt and its outputs;
                       * every crop and canonical sidecar against the receipt-bound crop manifest AND the reviewed a6 frozen copies;
                       * the QC record, and the permanent diagnostic exposure entry.
                     Pack exactly the expected crops, in fixed uid order, into one deterministic tar: USTAR, zero mtime / owner, mode 0444;
                     tmp -> fsync -> rename; a rebuild must be byte-identical. Decode every member in the CONSUMER runtime (attention_pass,
                     scripts/encounter_data/pixel_identity.py = the frozen teacher's pixels.decode) for its pixel digest. Write:
                       * the frozen teacher row contract (encounter_data.teacher.ROW_COLS) plus provenance columns (full canonical sidecar,
                         acquisition / QC / role);
                       * batches of 8 in uid order, and the 3 + 5 consistency batches.
                     Then read every row back through the ACTUAL accepted reader (scripts/cloud/biel/teacher_batches.read_image in the consumer
                     runtime: archive offset / size, JPEG digest, pixel digest, stored dimensions). Writes the input binding; no feature, index or
                     manifest exists before a released extraction.
  camera_diagnostic  CPU, descriptive. Registers a reanalysis exposure entry (no new pixels) under the pilot's root. Then SIFT in the bound runtime
                     (encounter_data.camera.produce_features: the bound decode verified against each row's pixel digest), and the accepted
                     effective-support-v1 essential-matrix matcher (camera.match_pose) on the same-face view pairs of the two captures at each Apple
                     setting. Reports:
                       * the measured yaw vs the yaw predicted by the frozen face cameras (scope face_camera_rotation) and by the heading difference;
                       * the absolute azimuth from the baseline direction (TA reading) vs the frozen forward azimuth;
                       * failed or insufficient matches, kept with their reasons.
                     The two captures of a setting are one capture event (same build, about a second apart): never independent encounters.
  preflight          CPU, read-only, no admission. Everything the GPU stages need: runtime / driver / assets / parity-fixture identities, gate, disk,
                     host memory, card inventory.
  parity, extract    GPU. Refused unless the recipe releases them (gpu_released) AND gpu_gate passes: the pinned preflight authenticates, the
                     execution recipe equals the preflighted recipe except the reviewed execution fields, and the LIVE execution identity
                     (runtime, code, actual assets, gate, accepted identities, bind) equals the preflighted one (review A7-P1). Extract also requires
                     the authenticated pilot_parity stage record of this same contract.
                       * parity = encounter_data.teacher.parity, unchanged (d3 fixture and thresholds, batch 8 vs 3 + 5, interrupt / resume,
                         stale / corrupt refusal), in <out>/pilot_parity, wrapped in a stage record binding preflight, recipe core and identity;
                       * extract = the pilot rows through the same driver / gate / admission under a namespace binding-v2 (input envelope: the pilot
                         3 + 5 batches), a reanalysis exposure entry first, pilot batch consistency, then the namespace trust root (teacher_index.json +
                         manifest.json), consumed only through acquisition.pilot_features.
Every output is development_render_diagnostic: never fit, selection, evaluation, calibration, qualification, campaign or cohort support."""
import hashlib, io, json, math, os, shutil, subprocess, sys, tarfile, tempfile, time
from pathlib import Path
import numpy as np, pandas as pd
from . import common as CO, exposure as EX
from encounter_data import common as EC, camera as CAM, effective as EF, teacher as TE

NAMESPACE = 'a6_pilot_v1'; ROLE = 'development_render_diagnostic'
REPO = CO.SOURCE_ROOT
PIXEL_IDENTITY = REPO / 'scripts/encounter_data/pixel_identity.py'; READER_CHECK = REPO / 'scripts/acquisition/pilot_reader_check.py'
DRIVER_FILES = {'scripts/encounter_data/teacher_driver.py': REPO / 'scripts/encounter_data/teacher_driver.py', 'scripts/biel_visual_graph/teacher_local.py': REPO / 'scripts/biel_visual_graph/teacher_local.py',
                **{f'scripts/cloud/biel/{n}': REPO / 'scripts/cloud/biel' / n for n in ('teacher_engine.py', 'teacher_batches.py', 'teacher_core.py', 'pixels.py', 'common.py')}}
CODE = {**{f'acquisition/{n}': CO.HERE / n for n in ('__init__.py', 'common.py', 'exposure.py', 'pilot_teacher.py', 'pilot_features.py')},
        **{f'encounter_data/{n}': CO.LANE / 'encounter_data' / n for n in ('__init__.py', 'common.py', 'camera.py', 'effective.py', 'teacher.py')},
        **{f'metadata_intake/{n}': CO.LANE / 'metadata_intake' / n for n in ('__init__.py', 'common.py')},   # loaded by the CLI (recipe loader)
        **{f'encounter_field/{n}': CO.LANE / 'encounter_field' / n for n in ('__init__.py', 'common.py')},   # the parity fixture's bundle-index location (preflight; the d3 parity imports the same module)
        'scripts/encounter_data/pixel_identity.py': PIXEL_IDENTITY, 'scripts/acquisition/pilot_reader_check.py': READER_CHECK, **{k: Path(v) for k, v in CAM.FEATURE_CODE.items()}, **DRIVER_FILES}
PACKAGES = ('acquisition', 'metadata_intake', 'encounter_data', 'encounter_field')
BIND_OUT = dict(tar='inputs/a6_pilot_crops.tar', members='members.parquet', pixel_identity='pixel_identity.parquet', rows='rows.parquet', batches='batches.json', batches_partial='batches_partial.json', reader_check='reader_check.json', input_binding='input_binding.json')
CAM_OUT = dict(pairs='pairs.parquet', tilt='tilt.parquet', features_manifest='features_manifest.json', summary='camera_diagnostic_summary.json')
PRE_OUT = dict(report='preflight_report.json')
EXT_OUT = dict(manifest='teacher/manifest.json', teacher_index='teacher/teacher_index.json', consistency='teacher/pilot_batch_consistency.json', binding='teacher/binding.json')
PAR_OUT = dict(parity='teacher/parity/parity.json', binding='teacher/parity/binding.json', fixture_rows='teacher/parity/fixture_rows.parquet', fixture_rows_fresh='teacher/parity/fixture_rows_fresh.parquet', archived='teacher/parity/archived.npz')
S_BIND, S_CAM, S_PRE = CO.Stage('pilot_bind', BIND_OUT, CODE, PACKAGES), CO.Stage('pilot_camera_diagnostic', CAM_OUT, CODE, PACKAGES), CO.Stage('pilot_preflight', PRE_OUT, CODE, PACKAGES)
S_PAR, S_EXT = CO.Stage('pilot_parity', PAR_OUT, CODE, PACKAGES), CO.Stage('pilot_extract', EXT_OUT, CODE, PACKAGES)
EXECUTION_FIELDS = ('stage', 'gpu_released', 'preflight_record', 'parity_record')   # the ONLY recipe fields an execution may differ in from the preflighted recipe (review A7-P1)
TAR_NAME = 'a6_pilot_crops.tar'


class PilotTeacherRefused(RuntimeError): pass
class GPUNotReleased(PilotTeacherRefused): pass


def observation_id(uid): return hashlib.sha256(f'{NAMESPACE}|{uid}'.encode()).hexdigest()


def _atomic(p, data):
    """Write bytes atomically (tmp -> fsync -> rename -> fsync dir); an existing file must already hold exactly these bytes."""
    p = Path(p); p.parent.mkdir(parents=True, exist_ok=True)
    if p.exists():
        if p.read_bytes() != data: raise PilotTeacherRefused(f'{p.name} exists with other bytes: refused (new output root)')
        return
    tmp = p.with_name(p.name + f'.tmp{os.getpid()}')
    with open(tmp, 'wb') as f: f.write(data); f.flush(); os.fsync(f.fileno())
    os.replace(tmp, p); fd = os.open(p.parent, os.O_RDONLY)
    try: os.fsync(fd)
    finally: os.close(fd)


def _atomic_json(p, obj): _atomic(p, (json.dumps(obj, indent=1, sort_keys=True, default=str) + '\n').encode())


def _atomic_parquet(p, df):
    buf = io.BytesIO(); df.to_parquet(buf, index=False); _atomic(p, buf.getvalue())


# ------------------------------------------------------------------------------------------------------------------------ deterministic tar
def build_tar(members):
    """members: [(name, bytes)] in the fixed order. USTAR, zero mtime / uid / gid, empty owner names, mode 0444, regular files only: the same
    members always give the same bytes."""
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode='w', format=tarfile.USTAR_FORMAT) as t:
        for name, data in members:
            ti = tarfile.TarInfo(name); ti.size = len(data); ti.mtime = 0; ti.mode = 0o444; ti.uid = ti.gid = 0; ti.uname = ti.gname = ''; ti.type = tarfile.REGTYPE
            t.addfile(ti, io.BytesIO(data))
    return buf.getvalue()


def tar_members(data):
    """[(name, offset_data, size)] of a tar held in memory, in archive order."""
    with tarfile.open(fileobj=io.BytesIO(data), mode='r:') as t: return [(m.name, int(m.offset_data), int(m.size)) for m in t.getmembers()]


# ------------------------------------------------------------------------------------------------------------------------ authenticated pilot inputs
def authenticate_pilot(recipe):
    """The a6 pilot outputs, authenticated before anything is read from them. Returns dict(kept, sidecars, crops, scope, scope_crops, qc, raw, manifest)."""
    cfg = recipe['pilot_teacher']; src = cfg['source']; G = Path(src['a6_generation']['path'])
    if CO.sha(G / 'source_manifest.json') != src['a6_generation']['source_manifest_sha256']: raise PilotTeacherRefused('the a6 generation manifest differs from its pin: refused')
    gm = CO.load_json(G / 'source_manifest.json')['files']
    for k, e in src.items():
        if isinstance(e, dict) and 'path' in e and 'sha256' in e and k != 'a6_generation' and CO.sha(e['path']) != e['sha256']: raise PilotTeacherRefused(f'pinned input {k} differs from its pin: refused')
    fd = Path(src['pilot_fetch_record']['path']).parent; rec = CO.load_json(src['pilot_fetch_record']['path'])['receipt']
    for k, e in rec['outputs'].items():
        if CO.sha(fd / e['path']) != e['sha256']: raise PilotTeacherRefused(f'pilot_fetch output {k} differs from its receipt: refused')
    if rec['outputs']['crops_manifest']['sha256'] != src['crops_manifest']['sha256'] or gm.get('outputs/pilot_fetch/pilot_fetch.json') != src['pilot_fetch_record']['sha256']: raise PilotTeacherRefused('the crop manifest / fetch record is not the one the reviewed a6 generation froze: refused')
    M = pd.read_parquet(src['crops_manifest']['path']); kept = M[M.dropped == ''].sort_values('uid').reset_index(drop=True)
    if len(kept) != int(cfg['expected_crops']) or kept.uid.duplicated().any(): raise PilotTeacherRefused(f'{len(kept)} kept crops (expected exactly {cfg["expected_crops"]}): refused')
    croot = Path(cfg['crop_root']); crops, sides = {}, {}
    for r in kept.itertuples(index=False):
        f, s = croot / f'{r.uid}.jpg', croot / f'{r.uid}.json'
        if not f.exists() or not s.exists(): raise PilotTeacherRefused(f'crop {r.uid} or its sidecar is missing: refused')
        b, sb = f.read_bytes(), s.read_bytes()
        if hashlib.sha256(b).hexdigest() != r.crop_sha256 or len(b) != int(r.bytes) or hashlib.sha256(sb).hexdigest() != r.sidecar_sha256: raise PilotTeacherRefused(f'crop {r.uid}: bytes / size / sidecar differ from the receipt-bound manifest: refused')
        if gm.get(f'outputs/pilot_fetch/crops/{r.uid}.jpg') != r.crop_sha256 or gm.get(f'outputs/pilot_fetch/crops/{r.uid}.json') != r.sidecar_sha256: raise PilotTeacherRefused(f'crop {r.uid}: differs from the reviewed a6 frozen copy: refused')
        crops[r.uid], sides[r.uid] = b, sb
    scope = CO.load_json(src['scope_json']['path']); Cr = pd.read_parquet(src['scope_crops']['path']).set_index('uid')
    qc = {c['uid']: c for c in CO.load_json(src['qc_record']['path'])['crops']}
    if set(qc) != set(kept.uid) or set(Cr.index) != set(kept.uid): raise PilotTeacherRefused('the QC record / scope crops do not cover exactly the kept crops: refused')
    raw = pd.read_parquet(src['screen_candidates']['path'], columns=['capture_key', 'raw_yaw', 'raw_pitch', 'raw_roll']).drop_duplicates('capture_key').set_index('capture_key')
    H = EX.open_history(recipe['exposure_history'])
    try: ent = {e['name']: e for e in H.entries()}.get(cfg['exposure_entry'])
    finally: H.__exit__()
    if ent is None or ent.get('role') != ROLE or set(ent['captures']) != {c['capture_key'] for c in scope['captures']}: raise PilotTeacherRefused('the permanent diagnostic exposure entry of the pilot is not in the validated history: refused')
    return dict(kept=kept, crops=crops, sidecars=sides, scope=scope, scope_crops=Cr, qc=qc, raw=raw, exposure=ent, manifest=gm)


def _metadata(cap, crow, sc, raw):
    """metadata_json of one crop in the later-rows key style. Apple: own recorded rig orientation (resolve = metadata: the capture's own tile record;
    pinned-parser heading / pitch / roll, radians, with the raw tile values) -> the teacher's recorded gravity. Google: the refreshed record's
    provider orientation, labelled unvalidated (the frozen engine derives no Google gravity from metadata)."""
    it = crow['image_type']; m = dict(pano_id=str(crow['pano']), provider=crow['provider'], suffix=crow['suffix'], crop_version=2, fov_variant=crow['fov_variant'], fov_deg={it: float(crow['fov_deg'])}, image_uid=crow.name, capture_key=cap['capture_key'],
                                    capture_date=cap.get('captured_at'), lv95=[float(cap['e']), float(cap['n'])], canonical_sidecar_sha256=hashlib.sha256(sc).hexdigest())
    if crow['provider'] == 'apple':
        rr = raw.loc[cap['capture_key']]
        m.update(resolve='metadata', pano_orientation=dict(heading=float(cap['heading_rad']), pitch=float(cap['pitch_rad']), roll=float(cap['roll_rad']), raw_orientation=[float(rr.raw_yaw), float(rr.raw_pitch), float(rr.raw_roll)]), face=int(crow['face']))
    else:
        cam = json.loads(crow['camera']); m.update(yaw_rad=float(cam['yaw_rad']), provider_orientation=dict(heading=float(cap['heading_rad']), pitch=float(cap['pitch_rad']), roll=float(cap['roll_rad']), source='google_photometa_provider_orientation_unvalidated (refreshed record)'))
    return json.dumps(m, sort_keys=True, allow_nan=False)


def _consumer(cfg, script, args, timeout):
    """Run a script in the pinned consumer runtime (CPU only); its last JSON line is returned."""
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='2', PYTHONDONTWRITEBYTECODE='1')
    try: p = subprocess.run([cfg['teacher']['runtime_python'], str(script), *map(str, args)], capture_output=True, text=True, timeout=timeout, env=env)
    except subprocess.TimeoutExpired: raise PilotTeacherRefused(f'{Path(script).name} did not answer within {timeout} s in the consumer runtime (liveness failure): refused')
    if p.returncode: raise PilotTeacherRefused(f'{Path(script).name} failed in the consumer runtime: {p.stderr[-800:]}')
    return json.loads([l for l in p.stdout.splitlines() if l.startswith('{')][-1])


def bind_inputs(recipe):
    cfg = recipe['pilot_teacher']; return dict(namespace=NAMESPACE, role=ROLE, source={k: (v if not isinstance(v, dict) else {kk: vv for kk, vv in v.items() if kk in ('path', 'sha256', 'source_manifest_sha256')}) for k, v in cfg['source'].items()},
                                               crop_root=cfg['crop_root'], expected_crops=int(cfg['expected_crops']), exposure_entry=cfg['exposure_entry'], runtime_python=cfg['teacher']['runtime_python'], batch=int(cfg['teacher']['batch']), tar=TAR_NAME)


def run_bind(recipe, rsha, out, log=print):
    sd = Path(out) / S_BIND.name; sd.mkdir(parents=True, exist_ok=True); CO.import_closure(CODE, PACKAGES); cfg = recipe['pilot_teacher']; inputs = bind_inputs(recipe)
    P = authenticate_pilot(recipe)   # every reuse re-authenticates the pilot inputs as well
    rec = S_BIND.complete(sd, rsha, inputs, log)
    if rec is not None:
        data = (sd / BIND_OUT['tar']).read_bytes(); rows = pd.read_parquet(sd / BIND_OUT['rows'])
        for r in rows.itertuples(index=False):
            if hashlib.sha256(data[int(r.payload_offset):int(r.payload_offset) + int(r.payload_size)]).hexdigest() != P['kept'].set_index('uid').crop_sha256[r.uid]: raise PilotTeacherRefused(f'bound tar member {r.uid} differs from the authenticated crop: refused')
        return rec
    kept = P['kept']; uids = kept.uid.tolist()
    data = build_tar([(f'{u}.jpg', P['crops'][u]) for u in uids]); mem = tar_members(data)
    if [m[0] for m in mem] != [f'{u}.jpg' for u in uids] or any(data[o:o + s] != P['crops'][u] for (n, o, s), u in zip(mem, uids)): raise PilotTeacherRefused('the tar member table does not reproduce the crops in uid order: refused')
    _atomic(sd / BIND_OUT['tar'], data)   # an existing tar must be byte-identical (resume)
    tar = sd / BIND_OUT['tar']; M = pd.DataFrame([dict(uid=u, member=n, offset_data=o, size=s, jpeg_sha256=hashlib.sha256(P['crops'][u]).hexdigest()) for (n, o, s), u in zip(mem, uids)]); _atomic_parquet(sd / BIND_OUT['members'], M)
    with tempfile.TemporaryDirectory(prefix='pix_', dir=str(sd)) as td:   # consumer-runtime decode of every member (the frozen teacher's pixels.decode)
        items = Path(td) / 'items.parquet'; pd.DataFrame(dict(member=M.member, archive_path=str(tar), offset_data=M.offset_data, size=M['size'])).to_parquet(items, index=False)
        res = _consumer(cfg, PIXEL_IDENTITY, ['--items', items, '--out', Path(td) / 'pix.parquet', '--workers', 2], 300); PX = pd.read_parquet(Path(td) / 'pix.parquet')
    PX = PX.set_index('member').reindex(M.member).reset_index()
    if not PX.decode_ok.all() or (PX.jpeg_sha256.values != M.jpeg_sha256.values).any() or not ((PX.width == 518) & (PX.height == 518)).all(): raise PilotTeacherRefused(f'consumer-runtime decode failed or differs: {PX[~PX.decode_ok].decode_error.tolist()[:3]}')
    sys.path.insert(0, str(REPO / 'scripts/cloud/biel')); import pixels as PXL, PIL   # the orchestrator runtime's decode, recorded as evidence only (the binding uses the consumer's)
    orch = [hashlib.sha256(PXL.decode(P['crops'][u])[0].tobytes()).hexdigest() for u in uids]
    PX['orchestrator_pixel_sha256'] = orch; PX['orchestrator_equal'] = PX.pixel_sha256.values == np.asarray(orch); _atomic_parquet(sd / BIND_OUT['pixel_identity'], PX)
    caps = {c['capture_key']: c for c in P['scope']['captures']}; Cr = P['scope_crops']; rows = []
    for (n, o, s), u, px in zip(mem, uids, PX.itertuples(index=False)):
        crow = Cr.loc[u]; cap = caps[crow['capture_key']]; sc = P['sidecars'][u]; q = P['qc'][u]; mr = kept.set_index('uid').loc[u]
        rows.append(dict(observation_id=observation_id(u), pixel_sha256=px.pixel_sha256, jpeg_sha256=px.jpeg_sha256, generation=NAMESPACE, source=crow['provider'], provider=crow['provider'], image_type=crow['image_type'], provider_view=f'{crow["suffix"]}.{crow["image_type"]}',
                         fov_source='archive_manifest', stored_hfov_deg=float(crow['fov_deg']), stored_width=int(px.width), stored_height=int(px.height), metadata_json=_metadata(cap, crow, sc, P['raw']), payload_archive=TAR_NAME, payload_offset=int(o), payload_size=int(s),
                         reference_camera_json=None, reference_pixel_sha256=None,
                         uid=u, namespace=NAMESPACE, role=ROLE, capture_key=crow['capture_key'], pano_id=str(crow['pano']), plan_id=cap['plan_id'], new_component=cap['new_component'], face=int(crow['face']) if crow['face'] == crow['face'] else -1, suffix=crow['suffix'],
                         crop_sha256=mr.crop_sha256, sidecar_sha256=mr.sidecar_sha256, sidecar_json=sc.decode(), producer_qc_flags=str(mr.qc_flags), qc_observations=json.dumps(q['observations']), exposure_entry=cfg['exposure_entry'],
                         acquisition=json.dumps(dict(a6_generation=cfg['source']['a6_generation']['source_manifest_sha256'], pilot_fetch_record=cfg['source']['pilot_fetch_record']['sha256'], crops_manifest=cfg['source']['crops_manifest']['sha256'], execution_record=cfg['source']['execution_record']['sha256'], qc_record=cfg['source']['qc_record']['sha256']), sort_keys=True)))
    R = pd.DataFrame(rows); assert list(R.columns[:len(TE.ROW_COLS)]) == TE.ROW_COLS
    ids = R.observation_id.tolist(); B = int(cfg['teacher']['batch']); batches = [ids[i:i + B] for i in range(0, len(ids), B)]; partial = [ids[:3], ids[3:8]]
    _atomic_parquet(sd / BIND_OUT['rows'], R); _atomic_json(sd / BIND_OUT['batches'], batches); _atomic_json(sd / BIND_OUT['batches_partial'], partial)
    chk = _consumer(cfg, READER_CHECK, ['--rows', sd / BIND_OUT['rows'], '--images-root', sd / 'inputs', '--out', sd / 'reader_check.tmp.json'], 300)
    rc = CO.load_json(sd / 'reader_check.tmp.json'); os.remove(sd / 'reader_check.tmp.json')
    if not rc['all_ok'] or rc['rows'] != len(R) or [x['observation_id'] for x in rc['per_row']] != ids: raise PilotTeacherRefused(f'the accepted reader refused bound rows: {[x for x in rc["per_row"] if not x["ok"]][:3]}')
    _atomic_json(sd / BIND_OUT['reader_check'], rc)
    ib = dict(schema='a7-pilot-input-binding-v1', namespace=NAMESPACE, role=ROLE, exposure_entry=cfg['exposure_entry'], rows=len(R), uid_order=uids, observation_ids=ids,
              rows_parquet_sha256=CO.sha(sd / BIND_OUT['rows']), batches_sha256=CO.sha(sd / BIND_OUT['batches']), batches_partial_sha256=CO.sha(sd / BIND_OUT['batches_partial']),
              tar=dict(path=BIND_OUT['tar'], sha256=CO.sha(tar), bytes=tar.stat().st_size, members=len(mem), format='USTAR, mtime 0, uid / gid 0, mode 0444, uid order'), images_root=str(sd / 'inputs'), payload_archive=TAR_NAME,
              members_sha256=CO.sha(sd / BIND_OUT['members']), pixel_identity_sha256=CO.sha(sd / BIND_OUT['pixel_identity']), consumer_decoder=res['decoder'], reader=dict(script='scripts/cloud/biel/teacher_batches.read_image', check_sha256=CO.sha(sd / BIND_OUT['reader_check']), decoder=rc['decoder'], all_ok=True),
              orchestrator_decode=dict(pillow=PIL.__version__, equal_to_consumer=int(PX.orchestrator_equal.sum()), of=len(PX), statement='evidence only; the binding and the teacher use the consumer runtime digest'),
              provenance={k: {kk: vv for kk, vv in v.items() if kk in ('path', 'sha256', 'source_manifest_sha256')} for k, v in cfg['source'].items() if isinstance(v, dict)},
              statement='input binding only: no teacher feature, index or manifest exists for this namespace before a reviewed, released extraction')
    _atomic_json(sd / BIND_OUT['input_binding'], ib)
    rec = S_BIND.write(sd, rsha, inputs, dict(summary=dict(rows=len(R), batches=len(batches), tar_sha256=ib['tar']['sha256'], consumer_pillow=res['decoder'].get('pillow'), orchestrator_equal=ib['orchestrator_decode']['equal_to_consumer'], reader_all_ok=True)), log)
    log(json.dumps(rec['summary'])); return rec


# ------------------------------------------------------------------------------------------------------------------------ authenticated bind record
def bound(cfg):
    """The pinned bind record and its outputs (digests per its receipt; the receipt's code must be this code)."""
    p = Path(cfg['bind_record']['path'])
    if not p.exists() or CO.sha(p) != cfg['bind_record']['sha256']: raise PilotTeacherRefused('the pilot bind record is missing or differs from its pin: refused')
    r = CO.load_json(p)['receipt']
    if r['code'] != CO.code_hashes(CODE): raise PilotTeacherRefused('the pilot bind record was produced by other code: refused')
    out = {}
    for k, e in r['outputs'].items():
        f = p.parent / e['path']
        if not f.exists() or CO.sha(f) != e['sha256']: raise PilotTeacherRefused(f'bind output {k} differs from its receipt: refused')
        out[k] = f
    return out, r


# ------------------------------------------------------------------------------------------------------------------------ camera diagnostic (descriptive)
def _wrap(a): return float((a + 180.0) % 360.0 - 180.0)


def _az(R): fw = np.asarray(R)[:, 2]; return float(math.degrees(math.atan2(fw[0], fw[2])))   # clockwise azimuth of the camera optical axis in world (east, down, north)


def camera_entry(cfg, b, caps, units, closure):
    keys = sorted(caps); tid = CO.digest(dict(namespace=NAMESPACE, stage='camera_diagnostic', rows=b['rows_parquet_sha256'], matcher=EF.VERSION, captures=keys))
    return dict(schema='a1-exposure-entry-v1', name=f'pilot_a7_camdiag_{tid[:16]}', test_identity=tid, mode='reanalysis', reanalysis_of=cfg['exposure_entry'], new_pixel_reads=False, captures=keys, views=4 * len(keys), units=sorted(units),
                cohorts={ROLE: keys}, closure=closure, role=ROLE)


def run_camera(recipe, rsha, out, log=print):
    sd = Path(out) / S_CAM.name; sd.mkdir(parents=True, exist_ok=True); CO.import_closure(CODE, PACKAGES); cfg = recipe['pilot_teacher']; files, brec = bound(cfg)
    eff = EF.settings(cfg['camera_diagnostic']['effective']); seed = int(cfg['camera_diagnostic']['seed'])
    inputs = dict(bind_record=cfg['bind_record']['sha256'], effective=eff, seed=seed, scope_crops=cfg['source']['scope_crops']['sha256'], scope_json=cfg['source']['scope_json']['sha256'], exposure_entry=cfg['exposure_entry'])
    rec = S_CAM.complete(sd, rsha, inputs, log)
    b = CO.load_json(files['input_binding']); R = pd.read_parquet(files['rows']); A = R[R.provider == 'apple'].copy(); scope = CO.load_json(cfg['source']['scope_json']['path']); Cr = pd.read_parquet(cfg['source']['scope_crops']['path']).set_index('uid')
    caps = {c['capture_key']: c for c in scope['captures'] if c['provider'] == 'apple'}; units = {u for c in caps.values() for u in c['units']}
    H = EX.open_history(recipe['exposure_history'])
    try:
        root = {e['name']: e for e in H.entries()}[cfg['exposure_entry']]; entry = camera_entry(cfg, b, caps, units, root['closure'])
        if rec is not None: EX.require_registered(H, entry['test_identity'], entry['units']); return rec
        got, how, hits = EX.register(H, entry); log(f'exposure: {how} {entry["name"]} (reanalysis of {cfg["exposure_entry"]}, no new pixels; shared root with {hits})')
    finally: H.__exit__()
    images_root = Path(b['images_root'])
    items = [dict(key=r.observation_id, archive_path=str(images_root / r.payload_archive), offset_data=int(r.payload_offset), size=int(r.payload_size), expected_pixel_sha256=r.pixel_sha256, fov_deg=float(r.stored_hfov_deg),
                  face_name=CAM.FACE_NAME[int(r.face)], pitch=float(caps[r.capture_key]['pitch_rad']), roll=float(caps[r.capture_key]['roll_rad'])) for r in A.itertuples(index=False)]
    have, prec = CAM.produce_features(items, sd / 'features', workers=2, log=log)
    fm = dict(binding=prec['binding'], shards={f.name: dict(npz=CO.sha(f), sidecar=CO.sha(CAM.sidecar_path(f))) for f in sorted((sd / 'features').glob('features_*.npz'))}); _atomic_json(sd / CAM_OUT['features_manifest'], fm)
    F = CAM.Features(sd / 'features', [it['key'] for it in items], identities={it['key']: CAM.item_identity(it) for it in items}, binding=prec['binding'], store=fm)
    pairs = []
    for pid in sorted({c['plan_id'] for c in caps.values()}):
        ks = sorted(k for k, c in caps.items() if c['plan_id'] == pid)
        if len(ks) != 2: raise PilotTeacherRefused(f'setting {pid} holds {len(ks)} Apple captures (the diagnostic is defined for the two-capture pairs): refused')
        ca, cb = caps[ks[0]], caps[ks[1]]; dE, dN = cb['e'] - ca['e'], cb['n'] - ca['n']; base = float(math.hypot(dE, dN)); phi = float(math.degrees(math.atan2(dE, dN)))
        for face in range(4):
            ra = A[(A.capture_key == ks[0]) & (A.face == face)].iloc[0]; rb = A[(A.capture_key == ks[1]) & (A.face == face)].iloc[0]
            m = CAM.match_pose(F[ra.observation_id], F[rb.observation_id], float(ra.stored_hfov_deg), float(rb.stored_hfov_deg), seed=seed, eff=eff)
            Ra, Rb = np.array(json.loads(Cr.loc[ra.uid, 'face_camera_rotation'])), np.array(json.loads(Cr.loc[rb.uid, 'face_camera_rotation'])); Rab = Rb.T @ Ra
            pred = CAM.yaw_of(Rab); head = _wrap(-(math.degrees(cb['heading_rad']) - math.degrees(ca['heading_rad'])))
            row = dict(plan_id=pid, capture_a=ks[0], capture_b=ks[1], face=face, face_name=CAM.FACE_NAME[face], uid_a=ra.uid, uid_b=rb.uid, observation_a=ra.observation_id, observation_b=rb.observation_id, baseline_m=base, bearing_ab_deg=phi,
                       dt_s=abs(pd.Timestamp(cb['captured_at']) - pd.Timestamp(ca['captured_at'])).total_seconds(), predicted_yaw_face_cameras_deg=pred, predicted_yaw_heading_only_deg=head,
                       recorded_az_a_deg=_az(Ra), recorded_az_b_deg=_az(Rb), qc_a=ra.qc_observations, qc_b=rb.qc_observations, independence='none: one capture event (same build, seconds apart)', **m)
            if m['ok']:
                row.update(yaw_residual_face_cameras_deg=_wrap(m['yaw_deg'] - pred), yaw_residual_heading_only_deg=_wrap(m['yaw_deg'] - head))
                if cfg['camera_diagnostic']['baseline_m'][0] <= base <= cfg['camera_diagnostic']['baseline_m'][1]:
                    az_a = _wrap(phi - math.degrees(math.atan2(m['cx'], m['cz']))); az_b = _wrap(phi + 180.0 - math.degrees(math.atan2(m['cbx'], m['cbz'])))
                    row.update(measured_az_a_deg=az_a, measured_az_b_deg=az_b, az_residual_a_deg=_wrap(az_a - row['recorded_az_a_deg']), az_residual_b_deg=_wrap(az_b - row['recorded_az_b_deg']), azimuth_reading='TA (baseline direction)')
                else: row['azimuth_reading'] = f'not read: baseline {base:.1f} m outside {cfg["camera_diagnostic"]["baseline_m"]}'
            pairs.append(row)
    Pf = pd.DataFrame(pairs); _atomic_parquet(sd / CAM_OUT['pairs'], Pf)
    T = pd.DataFrame([dict(observation_id=k, uid=A.set_index('observation_id').uid[k], capture_key=A.set_index('observation_id').capture_key[k], face=int(A.set_index('observation_id').face[k]), **F.tilt[k]) for k in A.observation_id if k in F.tilt]); _atomic_parquet(sd / CAM_OUT['tilt'], T)
    okp = Pf[Pf.ok]
    def st(c): v = okp[c].dropna().abs() if c in okp else pd.Series(dtype=float); return dict(n=int(len(v)), median_abs=float(v.median()) if len(v) else None, max_abs=float(v.max()) if len(v) else None)
    summ = dict(schema='a7-pilot-camera-diagnostic-v1', kind='descriptive camera-geometry diagnostic; no threshold, no qualification, no validation, no independent encounter', exposure_entry=entry['name'], matcher=dict(version=EF.VERSION, settings=eff, seed=seed),
                pairs=len(Pf), matched=int(Pf.ok.sum()), failed={str(k): int(v) for k, v in Pf[~Pf.ok].reason.value_counts().items()}, yaw_residual_face_cameras=st('yaw_residual_face_cameras_deg'), yaw_residual_heading_only=st('yaw_residual_heading_only_deg'),
                az_residual_a=st('az_residual_a_deg'), az_residual_b=st('az_residual_b_deg'), tilt=dict(apple_crops=int(len(T)), estimated=int(T.est_ok.sum()) if len(T) else 0),
                features=dict(produced=prec['produced'], reused=prec['reused'], runtime=prec['runtime']), statement='the two captures at each Apple setting are one capture event (same build, seconds apart); same-face view pairs only; they are never independent encounters and stay development_render_diagnostic')
    _atomic_json(sd / CAM_OUT['summary'], summ)
    rec = S_CAM.write(sd, rsha, inputs, dict(summary={k: summ[k] for k in ('pairs', 'matched', 'failed', 'yaw_residual_face_cameras', 'az_residual_a')}), log); log(json.dumps(rec['summary'], default=str)); return rec


# ------------------------------------------------------------------------------------------------------------------------ preflight (read-only)
def _meminfo():
    m = {}
    for l in Path('/proc/meminfo').read_text().splitlines():
        k, v = l.split(':', 1); m[k] = int(v.split()[0]) * 1024
    return m


def _cards():
    q = subprocess.run(['nvidia-smi', '--query-gpu=index,uuid,name,memory.used,memory.total', '--format=csv,noheader,nounits'], capture_output=True, text=True, timeout=60)
    a = subprocess.run(['nvidia-smi', '--query-compute-apps=gpu_uuid,pid,used_memory', '--format=csv,noheader,nounits'], capture_output=True, text=True, timeout=60)
    cards = [dict(zip(('index', 'uuid', 'name', 'memory_used_mib', 'memory_total_mib'), [x.strip() for x in l.split(',')])) for l in q.stdout.strip().splitlines() if l.strip()]
    apps = [dict(zip(('gpu_uuid', 'pid', 'used_mib'), [x.strip() for x in l.split(',')])) for l in a.stdout.strip().splitlines() if l.strip()]
    for c in cards: c['compute_apps'] = [x for x in apps if x['gpu_uuid'] == c['uuid']]; c['uuid_lock'] = str(REPO / f'v2_data/.biel_field_gpu_{c["uuid"]}.lock'); c['uuid_lock_exists'] = Path(c['uuid_lock']).exists()
    return cards


def run_preflight(recipe, rsha, out, log=print):
    """Every condition of the GPU stages, checked read-only (no card admission, no lock taken, no CUDA context). The report is the evidence the
    reviewer needs to release parity / extraction; it releases nothing itself."""
    sd = Path(out) / S_PRE.name; sd.mkdir(parents=True, exist_ok=True); CO.import_closure(CODE, PACKAGES); cfg = recipe['pilot_teacher']; t = cfg['teacher']; files, brec = bound(cfg)
    inputs = dict(bind_record=cfg['bind_record']['sha256'], teacher=t, d3_recipe=cfg['d3_recipe'], d3_generation=cfg['d3_generation'], accepted_binding=cfg['accepted_binding'], recipe_core_sha256=CO.digest(recipe_core(recipe)))
    rec = S_PRE.complete(sd, rsha, inputs, log)
    if rec is not None: return rec
    ident = execution_identity(cfg, files); checks = []
    def chk(name, ok, **kw): checks.append(dict(check=name, ok=bool(ok), **kw))
    d3 = CO.load_json(cfg['d3_recipe']['path']); chk('teacher section equals the accepted d3 recipe', CO.sha(cfg['d3_recipe']['path']) == cfg['d3_recipe']['sha256'] and d3['teacher'] == t, d3_recipe_sha256=cfg['d3_recipe']['sha256'])
    acc = CO.load_json(cfg['accepted_binding']['path']); chk('accepted extraction binding pinned', CO.sha(cfg['accepted_binding']['path']) == cfg['accepted_binding']['sha256'], path=cfg['accepted_binding']['path'])
    rt = TE.runtime_identity(dict(teacher=t)); chk('consumer runtime identity equals the accepted extraction runtime', rt == acc.get('runtime'), runtime=rt, accepted=acc.get('runtime'))
    d3m = CO.load_json(Path(cfg['d3_generation']['path']) / 'source_manifest.json')['files'] if CO.sha(Path(cfg['d3_generation']['path']) / 'source_manifest.json') == cfg['d3_generation']['source_manifest_sha256'] else {}
    dc = TE.driver_code_identity(); want = {k: d3m.get(f'source/{k}', acc.get('code', {}).get(k)) for k in dc}   # the d3-frozen copy where d3 froze the file (the fail-closed driver), else the accepted extraction's code
    diff = sorted(k for k in dc if dc[k] != want[k]); chk('driver / admission / engine / reader code equals the accepted code (d3 frozen driver; d1a extraction engine / admission / reader)', bool(d3m) and not diff, differs=diff, code=dc, accepted_from={k: ('d3 generation' if f'source/{k}' in d3m else 'd1a extraction binding') for k in dc})
    mirror = Path(t['assets_mirror']); chk('teacher assets mirror identity', (mirror / 'assets.json').exists() and CO.sha(mirror / 'assets.json') == t['assets_json_sha256'] and (mirror.parent / 'teacher_assets_mirror_verified.json').exists(), assets_json_sha256=t['assets_json_sha256'])
    from encounter_field.common import BUNDLE_INDEX
    chk('d3 parity fixture inputs present (r4 views, images ledger, bundle copy, bundle index)', all(Path(p).exists() for p in (EC.R4 / 'views.parquet', EC.IMAGES, EC.BUNDLE, BUNDLE_INDEX)), r4_views=str(EC.R4 / 'views.parquet'), images=str(EC.IMAGES), bundle=str(EC.BUNDLE), bundle_index=str(BUNDLE_INDEX))
    chk('central RAM gate present', TE.GATE.exists(), gate=str(TE.GATE), gate_sha256=CO.sha(TE.GATE), host_gate_gb=t['host_gate_gb'], mem_reserve_gib=t['mem_reserve_gib'])
    mi = _meminfo(); chk('host memory available above the gate', mi['MemAvailable'] / 1e9 >= float(t['host_gate_gb']), mem_available_gb=round(mi['MemAvailable'] / 1e9, 1), gate_gb=t['host_gate_gb'], statement='re-checked by the gate at launch')
    per = cfg['forecast']['bytes_per_image']; need = per * (int(cfg['expected_crops']) + 3 * 32 + 8 + 16) + float(t['disk_reserve_gb']) * 1e9; free = shutil.disk_usage(out).free; chk('disk: forecast outputs plus the reserve fit', free > need, free_gb=round(free / 1e9, 1), need_gb=round(need / 1e9, 2))
    cards = _cards(); pref = [c for c in cards if int(c['index']) in t['cards_preferred']]; chk('preferred card present (admission by teacher_local.admit at launch: UUID lock, no national unit, no compute process, host reserve)', bool(pref), cards=cards, preferred=t['cards_preferred'])
    chk('GPU stages released by review', cfg.get('gpu_released') is True, gpu_released=cfg.get('gpu_released'), statement='expected false until review releases the GPU stages')
    chk('execution identity recorded and consistent with the pins (runtime, driver / pilot code, actual assets, gate, d3, accepted binding, bind, input binding, teacher)', ident['assets_json_sha256_actual'] == t['assets_json_sha256'] and ident['runtime'] == acc.get('runtime') and ident['bind_record_sha256'] == cfg['bind_record']['sha256'] and ident['teacher_sha256'] == CO.digest(t), execution_identity_sha256=CO.digest(ident))
    rep = dict(schema='a8-pilot-preflight-v1', at=CO.now(), checks=checks, ready_except_release=all(c['ok'] for c in checks if c['check'] != 'GPU stages released by review'), released=cfg.get('gpu_released') is True,
               execution_identity=ident, execution_identity_sha256=CO.digest(ident), recipe_core=recipe_core(recipe), recipe_core_sha256=CO.digest(recipe_core(recipe)), allowed_execution_differences=list(EXECUTION_FIELDS),
               statement='an execution may differ from this recipe only in the allowed fields; the gate recomputes the execution identity and requires equality before any driver call or admission',
               plan=dict(parity='encounter_data.teacher.parity unchanged, root <out>/pilot_parity, wrapped in the pilot_parity stage record (32 archived rows x 2 contracts, batch 8 vs 3 + 5, interrupt / resume, stale / corrupt)', extract=f'{cfg["expected_crops"]} pilot rows in {len(CO.load_json(files["batches"]))} batches + the 3 + 5 consistency batches, namespace {NAMESPACE}',
                         gpu_minutes_estimate='a few (d3 parity ~ 64 + 32 rows; the pilot 20 + 8 rows)', launch='scripts/acquisition/make_pilot_execution_recipe.py writes each execution recipe (only the reviewed fields differ); run_acquisition.py --recipe <parity execution recipe> --out <out> pilot_teacher, then the extract execution recipe pinning the pilot_parity record'))
    _atomic_json(sd / PRE_OUT['report'], rep); rec = S_PRE.write(sd, rsha, inputs, dict(summary=dict(ready_except_release=rep['ready_except_release'], released=rep['released'], failed=[c['check'] for c in checks if not c['ok']], execution_identity_sha256=rep['execution_identity_sha256'], recipe_core_sha256=rep['recipe_core_sha256'])), log); log(json.dumps(rec['summary'])); return rec


# ------------------------------------------------------------------------------------------------------------------------ GPU stages (gated)
def recipe_core(recipe):
    """Everything of a pilot-teacher recipe an execution must NOT change: the whole pilot_teacher section except EXECUTION_FIELDS, plus the exposure
    history location (its pinned prefix may advance between recipes; the history is validated on open)."""
    cfg = recipe['pilot_teacher']; h = recipe['exposure_history']
    return dict(pilot_teacher={k: v for k, v in sorted(cfg.items()) if k not in EXECUTION_FIELDS}, exposure_history=dict(root=h['root'], anchors=list(h['anchors'])))


def _assets_sha(t):
    f = Path(t['assets_mirror']) / 'assets.json'; return CO.sha(f) if f.exists() else None


def execution_identity(cfg, files):
    """The executable identity a GPU stage runs under, recomputed from the live system (not from the recipe): the pinned consumer runtime (queried),
    the driver / admission / engine / reader code, this adapter's code, the ACTUAL teacher assets in the mirror, the RAM gate script, the accepted d3
    recipe / generation and extraction binding, the bind record, the input binding, and the teacher section."""
    t = cfg['teacher']; return dict(runtime=TE.runtime_identity(dict(teacher=t)), driver_code=TE.driver_code_identity(), pilot_code=CO.code_hashes(CODE), assets_json_sha256_actual=_assets_sha(t),
                                    assets_verified_receipt=(Path(t['assets_mirror']).parent / 'teacher_assets_mirror_verified.json').exists(), gate_sha256=CO.sha(TE.GATE), d3_recipe_sha256=CO.sha(cfg['d3_recipe']['path']),
                                    d3_generation_manifest_sha256=CO.sha(Path(cfg['d3_generation']['path']) / 'source_manifest.json'), accepted_binding_sha256=CO.sha(cfg['accepted_binding']['path']), bind_record_sha256=CO.sha(cfg['bind_record']['path']),
                                    input_binding_sha256=CO.sha(files['input_binding']), teacher_sha256=CO.digest(t))


def preflighted(cfg):
    """The pinned preflight record, authenticated: digest pin, produced by this code, outputs per its receipt, and passed (except the release flag)."""
    pin = cfg.get('preflight_record') or {}; pp = Path(pin.get('path', ''))
    if not pin or not pp.exists() or CO.sha(pp) != pin['sha256']: raise PilotTeacherRefused('the preflight record is missing or differs from its pin: refused')
    pr = CO.load_json(pp); r = pr['receipt']
    if r['code'] != CO.code_hashes(CODE): raise PilotTeacherRefused('the preflight record was produced by other code: refused (stale preflight)')
    for k, e in r['outputs'].items():
        if CO.sha(pp.parent / e['path']) != e['sha256']: raise PilotTeacherRefused(f'preflight output {k} differs from its receipt: refused')
    rep = CO.load_json(pp.parent / r['outputs']['report']['path'])
    if not rep.get('ready_except_release') or 'execution_identity' not in rep or 'recipe_core_sha256' not in rep: raise PilotTeacherRefused(f'the pinned preflight did not pass or records no execution identity: {pr["summary"].get("failed")}')
    return pr, rep


def gpu_gate(recipe):
    """Review A7-P1: a GPU stage runs only under the exact configuration the authenticated preflight checked.
      1. released (gpu_released true);
      2. the pinned preflight: this code, outputs per receipt, passed;
      3. the execution recipe equals the preflighted recipe except the reviewed execution fields (stage, gpu_released, the preflight pin, and for
         extract the parity pin): any changed teacher / resource / bind / source / output / exposure setting refuses, with the differing keys;
      4. the bind record authenticates and is the one the preflight checked;
      5. the live execution identity (runtime, code, actual assets, gate, d3 / accepted identities, bind, input binding, teacher) equals the identity
         recorded at preflight.
    Everything happens before any admission or driver invocation. Returns (bind files, preflight report, live identity)."""
    cfg = recipe['pilot_teacher']
    if cfg.get('gpu_released') is not True: raise GPUNotReleased('GPU parity / extraction of the pilot is not released by review: refused before any admission or driver invocation')
    if cfg.get('stage') not in ('parity', 'extract'): raise PilotTeacherRefused(f'stage {cfg.get("stage")!r} is not a GPU stage: refused')
    if cfg['stage'] == 'parity' and cfg.get('parity_record') is not None: raise PilotTeacherRefused('a parity execution carries no parity record: refused')
    pr, rep = preflighted(cfg); core = recipe_core(recipe)
    if CO.digest(core) != rep['recipe_core_sha256'] or CO.digest(core) != pr['receipt']['inputs'].get('recipe_core_sha256'):
        pre = rep['recipe_core']['pilot_teacher']; cur = core['pilot_teacher']; diff = sorted(k for k in set(pre) | set(cur) if pre.get(k) != cur.get(k)); sub = []
        for k in diff:
            if isinstance(pre.get(k), dict) and isinstance(cur.get(k), dict): sub += [f'{k}.{kk}' for kk in sorted(set(pre[k]) | set(cur[k])) if pre[k].get(kk) != cur[k].get(kk)]
            else: sub.append(k)
        if rep['recipe_core']['exposure_history'] != core['exposure_history']: sub.append('exposure_history')
        raise PilotTeacherRefused(f'the execution recipe differs from the preflighted recipe beyond the reviewed execution fields {list(EXECUTION_FIELDS)}: {sub}: refused (re-run the preflight for a changed configuration)')
    files, brec = bound(cfg)
    if pr['receipt']['inputs']['bind_record'] != cfg['bind_record']['sha256']: raise PilotTeacherRefused('the bind record differs from the one the preflight checked: refused')
    live = execution_identity(cfg, files)
    if live != rep['execution_identity']:
        diff = sorted(k for k in set(live) | set(rep['execution_identity']) if live.get(k) != rep['execution_identity'].get(k))
        raise PilotTeacherRefused(f'the live execution identity differs from the preflighted identity in {diff}: refused before admission (re-run the preflight)')
    return files, rep, live


def pilot_binding(cfg, rsha, files, b, live):
    t = cfg['teacher']; return dict(dataset=NAMESPACE, role=ROLE, recipe_sha256=rsha, assets_json_sha256=t['assets_json_sha256'], code=live['driver_code'], batch=int(t['batch']), moge_batch=int(t['moge_batch']), cpu_workers=int(t['cpu_workers']), layers=TE.LAYERS,
                                    images_root=b['images_root'], runtime=live['runtime'], binding_version=2, rows_parquet_sha256=CO.sha(files['rows']), batches_sha256=CO.sha(files['batches']), input_binding_sha256=CO.sha(files['input_binding']),
                                    input_envelope=[dict(name='pilot_partial_3_5', rows=str(files['rows']), batches=str(files['batches_partial']), rows_sha256=CO.sha(files['rows']), batches_sha256=CO.sha(files['batches_partial']))])


def run_parity(recipe, rsha, out, log=print):
    """The accepted d3 parity, unchanged (fixture, thresholds, batch consistency, resume), in its own root <out>/pilot_parity, wrapped in a stage
    record whose receipt binds the preflight, the recipe core and the execution identity it ran under (what extract authenticates)."""
    files, rep, live = gpu_gate(recipe); cfg = recipe['pilot_teacher']; sd = Path(out) / S_PAR.name; sd.mkdir(parents=True, exist_ok=True); CO.import_closure(CODE, PACKAGES)
    inputs = dict(preflight_record=cfg['preflight_record']['sha256'], recipe_core_sha256=CO.digest(recipe_core(recipe)), execution_identity_sha256=CO.digest(live), thresholds=cfg['teacher']['parity']['thresholds'])
    rec = S_PAR.complete(sd, rsha, inputs, log)
    if rec is not None: return rec
    res = TE.parity(dict(teacher=cfg['teacher']), rsha, sd, log)
    rec = S_PAR.write(sd, rsha, inputs, dict(summary=dict(pass_=bool(res.get('pass_')), variants={k: v.get('pass_') for k, v in res.get('variants', {}).items()}, batch_consistency=res.get('batch_consistency', {}).get('pass_'), resume=res.get('resume', {}).get('pass_'))), log)
    log(json.dumps(rec['summary'])); return rec


def authenticated_parity(recipe, live):
    """The pinned parity stage record must belong to THIS execution contract, not merely say pass_: produced by this code; outputs per its receipt;
    the same preflight, recipe core and execution identity as this extraction; the recipe's d3 thresholds; and inside parity.json:
      * an overall pass, both contract variants passing with no missing fixture row, batch consistency and resume passing;
      * its binding equals binding.json and names this runtime, driver code, teacher assets, batch / MoGe batch / workers, layers, the d3 fixture
        images root, binding-v2, and the recipe the parity record ran under;
      * its input envelope equals the fixture / batch files actually present (recomputed)."""
    cfg = recipe['pilot_teacher']; t = cfg['teacher']; pin = cfg.get('parity_record') or {}; pp = Path(pin.get('path', ''))
    if not pin or pp.name != f'{S_PAR.name}.json' or not pp.exists() or CO.sha(pp) != pin['sha256']: raise PilotTeacherRefused('no authenticated pilot parity stage record is pinned (a bare parity.json is not accepted): extraction refused')
    pr = CO.load_json(pp); r = pr['receipt']; why = []
    if r['code'] != CO.code_hashes(CODE): why.append('produced by other code')
    for k, e in r['outputs'].items():
        if CO.sha(pp.parent / e['path']) != e['sha256']: why.append(f'output {k} differs from its receipt')
    if why: raise PilotTeacherRefused(f'pilot parity record: {why}: refused')
    want = dict(preflight_record=cfg['preflight_record']['sha256'], recipe_core_sha256=CO.digest(recipe_core(recipe)), execution_identity_sha256=CO.digest(live), thresholds=t['parity']['thresholds'])
    bad = [k for k, v in want.items() if r['inputs'].get(k) != v]
    if bad: raise PilotTeacherRefused(f'the parity record ran under another {bad}: refused (parity must belong to this teacher / runtime / code / fixture contract)')
    par = CO.load_json(pp.parent / PAR_OUT['parity']); b = par.get('binding') or {}; td = pp.parent / 'teacher' / 'parity'
    if not par.get('pass_'): why.append('parity did not pass')
    for v in ('archived_contract', 'fresh_masks'):
        x = (par.get('variants') or {}).get(v) or {}
        if not x.get('pass_') or x.get('missing'): why.append(f'variant {v} did not pass or misses fixture rows')
    if not (par.get('batch_consistency') or {}).get('pass_'): why.append('batch consistency did not pass')
    if not (par.get('resume') or {}).get('pass_'): why.append('resume did not pass')
    if par.get('thresholds') != t['parity']['thresholds']: why.append('thresholds differ from the d3 recipe')
    if par.get('recipe_sha256') != r['recipe_sha256'] or b.get('recipe_sha256') != r['recipe_sha256']: why.append('parity ran under another recipe than its stage record')
    if CO.load_json(pp.parent / PAR_OUT['binding']) != b: why.append('binding.json differs from the parity record binding')
    exp = dict(binding_version=2, runtime=live['runtime'], code=live['driver_code'], assets_json_sha256=t['assets_json_sha256'], batch=int(t['batch']), moge_batch=int(t['moge_batch']), cpu_workers=int(t['cpu_workers']), layers=TE.LAYERS, images_root=str(EC.IMAGES.parent))
    why += [f'binding {k} differs' for k, v in exp.items() if b.get(k) != v]
    try: env = TE.parity_inputs(dict(teacher=t), td, write=False)
    except Exception as ex: env = None; why.append(f'fixture envelope unreadable ({type(ex).__name__})')
    if env is not None and b.get('input_envelope') != env: why.append('input envelope differs from the fixture / batch files present')
    if why: raise PilotTeacherRefused(f'pilot parity record does not certify this execution contract: {why}: extraction refused')
    return pr


def consistency(td, ck, ids8, partial, binding):
    full = TE.verified_checkpoints(ck, [ids8], binding); part = TE.verified_checkpoints(td / 'partial', partial, binding); same = []
    with np.load(ck / f'{TE.digest(ids8)}.npz', allow_pickle=False) as Fz:
        for chunk in partial:
            with np.load(td / 'partial' / f'{TE.digest(chunk)}.npz', allow_pickle=False) as Pz:
                for i, oid in enumerate(chunk):
                    j = ids8.index(oid); st_f = full[TE.digest(ids8)]['rows'][j]['status']; st_p = part[TE.digest(chunk)]['rows'][i]['status']; ok = st_f == st_p
                    if ok and st_f == 'measured': ok = all(np.array_equal(Fz[f'{j}/{k}'], Pz[f'{i}/{k}']) for k in ('al_q', 'support33', 'E'))
                    same.append(dict(observation_id=oid, identical=bool(ok), status=st_f))
    return dict(rows=len(same), identical=sum(x['identical'] for x in same), pass_=bool(len(same) == 8 and all(x['identical'] for x in same)), per_row=same)


def run_extract(recipe, rsha, out, log=print):
    files, rep, live = gpu_gate(recipe); cfg = recipe['pilot_teacher']; authenticated_parity(recipe, live)
    root = Path(out) / S_EXT.name; td = root / 'teacher'; ck = td / 'checkpoints'; td.mkdir(parents=True, exist_ok=True); CO.import_closure(CODE, PACKAGES)
    b = CO.load_json(files['input_binding']); binding = pilot_binding(cfg, rsha, files, b, live); inputs = dict(bind_record=cfg['bind_record']['sha256'], parity_record=cfg['parity_record']['sha256'], preflight_record=cfg['preflight_record']['sha256'], execution_identity_sha256=CO.digest(live), binding=binding)
    rec = S_EXT.complete(root, rsha, inputs, log)
    if rec is not None: return rec
    if (td / 'binding.json').exists():
        if CO.load_json(td / 'binding.json') != binding: raise PilotTeacherRefused('the extraction store belongs to another binding (rows / batches / runtime / code / recipe): refused (new output root)')
    else: _atomic_json(td / 'binding.json', binding)
    scope = CO.load_json(cfg['source']['scope_json']['path']); caps = sorted(c['capture_key'] for c in scope['captures'])
    H = EX.open_history(recipe['exposure_history'])
    try:
        root_e = {e['name']: e for e in H.entries()}[cfg['exposure_entry']]; tid = CO.digest(dict(namespace=NAMESPACE, stage='teacher_extract', binding=CO.digest(binding)))
        got, how, hits = EX.register(H, dict(schema='a1-exposure-entry-v1', name=f'pilot_a7_teacher_{tid[:16]}', test_identity=tid, mode='reanalysis', reanalysis_of=cfg['exposure_entry'], new_pixel_reads=False, captures=caps, views=int(b['rows']), units=root_e['units'], cohorts={ROLE: caps}, closure=root_e['closure'], role=ROLE))
        log(f'exposure: {how} {got["name"]} (reanalysis, no new pixels)')
    finally: H.__exit__()
    t = dict(teacher=cfg['teacher']); batches = CO.load_json(files['batches']); partial = CO.load_json(files['batches_partial']); images_root = Path(b['images_root'])
    receipts, done = TE.extract_loop(t, root, files['rows'], batches, files['batches'], images_root, ck, td / 'binding.json', binding, int(cfg['teacher']['chunk_images']), log, name='a7-pilot-teacher')
    if len(done) != len(batches): raise PilotTeacherRefused(f'extraction incomplete: {len(done)} / {len(batches)} batches (resume with the same recipe)')
    receipts_p, done_p = TE.extract_loop(t, root, files['rows'], partial, files['batches_partial'], images_root, td / 'partial', td / 'binding.json', binding, int(cfg['teacher']['chunk_images']), log, name='a7-pilot-teacher-consistency')   # the 3 + 5 store, resumable like the extraction
    if len(done_p) != len(partial): raise PilotTeacherRefused(f'pilot consistency store incomplete: {len(done_p)} / {len(partial)} batches (resume with the same recipe)')
    con = consistency(td, ck, batches[0], partial, binding); _atomic_json(td / 'pilot_batch_consistency.json', con)
    finalise(cfg, rsha, td, ck, batches, binding, con, log)
    rec = S_EXT.write(root, rsha, inputs, dict(summary=dict(rows=int(b['rows']), batches=len(batches), consistency_pass=con['pass_'], status=CO.load_json(td / 'manifest.json')['status'])), log); log(json.dumps(rec['summary'])); return rec


def finalise(cfg, rsha, td, ck, batches, binding, con, log=print):
    """The namespace trust root: teacher_index.json (observation id -> checkpoint file / array row / status) and manifest.json (sha256 per checkpoint
    file). Status is `complete` only when every batch is verified AND the pilot batch consistency passed; otherwise `consistency_failed` (the consumer
    refuses anything but complete)."""
    done = TE.verified_checkpoints(ck, batches, binding); index, files = [], {}
    for ids in batches:
        key = TE.digest(ids); rec = done[key]
        for i, r in enumerate(rec['rows']): index.append(dict(file=f'checkpoints/{key}.npz', array_row=i, observation_id=r['observation_id'], status=r['status']))
        for ext in ('npz', 'json'): files[f'checkpoints/{key}.{ext}'] = dict(sha256=CO.sha(ck / f'{key}.{ext}'), bytes=(ck / f'{key}.{ext}').stat().st_size)
    _atomic_json(td / 'teacher_index.json', index)
    man = dict(dataset=NAMESPACE, generation=NAMESPACE, role=ROLE, status='complete' if con['pass_'] else 'consistency_failed', written=CO.now(), recipe_sha256=rsha, binding=binding, rows=len(index), measured=sum(e['status'] == 'measured' for e in index),
               mask_excluded=sum(e['status'] == 'mask_excluded' for e in index), files=files, teacher_index_sha256=CO.sha(td / 'teacher_index.json'), input_binding_sha256=binding['input_binding_sha256'], consistency=dict(pass_=con['pass_'], identical=con['identical'], rows=con['rows']),
               use='development_render_diagnostic only: never fit, selection, evaluation, calibration, qualification, campaign or cohort support')
    _atomic_json(td / 'manifest.json', man); return man


def run(recipe, rsha, out, log=print):
    stage = recipe['pilot_teacher']['stage']
    if stage == 'bind': return run_bind(recipe, rsha, out, log)
    if stage == 'camera_diagnostic': return run_camera(recipe, rsha, out, log)
    if stage == 'preflight': return run_preflight(recipe, rsha, out, log)
    if stage == 'parity': return run_parity(recipe, rsha, out, log)
    if stage == 'extract': return run_extract(recipe, rsha, out, log)
    raise PilotTeacherRefused(f'unknown pilot_teacher stage {stage!r}: refused')
