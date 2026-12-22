"""Step 3 orchestration of the frozen teacher extraction (handoff section 3). Runs in the orchestration runtime (baukultur_vpr); the teacher itself
runs in scripts/encounter_data/teacher_driver.py under the PINNED attention_pass runtime, launched through scripts/one_off/_gated_run.sh (host RAM
gate) and admitted per invocation by teacher_local.admit (card lock, no national unit, no compute process, host reserve). Each invocation processes a
finite chunk and exits, releasing the card between chunks.

  prepare      rows (the frozen teacher row contract for the admitted later crops), deterministic batches, the binding every checkpoint is bound to
  parity       32 eligible archived Apple rows (seeded hash) through the new driver on the admitted card, in the archived contract (historical masks
               reused, generation native_corpus) and with fresh mask inference (the later rows' contract); aligned-cell cosine against the archived
               bundle, exact support when E is identical, batch / partial-batch consistency, interruption / stale / corrupt resume
  measure      a 64-image chunk of the extraction population: images per second, peak RSS, peak CUDA bytes, bytes per image, disk forecast
  extract      the frozen eligible population in chunks (tranche order), resumable, until every batch has a verified receipt; then the dataset
               index + manifest (sha256 per checkpoint) = the new adapter's trust root (never the r4 bundle's)
Outputs under <out>/teacher/: rows.parquet, batches.json, binding.json, checkpoints/<key>.npz|.json, chunks/, parity/, measure/, teacher_index.json,
manifest.json, teacher.json. Nothing here fits, selects or evaluates."""
import hashlib, json, os, shutil, subprocess, sys, time
from pathlib import Path
import numpy as np, pandas as pd, pyarrow.parquet as pq
from .common import REPO, LANE, BULK, WORK, CROPS_ROOT, IMAGES, R4, DATASET, N, sha_file, sha_array, digest, now, save_json, save_parquet, save_npz, load_json, stage_receipt, stage_complete, file_identity, upstream, authenticate_upstream, CODE

GATE = REPO / 'scripts/one_off/_gated_run.sh'; DRIVER = REPO / 'scripts/encounter_data/teacher_driver.py'; LAYERS = [6, 12, 18, 24]
ROW_COLS = ['observation_id', 'pixel_sha256', 'jpeg_sha256', 'generation', 'source', 'provider', 'image_type', 'provider_view', 'fov_source', 'stored_hfov_deg', 'stored_width', 'stored_height', 'metadata_json', 'payload_archive', 'payload_offset', 'payload_size', 'reference_camera_json', 'reference_pixel_sha256']
LEDGER_COLS = ROW_COLS + ['historical_E_bits_hex', 'historical_C_bits_hex', 'historical_U_bits_hex', 'historical_invalid_bits_hex', 'historical_mask_eligible']


def driver_code_identity():
    files = {'scripts/encounter_data/teacher_driver.py': DRIVER, 'scripts/biel_visual_graph/teacher_local.py': REPO / 'scripts/biel_visual_graph/teacher_local.py'}
    files.update({f'scripts/cloud/biel/{n}': REPO / 'scripts/cloud/biel' / n for n in ('teacher_engine.py', 'teacher_batches.py', 'teacher_core.py', 'pixels.py', 'common.py')})
    return {k: sha_file(v) for k, v in files.items()}


def runtime_identity(recipe):
    py = recipe['teacher']['runtime_python']; out = subprocess.run([py, '-c', 'import torch, numpy, PIL, sys; print(torch.__version__, torch.version.cuda, numpy.__version__, PIL.__version__, sys.version.split()[0])'], capture_output=True, text=True, timeout=120)
    if out.returncode: raise RuntimeError(f'pinned runtime unavailable: {out.stderr[-500:]}')
    t, c, n, p, v = out.stdout.split(); return dict(python=py, torch=t, cuda=c, numpy=n, pillow=p, python_version=v)


def binding_for(recipe, rsha, images_root, extra=None):
    t = recipe['teacher']; return dict(dataset=DATASET, recipe_sha256=rsha, assets_json_sha256=t['assets_json_sha256'], code=driver_code_identity(), batch=int(t['batch']), moge_batch=int(t['moge_batch']), cpu_workers=int(t['cpu_workers']), layers=LAYERS, images_root=str(images_root), runtime=runtime_identity(recipe), **(extra or {}))


# ------------------------------------------------------------------------------------------------------------------------ rows and batches
def later_rows(R):
    """The frozen teacher row contract for admitted later crops: payload at the recorded archive offset, both digests, 518 x 518, archive FOV, the sidecar metadata (pano_orientation -> recorded gravity), image_type, generation = the new dataset (never native_corpus), no reference camera."""
    import json as _j
    meta = []
    for r in R.itertuples(index=False):
        po = dict(heading=float(r.heading), pitch=float(r.pitch), roll=float(r.roll), raw_orientation=[float(r.raw_yaw), float(r.raw_pitch), float(r.raw_roll)]) if np.isfinite(r.heading) else None
        m = dict(pano_id=r.pano_id, provider='apple', suffix=r.suffix, crop_version=2, resolve=r.resolve, capture_date=r.meta_capture_date, lat=float(r.lat), lon=float(r.lon), sample_key=r.sample_key, fov_variant='fov_capped', fov_deg={r.image_type: float(r.fov_deg)}, archive_image_uid=r.archive_image_uid)
        if po: m['pano_orientation'] = po
        meta.append(_j.dumps(m, sort_keys=True, allow_nan=False))
    rows = pd.DataFrame(dict(observation_id=R.observation_id.values, pixel_sha256=R.pixel_sha256.values, jpeg_sha256=R.jpeg_sha256.values, generation=DATASET, source='apple', provider='apple', image_type=R.image_type.values, provider_view=R.view.values, fov_source=np.where(np.isfinite(R.fov_deg.values), 'archive_manifest', 'unavailable'),
                             stored_hfov_deg=R.fov_deg.values.astype(float), stored_width=R.width.values.astype(int), stored_height=R.height.values.astype(int), metadata_json=meta, payload_archive=R.tar.values, payload_offset=R.offset_data.values.astype(int), payload_size=R['size'].values.astype(int), reference_camera_json=None, reference_pixel_sha256=None,
                             pano_id=R.pano_id.values, face=R.face.values, tranche=R.tranche.values, archive_image_uid=R.archive_image_uid.values, tar=R.tar.values, offset_data=R.offset_data.values))
    return rows


def make_batches(rows, batch):
    rows = rows.sort_values(['tranche', 'tar', 'offset_data']).reset_index(drop=True); ids = rows.observation_id.tolist(); return rows, [ids[i:i + batch] for i in range(0, len(ids), batch)]


def prepare(recipe, rsha, out, log=print):
    """Rows, batches and the binding every checkpoint carries. Recipe d2 (Codex d1 final review F4): the binding (binding-v2) also holds the digests of
    rows.parquet and batches.json, so every checkpoint's dependencies bind the exact row and batch identities; on resume the stored rows / batches must
    equal both their bound digests AND the rows / batches rebuilt from the authenticated inventory (a changed pixel digest or camera metadata under the
    same observation id, a changed order or a changed population refuses before any driver admission)."""
    out = Path(out); td = out / 'teacher'; td.mkdir(parents=True, exist_ok=True); inv, a_inv = authenticate_upstream(out, 'inventory', recipe, rsha, log)
    R = pd.read_parquet(out / 'inventory' / 'later_records.parquet'); rows, batches = make_batches(later_rows(R[R.record_admitted]), recipe['teacher']['batch'])
    if (td / 'binding.json').exists():
        b = load_json(td / 'binding.json')
        if b.get('binding_version') != 2: raise RuntimeError('teacher binding predates the row / batch identities (binding-v1): resume refused; a completed legacy store is consumed only through the recipe compatibility receipt')
        cur = binding_for(recipe, rsha, CROPS_ROOT, dict(inventory_records_sha256=a_inv['outputs']['later_records'], binding_version=2, rows_parquet_sha256=b['rows_parquet_sha256'], batches_sha256=b['batches_sha256']))
        if b != cur: raise RuntimeError('teacher binding differs from the current recipe / code / runtime / inventory: use a new output root')
        if sha_file(td / 'rows.parquet') != b['rows_parquet_sha256'] or sha_file(td / 'batches.json') != b['batches_sha256']: raise RuntimeError('teacher rows / batches differ from their bound digests: refused')
        old_rows, old_batches = pd.read_parquet(td / 'rows.parquet'), load_json(td / 'batches.json')
        if old_batches != batches or not old_rows.reset_index(drop=True).equals(rows.reset_index(drop=True)): raise RuntimeError('teacher rows / batches differ from those of the authenticated inventory (pixel / camera metadata, order or population): refused')
        return old_rows, old_batches, b
    save_parquet(rows, td / 'rows.parquet'); save_json(td / 'batches.json', batches)
    b = binding_for(recipe, rsha, CROPS_ROOT, dict(inventory_records_sha256=a_inv['outputs']['later_records'], binding_version=2, rows_parquet_sha256=sha_file(td / 'rows.parquet'), batches_sha256=sha_file(td / 'batches.json')))
    save_json(td / 'binding.json', b); log(f'teacher: {len(rows)} admitted crops in {len(batches)} batches of {recipe["teacher"]["batch"]}'); return rows, batches, b


# ------------------------------------------------------------------------------------------------------------------------ driver invocation
def invoke(recipe, rows_path, batches_path, images_root, ck, binding_path, max_images, mode, receipt, log=print, name='encounter-teacher'):
    t = recipe['teacher']; cmd = ['/usr/bin/bash', str(GATE), str(t['host_gate_gb']), name, t['runtime_python'], str(DRIVER), '--rows', str(rows_path), '--batches', str(batches_path), '--images-root', str(images_root), '--out', str(ck), '--binding', str(binding_path), '--cards', ','.join(map(str, t['cards_preferred'])),
                                 '--batch', str(t['batch']), '--moge-batch', str(t['moge_batch']), '--workers', str(t['cpu_workers']), '--max-images', str(max_images), '--mode', mode, '--ledger', str(WORK / 'usage_ledger.jsonl'), '--chunk-receipt', str(receipt)]
    env = dict(os.environ, SETTLE_S='20', OMP_NUM_THREADS='4'); t0 = time.time(); p = subprocess.run(cmd, capture_output=True, text=True, env=env); lines = [l for l in p.stdout.splitlines() if l.startswith('{')]
    events = []
    for l in lines:
        try: events.append(json.loads(l))
        except ValueError: pass
    log(f'driver rc {p.returncode} in {time.time() - t0:.0f} s: ' + '; '.join(f'{e.get("event", "")}' for e in events if e.get('event') in ('plan', 'refused', 'load_failed', 'stale_checkpoint', 'ready', 'chunk', 'complete')))
    if p.returncode not in (0, 3, 5, 6): log(p.stderr[-1500:])
    return p.returncode, events, p.stderr[-3000:]


def verified_checkpoints(ck, batches, binding):
    """Batches whose receipt binds this binding and whose npz bytes match: {key: receipt}; stale receipts raise; a receipt whose rows differ from its
    batch's observation ids raises."""
    done = {}
    for ids in batches:
        key = digest(ids); rp, npz = ck / f'{key}.json', ck / f'{key}.npz'
        if not rp.exists(): continue
        rec = load_json(rp)
        if rec['dependencies'] != dict(binding=binding, observations=ids): raise RuntimeError(f'stale checkpoint receipt {key}: another binding')
        if npz.exists() and sha_file(npz) == rec['sha256']:
            if [r['observation_id'] for r in rec.get('rows', [])] != list(ids): raise RuntimeError(f'checkpoint {key}: rows differ from the batch observation ids: refused')
            done[key] = rec
    return done


def extract_loop(recipe, out, rows_path, batches, batches_path, images_root, ck, binding_path, binding, max_images, log, max_invocations=400, refusal_wait_s=180, name='encounter-teacher'):
    """Invoke the driver in finite chunks until every batch has a verified receipt; refusals wait and retry; stale receipts abort; repeated failures abort."""
    ck.mkdir(parents=True, exist_ok=True); chunks = out / 'teacher' / 'chunks'; chunks.mkdir(parents=True, exist_ok=True); failures = 0; receipts = []
    for k in range(max_invocations):
        done = verified_checkpoints(ck, batches, binding)
        if len(done) == len(batches): log(f'extraction complete: {len(done)} batches'); return receipts, done
        rc, events, err = invoke(recipe, rows_path, batches_path, images_root, ck, binding_path, max_images, 'extract', chunks / f'chunk_{int(time.time())}.json', log, name)
        chunk = next((e for e in events if e.get('event') == 'chunk'), None)
        if chunk: receipts.append(chunk); failures += len(chunk.get('failures', []))
        if rc == 3: log(f'card refused; waiting {refusal_wait_s} s'); time.sleep(refusal_wait_s); continue
        if rc == 5: raise RuntimeError('stale checkpoint: the store belongs to another binding (new output root)')
        if rc == 4: raise RuntimeError(f'teacher load failed: {err[-800:]}')
        if failures >= 9: raise RuntimeError(f'too many batch failures ({failures}); stopping for inspection')
        if rc not in (0, 6): raise RuntimeError(f'driver exited {rc}: {err[-800:]}')
    raise RuntimeError('invocation budget exhausted before completion')


# ------------------------------------------------------------------------------------------------------------------------ parity
def parity_fixture(recipe, rsha, out, n=32, log=print):
    """32 eligible (train / validation) archived Apple rows by seeded hash (both ledger generations: acquisition_20260930 with inferred masks and native_corpus with historical masks), their ledger rows in the frozen contract and their archived outputs (al_q, support33, E) from the r4 bundle."""
    td = out / 'teacher' / 'parity'; td.mkdir(parents=True, exist_ok=True)
    if (td / 'fixture_rows.parquet').exists() and (td / 'archived.npz').exists(): return pd.read_parquet(td / 'fixture_rows.parquet')
    V = pq.read_table(R4 / 'views.parquet', columns=['observation_id', 'bundle_row', 'provider', 'split', 'image_type']).to_pandas(); A = V[V.provider == 'apple'].copy()
    if not set(A.split) <= {'train', 'val'}: raise RuntimeError('r4 views hold a non-eligible split')
    A['h'] = [int(hashlib.sha256(f'{recipe["teacher"]["parity"].get("seed", 20261026)}|parity|{o}'.encode()).hexdigest()[:12], 16) for o in A.observation_id]
    gen = pq.read_table(IMAGES, columns=['observation_id', 'generation'], filters=[('observation_id', 'in', A.observation_id.tolist())]).to_pandas().set_index('observation_id').generation; A['generation'] = gen.reindex(A.observation_id.values).values
    sel = pd.concat([A[A.generation == 'native_corpus'].sort_values('h').head(n // 4), A[A.generation != 'native_corpus'].sort_values('h').head(n - n // 4)]).head(n)   # both archived mask routes
    led = pq.read_table(IMAGES, columns=LEDGER_COLS, filters=[('observation_id', 'in', sel.observation_id.tolist())]).to_pandas()
    if len(led) != len(sel) or set(led.observation_id) != set(sel.observation_id): raise RuntimeError('ledger rows for the parity fixture are incomplete')
    led = led.set_index('observation_id').reindex(sel.observation_id.values).reset_index(); led['bundle_row'] = sel.bundle_row.values
    sys.path.insert(0, str(LANE)); from biel_visual_graph import archive as AR; from encounter_field.common import BUNDLE_INDEX
    b = AR.Bundle(index_npz=BUNDLE_INDEX if Path(BUNDLE_INDEX).exists() else None); Q, S, E = [], [], []
    for oid, br in zip(led.observation_id, led.bundle_row):
        z = b.npz_row(int(br), ['al_q', 'support33', 'E']);
        if b.obs[int(br)] != oid: raise RuntimeError('bundle row / observation identity differs')
        Q.append(z['al_q']); S.append(z['support33']); E.append(z['E'])
    save_npz(td / 'archived.npz', observation_id=np.array(led.observation_id, dtype=str), al_q=np.stack(Q), support33=np.stack(S), E=np.stack(E), bundle_row=led.bundle_row.values.astype(np.int64))
    arch = led.copy()   # the ARCHIVED contract: each row keeps its own ledger generation (acquisition_20260930 rows were mask-inferred; native_corpus rows reuse their historical masks with the verified pixel identity)
    fresh = led.copy(); fresh['generation'] = DATASET + '_parity_fresh_masks'; fresh['reference_camera_json'] = None; fresh['reference_pixel_sha256'] = None   # the later rows' contract: fresh mask inference, recomputed geometry
    for c in ('historical_E_bits_hex', 'historical_C_bits_hex', 'historical_U_bits_hex', 'historical_invalid_bits_hex'): fresh[c] = None
    save_parquet(arch, td / 'fixture_rows.parquet'); save_parquet(fresh, td / 'fixture_rows_fresh.parquet'); log(f'parity fixture: {n} archived Apple rows'); return arch


def _unit(q): v = np.asarray(q, np.float32); return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


def compare_parity(out, variant, batches, binding, thresholds):
    td = out / 'teacher' / 'parity'; ck = td / variant; z = np.load(td / 'archived.npz', allow_pickle=False); old = {str(o): i for i, o in enumerate(z['observation_id'])}; done = verified_checkpoints(ck, batches, binding)
    cos_all, sup_exact, E_same, rows, missing = [], [], [], [], []
    for key, rec in done.items():
        with np.load(ck / f'{key}.npz', allow_pickle=False) as n:
            for i, r in enumerate(rec['rows']):
                oid = r['observation_id']; j = old[oid]; pre = f'{i}/'; E_new = n[pre + 'E'].astype(bool); E_old = z['E'][j].astype(bool); same = bool(np.array_equal(E_new, E_old)); E_same.append(same)
                if r['status'] != 'measured': rows.append(dict(observation_id=oid, status=r['status'], E_identical=same)); continue
                qn, qo = n[pre + 'al_q'], z['al_q'][j]; sn, so = n[pre + 'support33'], z['support33'][j]; m = so >= 0.5; c = (_unit(qn) * _unit(qo)).sum(-1)[m]; cos_all.append(c)
                sup_exact.append(bool(np.array_equal(sn, so)) if same else None); rows.append(dict(observation_id=oid, status='measured', E_identical=same, support_exact=bool(np.array_equal(sn, so)), cos_median=float(np.median(c)), cos_min=float(c.min()), supported_cells=int(m.sum())))
    exp = set(old); got = {r['observation_id'] for r in rows}; missing = sorted(exp - got); c = np.concatenate(cos_all) if cos_all else np.zeros(0)
    res = dict(variant=variant, rows=len(rows), measured=sum(r['status'] == 'measured' for r in rows), missing=missing, E_identical=int(sum(E_same)), E_differs=int(len(E_same) - sum(E_same)), support_exact_when_E_identical=all(s for s in sup_exact if s is not None) if any(s is not None for s in sup_exact) else None, support_checked=sum(s is not None for s in sup_exact),
               cells=int(len(c)), median_aligned_cosine=float(np.median(c)) if len(c) else None, p1_aligned_cosine=float(np.percentile(c, 1)) if len(c) else None, min_aligned_cosine=float(c.min()) if len(c) else None, per_row=rows)
    res['pass_'] = bool(not missing and len(c) and res['median_aligned_cosine'] >= thresholds['median_aligned_cosine_min'] and res['p1_aligned_cosine'] >= thresholds['p1_aligned_cosine_min'] and (res['support_exact_when_E_identical'] is not False or not thresholds['support_exact_when_E_identical'])); return res


PARITY_INPUTS = (('archived_contract', 'fixture_rows.parquet', 'batches_archived_contract.json'), ('fresh_masks', 'fixture_rows_fresh.parquet', 'batches_fresh_masks.json'), ('partial', 'fixture_rows.parquet', 'batches_partial.json'), ('resume', 'rows_resume.parquet', 'batches_resume.json'))


def parity_inputs(recipe, td, write=True):
    """The exact (rows, batches) files every parity driver invocation uses, written BEFORE the binding, and their digests as the binding's input_envelope
    (Codex d2 review R2: the driver executes only bindings naming exact row / batch identities). write=False recomputes the envelope of existing files."""
    if write:
        B = recipe['teacher']['batch']
        for variant, rows_file, batches_file in PARITY_INPUTS[:2]: ids = pd.read_parquet(td / rows_file).observation_id.tolist(); save_json(td / batches_file, [ids[i:i + B] for i in range(0, len(ids), B)])
        rows = pd.read_parquet(td / 'fixture_rows.parquet'); ids = rows.observation_id.tolist(); save_json(td / 'batches_partial.json', [ids[:3], ids[3:8]])
        ids16 = ids[:16]; save_json(td / 'batches_resume.json', [ids16[:8], ids16[8:]]); rows[rows.observation_id.isin(ids16)].to_parquet(td / 'rows_resume.parquet', index=False)
    return [dict(name=v, rows=r, batches=b, rows_sha256=sha_file(td / r), batches_sha256=sha_file(td / b)) for v, r, b in PARITY_INPUTS]


def parity(recipe, rsha, out, log=print):
    """The parity, batch-consistency and resume checks on the admitted card; refuses extraction when any fails."""
    out = Path(out); td = out / 'teacher' / 'parity'; th = recipe['teacher']['parity']['thresholds']; done = td / 'parity.json'
    if done.exists():
        rec = load_json(done)
        if rec.get('recipe_sha256') == rsha and rec.get('binding') == binding_for(recipe, rsha, IMAGES.parent, dict(binding_version=2, input_envelope=parity_inputs(recipe, td, write=False))): log(f'parity: complete (pass={rec["pass_"]})'); return rec
        raise RuntimeError('parity.json belongs to another recipe / binding')
    arch = parity_fixture(recipe, rsha, out, log=log); b = binding_for(recipe, rsha, IMAGES.parent, dict(binding_version=2, input_envelope=parity_inputs(recipe, td))); save_json(td / 'binding.json', b); res = {}
    for variant, rows_file in (('archived_contract', 'fixture_rows.parquet'), ('fresh_masks', 'fixture_rows_fresh.parquet')):
        batches = load_json(td / f'batches_{variant}.json'); ck = td / variant   # written by parity_inputs before the binding
        rc, ev, err = invoke(recipe, td / rows_file, td / f'batches_{variant}.json', IMAGES.parent, ck, td / 'binding.json', 10 ** 6, 'extract', td / f'chunk_{variant}.json', log, name='encounter-teacher-parity')
        if rc == 3: raise RuntimeError(f'card refused for the parity check: {[e for e in ev if e.get("event") == "refused"]}')
        if rc not in (0,): raise RuntimeError(f'parity driver exited {rc}: {err[-800:]}')
        res[variant] = compare_parity(out, variant, batches, b, th); log(f'parity {variant}: median cos {res[variant]["median_aligned_cosine"]} p1 {res[variant]["p1_aligned_cosine"]} E identical {res[variant]["E_identical"]}/{res[variant]["rows"]} support exact {res[variant]["support_exact_when_E_identical"]} pass {res[variant]["pass_"]}')
    # batch consistency: the first 8 archived rows as one batch of 8 (already) vs partial batches 3 + 5 in a separate store
    rows = pd.read_parquet(td / 'fixture_rows.parquet'); ids = rows.observation_id.tolist()[:8]; pb = load_json(td / 'batches_partial.json'); assert pb == [ids[:3], ids[3:]]
    rc, ev, err = invoke(recipe, td / 'fixture_rows.parquet', td / 'batches_partial.json', IMAGES.parent, td / 'partial', td / 'binding.json', 10 ** 6, 'extract', td / 'chunk_partial.json', log, name='encounter-teacher-parity')
    if rc != 0: raise RuntimeError(f'partial-batch driver exited {rc}: {err[-800:]}')
    full = verified_checkpoints(td / 'archived_contract', [ids], b); part = verified_checkpoints(td / 'partial', pb, b); same = []
    with np.load(td / 'archived_contract' / f'{digest(ids)}.npz', allow_pickle=False) as F:
        for bi, chunk in enumerate(pb):
            with np.load(td / 'partial' / f'{digest(chunk)}.npz', allow_pickle=False) as Pz:
                for i, oid in enumerate(chunk):
                    j = ids.index(oid); st_f = full[digest(ids)]['rows'][j]['status']; st_p = part[digest(chunk)]['rows'][i]['status']; ok = st_f == st_p
                    if ok and st_f == 'measured': ok = bool(np.array_equal(F[f'{j}/al_q'], Pz[f'{i}/al_q']) and np.array_equal(F[f'{j}/support33'], Pz[f'{i}/support33']) and np.array_equal(F[f'{j}/E'], Pz[f'{i}/E']))
                    same.append(ok)
    consistency = dict(rows=len(same), identical=int(sum(same)), pass_=bool(all(same)) and len(same) == 8); log(f'batch consistency: {consistency}')
    # resume: a fresh store interrupted after the first batch (max-images 8), then a corrupt checkpoint, then a stale binding, then completion
    rs = td / 'resume'; shutil.rmtree(rs, ignore_errors=True); ids16 = rows.observation_id.tolist()[:16]; b16 = load_json(td / 'batches_resume.json'); assert b16 == [ids16[:8], ids16[8:]]   # rows_resume.parquet / batches_resume.json written by parity_inputs before the binding
    rc1, ev1, _ = invoke(recipe, td / 'rows_resume.parquet', td / 'batches_resume.json', IMAGES.parent, rs, td / 'binding.json', 8, 'extract', td / 'chunk_resume1.json', log, name='encounter-teacher-parity'); d1 = verified_checkpoints(rs, b16, b)
    k0 = digest(b16[0]); raw = (rs / f'{k0}.npz').read_bytes(); bad = bytearray(raw); bad[len(bad) // 2] ^= 0xFF; (rs / f'{k0}.npz').write_bytes(bytes(bad))   # corrupt the completed checkpoint
    rc2, ev2, _ = invoke(recipe, td / 'rows_resume.parquet', td / 'batches_resume.json', IMAGES.parent, rs, td / 'binding.json', 10 ** 6, 'extract', td / 'chunk_resume2.json', log, name='encounter-teacher-parity'); d2 = verified_checkpoints(rs, b16, b)
    quarantined = [e for e in ev2 if e.get('event') == 'corrupt_checkpoint_quarantined']
    stale_b = dict(b, batch=b['batch'] + 1); save_json(td / 'binding_stale.json', stale_b); rc3, ev3, _ = invoke(recipe, td / 'rows_resume.parquet', td / 'batches_resume.json', IMAGES.parent, rs, td / 'binding_stale.json', 10 ** 6, 'extract', td / 'chunk_resume3.json', log, name='encounter-teacher-parity')
    with np.load(rs / f'{k0}.npz', allow_pickle=False) as a, np.load(td / 'archived_contract' / f'{digest(ids)}.npz', allow_pickle=False) as f0: recovered_identical = bool(all(np.array_equal(a[f'{i}/E'], f0[f'{i}/E']) for i in range(8)) and all((f'{i}/al_q' not in a.files) or np.array_equal(a[f'{i}/al_q'], f0[f'{i}/al_q']) for i in range(8)))
    resume = dict(first_invocation=dict(rc=rc1, completed=len(d1)), after_corruption=dict(rc=rc2, quarantined=len(quarantined), completed=len(d2)), stale_binding=dict(rc=rc3, refused=rc3 == 5), recovered_outputs_identical_to_the_uninterrupted_run=recovered_identical,
                  pass_=bool(len(d1) == 1 and len(quarantined) == 1 and len(d2) == 2 and rc3 == 5 and recovered_identical)); log(f'resume: {resume}')
    rec = dict(stage='parity', written=now(), recipe_sha256=rsha, binding=b, thresholds=th, variants=res, batch_consistency=consistency, resume=resume, pass_=bool(all(v['pass_'] for v in res.values()) and consistency['pass_'] and resume['pass_']), driver_chunks={k: load_json(td / f'chunk_{k}.json') for k in ('archived_contract', 'fresh_masks', 'partial') if (td / f'chunk_{k}.json').exists()})
    save_json(done, rec); log(f'parity stage pass = {rec["pass_"]}'); return rec


# ------------------------------------------------------------------------------------------------------------------------ measure, extract, finalise
def measure(recipe, rsha, out, log=print):
    out = Path(out); rows, batches, b = prepare(recipe, rsha, out, log); td = out / 'teacher'; done = td / 'measure' / 'measure.json'
    if done.exists(): return load_json(done)
    par = load_json(td / 'parity' / 'parity.json') if (td / 'parity' / 'parity.json').exists() else None
    if not par or not par.get('pass_'): raise RuntimeError('measure refused: the parity stage has not passed')
    n = int(recipe['teacher']['measure_first']['images']); (td / 'measure').mkdir(exist_ok=True); rc, ev, err = invoke(recipe, td / 'rows.parquet', td / 'batches.json', CROPS_ROOT, td / 'checkpoints', td / 'binding.json', n, 'measure', td / 'measure' / 'chunk.json', log)
    if rc not in (0, 6): raise RuntimeError(f'measure driver exited {rc}: {err[-800:]}')
    ch = load_json(td / 'measure' / 'chunk.json'); done_ck = verified_checkpoints(td / 'checkpoints', batches, b); byt = sum((td / 'checkpoints' / f'{k}.npz').stat().st_size for k in done_ck); imgs = sum(len(r['rows']) for r in done_ck.values())
    if ch.get('failures') or not ch.get('images') or imgs == 0: raise RuntimeError(f'measure refused: {len(ch.get("failures", []))} batch failures, {ch.get("images", 0)} images processed: ' + (ch['failures'][0]['error'] if ch.get('failures') else 'nothing measured'))
    free = shutil.disk_usage(out).free; per = byt / max(imgs, 1); total = len(rows); fc = dict(images_per_second=ch.get('images_per_second'), seconds_per_image=1 / ch['images_per_second'] if ch.get('images_per_second') else None, peak_rss_kib=ch['max_rss_kib'], peak_cuda_bytes=ch['peak_cuda_bytes'], bytes_per_image=per, images_measured=imgs,
                                                                                                                                                                                                                 forecast=dict(images=total, hours=round(total / ch['images_per_second'] / 3600, 2) if ch.get('images_per_second') else None, gigabytes=round(per * total / 1e9, 2), free_gigabytes=round(free / 1e9, 1), reserve_gigabytes=recipe['teacher']['disk_reserve_gb'], fits=bool(per * total + recipe['teacher']['disk_reserve_gb'] * 1e9 < free)))
    rec = dict(stage='measure', written=now(), recipe_sha256=rsha, chunk=ch, **fc); save_json(done, rec); log(json.dumps({k: v for k, v in fc.items()}, default=str)); return rec


def finalise(recipe, rsha, out, rows, batches, b, log=print):
    td = out / 'teacher'; ck = td / 'checkpoints'; done = verified_checkpoints(ck, batches, b); index = []; files = {}
    for ids in batches:
        key = digest(ids); rec = done[key]
        for i, r in enumerate(rec['rows']): index.append(dict(file=f'checkpoints/{key}.npz', array_row=i, observation_id=r['observation_id'], status=r['status']))
        files[f'checkpoints/{key}.npz'] = dict(sha256=rec['sha256'], bytes=(ck / f'{key}.npz').stat().st_size); files[f'checkpoints/{key}.json'] = dict(sha256=sha_file(ck / f'{key}.json'), bytes=(ck / f'{key}.json').stat().st_size)
    save_json(td / 'teacher_index.json', index); man = dict(dataset=DATASET, generation=DATASET, status='complete', written=now(), recipe_sha256=rsha, binding=b, rows=len(index), measured=sum(e['status'] == 'measured' for e in index), mask_excluded=sum(e['status'] == 'mask_excluded' for e in index), files=files, rows_parquet_sha256=sha_file(td / 'rows.parquet'), batches_sha256=sha_file(td / 'batches.json'), teacher_index_sha256=sha_file(td / 'teacher_index.json'))
    save_json(td / 'manifest.json', man); return man


def run(recipe, rsha, out, log=print, mode='extract', tranche=0):
    out = Path(out)
    if mode == 'parity': return parity(recipe, rsha, out, log)
    if mode == 'measure': return measure(recipe, rsha, out, log)
    rows, batches, b = prepare(recipe, rsha, out, log); td = out / 'teacher'; done = td / 'teacher.json'; consumed = dict(inventory_records_sha256=b['inventory_records_sha256'], rows_sha256=sha_file(td / 'rows.parquet'), batches_sha256=sha_file(td / 'batches.json'))
    rec = stage_complete(td, 'teacher', rsha, consumed, log)
    if rec is not None: return rec
    par = load_json(td / 'parity' / 'parity.json') if (td / 'parity' / 'parity.json').exists() else None; ms = load_json(td / 'measure' / 'measure.json') if (td / 'measure' / 'measure.json').exists() else None
    if not par or not par.get('pass_'): raise RuntimeError('extraction refused: the parity stage has not passed on this card / runtime')
    if not ms or not ms['forecast']['fits']: raise RuntimeError('extraction refused: no measurement or the disk forecast does not fit the reserve')
    sel = batches if not tranche else [ids for ids in batches if int(rows.set_index('observation_id').tranche.reindex(ids).max()) <= tranche]
    receipts, done_ck = extract_loop(recipe, out, td / 'rows.parquet', sel, td / 'batches.json', CROPS_ROOT, td / 'checkpoints', td / 'binding.json', b, int(recipe['teacher']['chunk_images']), log)
    if len(done_ck) < len(batches): rec = dict(stage='teacher', written=now(), recipe_sha256=rsha, status='partial', batches_done=len(done_ck), batches=len(batches), tranche=tranche, chunks=len(receipts)); save_json(td / 'teacher_partial.json', rec); log(f'teacher: partial ({len(done_ck)}/{len(batches)} batches); run again without --tranche to finish'); return rec
    man = finalise(recipe, rsha, out, rows, batches, b, log); chunks = sorted((td / 'chunks').glob('chunk_*.json')); cr = [load_json(p) for p in chunks]
    rec = dict(stage='teacher', written=now(), recipe_sha256=rsha, status='complete', dataset=DATASET, rows=man['rows'], measured=man['measured'], mask_excluded=man['mask_excluded'], batches=len(batches), chunks=len(cr), gpu_seconds=round(sum(c.get('seconds', 0) for c in cr), 1), images_per_second_median=float(np.median([c['images_per_second'] for c in cr if c.get('images_per_second')])) if cr else None,
               peak_cuda_bytes=max([c.get('peak_cuda_bytes', 0) for c in cr] + [0]), max_rss_kib=max([c.get('max_rss_kib', 0) for c in cr] + [0]), failures=sum(len(c.get('failures', [])) for c in cr), quarantined=sum(len(c.get('quarantined', [])) for c in cr), bytes=sum(f['bytes'] for f in man['files'].values()), parity=dict(pass_=par['pass_'], variants={k: dict(median=v['median_aligned_cosine'], p1=v['p1_aligned_cosine'], support_exact=v['support_exact_when_E_identical']) for k, v in par['variants'].items()}), measure=dict(images_per_second=ms['images_per_second'], bytes_per_image=ms['bytes_per_image']),
               binding=b, manifest_sha256=sha_file(td / 'manifest.json'), teacher_index_sha256=man['teacher_index_sha256'])
    rec['receipt'] = stage_receipt('teacher', rsha, consumed, dict(manifest=td / 'manifest.json', teacher_index=td / 'teacher_index.json', rows=td / 'rows.parquet'), CODE['teacher'], root=td); save_json(done, rec); log(json.dumps({k: rec[k] for k in ('rows', 'measured', 'mask_excluded', 'gpu_seconds', 'images_per_second_median', 'failures')})); return rec
