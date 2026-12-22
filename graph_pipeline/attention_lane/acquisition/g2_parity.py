"""Stages `g2p_plan` / `g2p_fetch` / `g2p_compare` (a21; Codex a20 review): G2-P development producer parity on the 8 parity panoramas. Built and
certified on CPU / fake data in a21; NOT executed, NOT registered: every stage needs review first.

What it can and cannot show. A FUNCTIONAL, DOMAIN-LIMITED check: whether the pinned producer (reproject_fix.equi_to_pers with the installed
pyequilib numerics), applied to today's tiles of these panoramas, reproduces the stored corpus crops within the predeclared tolerance. It cannot
establish the unrecorded 2026-09-30 environment, and it says nothing beyond this route and these panoramas.

  * g2p_plan (no request). For each parity capture:
      - its AUTHENTICATED G2-D record (g2_dev.g2d_outcome: ledger-verified) gives image_sizes and tile_size;
      - zoom = min(3, levels - 1), exactly as the producer;
      - tile grid = the producer's `_google_patch.gen`: x < ceil(width / tile_width), y < ceil(height / tile_height);
      - exact request list: the pinned streetlevel tile route (streetviewpixels-pa.googleapis.com/v1/tile; cb_client, panoid, x, y, zoom, nbt,
        fover) with the pinned get_panorama_async header set;
      - a panorama without image sizes, or with more than max_tiles_per_panorama tiles, is refused (never guessed).
    It writes the tile table and a plan with caps and cumulative accounting under the G2-P authorization (its own ledger; prior phases P1 and
    G2-D pinned at their final states).
  * g2p_fetch (release fields: stage, reviewed_base, preflight_record, provider_screen.network). One first attempt per tile, retries only from
    the slack, at most 2 per tile.
      - Each 200 body must be a decodable JPEG of exactly the tile size; it is stored content-addressed (raw byte store) BEFORE its completion
        references it.
      - A redirect is refused unread and charged.
      - Resume re-authenticates every stored body (digest) before any new reservation; a missing or corrupt body refuses.
  * g2p_compare (local; development pixels). Steps:
      - register the development entry (exposure_dev_v2; the parity captures lie in the T1b entry: 0 new units) BEFORE the first stored crop is
        read;
      - stitch with the pinned streetlevel.util.stitch_equirectangular_tiles (the canvas must be 2:1) and re-render every stored producer view
        with the pinned producer (yaw from the view, FOV 90, 518 x 518);
      - decode the stored crop (its JPEG byte digest verified first) and measure the phase-correlation shift (whole crop and four quadrants),
        the mean |difference| and the 99th percentile |difference|.
    Criterion (fixed in a19): every face of every panorama has shift <= 0.25 px, is rotation-free, mean <= 2 grey levels and 99th percentile <= 12.
    'Rotation-free' is implemented as: the Euclidean warp fitted by ECC displaces no pixel by more than 0.25 px (a21: quadrant phase correlations
    proved unstable on smooth content). Then RECOVERED for this route; otherwise NOT recovered."""
import copy, io, json, math, os, time
from pathlib import Path
from urllib.parse import urlsplit
import numpy as np, pandas as pd
from . import common as CO, exposure as EX, exposure_dev_v2 as XD2, native_te as NT, screen_budget as SB, screen_requests as SR, transport as TR, raw_records as RR, providers as P, p4_refresh as PR, g2_refresh as GR, g2_dev as GD

CODE = {**GD.CODE, 'acquisition/g2_parity.py': CO.HERE / 'g2_parity.py'}
PACKAGES = GD.PACKAGES
S_PLAN = CO.Stage('g2p_plan', dict(plan='plan.json', tiles='tiles.parquet'), CODE, PACKAGES)
S_FETCH = CO.Stage('g2p_fetch', dict(report='report.json'), CODE, PACKAGES)
S_CMP = CO.Stage('g2p_compare', dict(exposure='exposure.json', metrics='metrics.parquet', verdict='verdict.json'), CODE, PACKAGES)
EXECUTION_FIELDS = (('g2p', 'stage'), ('g2p', 'reviewed_base'), ('g2p', 'preflight_record'), ('provider_screen', 'network'))
TILE_HOST, TILE_PATH = 'streetviewpixels-pa.googleapis.com', '/v1/tile'
TILE_HEADERS = {'Host': 'streetviewpixels-pa.googleapis.com', 'Origin': 'https://www.google.com', 'Referer': 'https://www.google.com/', 'User-Agent': 'Mozilla/5.0 (Windows NT 11.0; Win64; x64; rv:151.0) Gecko/20100101 Firefox/151.0'}   # the pinned get_panorama_async headers (checked against the pinned source)
YAW = {'0_180.img1': 0.0, '0_180.img2': math.pi, '90_270.img1': math.pi / 2, '90_270.img2': 3 * math.pi / 2}   # reproject_fix.YAWS
CRITERION = dict(max_shift_px=0.25, max_displacement_px=0.25, max_mean_abs=2.0, max_p99_abs=12.0)   # a19 criterion; 'rotation-free' implemented as the ECC Euclidean warp displacing no pixel by > 0.25 px


def pinned_headers_ok():
    s = (P.PIN / 'streetview/streetview.py').read_text(); return all(f'"{k}": "{v}"' in s for k, v in TILE_HEADERS.items())


# ------------------------------------------------------------------------------------------------------------------------ plan (pure)
def tile_plan(rec, captures, max_tiles):
    """rec: {capture: authenticated G2-D record}. Returns (tiles table, refusals)."""
    rows, ref = [], []
    for c in sorted(captures):
        r = rec.get(c)
        if r is None: ref.append(dict(capture=c, why='no admitted G2-D record')); continue
        sizes, ts = r.get('image_sizes') or [], r.get('tile_size')
        if not sizes or not ts: ref.append(dict(capture=c, why='the record lacks image sizes / tile size: never guessed')); continue
        z = max(0, min(3, len(sizes) - 1)); w, h = int(sizes[z][0]), int(sizes[z][1]); tw, th = int(ts[0]), int(ts[1]); nx, ny = math.ceil(w / tw), math.ceil(h / th)
        if nx * ny > int(max_tiles): ref.append(dict(capture=c, why=f'{nx * ny} tiles > {max_tiles}: refused')); continue
        if w != 2 * h: ref.append(dict(capture=c, why=f'zoom {z} canvas {w} x {h} is not 2:1 (the producer drops it)')); continue
        for x in range(nx):
            for y in range(ny): rows.append(dict(key=f'g2p_{r["provider_id"]}_{z}_{x}_{y}', capture=c, pano=r['provider_id'], zoom=z, x=x, y=y, width=w, height=h, tile_w=tw, tile_h=th))
    T = pd.DataFrame(rows, columns=['key', 'capture', 'pano', 'zoom', 'x', 'y', 'width', 'height', 'tile_w', 'tile_h']); T.insert(0, 'order', range(len(T))); return T, ref


def entry_for(t):
    return dict(kind='pixel_tile', url=f'https://{TILE_HOST}{TILE_PATH}', params=dict(cb_client='maps_sv.tactile', panoid=str(t.pano), x=str(int(t.x)), y=str(int(t.y)), zoom=str(int(t.zoom)), nbt='1', fover='2'), header_names=sorted(TILE_HEADERS), pano=str(t.pano))


def tile_interpreter(t, store):
    """200 + a decodable JPEG of exactly the tile size: stored content-addressed, recorded by digest. Anything else is a final failure (no
    stitching around a bad tile)."""
    def interpret(res):
        st = P.classify(res)
        if st != 'ok': return st, None, res['outcome']
        body = res.get('body') or b''
        if not body.startswith(b'\xff\xd8'): return 'final_failure', None, 'not_a_jpeg'
        try:
            from PIL import Image
            with Image.open(io.BytesIO(body)) as im: im.load(); size = im.size
        except Exception: return 'final_failure', None, 'undecodable'
        if size != (int(t.tile_w), int(t.tile_h)): return 'final_failure', None, f'tile size {size} != {(int(t.tile_w), int(t.tile_h))}'
        d = store.put_bytes(body); return 'ok', dict(records=[dict(tile_sha256=d, width=size[0], height=size[1], key=t.key)]), 'tile'
    return interpret


def attempt_once(L, key, entry, request, interpret, ctx):
    """As p4_refresh.attempt_once (one reservation at most), with the pinned streetlevel tile header set."""
    state, comp, H = SR.resolve(L, 'google', entry['kind'], key, request, None)
    if state != 'open': return state, comp, H
    if any(r['request'].get('deps') != request['deps'] for r, c in H): raise RuntimeError(f'{key}: holds attempts executed by another code version: refused')
    if not ctx['network']: raise SR.NetworkNotAuthorized(f'{key}: network use is not authorized: refused (no reservation written)')
    why = SR.resources_ok(ctx['cfg'])
    if why: raise SR.ResourceStop('; '.join(why))
    SB.wait_turn(L, 'google', ctx['sleep'], ctx['clock']); a, per = L.reserve('google', entry['kind'], key, request, ctx['clock'])
    res = ctx['http'](entry['url'], dict(entry['params']), dict(TILE_HEADERS), ctx['allowed'], entry, per['decoded_bytes'], per['wire_bytes'], **ctx['cfg']['timeouts'])
    try: st, result, note = interpret(res)
    except Exception as ex: st, result, note = 'final_failure', None, f'interpreter_failed:{type(ex).__name__}'
    from metadata_intake import provider as PV
    ra = PV.retry_after_s((res.get('headers') or {}).get('retry-after'), ctx['clock']()); rc = ctx['cfg']['retry']
    delay = float(rc['unparsed_retry_after_s']) if ra == 'unparsed' else (max(ra, float(rc['backoff_s']) if st == 'retryable' else 0.0) if ra is not None else (float(rc['backoff_s']) if st == 'retryable' else None))
    L.complete(a, res['accounted_bytes'], dict(key=key, state=st, note=note, retry_after=ra, **TR.record(res)), result=result, next_allowed=None if delay is None else ctx['clock']() + delay)
    return SR.resolve(L, 'google', entry['kind'], key, request, None)


def verify_bodies(L, T, store, deps):
    """Every 'ok' completion of a planned tile references a stored body whose bytes match its digest (missing / corrupt refuses)."""
    out = {}
    for t in T.itertuples(index=False):
        req = P.request_identity('google', t.key, entry_for(t), deps)
        for q, c in L.history('google', t.key):
            if c is None or (c.get('record') or {}).get('state') != 'ok': continue
            for r in ((c.get('result') or {}).get('records') or []):
                d = r.get('tile_sha256')
                if not d: raise RuntimeError(f'{t.key}: an ok tile completion names no stored body: refused')
                b = store.get_bytes(d)
                if CO.sha256_bytes(b) if hasattr(CO, 'sha256_bytes') else __import__('hashlib').sha256(b).hexdigest() != d: raise RuntimeError(f'{t.key}: stored body differs from its digest: refused')
                out[t.key] = d
    return out


# ------------------------------------------------------------------------------------------------------------------------ compare (pure)
def stitch(tiles, w, h, tw, th, pins):
    import importlib
    P.pinned(pins); U = importlib.import_module('streetlevel.util')   # the pinned tree, its digests verified against the recipe's pins
    if not str(Path(U.__file__).resolve()).startswith(str(P.PIN.resolve())): raise RuntimeError('streetlevel.util is not the pinned tree: refused')
    return U.stitch_equirectangular_tiles(tiles, w, h, tw, th)


def metrics(rendered, stored):
    """rendered / stored: HxWx3 uint8. Phase-correlation shift (whole crop); the Euclidean warp fitted by ECC (rotation + translation) and its maximum
    pixel displacement over the crop (corners); mean and p99 absolute grey difference. The ECC warp implements the a19 'rotation-free' requirement
    robustly (quadrant phase correlations are unstable on smooth content); a non-converging fit counts as a failure."""
    import cv2
    a = cv2.cvtColor(rendered, cv2.COLOR_RGB2GRAY).astype(np.float32); b = cv2.cvtColor(stored, cv2.COLOR_RGB2GRAY).astype(np.float32); h, w = a.shape
    (dx, dy), _ = cv2.phaseCorrelate(a.astype(np.float64), b.astype(np.float64), cv2.createHanningWindow((w, h), cv2.CV_64F)); d = np.abs(a - b)
    try:
        _, Wm = cv2.findTransformECC(a, b, np.eye(2, 3, dtype=np.float32), cv2.MOTION_EUCLIDEAN, (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 200, 1e-7), None, 5)
        corners = np.array([[0, 0, 1], [w - 1, 0, 1], [0, h - 1, 1], [w - 1, h - 1, 1]], float); disp = float(np.max(np.linalg.norm(corners @ Wm.T.astype(float) - corners[:, :2], axis=1))); rot = float(math.degrees(math.atan2(Wm[1, 0], Wm[0, 0])))
    except cv2.error: disp, rot = float('inf'), float('nan')
    return dict(shift_px=float(math.hypot(dx, dy)), ecc_max_displacement_px=disp, ecc_rotation_deg=rot, mean_abs=float(d.mean()), p99_abs=float(np.quantile(d, 0.99)))


def passes(m, c=None):
    c = c or CRITERION; return bool(m['shift_px'] <= c['max_shift_px'] and m['ecc_max_displacement_px'] <= c['max_displacement_px'] and m['mean_abs'] <= c['max_mean_abs'] and m['p99_abs'] <= c['max_p99_abs'])


def compare_capture(tiles, tr, views, render, read_crop, pins):
    """tiles {(x, y): bytes}; tr: one tile row (width, height, tile_w, tile_h); views: rows (observation_id, provider_view, member bytes reader key);
    render(equi_pil, yaw, fov) -> PIL; read_crop(view) -> HxWx3 uint8 (byte digest verified by the caller). Returns per-view metric rows."""
    eq = stitch(tiles, int(tr.width), int(tr.height), int(tr.tile_w), int(tr.tile_h), pins)
    if eq.width != 2 * eq.height: raise RuntimeError('stitched canvas is not 2:1: refused (the producer drops it)')
    rows = []
    for v in views.itertuples(index=False):
        r = np.asarray(render(eq, YAW[v.provider_view], 90.0).convert('RGB')); s = read_crop(v); m = metrics(r, s); rows.append(dict(observation_id=v.observation_id, provider_view=v.provider_view, **m, passed=passes(m)))
    return rows


def default_render(g):
    """The pinned producer's equi_to_pers, loaded by path from its pinned source (never imported as a package module)."""
    import importlib.util
    src = g['producer']
    if CO.sha(src['path']) != src['working_sha256']: raise RuntimeError('the producer source differs from its pin: refused')
    spec = importlib.util.spec_from_file_location('reproject_fix_pinned_g2p', src['path']); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m.equi_to_pers


def default_read_crop(g):
    """Read a stored corpus crop from its payload archive; its JPEG BYTE digest (runtime-independent) is verified before decoding."""
    import hashlib
    from PIL import Image
    root = Path(g['images_ledger_root'])
    def read(v):
        with open(root / v.payload_archive, 'rb') as f: f.seek(int(v.payload_offset)); data = f.read(int(v.payload_size))
        if hashlib.sha256(data).hexdigest() != v.jpeg_sha256: raise RuntimeError(f'{v.observation_id}: stored crop bytes differ from the ledger JPEG digest: refused')
        with Image.open(io.BytesIO(data)) as im: return np.asarray(im.convert('RGB'))
    return read


# ------------------------------------------------------------------------------------------------------------------------ stages
def prior_check(recipe):
    """P1 and G2-D (closed phases) at their pinned final states (g2_refresh.prior_phases semantics)."""
    return GR.prior_phases(dict(recipe, g2=dict(prior_phases=recipe['g2p']['prior_phases'])))


def run(recipe, rsha, out, log=print, http=None, sleep=time.sleep, clock=time.time, registry=None, render=None, read_crop=None, rec_override=None):
    CO.import_closure(CODE, PACKAGES); g = recipe['g2p']; cfg = recipe['provider_screen']
    if g.get('stage') not in ('plan', 'fetch', 'compare'): raise RuntimeError(f'unknown g2p stage {g.get("stage")!r}: refused')
    auth = cfg.get('authorization') or {}
    if auth.get('tranche') != 'G2' or auth.get('phase') != 'G2-P': raise RuntimeError('the authorization does not name G2-P: refused (one authorization per phase)')
    if not pinned_headers_ok(): raise RuntimeError('the tile header set differs from the pinned streetlevel route: refused')
    rec = rec_override(recipe) if rec_override else GD.g2d_outcome(g['g2d'])[0]
    T, ref = tile_plan(rec, g['captures'], g['max_tiles_per_panorama'])
    if CO.digest(T.key.tolist()) != g['expected']['tiles_digest'] or len(T) != g['expected']['tiles']: raise RuntimeError('the tile list differs from the reviewed plan: refused')
    deps = CO.digest(dict(code=CO.code_hashes(CODE), streetlevel=cfg['streetlevel_pins'], headers=TILE_HEADERS, timeouts=cfg['timeouts'], retry=cfg['retry']))
    priors = prior_check(recipe); L = SB.ledger_for(recipe, registry)
    try:
        if any(str(L.path) == p['ledger']['path'] for p in priors): raise RuntimeError('the phase ledger is a closed earlier phase\'s ledger: refused')
        base_inputs = dict(ledger_binding=SB.binding(recipe), tiles_digest=CO.digest(T.key.tolist()), deps=deps, prior=[{k: p[k] for k in ('name', 'ledger')} for p in priors])
        store = RR.Store(cfg['raw_store_root'])
        if g['stage'] == 'plan':
            if cfg.get('network') is not False: raise RuntimeError('a plan recipe must carry provider_screen.network false: refused')
            sd = Path(out) / S_PLAN.name; sd.mkdir(parents=True, exist_ok=True); st = L.state(); rr = S_PLAN.complete(sd, rsha, dict(base_inputs, ledger=st), log)
            if rr is not None: return rr
            bs, cap, att = GR.capacity_check(L, T.assign(group=T.capture))
            plan = dict(schema='a21-g2p-plan-v1', status='plan only: NO request', tiles=int(len(T)), panoramas=int(T.pano.nunique()), refusals=ref, ledger=st, attempts=att, budget=bs, prior=priors, headers=sorted(TILE_HEADERS), route=f'https://{TILE_HOST}{TILE_PATH}', criterion=CRITERION,
                        statement='functional, domain-limited parity: it cannot establish the unrecorded historical environment')
            CO.save_parquet(T, sd / S_PLAN.outputs['tiles']); CO.save_json(sd / S_PLAN.outputs['plan'], plan); return S_PLAN.write(sd, rsha, dict(base_inputs, ledger=st), dict(plan=dict(tiles=len(T), attempts=att)), log)
        if g['stage'] == 'fetch':
            rel, pl, capacity = gate(recipe, L, T); sd = Path(out) / S_FETCH.name; sd.mkdir(parents=True, exist_ok=True)
            got = verify_bodies(L, T, store, deps)   # BEFORE reuse or any new reservation
            rr = S_FETCH.complete(sd, rsha, dict(base_inputs, release=rel), log)
            if rr is not None:
                if CO.digest(got) != CO.load_json(sd / S_FETCH.outputs['report'])['bodies_digest']: raise RuntimeError('the completed report names other bodies than the ledger: refused')
                return rr
            ctx = dict(network=True, cfg=cfg, http=http or TR.get, sleep=sleep, clock=clock, allowed=P.allowlist({('google', t.key): entry_for(t) for t in T.itertuples(index=False)}))
            rows = {}
            for t in T.itertuples(index=False):
                e = entry_for(t); req = P.request_identity('google', t.key, e, deps); st, comp, H = SR.resolve(L, 'google', e['kind'], t.key, req, None)
                if st == 'open' and not H:
                    with TR.guard(): st, comp, H = attempt_once(L, t.key, e, req, tile_interpreter(t, store), ctx)
                rows[t.key] = st
            slack = int(capacity) - sum(L.totals('google', key=k)[0] for k in T.key)
            for t in T.itertuples(index=False):
                e = entry_for(t); req = P.request_identity('google', t.key, e, deps); st, comp, H = SR.resolve(L, 'google', e['kind'], t.key, req, None)
                while st == 'open' and slack > 0:
                    slack -= 1
                    with TR.guard(): st, comp, H = attempt_once(L, t.key, e, req, tile_interpreter(t, store), ctx)
                rows[t.key] = st
            got = verify_bodies(L, T, store, deps)
            CO.save_json(sd / S_FETCH.outputs['report'], dict(schema='a21-g2p-fetch-v1', states={k: v for k, v in rows.items()}, bodies=len(got), bodies_digest=CO.digest(got), ledger_after=L.state(), totals_after=L.summary()['total'], prior=priors))
            return S_FETCH.write(sd, rsha, dict(base_inputs, release=rel), dict(report=dict(bodies=len(got))), log)
        # ---------------------------------------------------------------- compare
        rel, pl, _ = gate(recipe, L, T, stage='compare'); got = verify_bodies(L, T, store, deps); sd = Path(out) / S_CMP.name; sd.mkdir(parents=True, exist_ok=True)
        rr = S_CMP.complete(sd, rsha, dict(base_inputs, release=rel, bodies=CO.digest(got)), log)
        if rr is not None: return rr
        entry = g['development_entry']; render = render or default_render(g); read_crop = read_crop or default_read_crop(g); H = NT.open_history_bounded(recipe['exposure_history'], float(g['lock_timeout_s']))
        try:
            e, how, parents = XD2.register(H, entry)   # BEFORE the first stored crop is read
            rows = []
            for c, tc in T.groupby('capture'):
                if not all(k in got for k in tc.key): rows.append(dict(capture=c, observation_id='', provider_view='', passed=False, why='a tile is missing (failed fetch): no stitching around it')); continue
                tiles = {(int(t.x), int(t.y)): store.get_bytes(got[t.key]) for t in tc.itertuples(index=False)}
                views = pd.DataFrame(g['views'][c])
                for r in compare_capture(tiles, tc.iloc[0], views, render, read_crop, cfg['streetlevel_pins']): rows.append(dict(capture=c, why='', **r))
        finally: H.__exit__()
        Mx = pd.DataFrame(rows); ok = bool(len(Mx) and Mx.passed.all())
        CO.save_json(sd / S_CMP.outputs['exposure'], dict(e, registration=how, parents=parents)); CO.save_parquet(Mx, sd / S_CMP.outputs['metrics'])
        CO.save_json(sd / S_CMP.outputs['verdict'], dict(schema='a21-g2p-verdict-v1', recovered=ok, criterion=CRITERION, views=int(len(Mx)), failed=int((~Mx.passed).sum()) if len(Mx) else 0, scope='this route and these panoramas only; functional parity; the historical environment stays unrecorded'))
        return S_CMP.write(sd, rsha, dict(base_inputs, release=rel, bodies=CO.digest(got)), dict(verdict=dict(recovered=ok)), log)
    finally: L.close()


def gate(recipe, L, T, stage='fetch'):
    g = recipe['g2p']
    if g.get('stage') != stage or (stage == 'fetch' and recipe['provider_screen'].get('network') is not True): raise GR.NetworkNotReleased(f'G2-P {stage} is not released: refused before any reservation / registration')
    rb = g.get('reviewed_base') or {}
    if not rb.get('path') or CO.sha(rb['path']) != rb.get('sha256'): raise RuntimeError('the reviewed base recipe is missing or differs from its pin: refused')
    base = CO.load_json(rb['path']); a, b = copy.deepcopy(base), copy.deepcopy(recipe)
    for sec, k in EXECUTION_FIELDS: a[sec].pop(k, None); b[sec].pop(k, None)
    if a != b or base['g2p'].get('stage') != 'plan' or base['provider_screen'].get('network') is not False: raise RuntimeError('the execution recipe differs from the reviewed plan-only base beyond the release fields: refused')
    rec = g.get('preflight_record') or {}
    if not rec.get('path') or CO.sha(rec['path']) != rec.get('sha256'): raise RuntimeError('the reviewed plan record is missing or differs from its pin: refused')
    p = Path(rec['path']); r = CO.load_json(p)
    if r['receipt']['stage'] != S_PLAN.name or r['receipt']['code'] != CO.code_hashes(CODE) or r['recipe_sha256'] != rb['sha256']: raise RuntimeError('the plan record was made by other code / under another recipe: refused')
    pl = CO.load_json(p.parent / r['receipt']['outputs']['plan']['path'])
    if stage == 'fetch' and not PR.own_extension(L, pl['ledger'], set(T.key)): raise RuntimeError('the G2-P ledger moved since the reviewed plan other than by its own tiles: refused')
    return dict(reviewed_base=rb, preflight_record=rec), pl, int(pl['attempts']['max_attempts'])
