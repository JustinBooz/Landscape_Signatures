"""Stages `g2pj_preflight` / `g2pj` (a26; Codex a25 review): G2-PJ, a versioned DEVELOPMENT diagnostic of the failed G2-P parity. Built and certified
on CPU / synthetic data in a26; only the no-pixel preflight is executed; the run needs review and its own release.

The question. The pinned producer stores every crop as JPEG at quality 90 (`reproject_fix._pack_crop`: im.save(b, format="JPEG", quality=90),
Pillow defaults otherwise). The a24 comparison set the UNENCODED fresh render against that stored JPEG. G2-PJ repeats the same comparison on the
SAME 8 panoramas, 32 crops and cached authenticated tiles, and adds the render after ONE producer-equivalent encoding (fixed: that exact call, no
quality search, tuning, alignment, brightness correction or best-of selection).

Per view it records:
  - the original a24 metrics, joined unchanged;
  - the recomputed unencoded metrics;
  - the encoded round-trip metrics: decode(encode_q90(render)) vs stored;
  - signed and per-channel (R, G, B, grey) differences for both comparisons;
  - the per-view encoding floor: decode(encode_q90(render)) vs render;
  - encoder determinism: two encodings, identical bytes.
A fixed synthetic encoding control is recorded once.

What it cannot do:
  - The original G2-P verdict (NOT recovered, 23 / 32) and every threshold are preserved. The encoded comparison is a separate diagnostic, never a
    retroactive pass, and it qualifies no camera.
  - The installed encoder (Pillow / libjpeg identity recorded and pinned) is not the unrecorded historical one; equal bytes are not expected.

Stages:
  * `g2pj_preflight` (no pixel, no image decode). It authenticates:
      - the a23 base recipe, the a23 plan record and the a24 fetch / compare records with their outputs (exact sets, digests);
      - the G2-P ledger exactly at the fetch report's final state;
      - every planned tile body, by hash and ledger binding only;
      - the 32 pinned views;
      - the producer's exact encoding call, in its pinned source;
      - the runtime identity (recorded).
    It also builds the development entry (exposure_dev_v2: 0 new units; history rule g2_dev_v2.dev_history_extension), checks resources and
    registers nothing.
  * `g2pj` (release fields: stage, pixels_released, reviewed_base, preflight_record; CUDA hidden):
      - the gate authenticates the preflight record and outputs before use and refuses a different runtime identity;
      - the full verify_bodies (header decode) must equal the fetch report;
      - the history rule runs before completed reuse and before a fresh run; completed reuse is read-only (exact registration required, never
        added);
      - the entry is registered before the first crop read;
      - one panorama at a time."""
import copy, hashlib, io, json, math, os, platform, time
from pathlib import Path
import numpy as np, pandas as pd
from . import common as CO, exposure as EX, exposure_dev_v2 as XD2, native_te as NT, screen_budget as SB, raw_records as RR, providers as P, p4_refresh as PR, g2_parity as GP1, g2_parity_v3 as GP3, g2_dev_v2 as GD2

CODE = {**GP3.CODE, 'acquisition/g2_parity_jpeg.py': CO.HERE / 'g2_parity_jpeg.py'}
PACKAGES = GP3.PACKAGES
PRE_OUTPUTS = dict(preflight='preflight.json', views='views.parquet', tiles='tiles.parquet', entry='entry.json', encoding='encoding.json')
S_PRE = CO.Stage('g2pj_preflight', PRE_OUTPUTS, CODE, PACKAGES)
S_RUN = CO.Stage('g2pj', dict(exposure='exposure.json', metrics='metrics.parquet', control='control.json', results='results.json'), CODE, PACKAGES)
EXECUTION_FIELDS = ('stage', 'pixels_released', 'reviewed_base', 'preflight_record')
ENCODING = dict(format='JPEG', quality=90, other_arguments='none (Pillow defaults: chroma subsampling, no optimize, no progressive)')
PRODUCER_CALL = 'im.save(b, format="JPEG", quality=90)'
CHANNELS = ('r', 'g', 'b', 'grey')


class Refused(RuntimeError):
    """An input, identity, runtime or history does not match what G2-PJ must bind."""


# ------------------------------------------------------------------------------------------------------------------------ encoding (pure)
def encode(rgb):
    """The producer-equivalent encoding of one HxWx3 uint8 render: exactly PRODUCER_CALL (no other argument)."""
    from PIL import Image
    b = io.BytesIO(); Image.fromarray(rgb).save(b, format='JPEG', quality=90); return b.getvalue()


def decode(data):
    from PIL import Image
    with Image.open(io.BytesIO(data)) as im: return np.asarray(im.convert('RGB'))


def channel_stats(a, b):
    """Signed mean (a - b) and mean |a - b| per channel and in grey (the a24 grey conversion)."""
    import cv2
    a32, b32 = a.astype(np.float64), b.astype(np.float64); out = {}
    for i, c in enumerate(('r', 'g', 'b')): d = a32[..., i] - b32[..., i]; out[f'signed_{c}'] = float(d.mean()); out[f'abs_{c}'] = float(np.abs(d).mean())
    ga, gb = cv2.cvtColor(a, cv2.COLOR_RGB2GRAY).astype(np.float64), cv2.cvtColor(b, cv2.COLOR_RGB2GRAY).astype(np.float64); d = ga - gb
    out['signed_grey'] = float(d.mean()); out['abs_grey'] = float(np.abs(d).mean()); return out


def view_rows(render_rgb, stored_rgb):
    """All per-view measures of one view (pure). The criterion is the unchanged a24 one, applied to each comparison separately."""
    e1, e2 = encode(render_rgb), encode(render_rgb); enc = decode(e1)
    u = GP1.metrics(render_rgb, stored_rgb); k = GP1.metrics(enc, stored_rgb); f = GP1.metrics(enc, render_rgb)
    row = {f'unencoded_{n}': v for n, v in u.items()}; row.update({f'encoded_{n}': v for n, v in k.items()}); row.update({f'floor_{n}': v for n, v in f.items()})
    row.update({f'unencoded_{n}': v for n, v in channel_stats(render_rgb, stored_rgb).items()}); row.update({f'encoded_{n}': v for n, v in channel_stats(enc, stored_rgb).items()})
    row.update(unencoded_passed=GP1.passes(u), encoded_passed=GP1.passes(k), encoder_deterministic=e1 == e2, encoded_bytes=len(e1), encoded_sha256=hashlib.sha256(e1).hexdigest())
    return row


def synthetic_control(seed=20261029, size=518):
    """A fixed synthetic image (smooth field plus fine texture), encoded once: the encoding floor on known content, and determinism."""
    rng = np.random.default_rng(seed); from PIL import Image
    lo = Image.fromarray(rng.uniform(0, 255, (size // 16, size // 16, 3)).astype(np.uint8)).resize((size, size), Image.BICUBIC)
    img = np.clip(np.asarray(lo).astype(np.int16) + rng.integers(-12, 13, (size, size, 3)), 0, 255).astype(np.uint8)
    e1, e2 = encode(img), encode(img); m = GP1.metrics(decode(e1), img)
    return dict(seed=seed, size=size, deterministic=e1 == e2, encoded_sha256=hashlib.sha256(e1).hexdigest(), floor=m, channels=channel_stats(decode(e1), img), statement='the encoding floor on fixed synthetic content; descriptive only')


# ------------------------------------------------------------------------------------------------------------------------ identities
def runtime_identity():
    import PIL, PIL.features as F, cv2, importlib.metadata as md
    return dict(python=platform.python_version(), pillow=PIL.__version__, libjpeg=F.version('jpg'), libjpeg_turbo=bool(F.check_feature('libjpeg_turbo')), numpy=np.__version__, opencv=cv2.__version__, pyequilib=md.version('pyequilib'))


def producer_call_ok(src):
    if CO.sha(src['path']) != src['working_sha256']: raise Refused('the producer source differs from its pin: refused')
    t = Path(src['path']).read_text()
    if t.count(PRODUCER_CALL) != 1: raise Refused('the producer source does not hold exactly one producer encoding call: refused (the encoding is never re-derived)')
    return dict(path=src['path'], sha256=src['working_sha256'], call=PRODUCER_CALL, occurrences=1)


def _pin(p, label):
    if not p or not p.get('path') or not Path(p['path']).is_file() or CO.sha(p['path']) != p.get('sha256'): raise Refused(f'the {label} is missing or differs from its pin: refused')
    return Path(p['path'])


def _stage_record(pin, stage_name, code, label):
    """(record dir, receipt) of a pinned executed / plan stage record whose outputs all match the receipt."""
    p = _pin(pin, label); r = CO.load_json(p); rc = r.get('receipt') or {}
    if rc.get('stage') != stage_name or rc.get('code') != CO.code_hashes(code): raise Refused(f'the {label} was made by another stage / code: refused')
    for k, e in (rc.get('outputs') or {}).items():
        f = p.parent / e['path']
        if not f.is_file() or CO.sha(f) != e['sha256']: raise Refused(f'{label} output {k} is missing or differs from its receipt: refused')
    return p.parent, rc


def recipe_core(recipe):
    r = copy.deepcopy(recipe); r['g2pj'].pop('development_entry', None)
    for k in EXECUTION_FIELDS: r['g2pj'].pop(k, None)
    return r


def entry_identity(recipe, views):
    core = CO.digest(recipe_core(recipe)); caps = sorted({v['capture'] for v in views}); obs = sorted(v['observation_id'] for v in views)
    tid = CO.digest(dict(kind='g2pj', captures=caps, views=obs, recipe_core=core, code=CO.code_hashes(CODE)))
    return dict(schema=EX.SCHEMA, name=f'g2pj_dev2_{tid[:16]}', test_identity=tid, mode=XD2.MODE, role=XD2.ROLE, rule=XD2.RULE, captures=caps, new_pixel_reads=len(obs), reanalysis_of=None, recipe_sha256=core, source_identity=CO.digest(CO.code_hashes(CODE)))


def bind_bodies_hash_only(L, T, store, deps):
    """verify_bodies without any image decode (the preflight reads no pixel): every attempt bound to its exact request, at most one ok completion
    with exactly one record naming the tile, the body hash as stored digest, the stored bytes hashing to it with the recorded size."""
    out = {}
    for t in T.itertuples(index=False):
        req = P.request_identity('google', t.key, GP3.entry_for(t), deps); oks = []
        for q, c in L.history('google', t.key):
            if q.get('kind') != GP3.TILE_KIND or q.get('request') != req: raise Refused(f'{t.key}: an attempt was reserved under another request identity: refused')
            if c is not None and (c.get('record') or {}).get('state') == 'ok': oks.append(c)
        if len(oks) != 1: raise Refused(f'{t.key}: {len(oks)} ok completions (exactly one required: the a24 fetch admitted every tile): refused')
        rd = oks[0]['record']; recs = (oks[0].get('result') or {}).get('records') or []
        if len(recs) != 1 or recs[0].get('key') != t.key or recs[0].get('tile_sha256') != rd.get('sha256') or (recs[0].get('x'), recs[0].get('y'), recs[0].get('zoom')) != (int(t.x), int(t.y), int(t.zoom)): raise Refused(f'{t.key}: the completion does not bind this tile: refused')
        b = store.get_bytes(rd['sha256'])
        if len(b) != recs[0]['bytes']: raise Refused(f'{t.key}: the stored body size differs from its record: refused')
        out[t.key] = rd['sha256']
    return out


# ------------------------------------------------------------------------------------------------------------------------ context
def context(recipe):
    """Authenticated inputs (no pixel, no decode)."""
    g = recipe['g2pj']; base = CO.load_json(_pin(g['g2p_base'], 'G2-P base recipe')); bg = base['g2p']; cfg = base['provider_screen']
    plan_dir, prc = _stage_record(g['g2p_plan_record'], GP3.S_PLAN.name, GP3.CODE, 'G2-P plan record')
    fetch_dir, frc = _stage_record(g['g2p_fetch_record'], GP3.S_FETCH.name, GP3.CODE, 'G2-P fetch record')
    cmp_dir, crc = _stage_record(g['g2p_compare_record'], GP3.S_CMP.name, GP3.CODE, 'G2-P compare record')
    if prc['recipe_sha256'] != CO.sha(g['g2p_base']['path']) or (frc['inputs'].get('release') or {}).get('reviewed_base', {}).get('sha256') != CO.sha(g['g2p_base']['path']): raise Refused('the G2-P records were not made under the pinned base: refused')
    T = pd.read_parquet(plan_dir / prc['outputs']['tiles']['path']); rep = CO.load_json(fetch_dir / frc['outputs']['report']['path'])
    M0 = pd.read_parquet(cmp_dir / crc['outputs']['metrics']['path']); vd0 = CO.load_json(cmp_dir / crc['outputs']['verdict']['path'])
    views = [dict(v, capture=c) for c, vs in sorted(bg['views'].items()) for v in vs]
    if len(views) != int(g['expected']['views']) or CO.digest(sorted(v['observation_id'] for v in views)) != g['expected']['views_digest'] or len(T) != int(g['expected']['tiles']) or CO.digest(T.key.tolist()) != g['expected']['tiles_digest']: raise Refused('the views / tiles differ from the reviewed scope: refused')
    if set(M0.observation_id) - {''} != {v['observation_id'] for v in views}: raise Refused('the original a24 metrics do not cover exactly the pinned views: refused')
    deps = CO.digest(dict(code=CO.code_hashes(GP3.CODE), streetlevel=cfg['streetlevel_pins'], headers=GP3.TILE_HEADERS, timeouts=cfg['timeouts'], retry=cfg['retry']))
    return dict(g=g, base=base, bg=bg, cfg=cfg, T=T, rep=rep, M0=M0, vd0=vd0, views=views, deps=deps, ident=dict(plan=CO.sha(g['g2p_plan_record']['path']), fetch=CO.sha(g['g2p_fetch_record']['path']), compare=CO.sha(g['g2p_compare_record']['path']), base=CO.sha(g['g2p_base']['path'])))


def ledger_bodies(ctx, registry=None, decode_headers=False):
    with SB.ledger_for(ctx['base'], registry) as L:
        if L.state() != ctx['rep']['ledger_after']: raise Refused('the G2-P ledger is not exactly at its executed fetch state: refused')
        store = RR.Store(ctx['cfg']['raw_store_root'])
        got = GP3.verify_bodies(L, ctx['T'], store, ctx['deps']) if decode_headers else bind_bodies_hash_only(L, ctx['T'], store, ctx['deps'])
    if CO.digest(got) != ctx['rep']['bodies_digest'] or len(got) != len(ctx['T']): raise Refused('the cached tile bodies differ from the executed fetch report: refused')
    return got


def check_entry(recipe, views):
    e = recipe['g2pj'].get('development_entry')
    try: XD2.validate(e)
    except EX.HistoryRefused as ex: raise Refused(f'the development entry is invalid ({ex})') from None
    want = entry_identity(recipe, views); diff = sorted(k for k in want if e.get(k) != want[k])
    if diff: raise Refused(f'the development entry differs from the identity of this recipe and code in {diff}: refused')
    return e


def resource_ledger(g, n_views):
    c = g['resources']['cost']; return dict(views=n_views, cpu_seconds_forecast=round(float(c['seconds_per_view']) * n_views, 1), ram_peak_gib_forecast=float(c['ram_peak_gib']), ram_gate_need_gib=int(g['resources']['ram_gate']['need_gib']), storage_bytes_forecast=int(g['resources']['forecast_bytes']), gpu=0, network=0, basis=c['basis'])


# ------------------------------------------------------------------------------------------------------------------------ stages
def run(recipe, rsha, out, log=print, registry=None, render=None, read_crop=None, identity=None):
    CO.import_closure(CODE, PACKAGES); g = recipe['g2pj']
    if g.get('stage') not in ('preflight', 'run'): raise RuntimeError(f'unknown g2pj stage {g.get("stage")!r}: refused')
    if g['stage'] == 'run':
        if g.get('pixels_released') is not True: raise Refused('G2-PJ pixels are not released: refused before any registration')
        _pin(g.get('reviewed_base'), 'reviewed base recipe')
    ctx = context(recipe); entry = check_entry(recipe, ctx['views']); producer = producer_call_ok(ctx['bg']['producer']); rt = (identity or runtime_identity)()
    inputs = dict(records=ctx['ident'], views=CO.digest(sorted(v['observation_id'] for v in ctx['views'])), tiles=CO.digest(ctx['T'].key.tolist()), fetch_ledger=ctx['rep']['ledger_after'], bodies=ctx['rep']['bodies_digest'], history=recipe['exposure_history']['expected'], encoding=ENCODING, producer=producer)
    if g['stage'] == 'preflight':
        if g.get('pixels_released') is not False: raise Refused('a preflight recipe must carry pixels_released false: refused')
        return preflight(recipe, ctx, entry, rt, Path(out) / S_PRE.name, rsha, inputs, log, registry)
    base = CO.load_json(g['reviewed_base']['path'])
    if recipe_core(base) != recipe_core(recipe) or base['g2pj'].get('stage') != 'preflight' or base['g2pj'].get('pixels_released') is not False: raise Refused('the execution recipe differs from the reviewed preflight-only base beyond the release fields: refused')
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '': raise Refused('G2-PJ runs CPU-only: CUDA_VISIBLE_DEVICES must be empty: refused')
    rel = gate(recipe, g['reviewed_base']['sha256'], inputs, entry, rt)
    got = ledger_bodies(ctx, registry, decode_headers=True)   # the full verify_bodies (header decode) before any registration
    return execute(recipe, ctx, entry, got, Path(out) / S_RUN.name, rsha, dict(inputs, release=rel, runtime=rt), log, render, read_crop)


def preflight(recipe, ctx, entry, rt, sd, rsha, inputs, log, registry):
    rec = S_PRE.complete(sd, rsha, inputs, log)
    if rec is not None: return rec
    got = ledger_bodies(ctx, registry, decode_headers=False)
    h = recipe['exposure_history']; H = EX.History(h['root'], h['anchors']); H.__enter__()
    try:
        H.load()
        if H.state() != h['expected']: raise EX.HistoryRefused('exposure history is not at its pinned state: refused (re-plan)')
        GD2.dev_history_extension(H, h['expected'], entry['test_identity']); parents = XD2.check(H, entry)
        if any(e.get('test_identity') == entry['test_identity'] for e in H.entries()): raise Refused('the G2-PJ entry is already registered: refused')
    finally: H.__exit__()
    root = Path(ctx['bg']['images_ledger_root']); arch = {v['payload_archive'] for v in ctx['views']}
    bad = [a for a in arch if not (root / a).is_file()] + [v['observation_id'] for v in ctx['views'] if (root / v['payload_archive']).is_file() and int(v['payload_offset']) + int(v['payload_size']) > (root / v['payload_archive']).stat().st_size]
    import shutil
    free = shutil.disk_usage(ctx['g']['resources']['bulk_root']).free; need = int(ctx['g']['resources']['min_free_gib'] * 2 ** 30) + int(ctx['g']['resources']['forecast_bytes'])
    pre = dict(schema='a26-g2pj-preflight-v1', status='preflight: no pixel read, no image decode, nothing registered', views=len(ctx['views']), panoramas=len({v['capture'] for v in ctx['views']}), tiles=len(got), bodies_digest=CO.digest(got), fetch_ledger=ctx['rep']['ledger_after'],
               original=dict(verdict=ctx['vd0'], failed_views=sorted(ctx['M0'][~ctx['M0'].passed].observation_id)), entry=dict(name=entry['name'], test_identity=entry['test_identity'], parents=parents, new_units=0, units=len(entry['units'])),
               resources=dict(ok=bool(free >= need and not bad), bulk_free_bytes=int(free), required_bytes=need, archives=len(arch), archive_problems=bad), resource_ledger=resource_ledger(ctx['g'], len(ctx['views'])), passed=bool(free >= need and not bad),
               statement='the original G2-P verdict and thresholds are preserved; G2-PJ is a separate development diagnostic and never a retroactive pass')
    enc = dict(encoding=ENCODING, producer=inputs['producer'], runtime=rt, statement='the producer-equivalent encoding is fixed to the pinned producer call; the installed encoder is not the unrecorded historical one')
    sd.mkdir(parents=True, exist_ok=True); CO.save_parquet(pd.DataFrame(ctx['views']), sd / S_PRE.outputs['views']); CO.save_parquet(ctx['T'].assign(body_sha256=ctx['T'].key.map(got)), sd / S_PRE.outputs['tiles'])
    CO.save_json(sd / S_PRE.outputs['entry'], entry); CO.save_json(sd / S_PRE.outputs['encoding'], enc); CO.save_json(sd / S_PRE.outputs['preflight'], pre)
    return S_PRE.write(sd, rsha, inputs, dict(preflight=dict(views=pre['views'], tiles=pre['tiles'], passed=pre['passed'])), log)


def gate(recipe, base_sha, inputs, entry, rt):
    g = recipe['g2pj']; p = _pin(g.get('preflight_record'), 'reviewed preflight record'); r = CO.load_json(p); rc = r.get('receipt') or {}
    if rc.get('stage') != S_PRE.name or rc.get('code') != CO.code_hashes(CODE) or rc.get('recipe_sha256') != base_sha or r.get('recipe_sha256') != base_sha: raise Refused('the preflight record was made by other code / under another recipe: refused')
    outs = rc.get('outputs') or {}
    if set(outs) != set(PRE_OUTPUTS) or any(outs[k].get('path') != v for k, v in PRE_OUTPUTS.items()): raise Refused('the preflight receipt does not name exactly the registered outputs: refused')
    for k, e in outs.items():
        f = p.parent / e['path']
        if not f.is_file() or f.stat().st_size != e.get('bytes') or CO.sha(f) != e.get('sha256'): raise Refused(f'preflight output {k} is missing or differs from its receipt: refused')
    if rc.get('inputs') != inputs: raise Refused('the preflight was made from other inputs (records, views, tiles, ledger, bodies, history pin, encoding or producer): refused')
    pre = CO.load_json(p.parent / outs['preflight']['path']); pe = CO.load_json(p.parent / outs['entry']['path']); enc = CO.load_json(p.parent / outs['encoding']['path'])
    if not pre.get('passed') or pe != entry: raise Refused('the preflight did not pass or names another development entry: refused')
    if enc.get('runtime') != rt: raise Refused('the runtime identity (python / Pillow / libjpeg / numpy / OpenCV / pyequilib) differs from the reviewed preflight: refused')
    return dict(reviewed_base=g['reviewed_base'], preflight_record=g['preflight_record'])


def execute(recipe, ctx, entry, got, sd, rsha, inputs, log, render, read_crop):
    g = ctx['g']; H = NT.open_history_bounded(recipe['exposure_history'], float(g['lock_timeout_s']))
    try:
        GD2.dev_history_extension(H, recipe['exposure_history']['expected'], entry['test_identity'])   # BEFORE completed reuse and a fresh run
        rec = S_RUN.complete(sd, rsha, inputs, log)
        if rec is not None:
            GD2.exact_registration(H, entry); xo = CO.load_json(sd / S_RUN.outputs['exposure'])
            if {k: xo.get(k) for k in entry} != entry: raise Refused('the completed exposure output names another development entry: refused')
            return rec
        sd.mkdir(parents=True, exist_ok=True); render = render or GP1.default_render(ctx['bg']); read_crop = read_crop or GP1.default_read_crop(ctx['bg'])
        e, how, parents = XD2.register(H, entry)   # BEFORE the first crop read
        store = RR.Store(ctx['cfg']['raw_store_root']); rows = []; t0 = time.time()
        for c, tc in ctx['T'].groupby('capture'):   # one panorama at a time
            tiles = {(int(t.x), int(t.y)): store.get_bytes(got[t.key]) for t in tc.itertuples(index=False)}; tr = tc.iloc[0]
            eq = GP1.stitch(tiles, int(tr.width), int(tr.height), int(tr.tile_w), int(tr.tile_h), ctx['cfg']['streetlevel_pins'])
            for v in [x for x in ctx['views'] if x['capture'] == c]:
                vv = pd.Series(v); r = np.asarray(render(eq, GP1.YAW[v['provider_view']], 90.0).convert('RGB')); s = read_crop(vv)
                rows.append(dict(capture=c, observation_id=v['observation_id'], provider_view=v['provider_view'], **view_rows(r, s)))
            del eq, tiles
        M = pd.DataFrame(rows).merge(ctx['M0'][['observation_id', 'shift_px', 'ecc_max_displacement_px', 'mean_abs', 'p99_abs', 'passed']].rename(columns=lambda k: k if k == 'observation_id' else f'a24_{k}'), on='observation_id', how='left')
        ctl = dict(synthetic=synthetic_control(), per_view_encoder_deterministic=bool(M.encoder_deterministic.all()), per_view_floor_mean_abs=dict(min=float(M.floor_mean_abs.min()), max=float(M.floor_mean_abs.max())))
        res = dict(schema='a26-g2pj-results-v1', role=XD2.ROLE, views=int(len(M)), original=dict(verdict=ctx['vd0'], passed=int(ctx['M0'].passed.sum()), statement='the a24 G2-P verdict stands (NOT recovered); G2-PJ never changes it'),
                   unencoded=dict(passed=int(M.unencoded_passed.sum()), reproduces_a24=bool(np.allclose(M.unencoded_mean_abs, M.a24_mean_abs, atol=1e-9))), encoded=dict(passed=int(M.encoded_passed.sum()), criterion='the unchanged a24 criterion, applied to the encoded round trip as a separate diagnostic'),
                   encoding=ENCODING, runtime=inputs['runtime'], seconds=round(time.time() - t0, 1), statement='development diagnostic only: no retroactive pass, no criterion change, no camera qualification')
        CO.save_json(sd / S_RUN.outputs['exposure'], dict(e, registration=how, parents=parents)); CO.save_parquet(M, sd / S_RUN.outputs['metrics']); CO.save_json(sd / S_RUN.outputs['control'], ctl); CO.save_json(sd / S_RUN.outputs['results'], res)
        return S_RUN.write(sd, rsha, inputs, dict(results=dict(views=res['views'], unencoded_passed=res['unencoded']['passed'], encoded_passed=res['encoded']['passed'])), log)
    finally: H.__exit__()
