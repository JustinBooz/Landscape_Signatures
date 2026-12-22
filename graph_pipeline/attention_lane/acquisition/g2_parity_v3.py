"""Stages `g2p_plan` / `g2p_fetch` / `g2p_compare`, version 3 (a23; Codex a22 review A22-P1). A copy of `g2_parity_v2` (a22), with one change.
v2 stays frozen unchanged because the a22 plan receipt binds it.

The change (A22-P1):
  - v2 checked the exposure-history rule (g2_dev_v2.dev_history_extension: after the pin, only validated development-only registrations) on
    the FRESH compare path only. Completed compare reuse returned after its exact-registration check without it, so a later fresh registration
    was accepted on reuse (stale context; the reviewer's probe_reuse.py).
  - v3 checks the history rule right after the bounded history is opened, BEFORE both completed reuse and a fresh compare. The exact-registration
    check of completed reuse is kept.
  - Everything else is v2 unchanged. Only the code identity differs, and with it the request dependencies and the development entry identity.

The v2 module docstring follows, unchanged in substance.

What a pass can show is unchanged: a FUNCTIONAL, DOMAIN-LIMITED check that the pinned producer, applied to today's tiles of these panoramas,
reproduces the stored corpus crops within the predeclared tolerance. It cannot establish the unrecorded historical environment. The worst-face
reading and the ECC rotation check are development instruments, never camera qualification.

What v2 repairs:
  * A21-P1, the plan record is authenticated before ANY plan field is read, for fetch AND compare (`authenticated_plan`):
      - the record digest, stage, code identity and base recipe;
      - the exact registered output set and paths;
      - every output's digest and size against the receipt (a missing output refuses);
      - the receipt inputs equal to the live ones;
      - the tile table equal to the live plan row for row (key, order, panorama, zoom, x, y, canvas, tile size);
      - the capacity within the caps and the plan's ledger state equal to its receipt.
  * `verify_bodies` binds every attempt of a planned tile:
      - each reservation is EXACTLY this tile's request identity (endpoint, panorama / zoom / x / y, header names, dependencies), kind pixel_tile;
      - at most one 'ok' completion per tile, and it must carry:
          . transport outcome ok, status 200, the pinned host and path;
          . the completion key and the transport body hash;
          . exactly one non-empty result record naming this tile (key, panorama, zoom, x, y) with its dimensions and the body hash as its stored
            digest;
      - the stored bytes hash to that digest, have the recorded size and decode (header) to the tile size;
      - a non-ok completion carries no record.
    A content digest alone never proves tile coordinates.
  * Ledger history:
      - fetch and compare both require the phase ledger at the plan's state, extended only by this plan's own tiles (and charged waits);
      - compare also requires the authenticated completed fetch record of the same reviewed plan and the ledger EXACTLY at that fetch's final state;
      - completed fetch reuse requires the ledger exactly at its report's final state.
  * Development identity (`entry_identity`): the recipe's development entry must equal the identity recomputed from the recipe core and this
    code before anything is opened. Compare registers it (exposure_dev_v2) only after the history extends its pin by nothing else. Completed compare
    reuse requires the exact entry already registered (read-only: it never registers) and equal to the exposure output. After the history pin, only
    registrations of validated development-only entries may follow (g2_dev_v2.dev_history_extension)."""
import copy, hashlib, io, time
from pathlib import Path
import pandas as pd
from . import common as CO, exposure as EX, exposure_dev_v2 as XD2, native_te as NT, screen_budget as SB, screen_requests as SR, transport as TR, raw_records as RR, providers as P, p4_refresh as PR, g2_refresh as GR, g2_dev as GD, g2_dev_v2 as GD2, g2_parity as GP1

CODE = {**GP1.CODE, **GD2.CODE, 'acquisition/g2_parity_v3.py': CO.HERE / 'g2_parity_v3.py'}
PACKAGES = GP1.PACKAGES
PLAN_OUTPUTS = dict(plan='plan.json', tiles='tiles.parquet')
S_PLAN = CO.Stage('g2p_plan', PLAN_OUTPUTS, CODE, PACKAGES)
S_FETCH = CO.Stage('g2p_fetch', dict(report='report.json'), CODE, PACKAGES)
S_CMP = CO.Stage('g2p_compare', dict(exposure='exposure.json', metrics='metrics.parquet', verdict='verdict.json'), CODE, PACKAGES)
EXECUTION_FIELDS = GP1.EXECUTION_FIELDS
TILE_COLUMNS = ['order', 'key', 'capture', 'pano', 'zoom', 'x', 'y', 'width', 'height', 'tile_w', 'tile_h']
TILE_KIND = 'pixel_tile'
YAW, CRITERION, TILE_HEADERS = GP1.YAW, GP1.CRITERION, GP1.TILE_HEADERS
tile_plan, entry_for, pinned_headers_ok, stitch, metrics, passes, compare_capture = GP1.tile_plan, GP1.entry_for, GP1.pinned_headers_ok, GP1.stitch, GP1.metrics, GP1.passes, GP1.compare_capture


class BindingRefused(RuntimeError):
    """A plan output, ledger attempt, stored body, ledger history or development identity does not match what it must bind."""


# ------------------------------------------------------------------------------------------------------------------------ tiles and bodies
def tile_interpreter(t, store):
    """200 + a decodable JPEG of exactly the tile size. The body is stored content-addressed BEFORE its completion names it, and the record names
    the tile it answers (key, panorama, zoom, x, y), its dimensions, its size and the transport body hash. Anything else is a final failure."""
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
        d = store.put_bytes(body)
        if d != res.get('sha256'): return 'final_failure', None, 'stored digest differs from the transport body hash'
        return 'ok', dict(records=[dict(key=t.key, pano=str(t.pano), zoom=int(t.zoom), x=int(t.x), y=int(t.y), width=size[0], height=size[1], bytes=len(body), tile_sha256=d, body_sha256=res['sha256'])]), 'tile'
    return interpret


def verify_bodies(L, T, store, deps):
    """{key: body digest} of every planned tile with an admitted body, after binding EVERY ledger attempt of the planned tiles (see the module
    docstring). Refuses (BindingRefused) on any substitution, changed request / dependencies, missing or multiple records, foreign coordinates,
    wrong dimensions, or a missing / corrupt / mis-sized stored body."""
    from PIL import Image
    out = {}
    for t in T.itertuples(index=False):
        req = P.request_identity('google', t.key, entry_for(t), deps); oks = []
        for q, c in L.history('google', t.key):
            if q.get('kind') != TILE_KIND or q.get('request') != req: raise BindingRefused(f'{t.key}: attempt {q.get("attempt")} was reserved under another request identity / dependencies: refused')
            if c is None: continue   # an interrupted reservation: charged at its maximum, no body
            rd = c.get('record') or {}; res = c.get('result')
            if rd.get('key') != t.key or c.get('key') != t.key: raise BindingRefused(f'{t.key}: attempt {q.get("attempt")} completes another key: refused')
            if rd.get('state') != 'ok':
                if res not in (None, {}) and (not isinstance(res, dict) or res.get('records')): raise BindingRefused(f'{t.key}: a non-ok completion carries tile records: refused')
                continue
            oks.append((q, c))
        if not oks: continue
        if len(oks) > 1: raise BindingRefused(f'{t.key}: {len(oks)} ok completions for one tile: refused')
        q, c = oks[0]; rd = c['record']; recs = (c.get('result') or {}).get('records') if isinstance(c.get('result'), dict) else None
        if not isinstance(recs, list) or len(recs) != 1 or not isinstance(recs[0], dict) or not recs[0]: raise BindingRefused(f'{t.key}: the ok completion does not hold exactly one non-empty tile record: refused')
        r = recs[0]; bh = rd.get('sha256')
        checks = (('transport outcome', rd.get('outcome') == 'ok' and rd.get('status') == 200), ('endpoint', (rd.get('host'), rd.get('path')) == (GP1.TILE_HOST, GP1.TILE_PATH)),
                  ('tile identity', (r.get('key'), r.get('pano'), r.get('zoom'), r.get('x'), r.get('y')) == (t.key, str(t.pano), int(t.zoom), int(t.x), int(t.y))),
                  ('dimensions', (r.get('width'), r.get('height')) == (int(t.tile_w), int(t.tile_h))),
                  ('body hash', isinstance(bh, str) and len(bh) == 64 and r.get('tile_sha256') == bh and r.get('body_sha256') == bh), ('body size', isinstance(r.get('bytes'), int) and r.get('bytes') == rd.get('decoded_bytes')))
        bad = [n for n, ok in checks if not ok]
        if bad: raise BindingRefused(f'{t.key}: the ok completion does not bind its {", ".join(bad)}: refused')
        try: b = store.get_bytes(bh)
        except RR.SourceRecordRefused as ex: raise BindingRefused(f'{t.key}: {ex}') from None
        if hashlib.sha256(b).hexdigest() != bh or len(b) != r['bytes']: raise BindingRefused(f'{t.key}: the stored body differs from its completion: refused')
        try:
            with Image.open(io.BytesIO(b)) as im: size = im.size
        except Exception: raise BindingRefused(f'{t.key}: the stored body is not a decodable image: refused') from None
        if size != (int(t.tile_w), int(t.tile_h)): raise BindingRefused(f'{t.key}: the stored body is {size}, not the tile size: refused')
        out[t.key] = bh
    return out


# ------------------------------------------------------------------------------------------------------------------------ development identity
def recipe_core(recipe):
    r = copy.deepcopy(recipe); r['g2p'].pop('development_entry', None)
    for sec, k in EXECUTION_FIELDS: r[sec].pop(k, None)
    return r


def entry_identity(recipe):
    """Every identity field of the development entry that follows from the recipe core and this code (all but units, reuses, closure)."""
    g = recipe['g2p']; core = CO.digest(recipe_core(recipe)); caps = sorted(g['captures']); views = sorted(v['observation_id'] for c in caps for v in g['views'][c])
    tid = CO.digest(dict(kind='g2p', captures=caps, views=views, tiles=g['expected']['tiles_digest'], recipe_core=core, code=CO.code_hashes(CODE)))
    return dict(schema=EX.SCHEMA, name=f'g2p_dev2_{tid[:16]}', test_identity=tid, mode=XD2.MODE, role=XD2.ROLE, rule=XD2.RULE, captures=caps, new_pixel_reads=len(views), reanalysis_of=None, recipe_sha256=core, source_identity=CO.digest(CO.code_hashes(CODE)))


def development_entry(recipe, units, reuses, closure):
    return dict(entry_identity(recipe), reuses=sorted(reuses), units=sorted(units), closure=closure)


def check_entry(recipe):
    e = recipe['g2p'].get('development_entry')
    try: XD2.validate(e)
    except EX.HistoryRefused as ex: raise BindingRefused(f'the development entry is invalid ({ex})') from None
    want = entry_identity(recipe); diff = sorted(k for k in want if e.get(k) != want[k])
    if diff: raise BindingRefused(f'the development entry differs from the identity of this recipe and code in {diff}: refused')
    if set(recipe['g2p']['captures']) != set(recipe['g2p']['views']): raise BindingRefused('the stored views do not name exactly the parity captures: refused')
    return e


# ------------------------------------------------------------------------------------------------------------------------ authenticated records
def _authenticated(pin, stage, outputs, label):
    """(record path, record, receipt) of a pinned stage record whose registered outputs all exist and match the receipt (path, size, digest)."""
    if not pin or not pin.get('path') or not Path(pin['path']).is_file() or CO.sha(pin['path']) != pin.get('sha256'): raise BindingRefused(f'the {label} record is missing or differs from its pin: refused')
    p = Path(pin['path']); r = CO.load_json(p); rc = r.get('receipt') or {}
    if rc.get('stage') != stage.name or rc.get('code') != CO.code_hashes(CODE): raise BindingRefused(f'the {label} record was made by another stage / code: refused')
    outs = rc.get('outputs') or {}
    if set(outs) != set(outputs) or any(outs[k].get('path') != v for k, v in outputs.items()): raise BindingRefused(f'the {label} receipt does not name exactly the registered outputs: refused')
    for k, e in outs.items():
        f = p.parent / e['path']
        if not f.is_file(): raise BindingRefused(f'{label} output {k} is missing: refused')
        if f.stat().st_size != e.get('bytes') or CO.sha(f) != e.get('sha256'): raise BindingRefused(f'{label} output {k} differs from its receipt: refused')
    return p, r, rc


def authenticated_plan(recipe, base_sha, base_inputs, T):
    """The reviewed plan, authenticated before any of its fields is used. Returns (plan, capacity)."""
    p, r, rc = _authenticated(recipe['g2p'].get('preflight_record'), S_PLAN, PLAN_OUTPUTS, 'plan')
    if rc.get('recipe_sha256') != base_sha or r.get('recipe_sha256') != base_sha: raise BindingRefused('the plan record was made under another recipe: refused')
    inp = dict(rc.get('inputs') or {}); led = inp.pop('ledger', None)
    if inp != base_inputs: raise BindingRefused('the plan record was made from other inputs (binding, tiles, dependencies or prior phases): refused')
    Tp = pd.read_parquet(p.parent / rc['outputs']['tiles']['path'])
    if list(Tp.columns) != TILE_COLUMNS or Tp.to_dict('records') != T[TILE_COLUMNS].to_dict('records'): raise BindingRefused('the plan tile table differs from the live plan in identity, order or geometry: refused')
    pl = CO.load_json(p.parent / rc['outputs']['plan']['path']); caps = recipe['provider_screen']['caps']; att = pl.get('attempts') or {}; cap = att.get('max_attempts')
    if pl.get('ledger') != led or pl.get('tiles') != len(T) or pl.get('tiles_digest') != CO.digest(T.key.tolist()): raise BindingRefused('the plan names another ledger state or tile list than its receipt: refused')
    if not isinstance(cap, int) or not len(T) <= cap <= min(int(caps['total']['attempts']), int(caps['providers']['google']['attempts'])) or att.get('first_attempts') != len(T): raise BindingRefused('the plan capacity lies outside the phase caps: refused')
    return pl, cap


def authenticated_fetch(recipe, out, release, base_inputs):
    """Compare: the completed fetch record of the SAME reviewed plan (same base and plan pins), authenticated with its report."""
    fd = Path(out) / S_FETCH.name; rp = fd / f'{S_FETCH.name}.json'
    if not rp.is_file(): raise BindingRefused('compare needs the completed fetch record: refused')
    p, r, rc = _authenticated(dict(path=str(rp), sha256=CO.sha(rp)), S_FETCH, S_FETCH.outputs, 'fetch')
    if rc.get('inputs') != dict(base_inputs, release=release): raise BindingRefused('the fetch record belongs to another reviewed plan / inputs: refused')
    return CO.load_json(fd / rc['outputs']['report']['path']), CO.sha(rp)


def gate(recipe, L, T, base_inputs, stage):
    """Release, the reviewed plan-only base (only EXECUTION_FIELDS differ), the authenticated plan, and the ledger at the plan's state extended only by
    this plan's own tiles. Returns (release, plan, capacity)."""
    g = recipe['g2p']; net = recipe['provider_screen'].get('network')
    if g.get('stage') != stage or (stage == 'fetch' and net is not True) or (stage == 'compare' and net is not False): raise GR.NetworkNotReleased(f'G2-P {stage} is not released: refused before any reservation / registration')
    rb = g.get('reviewed_base') or {}
    if not rb.get('path') or not Path(rb['path']).is_file() or CO.sha(rb['path']) != rb.get('sha256'): raise BindingRefused('the reviewed base recipe is missing or differs from its pin: refused')
    base = CO.load_json(rb['path']); a, b = copy.deepcopy(base), copy.deepcopy(recipe)
    for sec, k in EXECUTION_FIELDS: a[sec].pop(k, None); b[sec].pop(k, None)
    if a != b or base['g2p'].get('stage') != 'plan' or base['provider_screen'].get('network') is not False: raise BindingRefused('the execution recipe differs from the reviewed plan-only base beyond the release fields: refused')
    pl, cap = authenticated_plan(recipe, rb['sha256'], base_inputs, T)
    if not PR.own_extension(L, pl['ledger'], set(T.key)): raise BindingRefused('the G2-P ledger moved since the reviewed plan other than by its own tiles: refused')
    return dict(reviewed_base=rb, preflight_record=g['preflight_record']), pl, cap


# ------------------------------------------------------------------------------------------------------------------------ stages
def run(recipe, rsha, out, log=print, http=None, sleep=time.sleep, clock=time.time, registry=None, render=None, read_crop=None, rec_override=None):
    CO.import_closure(CODE, PACKAGES); g = recipe['g2p']; cfg = recipe['provider_screen']
    if g.get('stage') not in ('plan', 'fetch', 'compare'): raise RuntimeError(f'unknown g2p stage {g.get("stage")!r}: refused')
    auth = cfg.get('authorization') or {}
    if auth.get('tranche') != 'G2' or auth.get('phase') != 'G2-P': raise RuntimeError('the authorization does not name G2-P: refused (one authorization per phase)')
    if not pinned_headers_ok(): raise RuntimeError('the tile header set differs from the pinned streetlevel route: refused')
    entry = check_entry(recipe)   # the development identity follows from this recipe and code: refused before anything is opened
    rec = rec_override(recipe) if rec_override else GD.g2d_outcome(g['g2d'])[0]
    T, ref = tile_plan(rec, g['captures'], g['max_tiles_per_panorama'])
    if CO.digest(T.key.tolist()) != g['expected']['tiles_digest'] or len(T) != g['expected']['tiles'] or ref: raise RuntimeError('the tile list differs from the reviewed plan: refused')
    deps = CO.digest(dict(code=CO.code_hashes(CODE), streetlevel=cfg['streetlevel_pins'], headers=TILE_HEADERS, timeouts=cfg['timeouts'], retry=cfg['retry']))
    priors = GP1.prior_check(recipe); L = SB.ledger_for(recipe, registry)
    try:
        if any(str(L.path) == p['ledger']['path'] for p in priors): raise RuntimeError('the phase ledger is a closed earlier phase\'s ledger: refused')
        base_inputs = dict(ledger_binding=SB.binding(recipe), tiles_digest=CO.digest(T.key.tolist()), deps=deps, prior=[{k: p[k] for k in ('name', 'ledger')} for p in priors])
        store = RR.Store(cfg['raw_store_root'])
        if g['stage'] == 'plan':
            if cfg.get('network') is not False: raise RuntimeError('a plan recipe must carry provider_screen.network false: refused')
            sd = Path(out) / S_PLAN.name; sd.mkdir(parents=True, exist_ok=True); st = L.state(); rr = S_PLAN.complete(sd, rsha, dict(base_inputs, ledger=st), log)
            if rr is not None: return rr
            bs, cap, att = GR.capacity_check(L, T.assign(group=T.capture))
            if L.state() != st: raise RuntimeError('the ledger changed during planning: refused')
            plan = dict(schema='a23-g2p-plan-v3', status='plan only: NO request', tiles=int(len(T)), tiles_digest=CO.digest(T.key.tolist()), panoramas=int(T.pano.nunique()), refusals=ref, ledger=st, attempts=att, budget=bs, prior=priors, headers=sorted(TILE_HEADERS),
                        route=f'https://{GP1.TILE_HOST}{GP1.TILE_PATH}', criterion=CRITERION, development_entry=dict(name=entry['name'], test_identity=entry['test_identity']),
                        statement='functional, domain-limited parity: it cannot establish the unrecorded historical environment; a development instrument, never camera qualification')
            CO.save_parquet(T[TILE_COLUMNS], sd / S_PLAN.outputs['tiles']); CO.save_json(sd / S_PLAN.outputs['plan'], plan)
            return S_PLAN.write(sd, rsha, dict(base_inputs, ledger=st), dict(plan=dict(tiles=len(T), attempts=att, ledger=st)), log)
        if g['stage'] == 'fetch':
            rel, pl, capacity = gate(recipe, L, T, base_inputs, 'fetch'); sd = Path(out) / S_FETCH.name
            got = verify_bodies(L, T, store, deps)   # BEFORE reuse or any new reservation
            rr = S_FETCH.complete(sd, rsha, dict(base_inputs, release=rel), log)
            if rr is not None:
                rep = CO.load_json(sd / S_FETCH.outputs['report'])
                if rep.get('ledger_after') != L.state(): raise BindingRefused('the ledger moved after the completed fetch: refused')
                if CO.digest(got) != rep.get('bodies_digest'): raise BindingRefused('the completed report names other bodies than the ledger: refused')
                return rr
            sd.mkdir(parents=True, exist_ok=True)
            ctx = dict(network=True, cfg=cfg, http=http or TR.get, sleep=sleep, clock=clock, allowed=P.allowlist({('google', t.key): entry_for(t) for t in T.itertuples(index=False)}))
            rows = {}
            for t in T.itertuples(index=False):
                e = entry_for(t); req = P.request_identity('google', t.key, e, deps); st, comp, H = SR.resolve(L, 'google', e['kind'], t.key, req, None)
                if st == 'open' and not H:
                    with TR.guard(): st, comp, H = GP1.attempt_once(L, t.key, e, req, tile_interpreter(t, store), ctx)
                rows[t.key] = st
            slack = int(capacity) - sum(L.totals('google', key=k)[0] for k in T.key)
            for t in T.itertuples(index=False):
                e = entry_for(t); req = P.request_identity('google', t.key, e, deps); st, comp, H = SR.resolve(L, 'google', e['kind'], t.key, req, None)
                while st == 'open' and slack > 0:
                    slack -= 1
                    with TR.guard(): st, comp, H = GP1.attempt_once(L, t.key, e, req, tile_interpreter(t, store), ctx)
                rows[t.key] = st
            got = verify_bodies(L, T, store, deps)
            if GP1.prior_check(recipe) != priors: raise RuntimeError('a closed earlier phase moved during this fetch: refused')
            CO.save_json(sd / S_FETCH.outputs['report'], dict(schema='a23-g2p-fetch-v3', states=rows, bodies=len(got), bodies_digest=CO.digest(got), plan_ledger=pl['ledger'], ledger_after=L.state(), totals_after=L.summary()['total'], prior=priors, slack_left=slack))
            return S_FETCH.write(sd, rsha, dict(base_inputs, release=rel), dict(report=dict(bodies=len(got))), log)
        # ---------------------------------------------------------------- compare (local; development pixels)
        rel, pl, _ = gate(recipe, L, T, base_inputs, 'compare'); rep, fsha = authenticated_fetch(recipe, out, rel, base_inputs)
        if rep.get('ledger_after') != L.state(): raise BindingRefused('the G2-P ledger is not exactly at its completed fetch state: refused')
        got = verify_bodies(L, T, store, deps)
        if CO.digest(got) != rep.get('bodies_digest'): raise BindingRefused('the ledger bodies differ from the completed fetch report: refused')
        sd = Path(out) / S_CMP.name; inputs = dict(base_inputs, release=rel, fetch_record=fsha, ledger=L.state(), bodies=CO.digest(got), development_entry=EX.entry_digest(entry))
        H = NT.open_history_bounded(recipe['exposure_history'], float(g['lock_timeout_s']))
        try:
            GD2.dev_history_extension(H, recipe['exposure_history']['expected'], entry['test_identity'])   # A22-P1: BEFORE completed reuse and a fresh compare alike
            rr = S_CMP.complete(sd, rsha, inputs, log)
            if rr is not None:   # completed reuse: the exact entry must already be registered (read-only; never registers)
                GD2.exact_registration(H, entry); xo = CO.load_json(sd / S_CMP.outputs['exposure'])
                if {k: xo.get(k) for k in entry} != entry: raise BindingRefused('the completed exposure output names another development entry: refused')
                return rr
            sd.mkdir(parents=True, exist_ok=True); render = render or GP1.default_render(g); read_crop = read_crop or GP1.default_read_crop(g)
            e, how, parents = XD2.register(H, entry)   # BEFORE the first stored crop is read
            rows = []
            for c, tc in T.groupby('capture'):
                if not all(k in got for k in tc.key): rows.append(dict(capture=c, observation_id='', provider_view='', passed=False, why='a tile is missing (failed fetch): no stitching around it')); continue
                tiles = {(int(t.x), int(t.y)): store.get_bytes(got[t.key]) for t in tc.itertuples(index=False)}
                views = pd.DataFrame(g['views'][c])
                for r in compare_capture(tiles, tc.iloc[0], views, render, read_crop, cfg['streetlevel_pins']): rows.append(dict(capture=c, why='', **r))
            Mx = pd.DataFrame(rows); ok = bool(len(Mx) and Mx.passed.all())
            CO.save_json(sd / S_CMP.outputs['exposure'], dict(e, registration=how, parents=parents)); CO.save_parquet(Mx, sd / S_CMP.outputs['metrics'])
            CO.save_json(sd / S_CMP.outputs['verdict'], dict(schema='a23-g2p-verdict-v3', recovered=ok, criterion=CRITERION, views=int(len(Mx)), failed=int((~Mx.passed).sum()) if len(Mx) else 0,
                                                             scope='this route and these panoramas only; functional parity; a development instrument, never camera qualification; the historical environment stays unrecorded'))
            return S_CMP.write(sd, rsha, inputs, dict(verdict=dict(recovered=ok)), log)
        finally: H.__exit__()
    finally: L.close()
