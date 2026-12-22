"""Stages `g2dx2_preflight` / `g2dx2` (a31; Codex a30 review): the G2-DX2 development diagnostic on the historical stored producer crops of the
375 G2-D2 captures, i.e. the 100 whole groups allocated to development in a30. Built and certified on CPU / fake data in a31; only the no-pixel
preflight is executed, and a run needs review.

Reused unchanged (g2_dev):
  - membership: producer-view provenance (g2_plan.view_provenance), FACE_OF_VIEW, google_ta.corresponding_pairs within one group at 2..15 m
    (union of both signs, so the pair list does not depend on any reading);
  - items: FOV 90 and the estimator-enabling placeholder face;
  - the TE / TA reading tables: reading-selection-v2, thresholds checked equal to the executed G2-DX recipe's;
  - group yields and the resource-ledger formula;
  - the bound feature producer and binding (checked equal to the frozen binding), and the pair matcher.

New:
  * metadata: the executed G2-D2 run, authenticated through its frozen a30 record. Its key table is the reviewed preflight's, reached through the
    pins of the execution recipe. Every admitted answer is re-verified against the G2-D2 ledger (read-only);
  * allocation: the exact registered development allocation (full entry) of the role allocation register. Every read capture lies in it; the
    exposure entry covers exactly its captures and units (every provider, whole groups, complete closure);
  * exposure: `development-fresh-v1` (exposure_dev_fresh), registered BEFORE the first pixel. Completed reuse requires the exact registration and
    never registers;
  * frozen before pixels (preflight outputs, bound by the release gate):
      - the views with crop / face / FOV / rotation provenance and source hashes;
      - the reading-free pairs;
      - the recorded-tilt strata (secondary only);
      - the entry and the resource plan;
  * finite resources per attempt: a wall deadline (SIGALRM), CPU / wall / storage caps checked at each phase boundary, and a persistent attempt
    log with at most `max_attempts` attempts. A reached cap stops the run, which resumes from its bound feature shards and match chunks;
  * results: the fresh-panel decision (primary), kept apart from the secondary strata and from a pooled diagnostic with the prior G2-DX panel.
Development only: no face is qualified. The fresh panel is not held-out validation and not a verified independent campaign. No G2-V sizing is
computed here."""
import copy, json, math, os, resource, signal, time
from pathlib import Path
import numpy as np, pandas as pd
from encounter_data import camera as CM
from . import common as CO, exposure as EX, exposure_dev_fresh as XF, dev_allocation_v2 as DA, native_te as NT, t1b_front as TB, google_ta as GT, g2_dev as GD, g2_refresh as GR, screen_budget as SB, raw_records as RR, providers as P

CODE = {**GD.CODE, **{f'acquisition/{n}': CO.HERE / n for n in ('dev_allocation.py', 'dev_allocation_v2.py', 'exposure_dev_fresh.py', 'g2_dev2.py')}}
PACKAGES = GD.PACKAGES
PRE_OUTPUTS = dict(preflight='preflight.json', items='items.parquet', pairs='pairs.parquet', strata='strata.parquet', entry='entry.json', plan='plan.json')
RUN_OUTPUTS = dict(test_identity='test_identity.json', exposure='exposure.json', features_manifest='features_manifest.json', tilt='tilt.parquet', matches='matches.parquet', observations='observations.parquet', results='results.json', diagnostics='diagnostics.json')
S_PRE = CO.Stage('g2dx2_preflight', PRE_OUTPUTS, CODE, PACKAGES)
S_RUN = CO.Stage('g2dx2', RUN_OUTPUTS, CODE, PACKAGES)
EXECUTION_FIELDS = ('stage', 'pixels_released', 'reviewed_base', 'preflight_record')
PHASE, ATTEMPTS = 'G2-D2', 'attempts.jsonl'
PROVENANCE = ('provider_id', 'generation', 'archive_path', 'stored_width', 'stored_height', 'resolve', 'pano_id', 'fov_variant', 'fov_deg', 'crop_version')


class Refused(RuntimeError): pass
class CapReached(RuntimeError): pass


def recipe_core(recipe):
    r = copy.deepcopy(recipe)
    for k in EXECUTION_FIELDS: r['g2dx2'].pop(k, None)
    return r


def _pin(p, label):
    if not p or not p.get('path') or not Path(p['path']).is_file() or CO.sha(p['path']) != p.get('sha256'): raise Refused(f'the {label} is missing or differs from its pin: refused')
    return Path(p['path'])


# ------------------------------------------------------------------------------------------------------------------------ authenticated inputs
def g2d2_outcome(cfg):
    """{capture: heading / pitch / roll / provider_id / source record} of every admitted G2-D2 record, the key table, the report and the identity.
    The run is authenticated through its frozen record; its key table is the reviewed preflight's (execution recipe -> preflight record -> receipt);
    every admitted answer is re-verified against the G2-D2 ledger (read-only) and equals the report's sources."""
    paths, ident = NT.accepted_record(cfg['run'], 'g2d2_refresh'); er = _pin(cfg['execution_recipe'], 'G2-D2 execution recipe'); rec = CO.load_json(cfg['run']['record'])
    if rec['recipe_sha256'] != CO.sha(er): raise Refused('the pinned record is not the G2-D2 run made under the pinned execution recipe: refused')
    r = CO.load_json(er); prp = _pin(r['g2']['preflight_record'], 'reviewed G2-D2 preflight record'); po = CO.load_json(prp)['receipt']['outputs']; kp, pp = prp.parent / po['keys']['path'], prp.parent / po['preflight']['path']
    if CO.sha(kp) != po['keys']['sha256'] or CO.sha(pp) != po['preflight']['sha256']: raise Refused('the reviewed G2-D2 key table / preflight differs from its receipt: refused')
    K = pd.read_parquet(kp).sort_values('order').reset_index(drop=True); pre = CO.load_json(pp); rep = CO.load_json(paths['report']); cfg2 = r['provider_screen']; mods = P.pinned(cfg2['streetlevel_pins'])
    if r['g2'].get('phase') != PHASE or (K.phase != PHASE).any(): raise Refused(f'the G2-D2 recipe / key table is not phase {PHASE}: refused')
    with SB.ledger_for(r, cfg.get('registry')) as L:
        src = GR.verify_sources(L, K, RR.Store(cfg2['raw_store_root']), cfg2, mods, PHASE); out = {}
        if CO.digest(src) != rep['sources']['digest'] or (rec.get('sources') or {}).get('digest') != rep['sources']['digest']: raise Refused('the G2-D2 sources differ from the authenticated ledger answers: refused')
        for x in rep['items']:
            if not x['admitted_record']: continue
            recs = [q for _, c in L.history('google', x['key']) if c is not None and (c.get('record') or {}).get('state') == 'ok' for q in ((c.get('result') or {}).get('records') or []) if q.get('source_record_sha256') == x['source_record_sha256']]
            if len(recs) != 1: raise Refused(f'{x["key"]}: the admitted answer is not exactly one ledger record: refused')
            q = recs[0]; out[x['capture']] = dict(provider_id=str(q['provider_id']), heading_deg=math.degrees(float(q['heading_rad'])) % 360.0, pitch_rad=float(q['pitch_rad']), roll_rad=float(q['roll_rad']), source_record_sha256=x['source_record_sha256'], image_sizes=q.get('image_sizes'), tile_size=q.get('tile_size'))
    return out, K, rep, dict(run=ident, execution_recipe=CO.sha(er), preflight_record=CO.sha(prp), keys=CO.sha(kp), keys_digest=pre['keys']['digest'], sources_digest=rep['sources']['digest'], admitted=len(out), n_keys=int(len(K)))


def allocation_of(cfg):
    """The exact registered development allocation (full entry) and the register state (read-only; never creates)."""
    st, s, ents = DA.peek(cfg['register'])
    if st != 'present' or s != cfg['register']['expected']: raise Refused(f'the allocation register is {st} at {s}, not at its pinned state: refused')
    hit = [e for e in ents if e['identity'] == cfg['identity']]
    if len(hit) != 1 or DA.full_digest(hit[0]) != cfg['full_digest'] or hit[0]['role'] != 'development': raise Refused('the pinned development allocation is not registered with exactly this full entry: refused')
    return hit[0], s, ents


def prior_panel(cfg, sel):
    """The executed G2-DX panel (pooled diagnostic only): its frozen run record, its metadata outcome (re-verified) and its tilt / match tables.
    Its reading rule and thresholds must equal this recipe's."""
    paths, ident = NT.accepted_record(cfg['run'], 'g2dx'); pr = CO.load_json(_pin(cfg['recipe'], 'prior G2-DX execution recipe'))['g2dx']
    if CO.load_json(cfg['run']['record'])['recipe_sha256'] != cfg['recipe']['sha256']: raise Refused('the prior G2-DX record was not made under the pinned recipe: refused')
    if (sel['te_selection'], sel['ta_selection']) != (pr['te_selection'], pr['ta_selection']): raise Refused('the reading-selection rule or thresholds differ from the executed G2-DX: refused (unchanged reading-selection-v2)')
    rec, _, _, gid = GD.g2d_outcome(pr['g2d'])
    return dict(rec=rec, T=pd.read_parquet(paths['tilt']), M=pd.read_parquet(paths['matches']), ident=dict(ident, g2d=gid))


def tilt_deg(m): return math.degrees(math.hypot(math.remainder(m['pitch_rad'], 2 * math.pi), math.remainder(m['roll_rad'], 2 * math.pi)))


def strata_table(rec, groups, thresholds):
    """Frozen before pixels: recorded panorama tilt per capture and its side of each threshold (secondary analyses only)."""
    return pd.DataFrame([dict(capture=c, group=groups[c], recorded_tilt_deg=round(tilt_deg(m), 6), **{f'tilt_ge_{t}': bool(tilt_deg(m) >= float(t)) for t in thresholds}) for c, m in sorted(rec.items())])


def provenance(V, LG, rec, block_of, split_of):
    """The frozen view table: membership plus crop / face / FOV / rotation provenance and the source hashes, from the recorded metadata only."""
    meta = LG.set_index('observation_id'); rows = []
    for r in V.itertuples(index=False):
        L = meta.loc[r.observation_id]; m = json.loads(L.metadata_json) if isinstance(L.metadata_json, str) else {}; q = rec[r.capture]
        rows.append(dict(observation_id=r.observation_id, provider_id=str(L.provider_id), generation=str(L.generation), archive_path=str(L.archive_path), stored_width=int(L.stored_width), stored_height=int(L.stored_height), resolve=m.get('resolve'), pano_id=str(m.get('pano_id')),
                         fov_variant=m.get('fov_variant'), fov_deg=float(m.get('fov_deg') or 0), crop_version=m.get('crop_version'), heading_deg=q['heading_deg'], pitch_rad=q['pitch_rad'], roll_rad=q['roll_rad'], source_record_sha256=q['source_record_sha256'],
                         block=block_of[r.observation_id], split=split_of[r.observation_id]))
    return V.merge(pd.DataFrame(rows, columns=['observation_id', *PROVENANCE, 'heading_deg', 'pitch_rad', 'roll_rad', 'source_record_sha256', 'block', 'split']), on='observation_id', how='left')


def membership_summary(V, Pp, items):
    return dict(views=int(len(V)), views_digest=CO.digest(sorted(V.observation_id)), items_digest=CO.digest([CM.item_identity(it) for it in items]), pairs=int(len(Pp)), pairs_digest=CO.digest(Pp.pair_id.tolist()))


def context(recipe, workers=None, check=True):
    """check=False only for the recipe maker, which computes the expected membership; every stage runs with check=True."""
    g = recipe['g2dx2']; rec, K, rep, ident = g2d2_outcome(g['g2d2']); al, astate, aents = allocation_of(g['allocation'])
    if ident['keys_digest'] != al['source']['keys_digest']: raise Refused('the G2-D2 key table is not the one the development allocation was made from: refused')
    paths14, i14 = NT.accepted_record(g['prep_a14'], 'prep_a14'); G14 = pd.read_parquet(paths14['closure_groups'], columns=['capture', 'group']).astype(str)
    A = G14[G14.group.isin(set(al['groups']))]; groups = dict(zip(A.capture, A.group))
    if sorted(groups) != al['captures'] or sorted(set(groups.values())) != al['groups']: raise Refused('the allocation captures / groups differ from the accepted a14 closure: refused')
    if set(rec) - set(groups): raise Refused('an admitted G2-D2 capture lies outside the development allocation: refused')
    p, im = CO.authenticate_m6(recipe['m6']['consume']); cap = pd.read_parquet(p['captures'], columns=['capture', 'e', 'n', 'm6_component']); pos = cap.set_index('capture')
    views = pd.read_parquet(p['views'], columns=['observation_id', 'source_capture_group', 'provider', 'provider_view', 'split', 'block']); views = views[views.provider == 'google']
    led = _pin(g['images_ledger'], 'images ledger')
    import pyarrow.dataset as ds
    LG = ds.dataset(str(led)).to_table(columns=['observation_id', 'provider_id', 'generation', 'metadata_json', 'archive_path', 'stored_width', 'stored_height', 'payload_archive', 'payload_offset', 'payload_size', 'pixel_sha256', 'jpeg_sha256'], filter=ds.field('provider') == 'google').to_pandas()
    V, Pp = GD.membership(rec, K, views[['observation_id', 'source_capture_group', 'provider', 'provider_view']], LG, groups, pos, g['pair_min_m'], g['pair_max_m'])
    posb = GR.positive_blocks(recipe); vb = views.set_index('observation_id'); block_of = {o: str(vb.at[o, 'block']) for o in V.observation_id}; split_of = {o: str(vb.at[o, 'split']) for o in V.observation_id}
    if any(posb.get(block_of[o]) != split_of[o] for o in V.observation_id): raise Refused('a G2-DX2 view lies outside its own positive block: refused (protection)')
    closure = EX.Closure(cap.capture, cap.m6_component, cap.e, cap.n, float(g['exposure_link_radius_m']), CO.M6_MANIFEST[:12])
    U = {r.capture: closure.units(r.capture, float(r.e), float(r.n)) for r in cap.itertuples(index=False)}; au = set().union(*[U[c] for c in al['captures']])
    if au != set(al['units']): raise Refused('the m6 closure of the allocation captures differs from the allocation units: refused (transitive closure)')
    leak = sorted(c for c, u in U.items() if c not in groups and u & au)
    if leak: raise Refused(f'{len(leak)} captures outside the allocation share its dependence units: refused (incomplete closure)')
    if set().union(*[U[c] for c in set(V.capture)]) - au: raise Refused('the units of the read captures are not inside the allocation: refused')
    d3 = CO.load_json(Path(recipe['d3']['generation']) / recipe['d3']['recipe']); thr = d3['camera']
    meta_items = [dict(group=groups[x['capture']], admitted=bool(x['admitted_record'])) for x in rep['items'] if x['capture'] in groups]
    T = V.assign(archive_path=[str(led.parent / a) for a in V.payload_archive], source_capture_group=V.capture); items = GD.items_of(V, led.parent)
    prior = prior_panel(g['prior_g2dx'], g)
    if set(prior['rec']) & set(rec): raise Refused('the prior G2-DX panel and the fresh panel share captures: refused')
    binding = CM.feature_binding()
    if binding['sha256'] != g['feature_binding_sha256']: raise Refused('the feature binding (decoder / feature code and runtime) differs from the frozen one: refused')
    got = membership_summary(V, Pp, items); x = g.get('expected') or {}
    if check and (not x or any(got[k] != x.get(k) for k in got)): raise Refused(f'the G2-DX2 membership differs from the reviewed recipe ({ {k: got[k] == x.get(k) for k in got} }): refused')
    return dict(recipe=recipe, g=g, rec=rec, K=K, V=V, VP=provenance(V, LG, rec, block_of, split_of), T=T, P=Pp, S=strata_table(rec, groups, g['tilt_strata_deg']), groups=groups, closure=closure, pos=pos, thr=thr, meta_items=meta_items,
                allocation=al, allocation_state=astate, allocations=aents, ident=dict(g2d2=ident, prep_a14=i14, m6=im, prior_g2dx=prior['ident']), prior=prior, items=items, binding=binding, summary=got,
                workers=int(workers or g['workers']), match_workers=int(g['match_workers']), match_chunk=int(g['match_chunk']), history=recipe['exposure_history'], lock_timeout_s=float(g['lock_timeout_s']), producer=CM.produce_features)


# ------------------------------------------------------------------------------------------------------------------------ entry, plan, usage
def dev_entry(ctx, recipe):
    al = ctx['allocation']; core = CO.digest(recipe_core(recipe))
    tid = CO.digest(dict(kind='g2dx2', allocation=al['identity'], captures=al['captures'], views=sorted(ctx['V'].observation_id), recipe_core=core, code=CO.code_hashes(CODE)))
    return dict(schema=EX.SCHEMA, name=f'g2dx2_devf_{tid[:16]}', test_identity=tid, mode=XF.MODE, role=XF.ROLE, rule=XF.RULE, allocation=dict(name=al['name'], identity=al['identity'], full_digest=DA.full_digest(al), register=ctx['allocation_state']),
                captures=list(al['captures']), units=list(al['units']), new_pixel_reads=int(len(ctx['V'])), reanalysis_of=None, recipe_sha256=core, source_identity=CO.digest(CO.code_hashes(CODE)),
                closure=dict(m6=CO.M6_MANIFEST, link_radius_m=float(ctx['g']['exposure_link_radius_m'])))


def plan(ctx):
    """The finite resource ledger: forecasts from the cost basis, the per-attempt caps, the attempt cap, and the gate plan."""
    g = ctx['g']; rl = GD.resource_ledger(g, int(len(ctx['V'])), int(len(ctx['P']))); caps = g['resources']['caps']
    cpu = rl['producer']['cpu_seconds'] + rl['matching']['cpu_seconds']; wall = rl['producer']['cpu_seconds'] / max(1, rl['producer']['workers']) + rl['matching']['wall_seconds']
    cover = dict(cpu=caps['cpu_seconds'] >= cpu, wall=caps['wall_seconds'] >= wall, storage=caps['storage_bytes'] >= rl['storage_bytes_forecast'], ram=rl['ram_gate_covers_forecast'], attempts=int(caps['max_attempts']) >= 1)
    return dict(feature_binding=ctx['binding'], resource_ledger=rl, forecast=dict(cpu_seconds=round(cpu, 1), wall_seconds=round(wall, 1), storage_bytes=int(rl['storage_bytes_forecast'])), caps=caps, caps_cover_forecast=cover,
                total_bound=dict(cpu_seconds=caps['cpu_seconds'] * caps['max_attempts'], wall_seconds=caps['wall_seconds'] * caps['max_attempts'], storage_bytes=caps['storage_bytes']),
                gate=dict(command=f'CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 SETTLE_S=20 scripts/one_off/_gated_run.sh {int(g["resources"]["ram_gate"]["need_gib"])} g2dx2 <baukultur_vpr python> scripts/acquisition/run_acquisition.py --recipe <execution recipe> --out <BULK>/<dir> g2_dev2',
                          ram_gate_gib=int(g['resources']['ram_gate']['need_gib']), workers=dict(producer=int(g['workers']), matcher=int(g['match_workers'])), gpu=0, network=0),
                statement='forecasts, never thresholds. Each attempt has a hard wall deadline and CPU / wall / storage caps checked after production, matching and scoring; at most max_attempts attempts are made (persistent log); a stopped attempt resumes from its bound feature shards and match chunks')


class Usage:
    """CPU seconds (this process and its reaped children), wall seconds and storage bytes of the run directory, since the attempt began."""
    def __init__(self, sd): self.sd = Path(sd); self.t0 = time.time(); self.c0 = self.cpu()
    @staticmethod
    def cpu():
        a, b = resource.getrusage(resource.RUSAGE_SELF), resource.getrusage(resource.RUSAGE_CHILDREN); return a.ru_utime + a.ru_stime + b.ru_utime + b.ru_stime
    def now(self): return dict(cpu_seconds=round(self.cpu() - self.c0, 2), wall_seconds=round(time.time() - self.t0, 2), storage_bytes=int(sum(p.stat().st_size for p in self.sd.rglob('*') if p.is_file())))
    def check(self, caps, phase):
        u = self.now(); over = [k for k in ('cpu_seconds', 'wall_seconds', 'storage_bytes') if u[k] > caps[k]]
        if over: raise CapReached(f'resource cap reached after {phase}: {over} ({u}): stopped (resumable; nothing is scored)')
        return u


def attempts(sd):
    f = Path(sd) / ATTEMPTS
    return [json.loads(l) for l in f.read_text().splitlines() if l.strip()] if f.exists() else []


def log_attempt(sd, row):
    with open(Path(sd) / ATTEMPTS, 'a') as fh: fh.write(json.dumps(row, sort_keys=True) + '\n'); fh.flush(); os.fsync(fh.fileno())


# ------------------------------------------------------------------------------------------------------------------------ stages
def preflight(ctx, sd, rsha, inputs, log=print):
    rec = S_PRE.complete(sd, rsha, inputs, log)
    if rec is not None: return rec
    H = EX.History(ctx['history']['root'], ctx['history']['anchors']); H.__enter__()
    try:
        H.load()
        if H.state() != ctx['history']['expected']: raise EX.HistoryRefused('exposure history is not at its pinned state: refused (re-plan)')
        entry = dev_entry(ctx, ctx['recipe']); al = XF.check(H, entry, ctx['allocations'])
        if any(e.get('test_identity') == entry['test_identity'] for e in H.entries()): raise Refused('the G2-DX2 entry is already registered: refused (registration belongs to the reviewed release)')
        exposed = len(set(entry['units']) & set().union(*[set(e['units']) for e in H.entries()])); hstate = H.state()
    finally: H.__exit__()
    try: DA.guard(ctx['allocations'], 'validation', groups=al['groups']); vguard = 'NOT refused'
    except DA.AllocationRefused as ex: vguard = f'refused: {ex}'
    res = NT.resource_checks(ctx['T'], ctx['g']['resources']); pl = plan(ctx); ok = bool(res['ok'] and all(pl['caps_cover_forecast'].values()) and vguard.startswith('refused'))
    S, V, g = ctx['S'], ctx['V'], ctx['g']; strata = {}
    for t in g['tilt_strata_deg']:
        hi = set(S.capture[S[f'tilt_ge_{t}']]); strata[str(t)] = dict(ge=dict(captures=len(hi), views=int(V.capture.isin(hi).sum())), lt=dict(captures=int(len(S) - len(hi)), views=int((~V.capture.isin(hi)).sum())))
    pre = dict(schema='a31-g2dx2-preflight-v1', status='preflight: no pixel read, no image decode, nothing registered', **ctx['summary'], captures=int(V.capture.nunique()), groups=int(V.group.nunique()), views_by_face={str(int(f)): int((V.face_deg == f).sum()) for f in GT.FACES},
               pairs_by_face={str(int(f)): int((ctx['P'].face_a == f).sum()) for f in GT.FACES}, pair_distance_m=dict(min=float(ctx['P'].dist_m.min()) if len(ctx['P']) else None, max=float(ctx['P'].dist_m.max()) if len(ctx['P']) else None),
               queries='views and reading-free pairs from recorded metadata only (G2-D2 headings, m6 positions, union of both signs); no target, no pixel',
               provenance=dict(provenance_ok=int(len(V)), fov_deg=sorted(set(ctx['VP'].fov_deg)), crop_version=sorted(set(ctx['VP'].crop_version)), generations=sorted(set(ctx['VP'].generation)), blocks=int(ctx['VP'].block.nunique()), splits=sorted(set(ctx['VP'].split))),
               entry=dict(name=entry['name'], test_identity=entry['test_identity'], allocation=al['name'], captures=len(entry['captures']), units=len(entry['units']), new_pixel_reads=entry['new_pixel_reads'], previously_exposed_units=exposed), history=hstate, validation_guard=vguard,
               strata=dict(thresholds_deg=g['tilt_strata_deg'], frozen=strata, role='secondary analyses, frozen before pixels; never a selection'), selection=dict(te=g['te_selection'], ta=g['ta_selection'], rule='reading-selection-v2, unchanged; the fresh panel alone is the decision'),
               resources=res, plan=dict(forecast=pl['forecast'], caps=pl['caps'], total_bound=pl['total_bound'], caps_cover_forecast=pl['caps_cover_forecast']), feature_binding=ctx['binding']['sha256'], g2d2=ctx['ident']['g2d2'], passed=ok,
               statement='development only: no face is qualified; the fresh panel is not held-out validation and not a verified independent campaign')
    sd.mkdir(parents=True, exist_ok=True)
    CO.save_parquet(ctx['VP'], sd / S_PRE.outputs['items']); CO.save_parquet(ctx['P'], sd / S_PRE.outputs['pairs']); CO.save_parquet(S, sd / S_PRE.outputs['strata']); CO.save_json(sd / S_PRE.outputs['entry'], entry); CO.save_json(sd / S_PRE.outputs['plan'], pl); CO.save_json(sd / S_PRE.outputs['preflight'], pre)
    if not ok: raise Refused(f'preflight did not pass (resources {res["ok"]}, caps {pl["caps_cover_forecast"]}, validation guard {vguard[:40]}): refused')
    return S_PRE.write(sd, rsha, inputs, dict(preflight=dict(views=pre['views'], pairs=pre['pairs'], passed=pre['passed'])), log)


def gate(recipe, base, inputs, entry):
    g = recipe['g2dx2']
    if g.get('stage') != 'run' or g.get('pixels_released') is not True: raise Refused('G2-DX2 pixels are not released (g2dx2.stage run + pixels_released true required): refused before any registration')
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '': raise Refused('G2-DX2 runs CPU-only: CUDA_VISIBLE_DEVICES must be empty: refused')
    rb = g['reviewed_base']
    if recipe_core(base) != recipe_core(recipe) or base['g2dx2'].get('stage') != 'preflight' or base['g2dx2'].get('pixels_released') is not False: raise Refused('the execution recipe differs from the reviewed preflight-only base beyond the release fields: refused')
    rec = g.get('preflight_record') or {}; p = _pin(rec, 'reviewed preflight record'); r = CO.load_json(p); rc = r.get('receipt') or {}
    if rc.get('stage') != S_PRE.name or rc.get('code') != CO.code_hashes(CODE) or rc.get('recipe_sha256') != rb['sha256'] or r.get('recipe_sha256') != rb['sha256']: raise Refused('the preflight record was made by other code / under another recipe: refused')
    outs = rc.get('outputs') or {}
    if set(outs) != set(PRE_OUTPUTS) or any(outs[k].get('path') != v for k, v in PRE_OUTPUTS.items()): raise Refused('the preflight receipt does not name exactly the registered outputs: refused')
    for k, e in outs.items():
        f = p.parent / e['path']
        if not f.is_file() or f.stat().st_size != e.get('bytes') or CO.sha(f) != e.get('sha256'): raise Refused(f'preflight output {k} is missing or differs from its receipt: refused')
    if rc.get('inputs') != inputs: raise Refused('the preflight was made from other inputs (G2-D2 outcome, allocation, closure, m6, views, items, pairs, strata, binding, prior G2-DX or history pin): refused')
    pre = CO.load_json(p.parent / outs['preflight']['path']); pe = CO.load_json(p.parent / outs['entry']['path'])
    if not pre.get('passed') or pe != entry: raise Refused('the preflight did not pass or names another development entry: refused')
    return dict(reviewed_base=rb, preflight_record=rec)


def te_input(V, F, verified):
    rows = [dict(observation_id=k, capture=c, face_deg=f, **F.tilt[k]) for k, c, f in zip(V.observation_id, V.capture, V.face_deg) if k in verified and k in F.tilt and F.tilt[k]['est_ok']]
    return pd.DataFrame(rows) if rows else pd.DataFrame(columns=['observation_id', 'capture', 'face_deg', 'est_pitch', 'est_roll'])


def brief(te): return dict(selected=te['selected'], best=te['best'], margin_deg=te['margin_deg'], reason=te['reason'])


def diagnostics(ctx, Tt, M):
    """Secondary strata (frozen before pixels) and the pooled diagnostic with the prior G2-DX panel; never the decision."""
    S, g, out = ctx['S'], ctx['g'], dict(strata={})
    for t in g['tilt_strata_deg']:
        hi = set(S.capture[S[f'tilt_ge_{t}']]); side = {}
        for k, keep in (('ge', hi), ('lt', set(S.capture) - hi)):
            Ts = Tt[Tt.capture.isin(keep)] if len(Tt) else Tt; side[k] = dict(views=int(len(Ts)), captures=len(keep), **brief(GD.te_tables(Ts, ctx['rec'], g['te_selection'])))
        out['strata'][str(t)] = side
    pr = ctx['prior']; te = GD.te_tables(pd.concat([pr['T'], Tt], ignore_index=True), {**pr['rec'], **ctx['rec']}, g['te_selection']); ta, Mok, O = GD.ta_tables(pd.concat([pr['M'], M], ignore_index=True), ctx['thr']['absolute_azimuth'], g['ta_selection'])
    out['pooled'] = dict(te=brief(te), ta=dict(brief(ta), observations=int(len(O))), prior_views=int(len(pr['T'])), prior_pairs=int(len(pr['M'])),
                         role='diagnostic only: the prior panel generated the hypotheses; the decision is the fresh panel alone')
    return out


def execute(ctx, sd, rsha, inputs, entry, log=print):
    g = ctx['g']; caps = g['resources']['caps']; res = NT.resource_checks(ctx['T'], g['resources'])
    if not res['ok']: raise Refused(f'resource check failed before registration: {res}: refused')
    H = NT.open_history_bounded(ctx['history'], ctx['lock_timeout_s'])
    try:
        NT.history_extension(H, ctx['history']['expected'], entry['test_identity'])   # BEFORE completed reuse and any new attempt
        rec = S_RUN.complete(sd, rsha, inputs, log)
        if rec is not None:
            XF.exact_registration(H, entry); xo = CO.load_json(sd / S_RUN.outputs['exposure'])
            if {k: xo.get(k) for k in entry} != entry: raise Refused('the completed exposure output names another development entry: refused')
            return rec
        sd.mkdir(parents=True, exist_ok=True); n = len([a for a in attempts(sd) if a['event'] == 'start'])
        if n >= int(caps['max_attempts']): raise CapReached(f'{n} attempts already made (cap {caps["max_attempts"]}): refused (a new attempt needs review)')
        log_attempt(sd, dict(event='start', attempt=n + 1, at=CO.now(), test_identity=entry['test_identity'])); u = Usage(sd)
        def deadline(*a): raise CapReached(f'wall deadline of {caps["wall_seconds"]} s reached: stopped (resumable)')
        old = signal.signal(signal.SIGALRM, deadline); signal.alarm(int(math.ceil(caps['wall_seconds']))); status = 'failed'
        try:
            e, how, alname = XF.register(H, entry, ctx['allocations'])   # BEFORE the first pixel
            CO.save_json(sd / S_RUN.outputs['test_identity'], dict(test_identity=entry['test_identity'], role=XF.ROLE, code=CO.code_hashes(CODE), feature_binding=ctx['binding']['sha256'], pairs_digest=CO.digest(ctx['P'].pair_id.tolist())))
            CO.save_json(sd / S_RUN.outputs['exposure'], dict(e, history=dict(root=str(H.root), state=H.state()), registration=how)); log(f'fresh development entry {how}: {e["name"]} ({len(e["units"])} units of allocation {alname})')
            fdir = sd / 'features'; _, prod = ctx['producer'](ctx['items'], fdir, ctx['workers'], log); u1 = u.check(caps, 'production')
            ids = {it['key']: CM.item_identity(it) for it in ctx['items']}; F = CM.Features(fdir, set(ids), identities=ids, binding=ctx['binding'])
            miss = sorted(set(ids) - set(F.F))
            if miss: raise Refused(f'{len(miss)} produced views have no feature record: refused (missing features)')
            verified = sorted(k for k in ids if F[k][3]); refused = sorted(set(ids) - set(verified))
            CO.save_json(sd / S_RUN.outputs['features_manifest'], dict(schema='a31-g2dx2-features-v1', features_dir=str(fdir), binding=ctx['binding'], shards={f.name: dict(npz=CO.sha(f), sidecar=CO.sha(CM.sidecar_path(f))) for f in sorted(fdir.glob('features_*.npz'))}, produced=prod['produced'], reused=prod['reused'], views=len(ids), verified=len(verified), refused=refused))
            M, mb = TB.match_pairs(ctx['P'], F, fdir, sd / 'matches_chunks', ctx['match_workers'], ctx['match_chunk'], log, ctx.get('pool_factory')); u2 = u.check(caps, 'matching')
            Tt = te_input(ctx['V'], F, set(verified)); te = GD.te_tables(Tt, ctx['rec'], g['te_selection']); ta, Mok, O = GD.ta_tables(M, ctx['thr']['absolute_azimuth'], g['ta_selection'])
            y = GD.group_yields(ctx['V'], set(verified), Tt, ctx['groups'], ctx['meta_items'], O, ctx['P']); dg = diagnostics(ctx, Tt, M); u3 = u.check(caps, 'scoring')
            out = dict(schema='a31-g2dx2-results-v1', role=XF.ROLE, panel='fresh G2-D2 development panel (the decision)', test_identity=entry['test_identity'], views=len(ids), verified=len(verified), refused=len(refused), pairs=int(len(M)), admitted_pairs=int(len(Mok)), observations=int(len(O)),
                       te=te, ta=ta, group_yields=dict(faces={str(int(f)): v for f, v in y['faces'].items()}, meta=y['meta'], ta={str(int(f)): v for f, v in y['ta'].items()}), usage=dict(production=u1, matching=u2, scoring=u3), caps=caps, attempt=n + 1,
                       statement='development only: no face is qualified; not held-out validation; not a verified independent campaign; no G2-V sizing here')
            CO.save_parquet(Tt, sd / S_RUN.outputs['tilt']); CO.save_parquet(M, sd / S_RUN.outputs['matches']); CO.save_parquet(O, sd / S_RUN.outputs['observations']); CO.save_json(sd / S_RUN.outputs['diagnostics'], dg); CO.save_json(sd / S_RUN.outputs['results'], out)
            r = S_RUN.write(sd, rsha, inputs, dict(results=dict(verified=len(verified), te_selected=te['selected'], ta_selected=ta['selected'], admitted_pairs=int(len(Mok)))), log); status = 'completed'; return r
        except BaseException as ex: status = f'{type(ex).__name__}: {str(ex)[:200]}'; raise
        finally:
            signal.alarm(0); signal.signal(signal.SIGALRM, old); log_attempt(sd, dict(event='end', attempt=n + 1, at=CO.now(), status=status, usage=u.now()))
    finally: H.__exit__()


def inputs_of(ctx):
    """The stage input identity (receipts and the release gate): G2-D2 outcome, allocation, closure, m6, the frozen views / items / pairs / strata, the
    feature binding, the prior panel and the history pin."""
    return dict(g2d2=ctx['ident']['g2d2'], allocation=dict(identity=ctx['allocation']['identity'], full_digest=DA.full_digest(ctx['allocation']), register=ctx['allocation_state']), prep_a14=ctx['ident']['prep_a14'], m6=ctx['ident']['m6'],
                views=CO.digest(ctx['VP'].astype(str).to_dict(orient='records')), items=CO.digest([CM.item_identity(it) for it in ctx['items']]), pairs=CO.digest(ctx['P'].pair_id.tolist()), strata=CO.digest(ctx['S'].astype(str).to_dict(orient='records')),
                feature_binding=ctx['binding']['sha256'], prior_g2dx=ctx['ident']['prior_g2dx'], history=ctx['history']['expected'])


def run(recipe, rsha, out, log=print, workers=None, context_override=None):
    CO.import_closure(CODE, PACKAGES); g = recipe['g2dx2']
    if g.get('stage') not in ('preflight', 'run'): raise Refused(f'unknown g2dx2 stage {g.get("stage")!r}: refused')
    if g['stage'] == 'run':   # release fields and the reviewed base digest BEFORE the base or any input is read
        if g.get('pixels_released') is not True: raise Refused('G2-DX2 pixels are not released (g2dx2.stage run + pixels_released true required): refused before any registration')
        _pin(g.get('reviewed_base'), 'reviewed base recipe')
    ctx = context_override(recipe) if context_override else context(recipe, workers); inputs = inputs_of(ctx)
    if g['stage'] == 'preflight':
        if g.get('pixels_released') is not False: raise Refused('a preflight recipe must carry pixels_released false: refused')
        return preflight(ctx, Path(out) / S_PRE.name, rsha, inputs, log)
    base = CO.load_json(g['reviewed_base']['path']); entry = dev_entry(ctx, base); rel = gate(recipe, base, inputs, entry)
    return execute(ctx, Path(out) / S_RUN.name, rsha, dict(inputs, release=rel), entry, log)
