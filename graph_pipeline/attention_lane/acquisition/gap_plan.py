"""Stage `gap_plan` (a10): CPU gap-closure planning from local evidence (Codex a9 review; cohort_planning/handoff_guidance.md). Metadata only: it reads
no pixel, sends no request, uses no GPU and registers no exposure. Every input is authenticated before use:
  * accepted stage records (settings_plan, native_panel, native_camera from a1; provider_screen from a3; pilot_bind / pilot_extract from a9): the bulk
    record must equal the copy frozen in its accepted generation (generation manifest digest pinned) and every receipt output must equal its receipt
    and its frozen copy;
  * the accepted m6 consumer / closure files through the m6 manifest; the d3 thresholds through the d3 manifest; the pinned images ledger;
  * the exposure history, opened read-only and required to be EXACTLY at its pinned state (a newer exposure makes the fresh pool stale: re-plan);
  * the two authorization ledgers (metadata requests, image assets), opened read-only through their registered bindings for the cumulative balances.

Outputs (deterministic; live disk measurements go to the stage record only):
  * setting_gaps: one row per planned setting (25 represented, 25 excluded, 5 fit reserve): existing m6 captures / views / pairs / protocol lists /
    held targets and groups / campaign evidence / Apple orientation provenance, the screen candidates by selection class, the required arrangement and
    its open gaps;
  * candidate_pool / candidate_gaps: every screen candidate with its selection class, and the at most six exact IDs per setting ranked by recorded own
    camera provenance, acquisition-time evidence and close repeat position (never by embedding similarity or visual ease). Each selected row carries
    own block, full closure (spatial / sequence-contributor / duplicate components, link keys, roles, quarantine), protocol role implications, prior
    exposure against the CURRENT history, eight separate event-evidence fields (asset / capture time / setting / source sequence / session-run /
    contributor / rig-device / dependence block), each recorded | inferred | missing | conflicting, and the gaps it could address with its
    prerequisites. The five exposed pilot captures are never selectable (development_render_diagnostic, permanently);
  * orientation_identity: the corpus Apple orientation (archive metadata JSON or native sidecar) against the live provider record of the same panorama;
  * pair_classes: ordered-pair incidence by class x planned-setting membership x protocol list, with the existing correspondence-check yields as
    UNCERTAIN HEURISTIC forecasts only (prespecified, nonrandom checks: neither bounds nor impossibility evidence; Codex A10-P1);
  * ceiling_incidence + protocol_gaps.structural_ceiling: the EXACT admissible pair / setting incidence of each protocol list and a deterministic
    ceiling mirroring the principal selector, every untested admissible pair granted success, prerequisites stated (A10-P1);
  * camera_gaps: per-face native 2021 deficits under the unchanged d3 thresholds, the fresh local pool, TB / side-face TA local exhaustion counts,
    the domain-extension evidence and the routes that cannot be qualified locally;
  * t1_pool / t1_membership: the proposed local tranche (fresh native back / front tilt validation), whole groups frozen here BEFORE any pixel;
  * protocol_gaps, event_evidence, budgets, tranche_proposal, summary.
Nothing here qualifies a camera, admits an item, releases a request or a pixel, or changes a threshold or an accepted output."""
import hashlib, json, math, time
from pathlib import Path
import numpy as np, pandas as pd
import pyarrow.dataset as ds
from scipy.spatial import cKDTree
from scipy.stats import binom
from metadata_intake import closure as CL
from . import common as CO, exposure as EX, screen_budget as SB

STAGE = 'gap_plan'
OUTPUTS = dict(setting_gaps='setting_gaps.parquet', candidate_pool='candidate_pool.parquet', candidate_gaps='candidate_gaps.parquet', orientation_identity='orientation_identity.parquet', pair_classes='pair_classes.parquet', ceiling_incidence='ceiling_incidence.parquet',
               t1_pool='t1_pool.parquet', t1_membership='t1_membership.parquet', camera_gaps='camera_gaps.json', protocol_gaps='protocol_gaps.json', event_evidence='event_evidence.json', budgets='budgets.json', tranche='tranche_proposal.json', summary='summary.json')
CODE = {'acquisition/__init__.py': CO.HERE / '__init__.py', 'acquisition/common.py': CO.HERE / 'common.py', 'acquisition/exposure.py': CO.HERE / 'exposure.py', 'acquisition/screen_budget.py': CO.HERE / 'screen_budget.py', 'acquisition/gap_plan.py': CO.HERE / 'gap_plan.py',
        **{f'metadata_intake/{n}': CO.LANE / 'metadata_intake' / n for n in ('__init__.py', 'common.py', 'closure.py', 'budget.py')}}
PACKAGES = ('acquisition', 'metadata_intake')
S = CO.Stage(STAGE, OUTPUTS, CODE, PACKAGES)
FACE_NAME = {0: 'back', 2: 'front', 1: 'left', 3: 'right'}
STATES = ('recorded', 'inferred', 'missing', 'conflicting')
INPUT_STAGES = ('settings_plan', 'provider_screen', 'native_panel', 'native_camera', 'pilot_bind', 'pilot_extract')


# ------------------------------------------------------------------------------------------------------------------------ authentication
def accepted_stage(pin, name):
    """(paths, identity, record) of an accepted stage record: the bulk record is the copy frozen in its accepted generation, and every receipt output
    equals its receipt digest and (where frozen) its frozen copy."""
    g = Path(pin['generation']); mp = g / 'source_manifest.json'
    if CO.sha(mp) != pin['manifest_sha256']: raise RuntimeError(f'{name}: generation manifest {mp} differs from the accepted digest: refused')
    man = CO.load_json(mp)['files']; rel = pin['frozen_record']; rp = Path(pin['record'])
    if man.get(rel) is None or CO.sha(rp) != man[rel]: raise RuntimeError(f'{name}: stage record {rp} is not the record frozen in the accepted generation ({rel}): refused')
    rec = CO.load_json(rp); r = rec['receipt']
    if r['stage'] != pin['stage']: raise RuntimeError(f'{name}: record of stage {r["stage"]}, expected {pin["stage"]}: refused')
    paths, outs = {}, {}
    for k, e in r['outputs'].items():
        f = rp.parent / e['path']; h = CO.sha(f); fr = str(Path(rel).parent / e['path'])
        if h != e['sha256'] or (fr in man and man[fr] != h): raise RuntimeError(f'{name}: output {k} differs from its receipt / frozen copy: refused')
        paths[k] = f; outs[k] = h
    return paths, dict(record_sha256=man[rel], generation=str(g), generation_manifest_sha256=pin['manifest_sha256'], outputs=outs), rec


def authenticate(recipe):
    gp = recipe['gap_plan']; paths, ident, recs = {}, {}, {}
    for k in INPUT_STAGES:
        p, i, rec = accepted_stage(gp['inputs'][k], k); paths.update({f'{k}.{o}': v for o, v in p.items()}); ident[k] = i; recs[k] = rec
    p, i = CO.authenticate_m6(recipe['m6']['consume']); paths.update({f'm6.{k}': v for k, v in p.items()}); ident['m6'] = dict(manifest=CO.M6_MANIFEST, consumed=i)
    g = Path(recipe['d3']['generation']); man = CO.load_json(g / 'source_manifest.json')
    if CO.sha(g / 'source_manifest.json') != recipe['d3']['source_manifest_sha256'] or CO.sha(g / recipe['d3']['recipe']) != man['files'][recipe['d3']['recipe']]: raise RuntimeError('d3 recipe not attested: refused')
    paths['d3_recipe'] = g / recipe['d3']['recipe']; ident['d3_recipe'] = man['files'][recipe['d3']['recipe']]
    for k, path in CO.authenticate_files(gp['files']).items(): paths[k] = path; ident[k] = gp['files'][k]['sha256']
    return paths, ident, recs


def history_entries(cfg):
    """Entries of the exposure history, opened read-only; the history must be EXACTLY at its pinned state (validated chain, anchors)."""
    H = EX.open_history(cfg)
    try:
        if H.state() != dict(events=int(cfg['expected']['events']), head=cfg['expected']['head']): raise EX.HistoryRefused(f'exposure history advanced beyond the pinned state ({H.state()} vs {cfg["expected"]}): the fresh pool is stale: refused (re-plan)')
        return [dict(e) for e in H.entries()], H.state()
    finally: H.__exit__()


def ledger_balance(recipe_path, section):
    """Cumulative balances of one authorization ledger, opened read-only through its registered binding (locked; nothing is appended)."""
    r = CO.load_json(recipe_path); cfg = r[section]; lr = r if section == 'provider_screen' else {'provider_screen': dict(authorization=cfg['authorization'], caps=cfg['caps'], ledger=cfg['ledger'])}
    with SB.ledger_for(lr) as L:
        res, done = L.attempts(); ta, td, tw = L.totals(); caps = L.caps; t = caps['total']; prov = {}
        for p in sorted(caps['providers']):
            n, d, w = L.totals(p); prov[p] = dict(attempts=n, decoded_bytes=d, wire_bytes=w, cap_attempts=caps['providers'][p]['attempts'], remaining_attempts=caps['providers'][p]['attempts'] - n)
        return dict(ledger=str(L.path), state=L.state(), authorization_id=cfg['authorization']['id'], attempts=ta, decoded_bytes=td, wire_bytes=tw, active_s=round(L.active_seconds(), 3), interrupted=len(set(res) - set(done)),
                    caps=dict(attempts=t['attempts'], decoded_bytes=t['decoded_bytes'], wire_bytes=t['wire_bytes'], active_s=t['active_s'], per_attempt=caps['per_attempt'], per_key_attempts=caps['per_key_attempts']),
                    remaining=dict(attempts=t['attempts'] - ta, decoded_bytes=t['decoded_bytes'] - td, wire_bytes=t['wire_bytes'] - tw, active_s=round(t['active_s'] - L.active_seconds(), 3)), providers=prov)


# ------------------------------------------------------------------------------------------------------------------------ helpers
def _fin(x):
    try: return x is not None and np.isfinite(float(x))
    except (TypeError, ValueError): return False


def _present(x): return x is not None and not (isinstance(x, float) and math.isnan(x)) and str(x) not in ('', 'nan', 'None', '<NA>')


def _split(s): return [x for x in str(s).split('|') if x and x not in ('nan', 'None')] if _present(s) else []


def _order(seed, key): return hashlib.sha256(f'{seed}|{key}'.encode()).hexdigest()


def _groups(keys, comps, xy, link_m):
    """Union-find over final components and every <= link_m proximity link (the panel's conservative grouping); group = minimum member key."""
    edges = list(cKDTree(xy).query_pairs(float(link_m))) if len(keys) > 1 else []; first = {}
    for i, c in enumerate(comps):
        if c in first: edges.append((first[c], i))
        else: first[c] = i
    uf = CL.UF(len(keys))
    for a, b in edges: uf.union(a, b)
    root = np.array([uf.find(i) for i in range(len(keys))]); keys = np.asarray(keys)
    mins = {r: keys[root == r].min() for r in set(root)}; return [mins[r] for r in root]


# ------------------------------------------------------------------------------------------------------------------------ event evidence (eight separate fields)
def _time_field(r):
    p = r['provider']
    if p == 'apple' and _fin(r.get('timestamp_ms')): return str(int(r['timestamp_ms'])), 'ms', 'provider record timestamp_ms (epoch ms, UTC)', 'recorded'
    if p == 'mapillary' and _fin(r.get('captured_at_ms')): return str(int(r['captured_at_ms'])), 'ms', 'provider record captured_at (epoch ms; device clock)', 'recorded'
    if p == 'flickr':
        if str(r.get('date_unknown')) in ('1', '1.0', 'True'): return None, None, 'flickr date_unknown set', 'missing'
        if _present(r.get('captured_at')): return str(r['captured_at']), {0.0: 'second', 4.0: 'month', 6.0: 'year', 8.0: 'circa'}.get(float(r['date_granularity']) if _fin(r.get('date_granularity')) else -1, 'unknown granularity'), 'flickr datetaken (EXIF local time; zone not recorded)', 'recorded'
    if p == 'google' and _present(r.get('date')): return str(r['date']), 'month', 'provider record date (YYYY-MM)', 'recorded'
    if p in ('apple', 'panoramax', 'bing', 'commons') and _present(r.get('captured_at')):
        v = str(r['captured_at']); prec = 'ms' if '.' in v else ('second' if 'T' in v or ' ' in v else 'day')
        return v, prec, dict(apple='acquisition-ledger captured_at', panoramax='provider record captured_at', bing='provider record captured_at (range start)', commons='provider record captured_at').get(p), 'recorded'
    return None, None, None, 'missing'


def event_fields(r, chain):
    """dict of the eight event fields of one candidate, each with value and state; the session / run is never recorded by any accepted source."""
    p = r['provider']; out = {}
    out['ev_asset'] = f'{p}:{r["provider_id"]}' if _present(r.get('provider_id')) else f'{p}:{r["capture_key"]}'; out['ev_asset_state'] = 'recorded'
    out['ev_revision'] = str(int(r['revision'])) if p == 'apple' and _fin(r.get('revision')) else None; out['ev_revision_state'] = 'recorded' if out['ev_revision'] is not None else 'missing'
    v, prec, basis, st = _time_field(r)
    if st != 'missing' and any(k in str(r.get('observation_conflicts') or '') for k in ('captured', 'timestamp', 'date')): st = 'conflicting'
    out.update(ev_capture_time=v, ev_capture_time_precision=prec, ev_capture_time_basis=basis, ev_capture_time_state=st)
    out['ev_setting'] = f'{r["plan_id"]} at {float(r["dist_m"]):.1f} m'; out['ev_setting_state'] = 'recorded'
    seq = r.get('sequence') if p == 'mapillary' else (r.get('collection') if p == 'panoramax' else None)
    out['ev_source_sequence'] = str(seq) if _present(seq) else None; out['ev_source_sequence_state'] = 'recorded' if out['ev_source_sequence'] else 'missing'
    out['ev_source_sequence_meaning'] = 'upload / source sequence unit; not acquisition-run evidence' if out['ev_source_sequence'] else None
    if chain is not None: out.update(ev_session_run=chain, ev_session_run_state='inferred', ev_session_run_basis='provisional timestamp / position continuity chain over the returned records (no device / run identifier; omitted frames can split a run; concurrent vehicles cannot be separated)')
    else: out.update(ev_session_run=None, ev_session_run_state='missing', ev_session_run_basis='no accepted source records an acquisition run / session identifier')
    con = {'mapillary': r.get('creator_id'), 'flickr': r.get('owner'), 'panoramax': r.get('producer') if _present(r.get('producer')) else r.get('creator'), 'commons': r.get('user')}.get(p)
    out['ev_contributor'] = str(con) if _present(con) else None; out['ev_contributor_state'] = 'recorded' if out['ev_contributor'] else 'missing'
    if not out['ev_contributor'] and p in ('apple', 'google', 'bing'): out['ev_contributor_note'] = 'provider organisation only; no operator / vehicle recorded'
    dev = ' / '.join(str(r.get(k)) for k in ('make', 'model', 'camera_type') if _present(r.get(k))) if p == 'mapillary' else (str(r.get('camera_model') or r.get('camera') or '') if p == 'panoramax' else '')
    if dev: out.update(ev_rig_device=dev, ev_rig_device_state='recorded')
    elif p == 'apple' and r.get('route') == 'apple_2021_rig_campaign_window_rendering_path_unverified': out.update(ev_rig_device='Apple 2021 rig (capture window rule)', ev_rig_device_state='inferred')
    else: out.update(ev_rig_device=None, ev_rig_device_state='missing')
    out['ev_dependence_block'] = f'own block {r["block"]} ({r["block_role"]}); new component {r["new_component"]}; linked m6 components {len(_split(r.get("linked_components")))}'; out['ev_dependence_block_state'] = 'recorded'
    out['acquisition_event_state'] = 'inferred' if chain is not None else 'missing'; out['acquisition_event_verified'] = False
    return out


def continuity_chains(t_ms, e, n, keys, max_gap_s, max_step_m):
    """Provisional continuity chains: consecutive records (time order) linked when dt <= max_gap_s and the step <= max_step_m. Returns {key: chain id}
    (chain id = first key of the chain). Diagnostic only."""
    o = np.argsort(np.asarray(t_ms, float), kind='mergesort'); t = np.asarray(t_ms, float)[o]; x = np.asarray(e, float)[o]; y = np.asarray(n, float)[o]; k = np.asarray(keys)[o]
    out = {}; cur = None; prev = None
    for i in range(len(o)):
        if prev is not None and (t[i] - t[prev]) <= max_gap_s * 1000.0 and math.hypot(x[i] - x[prev], y[i] - y[prev]) <= max_step_m: pass
        else: cur = str(k[i])
        out[str(k[i])] = cur; prev = i
    return out


# ------------------------------------------------------------------------------------------------------------------------ camera provenance of a candidate
def camera_fields(r):
    p = r['provider']; hd = 'missing'; tl = 'missing'; ins = 'missing'
    if p == 'apple':
        hd = 'recorded' if (_fin(r.get('heading_rad')) or _fin(r.get('legacy_heading_rad'))) else 'missing'
        tl = 'recorded' if (_fin(r.get('pitch_rad')) and _fin(r.get('roll_rad'))) else 'missing'; ins = 'recorded' if _fin(r.get('lens_fov_h')) or _present(r.get('camera_parameters')) else 'missing'
    elif p == 'mapillary':
        hd = 'recorded' if _fin(r.get('compass_angle')) else ('inferred' if _fin(r.get('computed_compass_angle')) else 'missing'); tl = 'inferred' if _present(r.get('computed_rotation')) else 'missing'; ins = 'recorded' if _present(r.get('camera_parameters')) else 'missing'
    elif p == 'panoramax':
        hd = 'recorded' if _fin(r.get('legacy_azimuth_deg')) or _fin(r.get('heading_rad')) else 'missing'
    elif p == 'google':
        hd = 'recorded' if _fin(r.get('heading_rad')) else 'missing'; tl = 'recorded' if _fin(r.get('pitch_rad')) and _fin(r.get('roll_rad')) else 'missing'
    elif p in ('flickr', 'bing', 'commons', 'gbif'):
        hd = 'recorded' if _fin(r.get('heading_rad')) or _fin(r.get('legacy_heading_rad')) else 'missing'
    return hd, tl, ins


# ------------------------------------------------------------------------------------------------------------------------ selection
SELECTABLE = {'admitted': 0, 'metadata_resolvable': 1}


def classify(r, sel, pilot_caps):
    """Selection class of one screen candidate (first matching rule wins; only `admitted` and `metadata_resolvable` are ever selectable)."""
    tags = {x.split(' (')[0] for x in str(r.get('follow_up_reasons') or '').split('; ') if x}
    if r['capture_key'] in pilot_caps: return 'exposed_diagnostic_pilot_capture'
    if bool(r.get('in_corpus')): return 'existing_corpus_capture'
    if r['admission_state'] == 'admitted_for_image_proposal': return 'admitted'
    if tags & set(sel['blocked_reasons']): return 'protection_blocked'
    if 'already_in_corpus' in tags: return 'duplicate_of_existing'
    if tags & set(sel['no_route_reasons']): return 'no_permitted_route'
    if tags & set(sel['heading_reasons']) and not sel['heading_in_provider_contract'].get(r['provider'], False): return 'no_camera_route_in_provider_contract'
    if tags and tags <= set(sel['resolvable_reasons']): return 'metadata_resolvable'
    return 'unclassified_follow_up'


def select(P, sel, pilot_caps):
    """(ranked pool, at most max_per_setting selectable IDs per setting): class, route order, recorded camera fields, time precision, distance, seeded tie."""
    P = P.copy(); P['class_rank'] = P.selection_class.map(SELECTABLE).fillna(9).astype(int)
    P['route_rank'] = P.route.map(sel['route_order']).fillna(len(sel['route_order'])).astype(int); P['time_rank'] = P.capture_time_precision.map(sel['time_precision_order']).fillna(len(sel['time_precision_order'])).astype(int)
    P['tie'] = [_order(sel['seed'], k) for k in P.capture_key]
    P = P.sort_values(['plan_id', 'class_rank', 'route_rank', 'camera_recorded_fields', 'time_rank', 'dist_m', 'tie'], ascending=[True, True, True, False, True, True, True]).reset_index(drop=True)
    P['rank_in_setting'] = P.groupby('plan_id').cumcount() + 1
    G = P[P.class_rank < 9].groupby('plan_id', group_keys=False).head(int(sel['max_per_setting'])).copy(); G['rank'] = G.groupby('plan_id').cumcount() + 1
    if len(G) and (G.groupby('plan_id').size().max() > int(sel['max_per_setting']) or G.capture_key.isin(pilot_caps).any() or not G.selection_class.isin(list(SELECTABLE)).all()): raise RuntimeError('selection exceeded the per-setting cap or selected a non-selectable / exposed pilot capture: refused')
    return P, G


# ------------------------------------------------------------------------------------------------------------------------ structural ceiling (A10-P1)
CEILING_STATES = ('established', 'not_checked')


def structural_ceiling(OP, prot, mins, settings=None):
    """Deterministic ceiling of each protocol's principal counts from the EXACT admissible incidence: the accepted m6 fit / eval lists (closure,
    protection, quarantine and role rules already applied), counted as encounter_field.manifest.select_cohort counts the principal cohort (fit first;
    represented evaluation only at fitted settings). Every untested (not_checked) admissible pair is GRANTED success; established pairs count; pairs
    tested without establishing (geometric_failed, geometric_only) keep their recorded outcome. One admissible item per ordered pair (one corresponding
    target view; sibling faces are never items). Not a forecast: what the existing incidence could at most support with every prerequisite met.
    Returns ({protocol: record}, per-setting incidence rows)."""
    out, rows = {}, []
    for p in ('represented', 'excluded_settings'):
        fit = OP[OP.pair_id.isin(set(prot[p]['fit']))]; ev = OP[OP.pair_id.isin(set(prot[p]['eval']))]
        if settings is not None: fit, ev = fit[fit.setting.isin(settings)], ev[ev.setting.isin(settings)]
        fc = fit[fit.qualification.isin(CEILING_STATES)]; ec = ev[ev.qualification.isin(CEILING_STATES)]
        if p == 'represented': ec = ec[ec.setting.isin(set(fc.setting))]   # represented evaluation only at a fitted setting (selector rule)
        c = dict(fit_pairs=int(len(fc)), fit_settings=int(fc.setting.nunique()), eval_pairs=int(len(ec)), eval_settings=int(ec.setting.nunique()), admitted_fit_items=int(len(fc)), admitted_eval_items=int(len(ec)))
        cmp = {k: dict(required=int(v), ceiling=c[k], ceiling_reaches_minimum=bool(c[k] >= int(v))) for k, v in mins.items() if k in c}
        out[p] = dict(incidence=dict(fit={str(k): int(v) for k, v in fit.qualification.value_counts().sort_index().items()}, eval={str(k): int(v) for k, v in ev.qualification.value_counts().sort_index().items()}, fit_settings=int(fit.setting.nunique()), eval_settings=int(ev.setting.nunique()),
                                     eval_captures=int(len(set(ev.context) | set(ev.target)))),
                      ceiling=c, against_descriptive_minimums=cmp,
                      eval_campaigns=dict(required_verified=int(mins.get('eval_campaigns', 0)), verified_now=0, ceiling_under_current_evidence=0, statement='not a pair count: every evaluation capture needs a verified run / session identity; nothing is granted for absent evidence'),
                      prerequisites=['camera: both endpoint views carry the level full query (no face is qualified today)', 'correspondence qualification of the pair (GRANTED in the ceiling for untested pairs only)', 'item admission through the accepted adapter (one corresponding view per ordered pair)',
                                     'evaluation items only: a verified acquisition run / session identity on every evaluation capture (absent today)', 'the m6 roles, closure and protected-group rules as accepted (already applied to these lists)'],
                      scope='the frozen 55 planned settings' if settings is not None else 'every setting of the accepted m6 lists')
        if settings is not None:
            for role, d, counted in (('fit', fit, fc), ('eval', ev, ec)):
                for s_, g_ in d.groupby('setting'):
                    q = g_.qualification.value_counts(); rows.append(dict(protocol=p, role=role, setting=int(s_), plan_id=None, pairs=int(len(g_)), **{k: int(q.get(k, 0)) for k in ('established', 'not_checked', 'geometric_failed', 'geometric_only')},
                                                                          ceiling_pairs=int(g_.qualification.isin(CEILING_STATES).sum()), counted_in_ceiling=int((counted.setting == s_).sum())))
    return out, rows


# ------------------------------------------------------------------------------------------------------------------------ main computation
def run(recipe, rsha, out, log=print):
    sd = Path(out) / STAGE; sd.mkdir(parents=True, exist_ok=True); t0 = time.time(); CO.import_closure(CODE, PACKAGES)
    paths, ident, recs = authenticate(recipe); gp = recipe['gap_plan']
    entries, hstate = history_entries(recipe['exposure_history']); led = {}
    for k, sec in (('authorization', 'provider_screen'), ('image', 'image_pilot')):
        if CO.sha(gp['ledgers'][k]['recipe']['path']) != gp['ledgers'][k]['recipe']['sha256']: raise RuntimeError(f'{k} ledger recipe differs from its pin: refused')
        led[k] = ledger_balance(gp['ledgers'][k]['recipe']['path'], sec)
        if led[k]['state'] != gp['ledgers'][k]['expected_state']: raise RuntimeError(f'{k} ledger is not at the pinned state ({led[k]["state"]}): balances are stale: refused (re-plan)')
    inputs = dict(identities=ident, exposure_history=hstate, ledgers={k: v['state'] for k, v in led.items()})
    rec = S.complete(sd, rsha, inputs, log)
    if rec is not None: return rec
    res = compute(paths, recs, gp, recipe, entries, led, log)
    for k, v in res['tables'].items(): CO.save_parquet(v, sd / OUTPUTS[k])
    for k, v in res['json'].items(): CO.save_json(sd / OUTPUTS[k], v)
    live = dict(measured_at=CO.now(), bulk_free_gib=round(_free_gib(CO.BULK), 1), work_metadata_gib=round(_du_gib(CO.WORK), 3), statement='live storage observation at planning time (not an output; the tranche re-checks at launch)')
    rec = S.write(sd, rsha, inputs, dict(summary=res['json']['summary'], storage_observed=live, seconds=round(time.time() - t0, 1)), log); log(json.dumps(res['json']['summary'], default=str)[:3000]); return rec


def _free_gib(p):
    import shutil; return shutil.disk_usage(p).free / 2 ** 30


def _du_gib(p):
    return sum(f.stat().st_size for f in Path(p).rglob('*') if f.is_file() and 'generations' not in f.relative_to(p).parts[:1]) / 2 ** 30


def compute(paths, recs, gp, recipe, entries, led, log=print):
    d3 = CO.load_json(paths['d3_recipe']); thr = d3['camera']; mins = d3['cohorts']['minimums']; unc = d3['cohorts']['uncertainty_rule']; sel = gp['selection']; t1c = gp['t1']
    S_ = pd.read_parquet(paths['settings_plan.settings']); sset = set(S_.setting.astype(int)); plan_of = dict(zip(S_.setting.astype(int), S_.plan_id))
    cap = pd.read_parquet(paths['m6.captures']); V = pd.read_parquet(paths['m6.views'], columns=['observation_id', 'provider', 'provider_id', 'source_capture_group', 'provider_view', 'image_type', 'm6_validation_state', 'm6_evidence_class', 'captured_at', 'camera_e', 'camera_n'])
    RE = pd.read_parquet(paths['m6.records'], columns=['observation_id', 'capture', 'provider', 'provider_id', 'apple_sidecar_source', 'resolve', 'raw_yaw', 'raw_pitch', 'raw_roll', 'heading_rad', 'pitch_rad', 'roll_rad', 'fov_deg_recorded', 'crop_version', 'face', 'captured_at'])
    CLc = pd.read_parquet(paths['m6.closure']); OP = pd.read_parquet(paths['m6.ordered_pairs']); prot = CO.load_json(paths['m6.protocols']); pf = CO.load_json(paths['m6.preflight']); PI = pd.read_parquet(paths['m6.principal_items'])
    C = pd.read_parquet(paths['provider_screen.candidates']); CE = pd.read_parquet(paths['provider_screen.campaign_evidence'])
    NPc = pd.read_parquet(paths['native_panel.candidates']); NPm = pd.read_parquet(paths['native_panel.membership']); NPg = pd.read_parquet(paths['native_panel.groups']); NCr = CO.load_json(paths['native_camera.results']); NCt = pd.read_parquet(paths['native_camera.tilt']); NCm = pd.read_parquet(paths['native_camera.matches'])
    PR = pd.read_parquet(paths['pilot_bind.rows']); pilot_caps = sorted(set(PR.capture_key)); pext = recs['pilot_extract']
    tag = CO.M6_MANIFEST[:12]; link_r = float(gp['exposure_link_radius_m'])
    closure = EX.Closure(cap.capture, cap.m6_component, cap.e, cap.n, link_r, tag)
    ex_units = {e['name']: set(e['units']) for e in entries}; ex_caps = {e['name']: set(map(str, e['captures'])) for e in entries}
    pos = cap.set_index('capture')[['e', 'n']]

    # ---------------------------------------------------------------------------------------------------- protocol membership of m6 captures / pairs
    rep_targets = set(map(str, prot['represented']['held_out_target_captures'])); exc_groups = set(map(str, prot['excluded_settings']['held_out_groups']))
    lists = {f'{p}_{r}': set(prot[p][r]) for p in ('represented', 'excluded_settings') for r in ('fit', 'eval')}
    a21 = lambda s: s.astype(str).str.startswith('apple|2021')
    OP['pair_class'] = np.select([a21(OP.context_campaign) & a21(OP.target_campaign), OP.providers == 'apple-apple', OP.providers == 'apple-google'], ['apple2021_x_apple2021', 'apple_x_apple_other_window', 'apple_x_google'], 'other_provider_pairs')
    OP['in_plan'] = OP.setting.isin(sset)
    for k, v in lists.items(): OP[k] = OP.pair_id.isin(v)
    PC = OP.groupby(['pair_class', 'in_plan']).agg(ordered_pairs=('pair_id', 'size'), settings=('setting', 'nunique'), checked=('qualification', lambda s: int((s != 'not_checked').sum())), established=('qualification', lambda s: int((s == 'established').sum())),
                                                    **{k: (k, 'sum') for k in lists}).reset_index()
    yld = OP[OP.qualification != 'not_checked'].groupby('pair_class').qualification.agg(checked='size', established=lambda s: int((s == 'established').sum())).reset_index()
    yld['yield'] = yld.established / yld.checked; Y = dict(zip(yld.pair_class, yld['yield']))
    PC['observed_yield_all_settings'] = PC.pair_class.map(Y).astype(float); PC['heuristic_expected_established'] = (PC.ordered_pairs - PC.checked) * PC.observed_yield_all_settings + PC.established
    PC['yield_basis'] = PC.pair_class.map(lambda c: f'{int(yld.set_index("pair_class").loc[c, "established"])} established of {int(yld.set_index("pair_class").loc[c, "checked"])} checked ordered pairs (accepted d3 qualify, unchanged minima; prespecified, nonrandom checks: an uncertain heuristic, neither an upper nor a lower bound)' if c in set(yld.pair_class) else 'no checked pair')

    # ---------------------------------------------------------------------------------------------------- orientation identity (corpus vs live provider record)
    ar = C[(C.provider == 'apple') & C.in_corpus.astype(bool) & (C.origin == 'a1_remote_metadata')][['capture_key', 'provider_id', 'plan_id', 'raw_yaw', 'raw_pitch', 'raw_roll', 'heading_rad', 'pitch_rad', 'roll_rad', 'timestamp_ms']].copy(); ar['provider_id'] = ar.provider_id.astype(str)
    ra = RE[RE.provider == 'apple'].copy(); ra['provider_id'] = ra.provider_id.astype(str)
    OI = ar.merge(ra, on='provider_id', suffixes=('_remote', '_corpus'))
    wrap = lambda x: (x + np.pi) % (2 * np.pi) - np.pi
    OI['raw_identical'] = np.isclose(OI.raw_yaw_remote.astype(float), OI.raw_yaw_corpus.astype(float)) & np.isclose(OI.raw_pitch_remote.astype(float), OI.raw_pitch_corpus.astype(float)) & np.isclose(OI.raw_roll_remote.astype(float), OI.raw_roll_corpus.astype(float))
    OI['max_raw_unit_diff'] = np.nanmax(np.abs(np.c_[OI.raw_yaw_remote.astype(float) - OI.raw_yaw_corpus.astype(float), OI.raw_pitch_remote.astype(float) - OI.raw_pitch_corpus.astype(float), OI.raw_roll_remote.astype(float) - OI.raw_roll_corpus.astype(float)]), axis=1)
    OI['abs_heading_diff_rad'] = np.abs(wrap(OI.heading_rad_remote - OI.heading_rad_corpus)); OI['abs_pitch_diff_rad'] = np.abs(OI.pitch_rad_remote - OI.pitch_rad_corpus); OI['abs_roll_diff_rad'] = np.abs(OI.roll_rad_remote - OI.roll_rad_corpus)
    OI['time_diff_ms'] = (pd.to_datetime(OI.captured_at, utc=True, format='ISO8601') - pd.Timestamp('1970-01-01', tz='UTC')) / pd.Timedelta(1, 'ms') - OI.timestamp_ms.astype(float)
    OI['state'] = np.select([OI.resolve != 'metadata', OI.raw_identical, OI.max_raw_unit_diff <= 1.0], ['donor_record_not_own (expected difference)', 'recorded_identical', 'conflicting_one_raw_unit'], 'conflicting')
    OI = OI[['observation_id', 'capture', 'provider_id', 'plan_id', 'apple_sidecar_source', 'resolve', 'face', 'crop_version', 'fov_deg_recorded', 'raw_identical', 'max_raw_unit_diff', 'abs_heading_diff_rad', 'abs_pitch_diff_rad', 'abs_roll_diff_rad', 'time_diff_ms', 'state']].sort_values(['capture', 'observation_id']).reset_index(drop=True)
    oi_sum = {f'{s}|{r}': dict(views=int(len(g)), captures=int(g.capture.nunique()), states=g.state.value_counts().astype(int).to_dict(), max_abs_heading_diff_rad=float(g.abs_heading_diff_rad.max()), max_abs_pitch_diff_rad=float(g.abs_pitch_diff_rad.max()), max_abs_roll_diff_rad=float(g.abs_roll_diff_rad.max()), max_abs_time_diff_ms=float(np.nanmax(np.abs(g.time_diff_ms))))
              for (s, r), g in OI.groupby(['apple_sidecar_source', 'resolve'])}

    # ---------------------------------------------------------------------------------------------------- Apple continuity chains (inferred, diagnostic)
    cc = gp['continuity']; ac = cap[(cap.provider == 'apple') & cap.captured_at.astype(str).str.startswith('2021')].copy()
    ac['t_ms'] = (pd.to_datetime(ac.captured_at, utc=True, format='ISO8601') - pd.Timestamp('1970-01-01', tz='UTC')) / pd.Timedelta(1, 'ms')
    chain_m6 = continuity_chains(ac.t_ms, ac.e, ac.n, ac.capture, cc['max_gap_s'], cc['max_step_m'])
    rr = C[(C.provider == 'apple') & C.origin.eq('a1_remote_metadata') & C.timestamp_ms.notna()].drop_duplicates('capture_key')
    chain_rm = continuity_chains(rr.timestamp_ms, rr.e, rr.n, rr.capture_key, cc['max_gap_s'], cc['max_step_m'])
    rr = rr.assign(chain=rr.capture_key.map(chain_rm)); multi_build = int((rr.groupby('chain').build_id.nunique() > 1).sum())

    # ---------------------------------------------------------------------------------------------------- candidate pool + selection
    rows = []
    for r in C.to_dict('records'):
        reasons = [x for x in str(r.get('follow_up_reasons') or '').split('; ') if x]; cls = classify(r, sel, pilot_caps)
        hd, tl, ins = camera_fields(r); _, prec, _, tst = _time_field(r)
        u = (closure.units(f'{r["provider"]}:{r["capture_key"]}', r.get('e'), r.get('n')) if _fin(r.get('e')) and _fin(r.get('n')) else {f'capture:{r["provider"]}:{r["capture_key"]}'}) | {f'component:{tag}:{c}' for c in _split(r.get('linked_components'))}
        hits = sorted(k for k, v in ex_units.items() if u & v); own = sorted(k for k, v in ex_caps.items() if r['capture_key'] in v or str(r.get('provider_id')) in v)
        chain = chain_rm.get(r['capture_key']) if r['provider'] == 'apple' and r['origin'] == 'a1_remote_metadata' else None
        rows.append(dict(plan_id=r['plan_id'], setting=int(r['setting']), setting_role=r['setting_role'], setting_block_role=r['setting_block_role'], provider=r['provider'], capture_key=r['capture_key'], provider_id=str(r.get('provider_id')), origin=r['origin'],
                         in_corpus=bool(r.get('in_corpus')), e=float(r['e']) if _fin(r.get('e')) else np.nan, n=float(r['n']) if _fin(r.get('n')) else np.nan, dist_m=float(r['dist_m']), route=r['route'], selection_class=cls, admission_state=r['admission_state'], follow_up_reasons='; '.join(reasons),
                         camera_heading_state=hd, camera_tilt_state=tl, camera_intrinsics_state=ins, camera_recorded_fields=int(sum(x == 'recorded' for x in (hd, tl, ins))), capture_time_precision=prec, capture_time_state=tst,
                         own_block=r['block'], own_block_role=r['block_role'], new_component=r['new_component'], linked_components=int(len(_split(r.get('linked_components')))), spatial_components=int(r['spatial_components']), sequence_contributor_components=int(r['sequence_contributor_components']),
                         duplicate_components=int(r['duplicate_components']), link_keys=str(r.get('link_keys') or ''), contributor_state=r['contributor_state'], component_role_set=str(r.get('component_role_set') or ''), linked_roles=str(r.get('linked_roles') or ''),
                         linked_quarantined=bool(r['linked_quarantined']), linked_unprotected=bool(r['linked_unprotected']), protocol_excluded_conflict=bool(r['protocol_excluded_conflict']), represented_target_dependence=bool(r['represented_target_dependence']),
                         protocol_groups=int(len(_split(r.get('protocol_groups')))), exposure_entries_sharing_units='|'.join(hits), exposure_entries_holding_capture='|'.join(own), prior_exposure_a3=str(r.get('camera_exposure_lineage') or ''),
                         fresh_for_camera_validation=not hits, source_record_state=r['source_record_state'], source_record_sha256=str(r.get('source_record_sha256') or ''), **event_fields(r, chain)))
    P, G = select(pd.DataFrame(rows), sel, pilot_caps)
    G['gaps_addressed'] = [_gaps(r) for r in G.to_dict('records')]; G['prerequisites'] = [_prereq(r, sel) for r in G.to_dict('records')]
    G['not_closable_by_images'] = 'verified acquisition run / session identity of every evaluation capture (no accepted source records one)'
    r_set = float(d3['cohorts']['r_set_m']); capxy = {s_: (g_.capture.tolist(), g_[['e', 'n']].to_numpy(float)) for s_, g_ in cap[cap.setting.isin(sset)].groupby('setting')}
    G['existing_partners_within_r_set_m'] = [int((np.hypot(capxy[s_][1][:, 0] - e_, capxy[s_][1][:, 1] - n_) <= r_set).sum()) if s_ in capxy and _fin(e_) and _fin(n_) else 0 for s_, e_, n_ in zip(G.setting, G.e, G.n)]
    G['nearest_existing_capture_m'] = [float(np.hypot(capxy[s_][1][:, 0] - e_, capxy[s_][1][:, 1] - n_).min()) if s_ in capxy and _fin(e_) and _fin(n_) else np.nan for s_, e_, n_ in zip(G.setting, G.e, G.n)]
    G['selected_partners_within_r_set_m'] = [int(((G.setting == s_) & (G.capture_key != k_) & (np.hypot(G.e - e_, G.n - n_) <= r_set)).sum()) for s_, k_, e_, n_ in zip(G.setting, G.capture_key, G.e, G.n)]   # exact geometry before acquisition / role allocation; the primary 5 m setting rule is not weakened

    # ---------------------------------------------------------------------------------------------------- setting gaps
    Vi = V.merge(RE[['observation_id', 'apple_sidecar_source', 'resolve']], on='observation_id', how='left'); oi_caps = set(OI.capture[OI.state == 'recorded_identical'])
    srows = []
    for s in S_.to_dict('records'):
        sid = int(s['setting']); c = cap[cap.setting == sid]; cv = Vi[Vi.source_capture_group.isin(set(c.capture))]; op = OP[OP.setting == sid]; pc = P[P.plan_id == s['plan_id']]; ce = CE[CE.plan_id == s['plan_id']]
        heldt = int(c.capture.isin(rep_targets).sum()); heldg = int(c.group.astype(str).isin(exc_groups).sum()); est = int((op.qualification == 'established').sum())
        gaps = ['camera: no face / provider camera route qualified for the views present (no level full query)', 'correspondence: no established pair at this setting' if not est else None,
                'campaign: no evaluation capture carries a verified acquisition run / session identity', 'admission: zero admitted items']
        need = dict(represented='two qualified fitting encounters (different captures, not faces of one panorama) plus one wholly withheld independently recorded target', excluded_settings='two withheld encounters (context and target) in one whole protected group outside this protocol\'s fit', reserve='a usable fitting-only component with training and validation support in the actual planned split').get(s['role'], s['role'])
        srows.append(dict(plan_id=s['plan_id'], setting=sid, role=s['role'], block=s['block'], block_role=s['block_role'], e=float(s['e']), n=float(s['n']), order=str(s['order']), role_rank=int(s['role_rank']), remote_subset=bool(ce.remote.iloc[0]) if len(ce) else False,
                          m6_captures=int(len(c)), m6_by_provider=json.dumps(c.provider.value_counts().astype(int).to_dict(), sort_keys=True), m6_splits=json.dumps(c.split.value_counts().astype(int).to_dict(), sort_keys=True), m6_quarantined=int(c.m6_quarantined.sum()),
                          capture_days=int(c.captured_at.astype(str).str[:10].nunique()), campaign_proxy_labels=int(c.campaign_key.nunique()), campaign_verified=int(c.campaign_identity_verified.fillna(False).astype(bool).sum()),
                          represented_held_targets=heldt, excluded_held_group_captures=heldg, views=int(len(cv)), view_states=json.dumps(cv.m6_validation_state.astype(str).value_counts().astype(int).to_dict(), sort_keys=True),
                          apple_views_archive_metadata_json=int((cv.apple_sidecar_source == 'archive_metadata_json').sum()), apple_views_native_sidecar=int((cv.apple_sidecar_source == 'native_archive_sidecar').sum()), apple_captures_orientation_identical_to_live_record=int(c.capture.isin(oi_caps).sum()),
                          ordered_pairs=int(len(op)), pairs_by_class=json.dumps(op.pair_class.value_counts().astype(int).to_dict(), sort_keys=True), **{f'pairs_{k}': int(op[k].sum()) for k in lists}, pairs_checked=int((op.qualification != 'not_checked').sum()), pairs_established=est,
                          principal_items=int((PI.setting == sid).sum()), principal_items_admitted=int(((PI.setting == sid) & PI.admitted.astype(bool)).sum()),
                          screen_candidates=int(len(pc)), screen_by_class=json.dumps(pc.selection_class.value_counts().astype(int).to_dict(), sort_keys=True), selected_ids=int((G.plan_id == s['plan_id']).sum()),
                          selected_by_provider=json.dumps(G[G.plan_id == s['plan_id']].provider.value_counts().astype(int).to_dict(), sort_keys=True), screen_exhausted=bool((G.plan_id == s['plan_id']).sum() == 0),
                          required_arrangement=need, open_gaps='; '.join(g for g in gaps if g) + ('; screen: no selectable new capture (every candidate is an existing corpus capture, protection-blocked, a duplicate or without a camera route)' if (G.plan_id == s['plan_id']).sum() == 0 else '')))
    SG = pd.DataFrame(srows).sort_values(['role', 'role_rank']).reset_index(drop=True)

    # ---------------------------------------------------------------------------------------------------- camera gaps + the fresh local pool
    ndq = NCr['native_domain_qualification']; tmin = int(thr['tilt']['min_faces']); per = {}
    hcoh = ['holdout', 'holdout_tilt_only']; Th = NCt[NCt.camera_cohort.isin(hcoh)]
    for f, name in FACE_NAME.items():
        q = ndq['per_face'][name]; tf = Th[Th.face == f]; ok = tf[tf.est_ok]; p_hat = len(ok) / len(tf) if len(tf) else 0.0
        per[name] = dict(face=f, ta_supported=q['ta_supported'], ta_observations=q['ta_observations'], tilt_faces=q['tilt_faces'], tilt_min_faces=tmin, tilt_deficit=max(0, tmin - int(q['tilt_faces'])), tilt_median_residual_deg=q['tilt_median_residual_deg'],
                         tilt_median_threshold_deg=thr['tilt']['support_median_abs_deg'], tilt_median_criterion_met=bool(q['tilt_median_residual_deg'] is not None and q['tilt_median_residual_deg'] <= thr['tilt']['support_median_abs_deg']), tilt_share_within_3deg=q['tilt_share_within_3deg'],
                         tilt_supported=q['tilt_supported'], general_rotation_qualified_d3_anchor_rule=q['general_rotation_qualified_d3_anchor_rule'], general_rotation_qualified_d2_holdout_rule=q['general_rotation_qualified_d2_holdout_rule'],
                         holdout_views_tried=int(len(tf)), holdout_estimator_ok=int(len(ok)), estimator_ok_yield=round(p_hat, 4), pass_probability_at_min_faces=_bootstrap_pass(ok, tmin, thr['tilt'], t1c['bootstrap']))
    # fresh pool: eligible native candidates, minus exposure, minus the experiment population, whole groups
    elig = NPc[NPc.eligible.astype(bool)].copy(); caps_e = sorted(set(elig.source_capture_group)); ce_ = pos.loc[caps_e]
    exp_units = set().union(*ex_units.values()) if ex_units else set()
    plan_units = set()
    for c_, e_, n_ in cap[cap.setting.isin(sset)][['capture', 'e', 'n']].itertuples(index=False): plan_units |= closure.units(str(c_), e_, n_)
    for r in P[['provider', 'capture_key', 'e', 'n']].itertuples(index=False):
        if _fin(r.e) and _fin(r.n): plan_units |= closure.units(f'{r.provider}:{r.capture_key}', r.e, r.n)
    why = {}
    for c_ in caps_e:
        u = closure.units(c_, float(pos.at[c_, 'e']), float(pos.at[c_, 'n'])); w = []
        hit = sorted(k for k, v in ex_units.items() if u & v)
        if hit: w.append('shares a dependence unit with exposure entries ' + '|'.join(hit))
        if u & plan_units: w.append('shares a dependence unit with the 55-setting experiment population (camera validation kept separate)')
        why[c_] = w
    capt = pd.DataFrame(dict(capture=caps_e, e=ce_.e.values, n=ce_.n.values, comp=cap.set_index('capture').loc[caps_e, 'm6_component'].astype(str).values, split=cap.set_index('capture').loc[caps_e, 'split'].values))
    capt['group'] = _groups(capt.capture.values, capt.comp.values, capt[['e', 'n']].to_numpy(float), t1c['group_link_m'])
    capt['excluded_reasons'] = capt.capture.map(lambda c_: '; '.join(why[c_])); bad_groups = set(capt.group[capt.excluded_reasons != ''])
    capt['group_excluded'] = capt.group.isin(bad_groups); capt['fresh'] = (capt.excluded_reasons == '') & ~capt.group_excluded
    capt.loc[(capt.excluded_reasons == '') & capt.group_excluded, 'excluded_reasons'] = 'whole group holds an excluded capture'
    hd = RE.drop_duplicates('capture').set_index('capture').heading_rad; capt['heading_rad'] = capt.capture.map(hd).astype(float)
    vf = elig.groupby('source_capture_group').face.apply(lambda s: sorted({int(x) for x in s})).to_dict(); capt['faces'] = capt.capture.map(lambda c_: '|'.join(FACE_NAME[f] for f in vf[c_]))
    capt['order'] = capt.group.map(lambda g_: _order(t1c['seed'], g_)); capt = capt.sort_values(['order', 'capture']).reset_index(drop=True)
    # local exhaustion counts over the fresh pool (pairs 2..15 m with a common face; TB window; side faces), with the a1 match yields
    fr = capt[capt.fresh].reset_index(drop=True); fpairs = []
    if len(fr) > 1:
        for a, b in cKDTree(fr[['e', 'n']].to_numpy(float)).query_pairs(float(recipe_pair_max(gp))):
            d = math.hypot(fr.e[a] - fr.e[b], fr.n[a] - fr.n[b])
            if d < float(gp['pair_min_m']): continue
            com = sorted(set(vf[fr.capture[a]]) & set(vf[fr.capture[b]])); dh = abs(float((math.degrees(fr.heading_rad[b] - fr.heading_rad[a]) + 180.0) % 360.0 - 180.0))
            for f in com: fpairs.append(dict(face=f, dist_m=d, abs_dheading_deg=dh, group=fr.group[a]))
    FP = pd.DataFrame(fpairs, columns=['face', 'dist_m', 'abs_dheading_deg', 'group'])
    mt = NCm.assign(admitted=NCm.ok.astype(bool) & (NCm.n_inl >= thr['absolute_azimuth']['min_inliers']) & (np.abs(NCm.cy) <= 0.5))
    my = {FACE_NAME[int(f)]: dict(attempted=int(len(g)), admitted=int(g.admitted.sum()), yield_=round(float(g.admitted.mean()), 4)) for f, g in mt.groupby('face')}
    tbw = (float(thr['relative_yaw']['min_abs_dheading_deg']), float(thr['relative_yaw']['max_abs_dheading_deg']))
    tb_n = int(((FP.abs_dheading_deg >= tbw[0]) & (FP.abs_dheading_deg <= tbw[1])).sum()) if len(FP) else 0
    tb_y = float(mt[(np.abs(mt.dheading_deg) >= tbw[0]) & (np.abs(mt.dheading_deg) <= tbw[1])].admitted.mean()) if len(mt[(np.abs(mt.dheading_deg) >= tbw[0]) & (np.abs(mt.dheading_deg) <= tbw[1])]) else float(mt.admitted.mean())
    side = {n_: dict(fresh_pair_face_instances=int((FP.face == f).sum()) if len(FP) else 0, structural_ceiling=int((FP.face == f).sum()) if len(FP) else 0, required=int(thr['absolute_azimuth']['min_pairs_per_face']), a1_match_yield=my.get(n_, {}).get('yield_'),
                     heuristic_expected_admitted=round((int((FP.face == f).sum()) if len(FP) else 0) * (my.get(n_, {}).get('yield_') or 0.0), 1)) for f, n_ in FACE_NAME.items()}
    tb = dict(window_deg=list(tbw), fresh_pair_face_instances_in_window=tb_n, structural_ceiling=tb_n, required=int(thr['relative_yaw']['min_pairs']), a1_admitted_yield_in_window=round(tb_y, 4), heuristic_expected_admitted=round(tb_n * tb_y, 1), a1_holdout_pairs_in_window=int(ndq['handedness']['relative_yaw_pairs_in_window']),
              locally_exhausted=bool(tb_n < int(thr['relative_yaw']['min_pairs'])), statement='structural ceiling: every fresh in-window pair face instance of the whole fresh pool GRANTED admission (no yield applied); when even that count is below the minimum, the d2 holdout handedness rule cannot be met by local native pixels and only the d3 anchor rule (sign resolved by absolute azimuth) is reachable; the yield-based count is an uncertain heuristic only')
    for n_ in side: side[n_]['locally_exhausted'] = bool(side[n_]['structural_ceiling'] < side[n_]['required'])
    side_faces = {k: v for k, v in side.items()}

    # ---------------------------------------------------------------------------------------------------- T1: fresh native back / front tilt validation, whole groups, frozen before pixels
    faces = [int(f) for f in t1c['faces']]; need = {}
    for f in faces:
        p_ = per[FACE_NAME[f]]['estimator_ok_yield']; need[f] = next(N for N in range(tmin, 20000) if binom.sf(tmin - 1, N, p_) >= float(t1c['pass_probability']))
    ev = elig[elig.face.astype(int).isin(faces)]; nv = ev.groupby('source_capture_group').face.apply(lambda s: {int(x) for x in s}).to_dict()
    took, cnt, groups_taken = [], {f: 0 for f in faces}, []
    for g_, gg in capt[capt.fresh].groupby('order', sort=True):
        if all(cnt[f] >= need[f] for f in faces): break
        if not gg.capture.isin(set(nv)).any(): continue   # a group without any eligible view of the tested faces contributes nothing and is not taken
        if len(took) + len(gg) > int(t1c['max_captures']): continue   # whole groups only; a group exceeding the cap is skipped, never split
        took += list(gg.capture); groups_taken.append(gg.group.iloc[0])
        for c_ in gg.capture:
            for f in nv.get(c_, ()): cnt[f] += 1
    met = all(cnt[f] >= need[f] for f in faces)
    T1v = ev[ev.source_capture_group.isin(set(took))][['observation_id', 'source_capture_group', 'face']].copy()
    T1v = T1v.merge(V[['observation_id', 'provider_id', 'provider_view', 'image_type', 'captured_at', 'camera_e', 'camera_n']], on='observation_id', how='left').merge(RE[['observation_id', 'heading_rad', 'pitch_rad', 'roll_rad', 'fov_deg_recorded', 'crop_version', 'apple_sidecar_source', 'resolve']], on='observation_id', how='left')
    T1v = T1v.merge(NPm[['observation_id']].assign(in_a1_panel=True), on='observation_id', how='left'); T1v['in_a1_panel'] = T1v.in_a1_panel.fillna(False).astype(bool)
    if T1v.in_a1_panel.any(): raise RuntimeError('a T1 view belongs to the inspected a1 panel: refused')
    lg = ds.dataset(str(paths['images_ledger'])).to_table(columns=['observation_id', 'pixel_sha256', 'payload_archive', 'payload_offset', 'payload_size'], filter=ds.field('observation_id').isin(T1v.observation_id.tolist())).to_pandas()
    T1v = T1v.merge(lg, on='observation_id', how='left')
    if T1v.payload_archive.isna().any(): raise RuntimeError('a T1 view has no images-ledger payload: refused')
    T1v = T1v.merge(capt[['capture', 'group', 'split', 'order']].rename(columns=dict(capture='source_capture_group')), on='source_capture_group', how='left')
    T1v['face_name'] = T1v.face.astype(int).map(FACE_NAME); T1v['cohort'] = 't1_fresh_tilt_validation'; T1v = T1v.drop(columns=['in_a1_panel']).sort_values(['order', 'source_capture_group', 'face']).reset_index(drop=True)
    t1_units = sorted(closure.units_of(T1v.rename(columns={})[['source_capture_group', 'camera_e', 'camera_n']].drop_duplicates('source_capture_group'), group_col='__none__')) if len(T1v) else []
    if set(t1_units) & exp_units: raise RuntimeError('T1 dependence units meet an existing exposure entry: refused')
    t1_digest = CO.digest(dict(views=T1v.observation_id.tolist(), pixels=T1v.pixel_sha256.tolist(), groups=sorted(set(T1v.group))))
    feat_bytes = gp['t1']['forecast']['feature_bytes_per_view']; sec_view = gp['t1']['forecast']['seconds_per_view']
    camera = dict(schema='a11-camera-gaps-v2', thresholds=dict(tilt=thr['tilt'], absolute_azimuth={k: thr['absolute_azimuth'][k] for k in ('min_inliers', 'min_pairs', 'min_pairs_per_face', 'support_median_abs_deg', 'support_share_within_10deg')}, relative_yaw={k: thr['relative_yaw'][k] for k in ('min_inliers', 'min_pairs', 'min_abs_dheading_deg', 'max_abs_dheading_deg')}, unchanged=True),
                  native_2021_domain=dict(domain=ndq['domain'], mode=ndq['mode'], per_face=per, faces_general_rotation_qualified=ndq['faces_general_rotation_qualified'], pooled_tilt=ndq['pooled_tilt'], handedness=dict(ndq['handedness'], readings=None), level_limit_deg=ndq['level_limit_deg'],
                                          statement='TA support (back, front) is the a1 r3 reanalysis of the frozen a1 holdout; no face passes its own TE (count below 100 on every face; back also misses the median-residual criterion, 1.007 > 1.0 deg); no face is general-rotation qualified under either rule'),
                  local_fresh_pool=dict(eligible_captures=int(len(capt)), eligible_views=int(len(elig)), excluded_by_exposure=int(capt.excluded_reasons.str.contains('exposure entries').sum()), excluded_by_experiment_separation=int(capt.excluded_reasons.str.contains('experiment population').sum()),
                                        excluded_whole_group=int(((capt.excluded_reasons == 'whole group holds an excluded capture')).sum()), fresh_captures=int(capt.fresh.sum()), fresh_groups=int(capt[capt.fresh].group.nunique()),
                                        fresh_views_by_face={FACE_NAME[int(f)]: int(n_) for f, n_ in elig[elig.source_capture_group.isin(set(capt.capture[capt.fresh]))].face.value_counts().items()}, fresh_roles=capt[capt.fresh].split.value_counts().astype(int).to_dict(),
                                        rule='eligible native 2021 views of the accepted a1 reconciliation; a capture is fresh when none of its dependence units (capture, final m6 component and every final component within the link radius) meets an exposure-history entry or the 55-setting experiment population, and its whole group (final component + <= 15 m) holds no excluded capture'),
                  side_face_absolute_azimuth=dict(side, rule='structural ceiling: every fresh 2..15 m pair face instance granted an admitted observation (no yield applied); exhausted when below the per-face minimum; heuristic_expected_admitted is an uncertain heuristic only'), handedness_relative_yaw=tb, a1_match_yield_by_face=my,
                  paired_groups=dict(a1_paired_validation_groups=int(NPg.pairable.sum()), a1_paired_groups_in_panel=int((NPg.pairable & NPg.cohort.isin(['development', 'holdout'])).sum()), fresh_groups_with_a_2_15m_pair=int(len(set(FP.group))) if len(FP) else 0,
                                     statement='the a1 panel drew every paired-validation group first (development / paired holdout); the remaining fresh pool is tilt-only, so absolute-azimuth (TA) and relative-yaw (TB) evidence cannot grow from local native pixels'),
                  domain_extension_evidence=dict(question='do the setting Apple views (orientation from the archive metadata JSON) carry the same recorded orientation as the native-sidecar domain the camera tests use?', orientation_identity=oi_sum,
                                                 setting_apple_views=dict(archive_metadata_json=int(SG.apple_views_archive_metadata_json.sum()), native_archive_sidecar=int(SG.apple_views_native_sidecar.sum())),
                                                 reading='own archive-metadata-JSON records equal the live provider record exactly (raw yaw / pitch / roll and capture time); native-sidecar records equal it within one raw unit; donor (metadata_nearest) records differ as expected. Both corpus routes therefore record the provider orientation itself, with crop_version 2 and the same recorded FOV',
                                                 consequence='a native back / front qualification would reach the setting Apple views only through an explicit, reviewed domain-extension amendment (same recorded values, same crop version / FOV; crop producer identity inferred from crop_version, not independently verified); it is not applied here'),
                  routes_not_locally_qualifiable={'apple_later_camera_unqualified': 'later Apple: the d2 later-capture tilt validation FAILED and its selector is exhausted (holdout inspected); no fresh later population is held locally: missing a later-camera population outside every inspected set with own sidecars',
                                                  'apple_2021_rig_campaign_window_rendering_path_unverified': 'remote 2021 Apple assets rendered by the acquisition renderer: recorded values equal the corpus (orientation_identity), but the rendering path itself has no validation; the in-corpus duplicates that would allow a same-capture comparison all lie in the 55-setting experiment population (protected; camera validation kept separate): missing a fresh in-corpus 2021 capture outside the settings with a live provider record (new remote metadata discovery)',
                                                  'google_provider_orientation_unvalidated': 'Google: local sources record only the panorama face (relative); no absolute heading is stored; validation needs per-panorama provider orientation (exact-id metadata) and a qualified reference face, i.e. it follows T1',
                                                  'mapillary / panoramax recorded compass': 'recorded compass / azimuth without a validated perspective or pitch / roll; no validation population is registered'})
    T1json = dict(name='T1_native_back_front_fresh_tilt', kind='local camera validation (corpus pixels; no remote request, no acquisition)', faces=[FACE_NAME[f] for f in faces], captures=int(T1v.source_capture_group.nunique()), groups=int(T1v.group.nunique()), views=int(len(T1v)),
                  views_by_face={FACE_NAME[int(f)]: int(n_) for f, n_ in T1v.face.value_counts().items()}, roles=T1v.drop_duplicates('source_capture_group').split.value_counts().astype(int).to_dict(), days=sorted(set(T1v.captured_at.astype(str).str[:10])),
                  required_views_by_face={FACE_NAME[f]: int(need[f]) for f in faces}, requirement_met=bool(met), membership_digest=t1_digest, dependence_units=len(t1_units), dependence_units_digest=CO.digest(t1_units),
                  payload_bytes=int(T1v.payload_size.sum()), feature_store_bytes_forecast=int(len(T1v) * feat_bytes), cpu_seconds_forecast=round(len(T1v) * sec_view, 1),
                  forecast=dict(rule=f'smallest whole-group prefix (seeded order sha256(seed | group)) whose views of each face reach N with P(Binomial(N, p_face) >= {tmin}) >= {t1c["pass_probability"]}; p_face = the a1 holdout estimator-ok yield of that face (a resource forecast from inspected outcomes, not a threshold)',
                                yields={FACE_NAME[f]: per[FACE_NAME[f]]['estimator_ok_yield'] for f in faces}, expected_ok_faces={FACE_NAME[f]: round(cnt[f] * per[FACE_NAME[f]]['estimator_ok_yield'], 1) for f in faces},
                                p_count_met={FACE_NAME[f]: round(float(binom.sf(tmin - 1, cnt[f], per[FACE_NAME[f]]['estimator_ok_yield'])), 4) for f in faces},
                                p_residual_criteria_met_at_min_faces={FACE_NAME[f]: per[FACE_NAME[f]]['pass_probability_at_min_faces'] for f in faces},
                                statement='p_residual: bootstrap of the a1 holdout per-face residuals at 100 faces (median hypot <= 1.0 deg and share within 3 deg >= 0.8); a planning estimate only. Back failed the median criterion in a1 (1.007 deg): a fresh back test can fail again'))
    tables = dict(setting_gaps=SG, candidate_pool=P.drop(columns=['tie']), candidate_gaps=G.drop(columns=['tie']), orientation_identity=OI, pair_classes=PC, t1_pool=capt, t1_membership=T1v)

    # ---------------------------------------------------------------------------------------------------- protocols (A10-P1: exact incidence + structural ceiling; forecasts are heuristics only)
    ceil_plan, inc_rows = structural_ceiling(OP, prot, mins, sset); ceil_all, _ = structural_ceiling(OP, prot, mins, None)
    CI = pd.DataFrame(inc_rows, columns=['protocol', 'role', 'setting', 'plan_id', 'pairs', 'established', 'not_checked', 'geometric_failed', 'geometric_only', 'ceiling_pairs', 'counted_in_ceiling']).sort_values(['protocol', 'role', 'setting']).reset_index(drop=True)
    CI['plan_id'] = CI.setting.map(plan_of); tables['ceiling_incidence'] = CI
    pp = pf['protocols']; prot_out = {}
    for pr, role in (('represented', 'represented'), ('excluded_settings', 'excluded_settings')):
        sg = SG[SG.role == role]; pcp = PC[PC.in_plan]
        exp_fit = float((pcp.heuristic_expected_established * pcp[f'{pr}_fit'] / pcp.ordered_pairs.clip(lower=1)).sum()); exp_eval = float((pcp.heuristic_expected_established * pcp[f'{pr}_eval'] / pcp.ordered_pairs.clip(lower=1)).sum())
        pco = PC[~PC.in_plan & (PC.pair_class == 'apple2021_x_apple2021')]
        prot_out[pr] = dict(m6_status=pp[pr]['status'], m6_shortfall=pp[pr]['shortfall'], thresholds=dict(descriptive=mins, inferential=unc, statement='retained from the accepted r4 / d3 recipe; never lowered'),
                            planned_settings=int(len(sg)), planned_settings_with_m6_eval_pairs=int((sg[f'pairs_{pr}_eval'] > 0).sum()), planned_m6_fit_pairs=int(sg[f'pairs_{pr}_fit'].sum()), planned_m6_eval_pairs=int(sg[f'pairs_{pr}_eval'].sum()),
                            planned_pairs_established=int(sg.pairs_established.sum()), planned_campaign_verified_captures=int(sg.campaign_verified.sum()), selected_candidate_ids=int(G[G.setting_role == role].shape[0]),
                            selected_candidates_geometry=dict(rule=f'primary setting rule: a repeat encounter lies within r_set = {d3["cohorts"]["r_set_m"]} m of the setting capture it pairs with (not weakened)', ids=int((G.setting_role == role).sum()), with_existing_partner_within_r_set=int((G[G.setting_role == role].existing_partners_within_r_set_m > 0).sum()),
                                                              existing_partner_edges=int(G[G.setting_role == role].existing_partners_within_r_set_m.sum()), with_selected_partner_within_r_set=int((G[G.setting_role == role].selected_partners_within_r_set_m > 0).sum()),
                                                              nearest_existing_capture_m=dict(min=float(G[G.setting_role == role].nearest_existing_capture_m.min()) if (G.setting_role == role).any() else None, median=float(G[G.setting_role == role].nearest_existing_capture_m.median()) if (G.setting_role == role).any() else None),
                                                              statement='exact geometry of the selected IDs against the existing captures of their setting; an ID beyond r_set of every existing capture cannot pair with them under the primary rule, only with another new capture within r_set'),
                            structural_ceiling=dict(frozen_55_settings=ceil_plan[pr], all_m6_lists=ceil_all[pr]),
                            heuristic_forecast=dict(expected_established_fit_pairs_at_planned_settings=round(exp_fit, 1), expected_established_eval_pairs_at_planned_settings=round(exp_eval, 1),
                                                    status='UNCERTAIN HEURISTIC ONLY: class rates from prespecified, nonrandom checks applied to unchecked pairs, split across protocol lists in proportion; neither an upper nor a lower bound; zero observed successes in a class do not imply that its unchecked pairs fail; used for no decision (Codex A10-P1)'),
                            outside_plan_apple2021_cross_day=dict(ordered_pairs=int(pco.ordered_pairs.sum()), settings=int(pco.settings.sum()), fit_list=int(pco[f'{pr}_fit'].sum()), eval_list=int(pco[f'{pr}_eval'].sum()),
                                                              statement='exact incidence outside the frozen settings, reported for completeness only; no setting-plan change is proposed (observed class yields come from nonrandom checks and cannot justify an outcome-driven amendment)'),
                            campaign_gate=dict(verified_independent_eval_campaigns=0, required=int(unc['min_campaigns']), status='unresolved; not a blanket stop',
                                               missing_field='an acquisition run / session identifier with a documented producer contract on every evaluation capture (context and target); see event_evidence',
                                               possible_routes='a separately reviewed event-within-contributor amendment that specifies its evidence and conservative dependence protection, or a source that records run identity; neither is proposed here'),
                            readiness=dict(ready=False, reason='required evidence is absent today (no qualified camera face, no established pair at the planned settings, no verified run identity on any evaluation capture); readiness is not inferred from low observed yields'))
    proto = dict(schema='a11-protocol-gaps-v2', protocols=prot_out, pair_class_yields={r.pair_class: dict(checked=int(r.checked), established=int(r.established), observed_yield=round(float(r['yield']), 4)) for _, r in yld.iterrows()},
                 yields_status='observed on prespecified, nonrandom d3 checks: heuristic only, never a bound or an impossibility statement',
                 ceiling_rule='structural_ceiling: exact admissible incidence of the accepted m6 lists (closure, protection, quarantine, roles applied), principal-selector counting (fit first; represented evaluation only at fitted settings), every untested admissible pair granted success, tested non-established pairs keep their outcome, one item per ordered pair; prerequisites listed per protocol; not a forecast',
                 correction='Codex A10-P1: the a10 statements that the planned settings cannot meet the descriptive minimums and that the class-yield products are upper bounds are withdrawn; a10 stays preserved as submitted')

    # ---------------------------------------------------------------------------------------------------- event evidence
    m6s = cap[cap.setting.isin(sset)]; m6s_chain = m6s.capture.map(chain_m6)
    evj = dict(schema='a11-event-evidence-v2', fields=['asset / revision', 'acquisition capture time (precision, basis)', 'physical setting', 'source sequence / upload unit', 'acquisition session / run', 'contributor / organisation', 'rig / device', 'conservative dependence block'],
               candidate_field_states={f: G[f'ev_{f}_state'].value_counts().astype(int).to_dict() for f in ('asset', 'revision', 'capture_time', 'setting', 'source_sequence', 'session_run', 'contributor', 'rig_device', 'dependence_block')},
               pool_field_states={f: P[f'ev_{f}_state'].value_counts().astype(int).to_dict() for f in ('capture_time', 'source_sequence', 'session_run', 'contributor', 'rig_device')},
               verified_acquisition_events=0, m6_planned_setting_captures=dict(captures=int(len(m6s)), campaign_evidence=m6s.campaign_evidence.astype(str).value_counts().astype(int).to_dict(), verified=int(m6s.campaign_identity_verified.fillna(False).astype(bool).sum())),
               apple_2021_continuity=dict(rule=cc, m6_apple_2021_captures=int(len(ac)), m6_chains=int(len(set(chain_m6.values()))), planned_setting_apple_captures=int(m6s_chain.notna().sum()), planned_setting_chains=int(m6s_chain.dropna().nunique()),
                                          planned_setting_chains_by_role={r_: int(m6s_chain[m6s.setting.isin(set(S_.setting[S_.role == r_]))].dropna().nunique()) for r_ in sorted(set(S_.role))}, planned_setting_days=int(m6s[m6s.provider == 'apple'].captured_at.astype(str).str[:10].nunique()),
                                          remote_records=int(len(rr)), remote_chains=int(rr.chain.nunique()), remote_chains_with_several_build_ids=multi_build,
                                          state='inferred, provisional: no device / vehicle / run identifier is recorded; the corpus and the tile listings may omit frames (false boundaries); concurrent vehicles cannot be separated; build_id is a data build, not a run (it changes inside continuous chains)',
                                          use='a reviewed hierarchy amendment would be required before any chain counts as a campaign unit; chains inside one contributor / provider block are never independent uncertainty units by themselves'),
               exact_missing_fields={'apple': 'a per-panorama acquisition run / vehicle identifier (records carry build_id, revision, timestamp_ms, coverage_type, tile; build_id changes inside continuous runs)', 'google': 'any run / vehicle identifier and a capture time finer than the month (records carry provider_id and YYYY-MM)',
                                     'mapillary': 'a producer-documented acquisition-run identifier (sequence is an upload unit; creator is a contributor, not a trip)', 'panoramax': 'an acquisition-run identifier (collection is an upload unit)', 'flickr': 'a trip identifier and a time zone (owner is a contributor; datetaken is local EXIF time)', 'bing': 'a capture event identifier and an exact capture time (records carry a capture date range); redownload is not permitted', 'gbif': 'capture time and any event identifier'},
               exhaustion=dict(local_sources_searched=['m6 consumer captures / views / records / closure (accepted)', 'a3 provider screen candidates (2,340 legacy + 1,030 remote, their retained source-record slices)', 'a1 native panel / native camera records', 'the a5 exact-id refresh record'], verified_run_fields_found=0,
                               statement='no accepted local source or retained provider record carries an acquisition run / session identifier; more images under the same record contracts cannot add it. Unresolved, not a blanket stop: a reviewed event-within-contributor amendment (evidence + conservative dependence protection) or a source recording run identity could address it'))

    # ---------------------------------------------------------------------------------------------------- budgets + tranche
    bud = dict(schema='a11-budgets-v2', authorization_ledger=led['authorization'], image_ledger=led['image'], storage_policy=gp['storage_policy'],
               t1_consumption=dict(provider_requests=0, image_downloads=0, wire_bytes=0, decoded_bytes=0, local_pixel_reads=int(len(T1v)), local_payload_bytes=int(T1v.payload_size.sum()), feature_store_bytes_forecast=int(len(T1v) * feat_bytes)),
               cumulative_after_t1=dict(provider_requests=led['authorization']['attempts'], image_downloads=led['image']['attempts'], image_wire_bytes=led['image']['wire_bytes'], statement='T1 adds no remote request and no download'))
    tr = dict(schema='a11-tranche-proposal-v2', status='PROPOSED for Codex review; nothing is executed, no pixel is read and no exposure is registered by this stage',
              smallest_useful_next_tranche=T1json,
              why_this_is_the_smallest_useful=['no face of any camera domain is general-rotation qualified, so no Apple view can carry the level full-query label and no Google / later / remote-rendered Apple route has a qualified reference; every camera route therefore waits for a qualified native face',
                                               'back and front already have TA support; each misses only its own TE (count; back also the median criterion), which single-image tilt evidence on fresh native captures can test',
                                               'it needs no remote request, no new acquisition and no GPU (the accepted CPU producer), and reads only back / front views of whole fresh groups',
                                               'the protocol lists at the planned settings hold Apple endpoints in every pair class (ceiling_incidence); every Apple endpoint needs a qualified face before its pair can be queried'],
              addresses=['camera: native 2021 back / front TE (own face, own minimum) -> general_rotation_qualified_d3_anchor_rule for back / front if TE passes (TA from a1 r3)', 'prerequisite of every Apple full query (level label) and of the reference face any Google / remote-Apple validation needs'],
              does_not_address=['left / right faces (no TA support; the fresh pool holds no 2..15 m pair, so the structural side-face TA ceiling is 0 < 10 per face: side_face_absolute_azimuth)', 'the d2 holdout handedness rule (TB) when locally exhausted (handedness_relative_yaw)', 'the setting Apple views (archive metadata JSON) without a reviewed domain-extension amendment',
                                'later Apple, Google, Mapillary / Panoramax and remote-rendered Apple routes', 'correspondence qualification of any pair (needs a separate release after camera support)', 'campaign evidence of any evaluation capture (unresolved; see event_evidence)', 'admitted items / protocol minimums (protocol_gaps: exact incidence and structural ceiling)'],
              protection=dict(fresh_rule=camera['local_fresh_pool']['rule'], roles='train / val roles recorded, never changed; no evaluation / held capture is in the pool', exposure=dict(entry_name='t1_native_te_<test identity[:16]>', mode='fresh', new_pixel_reads=True, units=len(t1_units), registered='before the first pixel, by the accepted History.register; an identical re-registration recovers, a different one refuses'),
                              five_pilot_captures='development_render_diagnostic permanently; not in any pool; never promoted', camera_validation_separate_from_experiment=True),
              geometry=dict(faces='face 0 = back, face 2 = front (signed face map APPLE_RIG_MAP via encounter_data.camera.RIG_MAP); each face judged on its own; qualification of one face never qualifies a sibling', estimator='vertical-line vanishing direction (gravity_inventory.vvp_up) on each crop vs the recorded rig pitch / roll through the signed face map', crop='518 px, recorded FOV, principal point W/2 (accepted matcher / estimator, 0.5 px convention difference reported in a1, unchanged)',
                            pairs='whole groups may contain 2..15 m pairs; any same-face pair is reported descriptively under the unchanged TA thresholds (no new test)'),
              execution=dict(producer='accepted encounter_data.camera.produce_features in the pinned attention_pass runtime (decode, ledger-digest check with refusal, SIFT, vertical-vanishing tilt)', thresholds='d3 camera.tilt unchanged (min_faces 100, median hypot <= 1.0 deg, share within 3 deg >= 0.8)', gate='scripts/one_off/_gated_run.sh (central RAM gate)', gpu=False, network=False),
              stopping=['refuse before any pixel when the exposure history is not at this plan\'s pinned state, or when any T1 unit meets an existing entry (re-plan)', 'a view whose bound decode differs from its ledger digest gets no features and is refused (counted; never replaced)',
                        'no replacement or second draw: unreadable / failed views are not substituted from the pool', 'one evaluation per face under the fixed thresholds; a failed face stays failed and is reported; no re-scoring with changed parameters',
                        'stop if the RAM gate or the bulk-disk reserve (>= 150 GiB free) refuses; resume only the same membership'],
              recovery=['feature production is resumable per shard (accepted producer reuses verified shards)', 'exposure registration is idempotent (identical entry recovers)', 'the stage receipt binds membership digest, code and thresholds; completed reuse re-authenticates them'],
              outcome_handling=dict(pass_='back / front become general-rotation qualified under the d3 anchor rule for the native 2021 domain (tested days); nothing else is promoted; the next increments below become reviewable', fail='the failed face(s) stay unqualified; the remaining fresh pool is NOT redrawn without review; the plan returns to Codex with the outcome'),
              conditional_next_increments=[dict(name='T2_local_correspondence_planned_fit', prerequisite='T1 pass + reviewed domain extension (setting Apple views)', what='accepted d3 correspondence check on the untested fit-list pairs at the frozen settings whose endpoints are then camera-qualified (local corpus pixels, whole components, frozen before pixels)', remote=0, why='exact incidence: see protocol_gaps.structural_ceiling.frozen_55_settings; the fit side is not campaign-gated'),
                                           dict(name='T3_google_exact_id_orientation', prerequisite='T1 pass', what='exact-id provider metadata refresh of the Google captures at the planned settings plus a fresh Google validation cohort outside them, then the unchanged TA test against qualified Apple faces', remote='<= one request per panorama through the authorization ledger (remaining balance in budgets)', why='exact incidence: Apple-Google pairs are 516 of the 534 ordered pairs at the planned settings')],
              not_proposed=['no setting-plan amendment: observed class yields come from nonrandom checks and cannot justify an outcome-driven change of the frozen settings (A10-P1)'],
              exhaustion=dict(campaign=evj['exhaustion'], tb=tb, side_faces=side_faces, remote_apple_rendering='see camera_gaps.routes_not_locally_qualifiable'),
              cumulative_budgets=dict(authorization_ledger=dict(used=led['authorization']['attempts'], remaining=led['authorization']['remaining']), image_ledger=dict(used=led['image']['attempts'], wire_bytes=led['image']['wire_bytes'], remaining=led['image']['remaining']), t1=bud['t1_consumption']))
    summ = dict(settings=int(len(SG)), by_role=SG.role.value_counts().astype(int).to_dict(), candidates=int(len(P)), candidates_by_class=P.selection_class.value_counts().astype(int).to_dict(), selected_ids=int(len(G)), selected_by_provider=G.provider.value_counts().astype(int).to_dict(),
                settings_with_six=int((G.groupby('plan_id').size() == int(sel['max_per_setting'])).sum()), settings_with_none=int(len(set(SG.plan_id) - set(G.plan_id))), selected_fresh_for_camera_validation=int(G.fresh_for_camera_validation.sum()),
                orientation_identity={k: v['states'] for k, v in oi_sum.items()}, t1=dict(captures=T1json['captures'], groups=T1json['groups'], views=T1json['views'], views_by_face=T1json['views_by_face'], requirement_met=met, p_count_met=T1json['forecast']['p_count_met'], p_residual=T1json['forecast']['p_residual_criteria_met_at_min_faces']),
                fresh_pool=camera['local_fresh_pool']['fresh_captures'], tb_locally_exhausted=tb['locally_exhausted'], side_faces_locally_exhausted={k: v['locally_exhausted'] for k, v in side_faces.items() if k in ('left', 'right')},
                pair_class_yields=proto['pair_class_yields'], yields_status=proto['yields_status'],
                structural_ceiling={k: dict(frozen_55_settings=v['structural_ceiling']['frozen_55_settings']['ceiling'], all_m6_lists=v['structural_ceiling']['all_m6_lists']['ceiling']) for k, v in prot_out.items()}, readiness=False, verified_acquisition_events=0, exposure_entries=[e['name'] for e in entries], authorization_ledger_attempts=led['authorization']['attempts'], image_ledger_attempts=led['image']['attempts'],
                pilot_role=dict(captures=pilot_caps, bound_row_roles=sorted(set(PR.role.astype(str))), extract_record_sha256=CO.digest(pext['receipt']['outputs']), statement='the five pilot captures stay development_render_diagnostic permanently; never selectable here'))
    return dict(tables=tables, json=dict(camera_gaps=camera, protocol_gaps=proto, event_evidence=evj, budgets=bud, tranche=tr, summary=summ))


def recipe_pair_max(gp): return float(gp['pair_max_m'])


def _bootstrap_pass(ok, n, tcfg, b):
    """P(a fresh face with n estimator-ok views meets the median-hypot and share criteria), by resampling the inspected a1 residuals (planning only)."""
    if not len(ok): return None
    rng = np.random.default_rng(int(b['seed'])); rp = (ok.est_pitch - ok.rec_pitch).to_numpy(float); rr = (ok.est_roll - ok.rec_roll).to_numpy(float); hits = 0
    for _ in range(int(b['reps'])):
        i = rng.integers(0, len(rp), n); med = math.hypot(np.median(np.abs(rp[i])), np.median(np.abs(rr[i]))); sh = float((np.hypot(rp[i], rr[i]) <= 3.0).mean())
        hits += bool(med <= tcfg['support_median_abs_deg'] and sh >= tcfg['support_share_within_3deg'])
    return round(hits / int(b['reps']), 4)


def _gaps(r):
    role = r['setting_role']
    if role == 'represented': g = 'represented: withheld target (linked to a represented held target)' if r['represented_target_dependence'] else 'represented: fitting encounter or withheld target (assigned before pixels)'
    elif role == 'excluded_settings': g = 'excluded: withheld encounter inside the setting\'s protected group' + (' (excluded-protocol conflict: whole component excluded)' if r['protocol_excluded_conflict'] else '')
    else: g = 'reserve: fitting-only component'
    return g


def _prereq(r, sel):
    out = [sel['route_prerequisite'].get(r['route'], 'camera route without a registered validation')]
    if r['selection_class'] == 'metadata_resolvable': out.append('exact metadata follow-up: ' + r['follow_up_reasons'])
    out.append('correspondence qualification of its pairs (pixels; separate release)')
    if r['setting_role'] != 'reserve': out.append('verified acquisition run / session identity if used as an evaluation endpoint')
    if not r['fresh_for_camera_validation']: out.append('shares dependence units with exposure entries ' + r['exposure_entries_sharing_units'] + ': never usable as fresh camera validation')
    return ' | '.join(out)
