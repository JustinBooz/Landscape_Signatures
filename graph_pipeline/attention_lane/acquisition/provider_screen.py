"""Stage `provider_screen`: the targeted provider METADATA driver and screen of a1 (handoff steps 5-6). No image is requested; no sealed row is read.

Order of work:
  1. authenticate inputs: the reviewed settings plan (its stage record, code and recipe digests and every registered output), accepted m6 views /
     captures / closure, the 2026-09-30 acquisition ledger, the pinned streetlevel files and the exposure history (recipe-pinned state);
  2. open the ONE ledger of this authorization (acquisition/screen_budget.ledger_for: binding, caps, registered prefix) BEFORE any completed reuse;
     a completed stage is reused only when its receipt's ledger state is a prefix of that ledger;
  3. reuse first (zero network): the acquisition ledger's `candidate` rows inside the 55 frozen setting envelopes. Only candidate-status rows are
     materialised, and only (source, id, position) until their own block is positive and they lie inside an envelope; payload columns are then read
     for exactly the admitted (source, id) pairs (review A1-S4). Bing stays existing-metadata-only;
  4. requests (acquisition/screen_requests.py): phase 1 for the 12 remote settings, phase 2 Google panoramas by id (frozen from phase-1 results);
  5. outputs: deterministic functions of the ledger and the authenticated inputs (a restart or another output root replays durable results with zero
     requests; a builder repair rebuilds them without touching the executed request identities).

Candidate semantics:
  * OBSERVATIONS of one exact object (legacy row, coverage-tile record, exact-id detail) are reconciled into one candidate (review A1-S1). Its
    provenance is kept per observation. Position, orientation (wrapped angles) and date disagreements beyond tolerance quarantine the candidate as
    `conflicting_observations`; agreement fills missing fields from lower-priority observations. Google coverage-tile pitch under the pinned tile
    parser differs from the exact-id detail pitch by exactly 90 deg on every matched panorama of the live screen (83 / 83): its convention is not
    established, so it is kept as a raw field (`tile_pitch_rad_pinned_parser`) and never used as orientation; pitch comes from the detail only.
  * ADMISSION for the image proposal is transitive (review A1-S2). The accepted m6 closure is extended with the candidate's own block, exact duplicates
    (same provider id), the accepted closure's geometric link (setting membership: closure captures within the m6 setting pair distance,
    `dependence_link_m`), sequence links (Mapillary seq) and contributor links (Mapillary creator, Flickr owner). Camera-test exposure linkage keeps
    the wider panel radius (`link_radius_m`). Candidates linked to each other form new components. A candidate is `admitted_for_image_proposal` only when:
      - it has no reject reason and is not already in the corpus;
      - no linked accepted component is quarantined or lacks positive protection;
      - its new component holds exactly one role, its own block role;
      - its contributor identity is not unresolved.
    Every other candidate stays `metadata_follow_up` with explicit reasons. Old roles and contributor groups are never changed. The same closure
    carries the protocol rules (an excluded held-out group and an excluded-protocol fit setting in one dependence component is refused; dependence on
    a represented held-out target withholds the candidate with that target) and the camera-test EXPOSURE lineage (review A1-S2b): a candidate
    linked, by any of these links or transitively through a new component, to an exposed component is never fresh for camera validation. There is
    no same-role or same-block gate against the planning setting: the planning association is not a protocol allocation.
  * EVENTS (review A1-S3): provider|day (Google: month) labels are a named PLANNING PROXY only. Verified acquisition events and campaign independence
    remain unknown / zero without supporting source evidence. The exact identifiers (sequence, build / revision, collection, owner, uploader,
    timestamps) are preserved with their provenance."""
import json, math, time
from collections import Counter
from pathlib import Path
import numpy as np, pandas as pd
import pyarrow.dataset as ds
from scipy.spatial import cKDTree
from metadata_intake import mapillary_meta as MM
from . import common as CO, exposure as EX, providers as P, raw_records as RR, screen_budget as SB, screen_requests as SR, transport as TR

STAGE = 'provider_screen'
OUTPUTS = dict(request_manifest='request_manifest.json', capabilities='capabilities.json', observations='observations.parquet', candidates='candidates.parquet', campaign_evidence='campaign_evidence.parquet',
               protection='protection.json', tranche='proposed_tranche.json', resources='resource_ledger.json', source_records='source_records.json')
CODE = {**SR.REQUEST_CODE, 'acquisition/exposure.py': CO.HERE / 'exposure.py', 'acquisition/provider_screen.py': CO.HERE / 'provider_screen.py'}
PACKAGES = ('acquisition', 'metadata_intake')
S = CO.Stage(STAGE, OUTPUTS, CODE, PACKAGES)
LEGACY_MIN = ['source', 'source_id', 'lv95_e', 'lv95_n']
LEGACY_PAYLOAD = ['source', 'source_id', 'status', 'sequence_id', 'collection_id', 'creator', 'captured_at', 'lon', 'lat', 'lv95_e', 'lv95_n', 'is_pano', 'license', 'camera', 'compass', 'notes']
TOL = dict(position_m=2.0, angle_deg=1.0)
PRIORITY = dict(a1_remote_detail=0, a1_remote_metadata=1, acquisition_ledger_20260930_candidate=2)
LEGACY_HEADING = dict(apple='rad', google='rad', bing='rad', panoramax='deg')


def block_of(e, n, m=500): return f'{int(math.floor(e / m))}:{int(math.floor(n / m))}'


def authenticate(recipe):
    ps = recipe['provider_screen']; paths, ident = {}, {}
    sp = ps['settings_plan']; rec = CO.load_json(sp['record']['path'])
    if CO.sha(sp['record']['path']) != sp['record']['sha256']: raise RuntimeError('settings plan record differs from its pin: refused')
    r = rec['receipt']
    if r['code'].get('acquisition/settings_plan.py') != sp['reviewed_code_sha256'] or r['recipe_sha256'] != sp['reviewed_recipe_sha256']: raise RuntimeError('settings plan was not produced by the reviewed code / recipe: refused')
    for k, e in r['outputs'].items():
        f = Path(sp['record']['path']).parent / e['path']
        if CO.sha(f) != e['sha256']: raise RuntimeError(f'settings plan output {k} differs from its receipt: refused')
        paths[f'plan_{k}'] = f
    ident['settings_plan'] = dict(record=sp['record']['sha256'], outputs={k: e['sha256'] for k, e in r['outputs'].items()})
    p, i = CO.authenticate_m6({k: recipe['m6']['consume'][k] for k in ('views', 'captures', 'closure', 'protocols')}); paths.update({f'm6_{k}': v for k, v in p.items()}); ident['m6'] = dict(manifest=CO.M6_MANIFEST, consumed=i)
    for k, path in CO.authenticate_files(ps['files']).items(): paths[k] = path; ident[k] = ps['files'][k]['sha256']
    ident['streetlevel'] = ps['streetlevel_pins']; ident['exposure_history_expected'] = recipe['exposure_history']['expected']
    return paths, ident


# ------------------------------------------------------------------------------------------------------------------------ legacy (A1-S4)
def _read(path, columns, flt): return ds.dataset(str(path), format='parquet').to_table(columns=columns, filter=flt)


def legacy_admitted(path, settings, pos, envelope_m, reader=_read):
    """(plan_id, source, source_id) of candidate-status legacy rows whose own block is positive and that lie inside a setting envelope. Only candidate
    rows are materialised, and only their identity and position."""
    m = reader(path, LEGACY_MIN, ds.field('status') == 'candidate').to_pandas()
    if not len(m): return pd.DataFrame(columns=['plan_id', 'source', 'source_id'])
    m['block'] = [block_of(e, n) for e, n in zip(m.lv95_e, m.lv95_n)]; m = m[m.block.isin(set(pos))]   # own positive block BEFORE any other field
    rows = []
    for s in settings.itertuples(index=False):
        k = (m.lv95_e >= s.e0 - envelope_m) & (m.lv95_e <= s.e1 + envelope_m) & (m.lv95_n >= s.n0 - envelope_m) & (m.lv95_n <= s.n1 + envelope_m)
        rows += [dict(plan_id=s.plan_id, source=a, source_id=b) for a, b in zip(m.source[k], m.source_id[k])]
    return pd.DataFrame(rows, columns=['plan_id', 'source', 'source_id'])


def legacy_payload(path, keep, reader=_read):
    """Payload columns of exactly the admitted (source, source_id) pairs: an exact per-source filter at the reader, a refusal of any other returned row,
    and no read at all for an empty admission."""
    if not len(keep): return pd.DataFrame(columns=LEGACY_PAYLOAD)
    flt = None
    for src, g in keep.groupby('source'):
        f = (ds.field('source') == src) & ds.field('source_id').isin(sorted(set(g.source_id.astype(str))))
        flt = f if flt is None else (flt | f)
    T = reader(path, LEGACY_PAYLOAD, (ds.field('status') == 'candidate') & flt).to_pandas(); adm = set(zip(keep.source, keep.source_id.astype(str)))
    if any((a, str(b)) not in adm for a, b in zip(T.source, T.source_id)) or (T.status != 'candidate').any(): raise RuntimeError('the legacy payload reader returned a non-admitted row: refused')
    return T.drop_duplicates(['source', 'source_id'])


# ------------------------------------------------------------------------------------------------------------------------ observations (A1-S1)
A1_ARCHIVE_PROVIDERS = 'df57dcb3941109cf3577fb61a0471ce4446fb9067ea0f2d04170f0dbbf21f221'
A1_OMITTED = dict(google_tile='the admitted coverage-tile subrecord (raw JSON entry) and its link indices; only the projection survives',
                  google_pano='the admitted photometa message (raw JSON); tile_size, image_sizes, links, depth, address, copyright and the remaining parser fields; only the projection survives',
                  mapillary='the admitted Graph item (raw JSON): creator object, geometry objects; only the projection survives',
                  flickr='the admitted photo object (raw JSON): title, server / farm / secret, visibility flags; only the projection survives',
                  apple='nothing for admitted panoramas: the exact protobuf pano / build / camera slices are retained in the ledger result')


def source_state(prov, key, rec, states, store, executed_deps):
    """(state, source record digest) of one remote observation: verified in the store, the Apple slices retained in an a1 ledger result (copied into
    the store with linkage to that completion, not new evidence), or unavailable (an a1 projection only, never reconstructed)."""
    if rec.get('source_record_sha256'):
        store.get(rec['source_record_sha256']); return 'retained_source_record', rec['source_record_sha256']
    st = states[(prov, key)]; c = st[3]
    if prov == 'apple' and rec.get('raw_pano_b64'):
        src = dict(tile=[int(x) for x in rec['tile'].split(',')], raw_pano_b64=rec['raw_pano_b64'], raw_build_b64=rec['raw_build_b64'], raw_cameras_b64=rec['raw_cameras_b64'])
        req = dict(provider=prov, key=key, attempt=c['attempt'], host=c['host'], path=c['path'], body_sha256=c['body_sha256'], decoded_bytes=c['decoded_bytes'], origin='a1 ledger completion: the interpreted result retained these exact slices; copied, not re-requested')
        d = store.put(RR.record(prov, 'apple_tile_pano_slices', rec['capture_key'], req, dict(interpreter=P.PARSERS['apple'], executed_request_identity=executed_deps), {k: rec.get(k) for k in ('e', 'n', 'block', 'block_role', 'plan_ids')}, src))
        return 'retained_ledger_result_slices', d
    return 'unavailable_a1_projection_only', None


def observation_rows(results, keep, F, pos, states=None, store=None, executed_deps=None):
    rows = []
    for (prov, key), res in results.items():
        if not res or 'records' not in res: continue
        origin = 'a1_remote_detail' if key.startswith('pano_') else 'a1_remote_metadata'
        for rec in res['records']:
            if prov == 'google' and origin == 'a1_remote_metadata':   # coverage-tile pitch: convention not established (exactly 90 deg from the detail pitch on every matched panorama)
                rec = dict(rec, tile_pitch_rad_pinned_parser=rec.get('pitch_rad'), pitch_rad=None)
            sstate, sdig = source_state(prov, key, rec, states, store, executed_deps) if states is not None else ('not_checked', None)
            body = states[(prov, key)][3]['body_sha256'] if states is not None else None
            for pid in rec['plan_ids'].split('|'): rows.append(dict(rec, plan_id=pid, origin=origin, request_key=f'{prov}:{key}', source_record_state=sstate, source_record_sha256=sdig, source_body_sha256=body))
    Fi = F.set_index(['source', 'source_id']) if len(F) else None
    for r in keep.itertuples(index=False):
        f = Fi.loc[(r.source, r.source_id)]; f = f.iloc[0] if isinstance(f, pd.DataFrame) else f; comp = None if pd.isna(f.compass) else float(f.compass); b = block_of(f.lv95_e, f.lv95_n)
        rows.append(dict(provider=r.source, provider_id=str(r.source_id).split('_')[0] if r.source == 'apple' else str(r.source_id), capture_key=str(r.source_id), plan_id=r.plan_id, origin='acquisition_ledger_20260930_candidate', request_key='legacy:ledger.parquet',
                         lat=float(f.lat), lon=float(f.lon), e=float(f.lv95_e), n=float(f.lv95_n), block=b, block_role=pos[b], captured_at=None if pd.isna(f.captured_at) else str(f.captured_at),
                         sequence=None if pd.isna(f.sequence_id) else str(f.sequence_id), collection=None if pd.isna(f.collection_id) else str(f.collection_id), creator=None if pd.isna(f.creator) else str(f.creator),
                         is_pano=None if pd.isna(f.is_pano) else bool(f.is_pano), camera=None if pd.isna(f.camera) else str(f.camera), license=None if pd.isna(f.license) else str(f.license), notes=str(f.notes)[:200],
                         legacy_heading_rad=comp if LEGACY_HEADING.get(r.source) == 'rad' else None, legacy_azimuth_deg=comp if LEGACY_HEADING.get(r.source) == 'deg' else None,
                         source_record_state='legacy_manifest_row (the admitted 2026-09-30 acquisition-ledger row itself)', source_record_sha256=None, source_body_sha256=None))
    return pd.DataFrame(rows)


def _missing(v): return v is None or (isinstance(v, float) and math.isnan(v))


def _day(r):
    for k in ('captured_at', 'date'):
        v = r.get(k)
        if isinstance(v, str) and len(v) >= 7 and v[:4].isdigit(): return v[:10] if len(v) >= 10 and v[7] == '-' else v[:7]
    return None


def _num(v): return float(v) if isinstance(v, (int, float, np.floating, np.integer)) and not isinstance(v, bool) and not (isinstance(v, float) and math.isnan(v)) else None
def _wrap(a): return (a + 180.0) % 360.0 - 180.0


def _heading_deg(r):
    if _num(r.get('heading_rad')) is not None: return math.degrees(r['heading_rad'])
    if _num(r.get('legacy_heading_rad')) is not None: return math.degrees(r['legacy_heading_rad'])
    for k in ('azimuth_deg', 'legacy_azimuth_deg', 'compass_angle'):
        if _num(r.get(k)) is not None: return float(r[k])
    return None


def reconcile(O):
    """One candidate per (plan_id, provider, capture_key): highest-priority observation first, missing fields filled from the others, conflicts beyond
    tolerance recorded and quarantined, provenance of every observation kept."""
    if not len(O): return O
    out = []
    for (pid, prov, key), g in O.groupby(['plan_id', 'provider', 'capture_key'], sort=True):
        recs = sorted(g.to_dict('records'), key=lambda r: (PRIORITY[r['origin']], r['request_key'])); base = dict(recs[0]); conf = []
        for o in recs[1:]:
            d = math.hypot(base['e'] - o['e'], base['n'] - o['n'])
            if d > TOL['position_m']: conf.append(f'position {d:.1f} m ({o["origin"]})')
            ha, hb = _heading_deg(base), _heading_deg(o)
            if ha is not None and hb is not None and abs(_wrap(ha - hb)) > TOL['angle_deg']: conf.append(f'heading {abs(_wrap(ha - hb)):.2f} deg ({o["origin"]})')
            for k in ('pitch_rad', 'roll_rad'):
                if _num(base.get(k)) is not None and _num(o.get(k)) is not None and abs(_wrap(math.degrees(base[k] - o[k]))) > TOL['angle_deg']: conf.append(f'{k[:-4]} {abs(_wrap(math.degrees(base[k] - o[k]))):.2f} deg ({o["origin"]})')
            da, db = _day(base), _day(o)
            if da and db and da[:min(len(da), len(db))] != db[:min(len(da), len(db))]: conf.append(f'date {da} vs {db} ({o["origin"]})')
            for k, v in o.items():
                if _missing(base.get(k)): base[k] = v
        base.update(observations=len(recs), origins=';'.join(f'{r["origin"]}@{r["request_key"]}' for r in recs), observation_conflicts='; '.join(conf), origin=recs[0]['origin']); out.append(base)
    return pd.DataFrame(out)


def _finite(*v): return all(_num(x) is not None and np.isfinite(x) for x in v)


def route(r):
    p = r['provider']; remote = r['origin'] != 'acquisition_ledger_20260930_candidate'
    if r.get('observation_conflicts'): return 'conflicting_observations', f'conflicting_observations: {r["observation_conflicts"]}'
    if not _finite(r.get('lat'), r.get('lon')): return 'none', 'nonfinite_coordinates'
    if p == 'apple':
        if not remote: return 'apple_ledger_heading_only', 'own_pitch_roll_not_in_existing_metadata'
        if not _finite(r.get('heading_rad'), r.get('pitch_rad'), r.get('roll_rad')): return 'apple_own_orientation', 'missing_own_orientation'
        return ('apple_2021_rig_campaign_window_rendering_path_unverified' if str(r.get('captured_at', ''))[:4] == '2021' else 'apple_later_camera_unqualified'), ''
    if p == 'google':
        if not _finite(r.get('heading_rad'), r.get('pitch_rad'), r.get('roll_rad')): return 'google_provider_orientation_unvalidated', 'missing_provider_orientation'
        return 'google_provider_orientation_unvalidated', '' if _day(r) else 'capture_date_unknown'
    if p == 'mapillary':
        if not remote: return 'mapillary_ledger_without_camera_fields', 'camera_fields_not_in_existing_metadata'
        if not _missing(r.get('exif_orientation')) and r.get('exif_orientation') != 1: return 'mapillary_recorded_compass_unvalidated', 'unsupported_exif_orientation'
        if _num(r.get('compass_angle')) is None: return 'none', 'missing_recorded_heading'
        if r.get('compass_angle') == 0: return 'mapillary_recorded_compass_unvalidated', 'possibly_defaulted_heading_zero'
        return f'mapillary_recorded_compass_unvalidated_{r.get("camera_type") or "unknown_camera_type"}', ''
    if p == 'panoramax':
        if _num(r.get('azimuth_deg')) is None and _num(r.get('legacy_azimuth_deg')) is None: return 'none', 'missing_recorded_heading'
        return 'panoramax_recorded_azimuth_unvalidated', ''
    if p == 'bing': return 'bing_existing_metadata_only_no_redownload', 'bing_outside_first_pilot'
    return 'none', 'missing_recorded_heading'


# ------------------------------------------------------------------------------------------------------------------------ closure (A1-S2)
def contributor_links(r):
    """(link keys in the accepted closure's vocabulary, contributor state)."""
    p = r['provider']; links = []
    if p == 'mapillary':
        if not _missing(r.get('sequence')): links.append(f'seq:{r["sequence"]}')
        if not _missing(r.get('creator_id')): links.append(f'mapillary_creator:{r["creator_id"]}')
        return links, ('linked_by_record' if not _missing(r.get('creator_id')) else 'unresolved')
    if p == 'flickr': return ([f'flickr_owner_id:{r["owner"]}'], 'linked_by_record') if not _missing(r.get('owner')) else ([], 'unresolved')
    if p == 'commons': return [], 'unresolved'   # the uploader is not the accepted attribution label: the contributor block cannot be joined
    if p == 'panoramax': return ([f'panoramax_collection:{r["collection"]}'] if not _missing(r.get('collection')) else []), 'none_in_accepted_closure'
    return [], 'none_recorded'


def admission(C, CL, views, link_radius, exposure, closure, protocol=None):
    """Transitive admission of candidates over the authenticated accepted closure plus candidate-candidate links (never changing an old role).
    exposure: dict(units, by_component) of the camera-test exposure history; protocol: m6 protocol memberships of accepted components."""
    if not len(C): return C
    comp = dict(zip(CL.capture, CL.component)); roles = CL.groupby('component').component_roles.first().to_dict(); quar = CL.groupby('component').quarantined.any().to_dict(); prot = CL.groupby('component').positive_protection.all().to_dict()
    by_link = {}
    for col in ('raw_sequence_group', 'contributor_block'):
        for k, c in zip(CL[col], CL.component):
            if isinstance(k, str) and k: by_link.setdefault(k, set()).add(c)
    dup = {}
    for p, pid, cap in zip(views.provider, views.provider_id.astype(str), views.source_capture_group):
        if cap in comp: dup.setdefault((p, pid), set()).add(comp[cap])
    tree = cKDTree(CL[['e', 'n']].to_numpy(float)); comps_arr = CL.component.to_numpy(); rows = []
    for r in C.to_dict('records'):
        spatial = {comps_arr[i] for i in tree.query_ball_point([r['e'], r['n']], link_radius)}; links, cstate = contributor_links(r)
        via_links = set().union(*[by_link.get(k, set()) for k in links]) if links else set(); dups = dup.get((r['provider'], str(r['provider_id'])), set()); linked = spatial | via_links | dups
        rows.append(dict(linked_components=sorted(linked), spatial_components=len(spatial), sequence_contributor_components=len(via_links), duplicate_components=len(dups), link_keys=links, contributor_state=cstate,
                         linked_roles=sorted({x for c in linked for x in str(roles.get(c, 'unknown')).split('|')}), linked_quarantined=any(quar.get(c, True) for c in linked), linked_unprotected=not all(prot.get(c, False) for c in linked)))
    C = pd.concat([C.reset_index(drop=True), pd.DataFrame(rows)], axis=1)
    parent = list(range(len(C)))   # candidate-candidate components: shared accepted component, shared link key, the same object, or the link radius
    def find(i):
        while parent[i] != i: parent[i] = parent[parent[i]]; i = parent[i]
        return i
    seen = {}
    for i, r in enumerate(C.itertuples(index=False)):
        for k in list(r.linked_components) + list(r.link_keys) + [f'object:{r.provider}:{r.capture_key}']:
            if k in seen: parent[find(i)] = find(seen[k])
            else: seen[k] = i
    for a, b in cKDTree(C[['e', 'n']].to_numpy(float)).query_pairs(link_radius): parent[find(a)] = find(b)
    root = [find(i) for i in range(len(C))]; C['new_component'] = [f'nc{r:05d}' for r in root]; role_set = {}
    for rt, own, lr in zip(root, C.block_role, C.linked_roles): role_set.setdefault(rt, set()).update([own] + list(lr))
    C['component_role_set'] = ['|'.join(sorted(role_set[rt])) for rt in root]
    # camera-test exposure through the SAME closure (review A1-S2b): linked accepted components (duplicate / setting / sequence / contributor links),
    # the panel-radius exposure units, and every candidate of the same new component (transitive)
    exp_by = exposure['by_component']; units = [closure.units(f'{p}:{k}', e, n) for p, k, e, n in zip(C.provider, C.capture_key, C.e, C.n)]; nc_exp = {}
    for rt, lc, u in zip(root, C.linked_components, units):
        names = set().union(*[set(exp_by.get(c, ())) for c in lc]) if lc else set()
        names |= set().union(*[set(exp_by.get(x.split(':', 2)[2], ())) for x in u & exposure['units']]) if u & exposure['units'] else set()
        nc_exp.setdefault(rt, set()).update(names)
    C['camera_exposure_lineage'] = ['|'.join(sorted(nc_exp[rt])) for rt in root]; C['links_camera_exposed_units'] = C.camera_exposure_lineage != ''
    C['fresh_camera_validation_eligible'] = ~C.links_camera_exposed_units
    # protocol links through the same closure: an excluded held-out group and an excluded-protocol fit setting in one dependence component is a
    # forbidden link; dependence on a represented held-out target withholds the candidate with that target (whole-target withholding)
    pr = protocol or dict(comp_settings={}, comp_groups={}, comp_targets={}, excluded_fit_settings=set(), excluded_groups=set()); nc_set, nc_grp, nc_tgt = {}, {}, {}
    for rt, lc in zip(root, C.linked_components):
        nc_set.setdefault(rt, set()).update(*[pr['comp_settings'].get(c, set()) for c in lc] or [set()]); nc_grp.setdefault(rt, set()).update(*[pr['comp_groups'].get(c, set()) for c in lc] or [set()])
        nc_tgt[rt] = nc_tgt.get(rt, False) or any(pr['comp_targets'].get(c, False) for c in lc)
    C['protocol_excluded_conflict'] = [bool(nc_grp[rt] & pr['excluded_groups']) and bool(nc_set[rt] & pr['excluded_fit_settings']) for rt in root]
    C['represented_target_dependence'] = [bool(nc_tgt[rt]) for rt in root]
    C['protocol_groups'] = ['|'.join(sorted(nc_grp[rt]))[:2000] for rt in root]
    reasons = []
    for r in C.itertuples(index=False):
        why = []
        if r.reject_reason: why.append(r.reject_reason)
        if r.in_corpus: why.append('already_in_corpus (exact duplicate of an accepted capture)')
        if r.linked_quarantined: why.append('linked_accepted_component_quarantined')
        if r.linked_unprotected: why.append('linked_accepted_component_without_positive_protection')
        if r.component_role_set != r.block_role: why.append(f'component_role_conflict ({r.component_role_set} vs own block {r.block_role})')
        if r.contributor_state == 'unresolved': why.append('contributor_identity_unresolved')
        if r.protocol_excluded_conflict: why.append('protocol_conflict (an excluded held-out group and an excluded-protocol fit setting in one dependence component)')
        reasons.append('; '.join(why))
    C['follow_up_reasons'] = reasons; C['admission_state'] = np.where(C.follow_up_reasons == '', 'admitted_for_image_proposal', 'metadata_follow_up')
    for c in ('linked_components', 'link_keys', 'linked_roles'): C[c] = C[c].map(lambda v: '|'.join(map(str, v)))
    return C


# ------------------------------------------------------------------------------------------------------------------------ events (A1-S3)
EVENT_FIELDS = dict(apple=('build_id', 'revision', 'timestamp_ms', 'coverage_type', 'tile'), google=('provider_id', 'date', 'upload_date', 'source', 'historical'), mapillary=('sequence', 'captured_at_ms', 'creator_id', 'make', 'model', 'camera_type'),
                    panoramax=('collection', 'producer', 'captured_at', 'camera_model'), flickr=('owner', 'captured_at', 'date_granularity', 'date_unknown'), commons=('user', 'captured_at', 'uploaded'), bing=('captured_at', 'notes'))


def event_evidence(r): return json.dumps({k: r.get(k) for k in EVENT_FIELDS.get(r['provider'], ()) if not _missing(r.get(k))}, sort_keys=True, default=str)


def campaign_evidence(C, settings, captures):
    E = captures[captures.setting.isin(set(settings.setting))].groupby('setting').campaign_key.agg(lambda s: sorted(set(s))).to_dict(); rows = []
    for s in settings.itertuples(index=False):
        ex = set(E.get(int(s.setting), [])); c = C[C.plan_id == s.plan_id] if len(C) else C; ok = c[c.admission_state == 'admitted_for_image_proposal'] if len(c) else c
        new = sorted({k for k in ok.planning_proxy_label if not k.endswith('|unknown') and k not in ex}) if len(ok) else []
        rows.append(dict(plan_id=s.plan_id, setting=int(s.setting), role=s.role, block_role=s.block_role, remote=bool(s.remote), existing_planning_labels=';'.join(sorted(ex)), candidates=int(len(c)), admitted_for_image_proposal=int(len(ok)),
                         metadata_follow_up=int((c.admission_state == 'metadata_follow_up').sum()) if len(c) else 0, planning_proxy_new_labels=';'.join(new), planning_proxy_new_label_count=len(new),
                         verified_new_acquisition_events=0, campaign_independence='unknown (no source evidence verifies acquisition events; provider|date labels are a planning proxy only)', qualified_camera_route_candidates=0,
                         links_camera_exposed=int(c.links_camera_exposed_units.sum()) if len(c) else 0))
    return pd.DataFrame(rows)


def tranche(C, ev, cfg):
    t = cfg['tranche']; rows = []
    for pid in sorted(set(ev.plan_id[ev.remote])):
        c = C[(C.plan_id == pid) & (C.admission_state == 'admitted_for_image_proposal') & C.origin.isin(['a1_remote_metadata', 'a1_remote_detail'])] if len(C) else C
        for lab in sorted({x for x in c.planning_proxy_label if not x.endswith('|unknown')}):
            for r in c[c.planning_proxy_label == lab].sort_values(['dist_m', 'capture_key']).head(int(t['captures_per_event'])).itertuples(index=False):
                n_img = int(t['images_per_capture'].get(r.provider, 1)); rows.append(dict(plan_id=pid, provider=r.provider, capture_key=r.capture_key, planning_proxy_label=lab, route=r.route, new_component=r.new_component, fresh_camera_validation_eligible=bool(r.fresh_camera_validation_eligible),
                                                                          camera_exposure_lineage=r.camera_exposure_lineage, represented_target_dependence=bool(r.represented_target_dependence), images=n_img, max_bytes=n_img * int(t['max_bytes_per_image'][r.provider])))
    T = pd.DataFrame(rows, columns=['plan_id', 'provider', 'capture_key', 'planning_proxy_label', 'route', 'new_component', 'fresh_camera_validation_eligible', 'camera_exposure_lineage', 'represented_target_dependence', 'images', 'max_bytes']); cut = T.head(int(t['max_captures'])) if len(T) else T
    return dict(schema='a1-proposed-tranche-v2', status='UNQUALIFIED proposal for Codex a1 review; no image is requested before acceptance',
                captures=int(len(cut)), images=int(cut.images.sum()) if len(cut) else 0, max_bytes=int(cut.max_bytes.sum()) if len(cut) else 0, dropped_by_cap=int(len(T) - len(cut)),
                by_provider=cut.provider.value_counts().astype(int).to_dict() if len(cut) else {}, by_route=cut.route.value_counts().astype(int).to_dict() if len(cut) else {}, rows=cut.to_dict('records'), rules=t,
                selection='admitted_for_image_proposal candidates of the remote settings (transitive closure clean, own block role only), up to captures_per_event per PLANNING-PROXY label, nearest first',
                purpose='seek the missing evidence: camera-route validation of new domains and acquisition-event evidence. The proxy labels are not campaigns; verified acquisition events = 0; campaign independence unknown',
                after_admission='frozen teacher extraction (attention_pass runtime, teacher_local admission, the accepted driver) of captures admitted with recorded own orientation and exact pixel parity; no model fitting or evaluation',
                camera_qualification='no route in this tranche is camera-qualified: native success does not qualify later Apple cameras; Google / Mapillary / Panoramax recorded headings are unvalidated; their validation is a separate reviewed test')


def _normalise(C):
    for col in C.columns:
        v = C[col]
        if v.map(lambda x: isinstance(x, (list, dict))).any(): C[col] = v.map(lambda x: json.dumps(x, sort_keys=True, default=str) if isinstance(x, (list, dict)) else x); v = C[col]
        if v.dtype == object:
            kinds = {type(x) for x in v if not _missing(x)}
            if len(kinds) > 1: C[col] = v.map(lambda x: None if _missing(x) else str(x))
    return C


def protocol_memberships(CL, captures, prot):
    """Accepted components -> m6 settings / groups / represented held-out targets (from the authenticated protocols)."""
    tg = set(prot['represented']['held_out_target_captures'])
    return dict(comp_settings=CL.groupby('component').setting.agg(lambda s: set(s.dropna())).to_dict(), comp_groups=CL.groupby('component').group.agg(lambda s: set(s.dropna())).to_dict(),
                comp_targets=CL.assign(t=CL.capture.isin(tg)).groupby('component').t.any().to_dict(), excluded_fit_settings={f'set:{x}' for x in prot['excluded_settings']['fit_settings']},
                excluded_groups={f'grp:{x}' for x in prot['excluded_settings']['held_out_groups']})


def verify_source_records(sd, cfg):
    """Every source record a completed screen references must authenticate in the raw store (missing / corrupt refuses)."""
    st = RR.Store(cfg['raw_store_root']); O = pd.read_parquet(Path(sd) / OUTPUTS['observations'], columns=['source_record_sha256'])
    for d in O.source_record_sha256.dropna().unique(): st.get(d)


def source_record_report(O, states, manifest):
    """Per request: attempt, body digest and the state of every admitted record's source; per provider: counts and what an a1 projection omitted."""
    keys = []
    for (prov, key), e in sorted(manifest.items()):
        st = states[(prov, key)]; o = O[O.request_key == f'{prov}:{key}'] if len(O) else O
        keys.append(dict(provider=prov, key=key, state=st[0], attempts=st[1], executed_by=st[2], completion=st[3], admitted_records=int(o.capture_key.nunique()) if len(o) else 0,
                         source_record_states=o.drop_duplicates('capture_key').source_record_state.value_counts().astype(int).to_dict() if len(o) else {}))
    by = {}
    for k in keys:
        b = by.setdefault(k['provider'], dict(requests=0, admitted_records=0, states={}))
        b['requests'] += 1; b['admitted_records'] += k['admitted_records']
        for s_, n in k['source_record_states'].items(): b['states'][s_] = b['states'].get(s_, 0) + n
    for prov, b in by.items(): b['a1_projection_omitted'] = A1_OMITTED.get('google_tile' if prov == 'google' else prov) if prov != 'google' else dict(tile=A1_OMITTED['google_tile'], detail=A1_OMITTED['google_pano'])
    return dict(schema='a2-source-records-v1', statement='a1 completions retain only the response body sha256 and an interpreted projection for Google, Mapillary and Flickr: their original source objects are UNAVAILABLE (never reconstructed or relabelled); Apple a1 slices are retained in the ledger and copied into the store with linkage to their completion; every a2 request persists its admitted source records before completion',
                by_provider=by, requests=keys)


def build(L, results, states, manifest, paths, cfg, settings, remote, pos, closure, exposure, sd, gate, store=None, executed_deps=None):
    views = pd.read_parquet(paths['m6_views'], columns=['provider', 'provider_id', 'source_capture_group']); captures = pd.read_parquet(paths['m6_captures'], columns=['capture', 'provider', 'setting', 'campaign_key', 'e', 'n'])
    CL = pd.read_parquet(paths['m6_closure'], columns=['capture', 'component', 'component_roles', 'quarantined', 'positive_protection', 'raw_sequence_group', 'contributor_block', 'setting', 'group']).merge(captures[['capture', 'e', 'n']], on='capture', how='left')
    if CL[['e', 'n']].isna().any().any(): raise RuntimeError('accepted closure captures without positions: refused')
    keep = legacy_admitted(paths['old_ledger'], settings, pos, cfg['envelope_m']); F = legacy_payload(paths['old_ledger'], keep)
    O = observation_rows(results, keep, F, pos, states, store, executed_deps)
    O = _normalise(O.sort_values(['plan_id', 'provider', 'capture_key', 'origin', 'request_key']).reset_index(drop=True)) if len(O) else O
    C = reconcile(O)
    if len(C):
        ss = O.groupby(['plan_id', 'provider', 'capture_key']).source_record_state.agg(lambda v: ';'.join(sorted(set(v)))).to_dict()
        C['source_record_states'] = [ss[(a, b, c)] for a, b, c in zip(C.plan_id, C.provider, C.capture_key)]
        Sx = settings.set_index('plan_id'); corpus = {p: set(g.provider_id.astype(str)) for p, g in views.groupby('provider')}
        C['dist_m'] = [float(math.hypot(e - Sx.loc[p, 'e'], n - Sx.loc[p, 'n'])) for p, e, n in zip(C.plan_id, C.e, C.n)]
        C['setting'] = [int(Sx.loc[p, 'setting']) for p in C.plan_id]; C['setting_role'] = [Sx.loc[p, 'role'] for p in C.plan_id]; C['setting_block_role'] = [Sx.loc[p, 'block_role'] for p in C.plan_id]
        C['in_corpus'] = [str(pid) in corpus.get(p, set()) for p, pid in zip(C.provider, C.provider_id)]
        recs = C.to_dict('records'); C['route'], C['reject_reason'] = zip(*[route(r) for r in recs])
        C['planning_proxy_label'] = [f'{r["provider"]}|{_day(r)}' if _day(r) else f'{r["provider"]}|unknown' for r in recs]
        C['event_evidence'] = [event_evidence(r) for r in recs]; C['acquisition_event_verified'] = False
        C = admission(C, CL, views, float(cfg['dependence_link_m']), exposure, closure, protocol_memberships(CL, captures, CO.load_json(paths['m6_protocols'])))
        C = _normalise(C.sort_values(['plan_id', 'provider', 'origin', 'capture_key']).reset_index(drop=True))
    settings = settings.assign(remote=settings.plan_id.isin(set(remote.plan_id)))
    ev = campaign_evidence(C, settings, captures); tr = tranche(C, ev, cfg)
    caps = {}
    for prov in SR.ORDER:
        ks = [(k, e) for (p, k), e in manifest.items() if p == prov]; rs = [results[(prov, k)] for k, _ in ks]; cnt = Counter()
        for r in rs:
            for a, b in ((r or {}).get('counts') or {}).items(): cnt[a] += b
        kept = C[(C.provider == prov) & C.origin.isin(['a1_remote_metadata', 'a1_remote_detail'])] if len(C) else C
        caps[prov] = dict(info=P.PROVIDER_INFO[prov], unproductive_stop={n: g for (p, n), g in gate.items() if p == prov}, keys=len(ks), states=dict(Counter(states[(prov, k)][0] for k, _ in ks)), attempts=int(sum(states[(prov, k)][1] for k, _ in ks)),
                          counts=dict(cnt), candidates=int(len(kept)), admitted_for_image_proposal=int((kept.admission_state == 'admitted_for_image_proposal').sum()) if len(kept) else 0,
                          fields_present={c: int(kept[c].notna().sum()) for c in kept.columns if len(kept) and kept[c].notna().any()} if len(kept) else {}, more_pages=[k for (k, _), r in zip(ks, rs) if (r or {}).get('more_pages')], capability=[r for r in rs if r and 'capability' in r])
    caps['bing'] = dict(info=P.PROVIDER_INFO['bing'], keys=0, statement='existing 2026-09-30 metadata only; no request, no redownload (outside the first pilot)')
    man = dict(schema='a1-request-manifest-v2', entries=[dict(P.request_identity(p, k, e, None), state=states[(p, k)][0], attempts=states[(p, k)][1], executed_by=states[(p, k)][2], plan_id=e.get('plan_id'), tile=e.get('tile'), pano=e.get('pano')) for (p, k), e in sorted(manifest.items())])
    adm = C.admission_state.value_counts().astype(int).to_dict() if len(C) else {}
    prot = dict(schema='a1-protection-role-extension-v2', rule='a new capture inherits the role of its OWN positive 500 m block (append-only, never the setting role); legacy rows are materialised only with candidate status and only (source, id, position) until own block and envelope admit them; admission for the image proposal is transitive over the authenticated accepted m6 closure (components, quarantine, positive protection, Mapillary sequence groups, Mapillary creator and Flickr owner blocks, exact duplicates, setting membership within the m6 setting pair distance) and candidate-candidate links; unresolved contributor identity, quarantine, missing protection or a mixed-role component leaves the candidate as metadata follow-up; no old role or contributor block is changed',
                candidates=int(len(C)), admission=adm, follow_up_reasons=dict(Counter(x for s in (C.follow_up_reasons if len(C) else []) for x in s.split('; ') if x)), by_role_extension=C.block_role.value_counts().astype(int).to_dict() if len(C) else {},
                observation_conflicts=int((C.observation_conflicts != '').sum()) if len(C) else 0, in_corpus=int(C.in_corpus.sum()) if len(C) else 0, links_camera_exposed=int(C.links_camera_exposed_units.sum()) if len(C) else 0,
                exposure_consequence='camera-test exposure propagates through the same closure as admission (duplicate, setting, sequence and contributor links, the panel radius, and new components): such candidates carry their exposure lineage and fresh_camera_validation_eligible = false, so they can never be claimed as fresh camera validation (the inspected development / holdout consequences of those entries apply); exposure alone does not bar acquisition, development or non-camera uses',
                protocol='excluded-setting rule: an excluded held-out group and an excluded-protocol fit setting in one dependence component is refused; represented whole-target withholding: dependence on a represented held-out target withholds the candidate with that target (recorded); represented fit / evaluation setting sharing is intended; no same-role or same-block imagery gate beyond the closure (the planning setting association is not a protocol allocation)',
                protocol_conflicts=int(C.protocol_excluded_conflict.sum()) if len(C) else 0, represented_target_dependence=int(C.represented_target_dependence.sum()) if len(C) else 0,
                legacy_read_boundary=dict(rows_materialised='candidate-status rows only: (source, source_id, position) for the block / envelope check; payload columns only for the admitted pairs', admitted_pairs=int(len(keep.drop_duplicates(['source', 'source_id']))) if len(keep) else 0, payload_rows=int(len(F))),
                positive_blocks=len(pos), dependence_amendment='none proposed: no source evidence establishes acquisition events beyond the accepted blocks; provider|date labels stay a planning proxy and no contributor block is split',
                campaign='verified acquisition events: 0; campaign independence: unknown for every candidate (planning proxy only)')
    res = dict(ledger=L.summary(), statement='attempts, received and decoded bytes and active retrieval seconds of the authorization ledger at this build')
    CO.save_json(sd / OUTPUTS['request_manifest'], man); CO.save_json(sd / OUTPUTS['capabilities'], caps); CO.save_parquet(O, sd / OUTPUTS['observations']); CO.save_parquet(C, sd / OUTPUTS['candidates'])
    CO.save_parquet(ev, sd / OUTPUTS['campaign_evidence']); CO.save_json(sd / OUTPUTS['protection'], prot); CO.save_json(sd / OUTPUTS['tranche'], tr); CO.save_json(sd / OUTPUTS['resources'], res)
    CO.save_json(sd / OUTPUTS['source_records'], source_record_report(O, states, manifest))
    return dict(observations=int(len(O)), candidates=int(len(C)), admission=adm, remote_settings_with_planning_proxy_labels=int((ev.planning_proxy_new_label_count[ev.remote] > 0).sum()), verified_new_acquisition_events=0,
                tranche=dict(captures=tr['captures'], images=tr['images'], max_bytes=tr['max_bytes']), ledger=res['ledger']['total'])


# ------------------------------------------------------------------------------------------------------------------------ run
def run(recipe, rsha, out, log=print, http=None, sleep=time.sleep, clock=time.time, secrets=None, registry=None):
    sd = Path(out) / STAGE; sd.mkdir(parents=True, exist_ok=True); t0 = time.time(); CO.import_closure(CODE, PACKAGES)
    paths, ident = authenticate(recipe); cfg = recipe['provider_screen']; mods = P.pinned(cfg['streetlevel_pins']); allowed = SR.executed_identities(cfg)
    H = EX.open_history(recipe['exposure_history']); exposure = dict(units=set(), by_component={})
    for e in H.entries():
        for u in e['units']:
            if u.startswith('component:'): exposure['units'].add(u); exposure['by_component'].setdefault(u.split(':', 2)[2], set()).add(e['name'])
    H.__exit__()
    L = SB.ledger_for(recipe, registry)   # binding + registered prefix BEFORE any completed reuse
    try:
        deps = SR.request_deps(cfg); inputs = dict(identities=ident, request_deps=deps, executed_identities=sorted(allowed), builder=CO.code_hashes(CODE), ledger_binding=SB.binding(recipe))
        rp = sd / f'{STAGE}.json'
        if rp.exists():
            SB.verify_receipt_ledger(CO.load_json(rp)['receipt'], L); rec = S.complete(sd, rsha, inputs, log)
            if rec is not None: verify_source_records(sd, cfg); return rec   # A2-P1: referenced source records, not only the receipt
        settings = pd.read_parquet(paths['plan_settings']); remote = pd.read_parquet(paths['plan_remote_subset'])
        V = pd.read_parquet(paths['m6_views'], columns=['split', 'block']); g = V.groupby('block').split.agg(lambda s: sorted(set(s))); pos = {b: r[0] for b, r in g.items() if len(r) == 1 and r[0] in ('train', 'val')}
        C6 = pd.read_parquet(paths['m6_captures'], columns=['capture', 'm6_component', 'e', 'n']); closure = EX.Closure(C6.capture, C6.m6_component, C6.e, C6.n, float(cfg['link_radius_m']), CO.M6_MANIFEST[:12])
        env = P.Envelopes(remote, pos, float(cfg['envelope_m'])); M1 = P.phase1(remote, cfg, mods)
        cache = {}
        def sec(provider):
            if secrets is not None: return secrets
            if provider in ('mapillary', 'flickr') and provider not in cache: cache[provider] = MM.token(CO.SOURCE_ROOT) if provider == 'mapillary' else _flickr_key(cfg)
            return cache
        store = RR.Store(cfg['raw_store_root'])
        ctx = dict(network=bool(cfg['network']), cfg=cfg, mods=mods, http=http or TR.get, sleep=sleep, clock=clock, log=log, secrets=sec, allowed_deps=allowed or None, store=store)
        states, gate = {}, {}
        with TR.guard():
            ctx['allowed'] = P.allowlist(M1); SR.phase(L, M1, deps, env, mods, ctx, gate, 'phase1')
            R1 = SR.ledger_results(L, M1, deps, states, gate, allowed or None)
            M2 = P.phase2([R1[k] for k in R1 if k[0] == 'google' and M1[k]['kind'] == 'tile'], cfg, mods); ctx['allowed'] = P.allowlist({**M1, **M2})
            SR.phase(L, M2, deps, env, mods, ctx, gate, 'phase2')
        manifest = {**M1, **M2}; results = SR.ledger_results(L, manifest, deps, states, gate, allowed or None)
        summary = build(L, results, states, manifest, paths, cfg, settings, remote, pos, closure, exposure, sd, gate, store, sorted(allowed)[0] if allowed else None)
        verify_source_records(sd, cfg)
        rec = S.write(sd, rsha, inputs, dict(results=summary, ledger=dict(path=str(L.path), **L.state()), seconds=round(time.time() - t0, 1)), log)
        rec['receipt']['ledger'] = dict(path=str(L.path), **L.state()); CO.save_json(rp, rec); log(json.dumps(summary, default=str)[:2500]); return rec
    finally: L.close()


def _flickr_key(cfg):
    import re
    txt = Path(cfg['flickr_secret_file']).read_text(); m = re.search(r'(?i)\b(?:api[_ ]?key|key)\b\s*[:=]\s*([0-9a-f]{32})', txt) or re.search(r'\b([0-9a-f]{32})\b', txt)
    if not m: raise RuntimeError('no Flickr api_key is configured: provider stopped (dependency)')
    return m.group(1)
