"""Stage `prep_a34` (a34; Codex a33 review, completion_route.md, Justin 2026-10-29: "just finish the assignment"). Metadata and existing
records only: no pixel, no image decode, no request, no GPU, no fitting, no evaluation, no registration.

One coherent answer to five questions:
  1. supply: the complete independent-encounter candidate supply in the accepted inventories (m6). For each protocol and role it gives settings,
     captures, campaign proxies, dates, ordered and unordered pairs, the relationship classes of the design brief, proxy versus verified events,
     conservative uncertainty components and teacher-feature availability, with rejection waterfalls by cause (scientific, protection, camera,
     geometry, implementation). Old counts are reported beside the corrected-purpose counts; no candidate row is called qualified;
  2. routing: principal routing in a purpose-specific version (principal_route_v2) next to the old union rule, with the routing_repro
     counterexample as a regression check. The ACTUAL consumer admission (encounter_field.arms.items_from_pairs / admit, on the recorded view
     metadata) is run for every routed pair. An explicit qualified-front arm is evaluated in metadata only. The exact remaining blockers are
     listed;
  3. events: the 204 non-quarantined Mapillary records audited for source-supported event segments (event_evidence). Boundary, completeness and
     device uncertainty, creator components and source pins are kept; segments are joined to protocol / camera / pair support. The missing
     event fields are listed for every other source route;
  4. sizing: evaluation sensitivity and precision over independent settings and campaigns for a stated range of assumptions (sizing), with
     capture demand from the actual eligibility / yield evidence. Training-data sufficiency is NOT claimed (no learning curve);
  5. strictness: the a33 camera-calibration match waterfall and threshold sensitivity, kept apart from principal encounter qualification and from
     the design's corresponding / non-overlapping strata.
Every input is authenticated (m6 manifest digest; accepted generation records; pinned files) before it is read."""
import copy, json, math
from pathlib import Path
import numpy as np, pandas as pd
from . import common as CO, native_te as NT, qual_scope_v3 as Q3, principal_route_v2 as PR2, event_evidence as EV, sizing as SZ, dev_allocation_v2 as DA, exposure as EX, t1b_front as TB

STAGE = 'prep_a34'
OUTPUTS = dict(record='prep_a34_summary.json', supply='supply.json', waterfall='waterfall.parquet', incidence='setting_incidence.parquet', pairs='pair_census.parquet', routing='routing.json', route_pairs='route_pairs.parquet',
               admission='consumer_admission.json', items='consumer_items.parquet', front_arm='front_arm.json', events='mapillary_events.json', segments='mapillary_segments.parquet', event_records='mapillary_event_records.parquet', routes='source_routes.json',
               sizing='sizing.json', strictness='strictness.json')
CODE = {f'acquisition/{n}': CO.HERE / n for n in ('__init__.py', 'common.py', 'native_te.py', 'exposure.py', 'qual_scope.py', 'qual_scope_v3.py', 'rotation.py', 'principal_route_v2.py', 'event_evidence.py', 'sizing.py', 'dev_allocation.py', 'dev_allocation_v2.py', 't1b_front.py', 'prep_a34.py')}
CODE.update({f'encounter_field/{n}': CO.LANE / 'encounter_field' / n for n in ('__init__.py', 'arms.py', 'common.py')})
CODE.update({f'metadata_intake/{n}': CO.LANE / 'metadata_intake' / n for n in ('__init__.py', 'common.py')})
CODE.update({f'encounter_data/{n}': CO.LANE / 'encounter_data' / n for n in ('__init__.py', 'camera.py', 'common.py', 'effective.py')})
PACKAGES = ('acquisition', 'metadata_intake', 'encounter_field', 'encounter_data')
S = CO.Stage(STAGE, OUTPUTS, CODE, PACKAGES)
V_COLS = ['observation_id', 'capture', 'provider', 'resolve', 'face', 'heading_rad', 'pitch_rad', 'roll_rad', 'fov_deg_recorded', 'crop_version', 'captured_at', 'apple_sidecar_source', 'ledger_fov_source', 'ledger_stored_hfov_deg', 'image_type', 'source']


# ------------------------------------------------------------------------------------------------------------------------ inputs
def authenticate(recipe):
    pr = recipe['prep34']; paths, ident = {}, {}
    p, i = CO.authenticate_m6(recipe['m6']['consume']); paths.update({f'm6.{k}': v for k, v in p.items()}); ident['m6'] = dict(manifest=CO.M6_MANIFEST, consumed=i)
    for k, pin in pr['records'].items():
        pp, ii = NT.accepted_record(pin, k); paths.update({f'{k}.{o}': v for o, v in pp.items()}); ident[k] = ii
    for k, path in CO.authenticate_files(pr['files']).items(): paths[k] = path; ident[k] = pr['files'][k]['sha256']
    return paths, ident


def history_state(cfg):
    H = EX.History(cfg['root'], cfg['anchors']); H.__enter__()
    try:
        H.load()
        if H.state() != cfg['expected']: raise RuntimeError(f'exposure history is not at its pinned state ({H.state()}): refused (re-plan)')
        return [dict(e) for e in H.entries()], H.state()
    finally: H.__exit__()


def allocations(cfg):
    st, s, ents = DA.peek(cfg)
    if st != 'present' or s != cfg['expected']: raise RuntimeError(f'the role allocation register is {st} at {s}, not at its pin: refused')
    return ents, s


# ------------------------------------------------------------------------------------------------------------------------ helpers
def provider_class(ctx_p, tgt_p, gap_days, same_day_threshold):
    """The design brief's capture relationships (proxy dates)."""
    if ctx_p == tgt_p: return 'same_provider_different_dates'
    if gap_days == gap_days and abs(gap_days) <= same_day_threshold: return 'different_providers_similar_dates'
    return 'different_providers_and_dates'


def unordered_id(a, b): return CO.digest(sorted([str(a), str(b)]))


class MetaCache:
    """The consumer's capture record from the recorded view metadata (views ordered by provider_view, as encounter_field.features.capture_record),
    so the ACTUAL consumer item / admission code runs without feature reads. S carries only the view count."""
    def __init__(self, V, keep=None):
        self.r = {}
        for c, g in V.sort_values(['source_capture_group', 'provider_view']).groupby('source_capture_group', sort=False):
            if keep is not None: g = g[g.observation_id.isin(keep)]
            if not len(g): continue
            self.r[c] = dict(S=np.ones((len(g), 1), bool), observation_id=np.array(g.observation_id.astype(str)), heading=np.asarray(g.heading_rad.astype(float)), hfov=np.asarray(g.hfov_deg.astype(float)), heading_source=np.array(g.heading_source.astype(str)))
    def read(self, c): return self.r[c]
    def has(self, c): return c in self.r


def count_frame(df, by):
    return {str(k): int(v) for k, v in df.groupby(by).size().items()} if len(df) else {}


# ------------------------------------------------------------------------------------------------------------------------ 1 + 2: supply, routing, admission
def census(paths, recipe, entries, ents, log):
    pr = recipe['prep34']; par = pr['params']
    C = pd.read_parquet(paths['m6.captures']); V = pd.read_parquet(paths['m6.views'], columns=['observation_id', 'provider', 'source_capture_group', 'provider_view', 'heading_rad', 'hfov_deg', 'heading_source', 'bundle_row', 'split', 'face_deg'])
    O = pd.read_parquet(paths['m6.ordered_pairs']); prot = CO.load_json(paths['m6.protocols']); pf6 = CO.load_json(paths['m6.preflight']); P = pd.read_parquet(paths['m6.pairs'], columns=['exclusion', 'independent', 'dist_m', 'providers'])
    forbidden = CO.load_json(paths['forbidden_sets']); off = int(par['r4_offset'])
    cap = C.set_index('capture'); ccamp = cap.campaign_key.to_dict(); cprov = cap.provider.to_dict()
    # ---------------------------------------------------------------- the universe, old counts (accepted inventories)
    univ = dict(captures=int(len(C)), captures_by_provider=C.provider.value_counts().astype(int).to_dict(), settings_all=int(C.setting.nunique()), proximity_pairs=int(len(P)), exclusion={(k or 'independent'): int(v) for k, v in P.exclusion.value_counts().items()},
                independent_pairs=int(P.independent.sum()), independent_within_setting_radius=int((P.independent & (P.dist_m <= par['setting_radius_m'])).sum()), ordered_pairs=int(len(O)), unordered_pairs=int(len(O) // 2), settings_with_pairs=int(O.setting.nunique()),
                quarantined_captures=int(C.m6_quarantined.sum()), verified_campaign_captures=int(C.campaign_identity_verified.astype(bool).sum()), campaign_evidence=C.campaign_evidence.value_counts().astype(int).to_dict(), date_precision=C.date_precision.value_counts().astype(int).to_dict(),
                qualification=O.qualification.value_counts().astype(int).to_dict(), m6_removed_by_quarantine=pf6['removed'], m6_principal=dict(represented=dict(fit=len(prot['represented']['principal_fit']), eval=len(prot['represented']['principal_eval'])), excluded_settings=dict(fit=len(prot['excluded_settings']['principal_fit']), eval=len(prot['excluded_settings']['principal_eval']))),
                rule='settings are the components of independent pairs within the setting radius; independence = different provider x day campaign proxies, dated, different duplicate components (m6, unchanged)')
    # ---------------------------------------------------------------- protection sets
    G14 = pd.read_parquet(paths['prep_a14.closure_groups']); g14 = dict(zip(G14.capture.astype(str), G14.group.astype(str)))
    Ov = pd.read_parquet(paths['prep_a19.g2v_order']); held_groups = set(Ov.group.astype(str).iloc[:int(par['g2v_held_cap']) + int(par['g2v_buffer'])])
    holdout = {c for c, g in g14.items() if g in held_groups}; other_role = set().union(*[set(e['captures']) for e in ents]) if ents else set(); reservation = set(G14.capture[G14.reserved_role.isin(PR2.PROTECTION_RESERVATIONS)].astype(str))
    exposed = set().union(*[set(e['captures']) for e in entries]); protect = dict(holdout=holdout, other_role=other_role, reservation=reservation)
    # ---------------------------------------------------------------- camera-lane labels (Apple; acquisition qualification; NOT a consumer source)
    caps_in = set(O.context) | set(O.target); R = pd.read_parquet(paths['m6.record_evidence'], columns=V_COLS, filters=[('provider', '==', 'apple')]); R = R[R.capture.isin(caps_in)]
    import pyarrow.dataset as ds
    led = pr['qualification']['images_ledger']; L = ds.dataset(led['path']).to_table(columns=['observation_id', 'generation', 'fov_variant', 'stored_width'], filter=ds.field('provider') == 'apple').to_pandas(); R = R.merge(L, on='observation_id', how='left')
    split = dict(zip(C.capture, C.split)); quar = set(C.capture[C.m6_quarantined.astype(bool)])
    lab = {}
    for name, roles in (('principal_v2', dict(quarantined=quar, split=split)), ('camera_lane_with_exposure_gate', dict(quarantined=quar, exposed=exposed, split=split))):
        lb, _, _ = Q3.label(R, pr['qualification']['native'], led, float(pr['qualification']['level_limit_deg']), extension=pr['qualification']['accepted_extension'], roles=roles); lab[name] = R[['observation_id', 'capture', 'face']].merge(lb, on='observation_id')
    faces = {n: d[d.label == 'level_qualified'].groupby('capture').face.apply(lambda s: set(int(x) for x in s)).to_dict() for n, d in lab.items()}
    lab_counts = {n: d.label.value_counts().astype(int).to_dict() for n, d in lab.items()}
    # ---------------------------------------------------------------- consumer admission (actual code) over every pair in any role
    from encounter_field import arms as A
    full_query = list(pf6['qualified_query_sources']); rules = dict(principal=['established_corresponding_view'], diagnostic=['*']); cache = MetaCache(V)
    role_ids = set().union(*[set(prot[p]['fit']) | set(prot[p]['eval']) for p in PR2.PROTOCOLS]); Or = O[O.pair_id.isin(role_ids)]
    items = A.admit(A.items_from_pairs(Or, cache, Or.pair_id.tolist(), full_query), 'principal', rules); I = pd.DataFrame(items)
    per_pair = I.groupby('pair_id').agg(items=('item_key', 'size'), admitted=('admitted', 'sum'), obs_ok=('observation_admissible', 'sum'), query_ok=('query_admissible', 'sum'), query_qual=('query_qualification', lambda s: '|'.join(sorted(set(s)))), relative_query=('relative_query', lambda s: '|'.join(sorted(set(s)))))
    # ---------------------------------------------------------------- per pair census
    X = O.copy(); X['unordered'] = [unordered_id(a, b) for a, b in zip(X.context, X.target)]
    X['relationship'] = [provider_class(a, b, g, float(par['similar_dates_days'])) for a, b, g in zip(X.context_provider, X.target_provider, X.date_gap_days)]
    vb = V.groupby('source_capture_group').bundle_row.agg(['min', 'max']); X['teacher_rows_both'] = X.context.isin(vb.index) & X.target.isin(vb.index)
    X['teacher_bundle'] = ['r4' if (vb.at[a, 'max'] < off and vb.at[b, 'max'] < off) else 'r4+later' for a, b in zip(X.context, X.target)]
    for n in faces: X[f'common_level_face_{n}'] = ['|'.join(str(f) for f in sorted(faces[n].get(a, set()) & faces[n].get(b, set()))) for a, b in zip(X.context, X.target)]
    X = X.merge(per_pair, left_on='pair_id', right_index=True, how='left')
    for p in PR2.PROTOCOLS:
        rm = PR2.role_map(prot, p); X[f'role_{p}'] = X.pair_id.map(rm).fillna('none')
    X['independence_evidence'] = 'proxy_only'   # 0 verified campaign identities (m6)
    rows, wf = [], []
    union_eval = PR2.old_union_classes(prot, O, dict(zip(C.capture, C.group)))
    routes = {p: PR2.route(O, prot, p, forbidden, protect, exposed) for p in PR2.PROTOCOLS}
    for p in PR2.PROTOCOLS:
        own_eval = PR2.own_protocol_classes(prot, O, p, dict(zip(C.capture, C.group))); Rt = routes[p].merge(X[['pair_id', 'unordered', 'setting', 'relationship', 'qualification', 'common_level_face_principal_v2', 'common_level_face_camera_lane_with_exposure_gate', 'admitted', 'obs_ok', 'query_ok', 'query_qual', 'teacher_rows_both', 'date_gap_precision', 'context_campaign', 'target_campaign', 'context_provider', 'target_provider']], on='pair_id')
        Rt['old_union_eval_held'] = Rt.context.isin(union_eval) | Rt.target.isin(union_eval); Rt['own_protocol_eval_held'] = Rt.context.isin(own_eval) | Rt.target.isin(own_eval)
        for role in ('fit', 'eval'):
            T = Rt[Rt.role == role]; steps = []
            def step(label, cause, mask):
                nonlocal T
                steps.append(dict(protocol=p, role=role, step=len(steps), cause=cause, rule=label, ordered_in=int(len(T)), ordered_removed=int((~mask).sum()), ordered_out=int(mask.sum()), unordered_out=int(T[mask].unordered.nunique()), settings_out=int(T[mask].setting.nunique()))); T = T[mask]
            steps.append(dict(protocol=p, role=role, step=0, cause='scientific', rule=f'accepted m6 {p} {role} role map (independent proxies, setting radius, protocol construction; post-quarantine)', ordered_in=int(len(T)), ordered_removed=0, ordered_out=int(len(T)), unordered_out=int(T.unordered.nunique()), settings_out=int(T.setting.nunique())))
            step('protected target / duplicate closure (m6 campaign review)', 'protection', ~T.forbidden_target_or_duplicate)
            step('unexposed camera-validation holdout (frozen G2-V held cap + buffer groups)', 'protection', ~T.camera_validation_holdout)
            step('allocated to another role (append-only role register)', 'protection', ~T.other_role_allocation)
            step('a14 camera reservation (t1b / p4_google_cohort)', 'protection', ~T.camera_reservation)
            if role == 'eval': step('verified acquisition-event evidence for every evaluation capture (consumer campaign gate)', 'scientific', pd.Series(False, index=T.index))
            step('camera: a common level-qualified face under the accepted camera lane (Apple 2021 T1 / T1b / accepted extension; principal labels, no exposure gate)', 'camera', T.common_level_face_principal_v2 != '')
            step('geometry: correspondence established (accepted correspondence audit)', 'geometry', T.qualification == 'established')
            step('implementation: consumer principal admission (exact corresponding view AND qualified query source)', 'implementation', T.admitted.fillna(0) > 0)
            wf.extend(steps)
            marg = {k: int(Rt[(Rt.role == role) & Rt[k]].shape[0]) for k in ('forbidden_target_or_duplicate', 'camera_validation_holdout', 'other_role_allocation', 'camera_reservation', 'camera_test_exposed', 'old_union_eval_held', 'own_protocol_eval_held')}
            Tr = Rt[Rt.role == role]
            marg.update(no_common_level_face=int((Tr.common_level_face_principal_v2 == '').sum()), no_common_level_face_with_exposure_gate=int((Tr.common_level_face_camera_lane_with_exposure_gate == '').sum()), not_established=int((Tr.qualification != 'established').sum()),
                        consumer_admitted=int((Tr.admitted.fillna(0) > 0).sum()), consumer_query_admissible=int((Tr.query_ok.fillna(0) > 0).sum()), consumer_observation_admissible=int((Tr.obs_ok.fillna(0) > 0).sum()))
            Rr = Tr[Tr.routed]; cam = Rr.common_level_face_principal_v2 != ''; est = Rr.qualification == 'established'; Cr = Rr[cam]
            xtab = dict(camera_ready_and_established=int((cam & est).sum()), camera_ready_not_established=int((cam & ~est).sum()), established_not_camera_ready=int((~cam & est).sum()), neither=int((~cam & ~est).sum()))
            cready = dict(ordered=int(len(Cr)), unordered=int(Cr.unordered.nunique()), settings=int(Cr.setting.nunique()), captures=int(len(set(Cr.context) | set(Cr.target))), campaign_proxies=int(len(set(Cr.context_campaign) | set(Cr.target_campaign))), relationship=Cr.drop_duplicates('unordered').relationship.value_counts().astype(int).to_dict(),
                          qualification=Cr.qualification.value_counts().astype(int).to_dict(), faces=Cr.common_level_face_principal_v2.value_counts().astype(int).to_dict())
            rows.append(dict(protocol=p, role=role, routed_camera_x_geometry=xtab, routed_camera_ready=cready, ordered=int(len(Tr)), unordered=int(Tr.unordered.nunique()), settings=int(Tr.setting.nunique()), captures=int(len(set(Tr.context) | set(Tr.target))), captures_by_provider=pd.Series(list(set(Tr.context) | set(Tr.target))).map(cprov).value_counts().astype(int).to_dict(),
                             campaign_proxies=int(len(set(Tr.context_campaign) | set(Tr.target_campaign))), dates=int(len({c.split('|', 1)[-1] for c in set(Tr.context_campaign) | set(Tr.target_campaign)})), relationship=Tr.relationship.value_counts().astype(int).to_dict(),
                             relationship_unordered=Tr.drop_duplicates('unordered').relationship.value_counts().astype(int).to_dict(), date_gap_precision=Tr.date_gap_precision.value_counts().astype(int).to_dict(), qualification=Tr.qualification.value_counts().astype(int).to_dict(),
                             conservative_components=int(len(set(C.set_index('capture').loc[list(set(Tr.context) | set(Tr.target)), 'm6_component']))) if len(Tr) else 0, conservative_groups=int(len(set(C.set_index('capture').loc[list(set(Tr.context) | set(Tr.target)), 'group']))) if len(Tr) else 0,
                             teacher_rows_both_endpoints=int(Tr.teacher_rows_both.sum()), marginal_causes=marg, verified_events=0, routed_v2=int(Tr.routed.sum()), routed_v2_unordered=int(Tr[Tr.routed].unordered.nunique()), routed_v2_settings=int(Tr[Tr.routed].setting.nunique())))
        routes[p] = Rt
    W = pd.DataFrame(wf)
    # ---------------------------------------------------------------- setting incidence (setting x proxy event x source x protocol)
    Xr = X[(X.role_represented != 'none') | (X.role_excluded_settings != 'none')]
    inc = []
    for s, g in X.groupby('setting'):
        caps_ = set(g.context) | set(g.target); camps = {ccamp[c] for c in caps_}; provs = {cprov[c] for c in caps_}
        inc.append(dict(setting=int(s), captures=len(caps_), campaign_proxies=len(camps), providers='|'.join(sorted(provs)), unordered_pairs=int(g.unordered.nunique()), same_provider_different_dates=int((g.relationship == 'same_provider_different_dates').sum() // 2), different_providers_similar_dates=int((g.relationship == 'different_providers_similar_dates').sum() // 2),
                        different_providers_and_dates=int((g.relationship == 'different_providers_and_dates').sum() // 2), represented_fit=int((g.role_represented == 'fit').sum()), represented_eval=int((g.role_represented == 'eval').sum()), excluded_fit=int((g.role_excluded_settings == 'fit').sum()), excluded_eval=int((g.role_excluded_settings == 'eval').sum()),
                        common_level_face_pairs=int((g.common_level_face_principal_v2 != '').sum()), established=int((g.qualification == 'established').sum()), checked=int((g.qualification != 'not_checked').sum())))
    INC = pd.DataFrame(inc)
    inc_sum = dict(settings=int(len(INC)), by_campaign_proxies={str(k): int(v) for k, v in INC.campaign_proxies.clip(upper=6).value_counts().sort_index().items()}, with_three_or_more_proxies=int((INC.campaign_proxies >= 3).sum()),
                   with_cross_provider_pair=int(((INC.different_providers_similar_dates + INC.different_providers_and_dates) > 0).sum()), with_same_provider_repeat=int((INC.same_provider_different_dates > 0).sum()),
                   with_all_three_relationships=int(((INC.same_provider_different_dates > 0) & (INC.different_providers_similar_dates > 0) & (INC.different_providers_and_dates > 0)).sum()), with_common_level_face_pair=int((INC.common_level_face_pairs > 0).sum()), with_established_pair=int((INC.established > 0).sum()), with_any_checked_pair=int((INC.checked > 0).sum()))
    supply = dict(schema='a34-supply-v1', universe=univ, per_protocol_role=rows, incidence=inc_sum, teacher=dict(views=int(len(V)), views_with_teacher_rows=int(V.bundle_row.notna().sum()), r4_rows=int((V.bundle_row < off).sum()), later_rows=int((V.bundle_row >= off).sum()), statement='every m6 view has a frozen-teacher feature row (r4 bundle or the later Apple bundle); teacher availability is not the blocker'),
                  labels=lab_counts, unit_statement='settings and campaign proxies are the candidate independent units; ordered pairs, unordered pairs, views and crops are NOT independent observations; no row here is qualified')
    return dict(C=C, V=V, O=O, X=X, prot=prot, pf6=pf6, routes=routes, W=W, INC=INC, supply=supply, I=I, faces=faces, lab=lab, protect=protect, exposed=exposed, union_eval=union_eval, cache=cache, full_query=full_query, rules=rules, forbidden=forbidden, R=R)


def routing(cx, paths, recipe):
    """Old vs corrected-purpose routing, the routing_repro regression, consumer admission and the front arm (metadata only)."""
    from encounter_field import arms as A
    prot, O, routes, C = cx['prot'], cx['O'], cx['routes'], cx['C']; rp = CO.load_json(paths['routing_repro'])
    P18 = pd.read_parquet(paths['prep_a18.p3_pairs']); inv18 = CO.load_json(paths['prep_a18.p3_inventory'])
    old = dict(a18_p3=dict(candidates=int(len(P18)), label_ready_actual=int((P18.common_faces_actual != '').sum()), label_ready_pending=int((P18.common_faces_pending != '').sum()), eligible_actual=int(P18.eligible_actual.sum()), eligible_pending=int(P18.eligible_pending.sum()),
                               blocked_pending_by={k: int(((P18.common_faces_pending != '') & P18[f'group_{k}']).sum()) for k in ('exposed', 'eval_held', 'quarantined')}, recorded=inv18.get('label_ready_but_blocked_by')),
               m6_principal=cx['supply']['universe']['m6_principal'], rule='a14 / a18: eval_held = union of BOTH protocols\' evaluation memberships; eligible = label-ready AND both endpoints in one whole a14 closure group free of exposure / eval_held / quarantine / non train-val units')
    # the routing_repro counterexample: excluded solely by the union
    want = {(d['context'], d['target']) for d in rp['pairs']}; Pr = P18[P18.common_faces_pending.ne('') & ~P18.group_exposed & ~P18.group_quarantined]; rp_ids = set(Pr.pair_id)
    union_only = {p: PR2.union_only_exclusions(routes[p], cx['union_eval'], PR2.own_protocol_classes(prot, O, p, dict(zip(C.capture, C.group)))) for p in PR2.PROTOCOLS}
    rp_check = dict(ordered=len(rp_ids), unordered=int(len({unordered_id(a, b) for a, b in zip(Pr.context, Pr.target)})), settings=sorted(int(x) for x in Pr.setting.unique()), all_group_eval_held=bool(Pr.group_eval_held.all()),
                    in_represented_fit=bool(rp_ids <= set(prot['represented']['fit'])), in_excluded_settings_eval=bool(rp_ids <= set(prot['excluded_settings']['eval'])), matches_review_pairs=bool({tuple(sorted(x)) for x in want} == {tuple(sorted(x)) for x in zip(Pr.context, Pr.target)}),
                    v2_represented_fit_routed=int(routes['represented'][routes['represented'].pair_id.isin(rp_ids)].routed.sum()), excluded_solely_by_union=int(union_only['represented'].pair_id.isin(rp_ids).sum()),
                    v2_excluded_settings_role=routes['excluded_settings'][routes['excluded_settings'].pair_id.isin(rp_ids)].role.value_counts().astype(int).to_dict(),
                    represented_held_target_or_duplicate_overlap=int(len((set(Pr.context) | set(Pr.target)) & PR2.forbidden_captures(cx['forbidden'], 'represented'))),
                    role='regression counterexample only: not a training dataset, not a pixel request, not independent observations (one setting)')
    corrected = {p: dict(fit_routed=int(routes[p][(routes[p].role == 'fit') & routes[p].routed].shape[0]), eval_routed=int(routes[p][(routes[p].role == 'eval') & routes[p].routed].shape[0]), fit_excluded_solely_by_old_union=int(len(union_only[p])),
                         fit_excluded_solely_by_old_union_unordered=int(union_only[p].unordered.nunique()) if len(union_only[p]) else 0, fit_excluded_solely_by_old_union_settings=int(union_only[p].setting.nunique()) if len(union_only[p]) else 0,
                         fit_routed_but_camera_test_exposed=int(routes[p][(routes[p].role == 'fit') & routes[p].routed & routes[p].camera_test_exposed].shape[0])) for p in PR2.PROTOCOLS}
    # apple-2021 not-checked fit pairs (the old P3 population), old vs v2
    a21 = lambda s: s.astype(str).str.startswith('apple|2021')
    p3pop = {p: routes[p][(routes[p].role == 'fit') & a21(routes[p].context_campaign) & a21(routes[p].target_campaign) & (routes[p].qualification == 'not_checked')] for p in PR2.PROTOCOLS}
    p3cmp = {p: dict(candidates=int(len(t)), routed_v2=int(t.routed.sum()), routed_with_common_level_face=int((t.routed & (t.common_level_face_principal_v2 != '')).sum()), routed_with_common_level_face_unordered=int(t[t.routed & (t.common_level_face_principal_v2 != '')].unordered.nunique()),
                     routed_with_common_level_face_settings=int(t[t.routed & (t.common_level_face_principal_v2 != '')].setting.nunique()), with_exposure_gate=int((t.routed & (t.common_level_face_camera_lane_with_exposure_gate != '')).sum()),
                     old_union_blocked=int(t.old_union_eval_held.sum()), own_protocol_eval_held=int(t.own_protocol_eval_held.sum())) for p, t in p3pop.items()}
    # consumer admission summary (actual code), per protocol / role
    I = cx['I']; reasons = I.admission_reason.str.replace(r'recorded sources [^)]*', 'recorded sources ...', regex=True)
    PI = pd.read_parquet(paths['m6.principal_items']); key = ['pair_id', 'target_view']; mine = I.set_index(key)
    cmp_cols = ['target_observation', 'item_qualification', 'relative_query', 'query_sources', 'query_qualification', 'admitted', 'observation_admissible', 'query_admissible']; mism = []
    for r in PI.itertuples(index=False):
        k = (r.pair_id, int(r.target_view))
        if k not in mine.index: mism.append(dict(pair_id=r.pair_id, target_view=int(r.target_view), why='missing in the metadata run')); continue
        m = mine.loc[k]; bad = [c for c in cmp_cols if str(getattr(r, c)) != str(m[c])]
        if bad: mism.append(dict(pair_id=r.pair_id, target_view=int(r.target_view), fields=bad))
    shim = dict(compared=int(len(PI)), equal=int(len(PI) - len(mism)), mismatches=mism[:20], statement='the metadata-cache run of the actual consumer code reproduces every accepted m6 principal item (item and query qualification, sources, admission) field by field')
    if mism: raise RuntimeError(f'the metadata-cache consumer run differs from {len(mism)} accepted m6 principal items: refused')
    adm = dict(shim_authentication=shim, qualified_query_sources=cx['full_query'], rules=cx['rules'], items=int(len(I)), admitted=int(I.admitted.sum()), observation_admissible=int(I.observation_admissible.sum()), query_admissible=int(I.query_admissible.sum()),
               item_qualification=I.item_qualification.value_counts().astype(int).to_dict(), query_qualification=I.query_qualification.value_counts().astype(int).to_dict(), relative_query=I.relative_query.value_counts().astype(int).to_dict(), reasons=reasons.value_counts().head(12).astype(int).to_dict(),
               heading_sources=cx['V'].heading_source.value_counts().astype(int).to_dict(), views_with_a_qualified_source=int(cx['V'].heading_source.isin(cx['full_query']).sum()),
               statement='the accepted consumer (encounter_field.arms.items_from_pairs / admit) on the recorded view metadata: no feature read, no fitting. No m6 view carries the one qualified query source, so no item is query-admissible whatever the routing')
    # front arm (metadata preflight): the counterexample pairs restricted to their level-qualified fronts; refused siblings excluded; target siblings withheld
    lab = cx['lab']['principal_v2']; rp_caps = set(Pr.context) | set(Pr.target); Lr = lab[lab.capture.isin(rp_caps)]; fronts = set(Lr.observation_id[Lr.label == 'level_qualified']); refused = set(Lr.observation_id[Lr.label != 'level_qualified'])
    front_cache = MetaCache(cx['V'], keep=fronts); Ofa = O[O.pair_id.isin(rp_ids)]
    fi = A.admit(A.items_from_pairs(Ofa, front_cache, Ofa.pair_id.tolist(), cx['full_query']), 'principal', cx['rules'])
    prop_src = 'a34_proposed_camera_lane_front_t1_t1b'   # PROPOSED only: what a reviewed, versioned consumer source for camera-lane-qualified fronts would admit
    Vp = cx['V'].copy(); Vp.loc[Vp.observation_id.isin(fronts), 'heading_source'] = prop_src; pfi = A.admit(A.items_from_pairs(Ofa, MetaCache(Vp, keep=fronts), Ofa.pair_id.tolist(), cx['full_query'] + [prop_src]), 'principal', cx['rules'])
    fa = dict(pairs=dict(ordered=int(len(Ofa)), unordered=rp_check['unordered'], settings=rp_check['settings']), views=dict(level_qualified_fronts=len(fronts), refused_siblings_excluded=len(refused), labels=Lr.label.value_counts().astype(int).to_dict(), faces_of_qualified=sorted(set(int(x) for x in Lr.face[Lr.label == 'level_qualified']))),
              consumer_items_front_only=dict(items=len(fi), admitted=sum(x['admitted'] for x in fi), observation_admissible=sum(bool(x['observation_admissible']) for x in fi), query_admissible=sum(bool(x['query_admissible']) for x in fi), item_qualification=pd.Series([x['item_qualification'] for x in fi]).value_counts().astype(int).to_dict() if fi else {}),
              with_proposed_front_source=dict(source=prop_src, items=len(pfi), admitted=sum(x['admitted'] for x in pfi), observation_admissible=sum(bool(x['observation_admissible']) for x in pfi), query_admissible=sum(bool(x['query_admissible']) for x in pfi), note='a hypothetical consumer source, evaluated in metadata only; it is not registered, not accepted and admits nothing without an established correspondence'),
              target_sibling_rule='each item is one target view; the target capture never enters its own context (consumer construction); the refused siblings are excluded from every role in this arm')
    blockers = [dict(blocker='qualified relative camera query', where='consumer admission', evidence=f'{adm["views_with_a_qualified_source"]} of {len(cx["V"])} m6 views carry the qualified source {cx["full_query"]}; the camera lane qualifies Apple 2021 T1 / T1b faces, but no reviewed, versioned consumer source maps those labels into the consumer', resolution='a reviewed consumer qualified-source version for camera-lane-qualified faces (metadata; method decision)'),
                dict(blocker='established correspondence of the exact target view', where='consumer admission (principal rule)', evidence=f'{cx["supply"]["universe"]["qualification"].get("established", 0)} established of {len(O)} ordered pairs; {cx["supply"]["universe"]["qualification"].get("not_checked", 0)} were never correspondence-checked', resolution='run the accepted correspondence check on stored crops of routed, camera-ready candidate pairs (a pixel tranche; needs review)'),
                dict(blocker='verified acquisition events for evaluation captures', where='consumer campaign gate (evaluation only)', evidence='0 verified campaign identities in m6; every independence is a provider x day proxy', resolution='reviewed source event evidence (event_evidence intake) or a reviewed decision on proxy-based evaluation'),
                dict(blocker='non-overlapping-view stratum has no principal admission rule', where='consumer admission rules', evidence='principal admits only established_corresponding_view (or siblings of established pairs with a qualified query)', resolution='an explicit, versioned admission rule for the design\'s non-overlapping stratum (no correspondence; qualified query; physical setting)')]
    rout = dict(schema='a34-routing-v1', old=old, corrected_purpose=corrected, apple2021_not_checked_fit=p3cmp, routing_repro=rp_check, rule_v2=PR2.__doc__.strip().splitlines()[0], protection=dict(camera_validation_holdout_captures=len(cx['protect']['holdout']), other_role_captures=len(cx['protect']['other_role']), camera_reservation_captures=len(cx['protect']['reservation']), camera_test_exposed_captures=len(cx['exposed'])),
                blockers=blockers)
    RP = pd.concat([routes[p] for p in PR2.PROTOCOLS], ignore_index=True)
    return rout, adm, fa, RP


# ------------------------------------------------------------------------------------------------------------------------ 3: events
def events(cx, paths, recipe):
    par = recipe['prep34']['params']['events']; C, O = cx['C'], cx['X']
    Gq = pd.read_parquet(paths['mapillary_grouping']); M = pd.read_parquet(paths['mapillary_returned'], columns=['provider_id', 'response_sha256', 'values'])
    Mv = pd.DataFrame([dict(provider_id=str(r.provider_id), source_pin=str(r.response_sha256), **{k: v for k, v in json.loads(r.values).items() if k in ('captured_at', 'creator', 'make', 'model', 'sequence', 'computed_geometry', 'geometry', 'camera_type', 'computed_rotation', 'compass_angle')}) for r in M.itertuples(index=False)])
    mc = C[C.provider == 'mapillary'][['capture', 'm6_quarantined', 'split', 'setting', 'm6_component', 'group']]; Vm = cx['V'][cx['V'].provider == 'mapillary'][['observation_id', 'source_capture_group']]
    Gq = Gq.merge(mc, left_on='source_capture_group', right_on='capture', how='left')
    if Gq.capture.isna().any(): raise RuntimeError('a Mapillary grouping row has no m6 capture: refused')
    E = Gq.merge(Mv, on='provider_id', how='left', suffixes=('', '_m3'))
    if E.source_pin.isna().any(): raise RuntimeError('a Mapillary capture has no pinned returned metadata record: refused')
    geom = lambda g: (g or {}).get('coordinates') if isinstance(g, dict) else None
    E['lon'] = [(geom(a) or geom(b) or [np.nan, np.nan])[0] for a, b in zip(E.computed_geometry, E.geometry)]; E['lat'] = [(geom(a) or geom(b) or [np.nan, np.nan])[1] for a, b in zip(E.computed_geometry, E.geometry)]
    E['captured_at_ms'] = E.captured_at_m3.astype('Int64') if 'captured_at_m3' in E else E.captured_at.astype('Int64')
    for k in ('creator', 'make', 'model', 'sequence'):
        if f'{k}_m3' in E: E[k] = E[f'{k}_m3'].where(E[f'{k}_m3'].notna(), E[k])
    E['provider'] = 'mapillary'; E['creator'] = E.creator.astype(str)
    Q = E[~E.m6_quarantined.astype(bool)].copy(); Qq = E[E.m6_quarantined.astype(bool)]
    rule = dict(max_gap_s=float(par['max_gap_s']), max_step_m=float(par['max_step_m']))
    SG, XA = EV.intake(Q[['provider', 'provider_id', 'capture', 'creator', 'captured_at_ms', 'source_pin', 'make', 'model', 'sequence', 'lon', 'lat', 'camera_type']].assign(captured_at_ms=Q.captured_at_ms.astype('int64')), rule)
    comp = dict(zip(C.capture, C.m6_component)); n_eff, roots = EV.effective_groups(SG, XA, comp)
    # completeness / boundary: quarantined captures of the same creator inside or adjacent to a segment's time window (truncated by quarantine)
    trunc = []
    for s in SG.itertuples(index=False):
        t0, t1 = pd.Timestamp(s.first_utc).value // 10 ** 6, pd.Timestamp(s.last_utc).value // 10 ** 6; w = 1000 * rule['max_gap_s']; qq = Qq[(Qq.creator == s.creator) & (Qq.captured_at_ms >= t0 - w) & (Qq.captured_at_ms <= t1 + w)]
        trunc.append(dict(segment_id=s.segment_id, quarantined_same_creator_in_window=int(len(qq)), quarantined_sequences_in_window=int(qq.sequence.nunique()), whole_sequences_present=bool(not len(qq))))
    SG = SG.merge(pd.DataFrame(trunc), on='segment_id')
    og = {pid: geom(g) for pid, g in zip(E.provider_id, E.geometry)}; alt = []   # the step under the ORIGINAL (uncomputed) provider geometry, beside the computed one
    for sg, g in XA.sort_values(['segment', 'captured_at_ms']).groupby('segment'):
        pts = [og.get(pid) for pid in g.provider_id]; st_ = [EV._metres((a_[0], a_[1]), (b_[0], b_[1])) for a_, b_ in zip(pts[:-1], pts[1:]) if a_ and b_]
        alt.append(dict(segment=int(sg), max_step_m_original_geometry=round(max(st_), 3) if st_ else 0.0))
    SG = SG.merge(pd.DataFrame(alt), on='segment')
    grid = [dict(max_gap_s=g, max_step_m=st, segments=int(len(EV.segment(Q[['provider', 'provider_id', 'capture', 'creator', 'captured_at_ms', 'source_pin', 'make', 'model', 'sequence', 'lon', 'lat']].assign(captured_at_ms=Q.captured_at_ms.astype('int64')), g, st)[0]))) for g in par['grid_gap_s'] for st in par['grid_step_m']]
    bnd = EV.boundaries(XA, rule['max_gap_s'], rule['max_step_m'])
    # join to protocol / camera / pair support
    caps = set(Q.capture); J = O[O.context.isin(caps) | O.target.isin(caps)]; seg_of = dict(zip(XA.capture, XA.segment)); sid = dict(zip(SG.segment, SG.segment_id))
    join = dict(captures=len(caps), in_any_ordered_pair=int(len(caps & (set(J.context) | set(J.target)))), ordered_pairs=int(len(J)), unordered_pairs=int(J.unordered.nunique()), settings=int(J.setting.nunique()), partner_providers=pd.Series([cx['C'].set_index('capture').provider.get(t if c in caps else c) for c, t in zip(J.context, J.target)]).value_counts().astype(int).to_dict(),
                roles={p: J[f'role_{p}'].value_counts().astype(int).to_dict() for p in PR2.PROTOCOLS}, qualification=J.qualification.value_counts().astype(int).to_dict(), consumer_query=J.query_qual.fillna('none').value_counts().astype(int).to_dict(),
                camera='mapillary_recorded_compass_unvalidated: no accepted Mapillary camera convention (no qualified relative query; no level / extrinsic validation)', mapillary_mapillary_pairs_within_one_segment=int(sum(1 for c, t in zip(J.context, J.target) if c in seg_of and t in seg_of and seg_of[c] == seg_of[t])))
    dev_missing = int((Q.make.astype(str).str.lower().isin(EV.MISSING_DEVICE) | Q.model.astype(str).str.lower().isin(EV.MISSING_DEVICE)).sum())
    ev = dict(schema='a34-mapillary-events-v1', population=dict(m6_mapillary_captures=int(len(E)), sequences=int(E.sequence.nunique()), creators=int(E.creator.nunique()), days=int(pd.to_datetime(E.captured_at_ms, unit='ms').dt.date.nunique()), non_quarantined=int(len(Q)), non_quarantined_creators=Q.creator.value_counts().astype(int).to_dict()),
              rule=dict(rule, statement='a segment: one creator, time-ordered, no gap above max_gap_s, no step above max_step_m, no change between two RECORDED devices (proposed rule; reviewable)'),
              distinctions=dict(capture_count=int(len(Q)), observed_event_segments=int(len(SG)), verified_campaign_identities=0, effective_independent_groups=int(n_eff), statement='captures are not events; segments are source-supported proposals; no segment is a verified campaign; segments of one creator form one conservative group'),
              segments=SG.drop(columns=['source_pins']).to_dict('records'), sensitivity=grid, boundaries=bnd.to_dict('records'), device_missing_records=dev_missing, join=join,
              promotion='none: event_evidence.intake never sets campaign_identity_verified; a segment becomes reviewed only through a review decision naming its digest')
    # other source routes: exact missing fields
    RE = pd.read_parquet(paths['m6.record_evidence'], columns=['provider', 'capture', 'captured_at', 'mly_creator_id', 'mly_sequence_id', 'mly_captured_at', 'flickr_owner_id', 'flickr_datetaken', 'commons_attribution_label', 'discovery_creator_field', 'discovery_sequence_id', 'source_id'])
    nn = lambda s: int(s.notna().sum() - (s.astype(str).str.strip().isin(['', 'None', 'none', 'nan']) & s.notna()).sum())
    fields = {p: dict(records=int(len(g)), captured_at=nn(g.captured_at), mly_creator=nn(g.mly_creator_id), mly_sequence=nn(g.mly_sequence_id), flickr_owner=nn(g.flickr_owner_id), flickr_datetaken=nn(g.flickr_datetaken), commons_attribution=nn(g.commons_attribution_label), discovery_creator=nn(g.discovery_creator_field), discovery_sequence=nn(g.discovery_sequence_id)) for p, g in RE.groupby('provider')}
    prec = C.groupby('provider').date_precision.value_counts().unstack(fill_value=0).astype(int).to_dict('index')
    need = ['contributor / creator identity', 'capture time at second precision', 'session / run (or provider sequence) identity', 'device identity', 'a reviewed segment rule with boundary evidence']
    routes = dict(schema='a34-source-routes-v1', required_for_an_event=need, recorded_fields=fields, date_precision=prec,
                  missing={'apple': ['session / run identity (lookaround sequence_id and collection id null; no trip key in sidecars; build_id is a publication revision)', 'contributor identity', 'device identity', 'second-precision time is not a run boundary'],
                           'google': ['capture time below month precision', 'contributor / run identity', 'device identity', 'sequence identity'],
                           'mapillary': ['verified trip / campaign identity (sequences are upload units; several sequences can be one trip)', 'device identity where make / model is literally none', 'complete sequence membership where quarantine truncates a sequence'],
                           'flickr': ['session / run identity', 'device identity (EXIF camera not recorded)', 'second-precision time where datetaken is approximate'],
                           'commons': ['capture time (upload / attribution only)', 'contributor identity beyond the attribution label', 'session / run and device identity']},
                  a11=CO.load_json(paths['gap_plan.event_evidence']).get('exact_missing_fields'))
    return ev, SG, XA, routes


# ------------------------------------------------------------------------------------------------------------------------ 4: sizing
def sizing(cx, recipe, K):
    par = recipe['prep34']['params']['sizing']; u = cx['supply']['universe']['qualification']; checked = int(u.get('established', 0) + u.get('geometric_only', 0) + u.get('geometric_failed', 0))
    tab = []
    for d in par['deltas']:
        for rho in par['rhos']:
            for k in par['settings_per_campaign']: r = SZ.required_settings(d, k, rho, par['alpha'], par['power']); tab.append(dict(delta=d, rho=rho, settings_per_campaign=k, **r))
    floors = [dict(settings=n, settings_per_campaign=k, rho=rho, mde=round(SZ.mde(n, k, rho, par['alpha'], par['power']), 3), ci_halfwidth=round(SZ.halfwidth(n, k, rho), 3)) for n, k in par['evaluation_sizes'] for rho in par['rhos']]
    KU = K[K.in_setting_population]; est = int((KU.qualification == 'established').sum()); checked = int(len(KU)); yc = (est / checked) if checked else 0.0; jc = SZ.jeffreys(est, checked)   # UNORDERED pairs: a reversed pair is not a second trial
    INC = cx['INC']; rt = cx['routes']; routed_cam = pd.concat([rt[p][rt[p].routed & (rt[p].common_level_face_principal_v2 != '')] for p in PR2.PROTOCOLS]); ups = routed_cam.drop_duplicates('unordered').groupby('setting').size()
    pu = {k: float(np.mean([SZ.setting_usable_probability(y, int(n)) for n in ups.values])) if len(ups) else 0.0 for k, y in (('point', yc), ('low', jc[0]), ('high', jc[1]))}
    feasible = dict(admitted_principal_items=0, settings_with_routed_camera_ready_pairs=int(len(ups)), routed_camera_ready_unordered_pairs=int(ups.sum()), expected_settings_usable_if_all_checked={k: round(v * len(ups), 1) for k, v in pu.items()},
                    correspondence_yield=dict(unit='unordered independent pairs within the setting radius', established=est, checked=checked, point=round(yc, 5), jeffreys_95=[round(x, 5) for x in jc], ordered_pair_view=dict(established=int(u.get('established', 0)), checked=int(u.get('established', 0) + u.get('geometric_only', 0) + u.get('geometric_failed', 0)), statement='each unordered pair appears twice; not independent trials'), caveat='the checked pairs are the old audit\'s sample, not a random sample of the routed pool; the true yield in the routed pool is unknown'))
    yb = {}
    for rel, g in K[K.in_setting_population].groupby('relationship'): e_ = int((g.qualification == 'established').sum()); n_ = int(len(g)); lo, hi = SZ.jeffreys(e_, n_); yb[rel] = dict(established=e_, checked=n_, point=round(e_ / n_, 5) if n_ else None, jeffreys_95=[round(lo, 5), round(hi, 5)])
    exact = [dict(delta=d, power=pw, independent_settings_exact_t=SZ.paired_t_units(d, pw, par['alpha']), normal_approximation=math.ceil(((SZ.Z(1 - par['alpha'] / 2) + SZ.Z(pw)) / d) ** 2), power_at_20_settings=round(SZ.paired_t_power(20, d, par['alpha']), 4)) for d in par['deltas'] for pw in (0.8, 0.9)]
    demand = []
    for rel, yv in [('all_checked', dict(point=yc, jeffreys_95=list(jc)))] + list(yb.items()):
        for t in par['target_settings']:
            for m in par['new_pairs_per_setting']:
                for case, y in (('point', yv['point']), ('low', yv['jeffreys_95'][0]), ('high', yv['jeffreys_95'][1])):
                    pv = SZ.setting_usable_probability(y or 0.0, m); d_ = SZ.capture_demand(t, pv, m) if pv > 0 else dict(settings_to_acquire=None, captures=None)
                    demand.append(dict(yield_basis=rel, target_usable_settings=t, new_pairs_per_setting=m, yield_case=case, pair_yield=round(y or 0.0, 5), p_setting_usable=round(pv, 5), **d_))
    return dict(schema='a34-sizing-v1', unit='independent settings nested in acquisition campaigns; pairs, views, crops and directions are never independent units', method=SZ.__doc__.strip(), alpha=par['alpha'], power=par['power'],
                required_settings=tab, exact_t_independent_settings=exact, effect_scale='standardized paired effect (mean / SD of setting-level paired differences); the registered practical threshold is 0.02 raw band-error units and no measured SD converts it, so no row is THE required N', registered_floors=floors, registered_floors_statement='the registered 20 fit pairs / 10 descriptive settings / 20 inferential settings / 5 campaigns are executability and reporting floors; at 20 settings in 5 campaigns they detect only standardized paired effects of about 0.6-0.9 sigma_d (by rho), not a dataset sufficiency target',
                training_data='not computed: no learning curve exists and no fitted model; a sufficient training N cannot be claimed. The route is a nested-subset learning curve on the first admitted principal items',
                feasible_supply=feasible, yield_by_relationship=yb, capture_demand=demand, capture_demand_rule='one new capture per new pair at an existing setting with a qualified anchor; P(usable) = 1 - (1 - y)^m; captures = ceil(target / P) * m. Conditional on a camera-qualified acquisition route (none exists today for new captures: Apple 2021 days cannot be re-acquired; later Apple and Google faces are not camera-qualified)', shortfall=dict(current_admitted=0, statement='the current feasible principal supply is zero admitted items; the candidate supply is large (see supply), so the shortfall is qualification (camera query, correspondence, event evidence), not raw capture count'))


# ------------------------------------------------------------------------------------------------------------------------ 5: strictness
def checked_pairs(paths, recipe):
    """The correspondence-checked unordered pairs of the accepted audit, with relationship class and the recorded measurements."""
    par = recipe['prep34']['params']; P = pd.read_parquet(paths['m6.pairs'], columns=['capture_a', 'capture_b', 'provider_a', 'provider_b', 'date_gap_days', 'dist_m', 'independent', 'qualification', 'correspondence_inliers', 'correspondence_median_rel_err', 'correspondence_pose_inliers', 'correspondence_depth_points'])
    K = P[P.qualification != 'not_checked'].copy(); K['relationship'] = [provider_class(a, b, g, float(par['similar_dates_days'])) for a, b, g in zip(K.provider_a, K.provider_b, K.date_gap_days)]
    K['providers'] = ['-'.join(sorted([a, b])) for a, b in zip(K.provider_a, K.provider_b)]; K['in_setting_population'] = K.independent & (K.dist_m <= float(par['setting_radius_m'])); return K


def strictness(paths, recipe, K=None):
    par = recipe['prep34']['params']; M = pd.read_parquet(paths['g2dx2.matches']); cy = np.abs(M.cy.astype(float)) <= TB.MAX_ABS_CY
    camp = pd.read_parquet(paths['m6.captures'], columns=['capture', 'campaign_key']).set_index('capture').campaign_key; ca, cb = M.capture_a.map(camp), M.capture_b.map(camp)
    if ca.isna().any() or cb.isna().any(): raise RuntimeError('a calibration capture is missing from the m6 captures: refused')
    same = ca.values == cb.values; near = M.dist_m.astype(float).values <= float(par['setting_radius_m']); adm = (M.ok & (M.n_inl >= 40) & cy).values
    popn = dict(pairs=int(len(M)), same_campaign_proxy=int(same.sum()), within_setting_radius=int(near.sum()), different_campaign_proxy_within_setting_radius=int((~same & near).sum()), distance_m=dict(min=round(float(M.dist_m.min()), 3), median=round(float(M.dist_m.median()), 3), max=round(float(M.dist_m.max()), 3)),
                admitted=dict(n=int(adm.sum()), same_campaign_proxy=int((adm & same).sum()), within_setting_radius=int((adm & near).sum())), statement='the calibration population is almost entirely same-campaign Google pairs beyond the 5 m setting radius: none is a principal independent encounter, so its yield is not a principal yield')
    sens = {str(t): int((M.ok & (M.n_inl >= t) & cy).sum()) for t in par['strictness_inliers']}
    reasons = M.loc[~M.ok, 'reason'].astype(str).str.split(':').str[0].value_counts().astype(int).to_dict()
    raw40 = int((M.raw_n_inl >= 40).sum()) if 'raw_n_inl' in M else None
    return dict(schema='a34-strictness-v1', a33_camera_calibration=dict(candidate_pairs=int(len(M)), match_pose_ok=int(M.ok.sum()), admitted_at_40_effective_inliers_and_cy=int((M.ok & (M.n_inl >= 40) & cy).sum()), sensitivity_min_effective_inliers=sens, failure_reasons=reasons, raw_one_way_40=raw40, population=popn,
                                                purpose='camera calibration: absolute azimuth (TA) of Google faces from corresponding faces of nearby captures (distances in `population`); strict by design (false matches would corrupt the convention)'),
                principal_correspondence=dict(rule='accepted correspondence audit (place_model eval2): SIFT 1000, ratio 0.75, RANSAC 1.5 px, >= 40 inliers AND inlier share >= 0.3, then median relative depth error <= 0.15 over >= 15 points', purpose='qualifies the corresponding-view stratum of the principal experiment (shared visible surface)'),
                principal_correspondence_records={pop: dict(checked_unordered=int(len(Kp)), status=Kp.qualification.value_counts().astype(int).to_dict(), inliers_at_least={str(t): int((Kp.correspondence_inliers.fillna(0) >= t).sum()) for t in par['strictness_inliers']},
                                                      depth_ok_among_40_inliers=int(((Kp.correspondence_inliers.fillna(0) >= 40) & (Kp.correspondence_depth_points.fillna(0) >= 15) & (Kp.correspondence_median_rel_err <= 0.15)).sum()), inliers_quantiles={str(q): float(Kp.correspondence_inliers.quantile(q)) for q in (0.5, 0.9, 0.99)} if len(Kp) else {},
                                                      by_providers=Kp.groupby('providers').qualification.value_counts().unstack(fill_value=0).astype(int).to_dict('index')) for pop, Kp in (('independent_within_setting_radius', K[K.in_setting_population]), ('all_checked', K))} if K is not None else None,
                principal_correspondence_note=dict( share='inlier share and the per-pair reason are not stored; the depth gate needs >= 15 valid points', hypothesis='the corresponding views of the old audit were chosen through the recorded headings; where a heading convention failed (m6: Apple r4 relative yaw convention failed), the chosen views need not face the same surfaces, which would depress the yield independently of the matcher. Untested; testing it needs images'),
                design_strata=dict(corresponding='needs a qualified relative query and evidence of a shared visible surface (correspondence)', non_overlapping='needs a qualified relative query and physical-setting membership, NOT a correspondence; the accepted consumer has no principal admission rule for it yet'),
                separation='camera-calibration yields (2 / 482) are not principal-data yields: they measure absolute-azimuth calibration on Google pairs, mostly same-campaign and beyond the setting radius (see population), a different matcher purpose and population. Thresholds are preserved; sensitivity is reported only; no count is lowered to force a pass',
                method_correction='none applied. If the non-overlapping stratum or a camera-lane consumer source is wanted, it must be an explicit, versioned rule with independent evidence before pixels')


# ------------------------------------------------------------------------------------------------------------------------ stage
def run(recipe, rsha, out, log=print):
    CO.import_closure(CODE, PACKAGES); paths, ident = authenticate(recipe); pr = recipe['prep34']
    entries, hstate = history_state(recipe['exposure_history']); ents, astate = allocations(pr['allocation_register'])
    inputs = dict(identities=ident, history=hstate, allocation_register=astate); sd = Path(out) / STAGE
    rec = S.complete(sd, rsha, inputs, log)
    if rec is not None: return rec
    cx = census(paths, recipe, entries, ents, log); rout, adm, fa, RP = routing(cx, paths, recipe); ev, SG, XA, routes = events(cx, paths, recipe); K = checked_pairs(paths, recipe); sz = sizing(cx, recipe, K); st = strictness(paths, recipe, K)
    sd.mkdir(parents=True, exist_ok=True)
    keep = ['pair_id', 'unordered', 'context', 'target', 'setting', 'relationship', 'qualification', 'date_gap_precision', 'teacher_rows_both', 'common_level_face_principal_v2', 'common_level_face_camera_lane_with_exposure_gate', 'items', 'admitted', 'obs_ok', 'query_ok', 'query_qual', 'role_represented', 'role_excluded_settings']
    CO.save_json(sd / OUTPUTS['supply'], cx['supply']); CO.save_parquet(cx['W'], sd / OUTPUTS['waterfall']); CO.save_parquet(cx['INC'], sd / OUTPUTS['incidence']); CO.save_parquet(cx['X'][keep], sd / OUTPUTS['pairs'])
    CO.save_json(sd / OUTPUTS['routing'], rout); CO.save_parquet(RP, sd / OUTPUTS['route_pairs']); CO.save_json(sd / OUTPUTS['admission'], adm); CO.save_parquet(cx['I'].astype({c: str for c in cx['I'].columns if cx['I'][c].dtype == object}), sd / OUTPUTS['items']); CO.save_json(sd / OUTPUTS['front_arm'], fa)
    CO.save_json(sd / OUTPUTS['events'], ev); CO.save_parquet(SG.astype({'devices': str, 'sequences': str, 'source_pins': str}), sd / OUTPUTS['segments']); CO.save_parquet(XA.astype({c: str for c in ('device',) if c in XA}), sd / OUTPUTS['event_records']); CO.save_json(sd / OUTPUTS['routes'], routes)
    CO.save_json(sd / OUTPUTS['sizing'], sz); CO.save_json(sd / OUTPUTS['strictness'], st)
    summ = dict(schema='a34-summary-v1', status='metadata and existing records only: no pixel, request, GPU, fitting, evaluation or registration', ordered_pairs=cx['supply']['universe']['ordered_pairs'], settings_with_pairs=cx['supply']['universe']['settings_with_pairs'],
                consumer_admitted=adm['admitted'], routing_repro=rout['routing_repro'], mapillary=ev['distinctions'], blockers=[b['blocker'] for b in rout['blockers']], completion='NOT complete: zero admitted principal items; the actual photographs / independent encounters / features / cohorts criteria are unmet')
    CO.save_json(sd / OUTPUTS['record'], summ)
    return S.write(sd, rsha, inputs, dict(summary=dict(consumer_admitted=adm['admitted'], ordered_pairs=summ['ordered_pairs'])), log)
