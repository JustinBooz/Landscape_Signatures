"""Principal-data routing, purpose-specific version 2 (a34; Codex a33 review, completion_route.md). Pure functions; no I/O.

The defect in the a14 / a18 P3 route: principal encounter eligibility was derived from the fresh camera-calibration allocation rules.
  * `eval_held` was the UNION of both protocols' evaluation memberships, applied as a blanket fit prohibition. A pair fitted in `represented`
    was refused because its captures are evaluation captures of the OTHER protocol (`excluded_settings`), although the two protocols are
    separate experimental designs with separate role maps;
  * `allocatable_fit` required a whole a14 closure group free of exposure / evaluation / quarantine units. That is the freshness rule of a
    camera-test tranche, not a property of an independently recorded encounter.

Version 2, per protocol p, separately:
  * the role of a pair is its role in p's OWN accepted m6 role map (fit / eval / none). The m6 leakage checks already guarantee that p's fit
    list excludes p's held targets, their duplicate closure (represented) and p's held groups (excluded_settings);
  * re-verified, never relaxed:
      - the protected target / duplicate sets of the m6 campaign review (expected_forbidden_capture_sets);
      - the m6 quarantine;
      - every target sibling (the target capture's other views never enter its context; this is the item construction);
  * protection, preserved as hard exclusions: unexposed camera-validation holdouts (the frozen G2-V held cap and buffer groups); groups
    allocated to another role in the append-only role register (development); the a14 camera reservations (t1b, p4_google_cohort);
  * camera-test exposure is NOT a principal exclusion. It is the camera lane's freshness rule and is reported as a column only;
  * camera qualification, correspondence qualification and consumer admission are separate, later causes, never routing.
Nothing here qualifies a pair or admits an item. The consumer's admission (encounter_field.arms) stays the only authority."""
import pandas as pd

PROTOCOLS = ('represented', 'excluded_settings')
PROTECTION_RESERVATIONS = ('t1b', 'p4_google_cohort')   # a14 camera-role reservations; 'p3_fit_tranche' is the principal fit tranche itself
ROUTE_COLUMNS = ('pair_id', 'context', 'target', 'protocol', 'role', 'quarantine_removed', 'forbidden_target_or_duplicate', 'camera_validation_holdout', 'other_role_allocation', 'camera_reservation', 'camera_test_exposed', 'routed', 'route_exclusion')


def role_map(prot, protocol):
    """{pair_id: role} of ONE protocol's accepted role map (fit / eval); pairs in neither list are absent."""
    p = prot[protocol]; out = {x: 'fit' for x in p['fit']}
    for x in p['eval']:
        if x in out: raise ValueError(f'{protocol}: pair {x} is both fit and eval in its own role map: refused')
        out[x] = 'eval'
    return out


def forbidden_captures(forbidden, protocol):
    """The protected target / duplicate capture sets of one protocol (m6 campaign review)."""
    keys = [k for k in forbidden if k.startswith(f'{protocol}__')]
    return set().union(*[set(map(str, forbidden[k])) for k in keys]) if keys else set()


def route(O, prot, protocol, forbidden, protect, exposed=frozenset()):
    """Route every ordered pair of one protocol's role map. O: ordered pairs (pair_id, context, target). protect: dict(holdout=set, other_role=set,
    reservation=set) of captures. Returns one row per routed pair with every exclusion flag (never only the first) and the first exclusion in
    a fixed order: forbidden target / duplicate, camera-validation holdout, other-role allocation, camera reservation."""
    rm = role_map(prot, protocol); S = O[O.pair_id.isin(set(rm))][['pair_id', 'context', 'target']].copy(); S['protocol'] = protocol; S['role'] = S.pair_id.map(rm)
    fb = forbidden_captures(forbidden, protocol); hit = lambda caps: S.context.isin(caps) | S.target.isin(caps)
    S['quarantine_removed'] = False   # the m6 role map is already post-quarantine; the removal counts are reported from the m6 preflight
    # a protected target is excluded as a FIT endpoint (anywhere) and as an EVAL context; as an eval TARGET it is the protocol's own design
    S['forbidden_target_or_duplicate'] = (S.role == 'fit') & hit(fb) | (S.role == 'eval') & S.context.isin(fb)
    S['camera_validation_holdout'] = hit(protect.get('holdout', set())); S['other_role_allocation'] = hit(protect.get('other_role', set())); S['camera_reservation'] = hit(protect.get('reservation', set()))
    S['camera_test_exposed'] = hit(set(exposed))   # informational: the camera lane's freshness rule, not a principal exclusion
    order = ('forbidden_target_or_duplicate', 'camera_validation_holdout', 'other_role_allocation', 'camera_reservation')
    S['route_exclusion'] = ''
    for k in reversed(order): S.loc[S[k], 'route_exclusion'] = k
    S['routed'] = S.route_exclusion == ''
    return S[list(ROUTE_COLUMNS)].reset_index(drop=True)


def old_union_classes(prot, O, held_groups_of_capture):
    """The a14 / a18 rule, reproduced for comparison: the capture classes `eval_held` as the UNION over both protocols (held targets, held groups,
    every endpoint of either protocol's evaluation pairs). Returns the set of eval_held captures."""
    held_t = set(map(str, prot['represented']['held_out_target_captures'])) | set(map(str, prot['excluded_settings']['held_out_target_captures']))
    held_g = set(map(str, prot['represented']['held_out_groups'])) | set(map(str, prot['excluded_settings']['held_out_groups']))
    ev = set(prot['represented']['eval']) | set(prot['excluded_settings']['eval']); E = O[O.pair_id.isin(ev)]
    return held_t | set(E.context) | set(E.target) | {c for c, g in held_groups_of_capture.items() if str(g) in held_g}


def own_protocol_classes(prot, O, protocol, held_groups_of_capture):
    """The same classes computed from ONE protocol's own role map (what a purpose-specific rule may consult)."""
    p = prot[protocol]; E = O[O.pair_id.isin(set(p['eval']))]; held_g = set(map(str, p['held_out_groups']))
    return set(map(str, p['held_out_target_captures'])) | set(E.context) | set(E.target) | {c for c, g in held_groups_of_capture.items() if str(g) in held_g}


def union_only_exclusions(R, union_eval_held, own_eval_held):
    """Routed FIT pairs (version 2) whose endpoints the old union marks eval_held although their own protocol does not: excluded solely by the
    union. Returns the subset of R."""
    f = R[(R.role == 'fit') & R.routed]; touch = lambda s: f.context.isin(s) | f.target.isin(s)
    return f[touch(union_eval_held) & ~touch(own_eval_held)]
