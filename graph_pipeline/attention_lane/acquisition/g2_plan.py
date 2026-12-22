"""G2: the second Google tranche (a19; Codex a18 review, A18-P1). Pure planning functions; no pixel, no request, no exposure, no registration.

The initial Google allowance (a1 authorization: 199 / 200 attempts used) stays closed and its ledger is never touched again. G2 is a SEPARATE
tranche with its own authorization identity and its own ledger per phase. The handoff's standing authorization permits reviewed finite subsequent
tranches; each G2 phase names exact IDs, request / retry / byte / time caps and a stopping condition, and needs review before it runs.

Phases (development semantics stay apart from untouched validation):
  * G2-D  development metadata: exact-id photometa refresh of the Google captures inside the T1b reservation. Every dependence unit of these
          captures is already registered in the exposure history (verified here), so their later development reads expose nothing fresh.
  * G2-DX development diagnostic (local pixels, after G2-D): estimator-ok yield per face, the TE reading, the TA admission rate and readings on
          those exposed crops. It is never validation evidence.
  * G2-P  development parity (tile images, after G2-D): refetch the equirect of a few development panoramas and re-render them with the pinned
          producer; compare with the stored corpus crops. This tests the historical producer identity functionally.
  * G2-V  validation metadata: fresh whole groups in a frozen seeded order, the 45 already-refreshed cohort captures first (existing metadata,
          0 requests). The tranche uses a PREFIX of that order whose length is fixed by a predeclared rule from the G2-DX yields (never from
          validation outcomes), capped by the frozen maximum.
Unchanged d3 criteria size everything: TE >= 100 estimator-ok views per face (support median hypot <= 1 deg, >= 80 % within 3 deg); TA >= 10
observations per face and >= 30 in total."""
import hashlib, json, math
import numpy as np, pandas as pd
from scipy.stats import binom

FACES = (0.0, 90.0, 180.0, 270.0)
PRODUCER_GENERATION = 'acquisition_20260930'


def order_key(seed, tag, group): return hashlib.sha256(f'{seed}|{tag}|{group}'.encode()).hexdigest()


def wilson_low(k, n, z=1.959963984540054):
    if n <= 0: return 0.0
    p = k / n; d = 1 + z * z / n; c = p + z * z / (2 * n); r = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)); return max(0.0, (c - r) / d)


def views_needed(p, target, conf=0.95, n_max=100000):
    """Smallest n with P(Binomial(n, p) >= target) >= conf (None when p <= 0 or beyond n_max)."""
    if p <= 0: return None
    n = int(math.ceil(target / p))
    while n <= n_max:
        if binom.sf(target - 1, n, p) >= conf: return n
        n += max(1, n // 200)
    return None


# ------------------------------------------------------------------------------------------------------------------------ own crop provenance
def view_provenance(L):
    """Per Google view, from the images ledger's own recorded metadata (never inferred): producer generation, resolve == id_match, pano id ==
    provider id, fov variant fov90 / 90 deg, crop version 2, the fov90 producer tar, 518 px. Returns L with `provenance_ok` and `provenance_why`."""
    out = []
    for r in L.itertuples(index=False):
        why = []
        try: m = json.loads(r.metadata_json) if isinstance(r.metadata_json, str) else {}
        except ValueError: m = {}
        if r.generation != PRODUCER_GENERATION: why.append('not the producer generation (native-corpus producer state unrecorded)')
        if m.get('resolve') != 'id_match': why.append(f'producer resolve {m.get("resolve")!r} (not an exact id match)')
        if str(m.get('pano_id')) != str(r.provider_id): why.append('recorded pano id differs from the provider id')
        if m.get('fov_variant') != 'fov90' or float(m.get('fov_deg') or 0) != 90.0: why.append('not the fov90 rendition')
        if m.get('crop_version') != 2: why.append('crop version not 2')
        if '/fov90/' not in str(r.archive_path): why.append('not from the fov90 producer tar')
        if int(r.stored_width or 0) != 518 or int(r.stored_height or 0) != 518: why.append('not 518 x 518')
        out.append(dict(observation_id=r.observation_id, provenance_ok=not why, provenance_why='; '.join(why)))
    return L.merge(pd.DataFrame(out), on='observation_id', how='left')


# ------------------------------------------------------------------------------------------------------------------------ development (G2-D)
def development_keys(gg, unit_of, exposed_units, t1b_groups, positive_blocks, block_of):
    """Google captures of the T1b-reserved groups with >= 1 provenance-verified producer view, train / val, positive block, and EVERY dependence unit
    already in the exposure history. Returns (keys, refusals)."""
    rows, ref = [], []
    for r in gg[gg.group.isin(t1b_groups)].sort_values(['group', 'capture']).itertuples(index=False):
        why = None
        if not r.prov_views: why = 'no provenance-verified producer view'
        elif r.split not in ('train', 'val'): why = 'role not train / val'
        elif r.quarantined: why = 'protected (m6 quarantine)'
        elif block_of(r) not in positive_blocks: why = 'own block not positive'
        elif not unit_of(r.capture) <= exposed_units: why = 'has a dependence unit not yet exposed (a development read would expose it)'
        (ref if why else rows).append(dict(capture=r.capture, provider_id=r.provider_id, group=r.group, views=int(r.prov_views), faces='|'.join(str(int(f)) for f in sorted(r.prov_faces)), e=r.e, n=r.n, why=why or ''))
    return pd.DataFrame(rows), pd.DataFrame(ref)


# ------------------------------------------------------------------------------------------------------------------------ validation (G2-V)
def validation_order(gg, cohort_groups, pool_groups, seed, group_sizes, pair_min_m=2.0, pair_max_m=15.0):
    """The frozen order of whole validation groups: the refreshed cohort groups first (existing metadata), then the fresh pool groups in seeded
    order. Per group: all captures reserved (every provider), Google producer captures (requested unless already refreshed), producer views per
    face, and Google capture pairs 2..15 m apart (the TA candidate ceiling before headings are known)."""
    from scipy.spatial import cKDTree
    rows = []
    for tag, groups in (('cohort_refreshed', cohort_groups), ('fresh_pool', pool_groups)):
        x = gg[gg.group.isin(groups)]
        for g, gx in x.groupby('group'):
            v = gx[gx.prov_views > 0]; pairs = 0
            if len(v) > 1:
                xy = v[['e', 'n']].to_numpy(float); pairs = sum(1 for i, j in cKDTree(xy).query_pairs(pair_max_m) if math.hypot(*(xy[i] - xy[j])) >= pair_min_m)
            rows.append(dict(group=g, source=tag, order=('0' if tag == 'cohort_refreshed' else '1') + order_key(seed, 'g2v', g), captures_reserved=int(group_sizes.get(g, len(gx))), google_captures=int(len(gx)), google_producer_captures=int(len(v)),
                             requests=int((v.refreshed == False).sum()), capture_pairs=int(pairs), **{f'views_{int(f)}': int(v.prov_faces.map(lambda s: f in s).sum()) for f in FACES}))
    O = pd.DataFrame(rows); O = O[O.google_producer_captures > 0].sort_values('order').reset_index(drop=True); O.insert(0, 'rank', range(len(O)))
    for f in FACES: O[f'cum_views_{int(f)}'] = O[f'views_{int(f)}'].cumsum()
    for c in ('requests', 'google_producer_captures', 'capture_pairs', 'captures_reserved'): O[f'cum_{c}'] = O[c].cumsum()
    return O


def prefix_for(O, needed_by_face, ta_needed_pairs=None):
    """Smallest prefix (number of groups) whose cumulative producer views reach `needed_by_face` for every face that the whole order can reach (and,
    when given, whose capture pairs reach `ta_needed_pairs`). Returns (k, reachable faces, unreachable faces)."""
    reach = {f: n for f, n in needed_by_face.items() if n is not None and O[f'cum_views_{int(f)}'].iloc[-1] >= n}; unreach = sorted(set(needed_by_face) - set(reach))
    if not reach or (ta_needed_pairs is not None and (ta_needed_pairs is math.inf or O.cum_capture_pairs.iloc[-1] < ta_needed_pairs)): return 0, sorted(reach), unreach
    ok = np.ones(len(O), bool)
    for f, n in reach.items(): ok &= O[f'cum_views_{int(f)}'].values >= n
    if ta_needed_pairs is not None: ok &= O.cum_capture_pairs.values >= ta_needed_pairs
    return int(np.argmax(ok)) + 1, sorted(reach), unreach


def _at(O, k):
    return dict(groups=k, requests=int(O.cum_requests.iloc[k - 1]) if k else 0, google_captures=int(O.cum_google_producer_captures.iloc[k - 1]) if k else 0, captures_reserved=int(O.cum_captures_reserved.iloc[k - 1]) if k else 0,
                capture_pairs=int(O.cum_capture_pairs.iloc[k - 1]) if k else 0)


def frozen_cap(O, p_floor, meta_low, target, conf):
    """The frozen maximum of G2-V: every face reaches the TE minimum with 95 % probability at the planning floor x the metadata admission lower bound."""
    p = p_floor * meta_low; need = {f: views_needed(p, target, conf) for f in FACES}; k, reach, unreach = prefix_for(O, need)
    return dict(p_floor=p_floor, metadata_admission_low=round(meta_low, 4), p_effective=round(p, 4), needed_views_by_face={str(int(f)): v for f, v in need.items()}, reachable_faces=[int(f) for f in reach], unreachable_faces=[int(f) for f in unreach], **_at(O, k))


def poisson_low(k, conf=0.95):
    from scipy.stats import chi2
    return 0.0 if k <= 0 else float(chi2.ppf((1 - conf) / 2, 2 * k) / 2)


def v_prefix(O, dev, cap_groups, ta, target=100, conf=0.95):
    """The PREDECLARED G2-V size rule. `dev` (from G2-D / G2-DX only): per face {'ok', 'n'} estimator-ok / read views; 'meta' {'admitted', 'keys'};
    'ta' per face admitted TA observations and 'capture_pairs' (the development capture pairs they came from).
      p_low(face) = Wilson 95 % lower bound of ok / n  x  Wilson 95 % lower bound of the metadata admission;
      needed views = smallest n with P(Bin(n, p_low) >= target) >= conf;
      TA: per face Garwood 95 % lower bound of observations per capture pair; needed pairs = max over faces of min_pairs_per_face / rate and
          min_pairs / summed rate;
      prefix = smallest whole-group prefix of the frozen order (cap groups) reaching both, on every face reachable within the cap.
    Depends on development outcomes and metadata counts only; never on validation outcomes; can only shrink the frozen maximum."""
    O = O.iloc[:cap_groups]; m = wilson_low(dev['meta']['admitted'], dev['meta']['keys']); p = {f: wilson_low(dev[f]['ok'], dev[f]['n']) * m for f in FACES}; need = {f: views_needed(p[f], target, conf) for f in FACES}
    cp = max(1, int(dev['ta']['capture_pairs'])); r = {f: poisson_low(dev['ta'][f], conf) / cp for f in FACES}
    per = [ta['min_pairs_per_face'] / r[f] if r[f] > 0 else math.inf for f in FACES]; tot = ta['min_pairs'] / sum(r.values()) if sum(r.values()) > 0 else math.inf; tneed = max(per + [tot])
    k, reach, unreach = prefix_for(O, need, tneed)
    return dict(p_low={str(int(f)): round(v, 4) for f, v in p.items()}, metadata_admission_low=round(m, 4), needed_views={str(int(f)): v for f, v in need.items()}, ta_rate_low={str(int(f)): round(v, 4) for f, v in r.items()},
                ta_needed_capture_pairs=(None if tneed is math.inf else int(math.ceil(tneed))), reachable_faces=[int(f) for f in reach], unreachable_faces=[int(f) for f in unreach], **_at(O, k),
                proceed=bool(k > 0), rule='predeclared (g2_plan.v_prefix): development estimator-ok and metadata lower bounds -> binomial 95 % views for >= 100 estimator-ok per face; Garwood TA rate lower bounds -> capture pairs; smallest whole-group prefix of the frozen order within the cap')


def sizing_table(O, rates, meta_low, target, conf):
    rows = []
    for name, p in rates:
        need = views_needed(p * meta_low, target, conf); k, reach, unreach = prefix_for(O, {f: need for f in FACES})
        rows.append(dict(scenario=name, p=round(p, 4), p_effective=round(p * meta_low, 4), views_needed_per_face=need, unreachable_faces=[int(f) for f in unreach], **_at(O, k)))
    return rows


# ------------------------------------------------------------------------------------------------------------------------ caps and cumulative accounting
def metadata_caps(keys, per_attempt_bytes, mean_bytes_cap, retry_share, deadline_s, interval_s, max_wait_s):
    a = int(keys + math.ceil(retry_share * keys)); tb = int(a * mean_bytes_cap + per_attempt_bytes)   # room for every attempt at the mean cap plus one open reservation at its per-attempt maximum
    return dict(total=dict(attempts=a, decoded_bytes=tb, wire_bytes=tb, active_s=int(math.ceil(a * (deadline_s + interval_s)))), per_attempt=dict(decoded_bytes=int(per_attempt_bytes), wire_bytes=int(per_attempt_bytes), deadline_s=float(deadline_s)),
                per_key_attempts=2, capability_attempts=0, max_wait_s=float(max_wait_s), providers=dict(google=dict(attempts=a, interval_s=float(interval_s))))


def cumulative(phases):
    """phases: [{name, state ('final' | 'cap'), attempts, google_attempts, decoded_bytes, wire_bytes, active_s}] -> totals of what is spent plus
    what each open phase may spend at most."""
    keys = ('attempts', 'google_attempts', 'decoded_bytes', 'wire_bytes', 'active_s')
    return dict(phases=phases, spent={k: sum(p[k] for p in phases if p['state'] == 'final') for k in keys}, maximum={k: sum(p[k] for p in phases) for k in keys},
                rule='a closed phase is pinned at its final ledger state and must be byte-identical at every later run; an open phase spends only inside its own authorization caps')
