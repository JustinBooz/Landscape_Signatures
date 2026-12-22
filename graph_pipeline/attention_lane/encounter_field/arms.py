"""Items, admission, arms, interventions and references, revision r4 (review r3 residuals F1a, F1b closed here with evaluate.py / stages.py).

Items and admission (F1 / F1a): an item is (context capture -> one target view). Every item carries TWO separate qualifications and their provenance:
  observation: `established_corresponding_view` (the exact target view the correspondence check established for the pair), `sibling_of_established`
               (another view of an established pair: the pair's verdict does not apply to it), `metadata_candidate` (unchecked / failed pair);
  query:       `qualified` (the target view and every context view carry a recorded heading and FOV whose recorded provenance is in the recipe's
               qualified-convention list), `unverified_convention` (recorded, but the convention is not qualified), `unknown` (not recorded).
`admit` builds one admission list per cohort. A PRINCIPAL item needs BOTH: an admissible observation qualification AND a qualified query; an exact
visual correspondence never substitutes for the independently recorded camera query. Diagnostic lists admit everything, labelled. The admission
reason names each failed prerequisite separately; nothing downstream repairs an unqualified query with target-derived alignment.

Random streams (F6, kept): cells from (seed, item, view, 'cells'); interventions from separate streams.

References (F1b): `qualified_copy` is the PHYSICAL allowed-input reference: a pinhole pure-rotation projection (K_context R K_target^-1 for square
crops, yaw from the recorded headings, pitch / roll zero by the qualified convention) mapping every target cell centre to a context view and cell,
rows and columns alike, out-of-frame cells unmapped, supported cells copied and the prior elsewhere. It is ELIGIBLE only for a qualified query, a
displacement within the recipe's rotation-only limit and the pinhole square-crop projection; otherwise the whole view is the prior with the exact
missing input. `registration_copy` is the former same-index copy on the correspondence-selected view: a PRIVILEGED diagnostic (its view selection
derives from both images) that never enters a decision. `metadata_copy` (same index, heading match) stays a metadata diagnostic. Wrong-place donors
(F9): strict eligibility, no fallback; items without an eligible donor are excluded and counted."""
import hashlib
import numpy as np, torch
from .common import GRID, PROVIDERS

N = GRID * GRID
PROV_ID = {p: i + 1 for i, p in enumerate(PROVIDERS)}
ITEM_QUALIFICATIONS = ('established_corresponding_view', 'sibling_of_established', 'metadata_candidate')
QUERY_QUALIFICATIONS = ('qualified', 'unverified_convention', 'unknown')
ADMISSION_RULES = dict(principal=['established_corresponding_view'], diagnostic=['*'])   # observation rule; a principal item ALSO needs query_qualification == 'qualified'
COPY_RULES = dict(projection='pinhole_square_crop', max_displacement_m=2.0)


def _h(s): return int(hashlib.sha256(str(s).encode()).hexdigest()[:12], 16)
def stream(seed, item_key, view, purpose): return np.random.default_rng([int(seed), _h(item_key), int(view), _h(purpose)])
def _isnan(x): return x is None or (isinstance(x, float) and x != x)


# -------------------------------------------------------------------------------------------------------------------------- items
def items_from_pairs(O, cache, pair_ids, qualified_sources=()):
    """Expand ordered pairs into items with their own observation qualification, relative-query state and query qualification (never the pair's
    verdict for a sibling view; never a query inferred from imagery). qualified_sources: the recipe's list of recorded heading conventions accepted as
    an independently qualified relative camera query (empty = none qualified)."""
    sub = O[O.pair_id.isin(set(pair_ids))]; rows = []; qs = set(str(x) for x in qualified_sources)
    for r in sub.itertuples(index=False):
        rec = cache.read(r.target); crec = cache.read(r.context); nv = int(rec['S'].shape[0]); obs = [str(x) for x in rec['observation_id']]
        qual = str(getattr(r, 'qualification', 'not_checked')); qualified = qual in ('established', 'geometric_only'); cvt = getattr(r, 'corr_view_target', None); cvc = getattr(r, 'corr_view_context', None)
        cvt = None if _isnan(cvt) else cvt; cvc = None if _isnan(cvc) else cvc
        ch, cf = np.array(crec['heading'], float), np.array(crec['hfov'], float); csrc = [str(x) for x in crec.get('heading_source', ['unrecorded'] * len(ch))]; ctx_known = bool(np.isfinite(ch).all() and np.isfinite(cf).all())
        for v in range(nv):
            corresponding = bool(qualified and cvt is not None and str(cvt) == obs[v]); iq = 'established_corresponding_view' if corresponding and qual == 'established' else ('sibling_of_established' if qualified else 'metadata_candidate')
            th, tf = float(rec['heading'][v]), float(rec['hfov'][v]); tsrc = str(rec['heading_source'][v]) if 'heading_source' in rec else 'unrecorded'
            rq = 'metadata' if (np.isfinite(th) and np.isfinite(tf) and ctx_known) else 'unknown'; sources = sorted(set([tsrc] + csrc))
            qq = 'unknown' if rq != 'metadata' else ('qualified' if all(x in qs for x in sources) else 'unverified_convention')
            rows.append(dict(pair_id=r.pair_id, context=r.context, target=r.target, target_view=v, target_observation=obs[v], setting=int(r.setting), group=int(getattr(r, 'group', -1)), context_component=str(getattr(r, 'context_component', r.context)), target_component=str(getattr(r, 'target_component', r.target)),
                             context_campaign=r.context_campaign, target_campaign=r.target_campaign, direction=r.direction, providers=r.providers, dist_m=float(r.dist_m), date_gap_days=float(r.date_gap_days) if r.date_gap_days == r.date_gap_days else float('nan'),
                             pair_qualification=qual, item_qualification=iq, corresponding_view=corresponding, corr_view_context=str(cvc) if (qualified and cvc is not None) else None,
                             relative_query=rq, query_sources='|'.join(sources), query_qualification=qq, item_key=f'{r.pair_id}#{v}'))
    return rows


def admit(items, kind, rules=None):
    """One admission list: each item gets admitted (bool), observation_admissible, query_admissible, admission_reason and admission_stratum.
    principal: observation qualification in the rule list ('established_corresponding_view'; optionally 'sibling_qualified_query' = sibling view) AND
    query_qualification == 'qualified' (independently recorded camera query of a qualified convention). An exact correspondence with an unknown or
    unverified query is NOT admitted. diagnostic: every item, stratum diagnostic."""
    allowed = (rules or ADMISSION_RULES)[kind]; out = []
    for it in items:
        it = dict(it); oq, qq = it['item_qualification'], it.get('query_qualification', 'unknown')
        obs_ok = (oq == 'established_corresponding_view' and 'established_corresponding_view' in allowed) or (oq == 'sibling_of_established' and 'sibling_qualified_query' in allowed); qry_ok = qq == 'qualified'
        if kind == 'diagnostic' or '*' in allowed: it.update(admitted=True, observation_admissible=obs_ok, query_admissible=qry_ok, admission_reason='diagnostic cohort: every item (engineering numbers only)', admission_stratum='diagnostic')
        elif obs_ok and qry_ok: it.update(admitted=True, observation_admissible=True, query_admissible=True, admission_reason=('exact corresponding view of an established pair' if oq == 'established_corresponding_view' else 'sibling view of an established pair (unseen stratum)') + f'; qualified recorded query ({it.get("query_sources", "")})', admission_stratum='corresponding' if oq == 'established_corresponding_view' else 'unseen')
        else:
            why = []
            if not obs_ok: why.append(f'observation qualification {oq} is not admissible')
            if not qry_ok: why.append(f'query qualification {qq} (required: qualified; recorded sources {it.get("query_sources", "none")})')
            it.update(admitted=False, observation_admissible=obs_ok, query_admissible=qry_ok, admission_reason='not admissible to a principal list: ' + '; '.join(why), admission_stratum='unavailable')
        out.append(it)
    return out


def _tokens(rec, per_view, seed, item_key, reassign_pos=False, reassign_dir=False, view_subset=None):
    V = rec['S'].shape[0]; views = list(range(V)) if view_subset is None else list(view_subset); heads = np.array(rec['heading'], float)
    if reassign_dir:
        rd = stream(seed, item_key, 0, 'dir')
        if len(views) >= 2: heads = heads.copy(); heads[views] = heads[list(np.array(views)[rd.permutation(len(views))])]
        else: heads = heads + rd.uniform(np.pi / 2, 3 * np.pi / 2)
    X, P, H, F_, Pr = [], [], [], [], []
    for v in views:
        idx = np.flatnonzero(rec['S'][v]); rc = stream(seed, item_key, v, 'cells'); idx = np.sort(idx if per_view is None or len(idx) <= per_view else rc.choice(idx, per_view, replace=False)); p = rec['pos'][idx]
        if reassign_pos: p = rec['pos'][idx[stream(seed, item_key, v, 'perm').permutation(len(idx))]]
        X.append(rec['X'][v][idx]); P.append(p); H.append(np.full(len(idx), heads[v])); F_.append(np.full(len(idx), float(rec['hfov'][v]))); Pr.append(np.full(len(idx), PROV_ID.get(str(rec['provider'][v]), 0)))
    return dict(X=np.concatenate(X), pos=np.concatenate(P), heading=np.concatenate(H), hfov=np.concatenate(F_), provider=np.concatenate(Pr))


def collate(items, cache, per_view, seed, intervention=None, donors=None, device='cpu', allow_same_capture=False):
    ctx, obs, sup, qh, qf, qp = [], [], [], [], [], []
    for it in items:
        c_name = (donors or {}).get(it['pair_id']) if intervention == 'wrong_place' else it['context']
        if c_name is None: raise ValueError(f'{it["pair_id"]}: no eligible wrong-place donor (filter items by donor eligibility first)')
        if c_name == it['target'] and not allow_same_capture: raise ValueError('context equals target')
        crec = cache.read(c_name); trec = cache.read(it['target']); v = it['target_view']; subset = it.get('context_views'); subset = None if subset is None or (isinstance(subset, float) and subset != subset) else list(subset)
        if c_name == it['target'] and (subset is None or v in subset): raise ValueError('the target view must be withheld from a same-capture context')
        ctx.append(_tokens(crec, per_view, seed, it['item_key'], reassign_pos=intervention in ('reassigned', 'reassigned_positions'), reassign_dir=intervention in ('reassigned', 'reassigned_directions'), view_subset=subset))
        obs.append(trec['X'][v]); sup.append(trec['S'][v]); qh.append(float(trec['heading'][v])); qf.append(float(trec['hfov'][v])); qp.append(PROV_ID.get(str(trec['provider'][v]), 0))
    T = max(len(c['X']) for c in ctx); B = len(items); D = ctx[0]['X'].shape[1]
    X = np.zeros((B, T, D), np.float32); pos = np.zeros((B, T, 2), np.float32); hd = np.full((B, T), np.nan, np.float32); hf = np.zeros((B, T), np.float32); pr = np.zeros((B, T), np.int64); mask = np.zeros((B, T), bool)
    for i, c in enumerate(ctx):
        n = len(c['X']); X[i, :n] = c['X']; pos[i, :n] = c['pos']; hd[i, :n] = c['heading']; hf[i, :n] = c['hfov']; pr[i, :n] = c['provider']; mask[i, :n] = True
    t = lambda a, dt=torch.float32: torch.as_tensor(np.asarray(a), dtype=dt, device=device); lat = np.broadcast_to(cache.read(items[0]['target'])['pos'], (B, N, 2)).copy()
    return dict(ctx=dict(X=t(X), pos=t(pos), heading=t(hd), hfov=t(hf), provider=t(pr, torch.long), mask=t(mask, torch.bool)),
                qry=dict(pos=t(lat), heading=t(np.repeat(np.array(qh, np.float32)[:, None], N, 1)), hfov=t(np.repeat(np.array(qf, np.float32)[:, None], N, 1)), provider=t(np.repeat(np.array(qp)[:, None], N, 1), torch.long)),
                obs=t(np.stack(obs).astype(np.float32)), scored=t(np.stack(sup), torch.bool))


# -------------------------------------------------------------------------------------------------------------------------- prior
class PositionalPrior:
    def __init__(self): self.mean = {}; self.count = {}

    def fit(self, cache, captures):
        acc, cnt = {}, {}
        for c in captures:
            r = cache.read(c)
            for v in range(r['S'].shape[0]):
                for key in (str(r['provider'][v]), 'all'):
                    if key not in acc: acc[key] = np.zeros((N, r['X'].shape[-1]), np.float64); cnt[key] = np.zeros(N, np.int64)
                    s = r['S'][v]; acc[key][s] += r['X'][v][s].astype(np.float64); cnt[key][s] += 1
        for k in acc:
            m = acc[k] / np.maximum(cnt[k], 1)[:, None]; nrm = np.linalg.norm(m, axis=1, keepdims=True); self.mean[k] = np.where(nrm > 0, m / np.maximum(nrm, 1e-12), 0.0).astype(np.float32); self.count[k] = cnt[k]
        return self

    def predict(self, provider):
        key = provider if provider in self.mean and self.count[provider].sum() > 0 else 'all'; return self.mean[key], key

    def arrays(self): return dict(**{f'mean_{k}': v for k, v in self.mean.items()}, **{f'count_{k}': v for k, v in self.count.items()})

    @classmethod
    def from_arrays(cls, z):
        p = cls(); p.mean = {k[5:]: np.asarray(z[k]) for k in z if k.startswith('mean_')}; p.count = {k[6:]: np.asarray(z[k]) for k in z if k.startswith('count_')}; return p


# -------------------------------------------------------------------------------------------------------------------------- physical (allowed-input) mapping and copies
def pinhole_rotation_mapping(crec, trec, target_view):
    """Pure-rotation pinhole projection from RECORDED headings and FOV only (no target pixels / features / correspondences): every target cell centre
    ray (square crop, K = diag(1/tan(fov/2), 1/tan(fov/2), 1) in normalised coordinates) is rotated by the yaw difference between the recorded headings
    (pitch / roll zero by the qualified convention) and projected into each context view with that view's FOV: x_c = cos d * x_t + sin d,
    z_c = -sin d * x_t + cos d, y_c = y_t, (x_n, y_n) = (x_c, y_c) / (z_c tan(fov_c / 2)); cells with z_c <= 0 or outside the frame are unmapped.
    Among the context views that see the ray the most frontal (largest z_c) is chosen. Support = mapped cells retained in that context view.
    Returns (view_of (N,) int, cell_of (N,) int, support (N,) bool, record) or (None, None, None, record) when the geometry is unavailable.
    Translation between the captures is NOT modelled (eligibility bounds the displacement; recorded)."""
    th, tf = float(trec['heading'][target_view]), float(trec['hfov'][target_view]); rec = dict(kind='pinhole_pure_rotation_from_recorded_headings', projection='pinhole_square_crop', translation_modelled=False)
    if not (np.isfinite(th) and np.isfinite(tf) and 0 < tf < 180): return None, None, None, dict(rec, status='unavailable', reason='target heading / FOV not recorded')
    rows, cols = np.divmod(np.arange(N), GRID); tt = np.tan(np.radians(tf) / 2); xt = (2 * (cols + 0.5) / GRID - 1) * tt; yt = (2 * (rows + 0.5) / GRID - 1) * tt
    view_of = np.full(N, -1, np.int64); cell_of = np.full(N, -1, np.int64); best = np.full(N, -np.inf); any_known = False
    for u in range(crec['S'].shape[0]):
        ch, cf = float(crec['heading'][u]), float(crec['hfov'][u])
        if not (np.isfinite(ch) and np.isfinite(cf) and 0 < cf < 180): continue
        any_known = True; d = th - ch; xc = np.cos(d) * xt + np.sin(d); zc = -np.sin(d) * xt + np.cos(d); tc = np.tan(np.radians(cf) / 2)
        with np.errstate(divide='ignore', invalid='ignore'): xn = xc / zc / tc; yn = yt / zc / tc
        ci = np.floor((xn + 1) * GRID / 2); ri = np.floor((yn + 1) * GRID / 2); ok = (zc > 0) & (ci >= 0) & (ci < GRID) & (ri >= 0) & (ri < GRID); pick = ok & (zc > best)
        view_of[pick] = u; cell_of[pick] = (ri[pick] * GRID + ci[pick]).astype(np.int64); best[pick] = zc[pick]
    if (view_of < 0).all(): return None, None, None, dict(rec, status='unavailable', reason='no context view with recorded heading / FOV sees the target directions' if any_known else 'context headings / FOV not recorded')
    support = view_of >= 0; support[support] = crec['S'][view_of[support], cell_of[support]]
    return view_of, cell_of, support, dict(rec, status='available', mapped_cells=int((view_of >= 0).sum()), supported_cells=int(support.sum()))


def copy_eligibility(item, rules=None):
    """Eligibility of the physical copy for one item from allowed inputs only: a qualified recorded query (convention in the recipe list), a
    displacement within the rotation-only limit, and the pinhole square-crop projection. Returns (eligible, reasons)."""
    r = dict(COPY_RULES, **(rules or {})); why = []
    if item.get('query_qualification', 'unknown') != 'qualified': why.append(f'query_not_qualified: query qualification {item.get("query_qualification", "unknown")} (recorded sources {item.get("query_sources", "none")}), a qualified recorded camera convention is required')
    d = float(item.get('dist_m', float('nan')))
    if not np.isfinite(d) or d > float(r['max_displacement_m']): why.append(f'displacement_exceeds_limit: displacement {d:.2f} m exceeds the rotation-only limit {float(r["max_displacement_m"]):.2f} m')
    if r['projection'] != 'pinhole_square_crop': why.append(f'projection_not_implemented: projection {r["projection"]} is not implemented')
    return (not why), why   # each reason is 'category: detail'


def qualified_copy(crec, trec, target_view, prior, item=None, rules=None):
    """PHYSICAL allowed-input reference: the pinhole pure-rotation copy where eligible and supported, the positional prior elsewhere; the whole view is
    the prior, with the exact missing input, when the item is not eligible or the geometry is unavailable."""
    base, _ = prior.predict(str(trec['provider'][target_view])); pred = base.copy(); eligible, why = copy_eligibility(item or {}, rules)
    if not eligible: return pred, 'prior_only:not_eligible', dict(kind='pinhole_pure_rotation_from_recorded_headings', status='unavailable', reason='; '.join(why), eligible=False)
    view_of, cell_of, support, rec = pinhole_rotation_mapping(crec, trec, target_view); rec['eligible'] = True
    if view_of is None: return pred, f'prior_only:{rec["reason"]}', rec
    pred[support] = crec['X'][view_of[support], cell_of[support]].astype(np.float32); return pred, f'copied:supported={int(support.sum())}', rec


def registration_copy(crec, trec, target_view, corr_view_context, corresponding_view, prior, strict=False):
    """PRIVILEGED diagnostic: same-index copy from the view the correspondence check matched to this target view. The view selection derives from both
    images, so this never enters a decision and is reported as a registration diagnostic only."""
    tp = str(trec['provider'][target_view]); base, _ = prior.predict(tp); pred = base.copy()
    if not corresponding_view or corr_view_context is None: status = 'prior_only:not_the_corresponding_view' if corr_view_context is not None else 'prior_only:unqualified_pair'
    else:
        cobs = [str(x) for x in crec['observation_id']]
        if corr_view_context not in cobs: status = 'prior_only:corresponding_context_view_absent'
        else: v = cobs.index(corr_view_context); s = crec['S'][v]; pred[s] = crec['X'][v][s].astype(np.float32); status = f'copied:view={v}'
    if strict and not status.startswith('copied'): raise ValueError(f'registration copy unavailable: {status}')
    return pred, status


def metadata_copy(crec, trec, target_view, prior, tol_deg=15.0, fov_tol=0.1, strict=False):
    """METADATA diagnostic: same lattice index from the context view whose recorded heading agrees within tol_deg with comparable FOV; prior otherwise."""
    th, tf, tp = float(trec['heading'][target_view]), float(trec['hfov'][target_view]), str(trec['provider'][target_view]); base, key = prior.predict(tp); pred = base.copy(); status = 'prior_only:heading_unknown'; copied = 0
    if np.isfinite(th) and np.isfinite(tf):
        best = None
        for v in range(crec['S'].shape[0]):
            ch, cf = float(crec['heading'][v]), float(crec['hfov'][v])
            if not (np.isfinite(ch) and np.isfinite(cf)): continue
            d = abs(np.degrees(np.angle(np.exp(1j * (th - ch))))); ok = d <= tol_deg and abs(cf - tf) <= fov_tol * tf
            if ok and (best is None or d < best[0]): best = (d, v)
        if best is None: status = 'prior_only:no_matching_context_view'
        else: v = best[1]; s = crec['S'][v]; pred[s] = crec['X'][v][s].astype(np.float32); copied = int(s.sum()); status = f'copied:view={v},delta_deg={best[0]:.1f}'
    elif np.isfinite(th): status = 'prior_only:fov_unknown'
    if strict and not status.startswith('copied'): raise ValueError(f'metadata copy unavailable: {status}')
    return pred, status, copied


copy_predict = metadata_copy


# -------------------------------------------------------------------------------------------------------------------------- wrong place
def pooled_vectors(cache, captures):
    out = {}
    for c in captures:
        r = cache.read(c); s = r['S']; m = (r['X'].astype(np.float32) * s[..., None]).sum((0, 1)) / max(int(s.sum()), 1); out[c] = m / max(np.linalg.norm(m), 1e-12)
    return out


DONOR_RULES = dict(same_provider=True, same_fov_known=True, same_heading_known=True, other_setting=True, other_group=True, other_component=True, k_dates=20)


def select_donors(eval_pairs, C, fit_captures, pooled, seed, rules=None):
    rules = dict(DONOR_RULES, **(rules or {})); Ci = C.set_index('capture'); F = Ci.loc[[c for c in fit_captures if c in Ci.index]]; out, rec = {}, []
    for r in eval_pairs.itertuples(index=False):
        c = Ci.loc[r.context]; cand = F
        if rules['other_setting']: cand = cand[cand.setting != c.setting]
        if rules['other_group'] and 'group' in cand: cand = cand[cand.group != c.group]
        if rules['other_component']: cand = cand[cand.capture_component != c.capture_component]
        cand = cand[cand.index != r.target]
        if rules['same_provider']: cand = cand[cand.provider == c.provider]
        if rules['same_fov_known'] and 'fov_known' in cand: cand = cand[cand.fov_known == c.fov_known]
        if rules['same_heading_known'] and 'heading_known' in cand: cand = cand[cand.heading_known == c.heading_known]
        if len(cand) == 0: out[r.pair_id] = None; rec.append(dict(pair_id=r.pair_id, donor=None, eligible=False, status='no_valid_donor')); continue
        dd = np.abs(cand.date_num.fillna(1e9).values - (c.date_num if c.date_num == c.date_num else 1e9)); order = np.argsort(dd, kind='stable')[:rules['k_dates']]; near = cand.iloc[order]
        v = pooled[r.context]; sims = np.array([float(pooled[d] @ v) for d in near.index]); j = int(np.argmax(sims)); donor = near.index[j]
        out[r.pair_id] = donor; rec.append(dict(pair_id=r.pair_id, donor=donor, eligible=True, status='eligible', date_gap_days=float(dd[order][j]) if dd[order][j] < 1e8 else None, content_cosine=float(sims[j])))
    return out, rec


# -------------------------------------------------------------------------------------------------------------------------- same-panorama diagnostic
def panorama_items(cache, captures, max_context=3):
    from itertools import combinations
    rows = []
    for c in captures:
        r = cache.read(c); V = r['S'].shape[0]; faces = np.array(r['face'], float)
        if V < 2 or not np.isfinite(faces).all(): continue
        for t in range(V):
            others = [v for v in range(V) if v != t]
            for k in range(1, min(max_context, len(others)) + 1):
                for sub in combinations(others, k):
                    d = [abs(np.angle(np.exp(1j * np.radians(faces[t] - faces[v])))) for v in sub]; kind = 'opposing_only' if all(abs(x - np.pi) < 1e-6 for x in d) else 'adjacent'
                    rows.append(dict(pair_id=f'{c}|{t}|{"-".join(map(str, sub))}', context=c, target=c, target_view=t, target_observation=str(r['observation_id'][t]), context_views=list(sub), kind=kind, n_context=k, item_key=f'{c}|{t}|{"-".join(map(str, sub))}', setting=-1, context_campaign='same', target_campaign='same', admitted=True))
    return rows


def edge_copy_predict(rec, target_view, context_views, prior, width=1):
    base, _ = prior.predict(str(rec['provider'][target_view])); pred = base.copy(); tf = float(rec['face'][target_view]); copied = 0
    for v in context_views:
        d = np.degrees(np.angle(np.exp(1j * np.radians(float(rec['face'][v]) - tf))))
        if abs(abs(d) - 90) > 1e-6: continue
        tcols = range(GRID - width, GRID) if d > 0 else range(width); ccols = range(width) if d > 0 else range(GRID - width, GRID)
        for tc, cc in zip(tcols, ccols):
            ti = np.arange(GRID) * GRID + tc; ci = np.arange(GRID) * GRID + cc; s = rec['S'][v][ci]; pred[ti[s]] = rec['X'][v][ci[s]].astype(np.float32); copied += int(s.sum())
    return pred, copied
