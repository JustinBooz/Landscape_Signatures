#!/usr/bin/env python3
"""Human-study panel selector: 12 single scenes + 3 before/after pairs = 18 images at 15 locations (Claude, 2026-10-10).

User rulings (v2/DECISIONS.md): candidates are all canonical captures; enclosed views excluded; selection is a jointly informative set
from model and metadata; objective "Both" (2026-10-10 10:58): optimize the pairwise similarity design, report site-level coverage and
D-efficiency as diagnostics; the user makes the final qualitative choices among the proposal and its alternatives.

Images. Single: a supported national vehicle-mounted panoramic capture (Google Street View or Apple Look Around, both non-user
content; participants view 360-degree panoramas, so the profile must come from a panoramic capture; user Mapillary panoramas were
excluded after a first draw selected church interiors and blurred helmet-camera captures, extreme as pictures, not as places;
Apple also matches the before/after pairs' camera system), with mean exterior-cell retention >= USABLE_MIN = 39 of 64
(the minimum among the 233 exterior-reviewed views; the reviewed tunnel group has median 1 / p90 9; a graffiti underpass at 33.5 passed a
first cut of 32), captured in summer (June-August, as every before/after endpoint; season must not confound similarity), and not within
20 m of a motorway or expressway (OSM; single scenes are recaptured on foot; motorway20.npy). Temporal: the 311 inventoried
Apple before/after pairs at 84 places, scored through the frozen model (corpus view recipe; 6-face sphere scores are a sensitivity).
Surroundings (user 2026-10-10 18:22, "Window inside CH"): singles and pair places only where the whole 1,024 m circle lies in
Switzerland (border.npz, BFS G1 national boundary; distance >= 1,024 m), because the ten fields come from Swiss registers and read as
empty abroad (the first proposal put two sites ~900 m inside France and Germany); national percentiles are taken over those captures.

Pair features (all C(18,2) = 153 image pairs), native unwhitened coordinates:
  d_content  Euclidean distance of the content block a (theta = [a 2048, q 64] = score V^T + mean)
  d_config   Euclidean distance of the configuration block q
  d_geo      distance between the intact-reference geographic predictions at the two locations (exact, 8-dim span)
  d_env      RMS of differences in national percentile rank (mid-rank) of the ten workbench fields at 1,024 m (fields missing in
             either: skipped); percentiles replace the workbench's IQR scaling, unbounded for zero-inflated long-tailed fields
  within     1 for the before/after pair at one location (d_geo = d_env = 0 by construction)
Criterion: log det(X'X), X = [1, d_content, d_config, d_geo, d_env, within, mixed] (D-optimal for a linear similarity-judgment model in
these terms; `mixed` marks single-scene vs before/after-endpoint pairs, so distance effects are not identified from the stimulus-type
contrast (a first run without it put rural singles against town pairs, worst-of-300 site-level environment spread); pairs treated as independent, an explicit simplification). Affine-invariant per column, so no scale is chosen.
Search: bundle exchange from MULTISTART random panels; single slots scan every eligible national candidate on screening features
(leading 512 scene axes for d_content), pair slots scan all 311 pairs; then exact re-scoring (all 2,112 axes) on per-slot shortlists.
Locations must be >= MIN_SEP_M apart (declared; sensitivity at 10 m and 5 km). Outputs: proposal, per-slot alternatives, diagnostics.
"""
import hashlib, json, os, sys, time
from dataclasses import replace
from pathlib import Path
import numpy as np, pandas as pd, torch
from study_temporal_score_policy_20261011 import primary_pair_scores
from study_pair_alternatives_20261011 import ranked_pair_alternatives

ROOT = Path(__file__).resolve().parents[2]; sys.path[:0] = [str(ROOT / 'graph_pipeline'), str(ROOT / 'scripts/one_off')]
NAT = Path('/media/jubooz/DISK_4/study_panel_20261010/national'); OUT = Path(os.environ.get('PANEL_OUT', '/media/jubooz/DISK_4/study_panel_20261010/selection'))
REL = Path('/media/jubooz/EXTERNAL_1/mlaxes_local2048_release_20261007'); COLD = Path('/media/jubooz/Data_1/mlaxes_local2048_release_20261007')
SH = REL / 'trials/_release_scores/9cccd25cb95570f75faa3edb8a9c27758342b907a4432e4f9a48af210dd1d475/captures'
OPT = Path('/media/jubooz/EXTERNAL_3/human_study_options_20261009'); PD = Path('/media/jubooz/DISK_4/human_study_panel_design_20261009')
USABLE_MIN = 39.0; SEASON = '2'; MIN_SEP_M = float(os.environ.get('MIN_SEP_M', '1000')); MULTISTART = int(os.environ.get('MULTISTART', '12'))
SHORTLIST = 400; ALTERNATIVES = 6; N_SINGLE, N_PAIR = 12, 3; SEED = 20261010; OUTLIER_Q = 0.995
DEV = torch.device('cuda' if torch.cuda.is_available() else 'cpu'); F32 = torch.float32


def log(m): print(f'[{time.strftime("%H:%M:%S")}] panel: {m}', flush=True)


def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()


# ------------------------------------------------------------------------------------------------------------ inputs
def load_national():
    t = {k: np.load(NAT / f'{k}.npy', mmap_mode='r') for k in ('capture_id', 'e', 'n', 'source', 'usable', 'env10', 'geo8', 'q64', 's512', 'n_views')}
    t.update({k: np.load(NAT / f'{k}.npy', allow_pickle=True) for k in ('season', 'year')})          # small; season is a string array
    tab = json.loads((NAT / 'TABLE.json').read_text())
    # National mid-rank percentiles per field (0..1). IQR scaling (the workbench's) is unbounded for zero-inflated, long-tailed fields
    # (water IQR 0.036 against values up to 1; population, elevation), which a D-optimal search exploits; percentiles are bounded.
    border = np.load(NAT / 'border.npz')['border_distance_m']; window_in = border >= 1024.0
    context_root = NAT.parent / 'audit_20261011/temporal_context'
    context_path = context_root / 'contexts.json'
    context_done = json.loads((context_root / 'DONE.json').read_text())
    context_inputs = json.loads((context_root / 'INPUTS.json').read_text())
    context_data = json.loads(context_path.read_text())
    if (context_done['contexts_sha256'] != sha(context_path)
            or context_done['inputs_sha256'] != sha(context_root / 'INPUTS.json')
            or context_inputs['radius_m'] != 1024.0):
        raise ValueError('Temporal actual-coordinate metadata receipt or radius mismatch')
    if context_data['fields'] != tab['env_fields']:
        raise ValueError('Temporal and national environmental field definitions differ')
    context_rows = context_data['rows']
    context_values = np.asarray([[r[k] for k in tab['env_fields']] for r in context_rows], np.float64)
    if not np.isfinite(context_values).all():
        raise ValueError('Temporal exact context contains missing fields; do not silently proxy or impute')
    context_z = np.empty(context_values.shape, np.float32)
    env = np.asarray(t['env10'], np.float64); envz = np.full(env.shape, np.nan, np.float32)
    for j in range(env.shape[1]):
        v = env[:, j]; ok = np.isfinite(v); ref = np.sort(v[ok & window_in])          # reference: complete (Swiss) windows only
        envz[ok, j] = ((np.searchsorted(ref, v[ok], 'left') + np.searchsorted(ref, v[ok], 'right')) / 2 / len(ref)).astype(np.float32)
        cv = context_values[:, j]
        context_z[:, j] = ((np.searchsorted(ref, cv, 'left') + np.searchsorted(ref, cv, 'right')) / 2 / len(ref)).astype(np.float32)
    temporal_context = {r['before_id']: dict(record=r, envz=context_z[i], sha256=context_done['contexts_sha256'])
                        for i, r in enumerate(context_rows)}
    if len(temporal_context) != len(context_rows):
        raise ValueError('Duplicate temporal before-location metadata identity')
    med = iqr = None
    s = t['s512']; n = len(s); mu = np.zeros(512)
    for a in range(0, n, 500000): mu += np.asarray(s[a:a + 500000], np.float64).sum(0)
    mu /= n; norm = np.empty(n, np.float32)
    for a in range(0, n, 500000): norm[a:a + 500000] = np.linalg.norm(np.asarray(s[a:a + 500000], np.float32) - mu, axis=1)
    core = np.isfinite(env[:, [0, 3, 4, 5, 6, 7, 8, 9]]).all(1)
    motorway = np.load(NAT / 'motorway20.npy')
    elig = (np.isin(np.asarray(t['source']), (0, 3)) & (np.asarray(t['usable']) >= USABLE_MIN) & np.isfinite(np.asarray(t['geo8'])).all(1) & core
            & (t['season'].astype(str) == SEASON) & ~motorway & window_in)
    cut = np.quantile(norm[elig], OUTLIER_Q); elig &= norm <= cut
    log(f'national: {len(s)} supported captures; eligible singles {int(elig.sum())} (Google or Apple vehicle panoramas, summer, >= {USABLE_MIN:g} exterior cells, not within 20 m of a motorway/expressway, 1,024 m window inside Switzerland, core metadata, '
        f'profile norm <= {OUTLIER_Q:.3f} quantile {cut:.3f})')
    return dict(t=t, s=s, envz=envz, med=med, iqr=iqr, elig=elig, norm_cut=float(cut), tab=tab, border=border,
                temporal_context=temporal_context)


def instrument():
    from explanatory_axes.multilevel import config as C
    from explanatory_axes.multilevel.store import Store
    from explanatory_axes.multilevel.release_utils import instrument as I
    from explanatory_axes.multilevel.certification import load_certifications
    from mlaxes_local2048_scope_20261007 import install
    load_certifications(); install()
    store = Store(replace(C.generation('mlaxes_20261002'), out=REL, cold=COLD / 'cold', root_cap_bytes=600 << 30))
    key = json.loads((REL / 'release/freeze.json').read_text())['primary']
    state, V, mean, scale, item = I(store, key, 'cpu')
    return state, V, mean


def geo_at(xy, inst, basis):
    from explanatory_axes.multilevel import geo_heads as H
    state, V, mean = inst
    with torch.no_grad():
        f = state.heads.f(torch.as_tensor(np.asarray(xy, float), dtype=torch.float64))
        z, _, _ = H.place_score(state, f, V, mean)
    z = z.cpu().numpy()
    return (z - basis['c']) @ basis['U']


def temporal_bundles(nat, inst, basis, Vq):
    d = json.loads((OPT / 'review/data.json').read_text())
    man = {r['scene_id']: r for r in json.loads((PD / 'sphere_faces/temporal_manifest.json').read_text())['records']}
    crops = OPT / 'temporal/scores'; spheres = PD / 'sphere_scores'
    def score(scene_id):
        r = man[scene_id]; out = {}
        cp = crops / f'{r["asset_key"]}.npz'
        if cp.exists():
            with np.load(cp) as z: sc = z['scores']; sup = z['supported']
            out['crop'] = np.nanmean(sc[sup], 0) if len(sup) else None
        sp = spheres / f'{r["asset_key"]}.npz'
        if sp.exists():
            with np.load(sp) as z: sc = z['scores']; sup = z['supported']
            horiz = [f['face'] for f in r['faces'] if f['pitch'] == 0]
            use = [i for i in sup if i in horiz]
            out['sphere_h'] = np.nanmean(sc[use], 0) if use else None
        return out
    places, rows = [], []
    for p in d['temporal']:
        xy = (p['e'], p['n']); places.append(xy)
        for pr in p['pairs']:
            rows.append(dict(place=len(places) - 1, pair_id=pr['id'], before=p['before']['id'], after=pr['after']['id'], e=p['e'], n=p['n'],
                             municipality=p.get('municipality'), canton=p.get('canton'), before_date=p['before']['date'], after_date=pr['after']['date']))
    g = geo_at(np.asarray(places), inst, basis)
    # Current context at the actual before-location coordinate, shared by both
    # endpoints; it is not an observed historical environmental change.
    # Missing exact contexts are errors, never nearest-capture substitutions.
    keep, score_rejections = [], []
    for r in rows:
        context = nat['temporal_context'][r['before']]
        metadata = context['record']
        if np.hypot(metadata['e'] - r['e'], metadata['n'] - r['n']) > 1e-6:
            raise ValueError('Temporal context coordinate mismatch')
        sb, sa = score(r['before']), score(r['after'])
        primary, reasons = primary_pair_scores(sb, sa)
        if primary is None:
            score_rejections.append(dict(pair_id=r['pair_id'], before=r['before'], after=r['after'], reasons=reasons))
            continue
        src = 'crop'                         # alternative recipes are sensitivity checks, never missing-data replacements
        if not metadata['whole_window_inside_switzerland']: continue          # actual coordinate, exact generalized G1 boundary
        r.update(src=src, score_before=sb[src], score_after=sa[src], alt_before=sb.get('sphere_h'), alt_after=sa.get('sphere_h'),
                 geo=g[r['place']], envz=context['envz'], env_offset_m=0.0,
                 env_context_method='actual before-location coordinate; current 1024 m context shared by endpoints',
                 env_context_sha256=context['sha256'])
        keep.append(r)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'temporal_primary_score_eligibility.json').write_text(json.dumps(dict(
        primary_recipe='corpus_crop', input_pairs=len(rows), pairs_with_valid_primary_scores=len(rows) - len(score_rejections),
        pairs_after_geographic_filter=len(keep), rejected=score_rejections,
        rule='Both endpoints require finite 2112-dimensional primary crop scores; no fallback and no new exterior-cell threshold.'), indent=2) + '\n')
    log(f'temporal primary-score gate: {len(score_rejections)} pairs excluded; no alternative-recipe substitution')
    log(f'temporal: {len(keep)} of {len(rows)} pairs with both endpoints scored and the 1,024 m window in Switzerland ({sum(r["src"] == "crop" for r in keep)} on the corpus view recipe); '
        'actual-coordinate environmental contexts (0 m offset; no proxy fallback)')
    return keep


# --------------------------------------------------------------------------------------------------------- criterion
def env_dist(a, b):
    """RMS of standardized differences over fields finite in both; a (..., 10), b broadcastable."""
    diff = a - b; ok = torch.isfinite(diff); diff = torch.where(ok, diff, torch.zeros_like(diff))
    cnt = ok.sum(-1).clamp(min=1); return torch.sqrt((diff ** 2).sum(-1) / cnt)


def pair_rows(F, within_pairs, n_single):
    """F: dict of tensors for k images (s, q, g, envz), singles first; returns X (k(k-1)/2, 7)."""
    k = F['s'].shape[0]; i, j = torch.triu_indices(k, k, 1, device=F['s'].device)
    dfull2 = ((F['s'][i] - F['s'][j]) ** 2).sum(1); dq2 = ((F['q'][i] - F['q'][j]) ** 2).sum(1)
    dc = torch.sqrt(torch.clamp(dfull2 - dq2, min=0)); dq = torch.sqrt(dq2)
    dg = torch.sqrt(((F['g'][i] - F['g'][j]) ** 2).sum(1)); de = env_dist(F['envz'][i], F['envz'][j])
    w = torch.zeros_like(dc)
    for a, b in within_pairs:
        m = ((i == a) & (j == b)) | ((i == b) & (j == a)); w[m] = 1; dg[m] = 0; de[m] = 0
    mixed = ((i < n_single) & (j >= n_single)).to(dc.dtype)                  # single scene vs before/after endpoint
    return torch.stack([torch.ones_like(dc), dc, dq, dg, de, w, mixed], 1)


def logdet(X):
    M = X.T.double() @ X.double(); s, v = torch.linalg.slogdet(M)
    return float(v) if float(s) > 0 else -np.inf


# ------------------------------------------------------------------------------------------------------------ search
class Panel:
    def __init__(self, singles, pairs): self.singles = list(singles); self.pairs = list(pairs)


def features(panel, C, T):
    """Images: singles first (12), then before/after of each pair; returns F and within-pair index list."""
    s = [C['s'][i] for i in panel.singles]; q = [C['q'][i] for i in panel.singles]; g = [C['g'][i] for i in panel.singles]; e = [C['envz'][i] for i in panel.singles]
    within = []
    for p in panel.pairs:
        r = T[p]; a = len(s)
        for key in ('before', 'after'):
            s.append(r[f'T_s_{key}']); q.append(r[f'T_q_{key}']); g.append(r['T_g']); e.append(r['T_e'])
        within.append((a, a + 1))
    F = {k: torch.stack(v) for k, v in (('s', s), ('q', q), ('g', g), ('envz', e))}
    return F, within


def locations(panel, C, T):
    return np.array([C['xy'][i] for i in panel.singles] + [T[p]['xy'] for p in panel.pairs])


def far_mask(cand_xy, others_xy):
    if len(others_xy) == 0: return torch.ones(len(cand_xy), dtype=torch.bool, device=DEV)
    d2 = ((cand_xy[:, None, :] - torch.as_tensor(others_xy, dtype=torch.float64, device=DEV)[None]) ** 2).sum(-1)
    return (d2 >= MIN_SEP_M ** 2).all(1)


def single_scan(panel, slot, C, T, chunk=262144):
    """log det for every eligible candidate in single slot `slot`; returns (values tensor on CPU)."""
    rest = Panel([x for t, x in enumerate(panel.singles) if t != slot], panel.pairs)
    F, within = features(rest, C, T); X0 = pair_rows(F, within, len(rest.singles)); A = X0.T.double() @ X0.double()
    mixed = (torch.arange(F['s'].shape[0], device=DEV) >= len(rest.singles)).to(F32)
    oth_xy = locations(rest, C, T); out = torch.full((C['n'],), -np.inf, dtype=torch.float64)
    for a in range(0, C['n'], chunk):
        b = min(a + chunk, C['n']); s, q, g, e = C['s'][a:b], C['q'][a:b], C['g'][a:b], C['envz'][a:b]
        dfull2 = torch.cdist(s, F['s']) ** 2; dq = torch.cdist(q, F['q']); dc = torch.sqrt(torch.clamp(dfull2 - dq ** 2, min=0))
        dg = torch.cdist(g, F['g']); de = env_dist(e[:, None, :], F['envz'][None])
        x = torch.stack([torch.ones_like(dc), dc, dq, dg, de, torch.zeros_like(dc), mixed.expand_as(dc)], 2).double()     # (m, 17, 7)
        M = A[None] + torch.einsum('mki,mkj->mij', x, x)
        sgn, val = torch.linalg.slogdet(M); val = torch.where(sgn > 0, val, torch.full_like(val, -np.inf))
        val = torch.where(far_mask(C['xy_t'][a:b], oth_xy), val, torch.full_like(val, -np.inf))
        out[a:b] = val.cpu()
    return out


def pair_scan(panel, slot, C, T):
    vals = np.full(len(T), -np.inf); used_places = {T[p]['place'] for t, p in enumerate(panel.pairs) if t != slot}
    oth = Panel(panel.singles, [p for t, p in enumerate(panel.pairs) if t != slot]); oth_xy = locations(oth, C, T)
    for c in range(len(T)):
        if T[c]['place'] in used_places: continue
        if len(oth_xy) and np.min(np.hypot(*(oth_xy - T[c]['xy']).T)) < MIN_SEP_M: continue
        trial = Panel(panel.singles, [p if t != slot else c for t, p in enumerate(panel.pairs)])
        F, within = features(trial, C, T); vals[c] = logdet(pair_rows(F, within, len(trial.singles)))
    return vals


def exchange(panel, C, T, max_sweeps=12, label=''):
    F, within = features(panel, C, T); cur = logdet(pair_rows(F, within, len(panel.singles)))
    for sweep in range(max_sweeps):
        improved = False
        for slot in range(N_SINGLE):
            vals = single_scan(panel, slot, C, T); best = int(torch.argmax(vals)); v = float(vals[best])
            if v > cur + 1e-9 and best not in panel.singles: panel.singles[slot] = best; cur = v; improved = True
        for slot in range(N_PAIR):
            vals = pair_scan(panel, slot, C, T); best = int(np.argmax(vals)); v = float(vals[best])
            if v > cur + 1e-9: panel.pairs[slot] = best; cur = v; improved = True
        log(f'{label} sweep {sweep + 1}: log det {cur:.4f}')
        if not improved: break
    return panel, cur


def random_panel(C, T, rng):
    for _ in range(1000):
        pairs = []; places = set()
        for c in rng.permutation(len(T)):
            if T[c]['place'] in places: continue
            if pairs and np.min(np.hypot(*(np.array([T[p]['xy'] for p in pairs]) - T[c]['xy']).T)) < MIN_SEP_M: continue
            pairs.append(int(c)); places.add(T[c]['place'])
            if len(pairs) == N_PAIR: break
        singles = []
        xy = [T[p]['xy'] for p in pairs]
        for c in rng.integers(0, C['n'], size=20000):
            if np.min(np.hypot(*(np.array(xy) - C['xy'][c]).T)) >= MIN_SEP_M: singles.append(int(c)); xy.append(C['xy'][c])
            if len(singles) == N_SINGLE: return Panel(singles, pairs)
    raise RuntimeError('could not draw a feasible random panel')


# ----------------------------------------------------------------------------------------------------------- exact
def exact_vectors(capture_ids, nat_ids):
    """Exact full score vectors for given capture_ids from the release shards (row order of the national table = shard order)."""
    pos = np.searchsorted(np.sort(nat_ids), capture_ids)
    order = np.argsort(nat_ids); rows = order[pos]
    sizes = [len(np.load(SH / f'captures_{i:03d}.npz')['capture_id']) for i in range(256)]; offs = np.concatenate([[0], np.cumsum(sizes)])
    out = np.zeros((len(capture_ids), 2112), np.float64)
    for i in np.unique(np.searchsorted(offs, rows, side='right') - 1):
        z = np.load(SH / f'captures_{i:03d}.npz'); m = np.load(str(z['mean_path']), mmap_mode='r')
        sel = np.flatnonzero((rows >= offs[i]) & (rows < offs[i + 1]))
        out[sel] = m[rows[sel] - offs[i]]
        assert np.array_equal(z['capture_id'][rows[sel] - offs[i]], capture_ids[sel])
    return out


def main():
    t0 = time.time(); OUT.mkdir(parents=True, exist_ok=True); rng = np.random.default_rng(SEED)
    nat = load_national(); basis = dict(np.load(NAT / 'geo_basis.npz'))
    fin = json.loads((REL / 'production/final.json').read_text())
    with np.load(fin['models'][fin['primary']]['axes']['axes']) as a: V = a['scene_V']
    Vq = V[2048:, :].T
    inst = instrument()
    # check the exact geographic evaluation against stored predictions for a few national captures
    probe = np.flatnonzero(nat['elig'])[rng.choice(int(nat['elig'].sum()), 8, replace=False)]
    gp = geo_at(np.c_[nat['t']['e'][probe], nat['t']['n'][probe]], inst, basis)
    geo_err = float(np.max(np.abs(gp - np.asarray(nat['t']['geo8'][probe])))); log(f'geographic head check vs stored predictions: max |diff| {geo_err:.2e} (float16 storage)')
    T = temporal_bundles(nat, inst, basis, Vq)
    for r in T:
        for key in ('before', 'after'):
            sc = r[f'score_{key}']; r[f'T_s_{key}'] = torch.as_tensor(sc[:512], dtype=F32, device=DEV); r[f'T_q_{key}'] = torch.as_tensor(sc @ Vq, dtype=F32, device=DEV)
        r['T_g'] = torch.as_tensor(r['geo'], dtype=F32, device=DEV); r['T_e'] = torch.as_tensor(r['envz'], dtype=F32, device=DEV); r['xy'] = np.array([r['e'], r['n']])
    idx = np.flatnonzero(nat['elig'])
    C = dict(n=len(idx), idx=idx, s=torch.as_tensor(np.asarray(nat['s'][idx], np.float32), dtype=F32, device=DEV), q=torch.as_tensor(np.asarray(nat['t']['q64'])[idx], dtype=F32, device=DEV),
             g=torch.as_tensor(np.asarray(nat['t']['geo8'])[idx], dtype=F32, device=DEV), envz=torch.as_tensor(nat['envz'][idx], dtype=F32, device=DEV),
             xy=np.c_[np.asarray(nat['t']['e'])[idx], np.asarray(nat['t']['n'])[idx]])
    C['xy_t'] = torch.as_tensor(C['xy'], dtype=torch.float64, device=DEV)
    log(f'candidates on {DEV}: {C["n"]} singles, {len(T)} pairs; min separation {MIN_SEP_M:g} m; {MULTISTART} starts')
    runs = []
    for k in range(MULTISTART):
        p, v = exchange(random_panel(C, T, rng), C, T, label=f'start {k + 1}'); runs.append((v, Panel(p.singles, p.pairs)))
    runs.sort(key=lambda x: -x[0]); best = runs[0][1]
    log(f'screening optimum log det {runs[0][0]:.4f}; starts: {[round(v, 3) for v, _ in runs]}')
    rnd = []
    for k in range(300):
        p = random_panel(C, T, rng); Fr, wr = features(p, C, T); rnd.append(logdet(pair_rows(Fr, wr, len(p.singles))))
    log(f'random feasible panels (screening features): median {np.median(rnd):.3f}, max {np.max(rnd):.3f}')
    # exact re-scoring: shortlists per single slot from screening, exact full vectors, exchange within the union
    short = set(best.singles)
    for slot in range(N_SINGLE):
        vals = single_scan(best, slot, C, T); short |= set(torch.topk(vals, SHORTLIST).indices.tolist())
    short = np.array(sorted(short)); cap = np.asarray(nat['t']['capture_id'])[C['idx'][short]]
    full = exact_vectors(cap, np.asarray(nat['t']['capture_id']))
    E = dict(n=len(short), idx=C['idx'][short], s=torch.as_tensor(full, dtype=F32, device=DEV), q=torch.as_tensor(full @ Vq, dtype=F32, device=DEV),
             g=C['g'][short], envz=C['envz'][short], xy=C['xy'][short]); E['xy_t'] = torch.as_tensor(E['xy'], dtype=torch.float64, device=DEV)
    for r in T:
        for key in ('before', 'after'):
            r[f'T_s_{key}'] = torch.as_tensor(r[f'score_{key}'], dtype=F32, device=DEV)            # exact: all 2,112 axes
    pos = {int(c): i for i, c in enumerate(short)}
    exact = Panel([pos[c] for c in best.singles], best.pairs)
    exact, v_exact = exchange(exact, E, T, label='exact')
    F, within = features(exact, E, T); X = pair_rows(F, within, len(exact.singles)).cpu().numpy()
    # alternatives per slot (exact), spaced >= MIN_SEP_M from each other
    alts = {}
    for slot in range(N_SINGLE):
        vals = single_scan(exact, slot, E, T).numpy(); order = np.argsort(-vals); chosen = []
        for c in order:
            if not np.isfinite(vals[c]) or c == exact.singles[slot]: continue
            if all(np.hypot(*(E['xy'][c] - E['xy'][o])) >= MIN_SEP_M for o in chosen): chosen.append(int(c))
            if len(chosen) == ALTERNATIVES: break
        alts[f'single_{slot}'] = [dict(capture_id=int(np.asarray(nat['t']['capture_id'])[E['idx'][c]]), delta_logdet=float(vals[c] - v_exact)) for c in chosen]
    temporal_variants = {}
    for slot in range(N_PAIR):
        vals = pair_scan(exact, slot, E, T)
        chosen, variants = ranked_pair_alternatives(vals, T, exact.pairs[slot], MIN_SEP_M, ALTERNATIVES)
        def pair_alternative(c):
            r = T[c]
            return dict(pair_id=r['pair_id'], delta_logdet=float(vals[c] - v_exact), before=r['before'], after=r['after'],
                        e=r['e'], n=r['n'], municipality=r['municipality'], canton=r['canton'])
        alts[f'pair_{slot}'] = [pair_alternative(c) for c in chosen]
        temporal_variants[f'pair_{slot}'] = [pair_alternative(c) for c in variants]
    names = ['intercept', 'd_content', 'd_config', 'd_geo', 'd_env', 'within', 'mixed']
    corr = np.corrcoef(X[:, 1:5].T)
    sel_caps = [int(np.asarray(nat['t']['capture_id'])[E['idx'][c]]) for c in exact.singles]
    rec = dict(objective='pairwise similarity design: max log det(X\'X), X = [1, d_content, d_config, d_geo, d_env, within, mixed] over all 153 image pairs (user 2026-10-10 "Both")',
               log_det_exact=v_exact, log_det_screening=runs[0][0], random_panels_screening=dict(n=len(rnd), median=float(np.median(rnd)), p95=float(np.percentile(rnd, 95)), max=float(np.max(rnd)),
               screening_optimum_exceeds_share=float(np.mean(np.array(rnd) < runs[0][0]))), multistart=[float(v) for v, _ in runs],
               singles=[dict(capture_id=c, e=float(E['xy'][i][0]), n=float(E['xy'][i][1])) for c, i in zip(sel_caps, exact.singles)],
               pairs=[dict(pair_id=T[p]['pair_id'], before=T[p]['before'], after=T[p]['after'], e=T[p]['e'], n=T[p]['n'], municipality=T[p]['municipality'],
                           canton=T[p]['canton'], before_date=T[p]['before_date'], after_date=T[p]['after_date'], score_source=T[p]['src'], env_offset_m=T[p]['env_offset_m'],
                           env_context_method=T[p]['env_context_method'], env_context_sha256=T[p]['env_context_sha256']) for p in exact.pairs],
               predictor_correlations={f'{names[a + 1]}~{names[b + 1]}': float(corr[a, b]) for a in range(4) for b in range(a + 1, 4)},
               predictor_ranges={names[a]: [float(X[:, a].min()), float(X[:, a].max())] for a in range(1, 5)},
               alternatives=alts, temporal_image_variants=temporal_variants,
               alternative_policy='Temporal location alternatives are at least min_sep_m from the proposed place and one another; same-place image variants are listed separately. All conditional scores hold the other panel locations fixed.',
               parameters=dict(profile_sources='google, apple (vehicle panoramas)', usable_min=USABLE_MIN, season='summer (JJA)', motorway_buffer_m=20, min_sep_m=MIN_SEP_M, multistart=MULTISTART, shortlist=SHORTLIST, outlier_quantile=OUTLIER_Q,
               norm_cut=nat['norm_cut'], seed=SEED, env_radius_m=1024, env_scale='national mid-rank percentile per field', screening_axes=512), eligible_singles=int(nat['elig'].sum()), temporal_pairs=len(T),
               geo_head_check_max_abs=geo_err, code_sha256=sha(__file__), seconds=time.time() - t0, finished=time.strftime('%Y-%m-%d %H:%M:%S'))
    (OUT / 'proposal.json').write_text(json.dumps(rec, indent=1)); np.save(OUT / 'pair_design_X.npy', X)
    log(f'done: exact log det {v_exact:.4f}; screening optimum {runs[0][0]:.4f} vs random median {np.median(rnd):.3f}, max {np.max(rnd):.3f}; {time.time() - t0:.0f} s')


if __name__ == '__main__':
    main()
