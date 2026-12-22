#!/usr/bin/env python3
# WITHDRAWN 2026-10-07 17:00 (user): not part of the deliverable; site selection is built afterwards on the delivered model. Kept only as a record of what was tried; do not run.
"""18 study locations from the delivered two-component model (objective and rules: outputs/human_study_20261001/
site_selection_objective_20261007.md, recorded before any selection). Consumes only release outputs by identity:
release/scores.json (observed capture means), release/places/{places.json, capture_locations.parquet, *.place.npz
(predicted profiles), cross_axis.npz}, production/axes (scene_scale, scene_variance), release/language.json (terms).

Design: 9 matched contrast pairs along the leading eigen-directions of the predicted-profile covariance over candidate
places; candidates are panorama-source capture locations with >= 3 distinct verified corroboration groups within 250 m
whose observed profile agrees with the prediction; spacing >= 5 km; three replacements per place. Everything the
objective lists as evidence is written per place. --selftest runs the whole path on synthetic data.
"""
import argparse, json, math, time
from pathlib import Path
import numpy as np, pandas as pd
from scipy.spatial import cKDTree
ROOT = Path(__file__).resolve().parents[2]
OUT_DEFAULT = Path('/media/jubooz/EXTERNAL_1/mlaxes_local2048_release_20261007')
RADII = (100., 250., 500.); MIN_GROUPS = 3; SPACING_M = 5000.; PAIRS = 9; REPLACEMENTS = 3; MATCH_TAU = 0.5
N_AXES_TARGET = 24


def log(m): print(f'[{time.strftime("%H:%M:%S")}] sites: {m}', flush=True)


def leading_axes(axes_npz, n_target):
    with np.load(axes_npz) as a:
        var = np.asarray(a['scene_variance'], float); scale = np.asarray(a['scene_scale'], float)
    order = np.argsort(-var)
    keep = [int(i) for i in order if scale[i] > 0][:n_target]
    return keep, scale


def load_observed(scores_json, axes):
    """Observed capture means on the chosen axes, from the release's capture shards (one pass, columns only)."""
    rec = json.loads(Path(scores_json).read_text()); ids = []; vals = []
    for p in rec['capture_shards']:
        with np.load(p) as z:
            cap = z['capture_id'].copy(); mean = np.load(str(z['mean_path']), mmap_mode='r')
        ids.append(cap); vals.append(np.asarray(mean[:, axes], np.float32))
    return np.concatenate(ids), np.concatenate(vals)


def load_predicted(places_json, axes):
    man = json.loads(Path(places_json).read_text()); ids = []; vals = []
    for p in man['place_predictions']:
        with np.load(p) as z:
            ids.append(z['capture_id'].copy()); vals.append(np.asarray(z['scores'][:, axes], np.float32))
    if not ids: return None, None
    return np.concatenate(ids), np.concatenate(vals)


def neighborhoods(meta, obs_by_cap, pred_by_cap, anchors, radii):
    """Observed profile o_r(x) over distinct verified corroboration groups (anchor group and occasion excluded), support s."""
    xy = meta[['capture_e', 'capture_n']].to_numpy(float); ok = np.isfinite(xy).all(1)
    tree = cKDTree(xy[ok]); idx_ok = np.flatnonzero(ok)
    cap = meta.capture_id.to_numpy(); grp = meta.corroboration_key.astype('string').to_numpy(); occ = meta.occasion_key.astype('string').to_numpy()
    out = []
    for a in anchors:
        ax, ay = xy[a]; row = dict(anchor=int(a))
        if not np.isfinite(ax):
            out.append(None); continue
        near = idx_ok[tree.query_ball_point([ax, ay], max(radii))]
        d = np.hypot(xy[near, 0] - ax, xy[near, 1] - ay)
        keep = (near != a) & ~pd.isna(grp[near]) & (grp[near] != grp[a]) & ((pd.isna(occ[near])) | (occ[near] != occ[a]))
        near, d = near[keep], d[keep]
        for r in radii:
            sel = near[d <= r]; g = grp[sel]; ug = pd.unique(g)
            prof = None
            if len(ug) >= 1:
                means = np.stack([obs_by_cap[sel[g == u]].mean(0) for u in ug]); prof = means.mean(0)
            row[f's_{int(r)}'] = int(len(ug)); row[f'n_{int(r)}'] = int(len(sel)); row[f'o_{int(r)}'] = prof
            row[f'src_{int(r)}'] = {str(k): int(v) for k, v in meta.source_code.iloc[sel].value_counts().items()}
            row[f'season_{int(r)}'] = {str(k): int(v) for k, v in meta.season.iloc[sel].value_counts().items()}
        out.append(row)
    return out


def select_pairs(P, cand_idx, xy, support, agreement, n_pairs, tau, spacing, replacements):
    """9 contrast pairs along the leading eigen-directions of cov(P); matched off-direction; spacing; replacements."""
    Pc = P - P.mean(0); C = Pc.T @ Pc / max(1, len(P) - 1); w, U = np.linalg.eigh(C); U = U[:, np.argsort(-w)]
    sd = np.sqrt(np.maximum(np.var(Pc, 0), 1e-12))
    chosen = []; used_xy = []; pairs = []
    def far(i): return all(math.hypot(xy[i, 0] - x, xy[i, 1] - y) >= spacing for x, y in used_xy)
    for k in range(min(n_pairs, P.shape[1])):
        u = U[:, k]; proj = Pc @ u; Pperp = Pc - np.outer(proj, u)
        order = np.argsort(proj); lo = [i for i in order[:400] if far(i)]; hi = [i for i in order[::-1][:400] if far(i)]
        best = None
        for i in lo:
            for j in hi:
                if math.hypot(xy[i, 0] - xy[j, 0], xy[i, 1] - xy[j, 1]) < spacing: continue
                mismatch = np.linalg.norm((Pperp[i] - Pperp[j]) / sd)
                if mismatch > tau * math.sqrt(P.shape[1]): continue
                score = (proj[j] - proj[i]) - 0.1 * mismatch + 0.01 * (support[i] + support[j]) - 0.1 * (agreement[i] + agreement[j])
                if best is None or score > best[0]: best = (score, i, j, mismatch)
        if best is None:
            pairs.append(dict(direction=k, status='no pair satisfies matching + spacing', candidates=[])); continue
        _, i, j, mm = best
        reps_i = [x for x in lo if x != i and math.hypot(xy[x, 0] - xy[j, 0], xy[x, 1] - xy[j, 1]) >= spacing][:replacements]
        reps_j = [x for x in hi if x != j and math.hypot(xy[x, 0] - xy[i, 0], xy[x, 1] - xy[i, 1]) >= spacing][:replacements]
        used_xy += [tuple(xy[i]), tuple(xy[j])]
        pairs.append(dict(direction=k, eigenvalue=float(w[np.argsort(-w)][k]), u=u.tolist(), low=int(i), high=int(j),
                          contrast=float(proj[j] - proj[i]), off_direction_mismatch=float(mm), replacements_low=[int(x) for x in reps_i],
                          replacements_high=[int(x) for x in reps_j]))
    return pairs, U, w[np.argsort(-w)]


def run(out, release, n_axes, selftest=None):
    out.mkdir(parents=True, exist_ok=True)
    if selftest is not None:
        meta, obs_ids, obs, pred_ids, pred, axes, scale = selftest
    else:
        axes, scale = leading_axes(json.loads((release / 'production' / 'final.json').read_text())['models'][json.loads((release / 'release' / 'freeze.json').read_text())['primary']]['axes']['axes'], n_axes)
        obs_ids, obs = load_observed(release / 'release' / 'scores.json', axes)
        pred_ids, pred = load_predicted(release / 'release' / 'places' / 'places.json', axes)
        meta = pd.read_parquet(release / 'release' / 'places' / 'capture_locations.parquet')
    assert pred is not None, 'no place predictions: the release instrument carries no geographic head'
    meta = meta.set_index('capture_id', drop=False).loc[np.intersect1d(np.intersect1d(obs_ids, pred_ids), meta.capture_id.to_numpy())].reset_index(drop=True)
    o = pd.Series(np.arange(len(obs_ids)), index=obs_ids).loc[meta.capture_id].to_numpy(); p = pd.Series(np.arange(len(pred_ids)), index=pred_ids).loc[meta.capture_id].to_numpy()
    obs = obs[o] / scale[axes]; pred = pred[p] / scale[axes]
    log(f'{len(meta)} supported captures with observed + predicted profiles on {len(axes)} leading axes')
    from explanatory_axes.multilevel import identity as I
    pano = meta.source_code.isin(list(map(int, I.PANO_CODES))).to_numpy()
    anchors = np.flatnonzero(pano & np.isfinite(meta.capture_e.to_numpy()))
    log(f'{len(anchors)} panorama-source anchors; computing neighborhoods at {RADII} m')
    nb = neighborhoods(meta, obs, pred, anchors, RADII)
    resid_sd = np.sqrt(np.maximum(np.nanvar(pred - obs, 0), 1e-12))     # fallback error scale (calibrated envelope when available)
    rows = []
    for a, r in zip(anchors, nb):
        if r is None or r['o_250'] is None or r['s_250'] < MIN_GROUPS or any(r[f'o_{int(x)}'] is None for x in RADII): continue
        agree = float(np.max(np.abs(pred[a] - r['o_250']) / resid_sd))
        rows.append(dict(anchor=int(a), capture_id=int(meta.capture_id.iloc[a]), e=float(meta.capture_e.iloc[a]), n=float(meta.capture_n.iloc[a]),
                         support=int(r['s_250']), agreement=agree, nb=r))
    cand = [r for r in rows if r['agreement'] <= 1.0]
    log(f'{len(rows)} anchors with >= {MIN_GROUPS} corroborating groups at 250 m; {len(cand)} agree with the prediction within the error scale')
    if len(cand) < 2 * PAIRS: cand = sorted(rows, key=lambda r: r['agreement'])[:max(2 * PAIRS * 20, len(cand))]
    idx = np.array([r['anchor'] for r in cand]); P = pred[idx]; xy = meta[['capture_e', 'capture_n']].to_numpy(float)[idx]
    pairs, U, w = select_pairs(P, idx, xy, np.array([r['support'] for r in cand]), np.array([r['agreement'] for r in cand]), PAIRS, MATCH_TAU, SPACING_M, REPLACEMENTS)
    def place(ci):
        r = cand[ci]; a = r['anchor']; m = meta.iloc[a]
        return dict(capture_id=r['capture_id'], easting=r['e'], northing=r['n'], source_code=int(m.source_code), season=str(m.season), year=int(m.year) if pd.notna(m.year) else None,
                    support_groups_250=r['support'], agreement_max_abs_over_scale=r['agreement'],
                    predicted_profile=(pred[a] * scale[axes]).tolist(), observed_profile_250=(np.asarray(r['nb']['o_250']) * scale[axes]).tolist(),
                    neighborhood={f'{int(x)}m': dict(groups=r['nb'][f's_{int(x)}'], captures=r['nb'][f'n_{int(x)}'], sources=r['nb'][f'src_{int(x)}'], seasons=r['nb'][f'season_{int(x)}']) for x in RADII})
    result = dict(status='PROPOSED under the recorded objective; not frozen', objective='outputs/human_study_20261001/site_selection_objective_20261007.md',
                  axes=[int(a) for a in axes], scene_scale=scale[axes].tolist(), error_scale='per-axis sd of predicted - observed over candidates (fallback; calibrated envelope when available)',
                  candidates=len(cand), eigenvalues=w[:PAIRS].tolist(),
                  pairs=[dict(direction=pq['direction'], status=pq.get('status', 'selected'), contrast=pq.get('contrast'), off_direction_mismatch=pq.get('off_direction_mismatch'),
                              direction_vector=pq.get('u'), low=place(pq['low']) if 'low' in pq else None, high=place(pq['high']) if 'high' in pq else None,
                              replacements_low=[place(x) for x in pq.get('replacements_low', [])], replacements_high=[place(x) for x in pq.get('replacements_high', [])]) for pq in pairs])
    (out / 'sites_18.json').write_text(json.dumps(result, indent=1))
    flat = [dict(pair=pq['direction'], role=role, **{k: v for k, v in pl.items() if k not in ('predicted_profile', 'observed_profile_250', 'neighborhood')})
            for pq in result['pairs'] for role, pl in (('low', pq['low']), ('high', pq['high'])) if pl]
    pd.DataFrame(flat).to_csv(out / 'sites_18.csv', index=False)
    log(f'{sum(1 for pq in result["pairs"] if pq["status"] == "selected")} pairs selected; written to {out}')
    return result


def selftest():
    rng = np.random.default_rng(1); n = 20000; K = 8
    xy = np.column_stack([rng.uniform(2.5e6, 2.8e6, n), rng.uniform(1.08e6, 1.3e6, n)])
    field = np.stack([np.sin(xy[:, 0] / 3e4 + k) + np.cos(xy[:, 1] / 2e4 - k) for k in range(K)], 1)
    pred = field.astype(np.float32); obs = (field + rng.normal(0, .3, (n, K))).astype(np.float32)
    meta = pd.DataFrame(dict(capture_id=np.arange(n), capture_key=np.arange(n).astype(str), capture_e=xy[:, 0], capture_n=xy[:, 1], source_code=rng.integers(0, 4, n), season=rng.choice(['w', 's'], n), year=2022,
                             group_id=rng.integers(0, 4000, n), identity_stratum=0, sequence_id=rng.integers(1, 3000, n).astype(str)))
    from explanatory_axes.multilevel import occasions as O, identity as I
    ev = O.evidence(meta); meta['occasion_key'] = ev.occasion_key; meta['corroboration_key'] = ev.corroboration_key
    meta['source_code'] = np.where(rng.random(n) < .5, int(I.PANO_CODES[0]), 99)
    axes = list(range(K)); scale = np.ones(K)
    return meta, np.arange(n), obs, np.arange(n), pred, axes, scale


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--release', default=str(OUT_DEFAULT)); ap.add_argument('--out', default=str(ROOT / 'outputs/human_study_20261001/sites_from_release_20261007'))
    ap.add_argument('--axes', type=int, default=N_AXES_TARGET); ap.add_argument('--selftest', action='store_true')
    a = ap.parse_args()
    import sys; sys.path.insert(0, str(ROOT / 'graph_pipeline'))
    if a.selftest:
        import tempfile; run(Path(tempfile.mkdtemp()), None, 8, selftest=selftest())
    else:
        run(Path(a.out), Path(a.release), a.axes)
