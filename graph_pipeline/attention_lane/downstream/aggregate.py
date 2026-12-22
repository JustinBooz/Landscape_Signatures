"""Support-aware geographic aggregation adapter (registration section 4). Image-level representations -> units
(adaptive place, lattice blocks, municipality, STL type) with explicit support, three estimands, within-unit
dispersion and a status per unit. Photographic frequency is never population exposure; nothing is interpolated.
"""
import numpy as np
import pandas as pd
from contract import PARTITION, MUNI_KEY, blocks_km, capture_key, capture_year

STATUS = ('empty', 'excluded_only', 'insufficient', 'observed')


def unit_ids(scenes, unit):
    """Unit id per scene row for a named unit."""
    if unit == 'place': return scenes.place.to_numpy(np.int64)
    if unit.startswith('block'):
        km = float(unit.replace('block', '').replace('km', '')); return blocks_km(scenes.lv95_easting, scenes.lv95_northing, km)
    if unit == 'municipality':
        m = pd.read_parquet(MUNI_KEY).set_index('global_index').reindex(scenes.global_index)
        return m.bfs_nummer.fillna(-1).astype(np.int64).to_numpy()
    if unit == 'stl_type': return scenes.stl_type.fillna(-1).astype(np.int64).to_numpy()
    raise ValueError(unit)


def candidate_unit_ids(candidates, unit):
    """Unit id per candidate row (320) for the eligibility denominators; candidates carry place, source and coords only
    through the ledger, so coordinates come from the scenes for eligible rows and from the manifest context otherwise."""
    if unit == 'place': return candidates.place.to_numpy(np.int64)
    return None


def aggregate(feature_df, scenes, candidates, unit, min_captures=3, finer_unit=None):
    """feature_df: one row per image (index global_index) with numeric columns. Returns (unit table, support table)."""
    s = scenes.set_index('global_index').reindex(feature_df.index)
    uid = unit_ids(s.reset_index(), unit)
    cap = capture_key(s.reset_index()).to_numpy(); years = capture_year(s.capture_date)
    fine = unit_ids(s.reset_index(), finer_unit) if finer_unit else None
    rows = []; sup = []
    X = feature_df.to_numpy(float); cols = list(feature_df.columns)
    for u in np.unique(uid):
        m = uid == u; n = int(m.sum())
        caps = pd.Series(cap[m]); cap_w = 1.0 / caps.map(caps.value_counts()).to_numpy(float)   # capture-balanced: each badge total weight 1
        w_img = np.ones(n); w_cap = cap_w / cap_w.sum() * n
        if fine is not None:
            f = pd.Series(fine[m]); w_area = (1.0 / f.map(f.value_counts()).to_numpy(float)); w_area = w_area / w_area.sum() * n
        else: w_area = w_img
        rec = dict(unit=unit, unit_id=int(u), n_images=n, n_captures=int(caps.nunique()), n_providers=int(s.source[m].nunique()),
                   providers=','.join(sorted(s.source[m].unique())), years_min=float(np.nanmin(years[m])) if np.isfinite(years[m]).any() else None,
                   years_max=float(np.nanmax(years[m])) if np.isfinite(years[m]).any() else None, years_distinct=int(len(np.unique(years[m][np.isfinite(years[m])]))),
                   fov_variants=','.join(sorted(s.fov_variant[m].astype(str).unique())), camera_makes=','.join(sorted(s.camera_make[m].fillna('?').astype(str).unique())),
                   status='observed' if caps.nunique() >= min_captures else 'insufficient')
        sup.append(rec)
        for j, c in enumerate(cols):
            x = X[m, j]; ok = np.isfinite(x)
            r = dict(rec, feature=c, n_valid=int(ok.sum()))
            for name, w in (('image_weighted', w_img), ('capture_balanced', w_cap), ('area_oriented', w_area)):
                r[name] = float((x[ok] * w[ok]).sum() / w[ok].sum()) if ok.any() else None
            r['sd'] = float(x[ok].std()) if ok.sum() >= 2 else None; r['min'] = float(x[ok].min()) if ok.any() else None; r['max'] = float(x[ok].max()) if ok.any() else None
            rows.append(r)
    units = pd.DataFrame(rows); support = pd.DataFrame(sup)
    # candidate denominators: units with candidates but no eligible image, and units with none
    if unit == 'place':
        cu = candidate_unit_ids(candidates, unit); cand = pd.Series(cu).value_counts(); elig = pd.Series(cu[candidates.eligible.to_numpy()]).value_counts()
        support = support.set_index('unit_id'); support['n_candidates'] = cand.reindex(support.index).fillna(0).astype(int)
        support['n_eligible'] = elig.reindex(support.index).fillna(0).astype(int); support = support.reset_index()
        missing = [dict(unit=unit, unit_id=int(u), n_images=0, n_candidates=int(cand[u]), n_eligible=0, status='excluded_only') for u in cand.index if u not in set(support.unit_id)]
        support = pd.concat([support, pd.DataFrame(missing)], ignore_index=True)
    return units, support


def eligibility_audit(candidates, scenes):
    """Consequences of the existing rule on the 320 candidates by provider, geography and STL context (denominator = 320)."""
    c = candidates.copy(); c['eligible'] = c.eligible.astype(bool)
    out = {}
    out['by_source'] = c.groupby('source').agg(candidates=('eligible', 'size'), eligible=('eligible', 'sum')).assign(share=lambda d: d.eligible / d.candidates).reset_index().to_dict('records')
    out['by_reason'] = c.eligibility_reason.value_counts().to_dict()
    out['by_direction'] = c.groupby(['direction', 'target_percentile']).agg(candidates=('eligible', 'size'), eligible=('eligible', 'sum')).reset_index().to_dict('records')
    out['U_distribution_by_source'] = {s: d.U.describe()[['min', '25%', '50%', '75%', 'max']].round(1).to_dict() for s, d in c.groupby('source')}
    ok = scenes.set_index('global_index')
    out['eligible_by_stl_type'] = ok.stl_type.value_counts().to_dict()
    out['eligible_by_block25km'] = pd.Series(blocks_km(ok.lv95_easting, ok.lv95_northing, 25)).value_counts().to_dict()
    out['candidate_in_domain'] = int(c.in_domain.sum())
    out['note'] = 'the candidates are pole observations of sixteen directions; exclusion rates are gallery-conditional, not corpus estimates'
    return out
