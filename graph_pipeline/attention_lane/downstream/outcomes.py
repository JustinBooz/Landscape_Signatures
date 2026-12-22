"""Outcomes for the incremental-usefulness evaluation and their support audit (registration section 5).

Independent of the imagery: camera-location geodata (swissTLM3D / swissALTI3D / GWR), biogeographic region, LABES 2020
municipal element shares. Not independent: the existing 256 directions (same atoms) and the gallery direction / pole
(selection variable); both are reconstruction targets only. No perceptual outcome exists; none is fabricated.
"""
import json
import numpy as np
import pandas as pd
import pyarrow.dataset as ds
from contract import (SCORES, ELIGIBLE, DIRECTIONS, GEODATA, MUNI_KEY, LABES_MUNI, LABES_ITEMS, blocks_km, sha_file)

GEODATA_NUMERIC = {
    'elevation_m': ('elevation_m', None), 'slope_deg': ('slope_deg', None),
    'log1p_building_density_250m': ('building_density_250m', 'log1p'), 'log1p_road_density_250m': ('road_density_250m', 'log1p'),
    'log1p_nearest_building_distance_m': ('nearest_building_distance_m', 'log1p'),
    'log1p_nearest_forest_distance_m': ('nearest_forest_distance_m', 'log1p'),
    'log1p_nearest_water_distance_m': ('nearest_water_distance_m', 'log1p'),
    'log1p_nearest_settlement_distance_m': ('nearest_settlement_distance_m', 'log1p')}
MIN_GROUPS = 20
MIN_CLASS_PER_TRAIN_FOLD = 5


def geodata(images):
    d = ds.dataset(str(GEODATA), format='parquet')
    t = d.to_table(filter=ds.field('global_index').isin([int(x) for x in images])).to_pandas().set_index('global_index')
    t = t.reindex(images)
    out = pd.DataFrame(index=images)
    for name, (col, tr) in GEODATA_NUMERIC.items():
        v = t[col].to_numpy(float)
        out[name] = np.log1p(np.clip(v, 0, None)) if tr == 'log1p' else v
    prov = dict(path=str(GEODATA), sha256_provenance_note=str(GEODATA.with_name('geodata_enriched.UID_KEYED.provenance.txt')),
                join='global_index', rows_joined=int(t.index.notna().sum()),
                sources='swissTLM3D roads / buildings / land cover / water, swissALTI3D terrain, GWR buildings; camera-location covariates',
                independence='independent of the imagery; describe the camera location, not the visible scene')
    return out, prov


def biogeo(images):
    m = pd.read_parquet(MUNI_KEY).set_index('global_index').reindex(images)
    y = m.biogreg_c6.astype('Int64'); arr = np.array([None if pd.isna(v) else f'region_{int(v)}' for v in y], dtype=object)   # string classes; None = no municipality
    return pd.DataFrame({'biogeo_6': arr}, index=images), dict(path=str(MUNI_KEY), field='biogreg_c6',
        note='BAFU biogeographic regions (older 7-code copy in the LABES_36 gdb); served earlier as an atlas covariate (characterization only)')


def axes(images, n=256):
    elig = np.load(ELIGIBLE, mmap_mode='r'); compact = np.full(len(elig), -1, np.int64); compact[np.asarray(elig)] = np.arange(int(np.asarray(elig).sum()))
    ci = compact[np.asarray(images, int)]
    if (ci < 0).any(): raise ValueError('gallery image outside the eligible score population')
    m = np.load(SCORES / 'mean.npy', mmap_mode='r'); raw = np.asarray(m[np.sort(ci)]).astype(np.float32)
    raw = raw[np.argsort(np.argsort(ci))]
    d = pd.read_parquet(DIRECTIONS).set_index('direction'); mu = d.loc[1:n, 'mean'].to_numpy(np.float32); sd = d.loc[1:n, 'std'].to_numpy(np.float32) + 1e-9
    z = (raw[:, :n] - mu) / sd
    cols = [f'd{k + 1}' for k in range(n)]
    return pd.DataFrame(z, index=images, columns=cols), dict(path=str(SCORES / 'mean.npy'), directions=str(DIRECTIONS),
        transform='z-scored by the release per-direction mean / sd (published constants, not fold-dependent)',
        independence='NOT independent: the same atoms as the composition; reconstruction / interpretation target only')


def direction_pole(candidates, images):
    c = candidates.set_index('global_index').reindex(images)
    return pd.DataFrame({'direction': c.direction.to_numpy(), 'pole': c.target_percentile.to_numpy(), 'label': c.label.to_numpy()}, index=images), \
        dict(note='selection variable of the gallery; reconstruction only, never independent validation')


LABES_PRIMARY = ('f30009', 'f30004', 'f30014', 'f30005', 'f30019')   # fixed by prior national evidence (Amendment 2), never by this data


def labes(images, min_respondents=5, min_images=30):
    m = pd.read_parquet(MUNI_KEY).set_index('global_index').reindex(images)
    lab = pd.read_parquet(LABES_MUNI).set_index('bfs'); items = json.load(open(LABES_ITEMS))['items']
    bfs = m.bfs_nummer.astype('Int64')
    have = bfs.notna() & bfs.isin(lab.index)
    n_resp = pd.Series(np.nan, index=images, dtype=float); n_resp[have] = lab.loc[bfs[have].astype(int), 'n_answering'].to_numpy(float)
    ok = have & (n_resp >= min_respondents)
    out = pd.DataFrame(index=images)
    for e in [k for k in items if k != 'f30021']:
        v = pd.Series(np.nan, index=images, dtype=float); v[have] = lab.loc[bfs[have].astype(int), e].to_numpy(float); v[~ok] = np.nan; out['labes_' + e] = v   # only municipalities with >= min_respondents
    support = dict(images_with_municipality=int(bfs.notna().sum()), images_in_surveyed_municipalities=int(have.sum()),
                   municipalities=int(bfs[have].nunique()), respondents_per_municipality_median=float(np.nanmedian(n_resp[have])) if have.any() else None,
                   images_with_ge_min_respondents=int(ok.sum()), min_respondents=min_respondents, min_images=min_images,
                   supported=bool(ok.sum() >= min_images),
                   reason='' if ok.sum() >= min_images else f'{int(ok.sum())} images in municipalities with >= {min_respondents} respondents; fewer than {min_images}')
    return out, dict(path=str(LABES_MUNI), items=items, independence='independent; municipal association, not perception of a photograph', support=support)


def audit_outcome(y, groups, task):
    """Support audit for one outcome: returns (supported, reason, stats)."""
    y = np.asarray(y); groups = np.asarray(groups)
    if task == 'regression':
        yv = y.astype(float); ok = np.isfinite(yv)
    else:
        ok = np.array([v is not None and not (isinstance(v, float) and np.isnan(v)) for v in y])
    n = int(ok.sum()); miss = 1 - n / len(y)
    ng = int(len(np.unique(groups[ok])))
    stats = dict(n=n, missing_share=float(miss), groups=ng)
    if n == 0: return False, 'no observed outcome values', stats
    if miss > 0.2: return False, f'missing share {miss:.2f} > 0.2', stats
    if ng < MIN_GROUPS: return False, f'{ng} independent groups < {MIN_GROUPS}', stats
    if task == 'regression':
        if np.nanstd(yv[ok]) == 0: return False, 'constant target', stats
        stats['sd'] = float(np.nanstd(yv[ok]))
    else:
        vc = pd.Series(y[ok]).value_counts(); stats['classes'] = {str(k): int(v) for k, v in vc.items()}
        if len(vc) < 2: return False, 'single class', stats
        # every class must be able to hold >= MIN_CLASS_PER_TRAIN_FOLD members in every training fold (4/5 of the data)
        if (vc * 0.8 < MIN_CLASS_PER_TRAIN_FOLD).any():
            return False, f'a class has fewer than {MIN_CLASS_PER_TRAIN_FOLD} members per training fold: {stats["classes"]}', stats
    return True, '', stats
