#!/usr/bin/env python3
"""National candidate table for the human-study panel selector (Claude, 2026-10-10; user: "figure out which sites to study", objective "Both").

One pass over the frozen release's 256 capture shards (observed capture means, float32, and intact-reference place predictions,
float16) for every supported canonical capture (9,570,939):
  s512   leading 512 scene axes of the observed mean (96.4 % of scene variance; screening only, final scores are exact)
  q64    exact configuration coordinates: q = (score @ V^T)[:, 2048:], theta = [content a (2048), configuration q (64)]
  geo8   exact coordinates of the place prediction in its 8-dimensional affine span (the geographic head's predictions have rank 8;
         the basis is fitted on shard 0 and every shard's residual outside it is recorded)
plus location, source, view count, mean exterior-cell retention per capture (views.parquet n_usable) and the ten environmental
fields of the study workbench at 1,024 m (metadata_r1024; definitions of package_study_options_20261009.scalar_metadata).
Outputs: /media/jubooz/DISK_4/study_panel_20261010/national/*.npy + TABLE.json.
"""
import glob, hashlib, json, os, sys, time
from multiprocessing import get_context
from pathlib import Path
import numpy as np, pandas as pd

OUT = Path('/media/jubooz/DISK_4/study_panel_20261010/national'); OUT.mkdir(parents=True, exist_ok=True)
REL = Path('/media/jubooz/EXTERNAL_1/mlaxes_local2048_release_20261007')
SH = REL / 'trials/_release_scores/9cccd25cb95570f75faa3edb8a9c27758342b907a4432e4f9a48af210dd1d475/captures'
META = Path('/media/jubooz/EXTERNAL_3/human_study_options_20261009/metadata_r1024')
K = 512; G = {}
ENV = ['built', 'pre1946_known', 'mean_footprint', 'land_entropy', 'ndvi', 'forest', 'water', 'roads', 'elevation', 'population']


def log(m): print(f'[{time.strftime("%H:%M:%S")}] national_table: {m}', flush=True)


def shard(i):
    z = np.load(SH / f'captures_{i:03d}.npz'); ids = z['capture_id']
    m = np.load(str(z['mean_path']), mmap_mode='r'); m = np.asarray(m, np.float64)
    p = np.load(SH / f'captures_{i:03d}.place.npz'); assert np.array_equal(p['capture_id'], ids)
    g = p['scores'].astype(np.float64) - G['c']
    z8 = g @ G['U']; resid = float(np.max(np.linalg.norm(g - z8 @ G['U'].T, axis=1))) if len(g) else 0.0
    q = m @ G['Vq']
    return i, ids, m[:, :K].astype(np.float16), q.astype(np.float32), z8.astype(np.float32), resid, float(np.max(np.abs(m)))


def main():
    t0 = time.time()
    fin = json.loads((REL / 'production/final.json').read_text())
    with np.load(fin['models'][fin['primary']]['axes']['axes']) as a: V = a['scene_V']
    G['Vq'] = V[2048:, :].T.copy()                                   # score @ V^T[:, 2048:]
    p0 = np.load(SH / 'captures_000.place.npz')['scores'].astype(np.float64)
    c = p0.mean(0); _, s, vt = np.linalg.svd(p0 - c, full_matrices=False)
    share = np.cumsum(s ** 2) / np.sum(s ** 2); G['c'] = c; G['U'] = vt[:8].T.copy()
    log(f'geographic span: cumulative share at 8 = {share[7]:.12f}, at 9 = {share[8]:.12f}')
    n = sum(len(np.load(SH / f'captures_{i:03d}.npz')['capture_id']) for i in range(256)); log(f'{n} captures in 256 shards')
    mm = {k: np.lib.format.open_memmap(OUT / f'{k}.npy', 'w+', dt, shape) for k, dt, shape in
          (('s512', np.float16, (n, K)), ('q64', np.float32, (n, 64)), ('geo8', np.float32, (n, 8)), ('capture_id', np.int64, (n,)))}
    offs = {}; o = 0
    for i in range(256): offs[i] = o; o += len(np.load(SH / f'captures_{i:03d}.npz')['capture_id'])
    resid = []
    with get_context('fork').Pool(int(os.environ.get('TABLE_WORKERS', '8'))) as pool:
        for j, (i, ids, s512, q, z8, r, mx) in enumerate(pool.imap_unordered(shard, range(256))):
            a = offs[i]; b = a + len(ids)
            mm['capture_id'][a:b] = ids; mm['s512'][a:b] = s512; mm['q64'][a:b] = q; mm['geo8'][a:b] = z8; resid.append(r)
            if j % 32 == 0: log(f'{j + 1}/256 shards ({time.time() - t0:.0f} s)')
    for v in mm.values(): v.flush()
    ids = np.asarray(mm['capture_id'])
    loc = pd.read_parquet(REL / 'release/places/capture_locations.parquet',
                          columns=['capture_id', 'capture_e', 'capture_n', 'source_code', 'n_supported_views', 'season', 'year',
                                   'identity_stratum', 'independent_support_eligible', 'coord_discrepancy_m']).set_index('capture_id').loc[ids]
    views = pd.read_parquet(REL / 'views.parquet', columns=['capture_id', 'n_usable'])
    usable = views.groupby('capture_id').n_usable.mean().reindex(ids).to_numpy(np.float32)
    parts = sorted(glob.glob(str(META / 'part-*.parquet')))
    cols = ['capture_id', 'building_union_cover_fraction_estimate', 'building_known_period_record_area_share_estimate',
            'building_period_8011_record_area_share_estimate', 'building_period_8012_record_area_share_estimate',
            'building_full_record_area_mean_m2_centre_allocation', 'landuse_AS72_entropy', 'ndvi_mean', 'forest_cover_fraction_estimate',
            'water_cover_fraction_estimate', 'road_source_group_union_length_m_per_ha_estimate', 'terrain_elevation_mean_m',
            'population_BBTOT_reported_density_per_ha_cell_centre_estimate']
    md = pd.concat([pd.read_parquet(p, columns=cols) for p in parts]).drop_duplicates('capture_id').set_index('capture_id').reindex(ids)
    known = md.building_known_period_record_area_share_estimate.to_numpy()
    pre = md.building_period_8011_record_area_share_estimate.to_numpy() + md.building_period_8012_record_area_share_estimate.to_numpy()
    with np.errstate(divide='ignore', invalid='ignore'): pre_known = np.where(known > 0, pre / known, np.nan)
    env = np.stack([md.building_union_cover_fraction_estimate.to_numpy(), pre_known, md.building_full_record_area_mean_m2_centre_allocation.to_numpy(),
                    md.landuse_AS72_entropy.to_numpy(), md.ndvi_mean.to_numpy(), md.forest_cover_fraction_estimate.to_numpy(),
                    md.water_cover_fraction_estimate.to_numpy(), md.road_source_group_union_length_m_per_ha_estimate.to_numpy(),
                    md.terrain_elevation_mean_m.to_numpy(), md.population_BBTOT_reported_density_per_ha_cell_centre_estimate.to_numpy()], 1).astype(np.float32)
    q1, q3 = np.nanpercentile(env, 25, axis=0), np.nanpercentile(env, 75, axis=0)
    for k, arr in (('e', loc.capture_e.to_numpy(np.float64)), ('n', loc.capture_n.to_numpy(np.float64)), ('source', loc.source_code.to_numpy(np.int8)),
                   ('n_views', loc.n_supported_views.to_numpy(np.int16)), ('usable', usable), ('env10', env),
                   ('independent', loc.independent_support_eligible.to_numpy(bool)), ('coord_discrepancy', loc.coord_discrepancy_m.to_numpy(np.float32)),
                   ('season', loc.season.astype(str).to_numpy()), ('year', loc.year.to_numpy())):
        np.save(OUT / f'{k}.npy', arr)
    np.savez(OUT / 'geo_basis.npz', c=G['c'], U=G['U'], share=share)
    rec = dict(captures=int(n), screening_axes=K, screening_variance_share=None, geographic_span_share_at_8=float(share[7]),
               geographic_max_residual_outside_span=float(max(resid)), env_fields=ENV, env_q1=q1.tolist(), env_q3=q3.tolist(),
               env_missing_share=np.isnan(env).mean(0).round(4).tolist(),
               panoramic_sources='0 google, 1 mapillary_pano, 2 mapillary_pano_ch, 3 apple (schema.PANORAMA_SOURCES)',
               code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), seconds=time.time() - t0, finished=time.strftime('%Y-%m-%d %H:%M:%S'))
    (OUT / 'TABLE.json').write_text(json.dumps(rec, indent=1)); log(f'done in {time.time() - t0:.0f} s; geographic residual {max(resid):.2e}')


if __name__ == '__main__':
    main()
