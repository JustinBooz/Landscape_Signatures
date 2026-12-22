#!/usr/bin/env python3
"""Prepare the entire scored capture universe; no nominee or pattern filter.

Reuses frozen measurements. Does not fit, rediscover patterns, decode imagery,
rank sites, or resume the superseded 3,461-pattern scan.
"""
import os
for key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[key] = '2'
import json
from pathlib import Path
from datetime import datetime, timezone
import numpy as np
import pyarrow.parquet as pq
from bs4 import BeautifulSoup
from human_study_full_population_20261014 import NAT, ROOT, save, sha
from human_study_reselection_context_20261013 import PREPARED

OUT = ROOT / 'outputs/human_study_20261001/full_database_sets_20261014'
DATA = Path('/media/jubooz/EXTERNAL_2/human_study_full_database_sets_20261014')

def main():
    OUT.mkdir(parents=True, exist_ok=True); DATA.mkdir(parents=True, exist_ok=True)
    if (OUT/'PREPARED.json').exists():
        print('Existing completed preparation retained', flush=True); return
    ids = np.load(NAT/'capture_id.npy', mmap_mode='r'); total = len(ids)
    lookup = np.full(9_945_391, -1, np.int32); lookup[ids] = np.arange(total, dtype=np.int32)
    assert np.count_nonzero(lookup >= 0) == total
    np.save(DATA/'capture_to_national_row.npy', lookup)
    env = np.load(NAT/'env10.npy', mmap_mode='r'); border = np.load(NAT/'border.npz')
    spatial = border['inside'] & (border['border_distance_m'] >= 1024)
    finite = np.isfinite(env).all(1)
    np.save(DATA/'swiss_window_eligible.npy', spatial)
    np.save(DATA/'environment_complete.npy', finite)
    erank = np.lib.format.open_memmap(DATA/'environment_rank10.npy', mode='w+', dtype='float32', shape=env.shape)
    fields = json.loads((NAT/'TABLE.json').read_text())['env_fields']; missing = {}
    for j, name in enumerate(fields):
        ref = np.sort(env[spatial & np.isfinite(env[:, j]), j])
        for start in range(0, total, 262144):
            stop = min(total, start+262144); v = env[start:stop, j]
            erank[start:stop, j] = (np.searchsorted(ref, v, 'left') + np.searchsorted(ref, v, 'right')) / (2*len(ref))
            erank[start:stop, j][~np.isfinite(v)] = np.nan
        erank.flush()
        missing[name] = int((spatial & ~np.isfinite(env[:, j])).sum())
        save(OUT/'PREPARATION_PROGRESS.json', dict(stage='full_population_environment_ranks', fields_done=j+1, fields_total=10, captures=total))
        print('ranked', name, flush=True)
    source_record = json.loads((ROOT/'outputs/human_study_20261001/urban_revision_20261014/BFS_EDGE_CONTEXT.json').read_text())['source']
    assert sha(source_record['path']) == source_record['sha256']
    soup = BeautifulSoup(Path(source_record['path']).read_text(), 'html.parser')
    typology = {}
    for row in soup.select('tbody tr'):
        cells = row.select('td')
        if len(cells) != 11: continue
        def value(i):
            span = cells[i].find('span')
            return dict(code=cells[i].get_text(strip=True), label=span.get('title') if span else None)
        typology[int(cells[1].get_text(strip=True))] = dict(name=cells[2].get_text(strip=True), municipality_type9=value(9), urban_rural=value(8), urban_character=value(7))
    save(OUT/'BFS_TYPOLOGY_SOURCE.json', dict(source=source_record, municipalities=typology, scope='Municipality context only; exact photographic morphology remains separately reviewed. 2025 canonical municipality IDs joined to 2026 table; unresolved IDs remain unknown.'))
    codes = np.full(total, -1, np.int16); bfs = np.full(total, -1, np.int32)
    seen = np.zeros(total, bool); parts = sorted((PREPARED/'captures').glob('part-*.parquet'))
    for part_no, path in enumerate(parts):
        table = pq.read_table(path, columns=['capture_id', 'municipality_bfs_2025'])
        cid = table['capture_id'].to_numpy(); ix = lookup[cid]; keep = ix >= 0; ix = ix[keep]
        raw = table['municipality_bfs_2025'].to_numpy()[keep]
        raw = np.where(np.isfinite(raw), raw, -1).astype(np.int32)
        assert not seen[ix].any(); seen[ix] = True; bfs[ix] = raw
        for n in np.unique(raw):
            record = typology.get(int(n))
            if record: codes[ix[raw == n]] = int(record['municipality_type9']['code'])
        if (part_no+1) % 25 == 0: print('municipality parts', part_no+1, '/', len(parts), flush=True)
    assert seen.all()
    np.save(DATA/'municipality_bfs.npy', bfs); np.save(DATA/'municipality_type9.npy', codes)
    # Municipality codes annotate every capture, never nominate or remove one.
    record = dict(complete=True, completed_at=datetime.now(timezone.utc).isoformat(),
        canonical_capture_records=9_945_391, scored_captures=total,
        canonical_without_frozen_scores=9_945_391-total,
        swiss_window_eligible=int(spatial.sum()), outside_adopted_swiss_window=int((~spatial).sum()),
        eligible_complete_environment=int((spatial & finite).sum()),
        eligible_missing_environment=int((spatial & ~finite).sum()), missing_by_field=missing,
        missing_measurements_preserved=True, missing_values_imputed=False,
        full_population_typology_counts={str(v):int((spatial & (codes == v)).sum()) for v in np.unique(codes)},
        primary_design_scope='All scored captures passing the adopted Swiss environmental window and having the finite measurements needed for the common four-distance criterion. Missing measurements retained and counted, not silently imputed.',
        no_nomination_filter=True, no_theme_groups=True, no_fixed_single_sites=True,
        no_source_support_season_filter=True, minimum_separation_m=0,
        no_new_fit=True, no_gpu=True, no_discovery_rerun=True,
        code_sha256=sha(__file__), inputs={'national_table':sha(NAT/'TABLE.json'), 'bfs_source':source_record},
        required_next=['certified full-population complete-set exchange search', 'all six slots free', 'exact photographic review and entire-set presentation'])
    save(OUT/'PREPARED.json', record); print(json.dumps(record), flush=True)

if __name__ == '__main__': main()
