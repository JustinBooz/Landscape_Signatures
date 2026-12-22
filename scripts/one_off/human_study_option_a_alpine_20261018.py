#!/usr/bin/env python3
"""Small, exact six-single comparison; never reuses old temporal-pair scores.

This preliminary comparison is explicitly bounded to the eleven Alpine captures
already visually reviewed in the scene menu. It is not a new national search or
a score of the user's newly chosen ten-image panel.
"""
import os
os.environ['CUDA_VISIBLE_DEVICES'] = ''
for key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[key] = '2'
import json
import hashlib
from pathlib import Path
import numpy as np
from human_study_database_search_20261014 import profiles, distances
from human_study_whole_sets_10_20261013 import incidence, precision, information
from human_study_database_metric_20261014 import nuisance
from human_study_reselection_context_20261013 import AXES
from human_study_full_population_20261014 import NAT

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'outputs/human_study_20261001/option_a_alpine_20261018'
DATA = Path('/media/jubooz/EXTERNAL_2/human_study_full_database_sets_20261014')
SITE = ROOT / 'v2_data/cloudflare_main_v2_20261008/tool'

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def main():
    OUT.mkdir(exist_ok=True)
    selection = json.loads((SITE/'selection.json').read_text())
    base = [x['capture_id'] for x in selection['sets'][0]['singles']]
    assert base == [99345,119570,7586,416675,425120,350834]
    scenes = json.loads((SITE/'scenes/evidence.json').read_text())['scenes']
    alpine = [x for x in scenes if 'A' in x['tags']]
    ids = sorted(set(base + [x['capture_id'] for x in alpine]))
    lookup = np.load(DATA/'capture_to_national_row.npy', mmap_mode='r')
    rows = lookup[ids]
    assert (rows >= 0).all()
    assert np.array_equal(np.load(NAT/'capture_id.npy', mmap_mode='r')[rows], ids)
    p = profiles(ids)
    q = np.load(NAT/'q64.npy', mmap_mode='r')[rows].astype(float)
    with np.load(AXES) as z:
        np.testing.assert_allclose(p @ z['scene_V'][2048:,:].T, q, rtol=2e-5, atol=2e-6)
    e = np.load(DATA/'environment_rank10.npy', mmap_mode='r')[rows].astype(float)
    g = np.load(NAT/'geo8.npy', mmap_mode='r')[rows].astype(float)
    source = np.load(NAT/'source.npy', mmap_mode='r')[rows]
    year = np.load(NAT/'year.npy', mmap_mode='r')[rows].astype(float)
    year[year <= 0] = np.nan
    d = distances(p,q,e,g,p,q,e,g)
    d[np.arange(len(ids)),np.arange(len(ids))] = 0
    index = {cid:i for i,cid in enumerate(ids)}
    groups = list(range(6)); i,j,_,_ = incidence(groups)
    weights = [precision(groups, r) for r in [0., .3, 1.]]

    def evaluate(state):
        ix = np.array([index[c] for c in state]); dd = d[ix[i],ix[j]]
        n = nuisance(source[ix], year[ix], groups)
        values = [max(0., float(np.linalg.eigvalsh(information(dd,n,w))[0])) for w in weights]
        # Leave-one-measurement-block-out diagnostics, same scaling and nuisance.
        loo = [min(max(0.,float(np.linalg.eigvalsh(information(np.delete(dd,k,axis=1),n,w))[0])) for w in weights) for k in range(4)]
        return dict(score=min(values), scenarios=values, leave_one_block_out=loo)

    baseline = evaluate(base); records = []
    for candidate in alpine:
        for slot in (1,5):
            state = base.copy(); state[slot] = candidate['capture_id']
            value = evaluate(state)
            records.append(dict(capture_id=candidate['capture_id'], name=candidate['name'], source=candidate['source'],
                replaced_capture_id=base[slot], replaced_name=selection['sets'][0]['singles'][slot]['name'],
                capture_ids=state, score_ratio=value['score']/baseline['score'], **value))
    records.sort(key=lambda x: (-x['score'],x['capture_id'],x['replaced_capture_id']))
    pair_rows=[]
    for a,b in zip(i,j):
        pair_rows.append(dict(a=base[a], b=base[b], distances=d[index[base[a]],index[base[b]]].tolist()))
    result=dict(complete=True, scope='Preliminary exact six-single calculation over 22 substitutions from 11 previously reviewed Alpine captures. No new full-database search. Martigny T03 and Sant Antonino T04 remain fixed but are NOT scored here; their four exact endpoints need matched-recipe frozen profiles before a new ten-image score is justified.',
        base=base,baseline=baseline,ranked=records,original_pair_distances=pair_rows,
        distance_blocks=['content','configuration','mapped environment','geographic prediction'],
        rule='Replace either Muenchwilen or Weinfelden only; retain the other five singles. Same frozen four-distance scaling. Maximize the minimum information eigenvalue over covariance ratios 0, 0.3, 1, with provider/year nuisance adjustment. This is a conditional design proxy, not measured human information or power.',
        bindings={str(f):sha(f) for f in [SITE/'selection.json',SITE/'scenes/evidence.json',Path(__file__),AXES]},
        temporal_pairs=[x for x in json.loads((SITE/'temporal/evidence.json').read_text())['pairs'] if x['id'] in ['T03','T04']])
    np.savez(OUT/'small_comparison.npz',capture_ids=ids,profiles=p,configuration=q,environment=e,geography=g,source=source,year=year,distance=d)
    (OUT/'PRELIMINARY_COMPARISON.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(dict(baseline=baseline,top=records[:8]),ensure_ascii=False,indent=2))

if __name__ == '__main__':
    main()
