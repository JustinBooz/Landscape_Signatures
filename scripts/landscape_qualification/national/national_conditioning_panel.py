"""Metadata-frozen countrywide exercise of full-axis conditioned queries.

This panel verifies operation and reports support; it is not a probability sample
or a test of network superiority. All query outputs retain their local scores.
"""
from pathlib import Path
import argparse
import json
import resource
import time
import numpy as np
try:
    from .national_network_conditioning import (ROOT, NationalConditioner, save_json,
                                                write_query, read_query, scene_to_coefficients)
except ImportError:
    from national_network_conditioning import (ROOT, NationalConditioner, save_json,
                                               write_query, read_query, scene_to_coefficients)

AXES = Path('/home/jubooz/landscape_signatures/graph_pipeline/outputs_v2_vitl_multilevel_axes_20261002/production/axes/9cccd25cb95570f75faa3edb8a9c27758342b907a4432e4f9a48af210dd1d475/axes.npz')


def select_panel(c):
    eligible = c.catalog['fit_context_access'] & (c.attachments['public']['status'] == 1)
    rows = np.flatnonzero(eligible)
    x, y = c.catalog['capture_e'][rows], c.catalog['capture_n'][rows]
    # Stable ID arithmetic is only a deterministic tie break; never read features.
    tie = (c.ids[rows].astype(np.uint64)*np.uint64(11400714819323198485))
    cells = np.floor(np.column_stack([x, y])/25000).astype(np.int64)
    order = np.lexsort((tie, cells[:, 1], cells[:, 0]))
    _, first = np.unique(cells[order], axis=0, return_index=True)
    selected = rows[order[first]]
    small = np.floor(np.column_stack([x, y])/1000).astype(np.int64)
    unique, inverse, counts = np.unique(small, axis=0, return_inverse=True, return_counts=True)
    dense_cells = np.argsort(-counts, kind='stable')[:8]
    dense = []
    for cell in dense_cells:
        candidates = np.flatnonzero(inverse == cell)
        dense.append(int(rows[candidates[np.argmin(tie[candidates])]]))
    selected = np.unique(np.concatenate([selected, dense]))
    return dict(schema='national_conditioning_engineering_panel/1', seed_rule='capture ID multiplicative tie break',
                cell_size_m=25000, selection='one fit public-matched capture per occupied25km cell plus8densest1km cells',
                selected_capture_ids=c.ids[selected].tolist(), selected_rows=selected.tolist(),
                dense_capture_ids=c.ids[dense].tolist(), probability_sample=False,
                feature_values_used_for_selection=False, radii_m=[50, 100, 250, 500, 1000])


def run(root=ROOT):
    root = Path(root)
    out = root / 'panel'
    out.mkdir(exist_ok=True)
    start = time.monotonic()
    c = NationalConditioner(root)
    selection_path = out / 'selection.json'
    selection = select_panel(c)
    if selection_path.exists():
        if json.loads(selection_path.read_text()) != selection:
            raise ValueError('Frozen panel identity changed')
    else:
        save_json(selection_path, selection)
    receipts = []
    for index, cid in enumerate(selection['selected_capture_ids']):
        prefix = out / 'queries' / str(cid)
        if prefix.with_suffix('.json').exists() and prefix.with_suffix('.npz').exists():
            record = read_query(prefix, expected_capture_id=cid, binding=c.binding, radii=selection['radii_m'])
        else:
            t = time.monotonic()
            result = c.query(capture_id=cid, radii=selection['radii_m'])
            record = result['metadata']
            record['elapsed_seconds'] = time.monotonic()-t
            # The inverse maps every2112-axis context back to2048H+64Q.
            result['context_coefficients'] = scene_to_coefficients(result['context_mean'], AXES)
            result['local_coefficients'] = scene_to_coefficients(result['local_score'], AXES)
            result['coefficient_local_minus_context'] = (result['local_coefficients'][None, :]-result['context_coefficients'])
            # Direct native-bank parity is already independently checked by score accessor.
            # Here verify query preservation of that same bank API and exact dtype.
            native = c.store.scores(np.array([cid], np.int64))[0]
            if result['local_score'].dtype != np.float32 or not np.array_equal(result['local_score'], native):
                raise AssertionError('Query modified local score')
            record['local_score_unchanged'] = True
            record['coefficient_conversion'] = 'inverse frozen rotation; no fusion or re-fitting'
            write_query(result, prefix)
        receipts.append(record)
        print(json.dumps({'completed': index+1, 'total': len(selection['selected_capture_ids']),
                          'capture_id': cid, 'seconds': record['elapsed_seconds']}), flush=True)
    # Dense urban stress query; no all-capture precomputation implied.
    stress_path = out / 'dense_3200m.json'
    if not stress_path.exists():
        t = time.monotonic()
        result = c.query(capture_id=selection['dense_capture_ids'][0], radii=[3200.])
        result['metadata']['elapsed_seconds'] = time.monotonic()-t
        write_query(result, out / 'dense_3200m')
    else:
        read_query(out / 'dense_3200m', expected_capture_id=selection['dense_capture_ids'][0],
                   binding=c.binding, radii=[3200.])
    # Same selected identities: strict access and complete-four sensitivities.
    for name, kwargs in [('strict', {'mode': 'strict'}), ('complete_four', {'complete_four_only': True}),
                          ('triangular', {'kernel': 'triangular'}), ('separate_group', {'exclude_same_group': True})]:
        prefix = out / ('sensitivity_'+name)
        if not prefix.with_suffix('.json').exists():
            t = time.monotonic()
            result = c.query(capture_id=selection['dense_capture_ids'][0], radii=selection['radii_m'], **kwargs)
            result['metadata']['elapsed_seconds'] = time.monotonic()-t
            write_query(result, prefix)
        else:
            read_query(prefix, expected_capture_id=selection['dense_capture_ids'][0],
                       binding=c.binding, radii=selection['radii_m'], **kwargs)
    summary = dict(schema='national_conditioning_panel_receipt/1', status='complete',
                   query_count=len(receipts), axes=2112, radii_m=selection['radii_m'],
                   selection=selection, query_wall_seconds=float(sum(r['elapsed_seconds'] for r in receipts)),
                   max_query_seconds=float(max(r['elapsed_seconds'] for r in receipts)),
                   process_wall_seconds=time.monotonic()-start,
                   peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                   queries_with_context_by_radius={str(radius): sum(r['contexts'][i]['capture_count'] > 0 for r in receipts)
                                                   for i, radius in enumerate(selection['radii_m'])},
                   donor_counts_by_radius={str(radius): [r['contexts'][i]['capture_count'] for r in receipts]
                                           for i, radius in enumerate(selection['radii_m'])},
                   local_parity_all=all(r['local_score_unchanged'] for r in receipts),
                   dense_3200m=json.loads(stress_path.read_text()),
                   inference_scope='descriptive observed-panorama model conditioning; no learned neural adapter or scientific effect estimate')
    save_json(out / 'receipt.json', summary)
    render(c, receipts, out)
    return summary


def render(c, receipts, out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    xy = np.column_stack([c.catalog['capture_e'], c.catalog['capture_n']])/1000
    matched = c.attachments['public']['status'] == 1
    bounds = [xy[:, 0].min(), xy[:, 0].max(), xy[:, 1].min(), xy[:, 1].max()]
    fig, ax = plt.subplots(1, 2, figsize=(15, 6), constrained_layout=True)
    ax[0].hexbin(xy[:, 0], xy[:, 1], C=matched.astype(float), reduce_C_function=np.mean,
                 gridsize=110, cmap='viridis', vmin=0, vmax=1, mincnt=1)
    ax[0].set_title('All panorama positions: public-network attachment fraction')
    from matplotlib.cm import ScalarMappable
    fig.colorbar(ScalarMappable(norm=plt.Normalize(0, 1), cmap='viridis'), ax=ax[0], label='Fraction unambiguously attached within10m')
    query_xy = np.array([r['xy'] for r in receipts])/1000
    support = np.array([r['contexts'][3]['capture_count'] for r in receipts])
    points = ax[1].scatter(query_xy[:, 0], query_xy[:, 1], c=np.log10(1+support), s=24, cmap='magma')
    ax[1].set_title(f'{len(receipts)} full-model queries: fit-donor support within500m')
    fig.colorbar(points, ax=ax[1], label='log10(1 + distinct capture IDs)')
    for a in ax:
        a.set_aspect('equal');a.set_xlabel('LV95 easting / km');a.set_ylabel('LV95 northing / km')
        a.set_xlim(bounds[:2]);a.set_ylim(bounds[2:]);a.grid(alpha=.15)
    fig.suptitle('National conditioning coverage and implementation panel; no effect-size claim')
    fig.savefig(out / 'national_coverage.png', dpi=160)
    plt.close(fig)


if __name__ == '__main__':
    p = argparse.ArgumentParser();p.add_argument('--root', type=Path, default=ROOT)
    args = p.parse_args();result = run(args.root)
    print(json.dumps({k: result[k] for k in ('status', 'query_count', 'axes', 'query_wall_seconds', 'peak_rss_kib')}, indent=2))
