#!/usr/bin/env python3
"""Descriptive provider distributions of saved A/B grid displacement.

No new inference: reconstruct attention distances via explicit Hermitian
features, check their four-capture means against the independently checked
primary result, and tabulate one observation per unique panorama/provider.
"""
from pathlib import Path
import hashlib
import json
import time
import numpy as np

E = Path('/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/ar_transfer_20261231')
C = E.parent / 'step9_decisive_expansion_20261230/cohort_v1/analysis.json'


def main():
    started = time.monotonic()
    bindings = {}
    def read(p):
        n = p.stat().st_size
        assert n < 90_000_000
        b = p.read_bytes()
        bindings[str(p)] = {'bytes': n, 'sha256': hashlib.sha256(b).hexdigest()}
        return b
    d = json.loads(read(E / 'analysis/descriptors.json'))
    r = json.loads(read(E / 'analysis/results.json'))
    cohort = json.loads(read(C))
    from io import BytesIO
    z = np.load(BytesIO(read(E / 'analysis/descriptors.npz')), allow_pickle=False)
    ids = {(x['capture_key'], x['layout']): i for i, x in enumerate(d['identities'])}
    scalar = {(x['capture_key'], x['layout']): x['columns'] for x in d['scalar_columns']}
    shifts, rows = {}, []
    endpoints = sorted({x['endpoint'] for x in r['same_capture_physical_layout']['per_quartet']})
    for key in sorted({x[0] for x in ids}):
        provider = key.split('__')[1]
        assert provider in ('apple', 'google')
        for endpoint in endpoints:
            if endpoint.startswith('relation_'):
                col = endpoint.removeprefix('relation_')
                a, b = (scalar[key, layout][col] for layout in ('A', 'B'))
                value = None if a is None or b is None else (a - b)**2
            else:
                normalized = endpoint.startswith('unitnorm_')
                name = endpoint.removeprefix('unitnorm_').removeprefix('attention_')
                features = []
                for layout in ('A', 'B'):
                    m = z[name][ids[key, layout]]
                    f = np.concatenate([np.outer(m[:, :, k].ravel(), m[:, :, k].ravel().conj()).ravel() for k in (1, 2)])
                    if normalized:
                        f = f / np.linalg.norm(f)
                    features.append(f)
                value = float(np.vdot(features[0]-features[1], features[0]-features[1]).real)
            shifts[key, endpoint] = value
            rows.append({'capture_key': key, 'provider': provider, 'endpoint': endpoint, 'distance_squared': value})
    qmap = {q['quartet_id']: q for q in cohort['quartets']}
    checked = 0
    max_rel = 0.
    for old in r['same_capture_physical_layout']['per_quartet']:
        q = qmap[old['quartet_id']]
        vals = [shifts[q[k], old['endpoint']] for k in ('ep', 'eq', 'lp', 'lq')]
        expected = old['same_capture_mean_squared']
        if any(v is None for v in vals):
            assert expected is None
            continue
        actual = float(np.mean(vals))
        assert np.isclose(actual, expected, rtol=1e-9, atol=1e-30)
        max_rel = max(max_rel, abs(actual-expected)/max(abs(expected), 1e-30))
        checked += 1
    summaries = []
    for provider in ('apple', 'google'):
        for endpoint in endpoints:
            rr = [x for x in rows if x['provider'] == provider and x['endpoint'] == endpoint]
            a = [x['distance_squared'] for x in rr if x['distance_squared'] is not None]
            summaries.append({'provider': provider, 'endpoint': endpoint, 'captures': len(rr), 'available': len(a),
                              'mean': float(np.mean(a)), 'quantiles_0_50_90_100': np.quantile(a, [0,.5,.9,1]).tolist()})
    out = {'schema': 'ar_provider_grid/1', 'scope': 'Unique-capture descriptive raw squared displacements by provider; no inferential provider effect or cross-endpoint scale comparison.',
           'summaries': summaries, 'rows': rows, 'bindings': bindings,
           'independent_formula_check': {'method': 'Explicit Hermitian feature Euclidean distances versus saved kernel distances', 'quartet_means': checked, 'max_relative_error': max_rel},
           'resources': {'input_bytes': sum(v['bytes'] for v in bindings.values()), 'elapsed_seconds': time.monotonic()-started},
           'source_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    (E/'provider_grid.json').write_text(json.dumps(out, indent=2, allow_nan=False)+'\n')
    print(json.dumps(out['independent_formula_check']))


if __name__ == '__main__':
    main()
