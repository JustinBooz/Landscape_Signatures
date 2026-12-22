"""Authenticate and reproduce a completed sequence without changing its outputs.

The pilot wrapper must run this verifier before gps_anchor.py. Direct invocation
of gps_anchor.py alone is not the supported, fully authenticated pilot entrypoint.
No image matching, feature extraction, geometry fetch or training occurs here.
"""
import os
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'
import argparse
import datetime
import hashlib
import importlib.util
import json
import math
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
VERSION = 'sequence_verifier_v1'
ATOL = 1e-7


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1048576), b''):
            h.update(block)
    return h.hexdigest()


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def same(actual, expected, name):
    if isinstance(expected, dict):
        require(isinstance(actual, dict) and actual.keys() == expected.keys(), name + ': fields differ')
        for key in expected:
            same(actual[key], expected[key], name + '.' + key)
    elif isinstance(expected, list):
        require(isinstance(actual, list) and len(actual) == len(expected), name + ': length differs')
        for i, (a, b) in enumerate(zip(actual, expected)):
            same(a, b, name + '[' + str(i) + ']')
    elif isinstance(expected, float):
        require(isinstance(actual, (float, int)) and math.isfinite(actual) and math.isfinite(expected)
                and math.isclose(actual, expected, rel_tol=1e-9, abs_tol=ATOL), name + ': numeric value differs')
    else:
        require(actual == expected, name + ': value differs')


def verify(base):
    base = base.resolve()
    bound = {}

    def bind(path, expected=None):
        path = Path(path).resolve()
        digest = sha(path)
        require(expected is None or digest == expected, 'Hash mismatch: ' + str(path))
        bound[str(path)] = digest
        return digest

    contract_path = base / 'contract.json'
    result_path = base / 'results.json'
    bind(contract_path)
    bind(result_path)
    contract = json.loads(contract_path.read_text())
    report = json.loads(result_path.read_text())
    body = {k: v for k, v in contract.items() if k != 'identity'}
    identity = hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()
    require(contract['identity'] == report['identity'] == identity, 'Contract/result identity mismatch')
    require(report['complete'] is True, 'Sequence has not completed')
    require(contract['heading_input'] is False, 'Unexpected metadata-heading input')
    executed = base / 'source' / 'sequence.py'
    bind(executed, contract['code']['sequence'])
    helper = ROOT / 'graph_pipeline/attention_lane/acquisition/pano_align.py'
    bind(helper, contract['code']['geometry_math'])
    spec = importlib.util.spec_from_file_location('_verified_sequence', executed)
    sequence = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sequence)
    require(sequence.cv2.__version__ == contract['code']['opencv'], 'OpenCV runtime differs')
    same(sequence.CONFIG, contract['config'], 'executed config')

    records = {}
    for name, expected in contract['input_result_sha256'].items():
        path = Path(name)
        require(path.is_absolute(), 'Input result path must be absolute')
        bind(path, expected)
        row = json.loads(path.read_text())
        require(row['capture_id'] not in records, 'Duplicate input capture ID')
        require(math.isfinite(row['e']) and math.isfinite(row['n']), 'Non-finite camera location')
        bind(row['image_path'], row['image_sha256'])
        row['_result_path'] = str(path.resolve())
        records[row['capture_id']] = row
        curve = path.parent / 'yaw_scores.npz'
        expected_curve = row.get('artifacts', {}).get('yaw_scores.npz')
        if expected_curve:
            bind(curve, expected_curve)
    nodes = sorted(records, key=lambda key: (records[key].get('provider', ''),
                   records[key]['source_record'].get('captured_at', ''), key))
    require(len(nodes) == report['captures'] == len(report['nodes']), 'Capture inventory differs')
    require({n['capture_id'] for n in report['nodes']} == set(nodes), 'Reported node IDs differ')
    pairs = []
    for provider in sorted({records[k].get('provider') for k in nodes}):
        group = [k for k in nodes if records[k].get('provider') == provider]
        for step in [1, 2]:
            for i in range(len(group) - step):
                a, b = group[i], group[i + step]
                ra, rb = records[a], records[b]
                distance = math.hypot(ra['e'] - rb['e'], ra['n'] - rb['n'])
                if distance > sequence.CONFIG['maximum_edge_distance_m']:
                    continue
                ta, tb = ra['source_record'].get('captured_at'), rb['source_record'].get('captured_at')
                if ta and tb and abs((datetime.datetime.fromisoformat(tb) - datetime.datetime.fromisoformat(ta)).total_seconds()) > sequence.CONFIG['maximum_edge_time_s']:
                    continue
                pairs.append((a, b, distance))
    require(len(pairs) <= contract['maximum_edges'], 'Edge scope exceeds contract')
    require(len(pairs) == report['planned_edges'] == report['processed_edges'] == len(report['edges']), 'Edge inventory differs')
    expected_edge_files = {base / 'edges' / f'{i:03}.json' for i in range(len(pairs))}
    require(set((base / 'edges').glob('[0-9][0-9][0-9].json')) == expected_edge_files, 'Unexpected/missing raw edge files')
    raw = []
    for i, (a, b, distance) in enumerate(pairs):
        path = base / 'edges' / f'{i:03}.json'
        receipt = path.with_suffix('.receipt.json')
        bind(receipt)
        auth = json.loads(receipt.read_text())
        require(auth['identity'] == identity and (auth['a'], auth['b']) == (a, b), 'Raw edge receipt identity differs')
        bind(path, auth['payload_sha256'])
        edge = json.loads(path.read_text())
        require(edge['identity'] == identity and (edge['a'], edge['b']) == (a, b), 'Raw edge payload identity differs')
        same(edge['distance_m'], distance, 'edge GPS baseline')
        raw.append(edge)
    feature_nodes = {key for a, b, _ in pairs for key in (a, b)}
    expected_feature_files = set()
    for node in feature_nodes:
        stem = hashlib.sha256(node.encode()).hexdigest()[:20]
        path = base / 'features' / (stem + '.npz')
        expected_feature_files.add(path)
        receipt = path.with_suffix('.json')
        bind(receipt)
        auth = json.loads(receipt.read_text())
        require(auth['identity'] == identity and auth['image_sha256'] == records[node]['image_sha256'], 'Feature receipt identity differs')
        bind(path, auth['npz_sha256'])
        with np.load(path, allow_pickle=False) as arrays:
            bearings, descriptors = arrays['b'], arrays['d']
            require(bearings.shape == (auth['features'], 3) and descriptors.shape == (auth['features'], 128), 'Feature shape differs')
            require(np.isfinite(bearings).all() and np.isfinite(descriptors).all(), 'Non-finite features')
            require(np.allclose(np.linalg.norm(bearings, axis=1), 1, atol=1e-6), 'Invalid feature rays')
            el = np.degrees(np.arcsin(np.clip(bearings[:, 2], -1, 1)))
            require(np.all(el >= sequence.CONFIG['minimum_elevation_deg'] - 1e-6) and np.all(el <= sequence.CONFIG['maximum_elevation_deg'] + 1e-6), 'Feature angular mask violated')
    require(set((base / 'features').glob('*.npz')) == expected_feature_files, 'Unexpected/missing feature artifacts')

    # Reproduce the same graph processing on authenticated raw fits only.
    edges = json.loads(json.dumps(raw))
    cycles = sequence.prune_cycles(edges)
    for component in sequence.graph_components(nodes, edges):
        _, selected = sequence.relative_solution(component, edges)
        for edge in selected:
            if edge.get('graph_residual_deg', 0) > sequence.CONFIG['maximum_graph_residual_deg']:
                edge['status'] = 'rejected'
                edge['reasons'].append('inconsistent_heading_graph')
    components, node_results = [], []
    for ci, component in enumerate(sequence.graph_components(nodes, edges)):
        offsets, selected = sequence.relative_solution(component, edges)
        rec, curves = sequence.consensus(component, offsets, records)
        rec['component_id'] = ci
        rec['accepted_edges'] = len(selected)
        components.append(rec)
        if curves is not None:
            path = base / f'component_{ci:03}.npz'
            bind(path)
            with np.load(path, allow_pickle=False) as saved:
                require(set(saved.files) == set(curves), 'Component curve fields differ')
                for key, values in curves.items():
                    require(saved[key].shape == values.shape and np.allclose(saved[key], values, atol=ATOL, rtol=1e-9), 'Component curve differs: ' + key)
        for node, offset in zip(component, offsets):
            row = records[node]
            heading = float((rec['root_heading_deg'] + offset) % 360) if 'root_heading_deg' in rec and len(component) > 1 else None
            node_results.append(dict(capture_id=node, provider=row.get('provider'), e=row['e'], n=row['n'], component_id=ci,
                relative_offset_deg=float(offset), sequence_centre_heading_deg=heading,
                initial_centre_heading_deg=row.get('centre_heading_deg'),
                status='absolute_consensus_provisional' if heading is not None else 'unconnected_no_sequence_pose',
                warnings=rec.get('warnings', []), image_path=row['image_path'], source_result_path=row['_result_path']))
    same(report['edges'], edges, 'reported edges')
    same(report['triangle_checks'], cycles, 'reported triangle checks')
    same(report['components'], components, 'reported components')
    same(report['nodes'], node_results, 'reported node coordinates and poses')
    require(report['accepted_edges'] == sum(e['status'] == 'accepted_relative' for e in edges), 'Accepted-edge count differs')
    for edge in edges:
        if edge['status'] != 'accepted_relative' or edge.get('model') != 'essential':
            continue
        require(math.isfinite(edge['distance_m']) and edge['distance_m'] >= 1., 'GPS anchor baseline below 1 metre')
        t = np.asarray(edge['translation_direction'], dtype=float)
        norm = np.linalg.norm(t)
        require(t.shape == (3,) and np.isfinite(t).all() and math.isfinite(norm) and norm > 1e-8, 'Invalid essential translation')
        require(np.linalg.norm(t[:2]) / norm >= .5, 'Essential translation lacks horizontal support')
    completion = dict(version=VERSION, verifier_sha256=sha(__file__), sequence_identity=identity,
        bound_files=bound, captures=len(nodes), authenticated_features=len(feature_nodes),
        authenticated_raw_edges=len(edges), accepted_edges=report['accepted_edges'],
        graph_reproduced=True, lidar_curve_consensus_reproduced=True,
        gps_anchor_preconditions=dict(minimum_baseline_m=1., minimum_horizontal_translation_fraction=.5),
        numerical_absolute_tolerance=ATOL, supported_entrypoint='Pilot wrapper: verify_sequence.py then gps_anchor.py',
        limitation='Authentication and algorithm reproduction do not certify world registration or absolute orientation accuracy.')
    receipt = base / 'completion.receipt.json'
    existed = receipt.exists()
    if existed:
        require(json.loads(receipt.read_text()) == completion, 'Completion receipt changed; refusing resume')
    else:
        tmp = receipt.with_suffix('.tmp')
        tmp.write_text(json.dumps(completion, indent=2, allow_nan=False) + '\n')
        tmp.replace(receipt)
    return dict(verified=True, receipt=str(receipt), existing_receipt_verified=existed,
                captures=len(nodes), raw_edges=len(edges), accepted_edges=report['accepted_edges'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sequence', required=True, type=Path)
    args = parser.parse_args()
    print(json.dumps(verify(args.sequence)))


if __name__ == '__main__':
    main()
