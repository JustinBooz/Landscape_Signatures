"""Receipt-bound, CPU-only Biel public graph from one saved measurement row."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import resource
import sys
import time

import numpy as np

from graph_from_saved_measurements import REQUIRED, graph_from_saved_measurements

REPO = Path(__file__).resolve().parents[3]
BUNDLE = Path('/media/jubooz/EXTERNAL_2/cloud_biel_full_20261005_bundle_copy')
DEPENDENCIES = (
    'scripts/landscape_qualification/national/graph_from_saved_measurements.py',
    'scripts/landscape_qualification/national/run_saved_graph_qualification.py',
    'graph_pipeline/attention_lane/biel_visual_graph/common.py',
    'graph_pipeline/attention_lane/biel_visual_graph/modelinput.py',
    'graph_pipeline/attention_lane/biel_visual_graph/archive.py',
    'graph_pipeline/attention_lane/biel_visual_graph/graph.py',
    'graph_pipeline/attention_lane/corpus_pass.py',
    'graph_pipeline/attention_lane/scene_graph_assemble.py',
    'graph_pipeline/attention_lane/scene_graph_contract.py',
    'scripts/cloud/biel/teacher_adapter.py',
    'scripts/cloud/biel/tensor_store.py',
    'scripts/cloud/biel/common.py',
)
FROZEN = ('source/place_model/model.py', 'source/place_model/dataset.py',
          'source/place_model/train.py')


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def _digest(value):
    return isinstance(value, str) and len(value) == 64 and all(c in '0123456789abcdef' for c in value)


def _receipt(inp, expected_sha):
    if not _digest(expected_sha):
        raise ValueError('exact lowercase expected completion SHA-256 required')
    cp = inp / 'completion.json'
    actual_sha = sha256(cp)
    if actual_sha != expected_sha:
        raise ValueError('completion receipt SHA-256 differs from pinned value')
    rec = json.loads(cp.read_text())
    if rec.get('schema') != 'resource_route_row_v1' or rec.get('writer') != 'lossless_npz_closed_file_readback':
        raise ValueError('unsupported saved measurement receipt')
    if rec.get('source_status') not in ('measured', 'mask_excluded'):
        raise ValueError('unsupported receipt source status')
    hashes = rec.get('files_sha256')
    if not isinstance(hashes, dict) or set(hashes) != {'arrays.npz', 'metadata.json', 'summary.json'}:
        raise ValueError('incomplete saved measurement receipt')
    for name, bound in hashes.items():
        if not _digest(bound) or sha256(inp / name) != bound:
            raise ValueError(f'saved input integrity differs: {name}')
    metadata = json.loads((inp / 'metadata.json').read_text())
    if metadata.get('status') != rec['source_status']:
        raise ValueError('metadata status differs from completion receipt')
    return rec, metadata, actual_sha


def _dependencies():
    lane = str(REPO / 'graph_pipeline/attention_lane')
    if lane not in sys.path:
        sys.path.insert(0, lane)
    from biel_visual_graph.common import EXPECTED
    paths = {name: REPO / name for name in DEPENDENCIES}
    paths.update({f'bundle/{name}': BUNDLE / name for name in FROZEN})
    paths['bundle/manifest.json'] = BUNDLE / 'manifest.json'
    out = {name: sha256(path) for name, path in paths.items()}
    if out['bundle/manifest.json'] != EXPECTED['bundle_manifest']:
        raise ValueError('frozen bundle manifest differs from original instrument binding')
    manifest = json.loads((BUNDLE / 'manifest.json').read_text())
    files = manifest.get('files', {})
    for name in FROZEN:
        if files.get(name, {}).get('sha256') != out['bundle/' + name]:
            raise ValueError(f'frozen bundle source differs from manifest: {name}')
    return out


def _save_json(path, obj):
    tmp = path.with_name(path.name + f'.tmp{os.getpid()}')
    with tmp.open('w') as f:
        json.dump(obj, f, sort_keys=True, indent=2, allow_nan=False)
        f.write('\n')
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def run(inp, out, expected_completion_sha256, *, graph_fn=graph_from_saved_measurements):
    start = time.monotonic()
    inp, out = Path(inp).resolve(), Path(out).resolve()
    if inp == out or inp in out.parents or out in inp.parents:
        raise ValueError('input and output must be separate directories')
    rec, metadata, completion_sha = _receipt(inp, expected_completion_sha256)
    dependencies = _dependencies()
    input_hashes = {'completion.json': completion_sha, **rec['files_sha256']}
    if out.exists() and any(out.iterdir()):
        if {p.name for p in out.iterdir()} != {'public_graph.json', 'completion.json'}:
            raise FileExistsError('partial or unexpected graph output')
        prior = json.loads((out / 'completion.json').read_text())
        if (prior.get('schema') != 'saved_biel_graph_qualification_v1' or
                prior.get('input_sha256') != input_hashes or
                prior.get('dependency_sha256') != dependencies or
                prior.get('observation_id') != metadata.get('observation_id') or
                prior.get('pixel_sha256') != metadata.get('pixel_sha256') or
                prior.get('teacher_status') != rec['source_status'] or
                prior.get('graph_sha256') != sha256(out / 'public_graph.json')):
            raise ValueError('stale or altered graph checkpoint')
        return prior
    # SHA-256 above covers the whole archive; only instrument-required members
    # are inflated. Verification tensors remain unopened.
    with np.load(inp / 'arrays.npz', allow_pickle=False) as z:
        if len(z.files) != rec.get('array_count') or len(set(z.files)) != len(z.files):
            raise ValueError('array count or member identity differs from receipt')
        if rec['source_status'] == 'measured':
            missing = sorted(set(REQUIRED) - set(z.files))
            if missing:
                raise ValueError('missing required saved graph fields: ' + ','.join(missing))
            arrays = {key: z[key] for key in REQUIRED}
        else:
            arrays = {}
    result = graph_fn(arrays, metadata)
    if result['observation_id'] != metadata['observation_id'] or result['pixel_sha256'] != metadata['pixel_sha256'] or result['teacher_status'] != rec['source_status']:
        raise ValueError('graph identity differs from saved row')
    if result['graph'] is not None and result['graph'].get('contract') != 'bvg-graph-v1':
        raise ValueError('unexpected public graph contract')
    out.mkdir(parents=True, exist_ok=True)
    graph_path = out / 'public_graph.json'
    _save_json(graph_path, result)
    receipt = dict(schema='saved_biel_graph_qualification_v1', status=result['graph_status'],
                   input_directory=str(inp), observation_id=result['observation_id'],
                   pixel_sha256=result['pixel_sha256'], teacher_status=result['teacher_status'],
                   input_sha256=input_hashes,
                   dependency_sha256=dependencies, graph_sha256=sha256(graph_path),
                   graph_file=graph_path.name, words='absent: no bound term vectors supplied',
                   elapsed_seconds=round(time.monotonic() - start, 3),
                   process_maxrss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                   components=(result['graph']['counts']['components'] if result['graph'] is not None else None),
                   retained_cells=(result['graph']['counts']['retained_cells'] if result['graph'] is not None else None))
    _save_json(out / 'completion.json', receipt)
    return receipt


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--expected-completion-sha256', required=True)
    a = p.parse_args()
    print(json.dumps(run(a.input, a.out, a.expected_completion_sha256), sort_keys=True))


if __name__ == '__main__':
    main()
