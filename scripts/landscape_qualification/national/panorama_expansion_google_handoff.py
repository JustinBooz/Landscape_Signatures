#!/usr/bin/env python3
"""Freeze exact-own Google metadata and raw quartet candidates for image harvest."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

from streetlevel.streetview.parse import parse_panorama_id_response

import panorama_expansion_google as expansion
import panorama_expansion_google_refs as refs


def bind(path):
    path = Path(path)
    return {'path': str(path), 'bytes': path.stat().st_size, 'sha256': expansion.sha(path)}


def cell(point, width):
    return [math.floor(point[0] / width), math.floor(point[1] / width)]


def main():
    base = refs.OUT
    progress_path = base / 'progress.json'
    candidates_path = base / 'contrast_candidates.json'
    receipt_path = base / 'receipt.json'
    progress = json.loads(progress_path.read_text())
    inventory = json.loads(candidates_path.read_text())
    receipt = json.loads(receipt_path.read_text())
    if receipt['status'] != 'complete' or receipt['candidate_sha256'] != expansion.sha(candidates_path):
        raise RuntimeError('unfrozen or incomplete reference-resolution receipt')
    _, selected_old, old_graph = expansion.previous_exposure()
    pilot_cells = {tuple(cell(q['midpoint_EN'], 5000)) for q in selected_old}
    pilot_cells20 = {tuple(cell(q['midpoint_EN'], 20000)) for q in selected_old}
    captures = {}
    for key, obs in sorted(progress['observations'].items()):
        wire = obs['detail_wire']
        path = Path(wire['path'])
        if expansion.sha(path) != wire['sha256']:
            raise RuntimeError('detail wire hash mismatch: ' + key)
        p = refs.read_wire(path)
        if p is None or str(p.id) != obs['id']:
            raise RuntimeError('exact own ID mismatch: ' + key)
        if p.tile_size is None or not p.image_sizes:
            raise RuntimeError('own image geometry absent: ' + key)
        if obs['capture_date']['value'] is None:
            raise RuntimeError('own capture date absent: ' + key)
        capture_key = 'google:' + obs['id']
        row = {'provider': 'google', 'id': obs['id'], 'capture_key': capture_key,
            'stl_type': int(obs['stl_type']), 'E': obs['E'], 'N': obs['N'],
            'lat': obs['lat'], 'lon': obs['lon'], 'capture_date': obs['capture_date'],
            'exact_id_verified': True, 'eligible_position': True,
            'metadata': {'image_sizes': [{'x': int(z.x), 'y': int(z.y)} for z in p.image_sizes],
                         'tile_size': {'x': int(p.tile_size.x), 'y': int(p.tile_size.y)},
                         'heading': p.heading, 'source': p.source},
            'source_binding': bind(path)}
        if capture_key in captures:
            raise RuntimeError('duplicate Google capture with multiple STL bindings')
        captures[capture_key] = row
    exposed = set(json.loads((expansion.OUT / 'plan.json').read_text())['excluded_effect_exposed_google_ids'])
    quartets = []
    selected_ids = set()
    def edge_id(e):
        keys = ['google:' + e['a']['a_id'], 'google:' + e['a']['b_id'],
                'google:' + e['b']['a_id'], 'google:' + e['b']['b_id']]
        return hashlib.sha256(json.dumps([e['stratum'], keys], separators=(',', ':')).encode()).hexdigest()[:24]
    for e in inventory['greedy_disjoint_contrast_edges']:
        selected_ids.add(edge_id(e))
    for e in inventory['raw_contrast_edges']:
        a, b = e['a'], e['b']
        keys = ['google:' + a['a_id'], 'google:' + a['b_id'],
                'google:' + b['a_id'], 'google:' + b['b_id']]
        if any(k not in captures or k.split(':', 1)[1] in exposed for k in keys):
            raise RuntimeError('unresolved or exposed quartet member')
        centers = [a['midpoint_EN'], b['midpoint_EN']]
        cells5 = [cell(z, 5000) for z in centers]
        cells20 = [cell(z, 20000) for z in centers]
        fresh = all(tuple(z) not in pilot_cells for z in cells5)
        d = e['distance_m']
        scale = '100_500m' if d < 500 else '500_2000m' if d < 2000 else '2000_20000m'
        quartets.append({'quartet_id': edge_id(e), 'keys': keys, 'label': 'fresh_area' if fresh else 'pilot_adjacent',
            'same_calendar_month': a['same_calendar_month'] and b['same_calendar_month'],
            'cells_5km': cells5, 'cells_20km': cells20,
            'pilot_20km_overlap': any(tuple(z) in pilot_cells20 for z in cells20),
            'scale': scale, 'stl_type': a['stl_type'], 'datepair': a['ordered_months'],
            'place_centers_EN': centers, 'repeat_offsets_m': [a['repeat_offset_m'], b['repeat_offset_m']],
            'between_place_distance_m': d, 'provisional_distance_greedy_57': edge_id(e) in selected_ids,
            'image_qc_pending': True, 'primary_allocation_pending': True})
    quartets.sort(key=lambda q: (not q['provisional_distance_greedy_57'], q['label'] != 'fresh_area',
                                  q['scale'], max(q['repeat_offsets_m']), q['between_place_distance_m'], q['quartet_id']))
    out = {'schema': 'google_repeat_expansion_exact_handoff_v1',
        'description': 'All exact-own metadata quartet candidates, not yet image/QC qualified. Provisional 57 are capture/position disjoint but primary round-robin allocation is pending.',
        'captures': captures, 'quartets': quartets,
        'provisional_prefetch_quartet_ids': [q['quartet_id'] for q in quartets if q['provisional_distance_greedy_57']],
        'pilot_scored_capture_ids_excluded': sorted(exposed), 'pilot_5km_cells': [list(z) for z in sorted(pilot_cells)],
        'counts': {'exact_captures': len(captures), 'raw_quartets': len(quartets),
                   'provisional_disjoint_quartets': len(selected_ids),
                   'fresh_raw_quartets': sum(q['label'] == 'fresh_area' for q in quartets),
                   'fresh_provisional_disjoint': sum(q['label'] == 'fresh_area' and q['provisional_distance_greedy_57'] for q in quartets)},
        'bindings': [bind(Path(__file__)), bind(Path(expansion.__file__)), bind(Path(refs.__file__)),
                     bind(progress_path), bind(candidates_path), bind(receipt_path), bind(expansion.OUT / 'plan.json'),
                     bind(expansion.R3), bind(expansion.REPO / 'v2/panorama_repeat_expansion_protocol_20261229.md')]}
    dest = base / 'exact_quartet_handoff.json'
    expansion.put(dest, out)
    print(json.dumps({'path': str(dest), 'sha256': expansion.sha(dest), 'bytes': dest.stat().st_size,
                      'counts': out['counts']}))


if __name__ == '__main__':
    main()
