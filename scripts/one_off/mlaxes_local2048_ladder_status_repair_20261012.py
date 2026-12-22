#!/usr/bin/env python3
"""Write the final status into per-context ladder records of local_extensions whose rungs already satisfy the registered stopping
rule (two consecutive rungs without a replicated increment, or rank above the limit) but were written by the per-rung code
before 2026-10-12 14:40 (no status / engine field). Claude, 2026-10-12: the coordinator's ledger file had been rewritten with
only the processed prefix; these records let any restart reuse the completed ladders. Never touches a record that has a status."""
import json, sys
from pathlib import Path
sys.path.insert(0, '/home/jubooz/landscape_signatures/graph_pipeline')
from explanatory_axes.multilevel import local as L, local_fast as LF
from explanatory_axes.multilevel.store import sha, atomic_json
R = Path('/media/jubooz/EXTERNAL_1/mlaxes_local2048_release_20261007/release/local/9cccd25cb955-7777ac27c7e4ac28')
engine = LF._engine(local_sha256=sha(Path(L.__file__)))
D, H = 32768, 2048
done = skipped = 0
for p in sorted(R.glob('*/development.json')):
    e = json.loads(p.read_text())
    if 'status' in e or not e.get('rungs'):
        continue
    limit = D - H if e['route'] == 'content' else 63 * H
    failures = 0; rank = 1; ok = True
    for row in e['rungs']:
        if row['rank'] != rank:
            ok = False; break
        failures = 0 if row.get('replicated') else failures + 1
        rank *= 2
    if ok and (failures >= 2 or rank > limit):
        e['status'] = 'complete'; e['engine'] = engine; e['status_repaired'] = 'reconstructed from its rungs by the stopping rule (2026-10-12)'
        atomic_json(p, e); done += 1
    else:
        skipped += 1
print(json.dumps(dict(marked_complete=done, left_unfinished=skipped)))
