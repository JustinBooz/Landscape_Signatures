#!/usr/bin/env python3
"""Write the EXECUTION recipe of a released pilot GPU stage from its reviewed base recipe (review A7-P1). Only the reviewed execution differences are
made, and the written file is checked against the base:
  parity   gpu_released: false -> true
  extract  gpu_released: false -> true, and parity_record: null -> the pinned pilot_parity stage record (path + sha256)
Any other structural difference refuses. The gate (acquisition.pilot_teacher.gpu_gate) independently refuses a recipe that differs from the
PREFLIGHTED recipe beyond these fields, or whose live execution identity differs from the preflighted one.

  make_pilot_execution_recipe.py --base BASE.json --out OUT.json [--parity-record <out>/pilot_parity/pilot_parity.json]"""
import argparse, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'graph_pipeline/attention_lane'))
from acquisition import common as CO

ALLOWED = {'parity': {('pilot_teacher', 'gpu_released')}, 'extract': {('pilot_teacher', 'gpu_released'), ('pilot_teacher', 'parity_record')}}


def diff(a, b, p=()):
    if isinstance(a, dict) and isinstance(b, dict): return [x for k in sorted(set(a) | set(b)) for x in diff(a.get(k, '<absent>'), b.get(k, '<absent>'), p + (k,))]
    if isinstance(a, list) and isinstance(b, list) and len(a) == len(b): return [x for i, (u, v) in enumerate(zip(a, b)) for x in diff(u, v, p + (i,))]
    return [] if a == b and type(a) == type(b) else [p]


def make(base_path, out_path, parity_record=None):
    base = CO.load_json(base_path); cfg = base['pilot_teacher']; st = cfg['stage']
    if st not in ALLOWED or cfg.get('gpu_released') is not False or cfg.get('parity_record') is not None: raise SystemExit(f'refused: {base_path} is not an unreleased parity / extract base recipe')
    if (st == 'extract') != bool(parity_record): raise SystemExit('refused: extract needs --parity-record; parity takes none')
    ex = json.loads(json.dumps(base)); ex['pilot_teacher']['gpu_released'] = True
    if parity_record: ex['pilot_teacher']['parity_record'] = dict(path=str(parity_record), sha256=CO.sha(parity_record))
    out = Path(out_path)
    if out.exists(): raise SystemExit(f'refused: {out} exists (execution recipes are written once)')
    CO.save_json(out, ex); d = set(diff(base, CO.load_json(out)))
    if d != ALLOWED[st]: out.unlink(); raise SystemExit(f'refused: the execution recipe differs from its base in {sorted(d)} (allowed: {sorted(ALLOWED[st])})')
    return dict(path=str(out), sha256=CO.sha(out), base=dict(path=str(base_path), sha256=CO.sha(base_path)), differs_in=sorted('.'.join(map(str, x)) for x in d))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--base', required=True); ap.add_argument('--out', required=True); ap.add_argument('--parity-record', default=None); a = ap.parse_args()
    print(json.dumps(make(a.base, a.out, a.parity_record)))
