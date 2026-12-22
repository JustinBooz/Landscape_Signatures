#!/usr/bin/env python3
"""Write an execution recipe for G2-DX (g2_dev_v2: run) or G2-P (g2_parity_v2: fetch / compare) from its reviewed plan-only base and its frozen
record (a22). It is for use AFTER a review releases that step; a22 runs it only on scratch output, in the tests.

The recipe differs from the base ONLY in the executor's release fields:
  - G2-DX: g2dx.stage / pixels_released / reviewed_base / preflight_record;
  - G2-P: g2p.stage / reviewed_base / preflight_record, provider_screen.network;
  - G2-PJ (a27): g2pj.stage / pixels_released / reviewed_base / preflight_record;
  - G2-D2 (a28; v2 a29): g2.stage / reviewed_base / preflight_record, provider_screen.network;
  - G2-DX2 (a31; repaired executor a32): g2dx2.stage / pixels_released / reviewed_base / preflight_record.
Refuses unless:
  - the record was made under exactly that base by the current executor code;
  - every record output matches its receipt;
  - the out file does not exist.
The base and record pins are stored as resolved absolute paths (a24: a relative pin resolved only from the repository root).

  make_g2_dev_parity_execution_recipe.py --executor g2dx --stage run --base B.json --record REC.json --out OUT.json
  make_g2_dev_parity_execution_recipe.py --executor g2p --stage fetch|compare --base B.json --record REC.json --out OUT.json
  make_g2_dev_parity_execution_recipe.py --executor g2pj --stage run --base B.json --record REC.json --out OUT.json
  make_g2_dev_parity_execution_recipe.py --executor g2d2v2 --stage run --base B.json --record REC.json --out OUT.json
  make_g2_dev_parity_execution_recipe.py --executor g2dx2 --stage run --base B.json --record REC.json --out OUT.json
  make_g2_dev_parity_execution_recipe.py --executor g2dx3 --stage run --base B.json --record REC.json --out OUT.json
Executors:
  - g2dx = g2_dev_v2;
  - g2p = g2_parity_v3 (a23, current);
  - g2p_v2 = g2_parity_v2 (a22, superseded; kept so its frozen record can still be checked, never for release);
  - g2pj = g2_parity_jpeg (a26);
  - g2d2 = g2d2_refresh (a28, superseded by the A28-P1 / P2 repair; kept so its frozen record can still be checked, never for release);
  - g2d2v2 = g2d2_refresh_v2 (a29, current);
  - g2dx2 = g2_dev2 (a31, superseded by the A31-P1 repair; kept so its frozen record can still be checked, never for release);
  - g2dx3 = g2_dev3 (a32, current)."""
import argparse, copy, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'graph_pipeline/attention_lane'))
from acquisition import common as CO


def make(executor, stage, base_path, record_path, out):
    out = Path(out); base_path, record_path = Path(base_path).resolve(), Path(record_path).resolve()   # a24 finding: pins are stored absolute, never relative to the working directory
    if out.exists(): raise SystemExit(f'refused: {out} exists')
    if executor == 'g2dx':
        from acquisition import g2_dev_v2 as M; sec, want_stage, stages = 'g2dx', M.S_PRE, ('run',)
    elif executor in ('g2p', 'g2p_v2'):
        import importlib; M = importlib.import_module('acquisition.g2_parity_v3' if executor == 'g2p' else 'acquisition.g2_parity_v2'); sec, want_stage, stages = 'g2p', M.S_PLAN, ('fetch', 'compare')
    elif executor in ('g2d2', 'g2d2v2'):
        import importlib; M = importlib.import_module('acquisition.g2d2_refresh_v2' if executor == 'g2d2v2' else 'acquisition.g2d2_refresh'); sec, want_stage, stages = 'g2', M.S_PRE, ('run',)
    elif executor in ('g2dx2', 'g2dx3'):
        import importlib; M = importlib.import_module('acquisition.g2_dev3' if executor == 'g2dx3' else 'acquisition.g2_dev2'); sec, want_stage, stages = 'g2dx2', M.S_PRE, ('run',)
    elif executor == 'g2pj':
        from acquisition import g2_parity_jpeg as M; sec, want_stage, stages = 'g2pj', M.S_PRE, ('run',)
    else: raise SystemExit(f'refused: unknown executor {executor!r}')
    if stage not in stages: raise SystemExit(f'refused: {executor} has no release stage {stage!r}')
    base = CO.load_json(base_path); rec = CO.load_json(record_path); rc = rec['receipt']
    if rc['stage'] != want_stage.name or rc['code'] != CO.code_hashes(M.CODE) or rc['recipe_sha256'] != CO.sha(base_path): raise SystemExit('refused: the record was not made under this base by the current executor code')
    for k, e in rc['outputs'].items():
        if CO.sha(record_path.parent / e['path']) != e['sha256']: raise SystemExit(f'refused: record output {k} differs from its receipt')
    r = copy.deepcopy(base); pin = dict(reviewed_base=dict(path=str(base_path), sha256=CO.sha(base_path)), preflight_record=dict(path=str(record_path), sha256=CO.sha(record_path)))
    if executor in ('g2dx', 'g2pj', 'g2dx2', 'g2dx3'): r[sec].update(stage='run', pixels_released=True, **pin); changed = {(sec, k) for k in M.EXECUTION_FIELDS}
    elif executor in ('g2d2', 'g2d2v2'): r['g2'].update(stage='run', **pin); r['provider_screen']['network'] = True; changed = set(M.EXECUTION_FIELDS)
    else: r['g2p'].update(stage=stage, **pin); r['provider_screen']['network'] = stage == 'fetch'; changed = set(M.EXECUTION_FIELDS)
    a, b = copy.deepcopy(base), copy.deepcopy(r)
    for s, k in changed: a[s].pop(k, None); b[s].pop(k, None)
    if a != b: raise SystemExit('refused: the execution recipe would differ from the base beyond the release fields')
    CO.save_json(out, r); return out, CO.sha(out)


def main():
    ap = argparse.ArgumentParser(); [ap.add_argument(f'--{k}', required=True) for k in ('executor', 'stage', 'base', 'record', 'out')]; a = ap.parse_args()
    print(*make(a.executor, a.stage, a.base, a.record, a.out))


if __name__ == '__main__': main()
