#!/usr/bin/env python
"""Release mutation check and finalisation timing on REAL bounded artefacts of the joint field, run only on a SCRATCH copy (adapted from the
accepted generation's scripts/biel_field_sc/release_mutation_check_sc.py, which is bound and unchanged). The bounded folder and arm A are
never written; their files are re-hashed before and after. The scratch holds copies of the evaluated protocol's evaluation, fits (model
files, statuses), selection and the inputs identity. The bounded evaluation must authenticate in bounded mode and be REFUSED in production;
each payload, fit or selection mutation must be refused with its reason; a pooled verdict over this fold (bounded mode, recomputed when
verified) must refuse every flipped field or identity. Timed: the pooled stage, its verification, and the sha256 rate of the evaluation's
payloads (finalisation_timing).
Usage: release_mutation_check_jf.py --gen <bounded folder> --protocol campaign_fold:3 --scratch <empty folder> --out <json> --timing <json>"""
import argparse, json, shutil, sys, time
from pathlib import Path
sys.path.insert(0, '/home/jubooz/landscape_signatures/graph_pipeline/attention_lane')
import numpy as np
from biel_field_jf import release as RL, evaluate as EV, stages as ST, common as CM


def tree_hashes(*roots):
    return {str(p): CM.sha_file(p) for r in roots for p in sorted(Path(r).rglob('*')) if p.is_file() and not p.name.endswith('.lock') and p.name != 'latest.pt'}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--gen', required=True); ap.add_argument('--protocol', default='campaign_fold:3'); ap.add_argument('--scratch', required=True)
    ap.add_argument('--out', required=True); ap.add_argument('--timing', required=True); a = ap.parse_args(); G, S = Path(a.gen), Path(a.scratch); tg = a.protocol.replace(':', '_')
    if S.exists() and any(S.iterdir()): raise SystemExit('scratch folder must be empty')
    protected = [G / 'runs' / tg / 'evaluation', G / 'runs' / tg / 'fits', CM.SC_OUT / 'runs' / tg / 'evaluation']; before = tree_hashes(*protected)
    (S / 'inputs').mkdir(parents=True); shutil.copyfile(G / 'inputs' / 'identity.json', S / 'inputs' / 'identity.json'); shutil.copyfile(G / 'runs' / tg / 'selection.json', (S / 'runs' / tg).mkdir(parents=True) or S / 'runs' / tg / 'selection.json')
    shutil.copytree(G / 'runs' / tg / 'evaluation', S / 'runs' / tg / 'evaluation', ignore=shutil.ignore_patterns('*.lock'))
    shutil.copytree(G / 'runs' / tg / 'fits', S / 'runs' / tg / 'fits', ignore=shutil.ignore_patterns('*.lock', 'latest.pt', 'residuals.npz'))
    ev = S / 'runs' / tg / 'evaluation'; res = dict(protocol=a.protocol, scratch=str(S), checks={})
    ok, info, c = EV.authenticate_evaluation(S, a.protocol, False); res['checks']['untouched (bounded mode)'] = dict(ok=bool(ok), info=info)
    okp, infop, _ = EV.authenticate_evaluation(S, a.protocol, True); res['checks']['untouched engineering cohort offered to production'] = dict(refused=not okp, reason=infop, passed=(not okp) and 'bounded' in str(infop))
    def mutate(name, path, fn, expect, production=False):
        orig = Path(path).read_bytes(); fn(Path(path)); ok, info, _ = EV.authenticate_evaluation(S, a.protocol, production); Path(path).write_bytes(orig)
        res['checks'][name] = dict(refused=not ok, reason=info, expected=expect, passed=(not ok) and expect in str(info))
    mutate('row panel changed', ev / 'rows.npz', lambda p: p.write_bytes(p.read_bytes() + b'0'), 'rows.npz differs')
    mutate('summary edited', ev / 'scores.json', lambda p: p.write_text(p.read_text().replace('"rows":', '"rows" :', 1)), 'scores.json differs')
    mutate('description panel changed', ev / 'description_rows.npz', lambda p: p.write_bytes(p.read_bytes() + b'0'), 'description_rows.npz differs')
    part = sorted((ev / 'parts').glob('law_B_pp.npy'))[0]; mutate('a law part changed', part, lambda p: p.write_bytes(p.read_bytes() + b'0'), 'part law_B_pp differs')
    sel = S / 'runs' / tg / 'selection.json'; mutate('weight selection changed', sel, lambda p: p.write_text(p.read_text().replace('"rho":', '"rho" :', 1)), 'selection changed')
    for arm in ('C', 'C_f'):
        mp = S / 'runs' / tg / 'fits' / arm / 'field_model.pt'; mutate(f'fit {arm} replaced', mp, lambda p: p.write_bytes(p.read_bytes() + b'0'), f'fit {arm} changed')
    c0 = (ev / 'complete.json').read_bytes(); cj = json.loads(c0); cj['bounded'] = False; (ev / 'complete.json').write_text(json.dumps(cj)); ok, info, _ = EV.authenticate_evaluation(S, a.protocol, True)
    res['checks']['completion relabelled unbounded, offered to production'] = dict(refused=not ok, reason=info, expected='bounded engineering fit', passed=(not ok) and 'bounded engineering fit' in str(info)); (ev / 'complete.json').write_bytes(c0)
    rec_p = CM.REPO / 'config/biel_field_jf_recipe_20261021.json'; cfgp = json.load(open(rec_p)); cfgp['plan']['final']['pooled'] = [a.protocol]; rsha = CM.sha_file(rec_p)
    t0 = time.time(); RL.pooled_stage(cfgp, rsha, S, lambda _: None, production=False); t_pool = time.time() - t0
    t0 = time.time(); ok, info = RL.verify_pooled(cfgp, S, False, rsha); t_ver = time.time() - t0
    res['checks']['pooled verdict untouched (bounded mode, recomputed)'] = dict(ok=bool(ok), info=info if isinstance(info, str) else 'verified by recomputation')
    pj = S / 'pooled' / 'pooled.json'; po = pj.read_bytes()
    for name, fn, expect in (('objective reading altered', lambda j: j['readings']['objective'].__setitem__('statement', 'ALTERED'), 'pooled field readings differs'),
                             ('T1 interval altered', lambda j: j['comparisons']['B_vs_A']['T1']['interval'].__setitem__('hi', -9.0), 'pooled field comparisons differs'),
                             ('T3 calibration relabelled', lambda j: j['comparisons']['B_vs_A']['T3']['calibration'].__setitem__('certified', not j['comparisons']['B_vs_A']['T3']['calibration']['certified']), 'pooled field comparisons differs'),
                             ('representation verdict flipped', lambda j: j['representation'].__setitem__('all_hold', not j['representation']['all_hold']), 'pooled field representation differs'),
                             ('consumed rows hash altered', lambda j: j['consumed'][a.protocol].__setitem__('rows_npz_sha256', '0' * 64), 'pooled field consumed differs'),
                             ('fold set altered', lambda j: j.__setitem__('folds', ['campaign_fold:0']), 'fold set'), ('recipe altered', lambda j: j.__setitem__('recipe_sha256', 'another'), 'another recipe'),
                             ('acceptance rule altered', lambda j: j.__setitem__('acceptance_rule_digest', '0' * 64), 'acceptance rule')):
        j = json.loads(po); fn(j); pj.write_text(json.dumps(j)); ok, info = RL.verify_pooled(cfgp, S, False, rsha); pj.write_bytes(po)
        res['checks'][f'pooled verdict: {name}'] = dict(refused=not ok, reason=info if isinstance(info, str) else None, expected=expect, passed=(not ok) and expect in (info if isinstance(info, str) else ''))
    (ev / 'complete.json').unlink(); ok, info, _ = EV.authenticate_evaluation(S, a.protocol, False); res['checks']['completion record removed'] = dict(refused=not ok, reason=info, passed=(not ok) and 'missing' in str(info))
    payload = [p for p in (G / 'runs' / tg / 'evaluation').rglob('*') if p.is_file()]; gb = sum(p.stat().st_size for p in payload) / 1e9; t0 = time.time()
    for p in payload: CM.sha_file(p)
    t_hash = time.time() - t0; after = tree_hashes(*protected)
    res['protected_unchanged'] = bool(before == after); res['protected_files'] = len(before)
    res['passed'] = res['protected_unchanged'] and res['checks']['untouched (bounded mode)']['ok'] and res['checks']['pooled verdict untouched (bounded mode, recomputed)']['ok'] and all(v.get('passed', False) for k, v in res['checks'].items() if k not in ('untouched (bounded mode)', 'pooled verdict untouched (bounded mode, recomputed)'))
    res['written'] = CM.now(); CM.save_json(a.out, res)
    rows = json.load(open(G / 'runs' / tg / 'evaluation' / 'scores.json'))['rows']
    CM.save_json(a.timing, dict(pooled_seconds_one_fold=t_pool, verify_pooled_seconds_one_fold=t_ver, evaluated_rows=rows, evaluation_payload_gb=gb, sha256_seconds=t_hash, sha256_gb_per_s=gb / max(t_hash, 1e-9),
                                note='measured on the scratch copy of the bounded fold-3 evaluation (the pooled verdict over that one fold, recomputed by its verification); the forecast scales by folds and rows', written=CM.now()))
    print(json.dumps(dict(passed=res['passed'], protected_unchanged=res['protected_unchanged'], failed=[k for k, v in res['checks'].items() if v.get('passed') is False or v.get('ok') is False], pooled_s=t_pool, verify_s=t_ver), indent=1)); sys.exit(0 if res['passed'] else 1)


if __name__ == '__main__':
    main()
