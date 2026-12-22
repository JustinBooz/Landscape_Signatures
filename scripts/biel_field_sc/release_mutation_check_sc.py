#!/usr/bin/env python
"""Release mutation check on REAL bounded artefacts, run only on a SCRATCH copy (the engineering generation and r3 are never written; their
files are re-hashed before and after). The scratch generation holds copies of the evaluated protocol's evaluation and fit folders and a
copy of the inputs identity; r3 is reached through a scratch tree of symlinks with copies of exactly the files a mutation alters. The
engineering evaluation is a bounded cohort (its fits ran under an engineering epoch cap): the untouched copy must authenticate in bounded
mode and be REFUSED in production mode; each payload mutation must be refused (bounded mode) with its specific reason; a completion record
relabelled unbounded must still be refused in production by the fits' own records.
Usage: release_mutation_check_sc.py --gen <engineering generation> --protocol campaign_fold:3 --scratch <empty folder> [--out <json>]"""
import argparse, json, os, shutil, sys
from pathlib import Path
sys.path.insert(0, '/home/jubooz/landscape_signatures/graph_pipeline/attention_lane')
import numpy as np, torch
from biel_field_sc import release as RL, common as CM


def tree_hashes(*roots):
    return {str(p): CM.sha_file(p) for r in roots for p in sorted(Path(r).rglob('*')) if p.is_file() and not p.name.endswith('.lock')}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--gen', required=True); ap.add_argument('--protocol', default='campaign_fold:3'); ap.add_argument('--scratch', required=True); ap.add_argument('--out'); a = ap.parse_args()
    G, S = Path(a.gen), Path(a.scratch); tg = a.protocol.replace(':', '_'); r3 = CM.R3_OUT
    if S.exists() and any(S.iterdir()): raise SystemExit('scratch folder must be empty')
    protected = [G / 'runs' / tg / 'evaluation', G / 'runs' / tg / 'fits', r3 / 'runs' / tg / 'evaluation']; before = tree_hashes(*protected)
    before_atoms = {str(r3 / 'runs' / tg / 'atoms' / 'atoms.json'): CM.sha_file(r3 / 'runs' / tg / 'atoms' / 'atoms.json')}
    (S / 'inputs').mkdir(parents=True); shutil.copyfile(G / 'inputs' / 'identity.json', S / 'inputs' / 'identity.json')
    shutil.copytree(G / 'runs' / tg / 'evaluation', S / 'runs' / tg / 'evaluation', ignore=shutil.ignore_patterns('*.lock')); shutil.copytree(G / 'runs' / tg / 'fits', S / 'runs' / tg / 'fits', ignore=shutil.ignore_patterns('*.lock', 'latest.pt'))
    s3 = S / 'r3'; (s3 / 'runs' / tg / 'atoms').mkdir(parents=True); (s3 / 'runs' / tg / 'evaluation').mkdir(parents=True)
    os.symlink(r3 / 'runs' / tg / 'atoms' / 'atoms.npz', s3 / 'runs' / tg / 'atoms' / 'atoms.npz'); shutil.copyfile(r3 / 'runs' / tg / 'atoms' / 'atoms.json', s3 / 'runs' / tg / 'atoms' / 'atoms.json')
    for n in ('complete.json', 'rows.npz'): shutil.copyfile(r3 / 'runs' / tg / 'evaluation' / n, s3 / 'runs' / tg / 'evaluation' / n)
    RL.R3_OUT = s3; ev = S / 'runs' / tg / 'evaluation'; res = dict(protocol=a.protocol, scratch=str(S), checks={})
    ok, info, c = RL.authenticate_evaluation(S, a.protocol, False); res['checks']['untouched'] = dict(ok=bool(ok), info=info if isinstance(info, str) else 'authenticated (bounded mode)')
    okp, infop, _ = RL.authenticate_evaluation(S, a.protocol, True)
    res['checks']['untouched engineering cohort offered to production'] = dict(refused=not okp, reason=infop if isinstance(infop, str) else None, expected='bounded', passed=(not okp) and 'bounded' in (infop if isinstance(infop, str) else ''))
    def mutate(name, path, fn, expect):
        orig = Path(path).read_bytes(); fn(Path(path)); ok, info, _ = RL.authenticate_evaluation(S, a.protocol, False); Path(path).write_bytes(orig)
        res['checks'][name] = dict(refused=not ok, reason=info if isinstance(info, str) else None, expected=expect, passed=(not ok) and expect in (info if isinstance(info, str) else ''))
    def npz_edit(p):
        z = dict(np.load(p)); k = 'sc_pp__es_bands'; z[k] = z[k] + 0.5; np.savez(p, **z); os.replace(str(p) + '.npz', p) if Path(str(p) + '.npz').exists() else None
    mutate('row panel rewritten (+0.5 on the primary law)', ev / 'rows.npz', npz_edit, 'rows.npz differs')
    mutate('summary edited', ev / 'scores.json', lambda p: p.write_text(p.read_text().replace('"rows":', '"rows" :', 1)), 'scores.json differs')
    mutate('description panel changed', ev / 'description_rows.npz', lambda p: p.write_bytes(p.read_bytes() + b'0'), 'description_rows.npz differs')
    mutate('registered fit replaced', S / 'runs' / tg / 'fits' / 'sc' / 'field_model.pt', lambda p: torch.save(dict(model={}), p), 'fit sc changed')
    mutate('residual diagnostics replaced', S / 'runs' / tg / 'fits' / 'sc' / 'residuals.npz', lambda p: p.write_bytes(p.read_bytes() + b'0'), 'residual diagnostics of sc changed')
    mutate('atoms record changed', s3 / 'runs' / tg / 'atoms' / 'atoms.json', lambda p: p.write_text(p.read_text().replace('"binding": "', '"binding": "x', 1)), 'atoms changed')
    mutate('r3 baseline payload changed', s3 / 'runs' / tg / 'evaluation' / 'rows.npz', lambda p: p.write_bytes(p.read_bytes() + b'0'), 'r3 baseline payload changed')
    c0 = (ev / 'complete.json').read_bytes(); cj = json.loads(c0); cj['bounded'] = False; (ev / 'complete.json').write_text(json.dumps(cj)); ok, info, _ = RL.authenticate_evaluation(S, a.protocol, True)
    res['checks']['completion record relabelled unbounded, offered to production'] = dict(refused=not ok, reason=info, expected='bounded engineering fit', passed=(not ok) and 'bounded engineering fit' in info); (ev / 'complete.json').write_bytes(c0)
    cap = json.load(open(CM.REPO / 'config/biel_field_sc_recipe_20261020.json'))['field']['epochs']; sp = {v: S / 'runs' / tg / 'fits' / v / 'status.json' for v in json.loads(c0)['fits']}; so = {v: p.read_bytes() for v, p in sp.items()}
    for v, p in sp.items(): j = json.loads(so[v]); j.update(bounded=False, epochs_cap=cap); p.write_text(json.dumps(j))
    cj = json.loads(c0); cj['bounded'] = False; (ev / 'complete.json').write_text(json.dumps(cj)); ok, info, _ = RL.authenticate_evaluation(S, a.protocol, True)
    res['checks']['fit statuses and completion record relabelled unbounded, offered to production'] = dict(refused=not ok, reason=info, expected='model file records a bounded engineering fit', passed=(not ok) and 'model file records a bounded engineering fit' in info)
    for v, p in sp.items(): p.write_bytes(so[v])
    (ev / 'complete.json').write_bytes(c0)
    # the pooled verdict over this fold (bounded mode) is recomputed when verified: every flip of a stored field or identity is refused (review r1, R1-4)
    rec_p = CM.REPO / 'config/biel_field_sc_recipe_20261020.json'; cfgp = json.load(open(rec_p)); cfgp['plan']['final']['pooled'] = [a.protocol]; rsha = CM.sha_file(rec_p)
    RL.pooled_stage(cfgp, rsha, S, lambda _: None, production=False); ok, info = RL.verify_pooled(cfgp, S, False, rsha)
    res['checks']['pooled verdict untouched (bounded mode, recomputed)'] = dict(ok=bool(ok), info=info if isinstance(info, str) else 'verified by recomputation')
    pj = S / 'pooled' / 'pooled.json'; po = pj.read_bytes()
    for name, fn, expect in (('accepted flipped', lambda j: j.__setitem__('accepted', not j['accepted']), "['accepted']"), ('reading altered', lambda j: j.__setitem__('reading', 'ALTERED'), "['reading']"),
                             ('E1 interval altered', lambda j: j['criteria']['E1_primary']['interval'].__setitem__('hi', -9.0), "['criteria']"),
                             ('consumed rows hash altered', lambda j: j['consumed'][a.protocol].__setitem__('rows_npz_sha256', '0' * 64), a.protocol),
                             ('consumed completion hash altered', lambda j: j['consumed'][a.protocol].__setitem__('complete_json_sha256', '0' * 64), a.protocol),
                             ('consumed description hash altered', lambda j: j['consumed'][a.protocol].__setitem__('description_npz_sha256', '0' * 64), a.protocol),
                             ('fold set altered', lambda j: j.__setitem__('folds', ['campaign_fold:0']), 'fold set'), ('recipe altered', lambda j: j.__setitem__('recipe_sha256', 'another'), 'another recipe')):
        j = json.loads(po); fn(j); pj.write_text(json.dumps(j)); ok, info = RL.verify_pooled(cfgp, S, False, rsha); pj.write_bytes(po)
        res['checks'][f'pooled verdict: {name}'] = dict(refused=not ok, reason=info if isinstance(info, str) else None, expected=expect, passed=(not ok) and expect in (info if isinstance(info, str) else ''))
    (ev / 'complete.json').unlink(); ok, info, _ = RL.authenticate_evaluation(S, a.protocol, False); res['checks']['completion record removed'] = dict(refused=not ok, reason=info, passed=(not ok) and 'no completion record' in info)
    after = tree_hashes(*protected); after_atoms = {k: CM.sha_file(k) for k in before_atoms}
    res['protected_unchanged'] = bool(before == after and before_atoms == after_atoms); res['protected_files'] = len(before) + len(before_atoms)
    res['passed'] = res['protected_unchanged'] and res['checks']['untouched']['ok'] and res['checks']['pooled verdict untouched (bounded mode, recomputed)']['ok'] and all(v.get('passed', False) for k, v in res['checks'].items() if k not in ('untouched', 'pooled verdict untouched (bounded mode, recomputed)')); res['written'] = CM.now()
    if a.out: CM.save_json(a.out, res)
    print(json.dumps(res, indent=1)); sys.exit(0 if res['passed'] else 1)


if __name__ == '__main__':
    main()
