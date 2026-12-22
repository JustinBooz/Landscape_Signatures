#!/usr/bin/env python
"""Receipt of the joint visual / geographic field (engineering or production run; adapted from the accepted generation's writer, which is
bound and unchanged): binds the code that ran (this package, arm A's package and its read-only dependencies, the scripts, the recipe), the
bound inputs identity, every stage artefact found under --out, and EVERY certification reference of the generation named by --certify: the
battery is THAT generation's certify/cpu_tests_jf.xml (the writer refuses a missing or unclean battery and never reads another generation's
file name), and every reference is either populated (path, sha256, summary) or explicitly declared not applicable with its reason. With
--production the receipt first re-verifies every lane of the recipe plan and the pooled verdict from the artefacts (never from markers).
Usage: python scripts/biel_field_jf/write_receipt_jf.py --out <folder> --certify <engineering generation> [--recipe <json>] [--production [--bounded-ok
        [--exclude name ...]]] [--not-applicable name=reason ...]   (every reference is validated by certification_jf: present, digest bound and
        PASSING; a production receipt accepts no not-applicable entry; --bounded-ok / --exclude serve the engineering finalisation integration)"""
import argparse, json, sys, xml.etree.ElementTree as ET
from pathlib import Path
sys.path.insert(0, '/home/jubooz/landscape_signatures/graph_pipeline/attention_lane')
from biel_field_jf.common import REPO, code_hashes, sha_file, save_json, load_json, now, resolve
sys.path.insert(0, str(Path(__file__).resolve().parent))
SCRIPTS = sorted(str(p.relative_to(REPO)) for p in (REPO / 'scripts/biel_field_jf').glob('*') if p.suffix in ('.py', '.sh'))
# the certification set and its semantic checks: certification_jf.EXPECTED / validate (one definition for receipt, readiness, driver, launch)


def junit(p):
    r = ET.parse(p).getroot(); s = r if r.tag == 'testsuite' else r.find('testsuite')
    return dict(tests=int(s.get('tests')), failures=int(s.get('failures')), errors=int(s.get('errors')), skipped=int(s.get('skipped', 0)), seconds=float(s.get('time')))


def opt(p):
    try: return load_json(p)
    except Exception: return None


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--out', required=True); ap.add_argument('--recipe', default=str(REPO / 'config/biel_field_jf_recipe_20261021.json')); ap.add_argument('--certify', required=True)
    ap.add_argument('--production', action='store_true'); ap.add_argument('--bounded-ok', action='store_true', help='engineering finalisation integration only: the production path on a bounded bundle (lanes and pooled verdict verified in bounded mode; the receipt is labelled so and refused by every production check)')
    ap.add_argument('--not-applicable', action='append', default=[], help='engineering receipts only: name=reason (recorded verbatim); a production receipt accepts none')
    ap.add_argument('--exclude', nargs='*', default=[], help='with --bounded-ok only: references the finalisation integration itself produces')
    a = ap.parse_args(); out = Path(a.out); cert_root = Path(a.certify); cfg = load_json(a.recipe); na = dict(x.split('=', 1) for x in a.not_applicable); refusals = []
    if a.production and na: print('receipt refused:\n  a production receipt accepts no not-applicable certification reference'); sys.exit(1)
    if a.exclude and not (a.production and a.bounded_ok): print('receipt refused:\n  --exclude is only for the bounded finalisation integration'); sys.exit(1)
    import certification_jf as CJ
    print(f'receipt: validating the certification of {cert_root}', flush=True)
    val = CJ.validate(cert_root, a.recipe, tuple(set(na) | set(a.exclude))); refusals += val['refusals']
    certification = {k: dict(status='populated', **v) for k, v in val['references'].items()}
    for name in CJ.EXPECTED:
        if name in na: certification[name] = dict(status='not_applicable', reason=na[name], expected_path=str(cert_root / CJ.EXPECTED[name]))
        elif name in a.exclude: certification[name] = dict(status='excluded_integration', reason='produced by the finalisation integration this receipt belongs to', expected_path=str(cert_root / CJ.EXPECTED[name]))
    pt = cfg['evaluation'].get('pooled_t3') or {}; ptp = resolve(pt['certification']) if pt.get('certification') else None
    if ptp is None or not ptp.exists() or sha_file(ptp) != pt.get('certification_sha256'): refusals.append('the registered pooled T3 calibration is missing or differs from the recipe digest')
    ic = cfg['evaluation'].get('interval_certification'); icp = resolve(ic) if ic else None
    if icp is not None and icp.exists() and sha_file(icp) == cfg['evaluation'].get('interval_certification_sha256'): certification['interval_certification'] = dict(status='populated', path=str(icp), sha256=sha_file(icp))
    else: refusals.append('interval certification table missing or differs from the recipe digest')
    release = None
    if a.production:
        from biel_field_jf import release as RL
        prod = not a.bounded_ok; ver = {}
        for l in cfg['plan']['lanes']: print(f'receipt: verifying lane {l}', flush=True); ver[l] = RL.verify(cfg, out, l, production=prod)
        if not all(v['ok'] for v in ver.values()): refusals.append('lanes do not verify: ' + json.dumps({l: v['missing_required'] for l, v in ver.items() if not v['ok']}))
        print('receipt: verifying the pooled verdict by recomputation', flush=True); pok, pinfo = RL.verify_pooled(cfg, out, production=prod, rsha=sha_file(a.recipe))
        if not pok: refusals.append(f'pooled verdict does not verify: {pinfo}')
        release = dict(verification=ver, pooled_verification=pinfo, outcomes={p.name: sha_file(p) for p in sorted((out / 'logs').glob('outcomes_*.jsonl'))}, budget=opt(out / 'budget.json'),
                       pooled=dict(path=str(out / 'pooled' / 'pooled.json'), sha256=sha_file(out / 'pooled' / 'pooled.json') if (out / 'pooled' / 'pooled.json').exists() else None))
    if refusals:
        print('receipt refused:\n  ' + '\n  '.join(refusals)); sys.exit(1)
    doc = resolve(cfg['registered_in'])
    rec = dict(generation='biel_field_jf_20261021', folder=str(out), written=now(), mode=('production_path_bounded_integration' if a.bounded_ok else 'production') if a.production else 'engineering', certify=dict(generation=str(cert_root), excluded=sorted(a.exclude)), owner=dict(session_id='5822eb67-07bf-401f-a77e-540341b85fa4', session_title='Biel Study', agent='Claude Code'),
               recipe=dict(path=a.recipe, sha256=sha_file(a.recipe), registered_doc=str(doc), registered_doc_sha256=sha_file(doc) if doc.exists() else None),
               code=dict(package_and_dependencies=code_hashes(), scripts={s: sha_file(REPO / s) for s in SCRIPTS if (REPO / s).exists()}), certification=certification, inputs=opt(out / 'inputs' / 'identity.json'), release=release)
    runs = {}
    for rd in sorted((out / 'runs').glob('*')) if (out / 'runs').exists() else []:
        R = dict(pairs=opt(rd / 'pairs' / 'pairs.json'), lam=opt(rd / 'lambda.json'), adapter=opt(rd / 'adapter' / 'status.json'), fits={}, evaluation=None)
        for f in sorted((rd / 'fits').glob('*')) if (rd / 'fits').exists() else []:
            st = opt(f / 'status.json'); fr = opt(f / 'fit_record.json'); R['fits'][f.name] = dict(status=st, record=fr, curves_sha256=sha_file(f / 'curves.json') if (f / 'curves.json').exists() else None)
        c = opt(rd / 'evaluation' / 'complete.json'); S = opt(rd / 'evaluation' / 'scores.json')
        if c: R['evaluation'] = dict(complete=c, bounded=c.get('bounded'), arms=(S or {}).get('arms'), missing_arms=(S or {}).get('missing_arms'))
        runs[rd.name] = R
    rec['runs'] = runs; rec['pooled'] = opt(out / 'pooled' / 'pooled.json')
    rec['exports'] = {e.name: dict(manifest_sha256=sha_file(e / 'manifest.json'), jf_manifest_sha256=sha_file(e / 'jf_manifest.json') if (e / 'jf_manifest.json').exists() else None, examples_sha256=sha_file(e / 'examples.json') if (e / 'examples.json').exists() else None) for e in sorted((out / 'export').glob('*')) if (out / 'export').exists() and e.is_dir() and not e.name.endswith('.tmp') and (e / 'manifest.json').exists()}
    rec['outer_test_rows_read'] = 0; rec['outer_test_note'] = 'the cache holds only frozen train / validation rows; every table load refuses a row outside splits 0 / 1'
    rec['claims'] = 'engineering receipt: what ran, on which inputs, with which code and certification; no landscape result is claimed by this file'
    save_json(out / 'engineering_receipt.json', rec); print('receipt written', out / 'engineering_receipt.json')


if __name__ == '__main__':
    main()
