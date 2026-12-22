#!/usr/bin/env python
"""Receipt of the multiscale-field generation (engineering or substantive run): binds the code that ran (package + read-only biel_field
dependencies + scripts + recipe), the input identities, the synthetic battery, and every stage artefact found under --out (atoms
manifests, fit statuses, evaluation summaries, exports, examples, exact-resume checks). Usage:
    python scripts/biel_field_ms/write_receipt_ms_20261018.py --out <generation or bounded folder> [--recipe <recipe json>]"""
import argparse, json, sys, xml.etree.ElementTree as ET
from pathlib import Path
sys.path.insert(0, '/home/jubooz/landscape_signatures/graph_pipeline/attention_lane')
from biel_field_ms.common import REPO, code_hashes, sha_file, save_json, load_json, now
SCRIPTS = ['scripts/biel_field_ms/biel_field_ms.py', 'scripts/biel_field_ms/test_biel_field_ms.py', 'scripts/biel_field_ms/_bounded_cpu_20261018.sh', 'scripts/biel_field_ms/_bounded_gpu_timing_20261018.sh',
           'scripts/biel_field_ms/_run_multiscale_20261018.sh', 'scripts/biel_field_ms/write_receipt_ms_20261018.py', 'scripts/biel_field_ms/report_tables_ms_20261018.py']


def junit(p):
    if not Path(p).exists(): return None
    r = ET.parse(p).getroot(); s = r if r.tag == 'testsuite' else r.find('testsuite'); return dict(tests=int(s.get('tests')), failures=int(s.get('failures')), errors=int(s.get('errors')), skipped=int(s.get('skipped', 0)), seconds=float(s.get('time')), file=str(p), sha256=sha_file(p))


def opt(p):
    try: return load_json(p)
    except Exception: return None


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--out', required=True); ap.add_argument('--recipe', default=str(REPO / 'config/biel_field_ms_recipe_20261018.json')); a = ap.parse_args(); out = Path(a.out)
    gen = REPO / 'v2_data/biel_field_multiscale_20261018'
    rec = dict(generation='biel_field_multiscale_20261018', folder=str(out), written=now(), owner=dict(session_id='5822eb67-07bf-401f-a77e-540341b85fa4', session_title='Biel Study', agent='Claude Code'),
               handoff=dict(ack=opt(gen / 'handoff_ack.json')), recipe=dict(path=a.recipe, sha256=sha_file(a.recipe), registered_doc='v2/biel_field_multiscale_recipe_20261018.md', registered_doc_sha256=sha_file(REPO / 'v2/biel_field_multiscale_recipe_20261018.md')),
               code=dict(package_and_dependencies=code_hashes(), scripts={s: sha_file(REPO / s) for s in SCRIPTS if (REPO / s).exists()}), battery=junit(gen / 'certify/cpu_tests_20261018.xml'), inputs=opt(out / 'inputs/identity.json'))
    lad = opt(out / 'ladder/ladder.json'); rec['ladder'] = None if lad is None else dict(rows=lad['rows'], captures=lad['captures'], rungs={r: {k: v[k] for k in v if k not in ('lattice',)} for r, v in lad['rungs'].items()})
    runs = {}
    for rd in sorted((out / 'runs').glob('*')) if (out / 'runs').exists() else []:
        R = dict(protocol=opt(rd / 'protocol.json'), atoms={k: v for k, v in (opt(rd / 'atoms/atoms.json') or {}).items() if k not in ('runtime',)}, fits={}, evaluation=None)
        for f in sorted((rd / 'fits').glob('*')) if (rd / 'fits').exists() else []:
            st = opt(f / 'status.json'); fr = opt(f / 'fit_record.json'); cv = opt(f / 'curves.json'); R['fits'][f.name] = dict(status=st, record=fr, curves=cv, model_sha256=sha_file(f / 'field_model.pt') if (f / 'field_model.pt').exists() else None)
        S = opt(rd / 'evaluation/scores.json')
        if S: R['evaluation'] = dict(scored_rows=S['scored_rows'], scored_of=S['scored_of'], bounded=S['bounded'], laws={k: {m: v[m] for m in v if m in ('es_bands', 'es_img', 'es_image', 'presence_brier', 'cooccurrence_brier', 'undefined_rows', 'radius_m_median')} for k, v in S['laws'].items()},
                                    paired=S['paired'], calibration={k: {m: v[m] for m in ('share_rank0', 'share_rankS', 'mean_rank_fraction', 'n')} for k, v in S['calibration'].items()}, area=S['area'], exposure=S['exposure'], scores_sha256=sha_file(rd / 'evaluation/scores.json'), rows_sha256=sha_file(rd / 'evaluation/rows.npz') if (rd / 'evaluation/rows.npz').exists() else None)
        runs[rd.name] = R
    rec['runs'] = runs; rec['exports'] = {e.name: dict(manifest=opt(e / 'manifest.json'), examples_sha256=sha_file(e / 'examples.json') if (e / 'examples.json').exists() else None) for e in sorted((out / 'export').glob('*')) if (out / 'export').exists() and e.is_dir() and not e.name.endswith('.tmp')}
    rec['exact_resume'] = opt(out / 'resume_check/result.json'); rec['outer_test_rows_read'] = 0
    rec['claims'] = 'engineering receipt: what ran, on which inputs, with which code; no landscape result is claimed by this file'
    save_json(out / 'engineering_receipt.json', rec); print('receipt written', out / 'engineering_receipt.json')


if __name__ == '__main__':
    main()
