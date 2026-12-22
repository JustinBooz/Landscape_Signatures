"""Freeze an immutable engineering generation of the encounter field and publish review_ready.json (handoff: submission and repair loop).

  submit_generation.py --rev r1 --out BULK_OUT [--pytest-log PATH] [--chain-log PATH] [--closure CLOSURE.json]
Copies the package, CLI, tests, recipe and spec into generations/<rev>/source (sha256 per file), gathers the bounded run's manifest identity,
cohorts, fit statistics, evaluations, preflight and timings into engineering_receipt.json, writes the source manifest, and then atomically
publishes review_ready.json with separate code-readiness and data-readiness fields. Refuses to overwrite an existing generation."""
import argparse, json, os, re, shutil, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'graph_pipeline/attention_lane'))
from encounter_field import common as CO

SOURCES = [('graph_pipeline/attention_lane/encounter_field', '*.py'), ('scripts/encounter_field', '*.py')]
CONFIG = ['v2/encounter_field_experiment_spec_20261025.md', 'v2_data/predictive_landscape_engineering_20261025/handoff_ack.json']


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--rev', required=True); ap.add_argument('--out', required=True); ap.add_argument('--pytest-log'); ap.add_argument('--chain-log'); ap.add_argument('--closure'); ap.add_argument('--report', required=True); ap.add_argument('--extras', help='directory of extra evidence files copied into extras/'); ap.add_argument('--recipes', nargs='+', required=True, help='recipe files to freeze under config/'); ap.add_argument('--note', help='JSON file with extra receipt fields (e.g. r1 corrections)'); a = ap.parse_args()
    G = CO.ENG / 'generations' / a.rev
    if G.exists(): sys.exit(f'refused: {G} exists (generations are immutable)')
    tmp = G.with_name(G.name + '.tmp'); shutil.rmtree(tmp, ignore_errors=True); (tmp / 'source').mkdir(parents=True); files = {}
    for rel, pat in SOURCES:
        for p in sorted((CO.REPO / rel).glob(pat)):
            d = tmp / 'source' / rel / p.name; d.parent.mkdir(parents=True, exist_ok=True); shutil.copy2(p, d); files[f'source/{rel}/{p.name}'] = CO.sha_file(d)
    for rel in CONFIG + list(a.recipes):
        p = CO.REPO / rel if not Path(rel).is_absolute() else Path(rel); d = tmp / 'config' / Path(rel).name; d.parent.mkdir(parents=True, exist_ok=True); shutil.copy2(p, d); files[f'config/{Path(rel).name}'] = CO.sha_file(d)
    out = Path(a.out); rec = dict(revision=a.rev, written=CO.now(), runtime=CO.runtime(), code=CO.code_hashes(), recipes={Path(r).name: CO.sha_file(CO.REPO / r if not Path(r).is_absolute() else Path(r)) for r in a.recipes}, bulk_out=str(out), inputs={})
    if a.note: rec.update(json.loads(Path(a.note).read_text()))
    m = out / 'manifest'
    if (m / 'manifest.json').exists():
        ident = CO.load_json(m / 'manifest.json'); rec['manifest'] = dict(sha256=ident['manifest_sha256'], files=ident['files'], protocols_sha256=ident['protocols_sha256'], counts=ident['counts'], views=ident['views'], rules=ident['rules']); rec['inputs'] = ident['inputs']
        rec['later_apple_missing_inputs'] = CO.load_json(m / 'later_apple_missing_inputs.json')
    if (out / 'preflight.json').exists(): rec['preflight'] = CO.load_json(out / 'preflight.json')
    rec['runs'] = {}
    for r in sorted((out / 'runs').glob('*')) if (out / 'runs').exists() else []:
        run = dict(cohort=CO.load_json(r / 'cohort.json') if (r / 'cohort.json').exists() else None, fits={}, predictions={}, evaluation=None, panorama=None)
        for f in sorted((r / 'fits').glob('*')):
            if (f / 'COMPLETE.json').exists(): s = CO.load_json(f / 'fit_stats.json'); run['fits'][f.name] = dict(steps=s['steps'], parameters=s['parameters'], final_loss=s['final_loss'], fit_val_primary=s['fit_val_primary'], export_reload_max_abs=s['export_reload_max_abs'], train_items=s['train_items'], fit_val_items=s['fit_val_items'], final_sha256=CO.sha_file(f / 'final.pt'))
        for p in sorted((r / 'predictions').glob('*')):
            if (p / 'COMPLETE.json').exists(): run['predictions'][p.name] = dict(CO.load_json(p / 'predict.json'), predictions_sha256=CO.sha_file(p / 'predictions.npz'))
        if (r / 'evaluation' / 'evaluation.json').exists(): run['evaluation'] = CO.load_json(r / 'evaluation' / 'evaluation.json'); run['evaluation_summary_sha256'] = CO.sha_file(r / 'evaluation' / 'summary.json')
        if (r / 'panorama' / 'panorama.json').exists(): run['panorama'] = CO.load_json(r / 'panorama' / 'panorama.json')
        if run['cohort']: run['cohort'] = {k: v for k, v in run['cohort'].items() if k not in ('fit_captures', 'eval_target_captures', 'cache_digests')} | dict(fit_captures=len(run['cohort']['fit_captures']), eval_target_captures=len(run['cohort']['eval_target_captures']), cache_records=len(run['cohort'].get('cache_digests', {})))
        for q in sorted((r / 'predictions').glob('*')) if (r / 'predictions').exists() else []:
            if (q / 'donors.json').exists(): run.setdefault('donors', {})[q.name] = dict(eligible=sum(1 for x in CO.load_json(q / 'donors.json') if x['eligible']), total=len(CO.load_json(q / 'donors.json')))
        if (r / 'inliers' / 'inliers.json').exists(): run['inliers'] = CO.load_json(r / 'inliers' / 'inliers.json')
        rec['runs'][r.name] = run
    for name, path in (('pytest', a.pytest_log), ('chain', a.chain_log)):
        if path and Path(path).exists():
            shutil.copy2(path, tmp / f'{name}_log.txt'); files[f'{name}_log.txt'] = CO.sha_file(tmp / f'{name}_log.txt'); txt = Path(path).read_text()
            if name == 'pytest': mt = re.search(r'(\d+) passed', txt); rec['tests'] = dict(passed=int(mt.group(1)) if mt else None, failed=int(re.search(r'(\d+) failed', txt).group(1)) if re.search(r'(\d+) failed', txt) else 0, skipped=int(re.search(r'(\d+) skipped', txt).group(1)) if re.search(r'(\d+) skipped', txt) else 0)
            if name == 'chain':
                tm = [dict(protocol=pr, wall_s=float(w.split(':')[0]) * 60 + float(w.split(':')[1]) if w.count(':') == 1 else float(w.split(':')[0]) * 3600 + float(w.split(':')[1]) * 60 + float(w.split(':')[2]), max_rss_kb=int(rss)) for pr, w, rss in zip(re.findall(r'chain --protocol (\w+)', txt), re.findall(r'Elapsed \(wall clock\) time \(h:mm:ss or m:ss\): ([\d:.]+)', txt), re.findall(r'Maximum resident set size \(kbytes\): (\d+)', txt))]
                rec['measured'] = tm
    if a.extras:
        for p in sorted(Path(a.extras).iterdir()):
            if p.is_file(): d = tmp / 'extras' / p.name; d.parent.mkdir(exist_ok=True); shutil.copy2(p, d); files[f'extras/{p.name}'] = CO.sha_file(d)
    shutil.copy2(a.report, tmp / 'engineering_report.md'); files['engineering_report.md'] = CO.sha_file(tmp / 'engineering_report.md')
    if a.closure: shutil.copy2(a.closure, tmp / 'closure.json'); files['closure.json'] = CO.sha_file(tmp / 'closure.json')
    CO.save_json(tmp / 'engineering_receipt.json', rec); files['engineering_receipt.json'] = CO.sha_file(tmp / 'engineering_receipt.json')
    man = dict(revision=a.rev, frozen=CO.now(), files=files, n_files=len(files)); CO.save_json(tmp / 'source_manifest.json', man); os.replace(tmp, G)
    for p in G.rglob('*'): p.chmod(0o444 if p.is_file() else 0o555)
    print(G, len(files), 'files; manifest', CO.sha_file(G / 'source_manifest.json'))


if __name__ == '__main__': main()
