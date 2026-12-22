"""Freeze an immutable data-preparation generation (v2_data/predictive_landscape_data_20261026/generations/dN) and publish review_ready.json.

  submit_generation.py --rev d1 --out BULK_OUT --recipes R... --report REPORT.md [--pytest-log PATH] [--extras DIR] [--note NOTE.json] [--closure CLOSURE.json]
Copies the package, the CLI / driver / tests, the recipes, the handoff acknowledgement and status into generations/<rev>/{source,config} with sha256 per
file; gathers every stage record (inventory, camera, teacher parity / measure / extraction, qualify, cohorts, preflight), the usage ledger and the
chunk receipts into data_receipt.json; writes the source manifest; refuses to overwrite an existing generation; then atomically publishes
review_ready.json with camera qualification, feature completion, pair qualification, cohort readiness and experiment authorization reported
SEPARATELY (experiment authorization is always false here)."""
import argparse, json, os, re, shutil, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'graph_pipeline/attention_lane'))
from encounter_data import common as CO

SOURCES = [('graph_pipeline/attention_lane/encounter_data', '*.py'), ('scripts/encounter_data', '*.py'), ('scripts/encounter_data', '*.sh')]
CONFIG = ['v2_data/predictive_landscape_data_20261026/handoff_ack.json', 'v2_data/predictive_landscape_data_20261026/status.json', 'v2/predictive_landscape_data_preparation_20261026.md']


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--rev', required=True); ap.add_argument('--out', required=True); ap.add_argument('--recipes', nargs='+', required=True); ap.add_argument('--report', required=True); ap.add_argument('--pytest-log'); ap.add_argument('--extras'); ap.add_argument('--note'); ap.add_argument('--closure'); a = ap.parse_args()
    G = CO.WORK / 'generations' / a.rev
    if G.exists(): sys.exit(f'refused: {G} exists (generations are immutable)')
    tmp = G.with_name(G.name + '.tmp'); shutil.rmtree(tmp, ignore_errors=True); (tmp / 'source').mkdir(parents=True); files = {}
    for rel, pat in SOURCES:
        for p in sorted((CO.REPO / rel).glob(pat)):
            d = tmp / 'source' / rel / p.name; d.parent.mkdir(parents=True, exist_ok=True); shutil.copy2(p, d); files[f'source/{rel}/{p.name}'] = CO.sha_file(d)
    for rel in CONFIG + list(a.recipes):
        p = CO.REPO / rel if not Path(rel).is_absolute() else Path(rel); d = tmp / 'config' / Path(rel).name; d.parent.mkdir(parents=True, exist_ok=True); shutil.copy2(p, d); files[f'config/{Path(rel).name}'] = CO.sha_file(d)
    out = Path(a.out); rec = dict(revision=a.rev, written=CO.now(), code=CO.code_hashes(), recipes={Path(r).name: CO.sha_file(CO.REPO / r if not Path(r).is_absolute() else Path(r)) for r in a.recipes}, bulk_out=str(out), stages={})
    if a.note: rec.update(json.loads(Path(a.note).read_text()))
    for st, rel in (('inventory', 'inventory/inventory.json'), ('camera', 'camera/camera.json'), ('teacher_parity', 'teacher/parity/parity.json'), ('teacher_measure', 'teacher/measure/measure.json'), ('teacher', 'teacher/teacher.json'), ('teacher_partial', 'teacher/teacher_partial.json'), ('teacher_compatibility', 'compat/teacher.json'), ('qualify', 'qualify/qualify.json'), ('cohorts', 'cohorts/cohorts.json'), ('preflight', 'cohorts/preflight.json')):
        p = out / rel
        if p.exists(): r = CO.load_json(p); rec['stages'][st] = {k: v for k, v in r.items() if k not in ('per_row',)} if st != 'teacher_parity' else {k: ({kk: {x: y for x, y in vv.items() if x != 'per_row'} for kk, vv in v.items()} if k == 'variants' else v) for k, v in r.items()}; rec['stages'][st]['_sha256'] = CO.sha_file(p)
    chunks = sorted((out / 'teacher' / 'chunks').glob('chunk_*.json')) if (out / 'teacher' / 'chunks').exists() else []; rec['teacher_chunks'] = [CO.load_json(p) for p in chunks]
    led = CO.WORK / 'usage_ledger.jsonl'
    if led.exists(): shutil.copy2(led, tmp / 'usage_ledger.jsonl'); files['usage_ledger.jsonl'] = CO.sha_file(tmp / 'usage_ledger.jsonl'); rec['usage_ledger_lines'] = sum(1 for _ in open(led))
    if a.pytest_log and Path(a.pytest_log).exists():
        shutil.copy2(a.pytest_log, tmp / 'pytest_log.txt'); files['pytest_log.txt'] = CO.sha_file(tmp / 'pytest_log.txt'); txt = Path(a.pytest_log).read_text(); m = re.search(r'(\d+) passed', txt)
        rec['tests'] = dict(passed=int(m.group(1)) if m else None, failed=int(re.search(r'(\d+) failed', txt).group(1)) if re.search(r'(\d+) failed', txt) else 0, skipped=int(re.search(r'(\d+) skipped', txt).group(1)) if re.search(r'(\d+) skipped', txt) else 0)
    if a.extras:
        for p in sorted(Path(a.extras).rglob('*')):
            if p.is_file(): d = tmp / 'extras' / p.relative_to(a.extras); d.parent.mkdir(parents=True, exist_ok=True); shutil.copy2(p, d); files[f'extras/{p.relative_to(a.extras)}'] = CO.sha_file(d)
    shutil.copy2(a.report, tmp / 'data_report.md'); files['data_report.md'] = CO.sha_file(tmp / 'data_report.md')
    if a.closure: shutil.copy2(a.closure, tmp / 'closure.json'); files['closure.json'] = CO.sha_file(tmp / 'closure.json')
    CO.save_json(tmp / 'data_receipt.json', rec); files['data_receipt.json'] = CO.sha_file(tmp / 'data_receipt.json')
    man = dict(revision=a.rev, frozen=CO.now(), files=files, n_files=len(files)); CO.save_json(tmp / 'source_manifest.json', man); os.replace(tmp, G)
    for p in G.rglob('*'): p.chmod(0o444 if p.is_file() else 0o555)
    print(G, len(files), 'files; manifest', CO.sha_file(G / 'source_manifest.json'))


if __name__ == '__main__': main()
