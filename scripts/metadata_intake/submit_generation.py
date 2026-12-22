"""Freeze an immutable metadata-intake generation (v2_data/predictive_landscape_metadata_recovery_20261027/generations/mN).

  submit_generation.py --rev mN --out BULK_OUT --recipe R --report REPORT.md --pytest-log PATH [--stages intake,...] [--config NAME ...] [--extras DIR]
                       [--closure CLOSURE.json] [--code-snapshot SHA256SUMS]
Copies the package and CLI / tests (source/), the recipe, handoffs, acknowledgements and manifests (config/), every listed stage's registered outputs,
its receipt and its review-gate files (outputs/<stage>/), the request ledger and its anchor when present, the report, test log and extras, with sha256
per file in source_manifest.json; every output is checked against its receipt; with --code-snapshot the package source must equal the snapshot taken
before network execution; refuses to overwrite an existing generation; files are made read-only. Supplied inputs are referenced by digest, not copied."""
import argparse, json, os, re, shutil, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'graph_pipeline/attention_lane'))
from metadata_intake import common as MC

SOURCES = [('graph_pipeline/attention_lane/metadata_intake', '*.py'), ('scripts/metadata_intake', '*.py')]
CONFIG = ['handoff.md', 'handoff_ack.json', 'supplied_metadata_manifest.json', 'request.json']


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--rev', required=True); ap.add_argument('--out', required=True); ap.add_argument('--recipe', required=True); ap.add_argument('--report', required=True); ap.add_argument('--pytest-log', required=True); ap.add_argument('--extras'); ap.add_argument('--closure'); ap.add_argument('--stages', default='intake'); ap.add_argument('--config', nargs='*', default=[]); ap.add_argument('--code-snapshot'); a = ap.parse_args()
    G = MC.WORK / 'generations' / a.rev
    if G.exists(): sys.exit(f'refused: {G} exists (generations are immutable)')
    tmp = G.with_name(G.name + '.tmp'); shutil.rmtree(tmp, ignore_errors=True); tmp.mkdir(parents=True); files = {}
    def put(src, rel): d = tmp / rel; d.parent.mkdir(parents=True, exist_ok=True); shutil.copy2(src, d); files[rel] = MC.sha_file(d)
    if a.code_snapshot:
        snap = {ln.split(None, 1)[1].strip(): ln.split(None, 1)[0] for ln in Path(a.code_snapshot).read_text().splitlines() if ln.strip()}
        for rel, pat in SOURCES:
            for p in sorted((MC.REPO / rel).glob(pat)):
                if p.name in snap and MC.sha_file(p) != snap[p.name]: sys.exit(f'refused: {rel}/{p.name} differs from the code snapshot taken before network execution')
    for rel, pat in SOURCES:
        for p in sorted((MC.REPO / rel).glob(pat)): put(p, f'source/{rel}/{p.name}')
    for name in CONFIG + list(a.config): put(MC.WORK / name, f'config/{name}')
    put(a.recipe, f'config/{Path(a.recipe).name}')
    out = Path(a.out); stages = a.stages.split(','); records = {}
    GATES = dict(provider_apple=['pilot_report.json', 'pilot_review.json'], provider_mapillary=['probe_report.json', 'probe_review.json'])
    for st in stages:
        rec = MC.load_json(out / st / f'{st}.json'); put(out / st / f'{st}.json', f'outputs/{st}/{st}.json'); records[st] = MC.sha_file(out / st / f'{st}.json')
        MC.required_outputs(st, list(rec['receipt']['outputs']), {k: e['path'] for k, e in rec['receipt']['outputs'].items()})
        for k, ent in rec['receipt']['outputs'].items():
            if MC.sha_file(out / st / ent['path']) != ent['sha256']: sys.exit(f'refused: {st} output {k} differs from its receipt')
            put(out / st / ent['path'], f'outputs/{st}/{ent["path"]}')
        for g in GATES.get(st, []): put(out / st / g, f'outputs/{st}/{g}')
    for name in ('request_ledger.jsonl', 'request_ledger.jsonl.anchor.json'):
        if (out / name).exists(): put(out / name, f'outputs/{name}')
    put(a.report, 'data_report.md'); put(a.pytest_log, 'pytest_log.txt')
    if a.closure: put(a.closure, 'closure.json')
    if a.extras:
        for p in sorted(Path(a.extras).rglob('*')):
            if p.is_file(): put(p, f'extras/{p.relative_to(a.extras)}')
    txt = Path(a.pytest_log).read_text(); m = re.search(r'(\d+) passed', txt)
    man = dict(revision=a.rev, frozen=MC.now(), recipe_sha256=MC.sha_file(a.recipe), stage_record_sha256=records, code={st: MC.code_hashes(MC.CODE[st]) for st in stages}, tests=dict(passed=int(m.group(1)) if m else None, failed=int(re.search(r'(\d+) failed', txt).group(1)) if re.search(r'(\d+) failed', txt) else 0),
               bulk_out=str(out), files=files, n_files=len(files))
    MC.save_json(tmp / 'source_manifest.json', man); os.replace(tmp, G)
    for p in G.rglob('*'): p.chmod(0o444 if p.is_file() else 0o555)
    print(G, len(files), 'files; manifest', MC.sha_file(G / 'source_manifest.json'))


if __name__ == '__main__': main()
