"""Freeze an immutable generation of the visual-graph backend: sources (package, scripts, tests, candidate unit), the registered design /
recipe / panel, the OpenAPI contract, fixtures, evidence and ledgers, each bound by sha256 in source_manifest.json; refuses to overwrite an
existing generation. verify re-hashes a generation against its manifest (and the live sources against the snapshot).

  freeze_generation.py freeze --gen g1 [--fixtures DIR]
  freeze_generation.py verify --gen g1 [--live]"""
import argparse, hashlib, json, shutil, sys
from pathlib import Path
REPO = Path('/home/jubooz/landscape_signatures'); WF = REPO / 'v2_data/biel_visual_graph_tool_20261022'
PKG = REPO / 'graph_pipeline/attention_lane/biel_visual_graph'; SCR = REPO / 'scripts/biel_visual_graph'


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(8 << 20), b''): h.update(b)
    return h.hexdigest()


def sources():
    out = {}
    for base, rel in ((PKG, 'graph_pipeline/attention_lane/biel_visual_graph'), (SCR, 'scripts/biel_visual_graph')):
        for p in sorted(base.rglob('*')):
            if p.is_file() and '__pycache__' not in p.parts and '.pytest_cache' not in p.parts and p.suffix in ('.py', '.service', '.md', '.json'): out[f'{rel}/{p.relative_to(base)}'] = p
    return out


def freeze(gen, fixtures):
    G = WF / 'generations' / gen
    if G.exists(): sys.exit(f'refused: {G} exists (generations are immutable; use a new name)')
    tmp = G.with_name(G.name + '.tmp'); shutil.rmtree(tmp, ignore_errors=True); tmp.mkdir(parents=True)
    files = {}
    for rel, p in sources().items(): d = tmp / 'source' / rel; d.parent.mkdir(parents=True, exist_ok=True); shutil.copy2(p, d); files[f'source/{rel}'] = sha(d)
    for name in ('design_receipt.json', 'retrieval_recipe.json', 'panel.json', 'handoff_ack.json'):
        d = tmp / 'config' / name; d.parent.mkdir(parents=True, exist_ok=True); shutil.copy2(WF / name, d); files[f'config/{name}'] = sha(d)
    for sub in ('evidence', 'ledgers'):
        for p in sorted((WF / sub).glob('*.json')): d = tmp / sub / p.name; d.parent.mkdir(parents=True, exist_ok=True); shutil.copy2(p, d); files[f'{sub}/{p.name}'] = sha(d)
    if fixtures:
        for p in sorted(Path(fixtures).glob('*.json')): d = tmp / 'fixtures' / p.name; d.parent.mkdir(parents=True, exist_ok=True); shutil.copy2(p, d); files[f'fixtures/{p.name}'] = sha(d)
    sys.path[:0] = [str(SCR), str(REPO / 'graph_pipeline/attention_lane')]
    import api
    (tmp / 'api').mkdir(); (tmp / 'api/openapi.json').write_text(json.dumps(api.app.openapi(), indent=1)); files['api/openapi.json'] = sha(tmp / 'api/openapi.json')
    for extra in ('limitations.md', 'commands.md', 'performance.json', 'serving_bundle_manifest.json', 'verification.json', 'frontend_handoff.md', 'pytest.txt'):
        p = WF / 'staging' / extra
        if p.exists(): shutil.copy2(p, tmp / extra); files[extra] = sha(tmp / extra)
    man = dict(generation=gen, files=files, n_files=len(files), note='immutable: verify with freeze_generation.py verify --gen ' + gen)
    (tmp / 'source_manifest.json').write_text(json.dumps(man, indent=1)); tmp.rename(G); print(G, len(files), 'files; manifest', sha(G / 'source_manifest.json'))


def verify(gen, live):
    G = WF / 'generations' / gen; man = json.loads((G / 'source_manifest.json').read_text()); bad = [k for k, h in man['files'].items() if not (G / k).exists() or sha(G / k) != h]
    drift = []
    if live:
        for rel, p in sources().items():
            k = f'source/{rel}'
            if k not in man['files'] or sha(p) != man['files'][k]: drift.append(rel)
        drift += [k[len('source/'):] for k in man['files'] if k.startswith('source/') and k[len('source/'):] not in sources()]
    print(json.dumps(dict(generation=gen, files=len(man['files']), altered=bad, live_source_drift=drift if live else None, ok=not bad and not drift), indent=1)); sys.exit(0 if not bad and not drift else 2)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('cmd', choices=('freeze', 'verify')); ap.add_argument('--gen', required=True); ap.add_argument('--fixtures'); ap.add_argument('--live', action='store_true'); a = ap.parse_args()
    freeze(a.gen, a.fixtures) if a.cmd == 'freeze' else verify(a.gen, a.live)
