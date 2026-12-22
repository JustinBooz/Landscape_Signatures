"""Freeze generation g2 of the visual-graph backend: ONLY the g2 visual enrichment owned by the backend (explicit list), the unchanged g1
sources it runs on (bound by their g1 hashes, not copied), and the files changed concurrently by the website integration (recorded as
mutable exclusions with the digest observed, never certified). Any other drift from g1 refuses the freeze. Generations are immutable.

  freeze_g2.py freeze [--gen g2]        writes v2_data/biel_visual_graph_tool_20261022/generations/<gen>/
  freeze_g2.py verify [--gen g2]        re-hashes the generation, the owned live files and the g1-bound dependencies"""
import argparse, hashlib, json, shutil, sys, time
from pathlib import Path
REPO = Path('/home/jubooz/landscape_signatures'); WF = REPO / 'v2_data/biel_visual_graph_tool_20261022'; SCR = 'scripts/biel_visual_graph'
BULK = Path('/media/jubooz/EXTERNAL_2/biel_visual_graph_20261022'); FIX = BULK / 'fixtures_g2'
OWNED = [f'{SCR}/{p}' for p in ('attention_fields.py', 'api_visual.py', 'engine.py', 'visual_schema.py', 'certify_attention.py', 'certify_visual_routes.py', 'freeze_g2.py', 'tests/test_visual_g2.py')]
CODEX_MUTABLE = {f'{SCR}/api.py': 'startup / worker selection (teacher backend local | modal), health text: website integration',
                 f'{SCR}/modal_jobs.py': 'Modal worker manager: website integration', f'{SCR}/modal_worker/': 'Modal app and remote teacher: website integration'}
EVIDENCE = ('evidence/g2_attention_cpu.json', 'evidence/g2_routes.json', 'staging/pytest_g2.txt', 'design_addenda/approved_visual_reference_20261022.json')


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(8 << 20), b''): h.update(b)
    return h.hexdigest()


def live_sources():
    out = {}
    for base in ('graph_pipeline/attention_lane/biel_visual_graph', SCR):
        for p in sorted((REPO / base).rglob('*')):
            if p.is_file() and '__pycache__' not in p.parts and '.pytest_cache' not in p.parts and p.suffix in ('.py', '.service', '.md', '.json'): out[str(p.relative_to(REPO))] = p
    return out


def codex_owned(rel): return any(rel == k or (k.endswith('/') and rel.startswith(k)) for k in CODEX_MUTABLE)


def classify():
    g1 = json.loads((WF / 'generations/g1/source_manifest.json').read_text())['files']; g1src = {k[len('source/'):]: h for k, h in g1.items() if k.startswith('source/')}
    live = live_sources(); bound, excluded, unexpected = {}, {}, []
    for rel, p in live.items():
        if rel in OWNED: continue
        h = sha(p)
        if codex_owned(rel): excluded[rel] = dict(observed_sha256=h, in_g1=rel in g1src, changed_since_g1=g1src.get(rel) != h)
        elif g1src.get(rel) == h: bound[rel] = h
        else: unexpected.append(rel)
    missing = [rel for rel in g1src if rel not in live]
    return bound, excluded, unexpected, missing


def openapi_fragment():
    sys.path[:0] = [str(REPO / SCR), str(REPO / 'graph_pipeline/attention_lane')]
    from fastapi import FastAPI
    import api_visual as AV
    app = FastAPI(title='Biel visual graph: g2 visual routes', version='2.0.0'); AV.register(app, '/api/biel/v1', lambda: None, lambda r: None, lambda j, k: None, lambda s, k: None)
    return app.openapi()


def freeze(gen):
    G = WF / 'generations' / gen
    if G.exists(): sys.exit(f'refused: {G} exists (generations are immutable)')
    bound, excluded, unexpected, missing = classify()
    if unexpected or missing: sys.exit(f'refused: sources changed since g1 outside the owned and excluded sets: {unexpected} missing {missing}')
    tmp = G.with_name(G.name + '.tmp'); shutil.rmtree(tmp, ignore_errors=True); tmp.mkdir(parents=True); files = {}
    for rel in OWNED: d = tmp / 'source' / rel; d.parent.mkdir(parents=True, exist_ok=True); shutil.copy2(REPO / rel, d); files[f'source/{rel}'] = sha(d)
    for rel in EVIDENCE: d = tmp / rel; d.parent.mkdir(parents=True, exist_ok=True); shutil.copy2(WF / rel, d); files[rel] = sha(d)
    for p in sorted(FIX.glob('*.json')): d = tmp / 'fixtures' / p.name; d.parent.mkdir(parents=True, exist_ok=True); shutil.copy2(p, d); files[f'fixtures/{p.name}'] = sha(d)
    sys.path[:0] = [str(REPO / SCR)]
    import visual_schema as VS
    (tmp / 'api').mkdir(); (tmp / 'api/visual_schema.json').write_text(json.dumps(dict(visualization=VS.VISUALIZATION, match_fields=VS.MATCH_FIELDS, attention_npz=VS.ATTENTION_NPZ), indent=1)); files['api/visual_schema.json'] = sha(tmp / 'api/visual_schema.json')
    (tmp / 'api/openapi_visual.json').write_text(json.dumps(openapi_fragment(), indent=1)); files['api/openapi_visual.json'] = sha(tmp / 'api/openapi_visual.json')
    man = dict(generation=gen, frozen_at=time.strftime('%Y-%m-%dT%H:%M:%S%z'), contract='bvg-visual-v1', files=files, n_files=len(files),
               bound_unchanged_from_g1=dict(note='live sources identical to their g1 digests; certified by g1, not copied', files=bound),
               mutable_exclusions=dict(note='changed concurrently by the website integration (Codex-owned); digests observed at freeze, NOT certified by this generation', owners=CODEX_MUTABLE, files=excluded),
               bulk_fixtures={p.name: sha(p) for p in sorted(FIX.glob('*.npz'))}, bulk_fixtures_root=str(FIX), g1_manifest_sha256=sha(WF / 'generations/g1/source_manifest.json'))
    (tmp / 'source_manifest.json').write_text(json.dumps(man, indent=1)); tmp.rename(G); print(G, len(files), 'files; manifest', sha(G / 'source_manifest.json'))


def verify(gen):
    G = WF / 'generations' / gen; man = json.loads((G / 'source_manifest.json').read_text())
    altered = [k for k, h in man['files'].items() if not (G / k).exists() or sha(G / k) != h]
    owned_drift = [rel for rel in OWNED if f'source/{rel}' in man['files'] and sha(REPO / rel) != man['files'][f'source/{rel}']]
    bound_drift = [rel for rel, h in man['bound_unchanged_from_g1']['files'].items() if not (REPO / rel).exists() or sha(REPO / rel) != h]
    fix_drift = [n for n, h in man['bulk_fixtures'].items() if not (Path(man['bulk_fixtures_root']) / n).exists() or sha(Path(man['bulk_fixtures_root']) / n) != h]
    excl = {rel: (sha(REPO / rel) if (REPO / rel).exists() else None) != v['observed_sha256'] for rel, v in man['mutable_exclusions']['files'].items()}
    ok = not (altered or owned_drift or bound_drift or fix_drift)
    print(json.dumps(dict(generation=gen, files=len(man['files']), altered=altered, owned_live_drift=owned_drift, g1_bound_drift=bound_drift, bulk_fixture_drift=fix_drift,
                          mutable_exclusions_changed_since_freeze=[k for k, v in excl.items() if v], ok=ok), indent=1)); sys.exit(0 if ok else 2)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('cmd', choices=['freeze', 'verify']); ap.add_argument('--gen', default='g2'); a = ap.parse_args()
    freeze(a.gen) if a.cmd == 'freeze' else verify(a.gen)
