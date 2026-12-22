"""Freeze the immutable a1 generation (v2_data/predictive_landscape_acquisition_20261028/generations/a1).

  submit_a1.py --report REPORT.md --extras DIR
Copies, for each a1 stage (native_panel, settings_plan, native_camera r3, provider_screen):
  * every module of its registered code identity and the a1 scripts (source/);
  * its recipe, all a1 recipes, the handoff, dispatch texts and acknowledgement (config/);
  * its stage record and registered outputs, after checking each against the receipt (outputs/<stage>/).
Also copies:
  * the preserved earlier camera records (first run, re-score #1, r2) and the executed-code archives (records/);
  * the exposure history with both anchors, the legacy registry, the authorization binding and request ledger, and the integration record;
  * the report, test logs and extras.
Refuses to overwrite a generation, an output that differs from its receipt, source that differs from the code a receipt binds, or a changed
accepted artifact (m1-m6, d3, the m2 request ledger). The native feature shards stay in the bulk root, bound by the frozen features_manifest. sha256 per
file; files read-only."""
import argparse, importlib, json, os, re, shutil, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'graph_pipeline/attention_lane'))
from acquisition import common as CO, screen_budget as SB

REPO = CO.SOURCE_ROOT; W = CO.WORK; B = CO.BULK
MREC = Path('/home/jubooz/landscape_signatures/v2_data/predictive_landscape_metadata_recovery_20261027')
ACCEPTED = dict(m1='df5b7d1e27fe0654d0d48bff6630836055c962a470580ce4e66ea20119d0686b', m2='edbff834fa4fb572b4a8fbc6df1f3a28d904657c0244db94b46800977cea2e9e', m3='96bfd1a2db8ad814b46e33179b0552704c4130a5419d4436762768fcf67d07ab',
                m4='dd50c586c1a69f5581ac2ea07849211cf96ede21c378a2ecb5037adaac3caeea', m5='c85d045a0b1a00b2add8127bc2235b7a1523c49872d4e4f0b06b71cee0bc44cf', m6='51611345d9d6878bb4b13f5e04c92b38f2469fd57917a300bc61aa131345cabb')
D3 = (Path('/home/jubooz/landscape_signatures/v2_data/predictive_landscape_data_20261026/generations/d3'), '5b52112ff3e8cd6b6f138dccd30405ee58d2d5847aa098789f9a09ebd0696953')
M2_LEDGER = (Path('/media/jubooz/EXTERNAL_2/predictive_landscape_metadata_recovery_20261027/m2/request_ledger.jsonl'), 'ccbc997e92bb73226b4e8c9309f6b03da592950e97a766470a180841295b8350')
STAGES = [('native_panel', B / 'a1', W / 'acquisition_recipe_a1.json'), ('settings_plan', B / 'a1', W / 'acquisition_recipe_a1_settings.json'),
          ('native_camera', B / 'a1_camera_r3', W / 'acquisition_recipe_a1_camera_r3.json'), ('provider_screen', B / 'a1', W / 'acquisition_recipe_a1_screen_r2.json')]


def preservation(screen_recipe):
    out = {}
    for g, s in list(ACCEPTED.items()) + [('d3', D3[1])]:
        G = D3[0] if g == 'd3' else MREC / 'generations' / g; man = CO.load_json(G / 'source_manifest.json'); bad = [r for r, h in man['files'].items() if CO.sha(G / r) != h]
        out[g] = dict(source_manifest_sha256=CO.sha(G / 'source_manifest.json'), expected=s, files=len(man['files']), mismatched=bad, intact=CO.sha(G / 'source_manifest.json') == s and not bad)
    out['m2_request_ledger'] = dict(path=str(M2_LEDGER[0]), sha256=CO.sha(M2_LEDGER[0]), expected=M2_LEDGER[1], intact=CO.sha(M2_LEDGER[0]) == M2_LEDGER[1])
    if not all(v['intact'] for v in out.values()): raise SystemExit(f'refused: an accepted artifact changed: {out}')
    with SB.ledger_for(screen_recipe) as L: out['a1_request_ledger'] = dict(path=str(L.path), sha256=CO.sha(L.path), **L.state(), summary=L.summary())
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--report', required=True); ap.add_argument('--extras', required=True); a = ap.parse_args()
    G = W / 'generations' / 'a1'
    if G.exists(): sys.exit(f'refused: {G} exists (generations are immutable)')
    tmp = G.with_name(G.name + '.tmp'); shutil.rmtree(tmp, ignore_errors=True); tmp.mkdir(parents=True); files = {}; stages = {}
    def put(src, rel):
        d = tmp / rel
        if rel in files: return
        d.parent.mkdir(parents=True, exist_ok=True); shutil.copy2(src, d); files[rel] = CO.sha(d)
    for name, root, recipe in STAGES:
        mod = importlib.import_module(f'acquisition.{name}'); sd = root / name; rec = CO.load_json(sd / f'{name}.json'); r = rec['receipt']
        if r['code'] != CO.code_hashes(mod.CODE): sys.exit(f'refused: {name} source differs from the code its receipt binds')
        if r['recipe_sha256'] != CO.sha(recipe): sys.exit(f'refused: {name} recipe differs from its receipt')
        for k, p in mod.CODE.items(): put(p, f'source/{Path(p).resolve().relative_to(REPO)}')
        put(recipe, f'config/{recipe.name}'); put(sd / f'{name}.json', f'outputs/{name}/{name}.json')
        for k, e in r['outputs'].items():
            if CO.sha(sd / e['path']) != e['sha256']: sys.exit(f'refused: {name} output {k} differs from its receipt')
            put(sd / e['path'], f'outputs/{name}/{e["path"]}')
        stages[name] = dict(bulk_dir=str(sd), recipe=dict(path=str(recipe), sha256=CO.sha(recipe)), stage_record_sha256=CO.sha(sd / f'{name}.json'), outputs={k: e['sha256'] for k, e in r['outputs'].items()})
    for p in sorted((REPO / 'scripts/acquisition').glob('*.py')): put(p, f'source/{p.relative_to(REPO)}')
    for p in sorted(W.glob('acquisition_recipe_a1*.json')) + sorted(W.glob('dispatch_a1*.txt')) + [W / 'handoff_ack.json', REPO / 'v2/predictive_landscape_targeted_acquisition_20261028.md']: put(p, f'config/{p.name}')
    for d in ('code_archive', 'exposure_history', 'exposure_registry', 'provider_authorizations', 'provider_ledger'):
        for p in sorted((W / d).rglob('*')):
            if p.is_file() and not p.name.endswith('.lock') and '__pycache__' not in p.parts: put(p, f'records/{d}/{p.relative_to(W / d)}')
    put(B / 'exposure_history_anchor.json', 'records/exposure_history_external_anchor.json'); put(W / 'reviews/a1/exposure_integration.json', 'records/exposure_integration.json')
    for rel in ('a1/native_camera/superseded_first_scoring', 'a1/native_camera', 'a1_camera_r2/native_camera'):
        for p in sorted((B / rel).glob('*')):
            if p.is_file(): put(p, f'records/native_camera_preserved/{rel.replace("/", "__")}/{p.name}')
    for p in sorted((B / 'a1/superseded_drafts').rglob('*')):
        if p.is_file(): put(p, f'records/superseded_drafts/{p.relative_to(B / "a1/superseded_drafts")}')
    for p in sorted((W / 'logs').glob('a1_*.log')): put(p, f'logs/{p.name}')
    put(a.report, 'data_report.md')
    for p in sorted(Path(a.extras).rglob('*')):
        if p.is_file(): put(p, f'extras/{p.relative_to(a.extras)}')
    pres = preservation(CO.load_json(W / 'acquisition_recipe_a1_screen_r2.json')); CO.save_json(tmp / 'preservation.json', pres); files['preservation.json'] = CO.sha(tmp / 'preservation.json')
    tests = {}
    for f in ('pytest_acquisition.txt', 'pytest_provider_screen.txt'):
        txt = (Path(a.extras) / f).read_text(); m = re.search(r'(\d+) passed', txt); x = re.search(r'(\d+) failed', txt); tests[f] = dict(passed=int(m.group(1)) if m else None, failed=int(x.group(1)) if x else 0)
    if any(v['failed'] or not v['passed'] for v in tests.values()): sys.exit(f'refused: a test battery did not pass: {tests}')
    man = dict(revision='a1', frozen=CO.now(), stages=stages, tests=tests, bulk_root=str(B), feature_shards='bulk only: a1/native_camera/features, bound by outputs/native_camera/features_manifest.json (reanalysis reads no new pixel)', files=files, n_files=len(files))
    CO.save_json(tmp / 'source_manifest.json', man); os.replace(tmp, G)
    for p in G.rglob('*'): p.chmod(0o444 if p.is_file() else 0o555)
    print(G, len(files), 'files; manifest', CO.sha(G / 'source_manifest.json'))


if __name__ == '__main__': main()
