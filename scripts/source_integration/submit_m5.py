"""Freeze the immutable m5 source-integration generation (v2_data/predictive_landscape_metadata_recovery_20261027/generations/m5).

  submit_m5.py --out BULK_M5 --recipe R --report REPORT.md --pytest-log LOG [--extras DIR]
Copies every module of the stage's registered code identity and the m5 scripts (source/), the recipe, the native sidecar member index, handoff,
acknowledgement and the preliminary review snapshot it answers (config/), the stage's registered outputs and receipt (outputs/), the report, test log
and extras, plus preservation evidence for the accepted generations m1-m4 and d3, the budget ledger and the registry; refuses to overwrite a
generation, an output that differs from its receipt, or source that differs from the code the receipt binds; sha256 per file; files read-only."""
import argparse, json, os, re, shutil, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'graph_pipeline/attention_lane'))
from metadata_intake import common as MC

ACCEPTED = dict(m1='df5b7d1e27fe0654d0d48bff6630836055c962a470580ce4e66ea20119d0686b', m2='edbff834fa4fb572b4a8fbc6df1f3a28d904657c0244db94b46800977cea2e9e', m3='96bfd1a2db8ad814b46e33179b0552704c4130a5419d4436762768fcf67d07ab',
                m4='dd50c586c1a69f5581ac2ea07849211cf96ede21c378a2ecb5037adaac3caeea')
D3 = (Path('/home/jubooz/landscape_signatures/v2_data/predictive_landscape_data_20261026/generations/d3'), '5b52112ff3e8cd6b6f138dccd30405ee58d2d5847aa098789f9a09ebd0696953')
LEDGER = (MC.BULK / 'm2/request_ledger.jsonl', 'ccbc997e92bb73226b4e8c9309f6b03da592950e97a766470a180841295b8350')
REGISTRY = MC.WORK / 'provider_authorizations'


def preservation():
    out = {}
    for g, s in list(ACCEPTED.items()) + [('d3', D3[1])]:
        G = D3[0] if g == 'd3' else MC.WORK / 'generations' / g; man = MC.load_json(G / 'source_manifest.json')
        bad = [r for r, h in man['files'].items() if MC.sha_file(G / r) != h]
        out[g] = dict(source_manifest_sha256=MC.sha_file(G / 'source_manifest.json'), expected=s, files=len(man['files']), mismatched=bad, intact=MC.sha_file(G / 'source_manifest.json') == s and not bad)
    out['ledger'] = dict(path=str(LEDGER[0]), sha256=MC.sha_file(LEDGER[0]), expected=LEDGER[1], intact=MC.sha_file(LEDGER[0]) == LEDGER[1])
    out['registry'] = {p.name: MC.sha_file(p) for p in sorted(REGISTRY.glob('*.json'))}
    if not all(v['intact'] for k, v in out.items() if isinstance(v, dict) and 'intact' in v): raise SystemExit(f'refused: an accepted artifact changed: {out}')
    return out


def main():
    from source_integration import stage as ST
    ap = argparse.ArgumentParser(); ap.add_argument('--out', required=True); ap.add_argument('--recipe', required=True); ap.add_argument('--report', required=True); ap.add_argument('--pytest-log', required=True); ap.add_argument('--extras'); a = ap.parse_args()
    G = MC.WORK / 'generations' / 'm5'
    if G.exists(): sys.exit(f'refused: {G} exists (generations are immutable)')
    sd = Path(a.out) / ST.STAGE; rec = MC.load_json(sd / f'{ST.STAGE}.json'); r = rec['receipt']
    if r['code'] != ST.code_hashes(): sys.exit('refused: source differs from the code the stage receipt binds')
    if r['recipe_sha256'] != MC.sha_file(a.recipe): sys.exit('refused: the recipe differs from the one the stage receipt binds')
    recipe = MC.load_json(a.recipe)
    tmp = G.with_name(G.name + '.tmp'); shutil.rmtree(tmp, ignore_errors=True); tmp.mkdir(parents=True); files = {}
    def put(src, rel): d = tmp / rel; d.parent.mkdir(parents=True, exist_ok=True); shutil.copy2(src, d); files[rel] = MC.sha_file(d)
    for k, p in ST.CODE.items(): put(p, f'source/{Path(p).relative_to(MC.REPO)}')
    for p in sorted((MC.REPO / 'scripts/source_integration').glob('*.py')): put(p, f'source/scripts/source_integration/{p.name}')
    put(a.recipe, f'config/{Path(a.recipe).name}'); put(recipe['native_sidecar_index']['path'], f'config/{Path(recipe["native_sidecar_index"]["path"]).name}')
    put(MC.WORK / 'handoff_ack_m5.json', 'config/handoff_ack_m5.json'); put(MC.WORK / 'reviews/sidecar_recheck_20261027/m5_handoff.md', 'config/handoff_m5.md'); put(MC.WORK / 'reviews/m5/preliminary_review.md', 'config/preliminary_review_m5_answered.md')
    put(sd / f'{ST.STAGE}.json', f'outputs/{ST.STAGE}/{ST.STAGE}.json')
    for k, e in r['outputs'].items():
        if MC.sha_file(sd / e['path']) != e['sha256']: sys.exit(f'refused: output {k} differs from its receipt')
        put(sd / e['path'], f'outputs/{ST.STAGE}/{e["path"]}')
    put(a.report, 'data_report.md'); put(a.pytest_log, 'pytest_log.txt')
    if a.extras:
        for p in sorted(Path(a.extras).rglob('*')):
            if p.is_file(): put(p, f'extras/{p.relative_to(a.extras)}')
    pres = preservation(); MC.save_json(tmp / 'preservation.json', pres); files['preservation.json'] = MC.sha_file(tmp / 'preservation.json')
    txt = Path(a.pytest_log).read_text(); m = re.search(r'(\d+) passed', txt); f = re.search(r'(\d+) failed', txt)
    man = dict(revision='m5', frozen=MC.now(), recipe_sha256=MC.sha_file(a.recipe), stage_record_sha256=MC.sha_file(sd / f'{ST.STAGE}.json'), code=r['code'], tests=dict(passed=int(m.group(1)) if m else None, failed=int(f.group(1)) if f else 0),
               bulk_out=str(Path(a.out)), files=files, n_files=len(files))
    MC.save_json(tmp / 'source_manifest.json', man); os.replace(tmp, G)
    for p in G.rglob('*'): p.chmod(0o444 if p.is_file() else 0o555)
    print(G, len(files), 'files; manifest', MC.sha_file(G / 'source_manifest.json'))


if __name__ == '__main__': main()
