"""Isolated frozen-import and exact-replay evidence for m6 (M5-I3 repair). Stages exactly the registered code of both m6 stages (source_integration,
consumer_bridge) plus their CLIs into a fresh tree laid out like the immutable generation (source/graph_pipeline/attention_lane, source/scripts), then,
each in a fresh `python -I` process (no cwd, PYTHONPATH or user site on sys.path), with only that tree importable:
  1. reproduces M5-I3: importing the frozen m5 source_integration.stage fails;
  2. imports both m6 stages from the staged tree, and the import-closure guard accepts the loaded modules (each loaded local module is the staged copy);
  3. replays the source-integration stage into a scratch root and compares every registered output with the m6 bulk receipt (byte equality);
  4. replays the consumer bridge into a scratch root and compares every registered output (byte equality; the two accepted cache bookkeeping files
     carry write times, so the cache is compared record by record on its arrays and provenance mapping instead);
  5. refuses completed reuse after a bound dependency changes (metadata_intake/mapillary_meta.py), after the COPIED driver changes (both CLIs;
     M6-I1: every registered code path lies inside the staged tree), and refuses an unbound loaded local module;
  6. interrupts the bridge after its feature cache is materialised and before its receipt (M6-I2), resumes it, and compares: semantic outputs byte
     for byte with the fresh bulk run, the cache semantically (record arrays, provenance mapping); write times and operation counters are reported
     as bookkeeping, never as output identity.
Writes one JSON record. CPU only; reads the same authenticated inputs as the stages; writes only under --work."""
import argparse, json, os, shutil, subprocess, sys
from pathlib import Path
REPO = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(REPO / 'graph_pipeline/attention_lane'))
from metadata_intake import common as MC
PY = sys.executable


def stage_tree(dst):
    from source_integration import stage as SI
    from consumer_bridge import stage as CB
    files = {}
    for k, p in list(SI.CODE.items()) + list(CB.CODE.items()):
        rel = Path(p).resolve().relative_to(REPO); d = Path(dst) / 'source' / rel; d.parent.mkdir(parents=True, exist_ok=True); shutil.copy2(p, d); files[str(rel)] = MC.sha_file(d)
    return files


def py(code, env=None):
    r = subprocess.run([PY, '-I', '-c', code], capture_output=True, text=True, env=dict(os.environ, CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='4', **(env or {})), timeout=3600); return r.returncode, r.stdout, r.stderr[-3000:]


def cli(script, recipe, out):
    r = subprocess.run([PY, '-I', str(script), '--recipe', str(recipe), '--out', str(out)], capture_output=True, text=True, env=dict(os.environ, CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='4'), timeout=7200); return r.returncode, r.stdout[-4000:], r.stderr[-4000:]


def outputs_equal(a, b, skip=()):
    ra, rb = MC.load_json(Path(a)), MC.load_json(Path(b)); oa, ob = ra['receipt']['outputs'], rb['receipt']['outputs']
    return {k: (oa[k]['sha256'] == ob[k]['sha256']) for k in oa if k not in skip}


def cache_equal(a, b):
    import numpy as np
    ia, ib = MC.load_json(Path(a) / 'cache_index.json')['records'], MC.load_json(Path(b) / 'cache_index.json')['records']; pa, pb = MC.load_json(Path(a) / 'provenance.json'), MC.load_json(Path(b) / 'provenance.json')
    if set(ia) != set(ib): return dict(same_captures=False)
    bad = []
    for c in ia:
        with np.load(Path(a) / c[:2] / f'{c}.npz') as za, np.load(Path(b) / c[:2] / f'{c}.npz') as zb:
            same = lambda x, y: np.array_equal(x, y, equal_nan=True) if x.dtype.kind == 'f' and y.dtype.kind == 'f' else np.array_equal(x, y)   # cleared queries are NaN in both
            if set(za.files) != set(zb.files) or any(not same(za[k], zb[k]) for k in za.files): bad.append(c)
        ea, eb = pa['records'][c], pb['records'][c]
        if {k: ea[k] for k in ('dataset', 'store_manifest_sha256', 'views')} != {k: eb[k] for k in ('dataset', 'store_manifest_sha256', 'views')}: bad.append(c + ':provenance')
    return dict(same_captures=True, records=len(ia), differing=bad, stores_equal=pa['stores'] == pb['stores'] and pa['offset'] == pb['offset'])


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--work', required=True); ap.add_argument('--si-recipe', required=True); ap.add_argument('--cb-recipe', required=True); ap.add_argument('--bulk', required=True); ap.add_argument('--m5', required=True); ap.add_argument('--record', required=True); ap.add_argument('--reuse-si'); a = ap.parse_args()
    W = Path(a.work); shutil.rmtree(W, ignore_errors=True); W.mkdir(parents=True); T = W / 'tree'; files = stage_tree(T); lane = T / 'source/graph_pipeline/attention_lane'; rec = dict(schema='m6-isolated-replay-v1', at=MC.now(), staged_files=files)
    rc, o, e = py(f"import sys; sys.path.insert(0, {str(Path(a.m5) / 'source/graph_pipeline/attention_lane')!r}); import source_integration.stage")
    rec['m5_frozen_import'] = dict(returncode=rc, reproduces_m5_i3=bool(rc != 0 and 'dispatch' in e), error_tail=e.strip().splitlines()[-1] if e.strip() else '')
    rc, o, e = py(f"import sys, json; sys.path.insert(0, {str(lane)!r}); from source_integration import stage as SI; from consumer_bridge import stage as CB; print(json.dumps(dict(si=SI.import_closure(), cb=CB.import_closure(), si_file=SI.__file__, cb_file=CB.__file__, code=[str(p) for p in list(SI.CODE.values()) + list(CB.CODE.values())])))")
    imp = json.loads(o.strip().splitlines()[-1]) if rc == 0 else {}; src = str(T / 'source')
    rec['m6_isolated_import'] = dict(returncode=rc, stderr_tail=e[-500:], si_closure=imp.get('si'), cb_closure=imp.get('cb'), loaded_from_staged_tree=bool(imp) and imp['si_file'].startswith(str(lane)) and imp['cb_file'].startswith(str(lane)),
                                     registered_code_paths=len(imp.get('code', [])), all_registered_paths_inside_staged_tree=bool(imp) and all(c.startswith(src) for c in imp['code']))
    S = W / 'replay'; prev = MC.load_json(a.reuse_si) if a.reuse_si else None
    si_files = lambda fs: {k: v for k, v in fs.items() if '/source_integration/' in k or '/metadata_intake/' in k}
    if prev is not None:   # reuse the SI evidence only when every staged SI / metadata_intake file is byte-identical to the one it was obtained with
        if si_files(prev['staged_files']) != si_files(files): raise SystemExit('refused: SI sources differ from the reused replay record')
        if MC.load_json(Path(a.bulk) / 'source_integration/source_integration.json')['receipt']['outputs'] != prev.get('si_receipt_outputs'): raise SystemExit('refused: SI bulk outputs differ from the reused replay record')
        for k in ('si_replay', 'changed_dependency_reuse', 'changed_copied_driver_si'): rec[k] = dict(prev[k], reused_from=str(a.reuse_si), reused_record_sha256=MC.sha_file(a.reuse_si))
    else:
        rc, o, e = cli(T / 'source/scripts/source_integration/run_source_integration.py', a.si_recipe, S); rec['si_replay'] = dict(returncode=rc, stderr_tail=e[-800:])
        if rc == 0: rec['si_replay']['outputs_equal'] = outputs_equal(S / 'source_integration/source_integration.json', Path(a.bulk) / 'source_integration/source_integration.json')
    rec['si_receipt_outputs'] = MC.load_json(Path(a.bulk) / 'source_integration/source_integration.json')['receipt']['outputs']
    rc, o, e = cli(T / 'source/scripts/consumer_bridge/run_consumer_bridge.py', a.cb_recipe, S); rec['cb_replay'] = dict(returncode=rc, stderr_tail=e[-800:])
    if rc == 0:
        rec['cb_replay']['outputs_equal'] = outputs_equal(S / 'consumer_bridge/consumer_bridge.json', Path(a.bulk) / 'consumer_bridge/consumer_bridge.json', skip=('cache_index', 'cache_provenance'))
        rec['cb_replay']['cache'] = cache_equal(S / 'consumer_bridge/cache', Path(a.bulk) / 'consumer_bridge/cache')
        rec['cb_replay']['comparison'] = dict(byte_identity='every semantic output (outputs_equal)', semantic_equality='cache records: arrays and provenance mapping (cache)', timestamps='cache_index.json / provenance.json carry write times: bookkeeping, not compared by bytes')
    S2 = W / 'interrupted'; inj = (f"import sys; sys.path.insert(0, {str(lane)!r}); from metadata_intake import common as MC; from consumer_bridge import stage as ST\n"
                                   f"def boom(*a, **k): raise RuntimeError('injected interruption after cache materialisation')\nST.CT.run_controls = boom\nrecipe, rsha = MC.load_recipe({str(a.cb_recipe)!r})\nST.run(recipe, rsha, __import__('pathlib').Path({str(S2)!r}))")
    rc1, o1, e1 = py(inj); sd2 = S2 / 'consumer_bridge'; partial = dict(returncode=rc1, injected=bool(rc1 != 0 and 'injected interruption' in e1), cache_records=len(MC.load_json(sd2 / 'cache/cache_index.json')['records']) if (sd2 / 'cache/cache_index.json').exists() else 0, receipt_written=(sd2 / 'consumer_bridge.json').exists())
    rc2, o2, e2 = cli(T / 'source/scripts/consumer_bridge/run_consumer_bridge.py', a.cb_recipe, S2); rec['interrupted_resume'] = dict(first=partial, resume_returncode=rc2, resume_stderr_tail=e2[-500:])
    if rc2 == 0:
        rec['interrupted_resume'].update(semantic_outputs_equal=outputs_equal(sd2 / 'consumer_bridge.json', Path(a.bulk) / 'consumer_bridge/consumer_bridge.json', skip=('cache_index', 'cache_provenance')), cache=cache_equal(sd2 / 'cache', Path(a.bulk) / 'consumer_bridge/cache'),
                                         execution_bookkeeping=MC.load_json(sd2 / 'consumer_bridge.json').get('execution'))
    if prev is None:
        T2 = W / 'tree_changed'; shutil.copytree(T, T2); f = T2 / 'source/graph_pipeline/attention_lane/metadata_intake/mapillary_meta.py'; f.write_text(f.read_text() + '\n# changed dependency (replay refusal test)\n')
        rc, o, e = cli(T2 / 'source/scripts/source_integration/run_source_integration.py', a.si_recipe, a.bulk); rec['changed_dependency_reuse'] = dict(returncode=rc, refused=bool(rc != 0 and 'another code identity' in e), error_tail=e.strip().splitlines()[-1] if e.strip() else '')
    for name, drv, root in ((('si', 'source/scripts/source_integration/run_source_integration.py', a.bulk),) if prev is None else ()) + (('cb', 'source/scripts/consumer_bridge/run_consumer_bridge.py', a.bulk),):
        T3 = W / f'tree_driver_{name}'; shutil.copytree(T, T3); f = T3 / drv; f.write_text(f.read_text() + '\n# changed copied driver (M6-I1 refusal test)\n')
        rc, o, e = cli(T3 / drv, a.si_recipe if name == 'si' else a.cb_recipe, root); rec[f'changed_copied_driver_{name}'] = dict(returncode=rc, refused=bool(rc != 0 and 'another code identity' in e), error_tail=e.strip().splitlines()[-1] if e.strip() else '')
    (lane / 'metadata_intake' / 'unbound_extra.py').write_text('X = 1\n')
    rc, o, e = py(f"import sys; sys.path.insert(0, {str(lane)!r}); import metadata_intake.unbound_extra; from source_integration import stage as SI; SI.import_closure()")
    rec['unbound_module'] = dict(returncode=rc, refused=bool(rc != 0 and 'not in the registered code identity' in e)); (lane / 'metadata_intake' / 'unbound_extra.py').unlink()
    ok = (rec['m5_frozen_import']['reproduces_m5_i3'] and rec['m6_isolated_import']['returncode'] == 0 and rec['m6_isolated_import']['loaded_from_staged_tree'] and rec['si_replay'].get('outputs_equal') and all(rec['si_replay']['outputs_equal'].values())
          and rec['cb_replay'].get('outputs_equal') and all(rec['cb_replay']['outputs_equal'].values()) and rec['cb_replay']['cache'].get('same_captures') and not rec['cb_replay']['cache'].get('differing') and rec['cb_replay']['cache'].get('stores_equal')
          and rec['changed_dependency_reuse']['refused'] and rec['unbound_module']['refused'] and rec['m6_isolated_import']['all_registered_paths_inside_staged_tree']
          and rec['changed_copied_driver_si']['refused'] and rec['changed_copied_driver_cb']['refused']
          and rec['interrupted_resume']['first']['injected'] and rec['interrupted_resume']['first']['cache_records'] > 0 and not rec['interrupted_resume']['first']['receipt_written'] and rec['interrupted_resume'].get('semantic_outputs_equal') and all(rec['interrupted_resume']['semantic_outputs_equal'].values())
          and rec['interrupted_resume']['cache'].get('same_captures') and not rec['interrupted_resume']['cache'].get('differing'))
    rec['passed'] = bool(ok); MC.save_json(a.record, rec); print(json.dumps({k: v for k, v in rec.items() if k != 'staged_files'}, default=str)[:4000]); sys.exit(0 if ok else 1)


if __name__ == '__main__': main()
