#!/usr/bin/env python3
"""Before the released a38 pano_tranche2 run (Codex a37 release): the live executed source and import identities must equal the frozen a37
submission. Read-only (no pixel, no request, nothing registered); writes only its record. Checks:
  * generations/a37 verifies (physical and bound files) at the released manifest digest;
  * every registered code file of pano_tranche_v2 (CODE) and the CLI / guard / gate scripts equal their frozen source/ copies byte for byte;
  * in this process, every loaded module of the local packages is a registered code file (import closure) with the frozen digest;
  * the execution recipe, its reviewed base and its preflight record equal the released digests and the release pins;
  * the feature binding (producer code + runtime) equals the recipe's; the run gate passes on the actual context (CPU-only env), and the entry is
    not yet registered.

  a38_identity_check.py --out a38_identity_check.json"""
import argparse, os, sys
from pathlib import Path
REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / 'graph_pipeline/attention_lane')); sys.path.insert(0, str(Path(__file__).resolve().parent))
from acquisition import common as CO, exposure as EX, pano_tranche_v2 as PT
from encounter_data import camera as CM
import verify_generation as VG

W = CO.WORK; G37 = W / 'generations/a37'; MAN37 = '45a0a66c8e58c134d125c85c89a357dd7759001f5bd9c3ff68ae94a0cf3b6201'; RELEASE = W / 'acquisition_recipe_a37_pano_execution.json'; RELEASE_SHA = 'c5bd609c15ea48f218fe3b005926f1112d1bd901b0fd96d728a2cfa71d426917'
SCRIPTS = [REPO / 'scripts/acquisition' / n for n in ('run_acquisition.py', 'run_guarded.py', 'verify_generation.py')]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--out', required=True); a = ap.parse_args(); out = W / a.out
    if out.exists(): raise SystemExit(f'refused: {out} exists')
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '': raise SystemExit('refused: run with CUDA_VISIBLE_DEVICES empty (the gate check needs the CPU-only env)')
    v, ok = VG.verify(G37, MAN37); man = CO.load_json(G37 / 'source_manifest.json'); bad = []
    rel = lambda p: 'source/' + str(Path(p).resolve().relative_to(REPO))
    code = {k: dict(live=CO.sha(p), frozen=man['files'].get(rel(p))) for k, p in PT.CODE.items()}; bad += [k for k, d in code.items() if d['live'] != d['frozen']]
    scripts = {str(p.relative_to(REPO)): dict(live=CO.sha(p), frozen=man['files'].get(rel(p))) for p in SCRIPTS}; bad += [k for k, d in scripts.items() if d['live'] != d['frozen']]
    gate_sh = REPO / 'scripts/one_off/_gated_run.sh'
    rec = CO.load_json(RELEASE); g = rec['pano']; pins = dict(release=CO.sha(RELEASE) == RELEASE_SHA, frozen_release=man['files'].get(f'config/{RELEASE.name}') == RELEASE_SHA,
                                                                reviewed_base=CO.sha(g['reviewed_base']['path']) == g['reviewed_base']['sha256'], preflight_record=CO.sha(g['preflight_record']['path']) == g['preflight_record']['sha256'])
    base = CO.load_json(g['reviewed_base']['path']); ctx = PT.context(base); inputs = PT.inputs_of(ctx); entry = PT.entry_of(ctx, base); gate = PT.gate(rec, base, inputs, entry)
    closure = CO.import_closure(PT.CODE, PT.PACKAGES); bad += [k for k, h in closure.items() if h != code[k]['frozen']]
    fb = CM.feature_binding()['sha256']; h = base['exposure_history']; H = EX.History(h['root'], h['anchors']); H.__enter__()
    try: H.load(); hstate = H.state(); registered = any(e.get('test_identity') == entry['test_identity'] for e in H.entries())
    finally: H.__exit__()
    res = dict(schema='a38-identity-check-v1', at=CO.now(), generation=dict(path=str(G37), source_manifest_sha256=MAN37, verify=v, ok=ok), code=code, scripts=scripts, gate_script=dict(path=str(gate_sh), sha256=CO.sha(gate_sh), note='the central RAM gate (not part of the frozen source tree)'),
               import_closure=dict(modules=len(closure), keys=sorted(closure), all_registered_and_frozen=not [k for k, h_ in closure.items() if h_ != code[k]['frozen']]), recipe_pins=pins, feature_binding=dict(live=fb, recipe=base['pano']['feature_binding_sha256'], equal=fb == base['pano']['feature_binding_sha256']),
               gate=dict(passed=True, release=gate), entry=dict(name=entry['name'], test_identity=entry['test_identity'], registered_before_run=registered), history_before=dict(state=hstate, equals_recipe_pin=hstate == h['expected']), mismatched=bad)
    res['ok'] = bool(ok and not bad and all(pins.values()) and res['feature_binding']['equal'] and not registered and hstate == h['expected'])
    CO.save_json(out, res); print(out, CO.sha(out), 'ok' if res['ok'] else f'NOT OK: {bad} {pins}')
    if not res['ok']: raise SystemExit(1)


if __name__ == '__main__': main()
