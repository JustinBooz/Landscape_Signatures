#!/usr/bin/env python3
"""Bounded real-data integration regression of the a1 exposure history (A1-C2 follow-up). CPU, no network, no new pixel reads (reanalysis only).
Production history is only READ (completed reuse); every mutation happens on a scratch copy:
  1. production completed reuse of the r3 reanalysis validates the history first;
  2. scratch copy + scratch recipe: the reanalysis recovers its identical registration, completed reuse passes;
  3. a deleted entry / a deleted external anchor / a removed history each make completed reuse refuse;
  4. new-linked-capture regression on the REAL closure and history: a fabricated capture 4 m from an exposed capture, and a real m6 capture outside
     the panel that shares a final component with an exposed capture, are both refused as fresh tests; an unlinked far capture registers."""
import argparse, json, shutil, sys, traceback
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'graph_pipeline/attention_lane'))
from acquisition import common as CO, exposure as EX, native_camera as NC

ap = argparse.ArgumentParser(); ap.add_argument('--recipe', required=True); ap.add_argument('--scratch', required=True); ap.add_argument('--out', required=True); ap.add_argument('--record', required=True); a = ap.parse_args()
R = CO.load_json(a.recipe); rsha = CO.sha(a.recipe); S = Path(a.scratch); shutil.rmtree(S, ignore_errors=True); S.mkdir(parents=True); res = {}
def attempt(name, fn):
    try: v = fn(); res[name] = dict(accepted=True, **(v or {}))
    except Exception as ex: res[name] = dict(accepted=False, error=f'{type(ex).__name__}: {ex}'[:400])
    print(name, json.dumps(res[name])[:300], flush=True)

attempt('production_completed_reuse', lambda: dict(mode=NC.run(R, rsha, a.out, log=lambda *x: None)['mode']))
hist = Path(R['exposure_history']['root']); anc = Path(R['exposure_history']['anchors'][0])
shutil.copytree(hist, S / 'hist'); (S / 'other_disk').mkdir(); shutil.copy2(anc, S / 'other_disk' / 'anchor.json')
H = EX.History(hist, [anc]); H.__enter__(); H.load(); pstate = H.state(); H.__exit__()
r2 = json.loads(json.dumps(R)); r2['exposure_history'] = dict(root=str(S / 'hist'), anchors=[str(S / 'other_disk' / 'anchor.json')], expected=pstate)
sr = S / 'recipe_scratch.json'; CO.save_json(sr, r2); ssha = CO.sha(sr); sout = S / 'out'
attempt('scratch_reanalysis_identical_recovery', lambda: dict(mode=NC.run(r2, ssha, sout, log=lambda *x: None)['mode'], registration=CO.load_json(sout / 'native_camera' / 'exposure.json')['registration']))
attempt('scratch_completed_reuse_intact', lambda: dict(mode=NC.run(r2, ssha, sout, log=lambda *x: None)['mode']))
tid_entry = S / 'hist' / 'entries' / f'test_{CO.load_json(sout / "native_camera" / "test_identity.json")["test_identity"][:16]}.json'
keep = tid_entry.read_bytes(); tid_entry.chmod(0o644); tid_entry.unlink()
attempt('scratch_completed_reuse_entry_deleted', lambda: dict(mode=NC.run(r2, ssha, sout, log=lambda *x: None)['mode']))
tid_entry.write_bytes(keep); tid_entry.chmod(0o444); a_keep = (S / 'other_disk' / 'anchor.json').read_bytes(); (S / 'other_disk' / 'anchor.json').unlink()
attempt('scratch_completed_reuse_external_anchor_deleted', lambda: dict(mode=NC.run(r2, ssha, sout, log=lambda *x: None)['mode']))
(S / 'other_disk' / 'anchor.json').write_bytes(a_keep); shutil.move(str(S / 'hist'), str(S / 'hist_moved')); shutil.move(str(S / 'other_disk'), str(S / 'other_disk_moved'))
attempt('scratch_completed_reuse_whole_history_removed', lambda: dict(mode=NC.run(r2, ssha, sout, log=lambda *x: None)['mode']))
shutil.move(str(S / 'hist_moved'), str(S / 'hist')); shutil.move(str(S / 'other_disk_moved'), str(S / 'other_disk'))
attempt('scratch_completed_reuse_restored', lambda: dict(mode=NC.run(r2, ssha, sout, log=lambda *x: None)['mode']))

closure, cev = NC.closure_of(R); paths, ident, _ = NC.authenticate(R); M = pd.read_parquet(paths['panel_membership'])
C = pd.read_parquet(NC.CO.M6 / R['m6']['consume']['captures'], columns=['capture', 'm6_component', 'e', 'n']); exposed = set(M.source_capture_group)
ex0 = M.drop_duplicates('source_capture_group').iloc[0]
def try_register(name, m):
    H = EX.open_history(r2['exposure_history'])
    try: e, how, hits = EX.register(H, NC.history_entry(name, f'integration-{name}', 'fresh', None, m, closure, cev, True)); return dict(registration=how, units=len(e['units']))
    finally: H.__exit__()
new = pd.DataFrame([dict(source_capture_group='NEW_LINKED_CAPTURE_SYNTHETIC', camera_e=float(ex0.camera_e) + 4.0, camera_n=float(ex0.camera_n), cohort='holdout', group=None)])
attempt('new_linked_capture_4m_from_exposed', lambda: try_register('new_linked', new))
comp_ex = set(C.m6_component[C.capture.isin(exposed)]); sib = C[C.m6_component.isin(comp_ex) & ~C.capture.isin(exposed)]
attempt('real_capture_sharing_a_final_component', lambda: try_register('same_component', pd.DataFrame([dict(source_capture_group=str(sib.iloc[0].capture), camera_e=float(sib.iloc[0].e), camera_n=float(sib.iloc[0].n), cohort='holdout', group=None)])) if len(sib) else dict(note='no sibling capture exists'))
xy = M[['camera_e', 'camera_n']].to_numpy(float); far = C[(C.capture.map(lambda c: c not in exposed)) & ~C.m6_component.isin(comp_ex)].copy()
from scipy.spatial import cKDTree
far['d'] = cKDTree(xy).query(far[['e', 'n']].to_numpy(float))[0]; far = far[far.d > 1000].iloc[:1]
attempt('unlinked_far_capture', lambda: try_register('far', pd.DataFrame([dict(source_capture_group=str(far.iloc[0].capture), camera_e=float(far.iloc[0].e), camera_n=float(far.iloc[0].n), cohort='holdout', group=None)])))
expect = dict(production_completed_reuse=True, scratch_reanalysis_identical_recovery=True, scratch_completed_reuse_intact=True, scratch_completed_reuse_entry_deleted=False, scratch_completed_reuse_external_anchor_deleted=False,
              scratch_completed_reuse_whole_history_removed=False, scratch_completed_reuse_restored=True, new_linked_capture_4m_from_exposed=False, real_capture_sharing_a_final_component=False, unlinked_far_capture=True)
ok = all(res[k]['accepted'] == v for k, v in expect.items())
CO.save_json(a.record, dict(schema='a1-exposure-integration-v1', recipe=dict(path=a.recipe, sha256=rsha), production_history_state=pstate, results=res, expected=expect, passed=ok, statement='production history read only; every mutation on a scratch copy; reanalysis only (no new pixel reads)'))
print('PASSED' if ok else 'FAILED'); sys.exit(0 if ok else 1)
