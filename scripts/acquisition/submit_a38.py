"""Freeze the immutable a38 generation (v2_data/predictive_landscape_acquisition_20261028/generations/a38) (Codex a37 release). Holds:
  * the EXECUTED released pano_tranche2 run (<BULK>/a37_pano/pano_tranche2): its record and registered outputs, the alignment chunks, the feature
    shard sidecars (the NPZ shards stay on the bulk disk, bound by digest), the attempt log;
  * the pre-pixel identity check, the execution record, the completed-reuse proof, the before / after states;
  * the output analysis (outcomes, failed criteria, pooled / both / legacy depth criteria, exact view candidates) and the frozen-teacher extraction
    PLAN with its items (not executed);
  * every earlier stage record, re-bound unchanged (a37 and its preflight included).
No GPU, network, fitting or evaluation in a38; the only exposure registration is the released entry.

Storage (content-preserving, nothing moved or deleted): source/ and config/ copied; every other file byte-identical to the same path in a
physical holder (a25 .. a37) is bound by digest to that holder; new or changed files are copied.
Derived from submit_a37.py (a37 is preserved unchanged). The test battery is the focused records suite of the executed run.

  submit_a38.py --report REPORT.md --extras DIR
  submit_a38.py --report REPORT.md --extras DIR --forecast SCRATCH
  submit_a38.py --simulate DIR
Refuses to overwrite a generation, an output that differs from its receipt, source that differs from the code a receipt binds, a failed test battery,
or a changed accepted artifact. sha256 per file; files read-only."""
import argparse, importlib, os, re, shutil, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'graph_pipeline/attention_lane'))
from acquisition import common as CO, providers as P, screen_budget as SB
sys.path.insert(0, str(Path(__file__).resolve().parent)); import verify_generation as VG   # same directory

REPO = CO.SOURCE_ROOT; DATA = CO.WORK.parents[1]; W = CO.WORK; B = CO.BULK
MREC = DATA / 'v2_data/predictive_landscape_metadata_recovery_20261027'
ACCEPTED = dict(m1='df5b7d1e27fe0654d0d48bff6630836055c962a470580ce4e66ea20119d0686b', m2='edbff834fa4fb572b4a8fbc6df1f3a28d904657c0244db94b46800977cea2e9e', m3='96bfd1a2db8ad814b46e33179b0552704c4130a5419d4436762768fcf67d07ab',
                m4='dd50c586c1a69f5581ac2ea07849211cf96ede21c378a2ecb5037adaac3caeea', m5='c85d045a0b1a00b2add8127bc2235b7a1523c49872d4e4f0b06b71cee0bc44cf', m6='51611345d9d6878bb4b13f5e04c92b38f2469fd57917a300bc61aa131345cabb')
A1 = (W / 'generations/a1', '3909eb8469dd730febc82817651bc2c40a9413f8720c1964222c20bff6d02f8d')
A2 = (W / 'generations/a2', '23ebacc2cc1a03a54dd1810044d05f6f49bdcd5991e3b6627def5d997ff74bd5')
A2_DRAFT = (W / 'generations/a2_unsubmitted_freeze_1', '1b930f0c3b392b89efe3c7aa0b6ce9c7f7b6a9d9202d7fdeb7953badc2f33b76')
A3 = (W / 'generations/a3', '027050dda8fdf142d7dba1fe5fdf6dd67c32395664e82d20e588a14d86c85ce3')
A4 = (W / 'generations/a4', '2a5afa85b9340a928dd256ffcdeb90f7942645a2482a5c45f1ce627443590634')
A5 = (W / 'generations/a5', 'df942dd7ee3b34a11405fc1203e68587cacbe2d6eb1979783e2bd55961b4390f')
A6 = (W / 'generations/a6', '58e21adf292f5d4e3c22df97c3d72647ef22103bf6bed734d7db0fd4ef2c8cae')
A7 = (W / 'generations/a7', '878c206db09f68b7454b5ee2ce0619a417afb731ad688416d732eb1eafd7a12a')
A8_DRAFT = (W / 'generations/a8_unsubmitted_freeze_1', '8e3dac3db798ee752590aafcbc9395fb14bcd9d4a9103f5b2b91543c9666a8c0')
A8 = (W / 'generations/a8', 'e154d919298672bd53b3f4e642d8333bc25155ef398ca3b53792c1dd4b3f04f7')
A9 = (W / 'generations/a9', '22cbc893a7cfe72b0607b1695ff29f41dba2d36e551fc44cdc8b026f4ef763cf')
A10 = (W / 'generations/a10', '157c871b56fa7d3b9b4e405703f392fb947aabeefd2ef73647de4df2a82bd416')
A11 = (W / 'generations/a11', 'f12c4c4d953c257a8d19256d74d3e9cbd5f50ad0afb0774d6fe324a369a2e6f8')
A12 = (W / 'generations/a12', 'e2f483a447aa176fa8ef7cf9ae7c8cf7875800de92ce69907f2f950dac8cbd5d')
A13 = (W / 'generations/a13', '34adb09497dcf8ea9fa6f1fcad5cfc7f9926bd9f10a0ba8175124bf2847bf002')
A14 = (W / 'generations/a14', '303d2bdc9596c264552c54a3ff6211e785f4c0ed3f67b5696bb81c6fb86b07cf')
A15 = (W / 'generations/a15', '6143c7b1939676d0e61e81f7db70dfd49a1a369af42bfac3687cbcd7c00d7a7d')
A16 = (W / 'generations/a16', '0a5fd1da3f0eb8cda6d8ca1ec3b212938fac8d3bbf3c33e7ea66cf6db1597b41')
A17_DRAFT = (W / 'generations/a17_unsubmitted_freeze_1', '2425d2df0d22450219aa5af7e841ace4aceca7bfbf04f40feb8c474d4a6ae184')
A17 = (W / 'generations/a17', '844499c7db2446c8d432d7c67176d54aa30b2c65ba927d6fa9513996bcb3cb57')
A18 = (W / 'generations/a18', '9dd91bbadc095e4b967dc97bcff27a72617fe0240e826d949b844c9b921e8c8c')
A19 = (W / 'generations/a19', '01ed05349f79de938e626715e1d4c0633af39f3c1d0d8b8ce9c620f18864d53a')
A20 = (W / 'generations/a20', '2b1bd281528245b19cafc46191b64ce9591970c728f71515bc4c09eaa8835283')
A21 = (W / 'generations/a21', '6d7377c16d9c65113b13f21b55df0206624a544d1c5f678bb54791637b18491d')
A22 = (W / 'generations/a22', '83804b2dd0a9482118eac09c54000781389ccbeacf7c21f4a5edf943915c01df')
A23 = (W / 'generations/a23', '4b29457e7c50b4f67865ee46cf9307e3f224fa93f548a721bf42945c1c0717b7')
A24 = (W / 'generations/a24', 'cf4384e4e1f46dcd8f9e1f16fcb7771c845052b9ae824f03c15491ae51994857')
A25 = (W / 'generations/a25', 'd1a5784c2dc7bd9c2cc56b359253ebe1106b127a4210482597eee022c6ebd402')
A26 = (W / 'generations/a26', 'dfca44621387ce8e71beaa6a2de6e09837d9f282962e37beabea878f560748e6')
A27 = (W / 'generations/a27', 'fc070b5d1b7c7ca3a5497f11fa132dff09576d0d528d684b13d9d680558f9ddb')
A28 = (W / 'generations/a28', '5610cd1aeb11e08a9ef3ee1254c7931b25517340878def1de3b46b9705cc168f')
A29 = (W / 'generations/a29', 'eb20a7b5d9e8a8741913f6a4b76f1dea11fa5e2c8426822516d4d2a86244162c')
A30 = (W / 'generations/a30', '77f15e7fa7ab40869a9ef6eadeaf8eac0890baa77f8ff732d55cdbd22a6d962a')
A31 = (W / 'generations/a31', '4daa11ba6a4e4026149436b11bbc186eddadfa611fdc1403d2711b508c4e6a17')
A32 = (W / 'generations/a32', '190309eeef5aea977bc519c24edcd58a8a446ff5e68e66ad6692e0989bd7ef91')
A33 = (W / 'generations/a33', '70c5d49b5b6f2b7d05546ea651c11f6757701f2884cb3994cf76b01d01ad037e')
A34 = (W / 'generations/a34', '3569f4b411d38ef7b744a9e640db95ff26b4add50bf6e6fc61625fd70e2c0679')
A36 = (W / 'generations/a36', 'c71ab128b9cbc60bf31145d9d9f9160fa43be01da072c378face558cf8dff7e6')
A37 = (W / 'generations/a37', '45a0a66c8e58c134d125c85c89a357dd7759001f5bd9c3ff68ae94a0cf3b6201')
HOLDERS = (A25, A26, A27, A28, A29, A30, A31, A32, A33, A34, A36, A37)   # generations holding files PHYSICALLY (a26 .. a37: their `files` only)
FOCUSED = {'pytest_test_a38_records.txt'}   # Codex a37 release: the executed run, its analysis and the teacher plan
BOUND = {}   # holder name -> {rel: sha256}
O7 = B / 'a8_pilot_teacher'
D3 = (DATA / 'v2_data/predictive_landscape_data_20261026/generations/d3', '5b52112ff3e8cd6b6f138dccd30405ee58d2d5847aa098789f9a09ebd0696953')
M2_LEDGER = (Path('/media/jubooz/EXTERNAL_2/predictive_landscape_metadata_recovery_20261027/m2/request_ledger.jsonl'), 'ccbc997e92bb73226b4e8c9309f6b03da592950e97a766470a180841295b8350')
STAGES = [('provider_screen', 'provider_screen', B / 'a3', W / 'acquisition_recipe_a3_screen.json', 'provider_screen'), ('exact_refresh', 'exact_refresh', B / 'a3', W / 'acquisition_recipe_a3_refresh.json', 'exact_refresh_plan_only'),
          ('exact_refresh', 'exact_refresh', B / 'a5_refresh', W / 'acquisition_recipe_a5_refresh_execution.json', 'exact_refresh_executed'), ('image_pilot', 'pilot_scope', B / 'a5_image_pilot', W / 'acquisition_recipe_a5_pilot_scope.json', 'pilot_scope'),
          ('image_pilot', 'pilot_fetch', B / 'a5_image_pilot', W / 'acquisition_recipe_a6_pilot_fetch_execution.json', 'pilot_fetch'),
          ('pilot_teacher', 'pilot_bind', O7, W / 'acquisition_recipe_a8_pilot_bind.json', 'pilot_bind'), ('pilot_teacher', 'pilot_camera_diagnostic', O7, W / 'acquisition_recipe_a8_pilot_camera_diagnostic.json', 'pilot_camera_diagnostic'),
          ('pilot_teacher', 'pilot_preflight', O7, W / 'acquisition_recipe_a8_pilot_preflight.json', 'pilot_preflight'),
          ('pilot_teacher', 'pilot_parity', O7, W / 'acquisition_recipe_a8_pilot_parity_execution.json', 'pilot_parity'), ('pilot_teacher', 'pilot_extract', O7, W / 'acquisition_recipe_a8_pilot_extract_execution.json', 'pilot_extract'),
          ('gap_plan', 'gap_plan', B / 'a11', W / 'acquisition_recipe_a11_gap_plan.json', 'gap_plan'), ('native_te', 'native_te_preflight', B / 'a11_native_te', W / 'acquisition_recipe_a11_native_te.json', 'native_te_preflight'),
          ('native_te', 'native_te', B / 'a11_native_te', W / 'acquisition_recipe_a11_native_te_execution.json', 'native_te'),
          ('prep_a13', 'prep_a13', B / 'a13', W / 'acquisition_recipe_a13_prep.json', 'prep_a13'), ('prep_a14', 'prep_a14', B / 'a14', W / 'acquisition_recipe_a14_prep.json', 'prep_a14'),
          ('t1b_front', 't1b_front_preflight', B / 'a15_t1b_front', W / 'acquisition_recipe_a15_t1b_front.json', 't1b_front_preflight'), ('p4_refresh', 'p4_plan', B / 'a16_p4', W / 'acquisition_recipe_a15_p4_refresh.json', 'p4_plan'),
          ('t1b_front', 't1b_front', B / 'a15_t1b_front', W / 'acquisition_recipe_a17_t1b_front_execution.json', 't1b_front'), ('p4_refresh', 'p4_refresh', B / 'a16_p4', W / 'acquisition_recipe_a17_p4_refresh_execution.json', 'p4_refresh'),
          ('prep_a18', 'prep_a18', B / 'a18', W / 'acquisition_recipe_a18_prep.json', 'prep_a18'), ('prep_a19', 'prep_a19', B / 'a19', W / 'acquisition_recipe_a19_prep.json', 'prep_a19'),
          ('prep_a20', 'prep_a20', B / 'a20', W / 'acquisition_recipe_a20_prep.json', 'prep_a20'),
          ('g2_refresh', 'g2_plan', B / 'a21_g2d', W / 'acquisition_recipe_a19_g2_d.json', 'g2_plan'), ('g2_refresh', 'g2_refresh', B / 'a21_g2d', W / 'acquisition_recipe_a21_g2_d_execution.json', 'g2_refresh'),
          ('prep_a21', 'prep_a21', B / 'a21', W / 'acquisition_recipe_a21_prep.json', 'prep_a21'),
          ('g2_dev_v2', 'g2dx_preflight', B / 'a22_g2dx', W / 'acquisition_recipe_a21_g2dx.json', 'g2dx_preflight'), ('g2_parity_v2', 'g2p_plan', B / 'a22_g2p', W / 'acquisition_recipe_a22_g2p.json', 'g2p_plan'),
          ('g2_parity_v3', 'g2p_plan', B / 'a23_g2p', W / 'acquisition_recipe_a23_g2p.json', 'g2p_plan_v3'),
          ('g2_parity_v3', 'g2p_fetch', B / 'a24_g2p', W / 'acquisition_recipe_a24_g2p_fetch_execution.json', 'g2p_fetch'), ('g2_parity_v3', 'g2p_compare', B / 'a24_g2p', W / 'acquisition_recipe_a24_g2p_compare_execution.json', 'g2p_compare'),
          ('g2_dev_v2', 'g2dx', B / 'a25_g2dx', W / 'acquisition_recipe_a25_g2dx_execution.json', 'g2dx'),
          ('g2_parity_jpeg', 'g2pj_preflight', B / 'a26_g2pj', W / 'acquisition_recipe_a26_g2pj.json', 'g2pj_preflight'),
          ('g2_parity_jpeg', 'g2pj', B / 'a27_g2pj', W / 'acquisition_recipe_a27_g2pj_execution.json', 'g2pj'), ('prep_a27', 'prep_a27', B / 'a27_prep2', W / 'acquisition_recipe_a27_prep.json', 'prep_a27'),
          ('g2d2_refresh', 'g2d2_preflight', B / 'a28_g2d2', W / 'acquisition_recipe_a28_g2d2.json', 'g2d2_preflight'),
          ('g2d2_refresh_v2', 'g2d2_preflight', B / 'a29_g2d2', W / 'acquisition_recipe_a28_g2d2.json', 'g2d2_preflight_v2'),
          ('g2d2_refresh_v2', 'g2d2_refresh', B / 'a30_g2d2', W / 'acquisition_recipe_a30_g2d2_execution.json', 'g2d2_refresh'),
          ('g2_dev2', 'g2dx2_preflight', B / 'a31_g2dx2b', W / 'acquisition_recipe_a31_g2dx2.json', 'g2dx2_preflight'),
          ('g2_dev3', 'g2dx2_preflight', B / 'a32_g2dx2', W / 'acquisition_recipe_a31_g2dx2.json', 'g2dx2_preflight_v3'),
          ('g2_dev3', 'g2dx2', B / 'a33_g2dx2', W / 'acquisition_recipe_a33_g2dx2_execution.json', 'g2dx2'),
          ('prep_a34', 'prep_a34', B / 'a34_prep2', W / 'acquisition_recipe_a34_prep.json', 'prep_a34'),
          ('pano_tranche', 'pano_preflight', B / 'a36_pano', W / 'acquisition_recipe_a36_pano.json', 'pano_preflight'),
          ('pano_tranche_v2', 'pano_preflight2', B / 'a37_pano', W / 'acquisition_recipe_a37_pano.json', 'pano_preflight2'),
          ('pano_tranche_v2', 'pano_tranche2', B / 'a37_pano', W / 'acquisition_recipe_a37_pano_execution.json', 'pano_tranche2')]


def generation_intact(G, expected):
    man = CO.load_json(G / 'source_manifest.json'); bad = [r for r, h in man['files'].items() if CO.sha(G / r) != h]
    return dict(source_manifest_sha256=CO.sha(G / 'source_manifest.json'), expected=expected, files=len(man['files']), mismatched=bad, intact=CO.sha(G / 'source_manifest.json') == expected and not bad)


def preservation():
    out = {g: generation_intact(MREC / 'generations' / g, s) for g, s in ACCEPTED.items()}
    out['d3'] = generation_intact(*D3); out['a1'] = generation_intact(*A1); out['a2'] = generation_intact(*A2); out['a2_unsubmitted_freeze_1'] = generation_intact(*A2_DRAFT); out['a3'] = generation_intact(*A3); out['a4'] = generation_intact(*A4); out['a5'] = generation_intact(*A5); out['a6'] = generation_intact(*A6); out['a7'] = generation_intact(*A7); out['a8_unsubmitted_freeze_1'] = generation_intact(*A8_DRAFT); out['a8'] = generation_intact(*A8); out['a9'] = generation_intact(*A9); out['a10'] = generation_intact(*A10); out['a11'] = generation_intact(*A11); out['a12'] = generation_intact(*A12); out['a13'] = generation_intact(*A13); out['a14'] = generation_intact(*A14); out['a15'] = generation_intact(*A15); out['a16'] = generation_intact(*A16); out['a17_unsubmitted_freeze_1'] = generation_intact(*A17_DRAFT); out['a17'] = generation_intact(*A17); out['a18'] = generation_intact(*A18); out['a19'] = generation_intact(*A19); out['a20'] = generation_intact(*A20); out['a21'] = generation_intact(*A21); out['a22'] = generation_intact(*A22); out['a23'] = generation_intact(*A23); out['a24'] = generation_intact(*A24); out['a25'] = generation_intact(*A25); out['a26'] = generation_intact(*A26)
    v, ok = VG.verify(A26[0], A26[1]); out['a26']['bound_verified'] = dict(ok=ok, bound=v.get('bound'), bound_mismatched=v.get('bound_mismatched')); out['a26']['intact'] = out['a26']['intact'] and ok
    out['a27'] = generation_intact(*A27); v, ok = VG.verify(A27[0], A27[1]); out['a27']['bound_verified'] = dict(ok=ok, bound=v.get('bound'), bound_mismatched=v.get('bound_mismatched')); out['a27']['intact'] = out['a27']['intact'] and ok
    out['a28'] = generation_intact(*A28); v, ok = VG.verify(A28[0], A28[1]); out['a28']['bound_verified'] = dict(ok=ok, bound=v.get('bound'), bound_mismatched=v.get('bound_mismatched')); out['a28']['intact'] = out['a28']['intact'] and ok
    out['a29'] = generation_intact(*A29); v, ok = VG.verify(A29[0], A29[1]); out['a29']['bound_verified'] = dict(ok=ok, bound=v.get('bound'), bound_mismatched=v.get('bound_mismatched')); out['a29']['intact'] = out['a29']['intact'] and ok
    out['a30'] = generation_intact(*A30); v, ok = VG.verify(A30[0], A30[1]); out['a30']['bound_verified'] = dict(ok=ok, bound=v.get('bound'), bound_mismatched=v.get('bound_mismatched')); out['a30']['intact'] = out['a30']['intact'] and ok
    out['a31'] = generation_intact(*A31); v, ok = VG.verify(A31[0], A31[1]); out['a31']['bound_verified'] = dict(ok=ok, bound=v.get('bound'), bound_mismatched=v.get('bound_mismatched')); out['a31']['intact'] = out['a31']['intact'] and ok
    out['a32'] = generation_intact(*A32); v, ok = VG.verify(A32[0], A32[1]); out['a32']['bound_verified'] = dict(ok=ok, bound=v.get('bound'), bound_mismatched=v.get('bound_mismatched')); out['a32']['intact'] = out['a32']['intact'] and ok
    out['a33'] = generation_intact(*A33); v, ok = VG.verify(A33[0], A33[1]); out['a33']['bound_verified'] = dict(ok=ok, bound=v.get('bound'), bound_mismatched=v.get('bound_mismatched')); out['a33']['intact'] = out['a33']['intact'] and ok
    out['a34'] = generation_intact(*A34); v, ok = VG.verify(A34[0], A34[1]); out['a34']['bound_verified'] = dict(ok=ok, bound=v.get('bound'), bound_mismatched=v.get('bound_mismatched')); out['a34']['intact'] = out['a34']['intact'] and ok
    out['a36'] = generation_intact(*A36); v, ok = VG.verify(A36[0], A36[1]); out['a36']['bound_verified'] = dict(ok=ok, bound=v.get('bound'), bound_mismatched=v.get('bound_mismatched')); out['a36']['intact'] = out['a36']['intact'] and ok
    out['a37'] = generation_intact(*A37); v, ok = VG.verify(A37[0], A37[1]); out['a37']['bound_verified'] = dict(ok=ok, bound=v.get('bound'), bound_mismatched=v.get('bound_mismatched')); out['a37']['intact'] = out['a37']['intact'] and ok
    out['m2_request_ledger'] = dict(path=str(M2_LEDGER[0]), sha256=CO.sha(M2_LEDGER[0]), expected=M2_LEDGER[1], intact=CO.sha(M2_LEDGER[0]) == M2_LEDGER[1])
    if not all(v['intact'] for v in out.values()): raise SystemExit(f'refused: an accepted / preserved artifact changed: {out}')
    with SB.ledger_for(CO.load_json(W / 'acquisition_recipe_a3_screen.json')) as L: out['a1_authorization_ledger'] = dict(path=str(L.path), sha256=CO.sha(L.path), **L.state(), total=L.summary()['total'])
    from acquisition import image_pilot as IP
    with SB.ledger_for(IP._ledger_recipe(CO.load_json(W / 'acquisition_recipe_a6_pilot_fetch_execution.json')['image_pilot'])) as L: out['a2_image_ledger'] = dict(path=str(L.path), sha256=CO.sha(L.path), **L.state(), total=L.summary()['total'], statement='the image authorization ledger after the a6 pilot execution')
    with SB.ledger_for(CO.load_json(W / 'acquisition_recipe_a21_g2_d_execution.json')) as L: out['g2d_authorization_ledger'] = dict(path=str(L.path), sha256=CO.sha(L.path), **L.state(), total=L.summary()['total'], statement='the G2-D phase ledger (closed after the a21 run)')
    if (out['g2d_authorization_ledger']['events'], out['g2d_authorization_ledger']['head']) != (895, '70af449a278f9d0296c1c3e90bea7208a0f51bf79ad589617e227d22d7dc43f1'): raise SystemExit('refused: the G2-D ledger is not at its final state')
    g2p = CO.load_json(W / 'acquisition_recipe_a22_g2p.json')
    with SB.ledger_for(g2p) as L: out['g2p_authorization_ledger'] = dict(path=str(L.path), exists=L.path.exists(), **L.state(), binding=dict(path=str(SB.files(g2p)[0]), sha256=CO.sha(SB.files(g2p)[0])), statement='the G2-P phase ledger: registered in a22 for its no-network plan; no event')
    rep = CO.load_json(B / 'a24_g2p/g2p_fetch/report.json')
    if (out['g2p_authorization_ledger']['events'], out['g2p_authorization_ledger']['head']) != (rep['ledger_after']['events'], rep['ledger_after']['head']): raise SystemExit('refused: the G2-P ledger is not exactly at its executed a24 fetch state')
    with SB.ledger_for(CO.load_json(W / 'acquisition_recipe_a30_g2d2_execution.json')) as L: out['g2d2_authorization_ledger'] = dict(path=str(L.path), sha256=CO.sha(L.path), **L.state(), total=L.summary()['total'], statement='the G2-D2 phase ledger (closed after the a30 run)')
    if (out['g2d2_authorization_ledger']['events'], out['g2d2_authorization_ledger']['head']) != (1124, '58973a439b8b77dcf014e4f4460a9b46c706f4be9ab15615ce6d45ccc4f237bc'): raise SystemExit('refused: the G2-D2 ledger is not at its executed a30 state')
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--report'); ap.add_argument('--extras'); ap.add_argument('--simulate'); ap.add_argument('--forecast'); a = ap.parse_args()
    G = Path(a.forecast) / 'a38' if a.forecast else W / 'generations' / 'a38'
    if a.simulate:   # the source tree only, into a scratch directory (never the generation)
        sim = Path(a.simulate)
        if sim.exists(): sys.exit(f'refused: {sim} exists')
        def put(src, rel):
            if not rel.startswith('source/'): return
            d = sim / rel; d.parent.mkdir(parents=True, exist_ok=True); shutil.copy2(src, d)
        return _source(put), print(f'simulated source tree: {sim}')
    if not (a.report and a.extras): sys.exit('refused: --report and --extras are required')
    if G.exists(): sys.exit(f'refused: {G} exists (generations are immutable)')
    tmp = G.with_name(G.name + '.tmp'); shutil.rmtree(tmp, ignore_errors=True); tmp.mkdir(parents=True); files = {}; phys = [(H[0].name, H, CO.load_json(H[0] / 'source_manifest.json')['files']) for H in HOLDERS]
    for H in HOLDERS:
        if CO.sha(H[0] / 'source_manifest.json') != H[1]: sys.exit(f'refused: holder {H[0].name} manifest differs from its pin')
    def put(src, rel):
        if rel in files or any(rel in b for b in BOUND.values()): return
        h = CO.sha(src)
        if not rel.startswith(('source/', 'config/')):
            for name, H, mf in phys:   # unchanged since a physical holder: bound to its copy (no duplicate payload)
                if mf.get(rel) == h and CO.sha(H[0] / rel) == h: BOUND.setdefault(name, {})[rel] = h; return
        d = tmp / rel; d.parent.mkdir(parents=True, exist_ok=True); shutil.copy2(src, d); files[rel] = CO.sha(d)
    stages, inherited = _source(put)
    _rest(put, a, G, tmp, files, stages, inherited)


def _source(put):
    """Stage records / receipt-bound outputs / recipes and every source file the frozen tests import (put() decides what is copied)."""
    stages = {}
    for modname, name, root, recipe, label in STAGES:
        mod = importlib.import_module(f'acquisition.{modname}'); sd = root / name; r = CO.load_json(sd / f'{name}.json')['receipt']
        if r['code'] != CO.code_hashes(mod.CODE): sys.exit(f'refused: {name} source differs from the code its receipt binds')
        if r['recipe_sha256'] != CO.sha(recipe): sys.exit(f'refused: {name} recipe differs from its receipt')
        for k, p in mod.CODE.items(): put(p, f'source/{Path(p).resolve().relative_to(REPO)}')
        put(recipe, f'config/{recipe.name}'); put(sd / f'{name}.json', f'outputs/{label}/{name}.json')
        for k, e in r['outputs'].items():
            if CO.sha(sd / e['path']) != e['sha256']: sys.exit(f'refused: {name} output {k} differs from its receipt')
            put(sd / e['path'], f'outputs/{label}/{e["path"]}')
        stages[label] = dict(stage=name, bulk_dir=str(sd), recipe=dict(path=str(recipe), sha256=CO.sha(recipe)), stage_record_sha256=CO.sha(sd / f'{name}.json'), outputs={k: e['sha256'] for k, e in r['outputs'].items()})
    inherited = {}
    a1files = CO.load_json(A1[0] / 'source_manifest.json')['files']
    for modname in ('native_panel', 'native_camera', 'settings_plan'):   # a1 stage code the inherited a1 tests import: byte-identical to the a1 frozen copies, so the staged suites run
        for k, p in importlib.import_module(f'acquisition.{modname}').CODE.items():
            rel = f'source/{Path(p).resolve().relative_to(REPO)}'
            if a1files.get(rel) != CO.sha(p): sys.exit(f'refused: inherited {rel} differs from its a1 frozen copy')
            put(p, rel); inherited[rel] = CO.sha(p)
    for p in sorted((REPO / 'scripts/acquisition').glob('*.py')): put(p, f'source/{p.relative_to(REPO)}')
    put(CO.HERE / 'legacy_lookup.py', f'source/{(CO.HERE / "legacy_lookup.py").resolve().relative_to(REPO)}')   # the guarded lookup route (not a stage)
    for mod in ('g2_refresh', 'g2_dev', 'g2_parity', 'g2_dev_v2', 'g2_parity_v2', 'g2_parity_v3', 'g2_parity_jpeg'):   # the G2 phase driver and the development executors (a21 versions as reviewed; v2 bound by the a22 records)
        for k, p in importlib.import_module(f'acquisition.{mod}').CODE.items(): put(p, f'source/{Path(p).resolve().relative_to(REPO)}')
    return stages, inherited


def _rest(put, a, G, tmp, files, stages, inherited):
    for p in [W / 'handoff_ack_a38.json', W / 'reviews/a37/review.md', W / 'reviews/a37/request_a38.txt', W / 'reviews/a37/identity.json', W / 'reviews/a37/normalization_counterexample.json', W / 'reviews/a37/records.txt', W / 'reviews/a37/tests.txt', W / 'reviews/a37/delivery.json', W / 'a38_identity_check.json', W / 'a38_before_state.json', W / 'a38_after_state.json', W / 'a38_reuse_evidence.json', W / 'a38_pano_execution_record.json', W / 'a38_pano_analysis.json', W / 'a38_view_candidates.parquet', W / 'a38_teacher_extraction_plan.json', W / 'a38_teacher_extraction_items.parquet', W / 'a37_frozen_tree_replay.json', W / 'review_ready_a36.json',
              W / 'handoff_ack_a37.json', W / 'reviews/a36/review.md', W / 'reviews/a36/request_a37.txt', W / 'reviews/a36/identity.json', W / 'reviews/a36/reproduce_cheirality.py', W / 'reviews/a36/cheirality.json', W / 'reviews/a36/delivery.json', W / 'a37_before_state.json', W / 'a37_after_state.json', W / 'a36_frozen_tree_replay.json', W / 'review_ready_a35.json',
              W / 'handoff_ack_a36.json', W / 'reviews/a35/review.md', W / 'reviews/a35/request_a36.txt', W / 'reviews/a35/plan_pins.json', W / 'reviews/a35/delivery.json', W / 'reviews/a35/a35_panorama_correction_ack.json', W / 'reviews/a35/a35_panorama_inventory.json', W / 'reviews/a35/a35_panorama_first_plan.md', W / 'reviews/a35/a35_panorama_pilot_scope.json', W / 'reviews/a35/a35_panorama_pilot_scope.parquet', W / 'a36_before_state.json', W / 'a36_after_state.json', W / 'handoff_ack_a35.json', W / 'a35_before_state.json', W / 'a35_panorama_correction_ack.json', W / 'a35_panorama_inventory.json', W / 'a35_panorama_first_plan.md', W / 'a35_panorama_pilot_scope.json', W / 'a35_panorama_pilot_scope.parquet', W / 'review_ready_a34.json', W / 'a34_frozen_tree_replay.json', W / 'reviews/a34/review.md', W / 'reviews/a34/reproduction.json', W / 'reviews/a34/reproduce.py', W / 'reviews/a34/request_a35.txt', W / 'reviews/a34/check.py', W / 'reviews/a34/checks.json', W / 'reviews/a34/delivery.json', W / 'reviews/a34/tests.txt', W / 'reviews/a34/verification.json',
              W / 'handoff_ack_a34.json', W / 'reviews/a33/review.md', W / 'reviews/a33/calibration_denominator.json', W / 'reviews/a33/check.py', W / 'reviews/a33/checks.json', W / 'reviews/a33/completion_route.md', W / 'reviews/a33/delivery.json', W / 'reviews/a33/outcomes.json', W / 'reviews/a33/outcomes.py', W / 'reviews/a33/request_a34.txt', W / 'reviews/a33/routing_repro.json', W / 'reviews/a33/routing_repro.py', W / 'reviews/a33/sizing_basis.json', W / 'reviews/a33/sizing_basis.py', W / 'reviews/a33/tests.txt', W / 'reviews/a33/verification.json', W / 'a33_frozen_tree_replay.json', W / 'review_ready_a32.json', W / 'a34_before_state.json', W / 'a34_after_first_run_state.json', W / 'a34_after_state.json', W / 'a34_prep_run.json',
              W / 'handoff_ack_a33.json', W / 'reviews/a32/review.md', W / 'reviews/a32/check.py', W / 'reviews/a32/checks.json', W / 'reviews/a32/delivery.json', W / 'reviews/a32/probe.json', W / 'reviews/a32/probe.py', W / 'reviews/a32/request_a33.txt', W / 'reviews/a32/tests.txt', W / 'reviews/a32/verification.json',
              W / 'a32_frozen_tree_replay.json', W / 'review_ready_a31.json', W / 'a33_before_state.json', W / 'a33_after_state.json', W / 'a33_g2dx2_recipe_diff.json', W / 'a33_g2dx2_execution_record.json', W / 'a33_reuse_evidence.json',
              W / 'handoff_ack_a32.json', W / 'reviews/a31/review.md', W / 'reviews/a31/check.py', W / 'reviews/a31/checks.json', W / 'reviews/a31/probe.json', W / 'reviews/a31/probe.py', W / 'reviews/a31/request_a32.txt', W / 'reviews/a31/tests.txt', W / 'reviews/a31/verification.json',
              W / 'a31_frozen_tree_replay.json', W / 'review_ready_a30.json', W / 'a32_before_state.json', W / 'a32_after_state.json', W / 'a32_probe_v3.json',
              W / 'handoff_ack_a31.json', W / 'reviews/a30/review.md', W / 'reviews/a30/check.py', W / 'reviews/a30/checks.json', W / 'reviews/a30/delivery.json', W / 'reviews/a30/request_a31.txt', W / 'reviews/a30/reuse.json', W / 'reviews/a30/reuse.py', W / 'reviews/a30/tests.txt', W / 'reviews/a30/verification.json',
              W / 'a30_frozen_tree_replay.json', W / 'review_ready_a29.json', W / 'a31_before_state.json', W / 'a31_after_state.json', W / 'a31_preflight_runs.json',
              W / 'handoff_ack_a30.json', W / 'reviews/a29/review.md', W / 'reviews/a29/check.py', W / 'reviews/a29/checks.json', W / 'reviews/a29/live_source.json', W / 'reviews/a29/probe.json', W / 'reviews/a29/probe.py', W / 'reviews/a29/records.txt', W / 'reviews/a29/request_a30.txt', W / 'reviews/a29/tests.txt', W / 'reviews/a29/verification.json',
              W / 'a29_frozen_tree_replay.json', W / 'review_ready_a28.json', W / 'a30_before_state.json', W / 'a30_after_state.json', W / 'a30_binding_registration.json', W / 'a30_g2d2_recipe_diff.json', W / 'a30_g2d2_execution_record.json', W / 'a30_reuse_evidence.json',
              W / 'handoff_ack_a29.json', W / 'reviews/a28/review.md', W / 'reviews/a28/check.py', W / 'reviews/a28/checks.json', W / 'reviews/a28/probe.json', W / 'reviews/a28/probe.py', W / 'reviews/a28/request_a29.txt', W / 'reviews/a28/tests.txt', W / 'reviews/a28/verification.json',
              W / 'a28_frozen_tree_replay.json', W / 'review_ready_a27.json', W / 'a29_before_state.json', W / 'a29_probe_v2.json',
              W / 'handoff_ack_a28.json', W / 'reviews/a27/review.md', W / 'reviews/a27/check.py', W / 'reviews/a27/checks.json', W / 'reviews/a27/inventory_check.json', W / 'reviews/a27/request_a28.txt', W / 'reviews/a27/test_prep.txt', W / 'reviews/a27/test_records.txt', W / 'reviews/a27/verification.json',
              W / 'a27_frozen_tree_replay.json', W / 'review_ready_a26.json', W / 'a28_before_state.json',
              W / 'handoff_ack_a27.json', W / 'reviews/a26/review.md', W / 'reviews/a26/check.py', W / 'reviews/a26/checks.json', W / 'reviews/a26/request_a27.txt', W / 'reviews/a26/test_jpeg.txt', W / 'reviews/a26/test_records.txt', W / 'reviews/a26/verification.json',
              W / 'a26_frozen_tree_replay.json', W / 'review_ready_a25.json', W / 'a27_before_state.json', W / 'a27_after_state.json', W / 'a27_reuse_evidence.json', W / 'a27_g2pj_execution_record.json', W / 'a27_g2pj_recipe_diff.json', W / 'a27_prep_run.json',
              W / 'handoff_ack_a26.json', W / 'reviews/a25/review.md', W / 'reviews/a25/check.py', W / 'reviews/a25/checks.json', W / 'reviews/a25/request_a26.txt', W / 'reviews/a25/test_records.txt',
              W / 'a25_frozen_tree_replay.json', W / 'review_ready_a24.json', W / 'a26_before_state.json', W / 'a26_g2v_sizing_audit.json', W / 'a26_storage.json',
              W / 'handoff_ack_a25.json', W / 'reviews/a24/review.md', W / 'reviews/a24/check.py', W / 'reviews/a24/checks.json', W / 'reviews/a24/request_a25.txt', W / 'reviews/a24/test_dev.txt', W / 'reviews/a24/test_dev_base.txt', W / 'reviews/a24/test_preflight.txt', W / 'reviews/a24/test_records.txt',
              W / 'a24_frozen_tree_replay.json', W / 'review_ready_a23.json', W / 'a25_preflight_check.json', W / 'a25_g2dx_recipe_diff.json', W / 'a25_before_state.json', W / 'a25_after_state.json', W / 'a25_g2dx_execution_record.json', W / 'a25_reuse_evidence.json', W / 'a25_g2p_parity_analysis.json',
              W / 'handoff_ack_a24.json', W / 'reviews/a23/review.md', W / 'reviews/a23/check.py', W / 'reviews/a23/checks.json', W / 'reviews/a23/request_a24.txt', W / 'reviews/a23/test_parity.txt', W / 'reviews/a23/test_records.txt',
              W / 'a23_frozen_tree_replay.json', W / 'review_ready_a22.json', W / 'a24_preflight_check.json', W / 'a24_g2p_recipe_diffs.json', W / 'a24_before_state.json', W / 'a24_after_state.json', W / 'a24_g2p_execution_record.json', W / 'a24_reuse_evidence.json',
              W / 'handoff_ack_a23.json', W / 'reviews/a22/review.md', W / 'reviews/a22/check.py', W / 'reviews/a22/checks.json', W / 'reviews/a22/probe_reuse.py', W / 'reviews/a22/probe_reuse.txt', W / 'reviews/a22/request_a23.txt', W / 'reviews/a22/test_parity.txt',
              W / 'a22_frozen_tree_replay.json', W / 'review_ready_a21.json', W / 'a23_before_state.json', W / 'a23_after_state.json', W / 'a23_g2p_binding_check.json', W / 'a23_probe_reuse_v3.txt', W / 'a23_g2_executor_review.md',
              W / 'handoff_ack_a22.json', W / 'reviews/a21/review.md', W / 'reviews/a21/check.py', W / 'reviews/a21/checks.json', W / 'reviews/a21/probe_plan.py', W / 'reviews/a21/probe_plan.txt', W / 'reviews/a21/request_a22.txt', W / 'reviews/a21/test_g2_dev.txt', W / 'reviews/a21/test_g2_parity.txt', W / 'reviews/a21/test_prep.txt',
              W / 'a21_frozen_tree_replay.json', W / 'review_ready_a20.json', W / 'a22_before_state.json', W / 'a22_after_state.json', W / 'a22_g2p_preregistration_check.json', W / 'a22_probe_plan_v2.txt', W / 'a22_g2_executor_review.md',
              W / 'handoff_ack_a21.json', W / 'reviews/a20/review.md', W / 'reviews/a20/check.py', W / 'reviews/a20/checks.json', W / 'reviews/a20/request_a21.txt', W / 'reviews/a20/test_prep.txt', W / 'reviews/a20/delivery.json', W / 'a20_frozen_tree_replay.json', W / 'review_ready_a19.json',
              W / 'a21_before_state.json', W / 'a21_after_state.json', W / 'a21_g2d_preflight_check.json', W / 'a21_g2d_execution_record.json', W / 'acquisition_recipe_a21_g2dx.json', W / 'acquisition_recipe_a21_g2p.json', W / 'a21_g2_executor_review.md',
              W / 'handoff_ack_a20.json', W / 'reviews/a19/review.md', W / 'reviews/a19/check.py', W / 'reviews/a19/checks.json', W / 'reviews/a19/probe_resume.py', W / 'reviews/a19/resume_probe.json', W / 'reviews/a19/request_a20.txt', W / 'reviews/a19/test_g2_refresh.txt', W / 'reviews/a19/test_prep.txt', W / 'reviews/a19/test_prep_rerun.txt', W / 'a19_frozen_tree_replay.json', W / 'review_ready_a18.json', W / 'a20_g2_executor_plan.md',
              W / 'handoff_ack_a19.json', W / 'reviews/a18/review.md', W / 'reviews/a18/accepted_front_archive_extension.json', W / 'reviews/a18/check.py', W / 'reviews/a18/checks.json', W / 'reviews/a18/delivery.json', W / 'reviews/a18/request_a19.txt', W / 'reviews/a18/test_prep.txt', W / 'a18_frozen_tree_replay.json', W / 'review_ready_a17.json', W / 'acquisition_recipe_a19_g2_d.json',
              W / 'handoff_ack_a18.json', W / 'reviews/a17/review.md', W / 'reviews/a17/outcomes.json', W / 'reviews/a17/outcomes.py', W / 'reviews/a17/checks.json', W / 'reviews/a17/check.py', W / 'reviews/a17/request_a18.txt', W / 'reviews/a17/test_p4.txt', W / 'reviews/a17/test_t1b.txt', W / 'reviews/a17/a18_delivery.json', W / 'a17_frozen_tree_replay.json', W / 'review_ready_a16.json',
              W / 'handoff_ack_a17.json', W / 'reviews/a16/review.md', W / 'reviews/a16/checks.json', W / 'reviews/a16/request_a17.txt', W / 'reviews/a16/check.py', W / 'reviews/a16/probe_missing_raw.py', W / 'reviews/a16/probe_missing_raw.txt', W / 'reviews/a16/scope_check.json', W / 'reviews/a16/test_p4.txt', W / 'a16_frozen_tree_replay.json', W / 'review_ready_a15.json', W / 'a17_execution_record.json', W / 'a17_before_state.json', W / 'a17_after_t1b_state.json', W / 'a17_after_state.json', W / 'a17_p4_a1_cross_check.json', W / 'acquisition_recipe_a15_t1b_front.json', W / 'acquisition_recipe_a15_p4_refresh.json', W / 'handoff_ack_a16.json', W / 'reviews/a15/review.md', W / 'reviews/a15/checks.json', W / 'reviews/a15/request_a16.txt', W / 'reviews/a15/check.py', W / 'reviews/a15/probe_missing_raw.py', W / 'reviews/a15/probe_missing_raw.txt', W / 'reviews/a15/test_p4.txt', W / 'reviews/a15/test_t1b.txt', W / 'a15_frozen_tree_replay.json', W / 'review_ready_a14.json', W / 'handoff_ack_a15.json', W / 'reviews/a14/review.md', W / 'reviews/a14/checks.json', W / 'reviews/a14/request_a15.txt', W / 'reviews/a14/check.py', W / 'a14_frozen_tree_replay.json', W / 'review_ready_a13.json', W / 'a15_t1b_cost_evidence.json', W / 'a15_a14c1_correction.json', W / 'a15_resource_ledger.json', W / 'handoff_ack_a14.json', W / 'reviews/a13/review.md', W / 'reviews/a13/checks.json', W / 'reviews/a13/request_a14.txt', W / 'reviews/a13/check.py', W / 'a13_frozen_tree_replay.json', W / 'review_ready_a12.json', W / 'handoff_ack_a13.json', W / 'reviews/a12/review.md', W / 'reviews/a12/checks.json', W / 'reviews/a12/request_a13.txt', W / 'reviews/a12/check.py', W / 'a12_frozen_tree_replay.json', W / 'handoff_ack_a12.json', W / 'a12_t1_execution_record.json', W / 'a12_next_preparation_plan.md', W / 'reviews/a11/review.md', W / 'reviews/a11/independent_checks.json', W / 'reviews/a11/request_a12.txt', W / 'reviews/a11/check.py', W / 'a11_frozen_tree_replay.json', W / 'handoff_ack_a11.json', W / 'a11_native_te_run_plan.md', W / 'reviews/a10/review.md', W / 'reviews/a10/a11_delivery.json', W / 'handoff_ack_a10.json', W / 'a10_gap_plan_and_t1.md', W / 'a10_frozen_tree_replay.json', W / 'reviews/a9/review.md', W / 'reviews/cohort_planning/handoff_guidance.md', REPO / 'v2/predictive_landscape_targeted_acquisition_20261028.md', W / 'handoff_ack_a9.json', W / 'a9_teacher_execution_record.json', W / 'a9_consumer_preflight.json', W / 'reviews/a8/review.md', W / 'reviews/a8/independent_gate_probe.json', W / 'handoff_ack_a8.json', W / 'a8_parity_extraction_plan.md', W / 'acquisition_recipe_a8_pilot_parity.json', W / 'acquisition_recipe_a8_pilot_extract.json', W / 'a6_pilot_execution_record.json', W / 'a6_pilot_crop_qc.json', W / 'a5_refresh_execution_record.json', W / 'a6_qualification_parity_plan.md', W / 'a2_teacher_parity_plan.md', W / 'reviews/a7/review.md', W / 'reviews/a7/gate_probe.json', W / 'protected_read_incident_20261028.json']: put(p, f'config/{p.parent.name}_{p.name}' if p.parent.parent.name == 'reviews' else f'config/{p.name}')   # review files share a name: keep each one (a9 kept only the first review.md)
    for p in sorted((O7 / 'pilot_camera_diagnostic' / 'features').glob('features_*')): put(p, f'outputs/pilot_camera_diagnostic/features/{p.name}')   # the bound SIFT shards the features manifest names
    pt = O7 / 'pilot_parity' / 'teacher' / 'parity'; et = O7 / 'pilot_extract' / 'teacher'
    for p in sorted(list(pt.glob('*.json')) + list(pt.glob('*.parquet')) + list((et / 'chunks').glob('*.json')) + list(et.glob('chunk_*.json'))): put(p, f'outputs/{p.relative_to(O7)}')   # parity inputs / batches / chunk receipts, extraction chunk receipts
    t1 = B / 'a11_native_te/native_te/features'; t1_shards = {}
    for p in sorted(t1.glob('features_*')):
        if p.suffix == '.json': put(p, f'outputs/native_te/features/{p.name}')   # shard binding sidecars (small) are copied
        else: t1_shards[p.name] = dict(sha256=CO.sha(p), bytes=p.stat().st_size)   # the npz shards stay on the bulk disk, bound
    fmn = CO.load_json(B / 'a11_native_te/native_te/features_manifest.json')
    t1b = B / 'a15_t1b_front/t1b_front/features'; t1b_shards = {}
    for p in sorted(t1b.glob('features_*')):
        if p.suffix == '.json': put(p, f'outputs/t1b_front/features/{p.name}')   # shard binding sidecars (small) are copied
        else: t1b_shards[p.name] = dict(sha256=CO.sha(p), bytes=p.stat().st_size)   # the npz shards stay on the bulk disk, bound
    if {k: v['npz'] for k, v in CO.load_json(B / 'a15_t1b_front/t1b_front/features_manifest.json')['shards'].items()} != {k: v['sha256'] for k, v in t1b_shards.items()}: sys.exit('refused: T1b feature shards differ from the stage features manifest')
    for p in sorted((B / 'a15_t1b_front/t1b_front/matches_chunks').glob('chunk_*')): put(p, f'outputs/t1b_front/matches_chunks/{p.name}')   # the bound matching chunks
    if {k: v['npz'] for k, v in fmn['shards'].items()} != {k: v['sha256'] for k, v in t1_shards.items()}: sys.exit('refused: T1 feature shards differ from the stage features manifest')
    gpu_stores = {}
    for root in [pt / d for d in ('archived_contract', 'fresh_masks', 'partial', 'resume')] + [et / 'checkpoints', et / 'partial']:
        for p in sorted(x for x in root.rglob('*') if x.is_file()): gpu_stores[str(p.relative_to(O7))] = dict(sha256=CO.sha(p), bytes=p.stat().st_size)
    fcfg = CO.load_json(W / 'acquisition_recipe_a6_pilot_fetch_execution.json')['image_pilot']; croot = Path(fcfg['storage']['crop_root']); rroot = Path(fcfg['storage']['raw_root'])
    for p in sorted(croot.iterdir()): put(p, f'outputs/pilot_fetch/crops/{p.name}')   # the promoted crops and their canonical sidecars
    raw_assets = {}
    for p in sorted(x for x in rroot.rglob('*') if x.is_file()):
        if '.tmp' in p.name or CO.sha(p) != p.name: sys.exit(f'refused: raw asset {p} is partial or does not match its content address')
        raw_assets[p.name] = p.stat().st_size
    for d in ('raw_source_records', 'provider_ledger', 'image_ledger', 'provider_authorizations', 'exposure_history', 'code_archive', 'development_allocations'):
        for p in sorted((W / d).rglob('*')):
            if p.is_file() and not p.name.endswith('.lock') and '__pycache__' not in p.parts: put(p, f'records/{d}/{p.relative_to(W / d)}')
    put(B / 'exposure_history_anchor.json', 'records/exposure_history_external_anchor.json'); put(B / 'development_allocations_anchor.json', 'records/development_allocations_external_anchor.json')
    for p in sorted((W / 'superseded_drafts' / 'a8_draft_1').iterdir()): put(p, f'records/superseded_drafts/a8_draft_1/{p.name}')
    for p in sorted((W / 'superseded_drafts' / 'a11_draft_1').iterdir()): put(p, f'records/superseded_drafts/a11_draft_1/{p.name}')
    for p in sorted((W / 'superseded_drafts' / 'a13_draft_1').iterdir()): put(p, f'records/superseded_drafts/a13_draft_1/{p.name}')
    put(W / 'superseded_drafts' / 'a17_unsubmitted_freeze_1_note.json', 'records/superseded_drafts/a17_unsubmitted_freeze_1_note.json')
    for p in sorted(x for x in (W / 'superseded_drafts' / 'a19_draft_1').rglob('*') if x.is_file()): put(p, f'records/superseded_drafts/a19_draft_1/{p.relative_to(W / "superseded_drafts" / "a19_draft_1")}')
    for p in sorted((B / 'a13_superseded_drafts').rglob('*')):
        if p.is_file(): put(p, f'records/superseded_drafts/a13_bulk/{p.relative_to(B / "a13_superseded_drafts")}')
    for p in sorted((B / 'a8_superseded_drafts').rglob('*')):
        if p.is_file(): put(p, f'records/superseded_drafts/a8_bulk/{p.relative_to(B / "a8_superseded_drafts")}')
    for root in [r for r in (B / 'a3/superseded_drafts', B / 'a5_refresh/superseded_drafts', B / 'a5_image_pilot/superseded_drafts') if r.exists()]:
        for p in sorted(root.rglob('*')):
            if p.is_file(): put(p, f'records/superseded_drafts/{root.parent.name}/{p.relative_to(root)}')
    for p in sorted((W / 'logs').glob('a3_*')) + sorted((W / 'logs').glob('a5_*')) + sorted((W / 'logs').glob('a6_*')) + sorted((W / 'logs').glob('a8_*')) + sorted((W / 'logs').glob('a9_*')) + sorted((W / 'logs').glob('a10_*')) + sorted((W / 'logs').glob('a11_*')) + sorted((W / 'logs').glob('a12_*')) + sorted((W / 'logs').glob('a13_*')) + sorted((W / 'logs').glob('a14_*')) + sorted((W / 'logs').glob('a15_*')) + sorted((W / 'logs').glob('a16_*')) + sorted((W / 'logs').glob('a17_*')) + sorted((W / 'logs').glob('a18_*')) + sorted((W / 'logs').glob('a19_*')) + sorted((W / 'logs').glob('a20_*')) + sorted((W / 'logs').glob('a21_*')) + sorted((W / 'logs').glob('a22_*')) + sorted((W / 'logs').glob('a23_*')) + sorted((W / 'logs').glob('a24_*')) + sorted((W / 'logs').glob('a25_*')) + sorted((W / 'logs').glob('a26_*')) + sorted((W / 'logs').glob('a27_*')) + sorted((W / 'logs').glob('a28_*')) + sorted((W / 'logs').glob('a29_*')) + sorted((W / 'logs').glob('a30_*')) + sorted((W / 'logs').glob('a31_*')) + sorted((W / 'logs').glob('a32_*')) + sorted((W / 'logs').glob('a33_*')) + sorted((W / 'logs').glob('a34_*')) + sorted((W / 'logs').glob('a36_*')) + sorted((W / 'logs').glob('a37_*')) + sorted((W / 'logs').glob('a38_*')): put(p, f'logs/{p.name}')
    put(a.report, 'data_report.md')
    for p in sorted(Path(a.extras).rglob('*')):
        if p.is_file(): put(p, f'extras/{p.relative_to(a.extras)}')
    pres = preservation(); CO.save_json(tmp / 'preservation.json', pres); files['preservation.json'] = CO.sha(tmp / 'preservation.json')
    tests = {}
    for f in sorted(Path(a.extras).glob('pytest_*.txt')):
        txt = f.read_text(); m = re.search(r'(\d+) passed', txt); x = re.search(r'(\d+) failed', txt); tests[f.name] = dict(passed=int(m.group(1)) if m else None, failed=int(x.group(1)) if x else 0)
    if set(tests) != FOCUSED or any(v['failed'] or not v['passed'] for v in tests.values()): sys.exit(f'refused: a test battery did not pass: {tests}')
    pilot = CO.load_json(W / 'acquisition_recipe_a6_pilot_fetch_execution.json')['image_pilot']
    external = dict(a1_generation=dict(path=str(A1[0]), source_manifest_sha256=A1[1]), a2_generation=dict(path=str(A2[0]), source_manifest_sha256=A2[1]), a3_generation=dict(path=str(A3[0]), source_manifest_sha256=A3[1]), a4_generation=dict(path=str(A4[0]), source_manifest_sha256=A4[1], role='the exact-id refresh was executed from generations/a4/source'), a5_generation_executing_source=dict(path=str(A5[0]), source_manifest_sha256=A5[1], role='the image pilot was executed from generations/a5/source'), a6_generation=dict(path=str(A6[0]), source_manifest_sha256=A6[1], role='the reviewed pilot outputs the bind authenticates'), a7_generation=dict(path=str(A7[0]), source_manifest_sha256=A7[1], role='the pre-repair adapter and its records (preserved; its draft and bulk outputs stay with it)'), a8_unsubmitted_freeze_1=dict(path=str(A8_DRAFT[0]), source_manifest_sha256=A8_DRAFT[1], role='frozen before submission; its frozen tree could not import encounter_field.common (not in the code identity); preserved, never submitted'), a8_generation=dict(path=str(A8[0]), source_manifest_sha256=A8[1], role='the accepted adapter and the base recipes the execution recipes were made from'), a9_generation=dict(path=str(A9[0]), source_manifest_sha256=A9[1], role='the accepted diagnostic teacher outputs (development_render_diagnostic); the plan authenticates its pilot bind / extract records against it'), a12_generation=dict(path=str(A12[0]), source_manifest_sha256=A12[1], role='the accepted T1 execution (native 2021 sidecar domain, T1 days); prep_a13 authenticates its native_te record against it'), a11_generation=dict(path=str(A11[0]), source_manifest_sha256=A11[1], role='the reviewed native_te build, base recipe, preflight and corrected plan this run executed'), t1b_feature_shards=dict(root=str(t1b), files=t1b_shards, n=len(t1b_shards), bytes=int(sum(v['bytes'] for v in t1b_shards.values()))), t1_feature_shards=dict(root=str(t1), files=t1_shards, n=len(t1_shards), bytes=int(sum(v['bytes'] for v in t1_shards.values())), statement='bound by sha256 + size, equal to the stage features manifest; re-hashed at freeze'), a10_generation=dict(path=str(A10[0]), source_manifest_sha256=A10[1], role='the submitted a10 plan (preserved): native_te binds its frozen gap_plan record and T1 membership; the a10 gap_plan run and its withdrawn claims stay there'),
                    gpu_stores=dict(root=str(O7), files=gpu_stores, n=len(gpu_stores), bytes=int(sum(v['bytes'] for v in gpu_stores.values())), statement='parity and extraction checkpoint stores (npz + receipts, incl. the parity quarantine); the extraction manifest names the same checkpoint digests'),
                    d3_generation=dict(path=str(D3[0]), source_manifest_sha256=D3[1], role='the frozen driver and the teacher recipe section'), accepted_extraction_binding=CO.load_json(W / 'acquisition_recipe_a8_pilot_preflight.json')['pilot_teacher']['accepted_binding'], teacher_assets_json_sha256=CO.load_json(W / 'acquisition_recipe_a8_pilot_preflight.json')['pilot_teacher']['teacher']['assets_json_sha256'],
                    raw_assets=dict(root=str(rroot), layout='content-addressed bytes/<2>/<sha256>', files=raw_assets, n=len(raw_assets), bytes=int(sum(raw_assets.values()))), m6=ACCEPTED['m6'], d3=D3[1], m4_producer_reference={k: v for k, v in pilot['producer'].items()}, streetlevel_pinned_tree=dict(path=str(P.PIN), files=P.pinned_digests(), auth_sha256=pilot['apple']['auth_sha256']),
                    teacher_runtime='/media/jubooz/DISK_2/conda_envs/attention_pass/bin/python (plan only; bound by the accepted d3 teacher route)', orchestration_runtime='baukultur_vpr', bulk_root=str(B))
    external['a13_generation'] = dict(path=str(A13[0]), source_manifest_sha256=A13[1], role='preserved unchanged; its P1 provenance and P5 specification are carried by authenticated reference')
    external['a14_generation'] = dict(path=str(A14[0]), source_manifest_sha256=A14[1], role='preserved unchanged; the T1b membership / reservation and the P4 lists the drivers consume')
    external['a15_generation'] = dict(path=str(A15[0]), source_manifest_sha256=A15[1], role='preserved unchanged; its P4 plan receipt (pre-repair code) stays with it; the T1b preflight it froze is re-bound here unchanged')
    external['a17_unsubmitted_freeze_1'] = dict(path=str(A17_DRAFT[0]), source_manifest_sha256=A17_DRAFT[1], role='frozen by mistake before the report was filled; never submitted; preserved unchanged')
    external['a16_generation'] = dict(path=str(A16[0]), source_manifest_sha256=A16[1], role='preserved unchanged; the reviewed repaired P4 plan and the frozen pre-execution history / ledger the pinned tests replay')
    external['a17_generation'] = dict(path=str(A17[0]), source_manifest_sha256=A17[1], role='preserved unchanged; the accepted executed T1b / P4 runs (the T1b evidence the candidate cites; the post-execution history / ledger the a18 tests replay)')
    external['a18_generation'] = dict(path=str(A18[0]), source_manifest_sha256=A18[1], role='preserved unchanged; the reviewed candidate and the a18 planning outputs')
    external['a19_generation'] = dict(path=str(A19[0]), source_manifest_sha256=A19[1], role='preserved unchanged; the reviewed G2 plan, G2-D keys / recipe and the a19 modules (exposure_dev, g2_plan) as reviewed')
    external['a20_generation'] = dict(path=str(A20[0]), source_manifest_sha256=A20[1], role='preserved unchanged; the accepted repairs (exposure_dev_v2, g2_sizing) and the frozen G2-V cap')
    external['a37_generation'] = dict(path=str(A37[0]), source_manifest_sha256=A37[1], role='preserved unchanged; the released source (pano_align_v2, pano_tranche_v2), its preflight and execution recipe; the physical holder of the files new in a37 that this generation binds')
    external['a36_generation'] = dict(path=str(A36[0]), source_manifest_sha256=A36[1], role='preserved unchanged; pano_align v1 / pano_tranche v1 and their preflight (the same scope / roles / views / holds the a37 preflight reproduces byte-identically); the physical holder of the files new in a36 that this generation binds')
    external['a34_generation'] = dict(path=str(A34[0]), source_manifest_sha256=A34[1], role='preserved unchanged; the accepted a34 routing correction and census (route_pairs pinned by the pano preflight); the physical holder of the files new in a34 that this generation binds')
    external['a33_generation'] = dict(path=str(A33[0]), source_manifest_sha256=A33[1], role='preserved unchanged; the accepted executed G2-DX2 development run (g2_dev3), its completed-reuse proof and exposure registration; prep_a34 consumes its matches by accepted-record pin; the physical holder of the files new in a33 that this generation binds')
    external['a32_generation'] = dict(path=str(A32[0]), source_manifest_sha256=A32[1], role='preserved unchanged; the A31-P1 repair (g2_dev3) and the rebuilt preflight that is the release basis of the a33 run; the physical holder of the files new in a32 that this generation binds')
    external['a31_generation'] = dict(path=str(A31[0]), source_manifest_sha256=A31[1], role='preserved unchanged; the G2-DX2 implementation (g2_dev2, superseded by the A31-P1 repair), its preflights and certification; the physical holder of the files new in a31 that this generation binds')
    external['a30_generation'] = dict(path=str(A30[0]), source_manifest_sha256=A30[1], role='preserved unchanged; the executed G2-D2 metadata run, its allocation and readiness (the inputs this G2-DX2 preflight authenticates); the physical holder of the files new in a30 that this generation binds')
    external['a29_generation'] = dict(path=str(A29[0]), source_manifest_sha256=A29[1], role='preserved unchanged; the accepted A28-P1 / P2 repair and the a29 v2 preflight (the release basis of the a30 run); the physical holder of the files new in a29 that this generation binds')
    external['a28_generation'] = dict(path=str(A28[0]), source_manifest_sha256=A28[1], role='preserved unchanged; the a28 G2-D2 executor (superseded by the A28-P1 / P2 repair), its preflight record and certification; the physical holder of the files new in a28 that this generation binds')
    external['a27_generation'] = dict(path=str(A27[0]), source_manifest_sha256=A27[1], role='preserved unchanged; the executed G2-PJ diagnostic, the accepted prep_a27 tranche (the G2-D2 keys this generation preflights); the physical holder of the files new in a27 that this generation binds')
    external['a26_generation'] = dict(path=str(A26[0]), source_manifest_sha256=A26[1], role='preserved unchanged; the accepted G2-PJ engineering and the released base / preflight; the physical holder of the files new in a26 that this generation binds')
    external['a25_generation'] = dict(path=str(A25[0]), source_manifest_sha256=A25[1], role='preserved unchanged; the accepted G2-DX run; the physical holder of every older file this generation binds by digest')
    external['a24_generation'] = dict(path=str(A24[0]), source_manifest_sha256=A24[1], role='preserved unchanged; the accepted G2-P execution (fetch, failed parity) and its records')
    external['a23_generation'] = dict(path=str(A23[0]), source_manifest_sha256=A23[1], role='preserved unchanged; the accepted v3 repair and the released v3 G2-P plan (the base / plan pins of the a24 execution)')
    external['a22_generation'] = dict(path=str(A22[0]), source_manifest_sha256=A22[1], role='preserved unchanged; the A21-P1 repairs, the G2-DX preflight and the (superseded) v2 G2-P plan as reviewed')
    external['a21_generation'] = dict(path=str(A21[0]), source_manifest_sha256=A21[1], role='preserved unchanged; the accepted G2-D execution evidence and the a21 executors / recipes as reviewed (g2_dev, g2_parity bound by prep_a21)')
    xr = CO.load_json(W / 'a25_g2dx_execution_record.json'); fdir = B / 'a25_g2dx/g2dx/features'
    for p in sorted(fdir.glob('features_*.json')): put(p, f'outputs/g2dx/features/{p.name}')
    g2dx_shards = {p.name: dict(sha256=CO.sha(p), bytes=p.stat().st_size) for p in sorted(fdir.glob('features_*.npz'))}
    if {k: v['npz'] for k, v in CO.load_json(B / 'a25_g2dx/g2dx/features_manifest.json')['shards'].items()} != {k: v['sha256'] for k, v in g2dx_shards.items()}: sys.exit('refused: G2-DX feature shards differ from the stage features manifest')
    for p in sorted((B / 'a25_g2dx/g2dx/matches_chunks').glob('chunk_*')): put(p, f'outputs/g2dx/matches_chunks/{p.name}')
    external['g2dx_feature_shards'] = dict(root=str(fdir), files=g2dx_shards, n=len(g2dx_shards), bytes=int(sum(v['bytes'] for v in g2dx_shards.values())))
    sup = CO.load_json(W / 'a27_prep_run.json')['superseded']; sdir = B / sup['out'] / 'prep_a27'
    if CO.sha(sdir / 'prep_a27.json') != sup['record']['sha256']: sys.exit('refused: the superseded prep record differs from its pin')
    for p in sorted(sdir.iterdir()): put(p, f'outputs/superseded/a27_prep_first_run/{p.name}')
    runs = CO.load_json(W / 'a31_preflight_runs.json'); sp = runs['superseded']; sdir = B / sp['out'] / 'g2dx2_preflight'
    if CO.sha(sdir / 'g2dx2_preflight.json') != sp['record']['sha256']: sys.exit('refused: the superseded G2-DX2 preflight record differs from its pin')
    for p in sorted(sdir.iterdir()): put(p, f'outputs/superseded/a31_g2dx2_first_preflight/{p.name}')
    pr = CO.load_json(W / 'a34_prep_run.json'); sp = pr['superseded']; sdir = B / sp['out'] / 'prep_a34'
    if CO.sha(sdir / 'prep_a34.json') != sp['record']['sha256'] or CO.sha(B / pr['out'] / 'prep_a34/prep_a34.json') != pr['record']['sha256']: sys.exit('refused: a prep_a34 record differs from its run-record pin')
    first_identical = {}   # byte-identical to the corrected run's copy in this generation: bound to it (no duplicate payload); the differing files are copied
    for p in sorted(sdir.iterdir()):
        q = B / pr['out'] / 'prep_a34' / p.name; h = CO.sha(p)
        if p.name != 'prep_a34.json' and q.exists() and CO.sha(q) == h: first_identical[p.name] = dict(sha256=h, bytes=p.stat().st_size, same_as=f'outputs/prep_a34/{p.name}')
        else: put(p, f'outputs/superseded/a34_prep_first_run/{p.name}')
    xr = CO.load_json(W / 'a33_g2dx2_execution_record.json'); ru = CO.load_json(W / 'a33_reuse_evidence.json'); sd = B / 'a33_g2dx2/g2dx2'
    if not ru['ok']: sys.exit('refused: the completed-reuse proof did not pass')
    for p in sorted((sd / 'features').glob('features_*.json')): put(p, f'outputs/g2dx2/features/{p.name}')   # the shard binding sidecars (small) are copied
    x_shards = {p.name: dict(sha256=CO.sha(p), bytes=p.stat().st_size) for p in sorted((sd / 'features').glob('features_*.npz'))}
    if {k: v['npz'] for k, v in CO.load_json(sd / 'features_manifest.json')['shards'].items()} != {k: v['sha256'] for k, v in x_shards.items()} or set(xr['evidence']['features']['shards']) != set(x_shards): sys.exit('refused: the G2-DX2 feature shards differ from the run manifest / execution record')
    for p in sorted((sd / 'matches_chunks').glob('chunk_*')): put(p, f'outputs/g2dx2/matches_chunks/{p.name}')   # the bound match chunks (the cache tree the manifest names)
    put(sd / 'attempts.jsonl', 'outputs/g2dx2/attempts.jsonl')
    external['g2dx2_feature_shards'] = dict(root=str(sd / 'features'), files=x_shards, n=len(x_shards), bytes=int(sum(v['bytes'] for v in x_shards.values())), statement='the NPZ feature shards stay on the bulk disk, bound by digest (equal to features_manifest.json and the execution record)')
    bound = {n: dict(generation=str(H[0]), source_manifest_sha256=H[1], files=dict(sorted(BOUND.get(n, {}).items())), n=len(BOUND.get(n, {})), bytes=int(sum((H[0] / r).stat().st_size for r in BOUND.get(n, {})))) for n, H in ((H[0].name, H) for H in HOLDERS)}
    preserved = {}
    for n in ('camera_consumer_v1.py', 'event_evidence_v2.py', 'scenarios.py', 'prep_a35.py'):   # the halted a35 crop-first modules: preserved unrun, not stage-bound
        p = CO.HERE / n; put(p, f'source/{p.resolve().relative_to(REPO)}'); preserved[n] = CO.sha(p)
    rnd = REPO / 'scripts/archive_ingestion/reproject_fix.py'; put(rnd, f'source/{rnd.relative_to(REPO)}')   # the renderer whose layouts pano_layouts derives (digest pinned by the recipe)
    sdr = B / 'a37_pano/pano_tranche2'; fm = CO.load_json(sdr / 'features_manifest.json')
    for p in sorted((sdr / 'features').glob('features_*.json')): put(p, f'outputs/pano_tranche2/features/{p.name}')   # the shard binding sidecars (small) are copied
    pano_shards = {p.name: dict(sha256=CO.sha(p), bytes=p.stat().st_size) for p in sorted((sdr / 'features').glob('features_*.npz'))}
    if {k: v['npz'] for k, v in fm['shards'].items()} != {k: v['sha256'] for k, v in pano_shards.items()}: sys.exit('refused: the pano feature shards differ from the run features manifest')
    for p in sorted((sdr / 'chunks').iterdir()): put(p, f'outputs/pano_tranche2/chunks/{p.name}')   # the bound alignment chunks (resume tree)
    put(sdr / 'attempts.jsonl', 'outputs/pano_tranche2/attempts.jsonl')
    external['pano_feature_shards'] = dict(root=str(sdr / 'features'), files=pano_shards, n=len(pano_shards), bytes=int(sum(v['bytes'] for v in pano_shards.values())), statement='the NPZ feature shards stay on the bulk disk, bound by digest (equal to features_manifest.json)')
    bound = {n: dict(generation=str(H[0]), source_manifest_sha256=H[1], files=dict(sorted(BOUND.get(n, {}).items())), n=len(BOUND.get(n, {})), bytes=int(sum((H[0] / r).stat().st_size for r in BOUND.get(n, {})))) for n, H in ((H[0].name, H) for H in HOLDERS)}
    an = CO.load_json(W / 'a38_pano_analysis.json'); tp = CO.load_json(W / 'a38_teacher_extraction_plan.json'); xr = CO.load_json(W / 'a38_pano_execution_record.json')
    man = dict(revision='a38', frozen=CO.now(), stages=stages, tests=tests, tests_scope='the focused records suite of the executed run (Codex a37 release): pre-pixel identity, run record and scope, registration and read-only reuse, analysis and teacher-plan reproduction, the both-criteria table recomputed from the recorded measures',
               external_dependencies=external, inherited_from_a1=dict(files=inherited, statement='a1 stage modules, byte-identical to generations/a1, included so the staged test suites import from this tree'),
               protected_read_incident=dict(path=str(W / 'protected_read_incident_20261028.json'), sha256=CO.sha(W / 'protected_read_incident_20261028.json')),
               network_requests_in_a38=0, gpu_in_a38=0, fitting_or_evaluation_in_a38=0, authorizations_registered_in_a38=[], allocations_registered_in_a38=[], pixel_reads_in_a38=int(fm['views']), exposure_registrations_in_a38=[xr['registration']['name']], promotion_in_a38='none', reviews_written_in_a38=0,
               pano_run=dict(record='outputs/pano_tranche2', execution_record='records/a38_pano_execution_record.json', identity_check_ok=xr['identity_check']['ok'], gate=xr['gate']['queue'], resources=dict(caps=xr['resources']['caps'], within_caps=xr['resources']['within_caps'], time=xr['gate']['time']),
                             registration=xr['registration']['name'], completed_reuse_read_only=CO.load_json(W / 'a38_reuse_evidence.json')['ok']),
               outcomes=dict(aligned_pairs=an['aligned_pairs']['outcomes'], settings_aligned_translation=an['aligned_pairs']['settings_aligned_translation'], by_providers=an['aligned_pairs']['by_providers'], failed_criteria=an['aligned_pairs']['failed_criteria']['counts'],
                             view_pair_states=an['view_pair_states']['all'], depth_criteria=an['depth_criteria']['criteria'], candidates=dict(rows=an['candidates']['rows'], pairs=an['candidates']['pairs'], settings=an['candidates']['settings'], eval_role_rows=an['candidates']['eval_role_rows']),
                             camera_query_qualified=an['camera_query_qualification']['qualified_by_this_run'], verified_campaigns=an['campaigns']['verified_independent_campaigns'], status='provisional, registration-derived; not scientific acceptance; the both-criteria table needs review before any principal-cohort admission'),
               teacher_plan=dict(items=tp['scope']['items']['views'], captures=tp['scope']['items']['captures'], would_reach_depth_check=tp['scope']['would_reach_depth_check'], state=tp['state']),
               a37_c1_correction='the a37 claim that the 3-D discrepancy is never smaller than the forward-depth error was false (different denominators); pooled-pose-depth-v1 is a distinct versioned criterion; both measures are reported (a38 analysis)',
               bound=dict(holders=bound, rule='byte-identical to the same path in a holder generation that keeps that file physically (checked against the holder and its manifest); verify with scripts/acquisition/verify_generation.py'), files=files, n_files=len(files))
    CO.save_json(tmp / 'source_manifest.json', man); os.replace(tmp, G)
    for p in G.rglob('*'): p.chmod(0o444 if p.is_file() else 0o555)
    print(G, len(files), 'files; manifest', CO.sha(G / 'source_manifest.json'))


if __name__ == '__main__': main()
