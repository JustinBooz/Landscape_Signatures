#!/usr/bin/env python3
"""The authenticated execution record of the released a33 G2-DX2 run (Codex a32 review). Read-only over the run; writes one JSON record.

It binds:
  - release: the reviewed base / preflight pins, the checked execution recipe and its four-field diff, the acknowledgement;
  - gate / admission: the central RAM gate log lines, CPU / RAM admission, /usr/bin/time resources;
  - registration: the exposure entry (equal to the a32 preflight entry), the history after it, the order (registered before the first pixel:
    the attempt log, the run log and the history event times);
  - evidence identities: every registered output, the feature-store tree, the match-cache tree, the attempt log;
  - the DEVELOPMENT outcome: the fresh-panel TE / TA decisions, yields, frozen secondary strata and the pooled diagnostic, kept apart;
  - the completed-reuse proof (a33_reuse_evidence.json) and the before / after states.
No qualification, campaign, protected-support or experiment claim follows.

  a33_g2dx2_record.py --out a33_g2dx2_execution_record.json"""
import argparse, json, re, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'graph_pipeline/attention_lane'))
from acquisition import common as CO, exposure as EX, g2_dev3 as M3

W, B = CO.WORK, CO.BULK; EXE = W / 'acquisition_recipe_a33_g2dx2_execution.json'; BASE = W / 'acquisition_recipe_a31_g2dx2.json'; PRE = B / 'a32_g2dx2/g2dx2_preflight'; SD = B / 'a33_g2dx2' / M3.S_RUN.name; L = W / 'logs'


def pin(p): return dict(path=str(p), sha256=CO.sha(p))


def timing(f):
    t = Path(f).read_text(); g = lambda k: (re.search(rf'{k}: (.+)', t) or [None, None])[1]
    return dict(elapsed=g('Elapsed \\(wall clock\\) time \\(h:mm:ss or m:ss\\)'), user_s=float(g('User time \\(seconds\\)')), system_s=float(g('System time \\(seconds\\)')), cpu_percent=g('Percent of CPU this job got'), max_rss_kib=int(g('Maximum resident set size \\(kbytes\\)')), exit_status=int(g('Exit status')))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--out', required=True); a = ap.parse_args(); out = W / a.out
    if out.exists(): raise SystemExit(f'refused: {out} exists')
    rec = CO.load_json(SD / f'{M3.S_RUN.name}.json'); rc = rec['receipt']; x = CO.load_json(EXE)
    if rc['stage'] != M3.S_RUN.name or rc['code'] != CO.code_hashes(M3.CODE) or rc['recipe_sha256'] != CO.sha(EXE) or set(rc['outputs']) != set(M3.RUN_OUTPUTS): raise SystemExit('refused: the run record is not the g2_dev3 run under the execution recipe')
    for k, e in rc['outputs'].items():
        if CO.sha(SD / e['path']) != e['sha256']: raise SystemExit(f'refused: output {k} differs from its receipt')
    if CO.sha(BASE) != '6211b3b081ef6aa94b3d4fa215a596b689c3d08d56cf2e7c42fa92e2d872ae51' or CO.sha(PRE / 'g2dx2_preflight.json') != '978719369d658cb7f409738d5869f23b6a6f76956c2810185af27f9d8678b5e9': raise SystemExit('refused: the reviewed pins moved')
    if x['g2dx2']['reviewed_base']['sha256'] != CO.sha(BASE) or x['g2dx2']['preflight_record']['sha256'] != CO.sha(PRE / 'g2dx2_preflight.json'): raise SystemExit('refused: the execution recipe names other pins')
    entry, xo = CO.load_json(PRE / 'entry.json'), CO.load_json(SD / 'exposure.json')
    if {k: xo[k] for k in entry} != entry or xo['registration'] != 'registered': raise SystemExit('refused: the registered entry is not the preflighted one')
    h = x['exposure_history']; H = EX.History(h['root'], h['anchors']); H.__enter__()
    try:
        H.load(); later = H.events[int(h['expected']['events']):]
        if not H.has_prefix(h['expected']) or len(later) != 1 or EX.entry_digest(later[0]['entry']) != EX.entry_digest(entry): raise SystemExit('refused: the history moved beyond the one released registration')
        hist = dict(before=h['expected'], after=H.state(), event=dict(seq=later[0]['seq'], name=later[0]['name'], at=later[0]['at'], entry_sha256=later[0]['entry_sha256']))
    finally: H.__exit__()
    A = M3.attempt_log(SD, entry); runlog = (L / 'a33_g2dx2_run.log').read_text().splitlines(); gq = [l for l in (W.parent / 'logs/gated_queue.log').read_text().splitlines() if l.startswith('[a33-g2dx2 ')]
    first_pixel = next(l for l in runlog if 'features:' in l); reg_line = next(l for l in runlog if 'fresh development entry registered' in l)
    res, dg, fm, mm = (CO.load_json(SD / f) for f in ('results.json', 'diagnostics.json', 'features_manifest.json', 'matches_manifest.json')); ru = CO.load_json(W / 'a33_reuse_evidence.json')
    if not ru['ok'] or ru['run_record']['sha256'] != CO.sha(SD / f'{M3.S_RUN.name}.json'): raise SystemExit('refused: the completed-reuse proof is missing or names another record')
    te, ta = res['te'], res['ta']
    outcome = dict(role='development only (development-fresh-v1): no face is qualified; not held-out validation; not a verified independent campaign; no protected support; no experiment authorization',
                   fresh_panel=dict(views=res['views'], verified=res['verified'], refused=res['refused'], estimator_ok_views={f: sum(a for a, b in v) for f, v in res['group_yields']['faces'].items()}, pairs=res['pairs'], admitted_pairs=res['admitted_pairs'], observations=res['observations'],
                                    te=dict(rule=te['rule'], selected=te['selected'], best=te['best'], margin_deg=te['margin_deg'], reason=te['reason'], worst_face_by_reading={k: v['worst_face'] for k, v in te['readings'].items()}, a19_statistic_reported=te['a19_statistic']),
                                    ta=dict(rule=ta['rule'], selected=ta['selected'], best=ta['best'], margin_deg=ta['margin_deg'], reason=ta['reason'], worst_face_by_reading=ta['worst_face_median_abs_deg'], a19_statistic_reported=ta['a19_statistic']),
                                    ta_yield_by_face={f: dict(observations=sum(a for a, b in v), capture_pairs=sum(b for a, b in v), groups=len(v)) for f, v in res['group_yields']['ta'].items()}),
                   secondary_strata=dg['strata'], pooled_diagnostic=dg['pooled'], thresholds=dict(te=x['g2dx2']['te_selection'], ta=x['g2dx2']['ta_selection']))
    record = dict(schema='a33-g2dx2-execution-record-v1', at=CO.now(), handoff=pin(W / 'handoff_ack_a33.json'),
                  release=dict(review=pin(W / 'reviews/a32/review.md'), request=pin(W / 'reviews/a32/request_a33.txt'), base=pin(BASE), preflight_record=pin(PRE / 'g2dx2_preflight.json'), execution_recipe=pin(EXE), recipe_diff=pin(W / 'a33_g2dx2_recipe_diff.json'), executor='g2_dev3 (make_g2_dev_parity_execution_recipe.py --executor g2dx3)'),
                  gate=dict(queue=gq, started=(L / 'a33_g2dx2_started.txt').read_text().splitlines(), finished=(L / 'a33_g2dx2_finished.txt').read_text().splitlines(), time=timing(L / 'a33_g2dx2_time.txt'), need_gib=8, cpu_only=True, workers=dict(producer=x['g2dx2']['workers'], matcher=x['g2dx2']['match_workers'])),
                  resources=dict(usage=res['usage'], caps=res['caps'], attempts=A, run_dir_bytes=int(sum(p.stat().st_size for p in SD.rglob('*') if p.is_file()))),
                  registration=dict(entry=dict(name=entry['name'], test_identity=entry['test_identity'], rule=entry['rule'], captures=len(entry['captures']), units=len(entry['units']), new_pixel_reads=entry['new_pixel_reads'], allocation=entry['allocation']['name']), history=hist,
                                    order=dict(registered=reg_line, first_feature_production_reported=first_pixel, rule='XF.register runs under the history lock before the producer is called (g2_dev3.execute)')),
                  evidence=dict(run_record=pin(SD / f'{M3.S_RUN.name}.json'), outputs={k: e['sha256'] for k, e in rc['outputs'].items()}, features=dict(manifest_sha256=CO.sha(SD / 'features_manifest.json'), tree=fm['tree'], shards=fm['shards'], binding_sha256=fm['binding']['sha256'], produced=fm['produced'], reused=fm['reused'], audit=fm['audit']),
                                matches=dict(manifest_sha256=CO.sha(SD / 'matches_manifest.json'), tree=mm['tree'], chunks=mm['chunks']), attempts=pin(SD / M3.ATTEMPTS), inputs_digest=CO.digest(rc['inputs'])),
                  outcome=outcome, completed_reuse=pin(W / 'a33_reuse_evidence.json'), states=dict(before=pin(W / 'a33_before_state.json'), after=pin(W / 'a33_after_state.json')))
    CO.save_json(out, record); print(out, CO.sha(out))


if __name__ == '__main__': main()
