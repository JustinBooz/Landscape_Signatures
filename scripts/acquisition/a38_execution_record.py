#!/usr/bin/env python3
"""Execution record of the released a38 pano_tranche2 run (Codex a37 release; the a33_g2dx2_record.py pattern). Read-only; writes only its record.
Binds: the handoff, the release (review, request, base, preflight record, execution recipe), the pre-pixel identity check, the gate queue lines
and the /usr/bin/time receipt, the run's per-chunk resource receipts and attempts, the registration, the run outputs, the completed-reuse proof
and the before / after states.

  a38_execution_record.py --out a38_pano_execution_record.json"""
import argparse, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'graph_pipeline/attention_lane'))
from acquisition import common as CO, pano_tranche_v2 as PT

W, B = CO.WORK, CO.BULK; EXE = W / 'acquisition_recipe_a37_pano_execution.json'; SD = B / 'a37_pano' / PT.S_RUN.name; L = W / 'logs'; QUEUE = W.parent / 'logs/gated_queue.log'
pin = lambda p: dict(path=str(Path(p).resolve()), sha256=CO.sha(p))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--out', required=True); a = ap.parse_args(); out = W / a.out
    if out.exists(): raise SystemExit(f'refused: {out} exists')
    ex = CO.load_json(EXE); g = ex['pano']; rec = CO.load_json(SD / f'{PT.S_RUN.name}.json'); idc = CO.load_json(W / 'a38_identity_check.json'); reuse = CO.load_json(W / 'a38_reuse_evidence.json'); after = CO.load_json(W / 'a38_after_state.json')
    att = [json.loads(l) for l in (SD / 'attempts.jsonl').read_text().splitlines() if l.strip()]
    if not (idc['ok'] and reuse['ok'] and after['delta']['changed'] == ['history', 'history_entries'] and idc['at'] < att[0]['at']): raise SystemExit('refused: identity / reuse / state evidence is not in order')
    tm = {}
    for line in (L / 'a38_pano_tranche2_time.txt').read_text().splitlines():
        k, _, v = line.strip().partition(': ')
        if k in ('Elapsed (wall clock) time (h:mm:ss or m:ss)', 'User time (seconds)', 'System time (seconds)', 'Percent of CPU this job got', 'Maximum resident set size (kbytes)', 'Exit status'): tm[k] = v
    res = CO.load_json(SD / 'results.json')
    r = dict(schema='a38-pano-execution-record-v1', at=CO.now(), handoff=pin(W / 'handoff_ack_a38.json'),
             release=dict(review=pin(W / 'reviews/a37/review.md'), request=pin(W / 'reviews/a37/request_a38.txt'), base=g['reviewed_base'], preflight_record=g['preflight_record'], execution_recipe=pin(EXE), source_generation=idc['generation']),
             identity_check=dict(**pin(W / 'a38_identity_check.json'), ok=idc['ok'], at=idc['at'], before_first_attempt=idc['at'] < att[0]['at']),
             gate=dict(queue=[l for l in QUEUE.read_text().splitlines() if l.startswith('[a37-pano-tranche2 ')], started=(L / 'a38_pano_tranche2_started.txt').read_text().splitlines(), finished=(L / 'a38_pano_tranche2_finished.txt').read_text().splitlines(), time=tm, need_gib=int(g['resources']['ram_gate_gib']), cpu_only=True),
             resources=dict(caps=g['resources']['caps'], usage=res['usage'], attempts=att, within_caps=all(u['cpu_seconds'] <= g['resources']['caps']['cpu_seconds'] and u['wall_seconds'] <= g['resources']['caps']['wall_seconds'] and u['storage_bytes'] <= g['resources']['caps']['storage_bytes'] for u in [res['usage']['production'], *res['usage']['alignment_chunks']])),
             registration=dict(**pin(SD / 'exposure.json'), name=CO.load_json(SD / 'exposure.json')['name'], how=CO.load_json(SD / 'exposure.json').get('registration')),
             run_record=dict(**pin(SD / f'{PT.S_RUN.name}.json'), outputs=rec['receipt']['outputs']), outcome=dict(outcomes=res['outcomes'], established_view_pairs=res['established_view_pairs'], usable_pairs=res['usable_pairs'], statement='provisional engineering states; see a38_pano_analysis.json'),
             completed_reuse=pin(W / 'a38_reuse_evidence.json'), states=dict(before=pin(W / 'a38_before_state.json'), after=pin(W / 'a38_after_state.json'), delta=after['delta']))
    CO.save_json(out, r); print(out, CO.sha(out))


if __name__ == '__main__': main()
