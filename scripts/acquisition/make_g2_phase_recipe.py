#!/usr/bin/env python3
"""Write the plan-only base recipe of one G2 metadata phase (a19; Codex a18 review A18-P1). Network false; nothing is registered or requested.

  make_g2_phase_recipe.py --phase G2-D --prep <BULK>/a19/prep_a19/prep_a19.json --out acquisition_recipe_a19_g2_d.json

The recipe binds:
  * the exact key table of the phase (the prep_a19 stage record by digest; the output digest is checked against its receipt);
  * a NEW authorization (tranche G2, this phase) with its own ledger path and the caps prep_a19 computed for the phase;
  * the closed a1 authorization as prior phase P1, pinned at its FINAL ledger state;
  * the accepted request configuration of the a17 P4 run (timeouts, retry, envelope, streetlevel pins, resources, raw store), unchanged.
G2-V is written only after G2-DX (its prefix comes from the predeclared rule), so this maker accepts G2-D only."""
import argparse, copy, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'graph_pipeline/attention_lane'))
import pandas as pd
from acquisition import common as CO, screen_budget as SB

W = CO.WORK
PHASE = {'G2-D': dict(output='g2d_keys', key_prefix='g2d_pano_', plan='G2_D')}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--phase', required=True, choices=sorted(PHASE)); ap.add_argument('--prep', required=True); ap.add_argument('--out', required=True); a = ap.parse_args()
    out = Path(a.out) if Path(a.out).is_absolute() else W / a.out
    if out.exists(): sys.exit(f'refused: {out} exists')
    ph = PHASE[a.phase]; rp = Path(a.prep); rec = CO.load_json(rp)['receipt']; plan = CO.load_json(rp.parent / rec['outputs']['g2_plan']['path']); kp = rp.parent / rec['outputs'][ph['output']]['path']
    if CO.sha(kp) != rec['outputs'][ph['output']]['sha256']: sys.exit('refused: the key table differs from its receipt')
    K = pd.read_parquet(kp).sort_values('order'); keys = (ph['key_prefix'] + K.provider_id.astype(str)).tolist(); spec = plan['phases'][ph['plan']]
    p1r = W / 'acquisition_recipe_a17_p4_refresh_execution.json'; p1 = CO.load_json(p1r)
    with SB.ledger_for(p1) as L: fin = L.state()
    if fin != dict(events=plan['old_ledger']['final']['ledger']['events'], head=plan['old_ledger']['final']['ledger']['head']): sys.exit('refused: the a1 ledger is not at the final state prep_a19 recorded')
    ps = copy.deepcopy(p1['provider_screen'])
    ps.update(authorization=dict(id=spec['authorization']['id'], tranche='G2', phase=a.phase, handoff_sha256=ps['authorization']['handoff_sha256'], basis=dict(review=str(W / 'reviews/a18/review.md'), review_sha256=CO.sha(W / 'reviews/a18/review.md')),
                                 scope=f'G2 {a.phase}: exact-id Google photometa refresh of {len(K)} exact panorama ids (prep_a19 {ph["output"]}); metadata only; zero image requests; one first attempt per key, retries only from the slack, <= 2 per key'),
              ledger=dict(path=spec['ledger'], registered_state=dict(events=0, head='0' * 64)), caps=spec['caps'], network=False)
    ps = {k: ps[k] for k in ('authorization', 'ledger', 'network', 'caps', 'timeouts', 'retry', 'raw_store_root', 'envelope_m', 'google_per_setting', 'resources', 'streetlevel_pins')}   # only what the G2 request path reads
    r = dict(schema='a19-g2-phase-recipe-v1', revision='a19', written=CO.now(), m6=p1['m6'],
             provider_screen=ps,
             g2=dict(phase=a.phase, stage='plan', keys=dict(record=str(rp), record_sha256=CO.sha(rp), output=ph['output']), expected=dict(keys=len(K), digest=CO.digest(keys)), key_prefix=ph['key_prefix'], position_tolerance_m=15.0,
                     prior_phases=[dict(name='P1 a1 authorization (closed)', recipe=dict(path=str(p1r), sha256=CO.sha(p1r)), final_state=fin)]),
             statement='plan-only base for review: no binding is registered and no request is sent by this recipe; a run needs review, an explicit binding registration and an execution recipe differing only in g2.stage / reviewed_base / preflight_record and provider_screen.network')
    CO.save_json(out, r); print(out, CO.sha(out), len(K), 'keys')


if __name__ == '__main__': main()
