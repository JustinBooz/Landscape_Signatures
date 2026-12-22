#!/usr/bin/env python3
"""Live workflow state before / after the a38 pano_tranche2 execution (Codex a37 release; derived from a33_state.py). Read-only: nothing is opened for writing except the output.
The state holds:
  - the exposure history and the allocation register (state, entries);
  - the authorization registry and the raw source-record count;
  - every closed ledger (P1, G2-D, G2-P, image pilot, G2-D2) by digest and events;
  - the bulk files under <BULK>/a37_pano (the preflight; the run adds <BULK>/a37_pano/pano_tranche2);
  - free space and the home workflow size.
`--compare BEFORE` adds the delta and refuses any movement except the released run: exactly one new exposure registration (the a37 preflight's
entry) and files under <BULK>/a37_pano/pano_tranche2.

  a38_state.py --out a38_before_state.json
  a38_state.py --out a38_after_state.json --compare a38_before_state.json"""
import argparse, shutil, subprocess, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'graph_pipeline/attention_lane'))
from acquisition import common as CO, exposure as EX, screen_budget as SB, dev_allocation_v2 as DA

W, B = CO.WORK, CO.BULK
LEDGERS = (('p1', 'acquisition_recipe_a3_screen.json', 'provider_screen'), ('g2d', 'acquisition_recipe_a21_g2_d_execution.json', 'provider_screen'), ('g2p', 'acquisition_recipe_a23_g2p.json', 'provider_screen'),
           ('image_pilot', 'acquisition_recipe_a6_pilot_fetch_execution.json', 'image_pilot'), ('g2d2', 'acquisition_recipe_a30_g2d2_execution.json', 'provider_screen'))


def state(schema):
    out = dict(schema=schema, at=CO.now()); e30 = CO.load_json(W / 'acquisition_recipe_a30_g2d2_execution.json'); h = e30['exposure_history']; H = EX.History(h['root'], h['anchors']); H.__enter__()
    try: H.load(); out['history'] = H.state(); out['history_entries'] = [e['name'] for e in H.entries()]
    finally: H.__exit__()
    a = e30['g2']['allocation']; st, s, ents = DA.peek(dict(a, expected=dict(events=0, head=EX.GENESIS))); out['allocation_register'] = dict(state=st, register=s, entries=[dict(name=x['name'], full_digest=DA.full_digest(x)) for x in ents])
    out['registry'] = sorted(p.name for p in SB.REGISTRY.iterdir()); out['raw_files'] = sum(1 for p in Path(e30['provider_screen']['raw_store_root']).rglob('*') if p.is_file())
    for k, rp, sec in LEDGERS:
        rr = CO.load_json(W / rp); rr = dict(rr, provider_screen=rr[sec])
        with SB.ledger_for(rr) as L: out[k] = dict(path=str(L.path), sha256=CO.sha(L.path), events=L.state()['events'])
    out['g2dx2_bulk'] = sorted(str(p.relative_to(B)) for p in B.glob('a37_pano/**/*') if p.is_file())
    out['free_external_gib'] = round(shutil.disk_usage(B).free / 2 ** 30, 1)
    out['home_workflow_gib'] = round(int(subprocess.run(['du', '-sb', str(W)], capture_output=True, text=True).stdout.split()[0]) / 2 ** 30, 3)
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--out', required=True); ap.add_argument('--compare'); a = ap.parse_args(); out = W / a.out
    if out.exists(): raise SystemExit(f'refused: {out} exists')
    s = state('a38-after-state-v1' if a.compare else 'a38-before-state-v1')
    if a.compare:
        b = CO.load_json(W / a.compare); same = [k for k in ('history', 'history_entries', 'allocation_register', 'registry', 'raw_files', *[x[0] for x in LEDGERS]) if s[k] == b[k]]
        s['delta'] = dict(unchanged=same, changed=sorted(set(('history', 'history_entries', 'allocation_register', 'registry', 'raw_files', *[x[0] for x in LEDGERS])) - set(same)), bulk_added=sorted(set(s['g2dx2_bulk']) - set(b['g2dx2_bulk'])))
        ent = CO.load_json(B / 'a37_pano/pano_preflight2/entry.json'); hist_ok = s['history_entries'] == b['history_entries'] + [ent['name']] and s['history']['events'] == b['history']['events'] + 1
        if set(s['delta']['changed']) - {'history', 'history_entries'} or not hist_ok or any(not p.startswith('a37_pano/pano_tranche2/') for p in s['delta']['bulk_added']): raise SystemExit(f'refused: the live state moved beyond the released run ({s["delta"]})')
    CO.save_json(out, s); print(out, CO.sha(out))


if __name__ == '__main__': main()
