#!/usr/bin/env python3
"""Write the a22 plan-only G2-P base recipe for g2_parity_v2 (Codex a21 review). It is the reviewed a21 proposal with the same scope and caps:
  - the provider_screen (authorization, caps, ledger path) is copied byte-for-byte;
  - so are the tiles, views, prior phases and G2-D pins.
Two things change:
  - the development entry is rebuilt for the v2 code, from the same units / parents / closure (g2_parity_v2.development_entry);
  - schema / revision / statement.
Refuses unless:
  - the a21 proposal is its frozen a21 copy;
  - the new entry passes check_entry and validates;
  - the rule core is checked read-only against the live history (0 new units).
Nothing is registered.

  make_g2p_v2_recipe.py --out acquisition_recipe_a22_g2p.json"""
import argparse, copy, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'graph_pipeline/attention_lane'))
from acquisition import common as CO, exposure as EX, exposure_dev_v2 as XD2, g2_parity_v2 as GP2

W = CO.WORK


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--out', required=True); a = ap.parse_args(); out = W / a.out
    if out.exists(): sys.exit(f'refused: {out} exists')
    src = W / 'acquisition_recipe_a21_g2p.json'
    if CO.sha(src) != CO.load_json(W / 'generations/a21/source_manifest.json')['files']['config/acquisition_recipe_a21_g2p.json']: sys.exit('refused: the a21 G2-P proposal differs from its frozen a21 copy')
    old = CO.load_json(src); r = copy.deepcopy(old); e0 = r['g2p'].pop('development_entry')
    r.update(schema='a22-g2p-recipe-v2', revision='a22', written=CO.now(), executor='acquisition/g2_parity_v2.py', supersedes=dict(path=str(src), sha256=CO.sha(src), changed=['development_entry (v2 code identity)', 'schema / revision / statement']),
             statement='plan-only G2-P base for g2_parity_v2 (Codex a21 review): the a21 proposal with identical scope, caps, authorization and tiles. Only its authorization is registered, to make the no-network plan; fetch and compare need review and execution recipes differing only in the release fields')
    r['g2p']['development_entry'] = GP2.development_entry(r, e0['units'], e0['reuses'], e0['closure']); GP2.check_entry(r)
    if r['provider_screen'] != old['provider_screen'] or {k: v for k, v in r['g2p'].items() if k != 'development_entry'} != {k: v for k, v in old['g2p'].items() if k != 'development_entry'}: sys.exit('refused: the scope differs from the a21 proposal')
    h = r['exposure_history']; H = EX.History(h['root'], h['anchors']); H.__enter__()
    try:
        H.load()
        if H.state() != h['expected']: sys.exit('refused: the exposure history is not at the pinned state')
        XD2.check(H, r['g2p']['development_entry'])
    finally: H.__exit__()
    CO.save_json(out, r); print(out, CO.sha(out), r['g2p']['development_entry']['name'])


if __name__ == '__main__': main()
