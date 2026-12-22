#!/usr/bin/env python3
"""Write the a23 plan-only G2-P base recipe for g2_parity_v3 (Codex a22 review A22-P1). It is the a22 recipe with:
  - the same provider_screen (authorization, caps, ledger path), byte-equal;
  - the same tiles, views, prior phases and G2-D pins.
Changed:
  - the development entry, rebuilt for the v3 code identity from the same units / parents / closure;
  - schema / revision / executor / statement.
The registered binding (authorization, ledger path, caps, registered state) is therefore UNCHANGED. This script checks that and registers nothing.
It also refuses unless:
  - the a22 recipe is its frozen a22 copy;
  - the entry passes check_entry;
  - the rule core holds read-only against the live history (0 new units).

  make_g2p_v3_recipe.py --out acquisition_recipe_a23_g2p.json"""
import argparse, copy, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'graph_pipeline/attention_lane'))
from acquisition import common as CO, exposure as EX, exposure_dev_v2 as XD2, g2_parity_v3 as GP3, screen_budget as SB

W = CO.WORK


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--out', required=True); a = ap.parse_args(); out = W / a.out
    if out.exists(): sys.exit(f'refused: {out} exists')
    src = W / 'acquisition_recipe_a22_g2p.json'
    if CO.sha(src) != CO.load_json(W / 'generations/a22/source_manifest.json')['files']['config/acquisition_recipe_a22_g2p.json']: sys.exit('refused: the a22 G2-P recipe differs from its frozen a22 copy')
    old = CO.load_json(src); r = copy.deepcopy(old); e0 = r['g2p'].pop('development_entry')
    r.update(schema='a23-g2p-recipe-v3', revision='a23', written=CO.now(), executor='acquisition/g2_parity_v3.py', supersedes=dict(path=str(src), sha256=CO.sha(src), changed=['development_entry (v3 code identity)', 'schema / revision / executor / statement']),
             statement='plan-only G2-P base for g2_parity_v3 (Codex a22 review A22-P1): the a22 recipe with identical scope, caps, authorization, ledger and tiles; the registered binding is reused unchanged (no new registration); fetch and compare need review and execution recipes differing only in the release fields')
    r['g2p']['development_entry'] = GP3.development_entry(r, e0['units'], e0['reuses'], e0['closure']); GP3.check_entry(r)
    if r['provider_screen'] != old['provider_screen'] or {k: v for k, v in r['g2p'].items() if k != 'development_entry'} != {k: v for k, v in old['g2p'].items() if k != 'development_entry'}: sys.exit('refused: the scope differs from the a22 recipe')
    f, af = SB.files(r)
    if not f.exists() or CO.load_json(f) != SB.binding(r) or SB.files(old) != (f, af): sys.exit('refused: the registered G2-P binding does not cover this recipe unchanged (a binding change would need its own review)')
    h = r['exposure_history']; H = EX.History(h['root'], h['anchors']); H.__enter__()
    try:
        H.load()
        if H.state() != h['expected']: sys.exit('refused: the exposure history is not at the pinned state')
        XD2.check(H, r['g2p']['development_entry'])
    finally: H.__exit__()
    CO.save_json(out, r); print(out, CO.sha(out), r['g2p']['development_entry']['name'], f.name)


if __name__ == '__main__': main()
