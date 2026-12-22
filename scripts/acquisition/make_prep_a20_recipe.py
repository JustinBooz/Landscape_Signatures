#!/usr/bin/env python3
"""Write the a20 prep recipe (Codex a19 review; CPU verification + re-planning after the bounded repairs).

Binds:
  * the prep_a19 record frozen in generations/a19 (its G2 plan, G2-D keys, G2-V order and max keys, the a19 development entry);
  * the G2-D base recipe and its a19 frozen copy (byte identity required);
  * d3 and the exposure history (state pinned now);
  * the yield evidence and confidence, copied from the frozen a19 recipe (never retyped).

  make_prep_a20_recipe.py --out acquisition_recipe_a20_prep.json"""
import argparse, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'graph_pipeline/attention_lane'))
from acquisition import common as CO, exposure as EX

W, B = CO.WORK, CO.BULK; G19 = W / 'generations/a19'


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--out', required=True); a = ap.parse_args(); out = Path(a.out) if Path(a.out).is_absolute() else W / a.out
    if out.exists(): sys.exit(f'refused: {out} exists')
    man = CO.load_json(G19 / 'source_manifest.json')['files']; msha = CO.sha(G19 / 'source_manifest.json')
    r19 = CO.load_json(G19 / 'config/acquisition_recipe_a19_prep.json')
    if CO.sha(G19 / 'config/acquisition_recipe_a19_prep.json') != man['config/acquisition_recipe_a19_prep.json']: sys.exit('refused: the a19 recipe is not its frozen copy')
    rec = B / 'a19/prep_a19/prep_a19.json'
    if CO.sha(rec) != man['outputs/prep_a19/prep_a19.json']: sys.exit('refused: the prep_a19 record is not the frozen copy')
    h = r19['exposure_history']; H = EX.History(h['root'], h['anchors']); H.__enter__()
    try: H.load(); st = H.state()
    finally: H.__exit__()
    r = dict(schema='a20-prep-recipe-v1', revision='a20', written=CO.now(), review=dict(path=str(W / 'reviews/a19/review.md'), sha256=CO.sha(W / 'reviews/a19/review.md')), d3=r19['d3'], exposure_history=dict(root=h['root'], anchors=h['anchors'], expected=st),
             prep20=dict(prep_a19=dict(generation=str(G19), manifest_sha256=msha, frozen_record='outputs/prep_a19/prep_a19.json', record=str(rec), stage='prep_a19'),
                         g2d_recipe=dict(path=str(W / 'acquisition_recipe_a19_g2_d.json'), generation=str(G19), manifest_sha256=msha, frozen_rel='config/acquisition_recipe_a19_g2_d.json'),
                         confidence=r19['prep19']['g2']['confidence'], yield_evidence={k: r19['prep19']['g2']['yield_evidence'][k] for k in ('t1', 't1b')}),
             statement='CPU verification / re-planning only (Codex a19 review): no pixel, no request, no GPU / teacher, no exposure or authorization registration')
    CO.save_json(out, r); print(out, CO.sha(out))


if __name__ == '__main__': main()
