#!/usr/bin/env python3
"""Write the a14 prep recipe (Codex a13 review; CPU repairs only).

The recipe binds:
  * accepted input records: a1 settings plan, a3 provider screen, a12 executed native_te, a13 prep (P1 provenance / P5 carried by reference);
  * the m6 consumer files, d3 and the images ledger;
  * the CURRENT exposure-history state (8 events);
  * the qualification pins: frozen a12 results / tilt outcomes, frozen a10 T1 membership.
It also sets the registered allocation closure (final component + 15 m), the radii of the descriptive feasibility sweep (incl. the d3 setting radius
r_set_m), and the a13 planning parameters, read from the a13 frozen recipe and never retyped. The T1b reservation cap (`--t1b-max-reserved`) is
the one new number.

  make_prep_a14_recipe.py --out acquisition_recipe_a14_prep.json --t1b-max-reserved N"""
import argparse, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'graph_pipeline/attention_lane'))
from acquisition import common as CO, exposure as EX

W, B = CO.WORK, CO.BULK; REPO = CO.SOURCE_ROOT
GEN = dict(a1=(W / 'generations/a1', '3909eb8469dd730febc82817651bc2c40a9413f8720c1964222c20bff6d02f8d'), a3=(W / 'generations/a3', '027050dda8fdf142d7dba1fe5fdf6dd67c32395664e82d20e588a14d86c85ce3'),
           a10=(W / 'generations/a10', '157c871b56fa7d3b9b4e405703f392fb947aabeefd2ef73647de4df2a82bd416'), a12=(W / 'generations/a12', 'e2f483a447aa176fa8ef7cf9ae7c8cf7875800de92ce69907f2f950dac8cbd5d'),
           a13=(W / 'generations/a13', '34adb09497dcf8ea9fa6f1fcad5cfc7f9926bd9f10a0ba8175124bf2847bf002'))
D3 = (REPO / 'v2_data/predictive_landscape_data_20261026/generations/d3', '5b52112ff3e8cd6b6f138dccd30405ee58d2d5847aa098789f9a09ebd0696953')


def pin(gen, stage, rec, rel):
    g, h = GEN[gen]; man = CO.load_json(g / 'source_manifest.json')['files']
    if CO.sha(g / 'source_manifest.json') != h or man.get(rel) != CO.sha(rec): sys.exit(f'refused: {rec} is not the record frozen in {gen} ({rel})')
    return dict(generation=str(g), manifest_sha256=h, frozen_record=rel, record=str(rec), stage=stage)


def gpin(gen, rel):
    g, h = GEN[gen]; man = CO.load_json(g / 'source_manifest.json')['files']
    if CO.sha(g / 'source_manifest.json') != h or rel not in man: sys.exit(f'refused: {rel} is not frozen in {gen}')
    return dict(generation=str(g), manifest_sha256=h, rel=rel)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--out', required=True); ap.add_argument('--t1b-max-reserved', type=int, required=True); a = ap.parse_args(); out = Path(a.out) if Path(a.out).is_absolute() else W / a.out
    if out.exists(): sys.exit(f'refused: {out} exists')
    g13, h13 = GEN['a13']; r13 = CO.load_json(g13 / 'config/acquisition_recipe_a13_prep.json')
    if CO.load_json(g13 / 'source_manifest.json')['files']['config/acquisition_recipe_a13_prep.json'] != CO.sha(g13 / 'config/acquisition_recipe_a13_prep.json'): sys.exit('refused: the a13 frozen recipe differs from its manifest')
    h = r13['exposure_history']; H = EX.History(h['root'], h['anchors']); H.__enter__()
    try: H.load(); st = H.state()
    finally: H.__exit__()
    d3 = CO.load_json(D3[0] / 'config/data_recipe_d3.json'); p13 = r13['prep']
    t1b = {k: v for k, v in p13['t1b'].items() if k not in ('block_m', 'max_captures')}; t1b.update(max_reserved_captures=int(a.t1b_max_reserved))
    r = dict(schema='a14-prep-recipe-v1', revision='a14', written=CO.now(), review=dict(path=str(W / 'reviews/a13/review.md'), sha256=CO.sha(W / 'reviews/a13/review.md')), m6=r13['m6'], d3=r13['d3'],
             exposure_history=dict(root=h['root'], anchors=h['anchors'], expected=st),
             prep=dict(inputs=dict(settings_plan=p13['inputs']['settings_plan'], provider_screen=p13['inputs']['provider_screen'], native_te=p13['inputs']['native_te'],
                                   prep_a13=pin('a13', 'prep_a13', B / 'a13/prep_a13/prep_a13.json', 'outputs/prep_a13/prep_a13.json')),
                       files=dict(images_ledger=p13['files']['images_ledger']),
                       qualification=dict(results=gpin('a12', 'outputs/native_te/results.json'), tilt=gpin('a12', 'outputs/native_te/tilt.parquet'), membership=gpin('a10', 'outputs/gap_plan/t1_membership.parquet')),
                       level_limit_deg=p13['level_limit_deg'], exposure_link_radius_m=p13['exposure_link_radius_m'], closure_link_m=p13['exposure_link_radius_m'], feasibility_links_m=[15.0, 10.0, 7.5, float(d3['cohorts']['r_set_m']), 3.0, 2.0, 0.0],
                       t1b=t1b, p3=p13['p3'], p4={k: v for k, v in p13['p4'].items() if k != 'group_link_m'},
                       carried_from_a13=dict(recipe_sha256=CO.sha(g13 / 'config/acquisition_recipe_a13_prep.json'), parameters='t1b (less block_m / max_captures), p3, p4 (less group_link_m), level limit, exposure link radius'),
                       statement='CPU repairs from existing records only (Codex a13 review): no pixel, no network, no GPU / teacher, no exposure, no promotion'))
    CO.save_json(out, r); print(out, CO.sha(out))


if __name__ == '__main__': main()
