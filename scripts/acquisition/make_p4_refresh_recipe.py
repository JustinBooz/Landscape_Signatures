#!/usr/bin/env python3
"""Write the a15 P4 exact-id metadata BASE recipe (p4_refresh stage 'plan', provider_screen.network false: no request, no reservation).

The authorization / ledger / caps / request configuration are copied verbatim from the executed a5 refresh recipe: the same ONE ledger binding,
no new budget. The scope is the frozen a14 P4 lists, pinned by their digests; the order seed is the a14 one; nothing is retyped.

  make_p4_refresh_recipe.py --out acquisition_recipe_a15_p4_refresh.json"""
import argparse, copy, sys
from pathlib import Path
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'graph_pipeline/attention_lane'))
from acquisition import common as CO, p4_refresh as PR

W, B = CO.WORK, CO.BULK
A14 = (W / 'generations/a14', '303d2bdc9596c264552c54a3ff6211e785f4c0ed3f67b5696bb81c6fb86b07cf')


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--out', required=True); a = ap.parse_args(); out = Path(a.out) if Path(a.out).is_absolute() else W / a.out
    if out.exists(): sys.exit(f'refused: {out} exists')
    r5 = CO.load_json(W / 'acquisition_recipe_a5_refresh_execution.json'); r14 = CO.load_json(A14[0] / 'config/acquisition_recipe_a14_prep.json')
    prep = dict(generation=str(A14[0]), manifest_sha256=A14[1], frozen_record='outputs/prep_a14/prep_a14.json', record=str(B / 'a14/prep_a14/prep_a14.json'), stage='prep_a14')
    paths, _ = PR.accepted_record(prep, 'prep_a14'); A = pd.read_parquet(paths['p4_scope']); C = pd.read_parquet(paths['p4_cohort'])
    ps = copy.deepcopy(r5['provider_screen']); ps['network'] = False
    r = dict(schema='a15-p4-refresh-recipe-v1', revision='a15', written=CO.now(), review=dict(path=str(W / 'reviews/a14/review.md'), sha256=CO.sha(W / 'reviews/a14/review.md')),
             m6=dict(consume=dict(captures=r14['m6']['consume']['captures'], views=r14['m6']['consume']['views'])), provider_screen=ps,
             p4_refresh=dict(stage='plan', prep=prep, expected=dict(scope_a=int(len(A)), cohort=int(len(C)), cohort_groups=int(C.group.nunique()), scope_a_digest=CO.digest(sorted(A.capture)), cohort_digest=CO.digest(sorted(C.capture))),
                             seed=r14['prep']['p4']['seed'], key_prefix='a15p4_pano_', position_tolerance_m=15.0,
                             statement='plan only (no request, no reservation); a run needs Codex release and an execution recipe differing only in p4_refresh.stage / reviewed_base / preflight_record and provider_screen.network'))
    CO.save_json(out, r); print(out, CO.sha(out))


if __name__ == '__main__': main()
