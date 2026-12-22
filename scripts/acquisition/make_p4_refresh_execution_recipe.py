#!/usr/bin/env python3
"""Write the P4 EXECUTION recipe from the reviewed plan-only base (only after Codex releases P4 requests): p4_refresh.stage 'run',
provider_screen.network true, the reviewed-base pin and the pin of the plan record. Refuses unless the written recipe differs from the base in exactly
those fields and the plan record was made under that base.

  make_p4_refresh_execution_recipe.py --base acquisition_recipe_a15_p4_refresh.json --plan-record <out>/p4_plan/p4_plan.json --out acquisition_recipe_a15_p4_refresh_execution.json"""
import argparse, copy, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'graph_pipeline/attention_lane'))
from acquisition import common as CO, p4_refresh as PR


def make(base_path, plan_path, out_path):
    base_path, plan_path, out_path = Path(base_path), Path(plan_path), Path(out_path)
    if out_path.exists(): raise SystemExit(f'refused: {out_path} exists')
    base = CO.load_json(base_path)
    if base['p4_refresh'].get('stage') != 'plan' or base['provider_screen'].get('network') is not False: raise SystemExit('refused: the base is not the plan-only recipe')
    pl = CO.load_json(plan_path)
    if pl['recipe_sha256'] != CO.sha(base_path) or pl['receipt']['stage'] != PR.S_PLAN_NAME: raise SystemExit('refused: the plan record was not made under this base')
    r = copy.deepcopy(base); r['p4_refresh'].update(stage='run', reviewed_base=dict(path=str(base_path), sha256=CO.sha(base_path)), preflight_record=dict(path=str(plan_path), sha256=CO.sha(plan_path))); r['provider_screen']['network'] = True
    a, b = copy.deepcopy(base), copy.deepcopy(r)
    for sec, k in PR.EXECUTION_FIELDS: a[sec].pop(k, None); b[sec].pop(k, None)
    if a != b: raise SystemExit('refused: the execution recipe differs from the base beyond the release fields')
    CO.save_json(out_path, r); return CO.sha(out_path)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--base', required=True); ap.add_argument('--plan-record', required=True); ap.add_argument('--out', required=True); a = ap.parse_args()
    W = CO.WORK; print(make(W / a.base, a.plan_record, W / a.out))


if __name__ == '__main__': main()
