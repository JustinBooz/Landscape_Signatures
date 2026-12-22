#!/usr/bin/env python3
"""Write the T1b front EXECUTION recipe from the reviewed base (only after Codex releases T1b pixels): stage 'run', pixels_released true, the reviewed-base
pin and the pin of the passed preflight record. Refuses unless the written recipe differs from the base in exactly those fields, the preflight record
was made under that base and passed.

  make_t1b_front_execution_recipe.py --base acquisition_recipe_a15_t1b_front.json --preflight-record <out>/t1b_front_preflight/t1b_front_preflight.json --out acquisition_recipe_a15_t1b_front_execution.json"""
import argparse, copy, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'graph_pipeline/attention_lane'))
from acquisition import common as CO, t1b_front as TB


def make(base_path, preflight_path, out_path):
    base_path, preflight_path, out_path = Path(base_path), Path(preflight_path), Path(out_path)
    if out_path.exists(): raise SystemExit(f'refused: {out_path} exists')
    base = CO.load_json(base_path)
    if base['t1b_front'].get('stage') != 'preflight' or base['t1b_front'].get('pixels_released') is not False: raise SystemExit('refused: the base is not the unreleased preflight recipe')
    pre = CO.load_json(preflight_path)
    if pre['recipe_sha256'] != CO.sha(base_path) or not pre['preflight']['passed']: raise SystemExit('refused: the preflight record was not made under this base or did not pass')
    r = copy.deepcopy(base); r['t1b_front'].update(stage='run', pixels_released=True, reviewed_base=dict(path=str(base_path), sha256=CO.sha(base_path)), preflight_record=dict(path=str(preflight_path), sha256=CO.sha(preflight_path)))
    if TB.recipe_core(r) != TB.recipe_core(base) or set(r['t1b_front']) - set(base['t1b_front']) != {'reviewed_base', 'preflight_record'}: raise SystemExit('refused: the execution recipe differs from the base beyond the release fields')
    CO.save_json(out_path, r); return CO.sha(out_path)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--base', required=True); ap.add_argument('--preflight-record', required=True); ap.add_argument('--out', required=True); a = ap.parse_args()
    W = CO.WORK; print(make(W / a.base, a.preflight_record, W / a.out))


if __name__ == '__main__': main()
