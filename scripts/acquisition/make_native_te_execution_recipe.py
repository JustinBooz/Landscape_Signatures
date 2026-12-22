#!/usr/bin/env python3
"""Write the native_te EXECUTION recipe from the reviewed base (only after Codex releases T1 pixels): stage 'run', pixels_released true, the reviewed-base
pin and the pin of the passed preflight record. Refuses unless the written recipe differs from the base in exactly those fields, the preflight record
was made under that base and passed.

  make_native_te_execution_recipe.py --base acquisition_recipe_a11_native_te.json --preflight-record <out>/native_te_preflight/native_te_preflight.json --out acquisition_recipe_a11_native_te_execution.json"""
import argparse, copy, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'graph_pipeline/attention_lane'))
from acquisition import common as CO, native_te as NT


def make(base_path, preflight_path, out_path):
    base_path, preflight_path, out_path = Path(base_path), Path(preflight_path), Path(out_path)
    if out_path.exists(): raise SystemExit(f'refused: {out_path} exists')
    base = CO.load_json(base_path)
    if base['native_te'].get('stage') != 'preflight' or base['native_te'].get('pixels_released') is not False: raise SystemExit('refused: the base is not the unreleased preflight recipe')
    pre = CO.load_json(preflight_path)
    if pre['recipe_sha256'] != CO.sha(base_path) or not pre['preflight']['passed']: raise SystemExit('refused: the preflight record was not made under this base or did not pass')
    r = copy.deepcopy(base); r['native_te'].update(stage='run', pixels_released=True, reviewed_base=dict(path=str(base_path), sha256=CO.sha(base_path)), preflight_record=dict(path=str(preflight_path), sha256=CO.sha(preflight_path)))
    if NT.recipe_core(r) != NT.recipe_core(base) or set(r['native_te']) - set(base['native_te']) != {'reviewed_base', 'preflight_record'}: raise SystemExit('refused: the execution recipe differs from the base beyond the release fields')
    CO.save_json(out_path, r); return CO.sha(out_path)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--base', required=True); ap.add_argument('--preflight-record', required=True); ap.add_argument('--out', required=True); a = ap.parse_args()
    W = CO.WORK; print(make(W / a.base, a.preflight_record, W / a.out))


if __name__ == '__main__': main()
