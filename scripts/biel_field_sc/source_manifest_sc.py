#!/usr/bin/env python
"""Write the generation's source manifest: sha256 of every source file a production run executes or reads as configuration (this package,
the read-only r3 and biel_field packages, the scripts, the recipe and its registered document). The launch preflight refuses any change.
Usage: source_manifest_sc.py --out <json>"""
import argparse, hashlib, json, sys
from pathlib import Path
sys.path.insert(0, '/home/jubooz/landscape_signatures/graph_pipeline/attention_lane')
from biel_field_sc import common as CM
ap = argparse.ArgumentParser(); ap.add_argument('--out', required=True); a = ap.parse_args(); R = CM.REPO
files = sorted([str(p) for p in CM.HERE.glob('*.py')] + [str(p) for p in CM.R3_HERE.glob('*.py')] + [str(p) for p in CM.BFC.HERE.glob('*.py')] + [str(p) for p in (R / 'scripts/biel_field_sc').glob('*') if p.suffix in ('.py', '.sh')]
               + [str(R / 'config/biel_field_sc_recipe_20261020.json'), str(R / 'v2/biel_field_shared_campaign_recipe_20261020.md'), str(R / 'scripts/one_off/_gated_run.sh')])
m = dict(generation='biel_field_sc_20261020', written=CM.now(), recipe=str(R / 'config/biel_field_sc_recipe_20261020.json'), files={f: hashlib.sha256(open(f, 'rb').read()).hexdigest() for f in files}, code_identity=CM.code_hashes())
CM.save_json(a.out, m); print(f"source manifest: {len(files)} files -> {a.out}")
