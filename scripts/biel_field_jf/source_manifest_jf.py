#!/usr/bin/env python
"""Write a generation's source manifest: sha256 of every source file a run executes or reads as configuration (this package, arm A's package
and its read-only dependencies, the scripts, the recipe and its registered document, the shared gate). The launch preflight refuses any change.
Usage: source_manifest_jf.py --out <json>"""
import argparse, hashlib, json, sys
from pathlib import Path
sys.path.insert(0, '/home/jubooz/landscape_signatures/graph_pipeline/attention_lane')
from biel_field_jf import common as CM
ap = argparse.ArgumentParser(); ap.add_argument('--out', required=True); a = ap.parse_args(); R = CM.REPO; SCC = CM.SCC
files = sorted([str(p) for p in CM.HERE.glob('*.py')] + [str(p) for p in SCC.HERE.glob('*.py')] + [str(p) for p in SCC.R3_HERE.glob('*.py')] + [str(p) for p in SCC.BFC.HERE.glob('*.py')]
               + [str(p) for p in (R / 'scripts/biel_field_jf').glob('*') if p.suffix in ('.py', '.sh')] + [str(SCC.ENTRY_SCRIPT), str(R / 'config/biel_field_jf_recipe_20261021.json'),
               str(R / 'config/biel_field_sc_recipe_20261020.json'), str(R / 'v2/biel_joint_field_recipe_20261021.md'), str(R / 'scripts/one_off/_gated_run.sh')])
missing = [f for f in files if not Path(f).exists()]
if missing: sys.exit(f'source manifest refused: missing {missing}')
m = dict(generation='biel_field_jf_20261021', written=CM.now(), recipe=str(R / 'config/biel_field_jf_recipe_20261021.json'), files={f: hashlib.sha256(open(f, 'rb').read()).hexdigest() for f in files}, code_identity=CM.code_hashes())
CM.save_json(a.out, m); print(f"source manifest: {len(files)} files -> {a.out}")
