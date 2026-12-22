#!/usr/bin/env python3
"""Explicit one-time initialization of the a1 exposure history from a recipe that pins the genesis state and declares the authenticated imports
(acquisition/exposure.py; A1-C2 follow-up). Refuses when any history, anchor or entry already exists; prints the resulting state to pin downstream."""
import argparse, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'graph_pipeline/attention_lane'))
from acquisition import common as CO, native_camera as NC

ap = argparse.ArgumentParser(); ap.add_argument('--recipe', required=True); a = ap.parse_args()
print(json.dumps(dict(recipe_sha256=CO.sha(a.recipe), state=NC.initialize_history(CO.load_json(a.recipe)))))
