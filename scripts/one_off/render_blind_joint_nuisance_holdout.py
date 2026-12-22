#!/usr/bin/env python3
"""Render the prospective holdout without displaying old-bit strata."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts/one_off'))
import render_blind_within_image_atom_sheets as B

B.BASE = ROOT / 'graph_pipeline/outputs_v2_vitl_regionfirst_f3_intact_20260925/within_image_joint_nuisance_holdout'
B.OUT = B.BASE / 'blind_sheets'
B.SPEC = ROOT / 'v2/within_image_joint_nuisance_holdout_20260925.md'

if __name__ == '__main__':
    B.main()
