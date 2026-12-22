#!/usr/bin/env python3
"""Explicit one-time registration of the a1 authorization's request-ledger binding (acquisition/screen_budget.register)."""
import argparse, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'graph_pipeline/attention_lane'))
from acquisition import common as CO, screen_budget as SB
ap = argparse.ArgumentParser(); ap.add_argument('--recipe', required=True); a = ap.parse_args(); SB.register(CO.load_json(a.recipe))
