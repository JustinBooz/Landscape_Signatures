#!/usr/bin/env python3
"""Guarded exact lookup of candidate rows in the 2026-09-30 acquisition ledger (acquisition/legacy_lookup.py).
  legacy_lookup.py --source google --id <provider id> [--id ...]
Prints only candidate-status rows of the exact requested pairs; held / excluded rows are never read into the result."""
import argparse, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'graph_pipeline/attention_lane'))
from acquisition import common as CO, legacy_lookup as LL

ap = argparse.ArgumentParser(); ap.add_argument('--source', required=True); ap.add_argument('--id', action='append', required=True); a = ap.parse_args()
T = LL.lookup(CO.WORK.parents[1] / 'v2_data/biel_acquisition_20260930/ledger.parquet', [(a.source, i) for i in a.id]); print(T.to_string() if len(T) else 'no candidate row for the requested pairs')
