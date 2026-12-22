#!/usr/bin/env python3
"""The Codex a22 reviewer probe (reviews/a22/probe_reuse.py) replayed against g2_parity_v3 (a23) on scratch fixtures:
  1. finish fake fetch and compare;
  2. append a valid fresh registration (capture c9);
  3. reuse compare.
v3 must refuse the reuse before any crop read, register nothing, and agree with the history validator."""
import importlib.util, sys, tempfile
from pathlib import Path
spec = importlib.util.spec_from_file_location('probe_helpers_v3', Path(__file__).with_name('test_g2_parity_v3.py')); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
with tempfile.TemporaryDirectory(prefix='a23_probe_') as td:
    t = Path(td); r, rp, rec, T, eqs = m._plan(t); m._run(t, m._stage(r, rp, t, 'fetch', True), rec, m.H21.Router(m.H21._respond(eqs, {})))
    cx = m._stage(r, rp, t, 'compare', False); render, stored = m._render_crops(eqs); m._run(t, cx, rec, render=render, read_crop=lambda v: stored[v.observation_id])
    H = m.NT_open(r['exposure_history']); m.EX.register(H, dict(schema=m.EX.SCHEMA, name='fresh_later', test_identity='fl', mode='fresh', reanalysis_of=None, new_pixel_reads=True, captures=['c9'], units=['capture:c9'], closure={})); H.__exit__()
    before = m._hist(r)
    def refuse(*a): raise AssertionError('unexpected pixel read')
    try: m._run(t, cx, rec, render=refuse, read_crop=refuse); print('completed compare reuse ACCEPTED after fresh_later: defect present'); sys.exit(1)
    except m.EX.HistoryRefused as e: print(f'completed compare reuse refused before any crop read: {e}')
    print(f'history unchanged by the refused reuse: {m._hist(r) == before}')
