#!/usr/bin/env python3
"""The Codex a21 reviewer probe (reviews/a21/probe_plan.py) replayed against g2_parity_v2 (a22) on scratch fixtures. The scratch plan comes from
the production driver; its receipt is pinned in an execution recipe; then plan.json is changed without changing the pinned receipt. v2 must refuse
before any reservation, for fetch AND compare. Prints one line per stage."""
import importlib.util, sys, tempfile
from pathlib import Path
spec = importlib.util.spec_from_file_location('probe_helpers_v2', Path(__file__).with_name('test_g2_parity_v2.py')); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
with tempfile.TemporaryDirectory() as td:
    t = Path(td); r, rp, rec, T, eq = m._plan(t); sd = t / 'out/g2p_plan'; p = sd / 'plan.json'; d = m.CO.load_json(p); d['attempts']['max_attempts'] = 999; d['criterion']['max_mean_abs'] = 999; m.CO.save_json(p, d)
    for stage, net in (('fetch', True), ('compare', False)):
        ex = m._stage(r, rp, t, stage, net)
        with m.SB.ledger_for(ex, t / 'reg') as L:
            before = L.state()
            try: m.GP2.gate(ex, L, T, m._inputs(ex, t, T), stage); print(f'{stage}: tampered plan ACCEPTED'); sys.exit(1)
            except m.GP2.BindingRefused as ex_: print(f'{stage}: tampered plan refused ({ex_}); ledger unchanged: {L.state() == before}')
