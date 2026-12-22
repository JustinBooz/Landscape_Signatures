"""What the reviewed a30 G2-D2 release added to the live workflow state, verified against its own records (Codex a29 review). Earlier record
suites call `extras()` and accept ONLY these additions beyond the state they were written against.

The additions:
  - the reviewed binding and its anchor (the binding must equal the preflighted one);
  - the G2-D2 ledger (byte-identical to the a30 after-state);
  - the 375 raw source records the run admitted (exactly after-state minus before-state).
Before the release, every set is empty."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'graph_pipeline/attention_lane'))
from acquisition import common as CO, screen_budget as SB


def extras():
    W, B = CO.WORK, CO.BULK; r = CO.load_json(W / 'acquisition_recipe_a28_g2d2.json'); f, af = SB.files(r)
    if not f.exists(): return dict(registry=set(), ledgers=set(), raw=0)
    pre = CO.load_json(B / 'a29_g2d2/g2d2_preflight/preflight.json'); b, a = CO.load_json(W / 'a30_before_state.json'), CO.load_json(W / 'a30_after_state.json'); lp = Path(r['provider_screen']['ledger']['path'])
    if CO.load_json(f) != pre['binding_to_register'] or not lp.exists() or CO.sha(lp) != a['g2d2']['sha256']: raise AssertionError('the live G2-D2 binding / ledger is not exactly the reviewed a30 release')
    if sorted(set(a['registry']) - set(b['registry'])) != sorted([f.name, af.name]): raise AssertionError('the a30 release added other registry files')
    raw = int(a['raw_files']) - int(b['raw_files'])
    if raw != 375: raise AssertionError(f'the a30 release added {raw} raw files, not the 375 admitted source records')
    return dict(registry={f.name, af.name}, ledgers={lp.name}, raw=raw)
