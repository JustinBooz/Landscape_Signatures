import json,tempfile,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT/'graph_pipeline'),str(ROOT/'scripts/one_off')]
from explanatory_axes.multilevel import geographic as G
from explanatory_axes.multilevel.store import atomic_json
from mlaxes_local2048_scope_20261007 import admitted,install
assert admitted([4096,2048,1024,2048/2**.5])==[4096,2048]
with tempfile.TemporaryDirectory() as d:
    p=Path(d)
    def fake(store,state,cfg,provider,directory,budget=None):
        result=dict(all_octaves_screened=True,config=dict(lengths=[2048]),numerical_complete=True)
        atomic_json(Path(directory)/'screen.json',result)
        return 'unchanged-head',result
    G.screen=fake;proof=install();head,result=G.screen(None,None,None,None,p)
    assert head=='unchanged-head' and result['numerical_complete']
    assert result['all_scoped_octaves_screened'] and not result['all_octaves_screened']
    assert result['scope_boundary_reached'] and result['length_boundary_open']
    assert result==json.loads((p/'screen.json').read_text())
    assert set(proof)=={'_screen','_search'}
print('PASS: lower-scope exclusion, persisted/returned scope parity, boundary and full-schedule qualification retained')
