#!/usr/bin/env python3
"""Small checkpoint/review regressions and independent pass-1 winner audit."""
import ast
import argparse
import hashlib
import json
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
import numpy as np

ROOT=Path('/home/jubooz/landscape_signatures')
SOURCE=ROOT/'scripts/one_off/human_study_database_search_20261014.py'

def save(path, value):
    Path(path).write_text(json.dumps(value,indent=2)+'\n')

def regression_checks():
    names={'state_feasibility','repair_starting_states','main'}
    tree=ast.parse(SOURCE.read_text())
    code=compile(ast.Module(body=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in names],type_ignores=[]),str(SOURCE),'exec')
    db=SimpleNamespace(lookup=np.arange(32),valid=np.ones(32,bool),urban=np.zeros(32,bool),peri=np.zeros(32,bool),xy=np.column_stack((np.arange(32),np.zeros(32))),txy=np.array([[100.,0],[101.,0],[102.,0],[103.,0]]),rule_sha='updated',rule_bindings={})
    db.urban[[1,10]]=True;db.peri[[2,11]]=True
    original=[1,2,3,4,5,6];rejected=[9,2,3,4,5,6];random=[10,11,12,13,14,15]
    with tempfile.TemporaryDirectory() as directory:
        out=Path(directory)
        sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
        ns=dict(np=np,Path=Path,json=json,OUT=out,save=save,sha=sha,initial_states=lambda _: [original,original,random])
        exec(code,ns)
        (out/'pass_00').mkdir()
        save(out/'pass_00/COMPLETE.json',dict(states=[original],next_states=[rejected]))
        assert ns['repair_starting_states'](db,[rejected],1)==[original]
        assert ns['repair_starting_states'](db,[rejected],1)==[original]  # exact resume
        db.rule_sha='changed_again'
        try:ns['repair_starting_states'](db,[rejected],1)
        except AssertionError:pass
        else:raise AssertionError('Changed review rules were silently resumed')
        db.valid[5]=False
        assert ns['repair_starting_states'](db,[rejected],2)==[random]
        assert ns['repair_starting_states'](db,[random],3)==[random]
        assert ns['state_feasibility'](db,[10,11,12,13,14,14])
        (out/'pass_03').mkdir();save(out/'pass_03/COMPLETE.json',dict(states=[random]))
        save(out/'pass_04_REVIEWED_INITIALIZATION.json',dict(complete=True,all_photos_reviewed=True,rules_sha256=db.rule_sha,incoming_states=[rejected],source_pass_no=3,source_pass_sha256=sha(out/'pass_03/COMPLETE.json'),states=[random]))
        assert ns['repair_starting_states'](db,[rejected],4)==[random]
        (out/'pass_04_START_REVIEW.json').unlink()
        save(out/'pass_03/COMPLETE.json',dict(states=[original]))
        try:ns['repair_starting_states'](db,[rejected],4)
        except AssertionError:pass
        else:raise AssertionError('Reviewed initialization accepted a changed source receipt')
    # Exercise main's historical-receipt branch. A former stationary result
    # cannot stop a continuation after review changes eligibility or coverage.
    for same_rules in (False,True):
        with tempfile.TemporaryDirectory() as directory:
            out=Path(directory);(out/'pass_00').mkdir()
            save(out/'INITIAL_STATES.json',dict(states=[original]))
            save(out/'pass_00/COMPLETE.json',dict(states=[original],next_states=[original],locally_stationary=True,rules_sha256='now' if same_rules else 'before_review'))
            fake=SimpleNamespace(ids=np.arange(32),valid=np.ones(32,bool),exclusions={},rule_bindings={},rule_sha='now')
            calls=[]
            import argparse
            ns=dict(np=np,Path=Path,json=json,OUT=out,save=save,argparse=argparse,Database=lambda:fake,test=lambda:dict(passed=True),SCALE=np.ones(4),KEEP=16,sha=lambda _: 'synthetic',__file__=str(SOURCE))
            exec(code,ns)
            ns['repair_starting_states']=lambda db,states,pass_no: states
            def run_pass(db,states,pass_no,max_shards):
                calls.append(pass_no);return states
            ns['run_pass']=run_pass
            argv=sys.argv;sys.argv=['review-check','--passes','2']
            try:ns['main']()
            finally:sys.argv=argv
            assert calls==([] if same_rules else [1])
    return dict(passed=True,checks=['Failed photo proposal returns to latest feasible trajectory state', 'Exact resume and review-rule change rejection', 'Random full-population initialization only when no history is feasible', 'Valid state retained and repeated identities rejected', 'Historical stationarity cannot certify changed review rules', 'Reviewed full-scan initialization is feasible and bound to an unchanged source receipt'])

def winner_audit(pass_no=1):
    import human_study_database_search_20261014 as search
    from threadpoolctl import threadpool_limits
    out=search.OUT;receipt=out/f'pass_{pass_no:02d}/COMPLETE.json';cp=json.loads(receipt.read_text())
    db=search.Database()
    selected=[]
    for start,slots in enumerate(cp['exchange_lists']):
        for slot,records in enumerate(slots):
            first=records[0];state=cp['states'][start].copy();state[slot]=first['capture_id']
            selected.append((start,slot,state,first['balanced']))
    allids=sorted({cid for _,_,state,_ in selected for cid in state})
    a=db.anchors(allids);index={cid:i for i,cid in enumerate(allids)};records=[]
    with threadpool_limits(2):
        for start,slot,state,expected in selected:
            ix=np.r_[[index[cid] for cid in state],np.arange(len(allids),len(allids)+4)]
            p,q,e,g,src,year,xy=[x[ix] for x in a]
            d=search.distances(p,q,e,g,p,q,e,g);d[np.arange(10),np.arange(10)]=0
            actual=search.direct(d,src,year)
            np.testing.assert_allclose(actual,expected,rtol=2e-7,atol=2e-9)
            records.append(dict(start=start,slot=slot,recorded=expected,independent=actual,absolute_error=abs(actual-expected)))
    return dict(passed=True,receipt_sha256=search.sha(receipt),scores_checked=len(records),max_absolute_error=max(r['absolute_error'] for r in records),records=records)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--pass-no',type=int,default=1);args=ap.parse_args()
    result=dict(regressions=regression_checks());result[f'pass{args.pass_no}_scalar_winners']=winner_audit(args.pass_no)
    save(ROOT/f'outputs/human_study_20261001/full_database_sets_20261014/PASS{args.pass_no}_REVIEW_CONTINUATION_CHECKS.json',result)
    audit=result[f'pass{args.pass_no}_scalar_winners']
    print(json.dumps(dict(passed=True,regression_checks=len(result['regressions']['checks']),scalar_winners=audit['scores_checked'],max_scalar_error=audit['max_absolute_error'])),flush=True)
