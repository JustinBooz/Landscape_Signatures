#!/usr/bin/env python3
import contextlib,io,json,sys,tempfile
from pathlib import Path
import numpy as np
import score_f3_landscape_corpus as M
import score_f3_landscape_panel as S
def dump(p,d):p.write_text(json.dumps(d))
def main():
    old=M.GP,M.BASE,S.TUNNEL,sys.argv
    try:
        with tempfile.TemporaryDirectory() as td:
            M.GP=Path(td);M.BASE=M.GP/'fit';fit=M.BASE/'iso';attdir=M.GP/'outputs_v2_vitl_iso/reconstruction'
            fit.mkdir(parents=True);attdir.mkdir(parents=True);n=65537
            S.TUNNEL=M.GP/'filtered';S.TUNNEL.mkdir()
            p=S.TUNNEL/'iso_embeddings_normed.mmap';mm=np.memmap(p,mode='w+',dtype=np.float16,shape=(n,1024));mm[:]=0;mm[:,0]=1;mm[:,1]=2;mm[0]=0;mm.flush();del mm
            att=dict(ok=True,coverage_ok=True,contiguity_ok=True,uid_ok=True,zero_set_ok_all_arms=True,covered=n);dump(attdir/'attestation.json',att)
            basis=np.zeros((1024,2));basis[0,0]=1;basis[1,1]=-1;np.savez(fit/'iso_axes.npz',basis=basis,mean=np.zeros(1024))
            dump(M.BASE/'prepared.json',dict(large_inputs={str(p):M.identity(p)}));dump(fit/'complete.json',dict(complete=True,prepared_sha256=M.sha(M.BASE/'prepared.json'),products={'iso_axes.npz':M.sha(fit/'iso_axes.npz')}))
            sys.argv=['fixture','--arm','iso']
            with contextlib.redirect_stdout(io.StringIO()):M.main()
            out=fit/'corpus_scores';r=json.loads((out/'complete.json').read_text());assert r['blocks']==2 and r['observed']==n-1 and r['missing']==1
            scores=np.load(out/'scores.npy',mmap_mode='r');assert np.isnan(scores[0]).all() and np.all(scores[1:]==[1,-2]);del scores
            first=M.sha(out/'scores.npy')
            with contextlib.redirect_stdout(io.StringIO()):M.main()
            assert M.sha(out/'scores.npy')==first
            scores=np.load(out/'scores.npy',mmap_mode='r+');scores[100,0]=99;scores.flush();del scores
            try:M.main()
            except AssertionError:pass
            else:raise AssertionError('Corrupted completed block accepted')
            (out/'scores.npy').unlink()
            try:M.main()
            except AssertionError as e:assert 'Missing array' in str(e)
            else:raise AssertionError('Missing array silently recreated')
            result=dict(two_block_coverage='pass',exact_scores_and_zero_missingness='pass',unchanged_resume='pass',corrupt_block_refusal='pass',missing_array_with_receipts_refusal='pass',producer_sha256=M.sha(M.__file__),test_sha256=M.sha(__file__))
    finally:M.GP,M.BASE,S.TUNNEL,sys.argv=old
    (M.ROOT/'v2/review_2026-09-24/f3_landscape_corpus_score_checks.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
if __name__=='__main__':main()
