#!/usr/bin/env python3
import argparse,json,hashlib
from pathlib import Path
import numpy as np
from score_f3_landscape_panel import scores,sha,identity,ROOT,GP,BASE,anchor_path

def atomic(p,d):
    tmp=p.with_suffix('.tmp.json');tmp.write_text(json.dumps(d,indent=2)+'\n');tmp.replace(p)
def digest(a):return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--arm',choices=['iso','rec','lo'],required=True);a=ap.parse_args()
    fit=BASE/a.arm;r=json.loads((fit/'complete.json').read_text());assert r['complete']
    for n,h in r['products'].items():assert sha(fit/n)==h
    attp=GP/'outputs_v2_vitl_iso/reconstruction/attestation.json';att=json.loads(attp.read_text())
    assert all(att[k] for k in ['ok','coverage_ok','contiguity_ok','uid_ok','zero_set_ok_all_arms'])
    with np.load(fit/f'{a.arm}_axes.npz') as z:mu=z['mean'];basis=z['basis']
    n=att['covered'];d,k=basis.shape;assert d==1024 and len(mu)==d
    source=anchor_path(a.arm);before=identity(source);assert before['bytes']==n*d*2
    # The fit's prepared source identity must still identify this reconstruction.
    prepared=json.loads((BASE/'prepared.json').read_text());assert r['prepared_sha256']==sha(BASE/'prepared.json')
    assert prepared['large_inputs'][str(source)]==before
    out=fit/'corpus_scores';out.mkdir(exist_ok=True);parts=out/'parts';parts.mkdir(exist_ok=True)
    contract=dict(arm=a.arm,n=n,k=k,chunk=65536,source=before,fit_receipt_sha256=sha(fit/'complete.json'),attestation_sha256=sha(attp),script_sha256=sha(__file__),score_helper_sha256=sha(Path(__file__).with_name('score_f3_landscape_panel.py')))
    cp=out/'contract.json'
    if cp.exists():assert json.loads(cp.read_text())==contract,'Stale corpus-score contract'
    else:atomic(cp,contract)
    target=out/'scores.npy';existing=list(parts.glob('*.json'))
    if target.exists():
        result=np.load(target,mmap_mode='r+');assert result.shape==(n,k) and result.dtype==np.float32
    else:
        assert not existing,'Missing array with extant receipts; refuse unsafe resume'
        result=np.lib.format.open_memmap(target,mode='w+',dtype=np.float32,shape=(n,k))
    src=np.memmap(source,mode='r',dtype=np.float16,shape=(n,d));observed=0;blocks=0
    for start in range(0,n,65536):
        end=min(start+65536,n);rp=parts/f'{start:09d}.json'
        if rp.exists():
            rec=json.loads(rp.read_text());assert rec['start']==start and rec['end']==end and rec['sha256']==digest(result[start:end])
        else:
            values=scores(np.asarray(src[start:end],np.float32),mu,basis);result[start:end]=values;result.flush()
            rec=dict(start=start,end=end,observed=int(np.isfinite(values).all(1).sum()),sha256=digest(values));atomic(rp,rec)
        observed+=rec['observed'];blocks+=1
        if blocks%16==0:print(f'{a.arm}: scored {end:,}/{n:,}',flush=True)
    assert identity(source)==before
    atomic(out/'complete.json',dict(complete=True,rows=n,columns=k,observed=observed,missing=n-observed,blocks=blocks,contract_sha256=sha(cp),array_sha256=sha(target),scope='All attested native7B rows; fitted DINO-view scores only, not three peer embeddings or certified landscape probabilities.'))
    print(f'{a.arm}: full corpus complete; observed {observed:,}',flush=True)
if __name__=='__main__':main()
