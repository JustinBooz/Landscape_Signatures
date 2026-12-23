"""Bounded real-reader parity and live service checks for sparse transport only."""
from __future__ import annotations
import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys
import tempfile
import time
import urllib.request
import numpy as np
from .sparse import DEFAULT_CERT, dump, require, sha_file
from .retire_sparse import load_certificate
from .restore_sparse import export


def service_checks(out, *, axis=2111):
    out=Path(out);out.mkdir(parents=True,exist_ok=True);report={}
    endpoints={'landscape_summary':'http://127.0.0.1:8770/api/summary',
               'biel_ready':'http://127.0.0.1:8786/api/biel/v1/ready',
               'predictor_status':'http://127.0.0.1:8773/api/predictor/status'}
    for name,url in endpoints.items():
        with urllib.request.urlopen(url,timeout=45) as f:body=json.load(f)
        dump(out/f'{name}.json',body);report[name]=dict(url=url,sha256=sha_file(out/f'{name}.json'))
    summary=json.loads((out/'landscape_summary.json').read_text());gid=int(summary['starter_images'][0]['global_index'])
    url=f'http://127.0.0.1:8770/api/attribution/{gid}?axis={axis}'
    with urllib.request.urlopen(url,timeout=180) as f:body=json.load(f)
    dump(out/'served_attribution.json',body)
    require(body.get('status')=='available','Served attribution unavailable: '+str(body.get('reason')))
    report['served_attribution']=dict(url=url,global_index=gid,axis=axis,sha256=sha_file(out/'served_attribution.json'),
                                      cache_hit=body.get('cache_hit'),validation=body.get('validation'),seconds=body.get('seconds'))
    require(json.loads((out/'biel_ready.json').read_text()).get('ready') is True,'Biel service is not ready')
    require(json.loads((out/'predictor_status.json').read_text()).get('national_loaded') is True,'National predictor is not loaded')
    dump(out/'services.json',report);return report


def validate(certificate=DEFAULT_CERT,phase='before'):
    cert=Path(certificate);contract,manifest,bank=load_certificate(cert)
    root=Path(__file__).resolve().parents[2];sys.path.insert(0,str(root/'graph_pipeline'))
    from scripts.representation_catalog.banks import RepresentationBanks
    from explanatory_axes.multilevel.archive import open_flat
    out=cert/f'reader_validation_{phase}';out.mkdir(exist_ok=True)
    grouped=defaultdict(list)
    for p in bank.layout['parts']:grouped[p['stem'].rsplit('-',1)[0]].append(p)
    chosen=[parts[len(parts)//2] for parts in grouped.values()]
    require(len(chosen)==8,'Expected eight source cohorts')
    active=open_flat(check_pointers=True);catalog=RepresentationBanks();checks=[];started=time.monotonic()
    try:
        for part in chosen:
            stem=part['stem'];local=(part['row_end']-part['row_start'])//2;row=part['row_start']+local
            with tempfile.TemporaryDirectory(prefix='real-reader-',dir=out) as temp:
                exact=Path(temp)/(stem+'.codes.npz');proof=export(stem,exact,cert)
                with np.load(exact,allow_pickle=False) as z:
                    ptr=z['indptr'][local*64:local*64+65];lo,hi=int(ptr[0]),int(ptr[-1])
                    ids=z['indices'][lo:hi].view('<u2');bits=z['data'][lo:hi].view('<u2');ptr=ptr-lo
                rec=catalog._region_sparse(row,stem+'.pt',local)['arrays']
                require(np.array_equal(rec['indptr'],ptr) and np.array_equal(rec['indices'],ids)
                        and np.array_equal(rec['values'].view('<u2'),bits),'Catalog differs from exact restored original')
                mask=int(active.primary_bits[row]) & ~int(active.invalid_bits[row]);cells=[c for c in range(64) if mask>>c&1]
                block=active.read_raw(np.array([row],np.int64),np.array([mask],np.uint64))
                idx=np.concatenate([ids[ptr[c]:ptr[c+1]] for c in cells]) if cells else np.empty(0,'<u2')
                vb=np.concatenate([bits[ptr[c]:ptr[c+1]] for c in cells]) if cells else np.empty(0,'<u2')
                lengths=np.array([ptr[c+1]-ptr[c] for c in cells]);expected=np.r_[np.int64(0),np.cumsum(lengths)]
                require(np.array_equal(block.indptr,expected) and np.array_equal(block.idx,idx)
                        and np.array_equal(block.vbits,vb) and np.array_equal(block.tok_cell,cells),'Production masked reader differs')
                checks.append(dict(stem=stem,global_index=row,local_row=local,source_sha256=proof['sha256'],
                                   raw_cells=64,retained_cells=len(cells),nnz=len(ids),catalog_exact=True,production_masked_reader_exact=True))
    finally:catalog.close()
    result=dict(complete=True,phase=phase,complete_sha256=sha_file(cert/'COMPLETE.json'),images=len(checks),checks=checks,
                seconds=time.monotonic()-started,scope='Real original-file transport plus exact selected-row reader parity; no new scientific analysis.')
    dump(out/'numerical.json',result);result['services']=service_checks(out,axis=2111 if phase=='before' else 2110)
    dump(out/'validation.json',result);print(json.dumps(result),flush=True)
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--certificate',type=Path,default=DEFAULT_CERT);p.add_argument('--phase',choices=['before','after'],default='before')
    a=p.parse_args();validate(a.certificate,a.phase)
if __name__=='__main__':main()
