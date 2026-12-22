#!/usr/bin/env python3
"""Extract the full-resolution source JPEGs of the release parents (atlas decile photographs + region
photographs) from the corpus tars: sequential stream reads, disjoint archive subsets per worker, per-worker
progress, resumable. Output: <store>/images/<image_uid>.jpg (the campaign's uid = manifest image_uid).
Modes: worker --worker i --workers n | finalize"""
import argparse,json,os,sys
from collections import defaultdict
from pathlib import Path
import pandas as pd
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT/'scripts/one_off'),str(ROOT/'graph_pipeline')]
import corpus_tars
import build_exterior_mask_v1 as M
STORE=Path(os.environ.get('CAPTION_STORE',ROOT/'v2_data/caption_campaign/targeted/release_20260927'))
def worker(i,n):
    par=pd.read_parquet(STORE/'parents.parquet');(STORE/'images').mkdir(exist_ok=True)
    have={f.name[:-4] for f in os.scandir(STORE/'images')}
    par=par[~par.image_uid.isin(have)]
    archives=defaultdict(list)
    for r in par.itertuples():archives[r.embedding_file].append(r)
    items=sorted(archives.items())[i::n];progress=STORE/f'extract_progress_w{i}.json'
    done=set(json.loads(progress.read_text())['archives']) if progress.exists() else set();missing=[]
    for no,(file,rows) in enumerate(items,1):
        if file in done:continue
        wanted={corpus_tars.member_name(r):r for r in rows}
        archive,path,status=corpus_tars.open_tar(embedding_file=file,stream=True)
        with archive:
            for member in archive:
                r=wanted.pop(member.name,None)
                if r is None:continue
                (STORE/'images'/f'{r.image_uid}.jpg').write_bytes(archive.extractfile(member).read())
                if not wanted:break
        missing+=[r.image_uid for r in wanted.values()]
        done.add(file);M.save(progress,dict(archives=sorted(done),missing=missing))
        if no%20==0:print('extract worker',i,'archives',no,'/',len(items),flush=True)
    print('extract worker',i,'complete',len(items),'archives, missing',len(missing),flush=True)
def finalize():
    par=pd.read_parquet(STORE/'parents.parquet');have={f.name[:-4] for f in os.scandir(STORE/'images')}
    on=par[par.image_uid.isin(have)];print('parents',len(par),'on disk',len(on))
    M.save(STORE/'extract_report.json',dict(sampled=len(par),on_disk=len(on),missing=int(len(par)-len(on))))
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('mode',choices=['worker','finalize']);ap.add_argument('--worker',type=int,default=0);ap.add_argument('--workers',type=int,default=3);a=ap.parse_args()
    worker(a.worker,a.workers) if a.mode=='worker' else finalize()
