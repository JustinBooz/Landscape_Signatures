#!/usr/bin/env python3
import argparse,hashlib,html,io,json,sys
from pathlib import Path
from collections import defaultdict
import numpy as np
import pandas as pd
from PIL import Image,ImageDraw
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'graph_pipeline'))
import corpus_tars
from s37c_region_crop_select import square518
P=ROOT/'graph_pipeline/outputs_v2_vitl_iso/common_axis_panel_20260924'
OUT=P/'photographic_pilot'
CONFIG=[('F3',0),('F3',20),('iso_in_rec_K16',11),('iso_in_rec_K16',15)]
SPEC=ROOT/'v2/common_axis_photographic_pilot_20260924.md'
AXIS_TERMS={}
ELIGIBLE_COLUMN=None
INTRO='F3 uses original unfiltered cross-backbone scene embeddings. ViT-L uses capture/mixed-atom-removed regional reconstruction, scored in the full-reconstruction basis. This is not a filtered F3 experiment. Four outcome-selected directions; equal budgets.'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def h(s):return hashlib.sha256(str(s).encode()).hexdigest()

def draw(candidate,n=4):
    candidate=candidate.copy();candidate['hash']=candidate.image_uid.map(h)
    queues={s:g.sort_values(['hash','image_uid']).index.tolist() for s,g in candidate.groupby('source')}
    chosen=[];cells=set()
    for distinct in [True,False]:
        while len(chosen)<n:
            advanced=False
            for s in sorted(queues):
                eligible=[i for i in queues[s] if i not in chosen and (not distinct or candidate.loc[i,'adaptive_cell'] not in cells)]
                if eligible:
                    i=eligible[0];chosen.append(i);cells.add(candidate.loc[i,'adaptive_cell']);advanced=True
                    if len(chosen)==n:break
            if not advanced:break
    return chosen

def prepare():
    receipt=json.loads((P/'complete.json').read_text())
    for n,digest in receipt['products'].items():assert sha(P/n)==digest
    pool=pd.read_parquet(P/'pool.parquet');assert pool.image_uid.is_unique
    rows=[];bounds={}
    for frame,axis in CONFIG:
        scores=np.load(P/f'{frame}.npy')[:,axis];assert np.isfinite(scores).all()
        fit_mask=pool.fold.isin([0,1])
        if ELIGIBLE_COLUMN is not None:fit_mask &= pool[ELIGIBLE_COLUMN]
        q=np.quantile(scores[fit_mask],[.1,.35,.45,.55,.65,.9]);bounds[f'{frame}:{axis}']=q.tolist()
        test_mask=pool.fold.isin([2,3])
        if ELIGIBLE_COLUMN is not None:
            assert ELIGIBLE_COLUMN in pool.columns
            test_mask &= pool[ELIGIBLE_COLUMN]
        test=pool[test_mask].copy();test['score']=scores[test.index]
        for bucket,lo,hi,extreme in [('negative_extreme',-np.inf,q[0],True),('negative_ordinary',q[0],q[1],False),('middle',q[2],q[3],False),('positive_ordinary',q[4],q[5],False),('positive_extreme',q[5],np.inf,True)]:
            candidates=test[(test.score>=lo)&(test.score<=hi)]
            ids=candidates.sort_values(['score','image_uid'],ascending=[bucket=='negative_extreme',True]).index[:4].tolist() if extreme else draw(candidates)
            assert len(ids)==4
            for i in ids:
                r=test.loc[i];rows.append(dict(frame=frame,axis_0based=axis,bucket=bucket,image_uid=r.image_uid,source=r.source,adaptive_cell=int(r.adaptive_cell),score=float(r.score),fold=int(r.fold),capture_identity='unknown',distinct_cell_fallback=(not extreme and len(set(test.loc[ids].adaptive_cell))<4)))
    selected=pd.DataFrame(rows);assert len(selected)==20*len(CONFIG) and selected.fold.isin([2,3]).all()
    OUT.mkdir(exist_ok=True);target=OUT/'selection.parquet'
    if target.exists():assert pd.read_parquet(target).equals(selected),'Selection changed; refuse reuse'
    else:selected.to_parquet(target,index=False)
    receipt=dict(panel_receipt_sha256=sha(P/'complete.json'),spec_sha256=sha(SPEC),selection_sha256=sha(target),quantiles=bounds,selected=len(selected),unique_images=selected.image_uid.nunique())
    (OUT/'selection.json').write_text(json.dumps(receipt,indent=2)+'\n');return selected

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--prepare-only',action='store_true');args=ap.parse_args()
    selected=prepare();print('Frozen selection',len(selected),selected.image_uid.nunique(),flush=True)
    if args.prepare_only:return
    (OUT/'images').mkdir(exist_ok=True);(OUT/'receipts').mkdir(exist_ok=True)
    uids=set(selected.image_uid);meta=pd.read_parquet(ROOT/'v2_data/caption_campaign/images_manifest.parquet',filters=[('image_uid','in',sorted(uids))])
    assert meta.image_uid.is_unique and set(meta.image_uid)==uids
    records={};groups=defaultdict(list)
    for r in meta.itertuples():
        rp=OUT/'receipts'/f'{r.image_uid}.json';im=OUT/'images'/f'{r.image_uid}.jpg'
        if rp.exists() and im.exists():
            old=json.loads(rp.read_text());assert old['image_sha256']==sha(im) and old['embedding_file']==r.embedding_file and old['row']==int(r.row);records[r.image_uid]=old
        else:groups[r.embedding_file].append(r)
    for file,rs in sorted(groups.items()):
        wanted={corpus_tars.member_name(r):r for r in rs};assert len(wanted)==len(rs)
        tar,path,status=corpus_tars.open_tar(embedding_file=file)
        with tar:
            for member in tar:
                if member.name not in wanted:continue
                r=wanted.pop(member.name);raw=tar.extractfile(member).read();impath=OUT/'images'/f'{r.image_uid}.jpg'
                with Image.open(io.BytesIO(raw)) as im:
                    crop=square518(im.convert('RGB'));crop.thumbnail((240,240));crop.save(impath,quality=88)
                cache=Path(r.image_path);record=dict(image_uid=r.image_uid,embedding_file=file,row=int(r.row),member=member.name,archive=str(path),resolver_status=status,raw_sha256=hashlib.sha256(raw).hexdigest(),image_sha256=sha(impath),cache_bytes_equal=raw==cache.read_bytes() if cache.exists() else None)
                (OUT/'receipts'/f'{r.image_uid}.json').write_text(json.dumps(record,indent=2)+'\n');records[r.image_uid]=record
                if not wanted:break
        assert not wanted
        print('Decoded',len(records),'/',len(uids),flush=True)
    esc=lambda s:html.escape(str(s));cards=[]
    order=['negative_extreme','negative_ordinary','middle','positive_ordinary','positive_extreme']
    for frame,axis in CONFIG:
        a=selected[(selected.frame==frame)&(selected.axis_0based==axis)];sheet=Image.new('RGB',(960,1350),'white');d=ImageDraw.Draw(sheet)
        parts=[]
        for row,b in enumerate(order):
            d.text((5,row*270+3),f'{frame} column {axis}, {b}',fill='black');fig=[]
            for col,r in enumerate(a[a.bucket==b].itertuples()):
                with Image.open(OUT/'images'/f'{r.image_uid}.jpg') as im:sheet.paste(im,(col*240,row*270+25))
                fig.append(f'<figure><img src="images/{r.image_uid}.jpg"><figcaption>{esc(r.source)} / {r.score:.4f}<br>{r.image_uid}</figcaption></figure>')
            parts.append(f'<h3>{b}</h3><div class="row">'+''.join(fig)+'</div>')
        sheet.save(OUT/f'{frame}_{axis}.jpg',quality=88);cards.append(f'<article><h2>{frame}: stored column {axis} (1-based {axis+1})</h2><p>{esc(AXIS_TERMS.get((frame,axis), ""))}</p>'+''.join(parts)+'</article>')
    (OUT/'index.html').write_text('<!doctype html><meta charset="utf-8"><title>Common axis photographic pilot</title><style>body{font:16px system-ui;margin:30px;background:#f6f4ef}.row{display:flex}figure{width:24%;margin:5px}img{width:100%}figcaption{font-size:11px;overflow-wrap:anywhere}article{background:white;padding:20px;margin:20px 0}</style><h1>Common axis photographic pilot</h1><p>'+esc(INTRO)+' Extreme, ordinary and middle examples are illustrative, not prevalence estimates. Capture identities unknown. Canonical archive crops do not establish historical token reproduction. No validated axis names.</p>'+''.join(cards))
    (OUT/'complete.json').write_text(json.dumps(dict(complete=True,images=len(records),selection_sha256=sha(OUT/'selection.parquet'),script_sha256=sha(__file__),cache_mismatches=sum(r['cache_bytes_equal'] is False for r in records.values())),indent=2)+'\n')
if __name__=='__main__':main()
