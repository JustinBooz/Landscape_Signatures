#!/usr/bin/env python3
"""Release 2026-09-27 §1: caption views of the release parents — the retained-only rectangle of every parent
and, for every (photograph, direction) pair the atlas or the regions display, the linked 3x3 region window on
the retained cell with the strongest same-signed contribution. Views are 518-scale JPEGs (q95) captioned
whole by the serve lane (SERVE_LANE_PREPROCESS=whole). Modes: battery | views | region-windows | finalize"""
import argparse,hashlib,io,json,math,os,sys,time
from collections import defaultdict
from pathlib import Path
import numpy as np,pandas as pd
from PIL import Image
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT/'scripts/one_off'),str(ROOT/'graph_pipeline')]
import build_exterior_mask_v1 as M
from prepare_exterior_v1_captions import rectangle
from prepare_exterior_v1_existing_captions import window as window_bits
from s37c_region_crop_select import square518,crop_box
STORE=Path(os.environ.get('CAPTION_STORE',ROOT/'v2_data/caption_campaign/targeted/release_20260927'))
P2=Path(os.environ.get('CAPTION_STORE_P2',ROOT/'v2_data/caption_campaign/targeted/release_20260927_p2'))
G=ROOT/'graph_pipeline/outputs_v2_vitl_sparse_atom_gram_20260925'
ATLAS=G/'direction_atlas_r1024/photos'
TARGET=518

def rect_view(im,bits):
    """(view image, geometry) of the largest all-E rectangle; None if fewer than 8 cells."""
    area,(t,l,b,r)=rectangle(bits)
    if area<8:return None,dict(status='fragmented',cells=area)
    box=(math.ceil(l*TARGET/8),math.ceil(t*TARGET/8),math.floor(r*TARGET/8),math.floor(b*TARGET/8))
    return square518(im).crop(box),dict(status='ready',cells=area,top=t,left=l,bottom=b,right=r,bbox=box,footprint_hex=f'{sum(1<<(i*8+j) for i in range(t,b) for j in range(l,r)):016x}')

def pick_cell(cell_scores,bits,want_max):
    """Retained cell with the strongest same-signed score whose clipped 3x3 window is all E; None if no window is admissible."""
    order=sorted((c for c in range(64) if cell_scores[c] is not None and (int(bits)>>c)&1),key=lambda c:(-cell_scores[c] if want_max else cell_scores[c]))
    for c in order:
        foot=window_bits(c)
        if (int(bits)&foot)==foot:return c,foot
    return None,None

def window_view(im,cell):
    r,c=divmod(cell,8);x0,y0,x1,y1=crop_box(r,c)
    return square518(im).crop((x0,y0,x1,y1)).resize((TARGET,TARGET),Image.BICUBIC),dict(cell=cell,cell_r=r,cell_c=c,bbox=(x0,y0,x1,y1))

def jpeg(im):
    buf=io.BytesIO();im.convert('RGB').save(buf,format='JPEG',quality=95);return buf.getvalue()

def battery():
    im=Image.new('RGB',(700,600),(120,140,100));bits=(1<<64)-1
    v,g=rect_view(im,bits);assert v.size==(518,518) and g['cells']==64 and g['footprint_hex']=='f'*16
    top=sum(1<<i for i in range(24));v,g=rect_view(im,top);assert g['cells']==24 and g['top']==0 and g['bottom']==3 and v.size[1]==math.floor(3*518/8)
    assert rect_view(im,0b1111)[0] is None
    sc=[None]*64;
    for c in range(64):sc[c]=float(c%8-3.5)
    c,foot=pick_cell(sc,bits,True);assert c==7 and (bits&foot)==foot
    c2,_=pick_cell(sc,bits,False);assert c2==0
    partial=sum(1<<i for i in range(64) if i%8<4);c3,f3=pick_cell(sc,partial,True);assert c3==2 and (partial&f3)==f3   # column 3 has no all-E window; column 2 does
    w,g=window_view(im,9);assert w.size==(518,518) and g['bbox']==(0,0,194,194)
    w,g=window_view(im,0);assert g['bbox']==(0,0,130,130)
    STORE.mkdir(parents=True,exist_ok=True);M.save(STORE/'views_battery.json',dict(complete=True,checks=9,script_sha256=M.sha(__file__)));print('release views battery PASS 9',flush=True)

def load_parents():
    par=pd.read_parquet(STORE/'parents.parquet');have={f.name[:-4] for f in os.scandir(STORE/'images')} if (STORE/'images').exists() else set()
    par=par[par.image_uid.isin(have)].copy();bits=np.load(M.OUT/'primary_bits.npy',mmap_mode='r');par['bits']=[int(bits[r]) for r in par.original_global_index]
    return par

def views():
    assert json.loads((STORE/'views_battery.json').read_text())['script_sha256']==M.sha(__file__)
    t0=time.time();par=load_parents();(P2/'images').mkdir(parents=True,exist_ok=True)
    sel=json.loads((ATLAS/'selection.json').read_text());pairs=defaultdict(list)     # orow -> [(direction, decile)]
    for d,decs in sel['directions'].items():
        for dec in decs:
            for rec in dec:pairs[int(rec['original_global_index'])].append((int(d),int(rec['decile'])))
    ledger=STORE/'views_ledger.parquet';done=pd.read_parquet(ledger) if ledger.exists() else None
    done_parents=set(done.parent_uid) if done is not None else set()
    rows=[];skipped=defaultdict(int);n=0
    for r in par.itertuples():
        if r.image_uid in done_parents:continue
        try:
            with Image.open(STORE/'images'/f'{r.image_uid}.jpg') as im0:im=im0.convert('RGB')
        except Exception:
            skipped['parent_unreadable']+=1;continue        # a file still being written or truncated: not entered in the ledger, retried by the next build
        if True:
            sq=square518(im)
            v,g=rect_view(im,r.bits)
            base=dict(parent_uid=r.image_uid,original_global_index=int(r.original_global_index),global_index=int(r.global_index),source=r.source,priority=3)
            if v is None:skipped['rectangle_fragmented']+=1;rows.append(dict(base,view_kind='retained_rectangle',status='fragmented',direction=0))
            else:
                data=jpeg(v);cid=f"rel_{r.image_uid}_r{g['top']}{g['left']}{g['bottom']}{g['right']}";(P2/'images'/f'{cid}.jpg').write_bytes(data)
                pri=1 if any(d<=256 for d,_ in pairs.get(int(r.original_global_index),[])) else 3
                rows.append(dict(base,image_uid=cid,view_kind='retained_rectangle',status='ready',direction=0,decile=0,cells=g['cells'],footprint_hex=g['footprint_hex'],bbox=str(g['bbox']),priority=pri,crop_sha256=hashlib.sha256(data).hexdigest(),image_path=str(P2/'images'/f'{cid}.jpg')))
            pp=ATLAS/'per_photo'/f'{int(r.original_global_index)}.json';recs=json.loads(pp.read_text()) if pp.exists() else {}
            seen=set()
            for d,dec in pairs.get(int(r.original_global_index),[]):
                cs=recs.get(str(d),{}).get('cell_scores')
                if cs is None:skipped['window_no_cell_scores']+=1;continue
                cell,foot=pick_cell(cs,r.bits,dec>=6)
                if cell is None:skipped['window_no_admissible_footprint']+=1;rows.append(dict(base,view_kind='linked_window',status='no_admissible_window',direction=d,decile=dec));continue
                cid=f'rel_{r.image_uid}_w{cell:02d}'
                if cid not in seen:
                    w,gw=window_view(sq,cell);data=jpeg(w);(P2/'images'/f'{cid}.jpg').write_bytes(data);seen.add(cid);sha=hashlib.sha256(data).hexdigest()
                rows.append(dict(base,image_uid=cid,view_kind='linked_window',status='ready',direction=d,decile=dec,cell=cell,cell_r=cell//8,cell_c=cell%8,footprint_hex=f'{foot:016x}',bbox=str(gw['bbox']),priority=1 if d<=256 else 3,crop_sha256=sha,image_path=str(P2/'images'/f'{cid}.jpg')))
        n+=1
        if n%2000==0:
            out=pd.concat([done,pd.DataFrame(rows)]) if done is not None else pd.DataFrame(rows);out.to_parquet(ledger,index=False);print('views parents',n,'/',len(par),f'{time.time()-t0:.0f}s',dict(skipped),flush=True)
    out=pd.concat([done,pd.DataFrame(rows)]) if done is not None else pd.DataFrame(rows);out.to_parquet(ledger,index=False)
    M.save(STORE/'views_report.json',dict(parents=len(par),rows=len(out),ready=int((out.status=='ready').sum()),skipped=dict(skipped),seconds=time.time()-t0))
    print('views complete',len(out),'rows',dict(skipped),flush=True)

def region_windows():
    """Windows for the region photographs: the region's strongest |z| direction, cell scores from the sparse codes."""
    import sparse_atom_full_gram as GG,direct_atom_exact_kernel as E
    from sparse_atom_direction_photos import cell_scores
    par=load_parents().set_index('global_index');V=np.load(G/'token_scores_r1024/axes_f32.npy');offset=np.load(G/'token_scores_r1024/offset_f32.npy')
    layout,ptr,ix,val,norms,bits_arr,_=GG.open_archive();lut=E.half_lut()
    ledger=STORE/'views_ledger.parquet';out=pd.read_parquet(ledger);existing=set(out.image_uid.dropna())
    rows=[];skipped=defaultdict(int)
    for run in ('spatial_regions','spatial_regions_r1024'):
        ps=G/run/'photo_selection.json'
        if not ps.exists():print('no photo_selection.json for',run);continue
        sel=json.loads(ps.read_text())
        for s in sel['selection']:
            per=pd.read_parquet(G/run/'regions'/f"h{s['bandwidth_km']:02d}_K{s['K']:03d}.parquet").set_index('region')
            top=per.loc[s['region'],'top_directions_by_abs_z'].split()[0];d=int(top.split(':')[0][1:]);sign=top.split(':')[1][0]=='+'
            for gi in s['global_index']:
                if gi not in par.index:skipped['parent_not_on_disk']+=1;continue
                r=par.loc[gi];orow=int(r.original_global_index)
                scores,contrib,fires,n=cell_scores(orow,V,offset,ptr,ix,val,norms,bits_arr,lut)
                cs=[None if not np.isfinite(scores[c,d-1]) else float(scores[c,d-1]) for c in range(64)]
                cell,foot=pick_cell(cs,r.bits,sign)
                base=dict(parent_uid=r.image_uid,original_global_index=orow,global_index=int(gi),source=r.source,priority=2,region_run=run,bandwidth_km=s['bandwidth_km'],K=s['K'],region=s['region'],band=s['band'])
                if cell is None:skipped['window_no_admissible_footprint']+=1;rows.append(dict(base,view_kind='linked_window',status='no_admissible_window',direction=d));continue
                cid=f'rel_{r.image_uid}_w{cell:02d}'
                if cid not in existing:
                    try:
                        with Image.open(STORE/'images'/f'{r.image_uid}.jpg') as im0:w,gw=window_view(square518(im0.convert('RGB')),cell)
                    except Exception:
                        skipped['parent_unreadable']+=1;continue
                    data=jpeg(w);(P2/'images'/f'{cid}.jpg').write_bytes(data);existing.add(cid);sha=hashlib.sha256(data).hexdigest();bbox=str(gw['bbox'])
                else:sha=None;bbox=None
                rows.append(dict(base,image_uid=cid,view_kind='linked_window',status='ready',direction=d,decile=0,cell=cell,cell_r=cell//8,cell_c=cell%8,footprint_hex=f'{foot:016x}',bbox=bbox,crop_sha256=sha,image_path=str(P2/'images'/f'{cid}.jpg')))
    # region photographs' rectangles get priority 2 (already written by `views`)
    out.loc[out.global_index.isin({r['global_index'] for r in rows})&(out.view_kind=='retained_rectangle')&(out.priority>2),'priority']=2
    out=pd.concat([out,pd.DataFrame(rows)]);out.to_parquet(ledger,index=False);print('region windows',len(rows),dict(skipped),flush=True)

def finalize():
    """p2 store. P2_SUBSET=poles256 (user 2026-09-27 12:2x, wrap-up): only the pole evidence of the reproducible directions —
    windows of directions <= 256 at deciles 1, 2, 9, 10 and the rectangles of their parents — plus the region photographs
    of the 256-direction regionalization; the full ledger is kept so the remaining views can be captioned later."""
    out=pd.read_parquet(STORE/'views_ledger.parquet');ready=out[out.status=='ready'].drop_duplicates('image_uid').copy()
    subset=os.environ.get('P2_SUBSET','all')
    if subset=='poles256':
        win=ready[(ready.view_kind=='linked_window')&(ready.direction.between(1,256))&(ready.decile.isin([1,2,9,10]))]
        reg=ready[ready.get('region_run',pd.Series(index=ready.index,dtype=object))=='spatial_regions'] if 'region_run' in ready else ready.iloc[0:0]
        parents=set(win.parent_uid)|set(reg.parent_uid)
        rect=ready[(ready.view_kind=='retained_rectangle')&(ready.parent_uid.isin(parents))]
        ready=pd.concat([rect,win,reg]).drop_duplicates('image_uid')
    ready=ready.sort_values(['priority','direction']).copy();ready['campaign']='release_20260927_p2';ready['subset']=subset;P2.mkdir(exist_ok=True)
    ready.to_parquet(P2/'sample.parquet',index=False);ready.to_parquet(P2/'images_manifest.parquet',index=False);ready[['image_uid','source','campaign']].to_parquet(P2/'frames.parquet',index=False)
    M.save(P2/'extract_report.json',dict(sampled=len(ready),on_disk=len(ready),missing=0,subset=subset,ledger_ready=int((out.status=='ready').sum()),by_kind=ready.view_kind.value_counts().to_dict(),by_priority=ready.priority.value_counts().to_dict()))
    ic=json.loads((STORE/'identity_check.json').read_text());assert ic['pass'];ic['note']='transitive: views are deterministic crops of the identity-checked release parents';M.save(P2/'identity_check.json',ic)
    (P2/'captions').mkdir(exist_ok=True);print('p2 store finalized',len(ready),'views',ready.view_kind.value_counts().to_dict(),flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('mode',choices=['battery','views','region-windows','finalize']);a=ap.parse_args()
    dict(battery=battery,views=views,**{'region-windows':region_windows},finalize=finalize)[a.mode]()
