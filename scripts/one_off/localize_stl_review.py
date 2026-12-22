#!/usr/bin/env python
"""Render 12 explicitly selected review examples with their stored 8x8 atom activation.

This is an identity-checked rendering of existing codes, not a new feature measurement
or a semantic admission. Fixed first review: STL 12,32,33,35, each first region candidate,
three largest illustrated in-type firing examples. Selection followed whole-image review;
it is intentionally illustrative, not a representative sample or validation set.
Uses canonical tar pixels and the production centered square518 transform. The layer is
regional support, not segmentation. No invalid seed_stable flag is read.
"""
import json
from pathlib import Path
import sys
import time
import numpy as np
import pandas as pd
from scipy import sparse
from PIL import Image,ImageDraw

REPO=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(REPO/'graph_pipeline'));sys.path.insert(0,str(Path(__file__).parent))
from explanatory_axes import cli as A
from run_stl_visual_features import selected_rows
from s37c_region_crop_select import square518
import corpus_tars

ROOT=REPO/'graph_pipeline/outputs_v2_7b/stl_visual_features_20260923'
PATCH=REPO/'graph_pipeline/outputs_v2_vitl/region_sae/lattice8_vitl_m32768_k64_s0_conv'
OUT=ROOT/'localization_review'


def grid_box(i,size=518):
    r,c=divmod(i,8);return tuple(round(v*size/8) for v in (c,r,c+1,r+1))


def main():
    assert grid_box(0)==(0,0,65,65) and grid_box(7)==(453,0,518,65)
    assert grid_box(56)==(0,453,65,518) and grid_box(63)==(453,453,518,518)
    OUT.mkdir(exist_ok=True);meta=json.loads((PATCH/'score_meta.json').read_text());assert meta['complete']
    p=pd.read_parquet(ROOT/'photo_selections.parquet');pool=pd.read_parquet(ROOT/'pool.parquet')
    p=p[p.card_type.isin([12,32,33,35]) & (p.feature>=32943)&(p.group=='Firing within this STL type')].copy()
    p['atom']=p.feature-32943
    p=p.merge(pool[['image_uid','native_7b_row']],on='image_uid',validate='many_to_one')
    unique=p.drop_duplicates('image_uid')
    man=selected_rows(REPO/'graph_pipeline/outputs_v2_7b/manifest.parquet',unique.native_7b_row.to_numpy(),['global_index','image_uid','embedding_file','row_index_in_file','sample_key','image_type'])
    assert np.array_equal(man.image_uid.to_numpy(),unique.image_uid.to_numpy()) and np.array_equal(man.global_index.to_numpy(),unique.native_7b_row.to_numpy())
    p=p.merge(man,on='image_uid',validate='many_to_one');p['stem']=p.embedding_file.str.removesuffix('.pt')
    codes=sparse.load_npz(ROOT/'region_codes.npz');lookup=pd.Series(np.arange(len(pool)),index=pool.image_uid)
    paths=[Path(__file__),ROOT/'photo_selections.parquet',ROOT/'region_codes.npz',ROOT/'pool.parquet',PATCH/'score_meta.json',Path(corpus_tars.__file__),REPO/'graph_pipeline/s37c_region_crop_select.py']
    identities={str(f):A.identity(f) for f in paths};key=A.digest(identities)
    receipt=OUT/'done.json'
    if receipt.exists():
        old=json.loads(receipt.read_text());assert old['key']==key
        for path,i in old['products'].items():assert A.identity(path)==i
        print('Verified existing localization review');return
    t=time.perf_counter();records=[];cards=[];products=[]
    for stem,group in p.groupby('stem',sort=True):
        code_path=PATCH/'codes'/(stem+'.codes.npz');index_path=PATCH/'codes'/(stem+'.global_index.npy')
        gi=np.load(index_path);z=np.load(code_path);ip=z['indptr'];indices=z['indices'];data=z['data']
        for row in group.itertuples(index=False):
            local=int(row.row_index_in_file);atom=int(row.atom);assert int(gi[local])==int(row.native_7b_row)
            grid=np.zeros(64,np.float32)
            for region in range(64):
                a,b=ip[local*64+region:local*64+region+2];ii=indices[a:b];vv=data[a:b];hit=ii==atom
                assert hit.sum()<=1
                if hit.any():grid[region]=float(vv[hit][0])
            expected=float(codes[int(lookup[row.image_uid]),atom]);assert abs(float(grid.max())-expected)<1e-6
            resolved=corpus_tars.resolve(row.embedding_file)
            tar,tar_path,tar_status=corpus_tars.open_tar(embedding_file=row.embedding_file)
            with tar:
                member=corpus_tars.member_name(row);fh=tar.extractfile(member)
                assert fh is not None
                with Image.open(fh) as im:base=square518(im.convert('RGB'))
            overlay=base.convert('RGBA');layer=Image.new('RGBA',overlay.size,(0,0,0,0));draw=ImageDraw.Draw(layer)
            mx=max(float(grid.max()),1e-12)
            for i,value in enumerate(grid):
                if value>0:draw.rectangle(grid_box(i),fill=(255,32,0,int(170*float(value)/mx)),outline=(255,240,0,150))
            overlay=Image.alpha_composite(overlay,layer).convert('RGB')
            panel=Image.new('RGB',(1036,578),'white');panel.paste(base,(0,60));panel.paste(overlay,(518,60));d=ImageDraw.Draw(panel)
            d.text((12,8),f'STL {row.card_type} | region atom {atom} | {row.source} | max={mx:.5f} | cell={int(grid.argmax())}',fill='black')
            d.text((12,29),'Canonical centered 518 crop | 8x8 regional support, within-image colour scale; not segmentation',fill='black')
            name=f't{row.card_type}-a{atom}-{row.image_uid}.jpg';dest=OUT/name;panel.save(dest,quality=89);products.append(dest)
            cards.append(f'<figure><img src="{name}"><figcaption>STL {row.card_type}; atom {atom}; {row.source}; max {mx:.5f}</figcaption></figure>')
            records.append({'image_uid':row.image_uid,'native_row':int(row.native_7b_row),'stem':stem,'local_row':local,'member':member,'atom':atom,'stl_type':int(row.stl_type),'card_type':int(row.card_type),'source':row.source,'grid':grid.tolist(),'max':mx,'argmax':int(grid.argmax()),'frame_max_agrees':True,'canonical_resolution':str(resolved),'code_identity':A.identity(code_path,False),'global_index_identity':A.identity(index_path)})
        z.close()
    page='<html><head><meta charset="utf-8"><title>STL regional activation review</title><style>body{font:16px system-ui;max-width:1100px;margin:30px auto}img{width:100%}figure{margin:24px 0}</style></head><body><h1>Where the regional atoms fire</h1><p>12 deliberately selected examples for photographic review. Exact current stored codes; canonical image pixels, centered 518 crop. Colour is scaled within each image. Activation supports are not object masks or naming evidence.</p>'+''.join(cards)+'</body></html>'
    (OUT/'index.html').write_text(page);A.atomic_json(OUT/'examples.json',{'examples':records,'compute_seconds':time.perf_counter()-t,'orientation_checks':4,'all_maxima_match':True});products += [OUT/'index.html',OUT/'examples.json']
    A.atomic_json(receipt,{'key':key,'inputs':identities,'products':{str(f):A.identity(f) for f in products}})
    print(json.dumps({'examples':len(records),'seconds':time.perf_counter()-t,'out':str(OUT)}),flush=True)


if __name__=='__main__':main()
