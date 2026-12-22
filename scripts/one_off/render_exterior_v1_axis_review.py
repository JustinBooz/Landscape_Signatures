#!/usr/bin/env python3
"""Illustrate masked ViT-L axis poles with exact original photographs and retained-cell view."""
import hashlib,html,io,json,sys
from collections import defaultdict
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
from PIL import Image,ImageDraw,ImageFont
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'graph_pipeline'),str(ROOT/'scripts/one_off')]
from explanatory_axes import cli as A
import corpus_tars
from s37c_region_crop_select import square518
import build_exterior_mask_v1 as M
AX=ROOT/'graph_pipeline/outputs_v2_vitl_exterior_v1_geometry/explanatory_axes_20260925'
OUT=AX/'photographic_review_k16'
MAN=ROOT/'graph_pipeline/outputs_v2_vitl_iso/manifest.parquet'

def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(8<<20),b''):h.update(b)
    return h.hexdigest()

def mark(im,bits):
    im=square518(im.convert('RGB'))
    overlay=Image.new('RGBA',(518,518),(0,0,0,0))
    from PIL import ImageDraw
    d=ImageDraw.Draw(overlay)
    for i in range(64):
        if (int(bits)>>i)&1:continue
        r,c=divmod(i,8)
        x0=int(np.floor(c*518/8));x1=int(np.ceil((c+1)*518/8))
        y0=int(np.floor(r*518/8));y1=int(np.ceil((r+1)*518/8))
        d.rectangle((x0,y0,x1,y1),fill=(11,27,21,220))
    return Image.alpha_composite(im.convert('RGBA'),overlay).convert('RGB')

def main():
    A.certificate();A.require_stage(AX,'semantic_k16')
    report=json.loads((AX/'axes_k16.json').read_text())
    assert report['rank']==16
    path=OUT/'complete.json'
    if path.exists():
        d=json.loads(path.read_text())
        for p,h in d['products'].items():assert sha(p)==h
        print('axis photo review checkpoint verified');return
    rows=report['frames']['semantic']['poles']['test']
    uids=set()
    for row in rows:
        for side in ['positive','negative']:
            uids.update(row['poles'].get(side,{}).get('exemplar_uids',[])[:8])
    assert 0<len(uids)<=256
    # Exact UID-to-original-row match; the compact geometry row is never used to index the mask.
    t=pq.read_table(MAN,columns=['image_uid','global_index','embedding_file','sample_key','image_type','source'],filters=[('image_uid','in',sorted(uids))]).to_pandas()
    assert t.image_uid.is_unique and set(t.image_uid)==uids
    groups=defaultdict(list)
    for r in t.itertuples():groups[r.embedding_file].append(r)
    bits=np.load(M.OUT/'primary_bits.npy',mmap_mode='r')
    OUT.mkdir(exist_ok=True,parents=True);(OUT/'images').mkdir(exist_ok=True)
    photos={}
    for n,(file,wantedrows) in enumerate(sorted(groups.items()),1):
        wants={corpus_tars.member_name(r):r for r in wantedrows}
        archive,archive_path,status=corpus_tars.open_tar(embedding_file=file)
        with archive:
            for member in archive:
                if member.name not in wants:continue
                r=wants.pop(member.name)
                raw=archive.extractfile(member).read()
                with Image.open(io.BytesIO(raw)) as im:
                    original=square518(im.convert('RGB'))
                    masked=mark(im,bits[int(r.global_index)])
                    original.save(OUT/'images'/f'{r.image_uid}_original.jpg',quality=93)
                    masked.save(OUT/'images'/f'{r.image_uid}_retained.jpg',quality=93)
                photos[r.image_uid]=dict(original_global_index=int(r.global_index),source=r.source,
                    archive=str(archive_path),member=member.name,member_sha256=hashlib.sha256(raw).hexdigest(),
                    resolver=status,retained_cells=int(int(bits[int(r.global_index)]).bit_count()))
                if not wants:break
        assert not wants,(file,list(wants)[:5]);print('axis photos',n,'/',len(groups),flush=True)
    cards=[]
    for row in rows:
        contact=Image.new('RGB',(4*256,4*282),'white')
        draw=ImageDraw.Draw(contact)
        for si,side in enumerate(['positive','negative']):
            for j,u in enumerate(row['poles'].get(side,{}).get('exemplar_uids',[])[:8]):
                x=(j%4)*256;y=(si*2+j//4)*282
                with Image.open(OUT/'images'/f'{u}_retained.jpg') as im:
                    contact.paste(im.resize((252,252)),(x+2,y+2))
                draw.text((x+5,y+256),f'{side} {j+1}: {photos[u]["source"]}',fill='#17251c',font=ImageFont.load_default())
        contact.save(OUT/f'axis_{row["axis"]+1:02d}_contact.jpg',quality=88)
        sections=[]
        for side in ['positive','negative']:
            p=row['poles'].get(side,{})
            words=' · '.join(v['term'] for v in p.get('terms',[]))
            imgs=''.join(f'<figure><img src="images/{u}_original.jpg"><img src="images/{u}_retained.jpg"><figcaption>{html.escape(photos[u]["source"])} · {photos[u]["retained_cells"]}/64 kept · original row {photos[u]["original_global_index"]}</figcaption></figure>' for u in p.get('exemplar_uids',[])[:8])
            sections.append(f'<section><h3>{side}: {html.escape(words)}</h3>{imgs}</section>')
        cards.append(f'<article id="axis-{row["axis"]}"><h2>Axis {row["axis"]+1:02d}</h2><div class="pair">{"".join(sections)}</div></article>')
    head='<html><meta charset="utf-8"><title>Masked ViT-L axis photo review</title><style>body{font:15px system-ui;background:#f4f2ec;color:#1c2d24;max-width:1450px;margin:24px auto;padding:12px}article{background:white;margin:20px 0;padding:20px}.pair{display:grid;grid-template-columns:1fr 1fr;gap:18px}section{min-width:0}figure{margin:12px 0;display:grid;grid-template-columns:1fr 1fr;gap:6px}img{width:100%}figcaption{font-size:12px;grid-column:span 2}@media(max-width:750px){.pair{grid-template-columns:1fr}}</style><h1>Masked ViT-L K16 axis review</h1><p>All eight frozen held-out photographs per pole. Each pair shows the exact canonical photograph and the 8×8 retained-cell view used for pooling. Terms are measured caption words; visual names require review. Dark cells were excluded from pooling, though regional tokens can still carry wider image context.</p>'
    (OUT/'index.html').write_text(head+''.join(cards)+'</html>')
    (OUT/'review.json').write_text(json.dumps(dict(axes=rows,photos=photos,mask_receipt_sha256=sha(M.OUT/'complete.json'),axis_report_sha256=sha(AX/'axes_k16.json')),indent=2)+'\n')
    products=[OUT/'index.html',OUT/'review.json',*sorted(OUT.glob('axis_*_contact.jpg'))]
    assert len(products)==18
    (OUT/'complete.json').write_text(json.dumps(dict(complete=True,axes=16,photographs=len(photos),products={str(p):sha(p) for p in products},script_sha256=sha(__file__)),indent=2)+'\n')
    print('axis photo review ready',OUT,flush=True)
if __name__=='__main__':main()
