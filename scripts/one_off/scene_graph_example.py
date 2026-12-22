#!/usr/bin/env python3
"""Render one assembled scene graph from the campaign smoke: parts overlay, the graph drawn on the photo (nodes at part
centroids; touches, occludes, strongest attention and nearer-than edges), and a node legend. Picks a streetscape:
road + building terms among its depth-3 parts and the widest metric/rough depth range."""
import sys,json;from pathlib import Path;import numpy as np,pandas as pd
sys.path[:0]=['/home/jubooz/landscape_signatures/graph_pipeline/attention_lane','/home/jubooz/landscape_signatures/scripts/archive_ingestion']
import corpus_pass as CP,extract_vitl_patch_stream as X
from PIL import Image,ImageDraw,ImageFont
SM=Path('/home/jubooz/landscape_signatures/graph_pipeline/outputs_v2_vitl/attention_lane/scene_graph_campaign/smoke');st='fov90__corrected-google-000001';OUT=SM/'example';LAYER=int(sys.argv[1]) if len(sys.argv)>1 else 12
v=pd.read_parquet('/home/jubooz/landscape_signatures/graph_pipeline/outputs_v2_vitl/region_terms/vocabulary.parquet').term.tolist()
n=pd.read_parquet(SM/f'graphs/{st}.nodes.parquet');e=pd.read_parquet(SM/f'graphs/{st}.edges.parquet');s=pd.read_parquet(SM/f'graphs/{st}.scenes.parquet')
d3=n[(n.layer==12)&(n.depth==3)&(n.exists==True)].copy()   # scene choice fixed on layer 12
def tl(t,k=3):return [v[int(x.split(':')[0])] for x in (t or '').split()[:k]]
d3['t']=d3['terms_measured.templated'].map(lambda t:' '.join(tl(t,5)))
def pick(g):
    t=' '.join(g.t);road=any(w in t for w in ('road','street','asphalt','lane','sidewalk'));bld=any(w in t for w in ('building','house','facade','roof','window','apartment'));sky='sky' in t
    dd=g.dist_m[g.dist_tier.isin(['metric','rough'])];rng=(dd.max()/max(dd.min(),0.5)) if len(dd)>2 else 0
    return (road+bld+sky)*10+min(rng,20)
gi=int(d3.groupby('global_index').apply(pick).idxmax())
sc=s[s.global_index==gi].iloc[0];nodes=n[(n.global_index==gi)&(n.layer==LAYER)&(n.exists==True)].sort_values('heap_id');edges=e[(e.global_index==gi)&(e.layer==LAYER)]
z=np.load(SM/f'store/{st}.npz');ar=int(np.flatnonzero(z['global_index']==gi)[0]);slot=z['labels'][ar,[6,12,18,24].index(LAYER)]
tar=X.resolve_tar(st);q,stop=CP.prefetch_tar(tar,{X.member_name(sc.sample_key,sc.image_type):0},depth=2);chw=None
while True:
    it=q.get()
    if it is None:break
    chw=it[1]
S=2;W0=518*S;cmap=[(230,25,75),(60,180,75),(255,225,25),(0,130,200),(245,130,48),(145,30,180),(70,240,240),(240,50,230)]
base=Image.fromarray(chw.transpose(1,2,0)).resize((W0,W0),Image.BICUBIC)
lab=np.where(slot==255,-1,slot.astype(int));E=(CP.EDGES*S).astype(int)
ov=np.asarray(base).astype(np.float32).copy()
for p in range(1089):
    y,x=divmod(p,33);blk=ov[E[y]:E[y+1],E[x]:E[x+1]]
    if lab[p]>=0:ov[E[y]:E[y+1],E[x]:E[x+1]]=0.6*blk+0.4*np.array(cmap[lab[p]])
    else:ov[E[y]:E[y+1],E[x]:E[x+1]]=0.3*blk
parts=Image.fromarray(np.clip(ov,0,255).astype(np.uint8))
# part boundaries
dr=ImageDraw.Draw(parts);L2=lab.reshape(33,33)
for y in range(33):
    for x in range(33):
        if x<32 and L2[y,x]!=L2[y,x+1]:dr.line([(E[x+1],E[y]),(E[x+1],E[y+1])],fill=(255,255,255),width=2)
        if y<32 and L2[y,x]!=L2[y+1,x]:dr.line([(E[x],E[y+1]),(E[x+1],E[y+1])],fill=(255,255,255),width=2)
try:F=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf',22);Fs=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',19)
except Exception:F=Fs=ImageFont.load_default()
# graph on the photo (dimmed)
g=Image.fromarray((np.asarray(base).astype(np.float32)*0.45).astype(np.uint8));dg=ImageDraw.Draw(g)
pos={int(r.heap_id)-7:((r.centroid_col+0.5)*W0/33,(r.centroid_row+0.5)*W0/33) for _,r in nodes.iterrows()}
def arrow(d,a,b,col,w):
    (x0,y0),(x1,y1)=a,b;vx,vy=x1-x0,y1-y0;L=max((vx*vx+vy*vy)**.5,1);ux,uy=vx/L,vy/L;x0+=ux*34;y0+=uy*34;x1-=ux*34;y1-=uy*34
    d.line([(x0,y0),(x1,y1)],fill=col,width=w);d.polygon([(x1,y1),(x1-ux*18-uy*9,y1-uy*18+ux*9),(x1-ux*18+uy*9,y1-uy*18-ux*9)],fill=col)
sel=[]
amax=float(np.nanmax(edges[['attention_a_to_b','attention_b_to_a']].to_numpy()))
for _,r in edges.sort_values('attention_a_to_b').iterrows():   # all 28 pairs: line width and brightness by mutual attention
    a,b=int(r.node_a)-7,int(r.node_b)-7
    if a not in pos or b not in pos:continue
    m=(r.attention_a_to_b+r.attention_b_to_a)/2;w=1+int(9*m/amax);c=int(90+165*m/amax)
    occ=r.occludes in ('a_occludes_b','b_occludes_a')
    if occ:
        src,dst=(a,b) if r.occludes=='a_occludes_b' else (b,a);arrow(dg,pos[src],pos[dst],(255,70,70),max(w,3))
    else:dg.line([pos[a],pos[b]],fill=(c,c,min(255,c+60)),width=w)
    sel.append((f'n{a}',f'n{b}',round(r.attention_a_to_b,3),round(r.attention_b_to_a,3),bool(r.touches),int(r.shared_boundary_4c),round(r.semantic_cos,3),r.relative_depth,r.occludes))
for j,(x,y) in pos.items():
    r_=nodes[nodes.heap_id==j+7].iloc[0];dg.ellipse([x-30,y-30,x+30,y+30],fill=cmap[j],outline=(255,255,255),width=3);dg.text((x-14,y-13),f'n{j}',fill=(0,0,0),font=F)
    d=('—' if pd.isna(r_.dist_m) else f'{r_.dist_m:.0f} m');dg.text((x-40,y+32),d,fill=(255,255,255),font=Fs)
# legend panel
leg=Image.new('RGB',(900,W0),(20,20,20));dl=ImageDraw.Draw(leg);y=14
dl.text((14,y),f'scene {gi} · {sc.source} · E {sc.E}/64 · U {sc.U} · layer {LAYER}, depth 3',fill=(230,230,230),font=F);y+=40
for _,r in nodes.iterrows():
    j=int(r.heap_id)-7;dl.rectangle([14,y+4,36,y+26],fill=cmap[j]);d=('no depth' if pd.isna(r.dist_m) else f'{r.dist_m:.1f} m {r.dist_tier}')
    dl.text((46,y),f'n{j} (group {int(r.group_d2)}/{int(r.group_d1)})  {int(r.patches)} patches · {d} · leakage {r.nonE_attention_share:.3f}',fill=(230,230,230),font=Fs);y+=24
    dl.text((46,y),'terms: '+' · '.join(tl(r['terms_measured.templated'],3)),fill=(180,220,180),font=Fs);y+=24
    dl.text((46,y),'atoms: '+' '.join(a.split(':')[0] for a in r.atoms.split()[:4])+f'   landscape {r.mass_landscape:.2f} / capture {r.mass_capture:.2f}',fill=(170,170,200),font=Fs);y+=34
dl.text((14,y),f'complete graph: all {len(sel)} node pairs drawn',fill=(230,230,230),font=Fs);y+=24
dl.text((14,y),'line width / brightness = mutual attention between the two parts',fill=(170,170,230),font=Fs);y+=24
dl.text((14,y),'red arrow = the pair occludes (touching, nearer beyond the 1.25 band)',fill=(255,90,90),font=Fs);y+=24
dl.text((14,y),'every edge also stores: touching & boundary length, semantic cosine,',fill=(200,200,200),font=Fs);y+=24
dl.text((14,y),'shared atoms, left/right, relative depth (see edges CSV)',fill=(200,200,200),font=Fs)
out=Image.new('RGB',(W0*2+900+20,W0),(0,0,0));out.paste(parts,(0,0));out.paste(g,(W0+10,0));out.paste(leg,(2*W0+20,0));out.save(OUT/f'scene_graph_example_L{LAYER}.jpg',quality=88)
pd.DataFrame(sel,columns=['a','b','attention_a_to_b','attention_b_to_a','touches','shared_boundary','semantic_cos','relative_depth','occludes']).to_csv(OUT/f'edges_L{LAYER}.csv',index=False)
print(json.dumps(dict(layer=LAYER,nodes=int(len(nodes)),global_index=gi,source=sc.source,E=int(sc.E),U=int(sc.U),edges_L12=len(edges),drawn=len(sel))))
for _,r in nodes.iterrows():print(f"n{int(r.heap_id)-7}",None if pd.isna(r.dist_m) else round(r.dist_m,1),r.dist_tier,tl(r['terms_measured.templated'],3))

