"""Bing fix: cube side faces are already rectilinear 90deg views. Take the two side faces for
the suffix's yaw pair and center-crop to ~72deg -> clean. Compare vs the OLD broken
cube2equi(horizon)->equi2pers. Bing by-id works; tiles need a browser UA."""
import os, math, asyncio, aiohttp
os.environ.setdefault("OMP_NUM_THREADS","4")
import numpy as np, pandas as pd
from PIL import Image
from equilib import Equi2Pers
import equilib
from streetlevel import streetside
OUT="graph_pipeline/outputs/crop_audit"; OUT_SIZE=518
YAWS={"0_180":(0.0,math.pi),"90_270":(math.pi/2,3*math.pi/2)}
SIDE={"0_180":(0,2),"90_270":(1,3)}

def old_from_cube(cube, yaw):
    arr=np.transpose(np.array(cube.convert('RGB')),(2,0,1))
    equi=equilib.cube2equi(arr, cube_format='horizon', height=1024, width=2048)
    e=Image.fromarray(np.transpose(equi,(1,2,0)).astype('uint8'))
    a2=np.transpose(np.array(e),(2,0,1))
    p=Equi2Pers(height=OUT_SIZE,width=OUT_SIZE,fov_x=90)(a2,rots={'roll':0,'pitch':0,'yaw':yaw})
    return Image.fromarray(np.transpose(p,(1,2,0)).astype('uint8'))

def face_crop(cube, idx, fov=72.0):
    """Side face idx (1024^2, 90deg FOV) -> center-crop to fov -> 518^2."""
    f=cube.crop((idx*1024,0,(idx+1)*1024,1024))
    frac=math.tan(math.radians(fov/2))/math.tan(math.radians(45.0))
    s=int(round(1024*frac)); l=(1024-s)//2
    return f.crop((l,l,l+s,l+s)).resize((OUT_SIZE,OUT_SIZE))

def main():
    m=pd.read_parquet('graph_pipeline/outputs/manifest.parquet',columns=['source','suffix','pano_id','lat','lon'])
    b=m[(m.source=='bing')&(m.suffix=='90_270')].drop_duplicates('pano_id').sample(6,random_state=3)
    rows=[]
    for _,r in b.iterrows():
        pid=int(float(r.pano_id))
        try:
            p=streetside.find_panorama_by_id(pid)
            if not p:
                ps=streetside.find_panoramas(r.lat,r.lon); p=ps[0] if ps else None
            if not p: print('no pano',pid); continue
            cube=streetside.get_panorama(p,zoom=min(2,p.max_zoom))
            if abs(cube.width/cube.height-6)>0.1: print('not cube',pid,cube.size); continue
        except Exception as e: print('ERR',pid,type(e).__name__,str(e)[:50]); continue
        suf=r.suffix; ya,yb=YAWS[suf]; ia,ib=SIDE[suf]
        rows.append((old_from_cube(cube,ya),face_crop(cube,ia),old_from_cube(cube,yb),face_crop(cube,ib)))
        print('ok',pid,suf)
        if len(rows)>=6: break
    if not rows: print('no rows'); return
    c=OUT_SIZE; M=Image.new("RGB",(c*2,c*len(rows)*2),(15,15,15)); y=0
    for oa,na,ob,nb in rows:
        M.paste(oa,(0,y)); M.paste(na,(c,y)); y+=c
        M.paste(ob,(0,y)); M.paste(nb,(c,y)); y+=c
    M.save(f"{OUT}/bing_before_after.jpg",quality=90)
    print("wrote bing_before_after.jpg (left=OLD cube2equi garbage, right=NEW side-face)")

if __name__=="__main__": main()
