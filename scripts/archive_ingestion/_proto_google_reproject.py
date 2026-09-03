"""Prototype: correct rectilinear reprojection for Google equirectangular panoramas.
Re-downloads the source pano (the stored 518 crop is lossy) and compares the OLD crop logic
(fov_x=90 square on a 2048-downscaled equirect) vs a corrected reprojection."""
import os, math, io
os.environ.setdefault("OMP_NUM_THREADS","4")
import numpy as np, asyncio, aiohttp
from PIL import Image
from equilib import Equi2Pers
from streetlevel import streetview
from streetlevel.dataclasses import Tile
import streetlevel.streetview.streetview as sv_internal
import itertools
import pandas as pd

UA={"User-Agent":"Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0 Safari/537.36",
    "Referer":"https://www.google.com/maps"}

async def _get_equi(pano, zoom):
    async with aiohttp.ClientSession(headers=UA) as s:
        return await streetview.get_panorama_async(pano, s, zoom=zoom)
def get_equi(pano, zoom):
    return asyncio.get_event_loop().run_until_complete(_get_equi(pano, zoom))

# Monkeypatch Google tile endpoint (default cbk0.google.com now 403s) -> modern tiles API.
def _patched_generate_tile_list(pano, zoom):
    img_size=pano.image_sizes[zoom]; tw=pano.tile_size.x; th=pano.tile_size.y
    cols=math.ceil(img_size.x/tw); rows=math.ceil(img_size.y/th)
    URL='https://streetviewpixels-pa.googleapis.com/v1/tile?cb_client=maps_sv.tactile&panoid={0}&x={1}&y={2}&zoom={3}&nbt=1&fover=2'
    return [Tile(x,y,URL.format(pano.id,x,y,zoom)) for x,y in itertools.product(range(cols),range(rows))]
sv_internal._generate_tile_list=_patched_generate_tile_list

OUT="graph_pipeline/outputs/crop_audit"
OUT_SIZE=518
YAWS={"0_180":(0.0,math.pi),"90_270":(math.pi/2,3*math.pi/2)}

def old_crop(equi, yaw):
    """Reproduce the stored crop: downscale >2048 to 2048x1024, fov_x=90 square."""
    e=equi
    if e.width>2048: e=e.resize((2048,1024),Image.Resampling.LANCZOS)
    arr=np.transpose(np.array(e.convert("RGB")),(2,0,1))
    p=Equi2Pers(height=OUT_SIZE,width=OUT_SIZE,fov_x=90)(arr,rots={'roll':0,'pitch':0,'yaw':yaw})
    return Image.fromarray(np.transpose(p,(1,2,0)).astype('uint8'))

def new_crop(equi, yaw, fov=73.0):
    """Corrected: full-res equirect, saner FOV, no forced downscale."""
    arr=np.transpose(np.array(equi.convert("RGB")),(2,0,1))
    p=Equi2Pers(height=OUT_SIZE,width=OUT_SIZE,fov_x=fov)(arr,rots={'roll':0,'pitch':0,'yaw':yaw})
    return Image.fromarray(np.transpose(p,(1,2,0)).astype('uint8'))

def resolve_by_coords(pid, lat, lon):
    """by-id is broken in this streetlevel; resolve via exact stored coords, then match the
    stored pano_id among current+historical panos at that spot."""
    p=streetview.find_panorama(lat,lon)
    if not p: return None,'not_found'
    cands=[p]+list(getattr(p,'historical',None) or [])
    for c in cands:
        if c.id==pid: return c,'id_match'
    return p,'coord_default'   # fallback: closest current pano (different id)

def main():
    m=pd.read_parquet('graph_pipeline/outputs/manifest.parquet',columns=['source','suffix','pano_id','lat','lon'])
    g=m[m.source=='google'].drop_duplicates('pano_id')
    picks=g.sample(6,random_state=1)
    rows=[]; match_stats={}
    for _,r in picks.iterrows():
        pid=r.pano_id; suf=r.suffix
        try:
            pano,how=resolve_by_coords(pid,r.lat,r.lon)
            match_stats[how]=match_stats.get(how,0)+1
            if not pano: print('no pano',pid); continue
            zoom=min(3,len(pano.image_sizes)-1)
            equi=get_equi(pano,zoom)
            if equi.width!=2*equi.height: print('not equirect',pid,equi.size); continue
            print(f'  resolve={how} date={pano.date}')
        except Exception as e:
            print('ERR',pid,type(e).__name__,str(e)[:60]); continue
        ya,yb=YAWS[suf]
        rows.append((pid,suf,equi.size,old_crop(equi,ya),new_crop(equi,ya),old_crop(equi,yb),new_crop(equi,yb)))
        print(f'ok {pid} {suf} src={equi.size}')
    if not rows: print('no rows'); return
    c=OUT_SIZE
    M=Image.new("RGB",(c*2,c*len(rows)*2),(15,15,15))
    y=0
    for pid,suf,sz,oa,na,ob,nb in rows:
        M.paste(oa,(0,y)); M.paste(na,(c,y)); y+=c
        M.paste(ob,(0,y)); M.paste(nb,(c,y)); y+=c
    M.save(f"{OUT}/google_before_after.jpg",quality=90)
    print("wrote google_before_after.jpg (left=OLD fov90, right=NEW fov73)")
    print("resolve stats:",match_stats)

if __name__=="__main__": main()
