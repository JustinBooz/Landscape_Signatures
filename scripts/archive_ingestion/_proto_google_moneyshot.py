"""Real stored crop (BEFORE) vs corrected reprojection (AFTER) for the exact axis01+
'rural wilderness' Google images the user flagged."""
import os, math, asyncio, aiohttp
os.environ.setdefault("OMP_NUM_THREADS","4")
import numpy as np, pandas as pd
from PIL import Image
from equilib import Equi2Pers
from streetlevel import streetview
from streetlevel.dataclasses import Tile
import streetlevel.streetview.streetview as sv_internal
import itertools
OUT="graph_pipeline/outputs/crop_audit"; IMG="graph_pipeline/outputs/archetype_images"; OUT_SIZE=518
YAWS={"0_180":(0.0,math.pi),"90_270":(math.pi/2,3*math.pi/2)}
UA={"User-Agent":"Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0 Safari/537.36","Referer":"https://www.google.com/maps"}
def _p(pano,zoom):
    s=pano.image_sizes[zoom]; tw=pano.tile_size.x; th=pano.tile_size.y
    U='https://streetviewpixels-pa.googleapis.com/v1/tile?cb_client=maps_sv.tactile&panoid={0}&x={1}&y={2}&zoom={3}&nbt=1&fover=2'
    return [Tile(x,y,U.format(pano.id,x,y,zoom)) for x,y in itertools.product(range(math.ceil(s.x/tw)),range(math.ceil(s.y/th)))]
sv_internal._generate_tile_list=_p
async def _ge(pano,zoom):
    async with aiohttp.ClientSession(headers=UA) as s: return await streetview.get_panorama_async(pano,s,zoom=zoom)
def get_equi(pano,zoom): return asyncio.get_event_loop().run_until_complete(_ge(pano,zoom))
def reproj(equi,yaw,fov=72.0):
    arr=np.transpose(np.array(equi.convert("RGB")),(2,0,1))
    p=Equi2Pers(height=OUT_SIZE,width=OUT_SIZE,fov_x=fov)(arr,rots={'roll':0,'pitch':0,'yaw':yaw})
    return Image.fromarray(np.transpose(p,(1,2,0)).astype('uint8'))
def resolve(pid,lat,lon):
    p=streetview.find_panorama(lat,lon)
    if not p: return None
    for c in [p]+list(getattr(p,'historical',None) or []):
        if c.id==pid: return c
    return None  # only exact matches for the money shot

def main():
    s=pd.read_parquet('graph_pipeline/outputs/archetype_samples.parquet')
    gi=s[s.archetype_id=='axis01+']['global_index'].astype(int).tolist()
    m=pd.read_parquet('graph_pipeline/outputs/manifest.parquet',columns=['global_index','source','suffix','pano_id','lat','lon'])
    mm=m[(m.global_index.isin(gi))&(m.source=='google')]
    rows=[]
    for _,r in mm.iterrows():
        stored=f"{IMG}/{int(r.global_index)}.jpg"
        if not os.path.exists(stored): continue
        pano=resolve(r.pano_id,r.lat,r.lon)
        if not pano: print('unresolved',r.pano_id); continue
        try:
            equi=get_equi(pano,min(3,len(pano.image_sizes)-1))
        except Exception as e: print('dlfail',r.pano_id,str(e)[:40]); continue
        before=Image.open(stored).convert('RGB').resize((OUT_SIZE,OUT_SIZE))
        # which yaw did this row use? img1 vs img2 unknown from cache name; render both, pick the
        # one whose content best matches stored (max correlation) as the AFTER.
        ya,yb=YAWS[r.suffix]
        cand=[reproj(equi,ya),reproj(equi,yb)]
        bn=np.asarray(before.resize((64,64)).convert('L'),float)
        best=max(cand,key=lambda c: -np.abs(np.asarray(c.resize((64,64)).convert('L'),float)-bn).mean())
        rows.append((before,best))
        print('ok',int(r.global_index),r.suffix,'date',pano.date)
        if len(rows)>=8: break
    if not rows: print('no rows'); return
    c=OUT_SIZE; M=Image.new("RGB",(c*2,c*len(rows)),(15,15,15))
    for i,(b,a) in enumerate(rows): M.paste(b,(0,i*c)); M.paste(a,(c,i*c))
    M.save(f"{OUT}/google_moneyshot.jpg",quality=90)
    print("wrote google_moneyshot.jpg (left=REAL STORED, right=CORRECTED)")

if __name__=="__main__": main()
