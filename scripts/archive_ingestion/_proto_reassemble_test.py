"""Test the user's reassembly idea for Google: the 4 stored fov90 crops (yaw 0/90/180/270)
ARE cube side faces. Assemble cube -> equirect -> re-crop fov72, with NO re-download.
Compare: [stored fov90] | [reassembled fov72] | [re-downloaded fov72 (reference)]."""
import os, math, glob, io, tarfile, asyncio, aiohttp
os.environ.setdefault("OMP_NUM_THREADS","4")
import numpy as np, pandas as pd
from PIL import Image
from equilib import Equi2Pers, cube2equi
from streetlevel import streetview
from streetlevel.dataclasses import Tile
import streetlevel.streetview.streetview as sv_internal
import itertools
OUT="graph_pipeline/outputs/crop_audit"; S=518
UA={"User-Agent":"Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0 Safari/537.36","Referer":"https://www.google.com/maps"}
def _p(pano,zoom):
    s=pano.image_sizes[zoom]; tw=pano.tile_size.x; th=pano.tile_size.y
    U='https://streetviewpixels-pa.googleapis.com/v1/tile?cb_client=maps_sv.tactile&panoid={0}&x={1}&y={2}&zoom={3}&nbt=1&fover=2'
    return [Tile(x,y,U.format(pano.id,x,y,zoom)) for x,y in itertools.product(range(math.ceil(s.x/tw)),range(math.ceil(s.y/th)))]
sv_internal._generate_tile_list=_p
async def _ge(pano,zoom):
    async with aiohttp.ClientSession(headers=UA) as s: return await streetview.get_panorama_async(pano,s,zoom=zoom)
def get_equi(pano,zoom): return asyncio.get_event_loop().run_until_complete(_ge(pano,zoom))

TARS={os.path.basename(p):p for p in glob.glob('/media/jubooz/Data_1/*.tar')}
_open={}
def read_crop(embedding_file, sample_key, imgtag):
    tarname=embedding_file.replace('.pt','.tar')
    if tarname not in TARS: return None
    tf=_open.get(tarname) or _open.setdefault(tarname, tarfile.open(TARS[tarname]))
    member=f"{sample_key}.{imgtag}.jpg"
    try:
        m=tf.getmember(member); return Image.open(io.BytesIO(tf.extractfile(m).read())).convert('RGB')
    except KeyError: return None

def reproj(equi,yaw,fov):
    arr=np.transpose(np.array(equi.convert("RGB")),(2,0,1))
    p=Equi2Pers(height=S,width=S,fov_x=fov)(arr,rots={'roll':0,'pitch':0,'yaw':yaw})
    return Image.fromarray(np.transpose(p,(1,2,0)).astype('uint8'))

def reassemble(front,right,back,left):
    """4 fov90 crops as cube side faces -> equirect (blank up/down)."""
    blk=Image.new("RGB",(S,S),(0,0,0))
    faces={k:np.transpose(np.array(v),(2,0,1)) for k,v in
           {"F":front,"R":right,"B":back,"L":left,"U":blk,"D":blk}.items()}
    equi=cube2equi(faces, cube_format='dict', height=1024, width=2048)
    return Image.fromarray(np.transpose(equi,(1,2,0)).astype('uint8'))

def main():
    m=pd.read_parquet('graph_pipeline/outputs/manifest.parquet',
        columns=['source','suffix','pano_id','image_type','embedding_file','sample_key','lat','lon','global_index'])
    g=m[m.source=='google']
    both=set(g[g.suffix=='0_180'].pano_id)&set(g[g.suffix=='90_270'].pano_id)
    # WORST CASE: restrict to the axis01+ 'rural wilderness' vortex panos the user flagged
    s=pd.read_parquet('graph_pipeline/outputs/archetype_samples.parquet')
    axis_gi=set(s[s.archetype_id=='axis01+']['global_index'].astype(int))
    axis_pids=set(g[g.global_index.isin(axis_gi)].pano_id)
    both=both & axis_pids
    print(f"axis01+ google panos with both suffixes: {len(both)}")
    rows=[]
    for pid in list(both):
        sub=g[g.pano_id==pid]
        def pick(suf,tag):
            r=sub[(sub.suffix==suf)&(sub.image_type==tag)]
            return None if r.empty else read_crop(r.iloc[0].embedding_file,r.iloc[0].sample_key,tag)
        F=pick('0_180','img1'); B=pick('0_180','img2'); R=pick('90_270','img1'); L=pick('90_270','img2')
        if not all([F,B,R,L]): continue
        equi=reassemble(F.resize((S,S)),R.resize((S,S)),B.resize((S,S)),L.resize((S,S)))
        reass=reproj(equi,0.0,72.0)
        # reference re-download
        r0=sub.iloc[0]
        try:
            p=streetview.find_panorama(r0.lat,r0.lon)
            pano=next((c for c in [p]+list(getattr(p,'historical',None) or []) if c and c.id==pid),None)
            dl=reproj(get_equi(pano,min(3,len(pano.image_sizes)-1)),0.0,72.0) if pano else Image.new("RGB",(S,S),(40,0,0))
        except Exception: dl=Image.new("RGB",(S,S),(40,0,0))
        rows.append((F.resize((S,S)),reass,dl))
        print('ok',pid)
        if len(rows)>=6: break
    if not rows: print('no rows (tars present?)',len(TARS)); return
    M=Image.new("RGB",(S*3,S*len(rows)),(15,15,15))
    for i,(a,b,c) in enumerate(rows): M.paste(a,(0,i*S)); M.paste(b,(S,i*S)); M.paste(c,(2*S,i*S))
    M.save(f"{OUT}/google_reassemble_test.jpg",quality=90)
    print("wrote google_reassemble_test.jpg  (col1=stored fov90 | col2=REASSEMBLED fov72 | col3=re-download fov72)")

if __name__=="__main__": main()
