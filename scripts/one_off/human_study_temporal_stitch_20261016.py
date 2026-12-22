#!/usr/bin/env python3
"""Recover the exact 34 published Google endpoints, using isolated streetlevel.

One panorama at a time, six network connections, per-panorama checkpoints.
No nearby replacements, frame synthesis, model work or selection changes.
"""
import os
os.environ['CUDA_VISIBLE_DEVICES'] = ''
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['OPENBLAS_NUM_THREADS'] = '1'
import asyncio, datetime, hashlib, json, math, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
LIB = ROOT / 'v2_data/engineering/streetlevel_0_12_13_20261016'
sys.path.insert(0, str(LIB))
from streetlevel import streetview
from aiohttp import ClientSession, TCPConnector, ClientTimeout, ClientResponseError
from PIL import Image, ImageDraw
from pyproj import Transformer

OUT = ROOT / 'outputs/human_study_20261001/temporal_stitched_20261016'
DATA = Path('/media/jubooz/EXTERNAL_2/human_study_temporal_stitched_20261016')
STAGE = ROOT / 'v2_data/cloudflare_main_v2_20261008/tool'
T = Transformer.from_crs(4326, 2056, always_xy=True)
def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for chunk in iter(lambda: f.read(1024*1024), b''): h.update(chunk)
    return h.hexdigest()
def dump(p, d):
    p.parent.mkdir(parents=True, exist_ok=True)
    q = p.with_suffix('.tmp'); q.write_text(json.dumps(d, indent=2, ensure_ascii=False)+'\n'); q.replace(p)
def prepare():
    OUT.mkdir(parents=True, exist_ok=True); DATA.mkdir(parents=True, exist_ok=True)
    if (OUT/'INPUTS.json').exists():
        saved=json.loads((OUT/'INPUTS.json').read_text())
        assert len(saved['records'])==34
        return saved['records']
    records=[]; bindings={}
    for route, key in [('temporal','pairs'), ('option-c','temporal')]:
        src=STAGE/route/'evidence.json'; bindings[str(src)]=sha(src)
        d=json.loads(src.read_text()); dump(OUT/f'INPUT_{route}.json',d)
        for i,r in enumerate(d[key],1):
            records.append(dict(route=route,display_id=r.get('id',f'C-T{i}'),pair_id=r['pair_id'],name=r['name'],before=r['before'],after=r['after']))
    assert len(records)==34 and len({r['before']['pano_id'] for r in records})==34
    dump(OUT/'INPUTS.json',dict(records=records,bindings=bindings,streetlevel='0.12.13',isolated_library=str(LIB),scope='Exact published earlier panoramas; unchanged pairs, dates, positions, geospatial evidence and selection.'))
    return records

async def one(r, session):
    pid=r['before']['pano_id']; folder=DATA/pid; folder.mkdir(exist_ok=True)
    receipt=folder/'receipt.json'; native=folder/'native.jpg'; preview=folder/'preview.jpg'
    if receipt.exists():
        old=json.loads(receipt.read_text())
        if old.get('ready') and all(Path(old[k]).exists() and sha(old[k])==old[k+'_sha256'] for k in ['native','preview']):
            assert old['pano_id']==pid and old['date']==r['before']['date']
            return old
    result=dict(pair_id=r['pair_id'],route=r['route'],display_id=r['display_id'],name=r['name'],pano_id=pid,ready=False,nearby_substitution=False)
    try:
        p=await streetview.find_panorama_by_id_async(pid,session)
        if p is None or p.id!=pid: raise ValueError('Exact ID unavailable or changed')
        if str(p.date)!=r['before']['date']: raise ValueError('Capture month differs from published endpoint')
        east,north=T.transform(p.lon,p.lat)
        delta=math.hypot(east-r['before']['e'],north-r['before']['n'])
        if delta>.10: raise ValueError(f'Provider coordinates changed by {delta:.4f} m')
        if not p.image_sizes: raise ValueError('No complete image-size metadata')
        z=len(p.image_sizes)-1; width,height=p.image_sizes[z].x,p.image_sizes[z].y
        if width!=2*height: raise ValueError('Provider metadata is not a full 2:1 sphere')
        meta=dict(pano_id=p.id,date=str(p.date),lat=p.lat,lon=p.lon,e=east,n=north,coordinate_delta_m=delta,heading=p.heading,pitch=p.pitch,roll=p.roll,tile_size=[p.tile_size.x,p.tile_size.y],image_sizes=[[v.x,v.y] for v in p.image_sizes],zoom=z,streetlevel='0.12.13')
        dump(folder/'metadata.json',meta)
        image=await streetview.get_panorama_async(p,session,zoom=z)
        if image.size!=(width,height): raise ValueError('Stitched dimensions differ from provider metadata')
        temp=folder/'native.tmp.jpg'
        streetview.save_with_metadata(image,str(temp),dict(quality=94,subsampling=0),streetview.streetview._build_output_metadata_object(p,width,height))
        temp.replace(native)
        image.thumbnail((4096,2048),Image.Resampling.LANCZOS)
        tmp=folder/'preview.tmp.jpg';image.save(tmp,quality=94,subsampling=0);tmp.replace(preview)
        result.update(ready=True,date=str(p.date),lat=p.lat,lon=p.lon,e=east,n=north,coordinate_delta_m=delta,zoom=z,width=width,height=height,tile_count=math.ceil(width/p.tile_size.x)*math.ceil(height/p.tile_size.y),native=str(native),native_sha256=sha(native),native_bytes=native.stat().st_size,preview=str(preview),preview_sha256=sha(preview),preview_width=image.width,preview_height=image.height,metadata_sha256=sha(folder/'metadata.json'),orientation='Provider-native Google orientation; not reoriented to the north-centred Apple preview.',retrieved_at=datetime.datetime.now(datetime.timezone.utc).isoformat())
        image.close()
    except Exception as ex:
        result.update(error_type=type(ex).__name__,reason=str(ex)[:250] if isinstance(ex,ValueError) else 'Retrieval failed; no endpoint substituted')
        if isinstance(ex,ClientResponseError):result['http_status']=ex.status
    dump(receipt,result)
    return result

async def main():
    records=prepare(); results=[]
    async with ClientSession(connector=TCPConnector(limit=6),timeout=ClientTimeout(total=180,connect=30,sock_read=60)) as session:
        for r in records:
            x=await one(r,session);results.append(x)
            dump(OUT/'PROGRESS.json',dict(requested=len(records),processed=len(results),ready=sum(v['ready'] for v in results),records=results))
            print(r['display_id'],r['name'],x['ready'],x.get('width'),x.get('reason',''),flush=True)
    ready=[r for r in results if r['ready']]
    for start in range(0,len(ready),4):
        sheet=Image.new('RGB',(1500,4*430),'white');draw=ImageDraw.Draw(sheet)
        for j,r in enumerate(ready[start:start+4]):
            with Image.open(r['preview']) as im:
                crop=im.crop((0,int(im.height*.22),im.width,int(im.height*.78)));crop.thumbnail((1500,400));sheet.paste(crop,(0,j*430+28))
            draw.text((8,j*430+5),f"{r['display_id']} | {r['name']} | {r['date']} | {r['pano_id']}",fill='black')
        sheet.save(DATA/f'review_{start//4:02}.jpg',quality=93)
    complete=len(ready)==34
    dump(OUT/'RECOVERY.json',dict(complete=complete,requested=34,ready=len(ready),records=results,input_sha256=sha(OUT/'INPUTS.json'),library='streetlevel 0.12.13',preserves='Exact provider ID, capture month, coordinates, full sphere, provider blur; no generated content or replacement scene.'))
    print('RECOVERY_COMPLETE',complete,len(ready),flush=True)
    if not complete:raise SystemExit(2)
if __name__=='__main__':asyncio.run(main())
