#!/usr/bin/env python3
"""Exact winner photographs, official place evidence and provider panoramas."""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='2'
import json,argparse,ast,importlib.util
from pathlib import Path
from PIL import Image,ImageDraw
from human_study_geographic_options_20261018 import ROOT,OUT,DATA,Cache,read,write,sha
from human_study_reselection_photos_20261013 import metadata,recover,validate_photo

def photographs(ids):
    folder=DATA/'photos';folder.mkdir(exist_ok=True);c=Cache()
    existing=read(OUT/'PHOTOS.json') if (OUT/'PHOTOS.json').exists() else dict(records=[])
    by={x['capture_id']:x for x in existing['records']};missing=[x for x in ids if x not in by]
    if missing:
        exact=metadata(missing);pics,errors=recover(missing,folder,False)
        assert not errors,errors
        for cid in missing:
            row=int(c.lookup[cid]);md=exact[cid];xy=c.xy[row]
            nominee=dict(capture_id=cid,e=float(xy[0]),n=float(xy[1]),source=md[0]['source'])
            result=validate_photo(pics[cid],md,folder,nominee);assert result['status']=='matched'
            by[cid]=dict(capture_id=cid,nominee=nominee,photo=pics[cid],validation=result,exact_metadata=md)
    sheets=[]
    for start in range(0,len(ids),3):
        im=Image.new('RGB',(1600,1050),'white');draw=ImageDraw.Draw(im)
        for j,cid in enumerate(ids[start:start+3]):
            y=j*350;rec=by[cid];draw.text((10,y+5),str(rec['nominee']),fill='black')
            for k,v in enumerate(rec['photo']['views']):
                f=folder/'images'/f"{v['global_index']}.jpg"
                with Image.open(f) as pic:
                    pic=pic.convert('RGB');pic.thumbnail((390,290));im.paste(pic,(400*k,y+30))
                draw.text((400*k+5,y+325),f"{v['global_index']} | {v['n_usable']}/64",fill='black')
        path=folder/f"review_{'_'.join(map(str,ids[start:start+3]))}.jpg";im.save(path,quality=93);sheets.append(str(path))
    write(OUT/'PHOTOS.json',dict(complete=True,records=list(by.values()),photo_root=str(folder),latest_review_ids=ids,latest_contact_sheets=sheets))
    print(json.dumps(dict(recovered=missing,sheets=sheets)),flush=True)

def geography(ids):
    src=ROOT/'scripts/one_off/human_study_final_access_20261014.py';tree=ast.parse(src.read_text())
    nodes=[n for n in tree.body if isinstance(n,(ast.Import,ast.ImportFrom,ast.FunctionDef)) and not (isinstance(n,ast.Import) and any(x.name=='argparse' for x in n.names))]
    ns={};exec(compile(ast.Module(body=nodes,type_ignores=[]),str(src),'exec'),ns)
    ns.update(ROOT=ROOT,CACHE=OUT/'street_access_evidence',BASE='https://api3.geo.admin.ch/rest/services/ech/MapServer',STREET='ch.swisstopo.amtliches-strassenverzeichnis',ROAD='ch.swisstopo.swisstlm3d-strassen',RAIL='ch.swisstopo.swisstlm3d-eisenbahnnetz',HIKE='ch.swisstopo.swisstlm3d-wanderwege')
    ns['CACHE'].mkdir(exist_ok=True)
    photos={r['capture_id']:r for r in read(OUT/'PHOTOS.json')['records']};results=[]
    for cid in ids:
        cp=ns['CACHE']/f'{cid}_COMPLETE.json'
        if cp.exists():results.append(read(cp));continue
        r=photos[cid]['nominee']
        raw,binding=ns['get'](ns['BASE']+'/identify',ns['CACHE']/f'{cid}_municipality.json',dict(sr=2056,tolerance=0,geometry=f"{r['e']},{r['n']}",geometryType='esriGeometryPoint',layers='all:ch.swisstopo.swissboundaries3d-gemeinde-flaeche.fill',timeInstant='2026',returnGeometry='false',lang='en'))
        props=[f.get('properties',f.get('attributes',{})) for f in json.loads(raw).get('results',[])];current=[p for p in props if p.get('is_current_jahr')]
        assert len(current)==1,(cid,current)
        result=ns['one'](dict(r,municipality=current[0]['gemname']));result['municipality_evidence']=dict(binding=binding,records=current)
        write(cp,result);results.append(result)
    existing=read(OUT/'GEOGRAPHY.json')['records'] if (OUT/'GEOGRAPHY.json').exists() else []
    by={r['capture_id']:r for r in existing+results};write(OUT/'GEOGRAPHY.json',dict(complete=True,records=list(by.values())))

def panoramas(ids):
    os.environ['HS_RUN']='geographic-options-20261018'
    path=ROOT/'v2_data/engineering/human_study_finish_20261014/human_study_confound_panoramas_20261014.py'
    spec=importlib.util.spec_from_file_location('geographic_panorama_adapter',path);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    module.PAN=DATA/'panoramas';module.PAN.mkdir(exist_ok=True)
    photos={r['capture_id']:r for r in read(OUT/'PHOTOS.json')['records']};results=[]
    for cid in ids:
        p=photos[cid];m=p['exact_metadata'][0]
        rec=dict(capture_id=cid,e=p['nominee']['e'],n=p['nominee']['n'],**{k:m[k] for k in ['source','pano_id','lat','lon','capture_date']})
        results.append(module.work(rec))
    old=read(OUT/'PANORAMAS.json')['records'] if (OUT/'PANORAMAS.json').exists() else []
    by={r['capture_id']:r for r in old+results};write(OUT/'PANORAMAS.json',dict(complete=True,records=list(by.values()),scope='Exact provider IDs, dates and source metadata only; failed recovery retains original views.'))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['photos','geography','panoramas']);p.add_argument('--ids',nargs='+',type=int);p.add_argument('--stage',default='one_swap');p.add_argument('--alternatives',type=int,default=1);a=p.parse_args()
    ids=a.ids or sorted({r['candidate'] for o in read(OUT/a.stage/'OPTIONS.json')['options'] for r in o['alternatives'][:a.alternatives]})
    {'photos':photographs,'geography':geography,'panoramas':panoramas}[a.action](ids)
