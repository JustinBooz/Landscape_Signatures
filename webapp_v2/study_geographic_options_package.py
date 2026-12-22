#!/usr/bin/env python3
"""Publish verified geographic options without changing the original tool sets."""
import json,hashlib,shutil,zipfile
from pathlib import Path
from shapely.geometry import shape,mapping
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'outputs/human_study_20261001/geographic_options_20261018'
DATA=Path('/media/jubooz/EXTERNAL_2/human_study_geographic_options_20261018')
STAGE=ROOT/'v2_data/cloudflare_main_v2_20261008/tool'
DEST=DATA/'website_release'
def read(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,d):Path(p).write_text(json.dumps(d,indent=2,ensure_ascii=False)+'\n')

def main():
    final=read(OUT/'FINAL_OPTIONS.json');checks=read(OUT/'FINAL_CHECKS.json')
    assert final['review_complete'] and checks['passed'] and checks['final_options_sha256']==sha(OUT/'FINAL_OPTIONS.json')
    DEST.mkdir(parents=True,exist_ok=True);(DEST/'media').mkdir(exist_ok=True)
    original=read(STAGE/'selection.json');scenes={};assets={}
    def prefix_media(r,prefix):
        r=json.loads(json.dumps(r))
        for k in ('media','original_views'):
            if k not in r:continue
            rows=r[k]['files'] if isinstance(r[k],dict) else r[k]
            for a in rows:
                for field in ('file','full_file'):
                    if field in a:a[field]=prefix+a[field]
        return r
    for r in original['sets'][0]['singles']:scenes[r['capture_id']]=prefix_media(r,'../')
    for r in read(STAGE/'scenes/evidence.json')['scenes']:
        if r['capture_id']==404345:scenes[r['capture_id']]=prefix_media(r,'../scenes/')
    photos={r['capture_id']:r for r in read(OUT/'PHOTOS.json')['records']}
    geos={r['capture_id']:r for r in read(OUT/'GEOGRAPHY.json')['records']}
    panos={r['capture_id']:r for r in read(OUT/'PANORAMAS.json')['records']}
    reviews=read(OUT/'PHOTO_REVIEW.json')['records']
    review={r['capture_id']:r for r in reviews}
    def asset(path):
        path=Path(path);h=sha(path);rel='media/'+h[:24]+path.suffix.lower();target=DEST/rel
        if not target.exists():shutil.copy2(path,target)
        assert sha(target)==h;assets[rel]=dict(path=str(path),sha256=h,bytes=path.stat().st_size);return rel
    for cid in sorted({c for o in final['options'] for c in o['state']}):
        if cid in scenes:continue
        r=photos[cid];g=geos[cid];md=r['exact_metadata'][0];reviewed=review[cid]
        assert reviewed['include'] and r['validation']['status']=='matched'
        street=g.get('nearest_official_linear_street');name=g['municipality_label_from_nomination']
        if street and street['properties'].get('stn_label'):name+=' · near '+street['properties']['stn_label']
        views=[dict(file=asset(Path(read(OUT/'PHOTOS.json')['photo_root'])/'images'/f"{v['global_index']}.jpg"),caption=f"Exact scored view {v['global_index']}; {v['n_usable']}/64 retained cells.") for v in r['photo']['views']]
        media=dict(kind='original_views',files=views);pan=panos.get(cid)
        if pan and pan['ready']:
            assert pan['pano_id']==str(md['pano_id']) and not pan['nearby_substitution']
            media=dict(kind='panorama',files=[dict(file=asset(pan['image']),caption=f"Exact {md['source'].title()} panorama {md['pano_id']}. Provider pixels and blur retained. Location preview; score uses the original supported views.")])
        scenes[cid]=dict(capture_id=cid,name=name,e=r['nominee']['e'],n=r['nominee']['n'],date=md['capture_date'][:10],source=md['source'].title(),media=media,original_views=views,pano_id=str(md['pano_id']),support=[v['n_usable'] for v in r['photo']['views']],observation=reviewed['observation'],limits=[reviewed.get('limits','')],access_note=g['access_interpretation'],map_url=g['map_url'])
    pairs=[]
    for r in read(STAGE/'temporal/evidence.json')['pairs']:
        if r['id'] not in ['T03','T04']:continue
        r=json.loads(json.dumps(r))
        for k in ['before','after']:
            for field in ['file','native_file']:
                if field in r[k]:r[k][field]='../temporal/'+r[k][field]
        pairs.append(r)
    boundary=Path('/media/jubooz/DISK_2/proxy_data/bfs_gemeindegrenzen/Generalisierte_Gemeindegrenzen__Geodaten.zip')
    with zipfile.ZipFile(boundary) as z:
        member=next(n for n in z.namelist() if n.endswith('Country_G1_20250101_2056.geojson'))
        country=json.loads(z.read(member))
    country={'type':'FeatureCollection','features':[dict(type='Feature',properties={},geometry=mapping(shape(f['geometry']).simplify(200,preserve_topology=True))) for f in country['features']]}
    public=dict(final,scenes=scenes,pairs=pairs,boundary=country,checks=checks,population=read(OUT/'CACHE_COMPLETE.json'),registration=read(OUT/'REGISTRATION.json'),eligibility=original['eligibility'],original_environment_details='/tool/#environment-measurements')
    template=(ROOT/'webapp_v2/study_geographic_options/index.html').read_text()
    html=template.replace('/*DATA*/','window.GEO_OPTIONS='+json.dumps(public,ensure_ascii=False).replace('</','<\\/')+';')
    assert '/*DATA*/' not in html and '\u2014' not in html
    (DEST/'index.html').write_text(html);write(DEST/'evidence.json',public)
    write(OUT/'WEBSITE_PACKAGE.json',dict(complete=True,destination=str(DEST),source_sha256=sha(OUT/'FINAL_OPTIONS.json'),files={str(p.relative_to(DEST)):sha(p) for p in DEST.rglob('*') if p.is_file()},assets=assets))
    print('Packaged',len(final['options']),'complete options',len(assets),'new images')

if __name__=='__main__':main()
