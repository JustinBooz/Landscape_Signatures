"""Losslessly package the completed city-core maps for the research site.

The source atlas stores 49 raster cuts for each of eight diagnostics per city.
This build packs each diagnostic into one PNG sprite, preserving every pixel,
then rewrites the viewer to crop the same maps on demand. Aerial imagery remains
an orientation layer and never enters the regionalization.
"""
from pathlib import Path
import json, shutil
from bs4 import BeautifulSoup
from PIL import Image, ImageChops

ROOT=Path(__file__).resolve().parents[2]
BASE=ROOT/'graph_pipeline/outputs_v2_vitl_sparse_atom_gram_20260925'
SOURCE=BASE/'spatial_regions_city_core_v2_20260928/atlas_50m'
OUT=BASE/'spatial_regions_city_core_v2_20260928/atlas_public_50m'
SUPPORT=[10,20,30,50,100,300,1000]
K=[5,10,20,50,100,200,500]
LAYERS=['regions','stability','source_removal','source_reweighting','direction_weighting','boundary_sharpness','resolution','observed']
SIDE=580

if OUT.exists():shutil.rmtree(OUT)
OUT.mkdir(parents=True)
status=json.loads((SOURCE/'publication_status.json').read_text())
ready={Path(x['path']).parent.name:x for x in status['cities'] if x['ready']}
assert len(ready)==status['ready']==51

dark='''body{background:#101722;color:#e6eff1}a{color:#84cfc0}.controls{background:#23343d;border:1px solid #40545c}.controls select,.controls input{background:#18252d;color:#eef5f5;border:1px solid #52666e}.note{background:#1d3037}figure{background:#17232d;border:1px solid #354952}td,th{border-bottom:1px solid #384b54}.aerial-stack{position:relative;width:100%;line-height:0}.aerial-stack img{display:block;width:100%}.aerial-stack canvas{position:absolute;inset:0;width:100%;height:100%;image-rendering:pixelated;pointer-events:none}.overlay-control{display:flex;align-items:center;gap:8px}#overlay-opacity{accent-color:#84cfc0}'''

for n,(city,entry) in enumerate(sorted(ready.items()),1):
    src=SOURCE/'cities'/city
    dst=OUT/'cities'/city
    (dst/'sprites').mkdir(parents=True)
    for layer in LAYERS:
        sprite=Image.new('RGB',(SIDE*len(K),SIDE*len(SUPPORT)))
        for sy,support in enumerate(SUPPORT):
            for kx,k in enumerate(K):
                source=src/'layers'/f'n{support}_k{k}_{layer}.png'
                assert source.is_file(),source
                with Image.open(source) as im:
                    assert im.size==(SIDE,SIDE),source
                    sprite.paste(im.convert('RGB'),(kx*SIDE,sy*SIDE))
        path=dst/'sprites'/f'{layer}.png'
        sprite.save(path,compress_level=1)
        assert path.stat().st_size<25*1024*1024,path
        # Verify a whole tile at the last support and cut, including its edges.
        with Image.open(src/'layers'/f'n{SUPPORT[-1]}_k{K[-1]}_{layer}.png') as original:
            tile=sprite.crop(((len(K)-1)*SIDE,(len(SUPPORT)-1)*SIDE,len(K)*SIDE,len(SUPPORT)*SIDE))
            assert ImageChops.difference(tile,original.convert('RGB')).getbbox() is None,path
        sprite.close()
    soup=BeautifulSoup((src/'index.html').read_text(),'html.parser')
    style=soup.find('style');style.string=(style.string or '')+'\n'+dark
    aerial=soup.find(id='aerial');assert aerial
    stack=soup.new_tag('div');stack['class']='aerial-stack';aerial.wrap(stack)
    overlay=soup.new_tag('canvas',id='overlay-regions');overlay['aria-label']='Regionalization over aerial photograph';stack.append(overlay)
    controls=soup.select_one('.controls');assert controls
    overlay_label=BeautifulSoup('<label class="overlay-control"><input id="overlay-on" type="checkbox" checked> Overlay regions on aerial</label>','html.parser').label
    opacity_label=BeautifulSoup('<label class="overlay-control">Opacity <input id="overlay-opacity" type="range" min="0" max="100" value="55"><output id="opacity-value">55%</output></label>','html.parser').label
    controls.append(overlay_label);controls.append(opacity_label)
    for a in soup.select('a[href]'):
        if '../../../production/' in a['href']:a.decompose()
    script=soup.find('script');assert script
    code=script.string or ''
    old='e.layers.forEach((layer,i)=>{let img=new Image();'
    new='let si=[10,20,30,50,100,300,1000].indexOf(+support),ki=[5,10,20,50,100,200,500].indexOf(+k);e.layers.forEach((layer,i)=>{let img=new Image();'
    assert code.count(old)==1;code=code.replace(old,new)
    old='ctx.drawImage(img,...e.crop,0,0,c.width,c.height);'
    new='ctx.drawImage(img,ki*580+e.crop[0],si*580+e.crop[1],e.crop[2],e.crop[3],0,0,c.width,c.height);if(i===0){let ov=document.getElementById("overlay-regions");ov.width=e.crop[2];ov.height=e.crop[3];let oc=ov.getContext("2d");oc.imageSmoothingEnabled=false;oc.drawImage(img,ki*580+e.crop[0],si*580+e.crop[1],e.crop[2],e.crop[3],0,0,ov.width,ov.height);updateOverlay();}'
    assert code.count(old)==1;code=code.replace(old,new)
    old='img.src=layer.path;'
    assert code.count(old)==1;code=code.replace(old,"img.src='sprites/'+layer.key+'.png';")
    old="document.querySelectorAll('select').forEach(e=>e.onchange=draw);draw();"
    new="function updateOverlay(){let a=document.getElementById('overlay-opacity'),on=document.getElementById('overlay-on').checked;document.getElementById('overlay-regions').style.opacity=on?(+a.value/100):0;document.getElementById('opacity-value').textContent=a.value+'%';}document.getElementById('overlay-on').onchange=updateOverlay;document.getElementById('overlay-opacity').oninput=updateOverlay;document.querySelectorAll('select').forEach(e=>e.onchange=draw);updateOverlay();draw();"
    assert code.count(old)==1;code=code.replace(old,new)
    script.string=code
    (dst/'index.html').write_text(str(soup))
    for ext in ('json','parquet'):
        shutil.copy2(src/f'viewport_results.{ext}',dst/f'viewport_results.{ext}')
    if n%10==0:print(f'city atlas {n}/{len(ready)}',flush=True)

# Reuse the original roster and pending indicators, removing its link to the
# superseded generation and all machine-local absolute paths.
index=BeautifulSoup((SOURCE/'index.html').read_text(),'html.parser')
index_style=index.find('style');index_style.string=(index_style.string or '')+'\n'+dark
for cell in index.select('td'):
    if cell.get_text(' ',strip=True)=='Queued / computing':cell.string='Not yet available in this generation'
for a in index.select('a[href]'):
    if 'spatial_regions_adaptive' in a['href']:a.decompose()
    elif a['href']=='campaign_status.json':a['href']='publication_status.json'
intro=index.find('h1')
nav=BeautifulSoup('<nav><a href="../../campaign_findings_20260927/index.html">Findings</a> · <a href="../../spatial_regions_r1024/index.html">National maps</a> · <a href="../../axis_overlay_v1style_20260928/index.html">Axis maps</a></nav>','html.parser').nav
intro.insert_before(nav)
intro.insert_after(BeautifulSoup('<p>Use <b>Overlay regions on aerial</b> and its opacity slider on any city page to compare the regionalization with the same north-up SWISSIMAGE extent. The aerial photograph is for visual orientation only.</p>','html.parser').p)
(OUT/'index.html').write_text(str(index))
public_status={'generation':'city_core_v2_20260928','lattice_m':50,'analytical_core_km':15,'view_widths_km':[15,10,5],'ready':len(ready),'total':status['total'],'cities':[{'name':x['name'],'ready':x['ready'],'url':('cities/'+Path(x['path']).parent.name+'/index.html' if x['ready'] else None)} for x in status['cities']]}
(OUT/'publication_status.json').write_text(json.dumps(public_status,ensure_ascii=False,indent=2))
from recolour_region_hierarchy_20260929 import fit_frame,city_pages
mean,basis,scale,_=fit_frame()
assert city_pages(mean,basis,scale)==len(ready)
files=[p for p in OUT.rglob('*') if p.is_file()]
assert len(files)==len(ready)*(len(LAYERS)+3)+4
print(json.dumps({'output':str(OUT),'cities':len(ready),'files':len(files),'bytes':sum(p.stat().st_size for p in files)},indent=2))
