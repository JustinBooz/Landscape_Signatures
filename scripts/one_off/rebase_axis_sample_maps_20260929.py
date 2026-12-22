#!/usr/bin/env python3
"""Put the measured 2D visual field behind existing axis-sample locations.

Photograph IDs, camera coordinates, score ranks and L/H pairings are read from
the frozen examples.json. No examples or analytical results are reselected.
"""
from pathlib import Path
import json, struct
import numpy as np
import geopandas as gpd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.transforms import Bbox
from PIL import Image
from recolour_region_hierarchy_20260929 import colour

ROOT=Path(__file__).resolve().parents[2]
BASE=ROOT/'graph_pipeline/outputs_v2_vitl_sparse_atom_gram_20260925'
REPORT=BASE/'campaign_findings_20260927'
OUT=REPORT/'global_axis_pairs/examples'
MANIFOLD=REPORT/'manifold'
EXTENT=(2470000.,2845000.,1065000.,1305000.)
WIDTH,HEIGHT=1875,1200

def field_image():
    dest=OUT/'visual_field_basemap.png'
    raw=(MANIFOLD/'places.bin').read_bytes()
    assert raw[:4]==b'MV2B'
    n,dim,top=struct.unpack_from('<III',raw,4)
    assert (n,dim,top)==(40570,128,8)
    off=16+16*n
    sketch=np.frombuffer(raw,dtype='<f4',count=n*dim,offset=off).reshape(n,dim)
    p=sketch[:,:3].astype(np.float64)
    q=np.sort(np.max(np.abs(p),axis=1))[int(.99*(n-1))]
    rgb=colour(p,np.zeros(3),np.eye(3),.12/q)
    receipt=json.loads((MANIFOLD/'viewpoints_all.json').read_text())
    pixels=WIDTH*HEIGHT
    sums=np.zeros((3,pixels),np.float64);weights=np.zeros(pixels,np.float64)
    total=0;images=0;mask=np.uint64((1<<22)-1)
    for shard,name in enumerate(receipt['shards']):
        data=(MANIFOLD/name).read_bytes();assert data[:4]==b'VP3A'
        count,sid,num=struct.unpack_from('<III',data,4)
        assert sid==shard and num==len(receipt['shards']) and len(data)==16+10*count
        key=np.frombuffer(data,dtype='<u8',count=count,offset=16)
        weight=np.frombuffer(data,dtype='<u2',count=count,offset=16+8*count).astype(np.float64)
        cell=(key>>np.uint64(44)).astype(np.int32)
        east=2450000+(key&mask).astype(np.float64)/10
        north=1000000+((key>>np.uint64(22))&mask).astype(np.float64)/10
        ix=np.floor((east-EXTENT[0])/(EXTENT[1]-EXTENT[0])*WIDTH).astype(np.int32)
        iy=np.floor((EXTENT[3]-north)/(EXTENT[3]-EXTENT[2])*HEIGHT).astype(np.int32)
        good=(ix>=0)&(ix<WIDTH)&(iy>=0)&(iy<HEIGHT)
        idx=iy[good]*WIDTH+ix[good];w=weight[good];c=cell[good]
        weights+=np.bincount(idx,weights=w,minlength=pixels)
        for channel in range(3):sums[channel]+=np.bincount(idx,weights=rgb[c,channel]*w,minlength=pixels)
        total+=count;images+=int(weight.sum())
        print('location shard',shard+1,'/',len(receipt['shards']),flush=True)
    assert total==receipt['distinct_display_locations'] and images==receipt['input_images']
    frame=np.empty((pixels,3),np.uint8);frame[:]=[16,23,32]
    filled=weights>0
    frame[filled]=np.clip(sums[:,filled].T/weights[filled,None],0,255).astype(np.uint8)
    image=Image.fromarray(frame.reshape(HEIGHT,WIDTH,3),'RGB')
    image.save(dest,optimize=True)
    return image

def maps(image):
    examples=json.loads((OUT/'examples.json').read_text())
    bio=gpd.read_file('zip://'+str((ROOT/'geodata/reference_typologies/biogeographic_regions_opal/biogeographische_regionen_2056.shp.zip').absolute())+'!N2020_Revision_BiogeoRegion.shp').set_crs(2056,allow_override=True)
    plt.rcParams['svg.image_inline']=True
    for p in examples:
        d=p['direction'];fig,ax=plt.subplots(figsize=(13.2,8.6),facecolor='#f7f8f6')
        ax.imshow(image,extent=EXTENT,origin='upper',interpolation='nearest',zorder=0)
        bio.boundary.plot(ax=ax,color='#dbe7df',linewidth=.45,alpha=.35,zorder=1)
        low={s['rank']:s for s in p['sides'] if s['target_percentile']==5}
        high={s['rank']:s for s in p['sides'] if s['target_percentile']==95}
        for rank in range(1,11):
            a=low[rank]['image'];b=high[rank]['image']
            ax.plot([a['lv95_easting'],b['lv95_easting']],[a['lv95_northing'],b['lv95_northing']],
                color='#0b1421',ls=':',lw=3,alpha=.8,zorder=2)
            ax.plot([a['lv95_easting'],b['lv95_easting']],[a['lv95_northing'],b['lv95_northing']],
                color='white',ls=':',lw=1.45,alpha=.95,zorder=2.1,
                label='Same-rank display pair (L01–H01, etc.)' if rank==1 else None)
        for q,color,marker in ((5,'#1aa9e0','o'),(95,'#e95b50','^')):
            ss=[s for s in p['sides'] if s['target_percentile']==q]
            xx=[s['image']['lv95_easting'] for s in ss];yy=[s['image']['lv95_northing'] for s in ss]
            ax.scatter(xx,yy,c=color,marker=marker,s=85,edgecolors='white',linewidth=1.15,zorder=4,
                label=f'{"L" if q==5 else "H"}: q{q} score target')
            for i,(x,y,s) in enumerate(zip(xx,yy,ss)):
                ax.annotate(s['label'],(x,y),xytext=(5,7 if i%2==0 else -14),textcoords='offset points',
                    fontsize=9,color='#12313a',fontweight='bold',
                    bbox=dict(facecolor='white',alpha=.92,edgecolor='none',pad=1.5),zorder=5)
        ax.set_xlim(EXTENT[:2]);ax.set_ylim(EXTENT[2:]);ax.set_aspect('equal')
        ax.legend(loc='upper left',ncol=3,fontsize=8,facecolor='white',framealpha=.93)
        ax.set_title(f'Direction {d} · 20 score-selected camera locations',loc='left',fontsize=17,pad=16)
        ax.set_xlabel('Easting · EPSG:2056');ax.set_ylabel('Northing · EPSG:2056')
        ax.ticklabel_format(style='plain');ax.spines[['top','right']].set_visible(False)
        fig.text(.1,.025,'Background: full eligible-location visual field, national colour frame; fine outlines: six biogeographic regions.',fontsize=9)
        fig.tight_layout(rect=[0,.04,1,1])
        fig.canvas.draw();renderer=fig.canvas.get_renderer();occupied=[]
        marker_boxes=[Bbox.from_bounds(x-7,y-7,14,14) for x,y in (ax.transData.transform(a.xy) for a in ax.texts)]
        for label in list(ax.texts):
            found=False
            for radius in (11,20,32,46,62):
                for dx,dy in ((radius,radius),(radius,-radius),(-radius,radius),(-radius,-radius),(0,radius),(0,-radius)):
                    label.set_position((dx,dy));label.set_ha('left' if dx>0 else 'right' if dx<0 else 'center');label.set_va('center')
                    box=label.get_window_extent(renderer).expanded(1.1,1.3)
                    if not any(box.overlaps(b) for b in occupied+marker_boxes):found=True;break
                if found:break
            occupied.append(box)
            ax.annotate('',xy=label.xy,xytext=label.get_position(),textcoords='offset points',
                arrowprops=dict(arrowstyle='-',color='#d9e2e0',lw=.55),zorder=3)
        fig.savefig(OUT/f'd{d:03d}_locations.svg',facecolor=fig.get_facecolor())
        fig.savefig(OUT/f'd{d:03d}_locations.png',dpi=140,facecolor=fig.get_facecolor())
        plt.close(fig)
        print('reframed sample map',d,flush=True)
    for path in [OUT/'index.html',OUT/'variance.html']+[OUT/f'd{p["direction"]:03d}.html' for p in examples]:
        html=path.read_text()
        html=html.replace('Background colors show the six biogeographic regions, used only for orientation.',
            'Background colours show the measured 2D visual field in its fixed national colour frame; faint outlines mark the six biogeographic regions for orientation. The background uses all eligible camera locations and does not enter score selection.')
        if path.name.startswith('d') and path.name.endswith('.html'):
            key=path.stem+'_locations.svg';tag=f'<a href="{key}"><img class="map" src="{key}"></a>'
            assert tag in html,path
            note='<p class="meta">Map background: the measured 2D visual field, coloured with the fixed national frame and drawn from all eligible camera locations. The sample markers and connecting lines come from the frozen score selection. <a href="../../manifold/map.html?colour=national">Explore the visual field</a>.</p>'
            if note not in html:html=html.replace(tag,tag+note,1)
        path.write_text(html)
    (OUT/'map_basemap_method.json').write_text(json.dumps(dict(
        source='Same places.bin visual profiles and full 0.1m location index as the 2D/3D atlas',
        colour='Fixed national first-three delivery-sketch coordinates, identical Oklab transform and gamut compression to atlas national-colour mode',
        display='Weighted RGB average where image positions share a 1875 x 1200 national display pixel',
        extent_lv95=EXTENT,images=15902406,distinct_locations=7247261,
        samples='Unchanged score-selected L/H observations and deterministic rank links from examples.json',
        reference='Biogeographic boundaries faintly outlined for orientation only; no regional category determines the background'),indent=2)+'\n')

if __name__=='__main__':maps(field_image())
