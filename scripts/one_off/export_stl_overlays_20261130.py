#!/usr/bin/env python3
"""Official STL polygons as exact-canvas overlays for the existing map exports."""
from __future__ import annotations
import hashlib
import json
import os
from pathlib import Path
import re
import time

if Path('/usr/share/proj/proj.db').is_file():
    os.environ['PROJ_DATA'] = '/usr/share/proj'
os.environ.setdefault('OPENBLAS_NUM_THREADS', '2')
import geopandas as gpd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection, PatchCollection
from matplotlib.path import Path as MPath
from matplotlib.patches import PathPatch
from PIL import Image, ImageDraw, ImageFont
from shapely import make_valid
from shapely.geometry import shape, box
from shapely.geometry.polygon import orient
from shapely.ops import unary_union

ROOT = Path('/home/jubooz/landscape_signatures')
BASE = Path('/media/jubooz/Data_2/map_exports_20261130')
OUT = BASE / 'stl'
SOURCE = OUT / 'source/landschaftstypen_2056.gpkg'
PALETTE = OUT / 'source_audit/official_palette.json'
BOUNDARY = ROOT / 'webapp_v2/swiss_boundary_2056.json'
FONT = '/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf'
DPI = 300


def sha(p):
    h = hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda: f.read(8 << 20), b''): h.update(b)
    return h.hexdigest()


def save_json(p, data):
    tmp = p.with_suffix(p.suffix + '.partial')
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False)+'\n')
    tmp.replace(p)


def polygons(g):
    if g.is_empty: return []
    if g.geom_type == 'Polygon': return [g]
    return [p for part in g.geoms for p in polygons(part)]


def lines(g):
    if g.is_empty: return []
    if g.geom_type in ('LineString', 'LinearRing'): return [np.asarray(g.coords)]
    return [p for part in g.geoms for p in lines(part)]


def polygon_path(g):
    vertices, codes = [], []
    for poly in polygons(g):
        poly = orient(poly, sign=1)
        for ring in [poly.exterior, *poly.interiors]:
            coords = np.asarray(ring.coords)
            code = np.full(len(coords), MPath.LINETO, np.uint8)
            code[0], code[-1] = MPath.MOVETO, MPath.CLOSEPOLY
            vertices.append(coords); codes.append(code)
    return MPath(np.concatenate(vertices), np.concatenate(codes))


def frames():
    v = json.loads((BASE/'visual_character/VISUAL_CHARACTER_EXPORTS.json').read_text())
    r = json.loads((BASE/'regions/EXPORT_MANIFEST.json').read_text())
    result = []
    for slug in ['switzerland', 'zurich', 'biel', 'zug']:
        aliases = {'switzerland': 'national/adaptive_00030', 'zurich': 'city-zurich/adaptive_00030',
                   'biel': 'city-biel-bienne/adaptive_00030', 'zug': 'city-zug/adaptive_00030'}
        rr = next(x for x in r['maps'] if x['region_id'] == aliases[slug] and x['cut'] == (200 if slug=='switzerland' else 500))
        vv = v['national'] if slug == 'switzerland' else v['cities'][slug]
        assert rr['bounds_lv95'] == vv['bounds']
        region_clean = BASE / 'regions' / rr['files']['points_black']['file']
        region_presentation = BASE / 'regions' / rr['files']['presentation']['file']
        visual_clean = Path(next(x['file'] for x in vv['outputs'] if x['file'].endswith('_black.png')))
        visual_presentation = Path(next(x['file'] for x in vv['outputs'] if x['file'].endswith('_presentation.png')))
        common = dict(location=slug, name=rr['name'], bounds=vv['bounds'], top_padding=144, bottom_padding=96)
        kinds = [('regions', region_clean, region_presentation)] if slug=='switzerland' else []
        kinds.append(('visual_character', visual_clean, visual_presentation))
        for kind, clean, presentation in kinds:
            with Image.open(clean) as im: w, h = im.size
            with Image.open(presentation) as im: assert im.size == (w, h+240)
            result.append(dict(common, id=f'{slug}_{kind}' if slug=='switzerland' else slug,
                width=w, height=h, matches=[str(clean),str(presentation)],
                also_matches_region_maps=(slug != 'switzerland'),
                preview_base=str(clean), preview_region_base=str(region_clean)))
    return result


def georef(p, bbox, width, height, top=0):
    west, south, east, north = bbox
    dx, dy = (east-west)/width, (north-south)/height
    pgw = p.with_suffix('.pgw')
    pgw.write_text('\n'.join(f'{v:.15g}' for v in [dx, 0, 0, -dy, west+dx/2, north+(top-.5)*dy])+'\n')
    prj = p.with_suffix('.prj')
    prj.write_text(gpd.read_file(SOURCE, rows=0).crs.to_wkt()+'\n')


def export_figure(geoms, palette, frame, mode):
    w, h = frame['width'], frame['height']
    west, south, east, north = frame['bounds']
    fig = plt.figure(figsize=(w/DPI, h/DPI), dpi=DPI)
    fig.patch.set_alpha(0)
    ax = fig.add_axes([0,0,1,1])
    ax.set_xlim(west,east); ax.set_ylim(south,north); ax.set_axis_off()
    if mode == 'types':
        patches, colours = [], []
        for typ, geom in geoms.items():
            if not geom.is_empty:
                patches.append(PathPatch(polygon_path(geom)))
                colours.append(palette[typ]['color_hex'])
        ax.add_collection(PatchCollection(patches, facecolors=colours, edgecolors='none', antialiaseds=True))
    else:
        # Exact shared type edges. Do not introduce lines along the crop frame.
        edges = unary_union([g.boundary for g in geoms.values() if not g.is_empty])
        segments = lines(edges.intersection(box(west-100, south-100, east+100, north+100)))
        for colour, lw in [('#111417', .95), ('#ffffff', .38)]:
            ax.add_collection(LineCollection(segments, colors=colour, linewidths=lw,
                                             antialiaseds=True, capstyle='round', joinstyle='round'))
    stem = OUT / f'{frame["id"]}_stl_{mode}'
    fig.savefig(stem.with_suffix('.png'), dpi=DPI, transparent=True, pad_inches=0)
    fig.savefig(stem.with_suffix('.svg'), transparent=True, pad_inches=0)
    plt.close(fig)
    # Preserve SVG vector coordinates while making the default canvas match the PNG in pixels.
    svg = stem.with_suffix('.svg')
    text = svg.read_text()
    text = re.sub(r'(<svg\b[^>]*\bwidth=")[^"]+("\s+height=")[^"]+("\s+viewBox=)',
                  rf'\g<1>{w}px\g<2>{h}px\g<3>', text, count=1)
    svg.write_text(text)
    georef(stem.with_suffix('.png'), frame['bounds'], w, h)
    return stem


def legend(palette):
    width,height=3600,2140
    image=Image.new('RGB',(width,height),'#111417');d=ImageDraw.Draw(image)
    title=ImageFont.truetype(FONT,62);font=ImageFont.truetype(FONT,30);small=ImageFont.truetype(FONT,27)
    d.text((70,40),'STL · Landschaftstypologie Schweiz',font=title,fill='white')
    for idx, typ in enumerate(sorted(palette)):
        column,row=divmod(idx,20);x=70+column*1790;y=170+row*89
        d.rectangle((x,y+5,x+65,y+53),fill=palette[typ]['color_hex'])
        d.text((x+86,y+7),f'{typ:02d}',font=font,fill='white')
        name=palette[typ]['name_de'];words=name.split();parts=[];current=''
        for word in words:
            trial=(current+' '+word).strip()
            if d.textlength(trial,font=font)>1510 and current: parts.append(current);current=word
            else: current=trial
        parts.append(current)
        d.multiline_text((x+150,y+7),'\n'.join(parts),font=font,fill='#e1e5e8',spacing=2)
    d.text((70,2010),'Quelle: Bundesamt für Raumentwicklung ARE / geo.admin.ch · Datenstand 31.08.2010',font=small,fill='#aeb8c0')
    d.text((70,2060),'Offizielle Farben und Typennamen · Originalmassstab 1:100 000',font=small,fill='#aeb8c0')
    image.save(OUT/'stl_legend_dark.png',dpi=(300,300))


def main():
    t=time.monotonic();OUT.mkdir(exist_ok=True)
    assert sha(SOURCE)=='0dc08abc82915190d982ca67bcbf8adf59092e1786872c12ffb7b0ce6bcde5ae'
    source=gpd.read_file(SOURCE)
    assert source.crs.to_epsg()==2056 and len(source)==421
    palette={r['typ_nr']:r for r in json.loads(PALETTE.read_text())['palette']}
    assert set(source.TYP_NR)==set(palette)==set(range(1,40))
    repairs=[]
    for idx in source.index[~source.is_valid]:
        old=source.at[idx,'geometry'];new=make_valid(old)
        repairs.append(dict(object=str(source.at[idx,'OBJECT']),area_before=old.area,area_after=new.area))
        source.at[idx,'geometry']=new
    swiss=shape(json.loads(BOUNDARY.read_text())['geometry'])
    geoms={int(typ):unary_union(group.geometry).intersection(swiss) for typ,group in source.groupby('TYP_NR')}
    assert all(g.is_valid for g in geoms.values())
    metadata=dict(schema='official-stl-aligned-exports-v1',complete=False,source=dict(file=str(SOURCE),sha256=sha(SOURCE),
        url='https://data.geo.admin.ch/ch.are.landschaftstypen/landschaftstypen/landschaftstypen_2056.gpkg',
        layer='LTS_20101025',features=421,types=39,date='2010-08-31',nominal_scale=100000),
        official_style=dict(file=str(PALETTE),sha256=sha(PALETTE)),boundary=dict(file=str(BOUNDARY),sha256=sha(BOUNDARY)),
        crs='EPSG:2056',north_up=True,dpi=300,repairs=repairs,
        processing='Repair the one invalid source feature with make_valid, dissolve by TYP_NR, then clip to the same Swiss outline as the existing exports. No geometry simplification or new lake fill. Exact official 39-type palette and German names retained.',
        overlays='White type boundaries with a narrow dark halo. Filled maps are opaque within polygons and transparent elsewhere; reduce layer opacity if using fills as an overlay. Presentation overlays have exactly144transparentpixels above and96below the map.',
        source_scale_note='High-resolution rendering does not increase the precision of the original1:100000typology.',
        attribution='Federal Office for Spatial Development ARE / geo.admin.ch',frames=[])
    for frame in frames():
        frame_result=OUT/f'{frame["id"]}_RENDER.json'
        binding=sha(SOURCE)+sha(PALETTE)+sha(BOUNDARY)+sha(Path(__file__))
        if frame_result.exists():
            old=json.loads(frame_result.read_text())
            if old['binding']==binding and all(sha(OUT/f['file'])==f['sha256'] for f in old['files']):
                metadata['frames'].append(old);print('Reused',frame['id'],flush=True);continue
        # Clip fills to the viewport, but retain original unclipped edges for line overlays.
        viewport=box(*frame['bounds'])
        fill_geoms={typ:g.intersection(viewport) for typ,g in geoms.items() if g.intersects(viewport)}
        filled=export_figure(fill_geoms,palette,frame,'types')
        boundary=export_figure(geoms,palette,frame,'boundaries_overlay')
        overlay=Image.open(boundary.with_suffix('.png')).convert('RGBA')
        presentation=Image.new('RGBA',(frame['width'],frame['height']+240),(0,0,0,0))
        presentation.paste(overlay,(0,144))
        padded=OUT/f'{frame["id"]}_stl_boundaries_overlay_presentation.png'
        presentation.save(padded,dpi=(DPI,DPI))
        georef(padded,frame['bounds'],frame['width'],frame['height'],top=144)
        del presentation
        preview=Image.open(frame['preview_base']).convert('RGBA')
        preview.alpha_composite(overlay)
        preview.thumbnail((1600,1300),Image.Resampling.LANCZOS)
        preview.convert('RGB').save(OUT/f'{frame["id"]}_overlay_preview.jpg',quality=93)
        filled_preview=Image.open(filled.with_suffix('.png')).convert('RGBA')
        filled_preview.thumbnail((1600,1300),Image.Resampling.LANCZOS)
        bg=Image.new('RGBA',filled_preview.size,'#111417');bg.alpha_composite(filled_preview)
        bg.convert('RGB').save(OUT/f'{frame["id"]}_types_preview.jpg',quality=93)
        files=[p for p in sorted(OUT.glob(f'{frame["id"]}_stl_*')) if p.suffix in ('.png','.svg','.pgw','.prj')]
        result=dict(frame,binding=binding,types_present=sorted(typ for typ,g in fill_geoms.items() if g.area>0),
                    files=[dict(file=p.name,bytes=p.stat().st_size,sha256=sha(p)) for p in files])
        save_json(frame_result,result);metadata['frames'].append(result)
        print('Exported',frame['id'],frame['width'],frame['height'],flush=True)
    legend(palette)
    metadata.update(complete=True,seconds=time.monotonic()-t,renderer=dict(file=str(Path(__file__)),sha256=sha(Path(__file__))))
    save_json(OUT/'STL_EXPORTS.json',metadata)
    print('Complete',metadata['seconds'],flush=True)


if __name__=='__main__':main()
