#!/usr/bin/env python3
"""Monochrome inspection of stored scene graphs; renders measurements without altering them.

Numbers 1..8 identify stored slots 0..7 within each layer, not matched objects across
layers. All components are outlined; numbers and edge anchors lie inside each part's
largest component. Every available pair is drawn, with width encoding mean bidirectional
attention on a fixed scale. Legacy smoke stores are explicitly marked unvalidated.
"""
import argparse
import hashlib
import json
import math
import sys
import textwrap
import html
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / 'graph_pipeline/attention_lane'),
                str(ROOT / 'scripts/archive_ingestion')]
import corpus_pass as CP
import extract_vitl_patch_stream as X

DEFAULT = ROOT / 'graph_pipeline/outputs_v2_vitl/attention_lane/scene_graph_campaign/repair_smoke_v4'
LAYERS = [6, 12, 18, 24]
FONT = '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'
BOLD = '/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf'


def inside_anchor(mask):
    components, count = ndimage.label(mask)
    if not count:
        return None
    sizes = np.bincount(components.ravel())
    sizes[0] = 0
    largest = components == int(sizes.argmax())
    distance = ndimage.distance_transform_edt(np.pad(largest, 1))[1:-1, 1:-1]
    row, col = np.unravel_index(distance.argmax(), mask.shape)
    assert mask[row, col]
    return int(row), int(col)


def line_width(attention):
    # Same absolute mapping for every scene/layer; no per-image rescaling.
    return 1 + round(2 * math.sqrt(float(np.clip(attention, 0, 1))))


def outlined_line(draw, points, width=1):
    draw.line(points, fill=(255, 255, 255), width=width)


def boundaries(draw, labels, edges):
    for row in range(33):
        for col in range(33):
            x0, x1, y0, y1 = edges[col], edges[col + 1], edges[row], edges[row + 1]
            if col < 32 and labels[row, col] != labels[row, col + 1]:
                outlined_line(draw, [(x1, y0), (x1, y1)])
            if row < 32 and labels[row, col] != labels[row + 1, col]:
                outlined_line(draw, [(x0, y1), (x1, y1)])
            if labels[row, col] < 8:
                if row == 0:
                    outlined_line(draw, [(x0, y0), (x1, y0)])
                if col == 0:
                    outlined_line(draw, [(x0, y0), (x0, y1)])
                if row == 32:
                    outlined_line(draw, [(x0, y1 - 1), (x1, y1 - 1)])
                if col == 32:
                    outlined_line(draw, [(x1 - 1, y0), (x1 - 1, y1)])


def load_photo(scene):
    stem = str(scene.embedding_file).removesuffix('.pt')
    member = X.member_name(scene.sample_key, scene.image_type)
    queue, stop = CP.prefetch_tar(X.resolve_tar(stem), {member: 0}, depth=2)
    photo = None
    try:
        while True:
            item = queue.get()
            if item is None:
                break
            if isinstance(item[0], str) and item[0] == 'error':
                raise RuntimeError(item[1])
            if item[1] is not None:
                photo = item[1]
    finally:
        stop.set()
    if photo is None:
        raise RuntimeError(f'Could not decode {member}')
    return photo


def render(args):
    root = Path(args.root)
    files = sorted((root / 'graphs').glob('*.scenes.parquet'))
    found = [(p, pd.read_parquet(p, filters=[('global_index', '==', args.scene)])) for p in files]
    found = [(p, d) for p, d in found if len(d)]
    if len(found) != 1 or len(found[0][1]) != 1:
        raise ValueError('Scene must resolve to exactly one stored row')
    path, frame = found[0]
    scene = frame.iloc[0]
    stem = path.name.removesuffix('.scenes.parquet')
    filters = [('global_index', '==', args.scene)]
    nodes = pd.read_parquet(root / 'graphs' / f'{stem}.nodes.parquet', filters=filters)
    pairs = pd.read_parquet(root / 'graphs' / f'{stem}.edges.parquet', filters=filters)
    store = np.load(root / 'store' / f'{stem}.npz')
    rows = np.flatnonzero(store['global_index'] == args.scene)
    assert len(rows) == 1
    row = int(rows[0])
    labels = store['labels'][row]
    cached=root/'input_views'/f'{args.scene}.png'
    photo = np.asarray(Image.open(cached).convert('RGB')).transpose(2,0,1) if cached.exists() else load_photo(scene)
    if 'pixel_sha256' in scene and hashlib.sha256(photo.tobytes()).hexdigest()!=scene.pixel_sha256:
        raise ValueError('render photograph differs from model input')
    base = Image.fromarray(photo.transpose(1, 2, 0)).resize((850, 850), Image.Resampling.BICUBIC)
    edges = np.rint(CP.EDGES * (850 / 518)).astype(int)
    number_font = ImageFont.truetype(FONT, 18)
    heading = ImageFont.truetype(BOLD, 22)
    text_font = ImageFont.truetype(FONT, 17)
    small = ImageFont.truetype(FONT, 15)
    output = Path(args.output) if args.output else root / 'example' / 'outlines'
    output.mkdir(parents=True, exist_ok=True)
    receipts = []
    verification=root/'verify_complete.json'
    verified=json.loads(verification.read_text()) if verification.exists() else {}
    from scene_graph_contract import code_hashes
    current=verified.get('complete') and verified.get('schema')=='scene_graph_v2_20260928' and verified.get('code')==code_hashes()
    vocab={fam:CP.load_terms(fam.split('.')[0]) for fam in ('measured.templated','open.bare')}
    for layer in args.layers:
        li = LAYERS.index(layer)
        lab = labels[li].reshape(33, 33)
        nd = nodes[nodes.layer == layer].sort_values('heap_id')
        ed = pairs[pairs.layer == layer]
        assert len(nd) == 8 and len(ed) == 28
        assert len(set(zip(ed.node_a, ed.node_b))) == 28
        anchors = {}
        for j in range(8):
            anchor = inside_anchor(lab == j)
            if anchor is not None:
                y, x = anchor
                anchors[j] = ((int(edges[x]) + int(edges[x + 1])) / 2,
                              (int(edges[y]) + int(edges[y + 1])) / 2)
        shape, graph = base.copy(), base.copy()
        ds, dg = ImageDraw.Draw(shape), ImageDraw.Draw(graph)
        boundaries(ds, lab, edges)
        boundaries(dg, lab, edges)
        drawn = []
        weights = (ed.attention_a_to_b + ed.attention_b_to_a) / 2
        for index in weights.sort_values().index:
            edge = ed.loc[index]
            a, b = int(edge.node_a) - 7, int(edge.node_b) - 7
            if a not in anchors or b not in anchors or not np.isfinite(weights.loc[index]):
                continue
            width = line_width(weights.loc[index])
            outlined_line(dg, [anchors[a], anchors[b]], width)
            drawn.append(dict(a=a + 1, b=b + 1, weight=float(weights.loc[index]), width=width))
        for draw in (ds, dg):
            for j, xy in anchors.items():
                draw.text(xy, str(j + 1), fill='white', font=number_font,
                          anchor='mm', stroke_width=1, stroke_fill=(40,40,40))
                x0,y0=xy
                draw.rectangle((x0-13,y0-13,x0+13,y0+13),outline='white',width=1)
        canvas = Image.new('RGB', (2400, 1290), (20, 20, 20))
        d = ImageDraw.Draw(canvas)
        d.text((18, 12), f'SCENE {args.scene}  /  LAYER {layer}  /  MONOCHROME INSPECTION', font=heading, fill='white')
        note='Corrected scoped smoke: schema/coverage verified; small-reference DINO.txt rankings are diagnostic, not validated labels.' if current else 'Unvalidated legacy data: spatial claims withheld. Representation preview only.'
        if current and verified.get('scope')=='gallery':note='Mapped directional-gallery subset: schema/coverage verified. DINO.txt reference is gallery-specific; associations are not validated names.'
        d.text((18, 45), note, font=text_font, fill=(220, 220, 220))
        d.text((18, 82), 'PART SUPPORT  /  eight numbered regions', font=text_font, fill='white')
        d.text((888, 82), f'COMPLETE GRAPH  /  {len(drawn)} weighted pairs', font=text_font, fill='white')
        canvas.paste(shape, (18, 116))
        canvas.paste(graph, (888, 116))
        x = 1758
        d.text((x, 116), 'DINO.txt ASSOCIATIONS + DEPTH', font=heading, fill='white')
        d.text((x, 148), 'Numbers identify parts, not object classes.', font=small, fill=(190, 190, 190))
        node_records=[]
        for k, (_,node) in enumerate(nd.iterrows()):
            y = 180 + k * 98
            ident = int(node.heap_id) - 6
            distance='depth unavailable'
            if current and node.exists and pd.notna(node.dist_m):
                zone=str(node.distance_zone).replace('30m_transition','30 m transition')
                distance=f'{node.dist_m:.1f} m [{node.dist_m/1.25:.1f}–{node.dist_m*1.25:.1f}] | {zone} | {node.dist_tier}'
            elif current and node.exists:
                distance=f'no depth estimate | {node.valid_depth_share:.1%} valid pixels'
            d.text((x, y), f'{ident}   {distance}', font=text_font, fill='white')
            if node.exists:
                terms={}
                for fam in vocab:
                    field=f'term_evidence_{fam}'
                    if field in node and isinstance(node[field],str):terms[fam]=json.loads(node[field])
                    else:
                        terms[fam]=[dict(term=vocab[fam][int(t.split(':')[0])],node_null=float(t.split(':')[2])) for t in str(node.get(f'terms_{fam}','')).split() if ':' in t]
                words='; '.join(t['term'] for t in terms['measured.templated'][:3])
                for line,txt in enumerate(textwrap.wrap(words,69)[:2]):d.text((x+24,y+25+line*19),txt,font=small,fill='white')
                open_words='; '.join(t['term'] for t in terms['open.bare'][:3])
                d.text((x+24,y+65),'open: '+open_words[:72],font=small,fill=(190,190,190))
                node_records.append(dict(number=ident,depth=distance,terms=terms,
                    reliability=json.loads(node.depth_reliability_json) if current else {},
                    reference_count=int(node.word_reference_count) if current else None,
                    reference_underpowered=bool(node.word_reference_underpowered) if current else None))
        d.text((x, 990), 'EDGE WIDTH = MEAN ATTENTION', font=small, fill='white')
        for k, value in enumerate([0., .1, .5, 1.]):
            y = 1020 + k * 26
            outlined_line(d, [(x, y), (x + 105, y)], line_width(value))
            d.text((x + 123, y), f'{value:.1f}', font=small, fill='white', anchor='lm')
        d.text((18,985),'DEPTH-ORDER RELATIONS | 1.25 separation band; unreliable or conflicting evidence stays undetermined',font=small,fill='white')
        for j in range(8):
            front=[];behind=[];occludes=[]
            if current:
                for e in ed.to_dict('records'):
                    a,b=int(e['node_a'])-7,int(e['node_b'])-7
                    rel=e.get('front_behind')
                    near,far=(a,b) if rel=='a_in_front_of_b' else ((b,a) if rel=='b_in_front_of_a' else (-1,-1))
                    if j==near:front.append(str(far+1))
                    if j==far:behind.append(str(near+1))
                    near,far=(a,b) if e.get('occludes')=='a_occludes_b' else ((b,a) if e.get('occludes')=='b_occludes_a' else (-1,-1))
                    if j==near:occludes.append(str(far+1))
            txt=f'{j+1}  in front of: {", ".join(front) or "undetermined"}  |  behind: {", ".join(behind) or "undetermined"}  |  occludes: {", ".join(occludes) or "not established"}'
            d.text((18+(j//4)*870,1019+(j%4)*31),txt,font=small,fill=(230,230,230))
        rp=root/'graphs'/f'{stem}.relations.parquet'
        between=[]
        if current and rp.exists():
            rel=pd.read_parquet(rp,filters=filters);rel=rel[(rel.layer==layer)&(rel.depth_between==True)]
            between=[f'{int(r.node_middle)-6} between {int(r.node_a)-6} and {int(r.node_b)-6}' for r in rel.itertuples()]
        d.text((18,1156),'DEPTH BETWEEN: '+('; '.join(between[:6]) or 'not established')+(' (full list in companion HTML)' if len(between)>6 else ''),font=small,fill='white')
        d.text((18,1193),'Near <24 m | transition 24–37.5 m | far >37.5 m. This is the registered uncertainty band around 30 m, not a new distance taxonomy.',font=small,fill=(210,210,210))
        d.text((18,1224),'Metres are model estimates; metric / rough / order-only are empirical reliability tiers. The ×1.25 band is not a confidence interval.',font=small,fill=(210,210,210))
        d.text((18,1255),'Words are verbatim associations, not object labels. Front/behind describes depth order; image-space betweenness is separate from 3D evidence.',font=small,fill=(210,210,210))
        dest = output / f'scene_{args.scene}_L{layer}_outlines.png'
        canvas.save(dest)
        body='<h1>Scene '+str(args.scene)+' / layer '+str(layer)+'</h1><p>'+html.escape(note)+'</p>'
        body+='<img style="max-width:100%" src="'+dest.name+'"><h2>Node term evidence (all retained ranks)</h2>'
        for record in node_records:
            body+='<h3>'+str(record['number'])+' — '+html.escape(record['depth'])+'</h3>'
            body+='<p>Empirical depth reliability: '+html.escape(json.dumps(record['reliability']))+'</p>'
            body+='<p>Word reference nodes: '+str(record['reference_count'])+'; underpowered: '+str(record['reference_underpowered'])+'</p>'
            for fam,terms in record['terms'].items():
                body+='<h4>'+fam+'</h4>'+pd.DataFrame(terms).to_html(index=False,escape=True)
        body+='<h2>Qualified depth-between relations</h2><p>'+html.escape('; '.join(between) or 'None established')+'</p>'
        body+='<h2>Every pair and its measurements</h2>'+ed.to_html(index=False,escape=True)
        dest.with_suffix('.html').write_text('<!doctype html><meta charset="utf-8"><style>body{font:14px system-ui;background:#171717;color:white;margin:24px}td,th{padding:5px;border:1px solid #555}table{border-collapse:collapse}</style>'+body)
        receipts.append(dict(layer=layer, image=str(dest), nodes=len(nd), pairs=len(ed),
                             drawn_pairs=len(drawn), anchors={str(k + 1): list(v) for k, v in anchors.items()},
                             edge_encoding=drawn))
        print(dest, flush=True)
    (output / f'scene_{args.scene}_render.json').write_text(json.dumps(dict(
        scene=args.scene, image_uid=str(scene.image_uid), stem=stem,
        status=note,
        width_rule='1 + round(2 * sqrt(mean(A_to_B, B_to_A))) pixels, fixed [0,1] scale',
        photo_sha256=hashlib.sha256(photo.tobytes()).hexdigest(), layers=receipts), indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', default=str(DEFAULT))
    parser.add_argument('--scene', type=int, default=116)
    parser.add_argument('--layers', type=int, nargs='+', choices=LAYERS, default=LAYERS)
    parser.add_argument('--output')
    render(parser.parse_args())
