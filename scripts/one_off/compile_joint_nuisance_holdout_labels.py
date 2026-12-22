#!/usr/bin/env python3
"""Compile blind exact-photo E/C/U labels for the prospective joint-score panel."""
import hashlib
import json
import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / 'graph_pipeline/outputs_v2_vitl_regionfirst_f3_intact_20260925/within_image_joint_nuisance_holdout'
SCREEN = ROOT / 'v2/review_2026-09-25/within_image_joint_nuisance_photo_screen.md'
OUT = BASE / 'cell_labels'
SOURCES = {'Apple':'apple','Commons':'commons','Flickr':'flickr','Google':'google',
           'Mapillary expansion':'mapillary_expansion','Mapillary pano':'mapillary_pano',
           'Mapillary pano CH':'mapillary_pano_ch','Mapillary sequence':'mapillary_sequence'}

# Read the original numbered grids without atom scores, old bits, captions,
# coordinates or model-class maps. Format: default, E, C, U, visual reason.
# The coarse screen remains unchanged; the grid corrections are explicit.
MIXED = {
    7737736: ('E','','58-61','57,62','camera-vehicle hood at lower edge'),
    6942636: ('E','','58-61','57,62','camera-vehicle hood at lower edge'),
    7728588: ('E','','58-61','57,62','camera-vehicle hood at lower edge'),
    8220700: ('E','','58-61','57,62','camera-vehicle hood at lower edge'),
    8441084: ('E','','58-61','57,62','camera-vehicle hood at lower edge'),
    6800688: ('C','16,24-25,32-33,40-41','','17-18,26,34,42,48-50,56-58',
              'open-sided road gallery: roof and interior road versus outside glimpses'),
    7905992: ('E','','58-61','57,62','camera-vehicle hood at lower edge'),
    8160106: ('E','','58-61','57,62','camera-vehicle hood at lower edge'),
    8753566: ('C','','','','rock-enclosed doorway with no readable exterior'),
    8763748: ('E','','48-63','40,45-47','large foreground vehicle over exterior motorway'),
    8866883: ('C','19-21,27-29','','18,22,26,30',
              'rail tunnel interior with small readable exterior exit'),
    9008878: ('E','','48-63','43-47','exterior road past vehicle window/door and mirror'),
    8846236: ('E','','56-63','55','snow road with vehicle foreground'),
    1814798: ('E','','','43,51,59-60',
              'rail/vehicle foreground cannot be separated confidently at token scale'),
    14734402: ('E','','56-63','','motorway and trees above dark dashboard'),
    14773076: ('E','','56-63','','rural motorway above dark dashboard'),
    10295990: ('E','','','','road surface reaches lower edge; no separable dashboard'),
    11857604: ('E','','','','road markings reach lower edge; no separable dashboard'),
    14055474: ('E','','56-63','','road and buildings above lower vehicle strip'),
    12423757: ('E','','48-63','44-47','dark vehicle interior below built exterior'),
    15181883: ('E','','48-63','','wet road and mountain exterior above dashboard'),
    10484016: ('E','','56-63','','roadside exterior above dark dashboard'),
    16196237: ('E','','48-63','','village exterior above wide dashboard'),
    3164081: ('E','','48-63','','wooded path above broad camera-vehicle roof'),
    3126703: ('E','','','','built/vegetated exterior with ground shadows'),
    3182925: ('E','','54-55,61-63','53,60','village street with vehicle-side foreground'),
    3105450: ('E','','61-63','60','street with small camera/bicycle foreground'),
    3197375: ('E','','56-59','55,60','mountain road with lower-left capture gear'),
    3226843: ('E','','54-55,61-63','53,60','mountain grass with lower-right capture gear'),
    3232521: ('E','','49-53,57-61','48,54,56,62','snow exterior with helmet foreground'),
    3723634: ('E','','','63','ski slope with tiny lower-right ski/gear boundary'),
    4522860: ('E','','0,61-62','8,60,63','road with top-left camera edge and vehicle nose'),
    4305510: ('E','','58-60','57,61','village road with car hood'),
    4092152: ('E','','43,49-52,57-60','42,44,48,53,56,61',
              'snow exterior with central helmet foreground'),
    4364382: ('E','','59-61','58,62','road with car hood'),
    5312893: ('E','','57-59','56,60','tree-lined road with red camera-vehicle hood'),
    3883676: ('E','','56-63','','wooded road with broad white camera-vehicle hood'),
    4976544: ('E','','','','city street surface and shadows; no separable gear'),
    9630686: ('E','','0-7,11-15,48,56-63','16,24,32,40',
              'snow road seen past vehicle roof, left frame and dashboard'),
    9067763: ('E','','0-2,8-10,16-18,24-25','3,11,19,26',
              'roadside exterior with large dark windshield/mirror at upper left'),
    9664578: ('E','','18-21,24-29,48-63','17,22,30',
              'winter street seen across vehicle wiper/frame and dashboard'),
    9882744: ('E','','48-63','','street exterior above lower vehicle hood'),
    9418857: ('E','','','','street and roadway remain exterior throughout'),
    9644650: ('E','','','','rural road remains exterior throughout'),
}


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda:f.read(8 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def parse_cells(value):
    result = set()
    for term in value.split(',') if value else []:
        term = term.strip()
        if '-' in term:
            lo, hi = map(int, term.split('-'))
            assert 0 <= lo <= hi < 64
            result.update(range(lo, hi+1))
        else:
            n = int(term)
            assert 0 <= n < 64
            result.add(n)
    return result


def grid(default, exterior, nuisance, uncertain):
    assert default in 'ECU'
    e,c,u = map(parse_cells,(exterior,nuisance,uncertain))
    assert not (e&c or e&u or c&u)
    q = [default]*64
    for label, cells in (('E',e),('C',c),('U',u)):
        for j in cells: q[j]=label
    return [''.join(q[i:i+8]) for i in range(0,64,8)]


def read_screen():
    result = {}
    for line in SCREEN.read_text().splitlines():
        if not line.startswith('| '): continue
        cells = [x.strip() for x in line.strip().strip('|').split('|')]
        if cells[0] not in SOURCES: continue
        source = SOURCES[cells[0]]
        result[source] = {kind:{int(x) for x in re.findall(r'\b\d{4,}\b',text)}
                          for kind,text in zip('ECM',cells[1:])}
    assert len(result)==8
    return result


def battery():
    assert parse_cells('0,2-4,63') == {0,2,3,4,63}
    assert grid('E','','56-63','48-55') == ['EEEEEEEE']*6+['UUUUUUUU','CCCCCCCC']
    try: grid('E','1','1','')
    except AssertionError: pass
    else: raise AssertionError('overlap accepted')
    print('joint holdout label compiler battery PASS 3')


def run():
    selected = pd.read_parquet(BASE/'selected.parquet')
    render = json.loads((BASE/'render_complete.json').read_text())
    blind = json.loads((BASE/'blind_sheets/complete.json').read_text())
    assert render['complete'] and blind['complete'] and len(selected)==96
    assert sha(BASE/'selected.parquet') == render['selection_sha256']
    proof = {r['image_uid']:r for r in render['original_photo_provenance']}
    assert len(proof)==96
    screen = read_screen()
    assert {g for q in screen.values() for group in q.values() for g in group} == set(selected.global_index.astype(int))
    assert {g for q in screen.values() for g in q['M']} == set(MIXED)
    labels={}; records=[]
    for row in selected.itertuples():
        g=int(row.global_index)
        if g in screen[row.source]['E']:
            lines,reason=grid('E','','',''),'whole exterior at coarse and cell review scale'
        elif g in screen[row.source]['C']:
            lines,reason=grid('C','','',''),'no usable exterior at coarse and cell review scale'
        else:
            default,e,c,u,reason=MIXED[g]
            lines=grid(default,e,c,u)
        path=BASE/'images'/f'{row.image_uid}.jpg'
        assert sha(path)==proof[row.image_uid]['review_sha256']
        assert len(lines)==8 and all(len(q)==8 and set(q)<={'E','C','U'} for q in lines)
        labels[str(g)]=dict(image_uid=row.image_uid,source=row.source,rows=lines,reason=reason)
        records.extend(dict(global_index=g,image_uid=row.image_uid,source=row.source,
                            cell=i,visual_label=label)
                       for i,label in enumerate(''.join(lines)))
    assert len(labels)==96 and len(records)==6144
    OUT.mkdir(exist_ok=True)
    path=OUT/'labels.json'
    path.write_text(json.dumps(dict(review='one reviewer, before atom scores; coarse screen retained separately',
                                   labels=labels),indent=2)+'\n')
    table=pd.DataFrame(records).sort_values(['global_index','cell'])
    table.to_parquet(OUT/'cells.parquet',index=False)
    group=table.groupby('global_index').visual_label.agg(lambda q:set(q))
    report=dict(complete=True,photos=96,cells=6144,
        counts={k:int(v) for k,v in table.visual_label.value_counts().items()},
        mixed_photos=int(sum({'E','C'} <= v for v in group)),
        all_exterior=int(sum(v=={'E'} for v in group)),
        no_exterior=int(sum('E' not in v for v in group)),
        inputs={str(p):sha(p) for p in (Path(__file__),SCREEN,BASE/'selected.parquet',
            BASE/'render_complete.json',BASE/'blind_sheets/complete.json')},
        products={name:sha(OUT/name) for name in ('labels.json','cells.parquet')},
        scope='Single-reviewer blind exact-photo 8x8 content labels; U retained for unresolved boundaries; selected challenge, not population truth.')
    (OUT/'complete.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k not in ('inputs','products')},indent=2))


if __name__=='__main__':
    import sys
    assert len(sys.argv)==2 and sys.argv[1] in ('battery','run')
    {'battery':battery,'run':run}[sys.argv[1]]()
