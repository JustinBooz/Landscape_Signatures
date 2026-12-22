#!/usr/bin/env python3
"""Expand blind, hand-reviewed exact-photo 8x8 E/C/U labels; no model scores."""
import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / 'graph_pipeline/outputs_v2_vitl_regionfirst_f3_intact_20260925/within_image_atom_validation'
SCREEN = ROOT / 'v2/review_2026-09-25/within_image_atom_validation_photo_screen.md'
OUT = BASE / 'cell_labels'

# Overrides are transcribed from the numbered original-photo grids, without
# consulting atom scores, old bits, geodata, captions or segmentation maps.
# Format: default label, C cells, U cells, visual reason. All unspecified
# cells take the default. Ambiguous 8x8 boundaries become U, never forced C.
MIXED = {
    7407885: ('E','57-62','51-54,56,63','white camera-vehicle hood at lower edge'),
    7347868: ('E','57-62','56,63','white camera-vehicle hood at lower edge'),
    6781234: ('E','57-62','56,63','white camera-vehicle hood at lower edge'),
    7953973: ('E','57-62','56,63','white camera-vehicle hood at lower edge'),
    7728084: ('E','57-62','56,63','white camera-vehicle hood at lower edge'),
    8731300: ('E','9,17,25,33,41,49,57','2,10,18,26,34,42,50,58','view past train-window frame onto exterior railway'),
    8720047: ('E','26-28,34-36,42-44','25,29,33,37,41,45','exterior rail portal with enclosed dark opening'),
    8756767: ('E','56-59','','exterior motorway through vehicle with lower dashboard'),
    8766524: ('E','24-26,32-34,40-42','23,27,31,35,39,43','train outside enclosed rail-portal opening'),
    8975997: ('E','51-55,56-63','49-50','open road with camera-vehicle nose'),
    8813178: ('E','48-63','','village exterior with foreground vehicle hood'),
    8907342: ('E','56-63','','dusk exterior road with lower windshield/dashboard'),
    8926477: ('E','34-35,42-43','26-27,33,36,41,44','exterior mountain road and enclosed tunnel opening'),
    426448: ('E','','','street and trees remain readable throughout'),
    2990: ('E','','','rural road and fields remain readable throughout'),
    1625767: ('E','48-63','','forest road with opaque lower spherical-camera artifact'),
    88919: ('E','59-60','50-52,57-58,61','built exterior with lower nadir/camera artifact'),
    12346179: ('E','','','motorway exterior without a separable apparatus cell'),
    15267004: ('C','','','severe defocus leaves no readable exterior at 8x8 scale'),
    11763715: ('E','56-63','','exterior street with lower dashboard'),
    11459917: ('E','56-63','','exterior street with lower dashboard'),
    10995349: ('E','56-63','','glary exterior road with lower dashboard'),
    13897401: ('E','56-63','','sunlit built exterior with lower dashboard'),
    12810208: ('E','56-59','48-49,60','roadside exterior with dark camera-vehicle foreground'),
    15534996: ('E','58-61','57,62','field and path with bicycle apparatus at lower edge'),
    3189992: ('E','48-53,56-62','','wooded road with red camera-vehicle hood'),
    3094973: ('E','60-62','53-55,59,63','snowy village with dark lower camera gear'),
    3210015: ('E','56-62','63','open rural road with white camera-vehicle hood'),
    3088354: ('E','58-61','57,62','tree-lined lane with white lower camera hood'),
    3131966: ('E','48-49,56-57','','rural path with red camera-side gear'),
    3152630: ('E','43-46,49-54,57-63','42,47-48,55-56','forest trail with lower cycling apparatus'),
    3224068: ('E','45-46,51-55,58-63','44,47,50,57','mountain scene with foreground ski apparatus'),
    3097169: ('E','57-62','56,63','wooded road with white camera-vehicle hood'),
    3130030: ('E','56-62','55,63','rural road with white camera-vehicle hood'),
    3387264: ('E','42-44,48-52,56-60','41,45,53,61','open fields with large white camera vehicle'),
    3826500: ('E','50-53,56-61','49,54,62','ski slope with yellow camera helmet/gear'),
    6254631: ('E','58-61','57,62','road and power lines with white camera-vehicle hood'),
    4382634: ('E','48-51,56-59','40,47,52,60','village exterior with camera-side vehicle/clothing'),
    3904854: ('E','56-61','48-52,62','rural road with red camera-vehicle hood'),
    3781194: ('E','52-54,58-62','51,55,57,63','ski slope with yellow lower camera gear'),
    9261603: ('E','56-59','60','wide exterior road with lower dashboard'),
    9627612: ('E','56-63','','mountain town exterior with lower dashboard'),
    9068780: ('E','7,15,23,31,39,47,55,63','6,14,22,30,38,46,54,62','forest road with right-side camera/vehicle frame'),
    9476342: ('E','56-61','0-39,62-63','legible night road; unreadable dark sky and lower dashboard'),
    9690246: ('E','56-63','','town street with lower dashboard'),
    9759083: ('E','48-54,56-62','47,55,63','mountain road with broad lower dashboard'),
    9434896: ('E','0-4,56-59','5,60','village road seen past vehicle roof and lower dashboard'),
}


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(8 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def cells(text):
    result = set()
    if not text:
        return result
    for part in text.split(','):
        part = part.strip()
        if '-' in part:
            a,b = map(int, part.split('-'))
            assert a <= b
            result.update(range(a,b+1))
        else:
            result.add(int(part))
    assert all(0 <= x < 64 for x in result)
    return result


def grid(default, c_text, u_text):
    assert default in 'ECU'
    c,u = cells(c_text),cells(u_text)
    assert not (c & u)
    chars = [default]*64
    for i in c: chars[i] = 'C'
    for i in u: chars[i] = 'U'
    return [''.join(chars[i:i+8]) for i in range(0,64,8)]


def screen_groups():
    groups = {}
    for line in SCREEN.read_text().splitlines():
        if not line.startswith('| ') or line.startswith('| Source'):
            continue
        p = [v.strip() for v in line.strip().strip('|').split('|')]
        if len(p) != 4 or p[0] == '---':
            continue
        src = p[0].lower().replace(' ','_')
        groups[src] = {name: [int(x) for x in re.findall(r'\b\d{4,}\b', cell)]
                       for name,cell in zip('ECM',p[1:])}
    assert len(groups) == 8
    return groups


def battery():
    assert cells('0,2-4,63') == {0,2,3,4,63}
    assert grid('E','56-63','48-55') == ['EEEEEEEE']*6+['UUUUUUUU','CCCCCCCC']
    try: grid('E','1-2','2-3')
    except AssertionError: pass
    else: raise AssertionError('overlap accepted')
    print('blind label compiler battery PASS 3')


def run():
    selected = pd.read_parquet(BASE / 'selected.parquet')
    render = json.loads((BASE / 'render_complete.json').read_text())
    assert render['complete'] and len(selected) == 96
    assert sha(BASE / 'selected.parquet') == render['selection_sha256']
    proof = {r['image_uid']:r for r in render['original_photo_provenance']}
    groups = screen_groups()
    a = {g for q in groups.values() for v in q.values() for g in v}
    assert a == set(selected.global_index.astype(int)) and len(a)==96
    expected_mixed = {g for q in groups.values() for g in q['M']}
    assert expected_mixed == set(MIXED) and len(MIXED)==47
    out = {};records=[]
    for row in selected.itertuples():
        g = int(row.global_index)
        q = groups[row.source]
        if g in q['E']:
            lines,reason = grid('E','',''), 'whole exterior at 8x8 review scale'
        elif g in q['C']:
            lines,reason = grid('C','',''), 'no usable exterior at 8x8 review scale'
        else:
            default,c,u,reason = MIXED[g]
            lines = grid(default,c,u)
        assert len(lines)==8 and all(len(s)==8 and set(s)<={'E','C','U'} for s in lines)
        image_path = BASE / 'images' / f'{row.image_uid}.jpg'
        assert sha(image_path) == proof[row.image_uid]['review_sha256']
        out[str(g)] = dict(image_uid=row.image_uid, source=row.source,
                          rows=lines, reason=reason)
        for j,char in enumerate(''.join(lines)):
            records.append(dict(global_index=g,image_uid=row.image_uid,
                source=row.source,cell=j,visual_label=char))
    assert len(out)==96 and len(records)==6144
    OUT.mkdir(exist_ok=True)
    labels_path = OUT / 'labels.json'
    labels_path.write_text(json.dumps(dict(review='one reviewer, blinded to atom scores',
        labels=out),indent=2)+'\n')
    df = pd.DataFrame(records).sort_values(['global_index','cell'])
    df.to_parquet(OUT / 'cells.parquet',index=False)
    summary = df.groupby(['source','visual_label']).size().unstack(fill_value=0)
    report = dict(complete=True,photos=96,cells=6144,
        counts={k:int(v) for k,v in df.visual_label.value_counts().items()},
        mixed_photos=int(df.groupby('global_index').visual_label.nunique().ge(2).sum()),
        inputs={str(p):sha(p) for p in (Path(__file__), SCREEN,
            BASE / 'selected.parquet', BASE / 'render_complete.json',
            BASE / 'blind_sheets/complete.json')},
        products={'labels.json':sha(labels_path),'cells.parquet':sha(OUT/'cells.parquet')},
        scope='Single-reviewer 8x8 photograph labels; no atom score consulted. Boundary uncertainty explicitly U.')
    (OUT / 'complete.json').write_text(json.dumps(report,indent=2)+'\n')
    print(summary.to_string());print(json.dumps({k:v for k,v in report.items() if k not in ('inputs','products')},indent=2))


if __name__=='__main__':
    import sys
    assert len(sys.argv)==2 and sys.argv[1] in ('battery','run')
    {'battery':battery,'run':run}[sys.argv[1]]()
