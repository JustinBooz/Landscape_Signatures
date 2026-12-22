#!/usr/bin/env python3
"""Compile blind E/C/U judgments before joining atom scores."""
import hashlib
import json
import re
from pathlib import Path

import pandas as pd

ROOT=Path(__file__).resolve().parents[2]
BASE=ROOT/'graph_pipeline/outputs_v2_vitl_regionfirst_f3_intact_20260925/exterior_part_third_challenge'
SCREEN=ROOT/'v2/review_2026-09-25/exterior_part_third_photo_screen.md'
OUT=BASE/'cell_labels'
SOURCES={'Apple':'apple','Commons':'commons','Flickr':'flickr','Google':'google',
         'Mapillary expansion':'mapillary_expansion','Mapillary pano':'mapillary_pano',
         'Mapillary pano CH':'mapillary_pano_ch','Mapillary sequence':'mapillary_sequence'}

# Default, explicit E/C/U overrides, visual reason. Judged on exact numbered
# grids; doubtful mixed boundaries stay U. No atom score or old part bit read.
MIXED={
 6950956:('E','','58-61','57,62','white camera-vehicle hood under exterior street'),
 8879669:('C','3-5,10-13,18-21,27-29,35-37,43-45,52-53','',
          '2,6,9,14,17,22,26,30,34,38,42,46,51,54',
          'snow mountain through enclosed cabin window; people/frame inside'),
 14251684:('E','','48-63','','street above broad dark dashboard'),
 11743535:('E','','48-63','','motorway above broad dark dashboard'),
 10979587:('E','','56-63','','tree-lined street above dark lower vehicle band'),
 10928315:('E','','56-63','','winter street above dark lower vehicle band'),
 12721670:('C','48-55','','32-47,56-63',
           'night road/lights readable in a lower strip; rest dark or ambiguous'),
 12295294:('C','48-55','','40-47,56-63',
           'night road visible only low in frame; most scene unreadable'),
 3138594:('E','','59-63','52-55,58','snow piste above yellow foreground helmet'),
 3216836:('E','','48-63','','field above broad dark camera-vehicle roof'),
 3101518:('E','','','56-63','snow and cableway with small ski/gear tips at lower edge'),
 3207799:('E','','59-61','58,62','field above small dark camera foreground'),
 3096582:('E','','52-55,59-63','50-51,58','woodland path with lower-right pack/camera gear'),
 5276159:('E','','50-55,58-63','49,57','rural road above broad white vehicle roof'),
 4087076:('E','','49-53,57-60','48,54,56,61','snow scene with large central helmet'),
 3778566:('E','','48,56-63','49','snow piste above helmet and ski gear'),
 3715506:('E','','','56-61','snow piste with small ski/gear tips'),
 3507532:('E','','52-54,58-62','51,55,57,63','road above red vehicle hood'),
 3315592:('E','','52-54,59-61','51,55,58,62','road above white vehicle hood'),
 9781159:('E','','','59-61','dusk road with possible small lower vehicle edge'),
 9807279:('C','26-29,32-55','','24-25,30-31,56-63',
          'night road strip under black scene and overlaid lower camera text'),
 9103857:('E','','56-63','','green road exterior above dark dashboard'),
 9920438:('E','','48-63','','road exterior above broad lower vehicle band'),
 9386584:('E','','56-63','','built road exterior above dark dashboard'),
 9101488:('E','','56-63','','rock-and-road exterior above gray vehicle hood'),
}
# Extra grid checks where coarse E/C hid only ambiguous content. These do not
# promote a formerly no-exterior scene to usable exterior.
EXTRA={
 16103588:('C','','','34-36','enclosed tunnel with tiny distant blue exit'),
 14374998:('C','','','34-36','orange-lit tunnel with tiny distant exit'),
 1506887:('E','','','56-63','exterior road visible despite strong motion blur'),
 2034100:('E','','','56-63','exterior slope visible despite lower motion blur'),
}


def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(8<<20),b''):h.update(b)
    return h.hexdigest()


def cells(value):
    out=set()
    for part in value.split(',') if value else []:
        q=part.strip()
        if '-' in q:
            lo,hi=map(int,q.split('-'));assert 0<=lo<=hi<64
            out.update(range(lo,hi+1))
        else:
            k=int(q);assert 0<=k<64;out.add(k)
    return out


def grid(default,e,c,u):
    assert default in 'ECU'
    E,C,U=map(cells,[e,c,u]);assert not (E&C or E&U or C&U)
    q=[default]*64
    for label,indices in [('E',E),('C',C),('U',U)]:
        for i in indices:q[i]=label
    return [''.join(q[i:i+8]) for i in range(0,64,8)]


def read_screen():
    result={}
    for line in SCREEN.read_text().splitlines():
        if not line.startswith('| '):continue
        parts=[x.strip() for x in line.strip().strip('|').split('|')]
        if len(parts)!=4 or parts[0] not in SOURCES:continue
        src=SOURCES[parts[0]]
        result[src]={label:{int(x) for x in re.findall(r'\b\d{4,}\b',field)}
                     for label,field in zip('EMC',parts[1:])}
    assert len(result)==8
    return result


def battery():
    assert cells('0,2-4,63')=={0,2,3,4,63}
    assert grid('E','','56-63','48-55')==['EEEEEEEE']*6+['UUUUUUUU','CCCCCCCC']
    assert len(MIXED)==25 and len(EXTRA)==4
    print('third challenge label compiler battery PASS 3')


def run():
    selected=pd.read_parquet(BASE/'selected.parquet')
    render=json.loads((BASE/'render_complete.json').read_text())
    assert len(selected)==80 and render['complete'] and render['photos']==80
    assert render['selection_sha256']==sha(BASE/'selected.parquet')
    proof={r['image_uid']:r for r in render['original_photo_provenance']}
    screen=read_screen()
    listed={g for s in screen.values() for q in s.values() for g in q}
    assert listed==set(selected.global_index.astype(int))
    assert {g for q in screen.values() for g in q['M']}==set(MIXED)
    assert set(EXTRA)<=listed and not (set(EXTRA)&set(MIXED))
    labels={};rows=[]
    for item in selected.itertuples():
        g=int(item.global_index)
        if g in MIXED:default,e,c,u,reason=MIXED[g]
        elif g in EXTRA:default,e,c,u,reason=EXTRA[g]
        elif g in screen[item.source]['E']:default,e,c,u,reason='E','','','','visible exterior at grid review scale'
        else:
            assert g in screen[item.source]['C']
            default,e,c,u,reason='C','','','','no readable exterior at grid review scale'
        picture=BASE/'images'/f'{item.image_uid}.jpg'
        assert sha(picture)==proof[item.image_uid]['review_sha256']
        lines=grid(default,e,c,u)
        labels[str(g)]=dict(image_uid=item.image_uid,source=item.source,
                            rows=lines,reason=reason)
        rows.extend(dict(global_index=g,image_uid=item.image_uid,source=item.source,
                         cell=i,visual_label=label)
                    for i,label in enumerate(''.join(lines)))
    assert len(labels)==80 and len(rows)==80*64
    OUT.mkdir(exist_ok=True)
    (OUT/'labels.json').write_text(json.dumps(dict(
        review='one blind reader on exact originals and numbered grids; no score join',
        labels=labels),indent=2)+'\n')
    table=pd.DataFrame(rows).sort_values(['global_index','cell'])
    table.to_parquet(OUT/'cells.parquet',index=False)
    types=table.groupby('global_index').visual_label.agg(lambda x:set(x))
    result=dict(complete=True,photos=80,cells=80*64,
        counts={k:int(v) for k,v in table.visual_label.value_counts().items()},
        mixed_photos=int(sum({'E','C'}<=x for x in types)),
        all_E=int(sum(x=={'E'} for x in types)),
        no_E=int(sum('E' not in x for x in types)),
        inputs={str(p):sha(p) for p in [Path(__file__),SCREEN,BASE/'selected.parquet',
                                       BASE/'render_complete.json']},
        products={p:sha(OUT/p) for p in ['labels.json','cells.parquet']},
        scope='Single blind reviewer labels on score-stratified exact-photo challenge; U explicit; no national prevalence')
    (OUT/'complete.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k not in ['inputs','products']},indent=2))


if __name__=='__main__':
    import sys
    assert len(sys.argv)==2 and sys.argv[1] in ('battery','run')
    {'battery':battery,'run':run}[sys.argv[1]]()
