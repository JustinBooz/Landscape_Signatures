#!/usr/bin/env python3
"""Freeze one-reader, score-blind judgments of fourth-panel exact images."""
import hashlib
import json
from pathlib import Path

import pandas as pd

ROOT=Path(__file__).resolve().parents[2]
BASE=ROOT/'graph_pipeline/outputs_v2_vitl_regionfirst_f3_intact_20260925/exterior_part_fourth_challenge'
OUT=BASE/'cell_labels'

# E means visibly exterior environment, broadly including streets, buildings,
# infrastructure, farms, vegetation, snow and outdoor objects. C is enclosed
# interior, capture equipment, or an image with no recoverable exterior. U is
# a cell whose 28x28 pixels mix those contents or cannot be read confidently.
# Photo/numbered-grid judgments were made before any fourth-panel score join.
ALL_C={
    7788621:'nearly uniform dark and noisy frame, no readable exterior',
    8738960:'rail tunnel interior',
    9006252:'coffee cup/table interior close view',
    8914861:'indoor portrait against studio backdrop',
    10380869:'enclosed parking garage and vehicle foreground',
    11929321:'road tunnel interior and vehicle foreground',
    15401086:'road tunnel interior and vehicle foreground',
    16374699:'road tunnel interior and vehicle foreground',
    16498646:'uniform blurred/occluded frame, no readable exterior',
    3228527:'road tunnel interior',
    4935935:'vehicle cabin close view with no readable exterior',
    5696994:'dark enclosed interior, no readable exterior',
    9284457:'road tunnel interior and dashboard',
    9274205:'road tunnel interior and dashboard',
}

# (default, E override, C override, U override, reason). Cell overrides refer
# only to visible photograph contents, never source or candidate evidence.
MIXED={
    7279690:('E','','56-62','55,63','white camera vehicle hood below suburban street'),
    8673748:('E','','57-62','56,63','white hood below built street'),
    7508184:('E','','3-4,56-62','2,5-7,55,63','upper mirror/camera bracket and lower white hood'),
    8765398:('E','','49-63','48','camera vehicle hood below exterior road'),
    8812663:('E','','24-25,32-37,40-45,48-53','23,26,31,38,39,46,47,54','hand and berries in exterior flowering shrubs'),
    8889992:('E','','49-51,57-60','48,52,56,61','camera wearer helmet in mountain view'),
    413131:('E','','','48-63','forest road visible above severely smeared lower image'),
    15956689:('E','','48-63','','road exterior above broad vehicle/dashboard band'),
    12774983:('E','','48-63','','village street above broad vehicle/dashboard band'),
    11013398:('E','','56-63','','alpine town road above dark camera vehicle band'),
    3097880:('E','','49-63','48','buildings and alley over red camera vehicle roof'),
    3127831:('E','','56-57','48-49,58','dark trees with small red helmet edge'),
    3138214:('E','','56-61','62','path and vegetation over red hood'),
    3232411:('E','','51-53,57-62','50,54,56,63','rural road over white camera roof and mount'),
    3178675:('C','17-20,25-28,33-36','',
             '16,21,24,29,32,37,40-44,48-52',
             'snow slope visible through ski lift cabin window and frame'),
    3198295:('E','','50-52,58-59','49,53,57,60','woodland path with lower pack/camera gear'),
    3083089:('E','','48-53,56-62','47,54-55,63','snow mountains with prominent camera wearer helmet'),
    3555900:('E','','58-62','57,63','snow slope with lower yellow helmet'),
    3548774:('E','','47,52-55,59-62','46,48-51,56-58,63','snow slope with right lower yellow helmet'),
    5038443:('E','','50-63','49','town street above white camera vehicle roof'),
    6516471:('E','','58-61','57,62','motorway exterior with tiny white camera vehicle hood'),
    5455757:('E','','59-61','58,62','road exterior with lower motorcycle camera rig'),
    5238372:('E','','56-63','','street with dark camera vehicle foreground'),
    9658671:('E','','48-63','','mountain road with broad dashboard/windscreen foreground'),
    9246399:('E','','48-63','','road and mountains above broad dashboard'),
    9566440:('E','','48-63','40-47','dark exterior hills above broad dashboard'),
    9928837:('E','','48-63','','rainy road exterior above broad dashboard'),
    9019179:('E','','56-63','','town street above light dashboard'),
    9064905:('E','','','60-61','alpine road with tiny lower camera text overlay'),
}


def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for chunk in iter(lambda:f.read(8<<20),b''):h.update(chunk)
    return h.hexdigest()


def indices(s):
    result=set()
    if not s:return result
    for part in s.split(','):
        if '-' in part:
            a,b=map(int,part.split('-'));assert 0<=a<=b<64
            result.update(range(a,b+1))
        else:
            i=int(part);assert 0<=i<64;result.add(i)
    return result


def labels(default,e,c,u):
    override={k:indices(v) for k,v in [('E',e),('C',c),('U',u)]}
    assert not (override['E']&override['C'] or override['E']&override['U']
                or override['C']&override['U'])
    row=[default]*64
    for k,js in override.items():
        for j in js:row[j]=k
    return row


def main():
    selection=json.loads((BASE/'selection_complete.json').read_text())
    render=json.loads((BASE/'render_complete.json').read_text())
    assert selection['complete'] and render['complete']
    s=pd.read_parquet(BASE/'selected.parquet')
    assert len(s)==80 and s.global_index.is_unique
    wanted=set(s.global_index.astype(int))
    assert set(ALL_C).isdisjoint(MIXED) and set(ALL_C|MIXED)==(set(ALL_C)|set(MIXED))
    assert (set(ALL_C)|set(MIXED))<=wanted
    cells=[];photos=[]
    for r in s.itertuples():
        g=int(r.global_index)
        if g in ALL_C:
            default='C';e=c=u='';reason=ALL_C[g]
        elif g in MIXED:
            default,e,c,u,reason=MIXED[g]
        else:
            default='E';e=c=u='';reason='visible exterior environment'
        y=labels(default,e,c,u)
        assert len(y)==64
        photos.append(dict(global_index=g,image_uid=r.image_uid,source=r.source,
            stratum=r.stratum,whole_view=('mixed' if len(set(y))>1 else
                                        'exterior' if y[0]=='E' else
                                        'no_exterior' if y[0]=='C' else 'uncertain'),
            reason=reason,n_E=y.count('E'),n_C=y.count('C'),n_U=y.count('U')))
        cells.extend(dict(global_index=g,cell=j,visual_label=v) for j,v in enumerate(y))
    p=pd.DataFrame(photos);q=pd.DataFrame(cells)
    assert len(p)==80 and len(q)==5120 and q[['global_index','cell']].duplicated().sum()==0
    OUT.mkdir(exist_ok=True)
    pp=OUT/'photos.parquet';qp=OUT/'cells.parquet'
    if pp.exists():pd.testing.assert_frame_equal(pd.read_parquet(pp),p,check_exact=True)
    else:p.to_parquet(pp,index=False)
    if qp.exists():pd.testing.assert_frame_equal(pd.read_parquet(qp),q,check_exact=True)
    else:q.to_parquet(qp,index=False)
    image_hashes={f'g{int(r.global_index)}':{
        'original':sha(BASE/'images'/f'{r.image_uid}.jpg'),
        'grid':sha(BASE/'numbered_grids'/f'g{r.global_index}.jpg')}
        for r in s.itertuples()}
    result=dict(complete=True,photos=80,cells=5120,
        label_counts={k:int((q.visual_label==k).sum()) for k in 'ECU'},
        whole_view_counts={str(k):int(v) for k,v in p.whole_view.value_counts().items()},
        source_counts={str(k):int(v) for k,v in p.source.value_counts().items()},
        inputs={str(x):sha(x) for x in [Path(__file__),BASE/'selected.parquet',
            BASE/'selection_complete.json',BASE/'render_complete.json']},
        exact_images=image_hashes,
        products={str(x):sha(x) for x in [pp,qp]},
        scope='One-reader score-blind 8x8 E/C/U visual judgments; ambiguous boundaries U')
    (OUT/'complete.json').write_text(json.dumps(result,indent=2)+'\n')
    print('fourth blind labels',result['label_counts'],result['whole_view_counts'])


if __name__=='__main__':main()
