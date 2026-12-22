#!/usr/bin/env python3
"""Freeze one-reader, score-blind judgments of prospective mask-v1-panel exact images."""
import hashlib
import json
from pathlib import Path

import pandas as pd

ROOT=Path(__file__).resolve().parents[2]
BASE=ROOT/'graph_pipeline/outputs_v2_vitl_exterior_mask_v1_20260925/validation'
OUT=BASE/'cell_labels'

# E means visibly exterior environment, broadly including streets, buildings,
# infrastructure, farms, vegetation, snow and outdoor objects. C is enclosed
# interior, capture equipment, or an image with no recoverable exterior. U is
# a cell whose 28x28 pixels mix those contents or cannot be read confidently.
# Photo/numbered-grid judgments were made before any prospective mask-v1-panel score join.
ALL_C={14523569:'enclosed parking garage and capture vehicle',8983349:'indoor cake display; no readable exterior'}
MIXED={
7341318:('E','','','5,13,21','small lens flare across sky'),
10339459:('E','','56-63','','dashboard below road'),
11616189:('E','','56-59','60-63','hood below motorway'),
14561885:('E','','56-63','54-55','dashboard below road'),
16505838:('E','','','56-59','tiny lower hood boundary'),
10195754:('E','','48-63','','dashboard below city street'),
10886615:('E','','','60-61','small camera apparatus at lower edge'),
11230864:('E','','','58-63','thin dashboard boundary'),
11438394:('E','','56-63','','dashboard below exterior road'),
12940306:('E','','57-61','56,62-63','hood below motorway'),
3207886:('E','','51-53,58-63','50,54-55,57','large camera wearer helmet below fields'),
3206766:('E','','56-61','62-63','camera vehicle hood below woodland'),
3929600:('E','','51-54,59-63','50,55,58','red camera vehicle roof below houses'),
3453719:('E','','','59-61','small helmet boundary below field'),
5067017:('E','','59-61','51-53','camera rig below motorway'),
6725040:('E','','','60-62','small helmet boundary below street'),
9687999:('E','','48-63','','hood dashboard and reflections below street'),
9825973:('E','','','56-60','thin hood boundary below exterior building'),
9372851:('E','','56-63','54-55','dashboard below road'),
9244774:('E','','48-63','','dashboard below road and mountains'),
9086262:('E','','56-63','54-55','dashboard below wooded road'),
9584362:('E','','','56-59','tiny hood boundary below town road'),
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
            whole_view=('mixed' if len(set(y))>1 else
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
    print('prospective mask-v1 blind labels',result['label_counts'],result['whole_view_counts'])


if __name__=='__main__':main()
