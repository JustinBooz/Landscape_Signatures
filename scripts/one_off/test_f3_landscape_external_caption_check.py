"""Check disjoint UID selection and literal caption support on a planted panel."""
import numpy as np
import pandas as pd
from f3_landscape_external_caption_check import metadata,probe,replicate_terms

def main():
    frame=pd.DataFrame(dict(image_uid=['a','b','c','d'],global_index=[0,1,2,3],
                            lv95_easting=[0.,1.,2.,3.],lv95_northing=[0.,0.,0.,0.],
                            source=['M','M','F','F']))
    selected=metadata({'a','b','c','d'},{'a'},{'b'},[frame.iloc[:2],frame.iloc[2:]])
    assert selected.image_uid.tolist()==['c','d']
    try:metadata({'a','b','c','d'},{'a'},{'b'},[frame.iloc[2:],frame.iloc[2:]])
    except AssertionError:pass
    else:raise AssertionError('Duplicate/missing manifest rows accepted')
    n=500;uids=[f'u{i}' for i in range(n)]
    panel=pd.DataFrame(dict(image_uid=uids,source=['M']*250+['F']*250,scene_weight=np.ones(n)))
    cap=pd.DataFrame(dict(image_uid=uids,model=['gemma4']*n,
                          terms=[['forest'] if i%2 else [] for i in range(n)]))
    score=np.arange(n)%2;table,counts=probe(score[:,None].astype(float),cap,panel)
    assert counts['gemma4']['rows']==250 # Empty captions are unknown, not negatives.
    assert not table.query("term == 'forest'").supported.any()
    cap['terms']=[['rock'] if i%2==0 else ['forest'] for i in range(n)]
    table,counts=probe(score[:,None].astype(float),cap,panel)
    assert counts['gemma4']['rows']==500 and counts['gemma4']['positive']['forest']==250
    assert table.query("term == 'forest' and mode == 'ordinary'").iloc[0].correlation>0.99
    sheet=dict(thresholds=[[.25],[.75]],axes=[dict(model='gemma4',axis_0based=0,supported=True,
                                                   positive_terms=['forest'],negative_terms=['rock'])])
    ref=pd.DataFrame(dict(model=['gemma4','gemma4'],axis_0based=[0,0],
                          term=['forest','rock'],difference=[.8,-.8]))
    terms=replicate_terms(score[:,None].astype(float),cap,panel,sheet,ref,'iso')
    assert len(terms)==2 and terms.supported.all()
    assert np.isclose(terms.query("term == 'forest'").iloc[0].external_difference,1)
    assert np.isclose(terms.query("term == 'rock'").iloc[0].external_difference,-1)
    print('PASS: disjoint UID mapping, duplicate refusal, caption support, planted association and frozen pole terms')

if __name__=='__main__':main()
