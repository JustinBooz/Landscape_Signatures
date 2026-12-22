"""Focused known-answer delivery check, not a scientific validation of the index."""
import gzip, hashlib, json, tempfile
from pathlib import Path
import numpy as np
import pandas as pd
from visual_analogue_dispersion import package, MODEL, METRIC, MEASURES, SCORES
from plonk_homogeneity import sha

def check():
    with tempfile.TemporaryDirectory(prefix='analogue-package-check-') as name:
        root=Path(name);source=root/'source';stage=root/'stage';source.mkdir();(stage/'atlas/current_manifold').mkdir(parents=True)
        config=dict(default_k=32,ks=[16,32,64],default_radius_km=20,radii_m=[1000,5000,20000,50000,100000]);(source/'INPUTS.json').write_text(json.dumps(config))
        f=pd.DataFrame(dict(capture_id=[1,2,3,4],capture_e=[2600010.,2600020.,2600030.,2620000.],capture_n=[1200010.,1200020.,1200030.,1200000.],
          source_code=[0,1,2,3],supported=[True,True,False,True],n_supported_views=[4,4,1,4],independent_support_eligible=[True,False,False,True],closest_id=[10,11,-1,12],closest_distance=[.1,.2,np.nan,.3]))
        for key in MEASURES:f[key]=[.25,.5,np.nan,.9]
        for r in [1,5,20,50,100]:f['dispersion_gt_'+str(r)+'_km']=[.8-r/200,.6-r/200,np.nan,.9-r/200]
        f.to_parquet(source/'points.parquet',index=False)
        (source/'NATIONAL.json').write_text(json.dumps(dict(complete=True,model=MODEL,axes=2112,metric_id=METRIC,captures=4,reference_count=100,config=config,identity_hash=sha(source/'INPUTS.json'),files=[dict(file='points.parquet',sha256=sha(source/'points.parquet'),rows=4)])))
        cells=pd.DataFrame(dict(e=[2600250.,2620250.],n=[1200250.,1200250.],captures=[3,1]));cells.to_parquet(root/'cells.parquet',index=False)
        area=np.zeros((2,12),dtype='<f4');area[:,:3]=cells.to_numpy();geom=stage/'atlas/current_manifold/areas.gz';geom.write_bytes(gzip.compress(area.tobytes(),mtime=0))
        (stage/'atlas/current_manifold/MANIFOLD.json').write_text(json.dumps(dict(areas=dict(url='/atlas/current_manifold/areas.gz',sha256=sha(geom),shape=[2,12]))))
        m=package(stage,source,include_examples=False,cells=root/'cells.parquet');assert m['captures']==4 and m['supported']==3 and m['default_radius_km']==20
        assert np.allclose(m['display']['colour_domains']['20'],np.quantile([.7,.5,.8],[.02,.98]))
        target=stage/'atlas/visual_analogue_dispersion';seen=[]
        for r in m['parts']:
            raw=gzip.decompress((target/r['file']).read_bytes());values={k:np.frombuffer(raw,dtype=v['dtype'],count=v['length'],offset=v['offset']) for k,v in r['layout'].items()}
            seen.extend(values['capture_id']);bad=values['supported']==0
            assert np.isnan(values['dispersion_gt_20_km'][bad]).all() and (values['closest_id'][bad]==-1).all()
        assert sorted(seen)==[1,2,3,4]
        r=m['manifold_summary'];raw=gzip.decompress((target/r['file']).read_bytes());q=r['layout']['mean_dispersion_gt_20_km'];scores=np.frombuffer(raw,dtype=q['dtype'],count=q['length'],offset=q['offset'])
        assert np.allclose(scores,[.6,.8])
        q=r['layout']['mean_support_fraction'];support=np.frombuffer(raw,dtype=q['dtype'],count=q['length'],offset=q['offset']);assert np.allclose(support,[.375,.9])
        return dict(pass_=True,checked=['source identity binding','all original IDs','unsupported stays missing','binary roundtrip','3D row join and capture conservation','equal-capture mean index','support separate from score','full supported-population colour endpoints'])
if __name__=='__main__':print(json.dumps(check()))
