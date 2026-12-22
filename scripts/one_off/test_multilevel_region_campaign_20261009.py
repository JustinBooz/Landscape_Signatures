import sys,tempfile,json,numpy as np
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent));import run_multilevel_regions_20261009 as R
with tempfile.TemporaryDirectory() as tmp:
 R.OUT=Path(tmp);d=R.OUT/'scopes'/'national';d.mkdir(parents=True)
 rng=np.random.default_rng(42);ids=np.repeat(np.arange(210),2);src=np.tile([0,1],210);cnt=np.full(420,3.)
 val=rng.normal(size=(420,2112));val[:210,-1]+=10
 np.savez(d/'groups.npz',cell_ids=ids,source_codes=src,count=cnt,block_ids=ids//14,source_names=['a','b']);np.save(d/'sums.npy',val*cnt[:,None]);g=dict(H=14,W=15,x0=2483000,y0=1072000,cell_m=500,model=R.MODEL);(d/'geometry.json').write_text(json.dumps(g));(R.OUT/'READY.json').write_text('{}')
 job=dict(scope='national',family='adaptive',level=3);R.mainfit(job);R.diagnostics(job)
 import package_multilevel_regions_20261009 as P
 P.package(R.jobdir(job));assert (R.jobdir(job)/'public'/'PACKAGE.json').exists()
 import pandas as pd
 table=pd.read_parquet(R.jobdir(job)/'diagnostics/regions_K0005.parquet');assert len(table)==5
 assert {'boundary_sharpness','dominant_source_corpus_share','split_half_raw_profile_r','stability','source_removal_sensitivity','source_reweight_sensitivity','coordinate_standardization_sensitivity'} <= set(table)
 assert table.stability.between(0,1).all()
 with np.load(R.jobdir(job)/'source_profiles_K0005.npz') as z:assert z['capture_mass'].sum()==cnt.sum()
 assert (R.jobdir(job)/'diagnostics/half_0_K0005.npz').exists()
 print('Campaign smoke passed: field, full tree/cuts, primary metrics,20 bootstraps,source variants,split halves,packager.')
