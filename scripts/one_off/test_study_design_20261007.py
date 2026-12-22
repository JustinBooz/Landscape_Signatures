import itertools,json,tempfile,subprocess,sys,unittest
from pathlib import Path
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from select_study_design_20261007 import upper_bound,information,logdet,efficiencies,coverage,replacement_coverage,separated,search,canonical_coordinates,digest
class Tests(unittest.TestCase):
 def setUp(self):
  self.rng=np.random.default_rng(2);self.x=np.column_stack([np.ones(8),np.linspace(-1,1,8)]);self.v=self.rng.normal(size=(8,3));self.xy=self.rng.uniform(0,1000,(8,2))
 def test_legacy_production_refuses_image_budget_misinterpretation(self):
  with tempfile.TemporaryDirectory() as directory:
   root=Path(directory);config=root/'config.json'
   for k in [18,16,15,14]:
    config.write_text(json.dumps(dict(mode='qualified_release',k=k,image_budget=18,qualified_frozen_release_attested=True)))
    cmd=[sys.executable,str(Path(__file__).with_name('select_study_design_20261007.py')),'--config',str(config),'--out',str(root/'out')]
    run=subprocess.run(cmd,capture_output=True,text=True)
    self.assertNotEqual(run.returncode,0)
    self.assertIn('18 images total',run.stderr)
    self.assertFalse((root/'out/DONE.json').exists())
 def test_tangent_bounds_exact_enumeration(self):
  for steps in [0,1,30]:
   c=upper_bound(self.x,4,steps,1e-9);vals=[logdet(information(self.x,list(s),c['transform'])) for s in itertools.combinations(range(8),4)];self.assertGreaterEqual(c['upper_bound']+1e-8,max(vals))
 def test_column_scale_invariance(self):
  a=upper_bound(self.x,4,30,1e-9);x=self.x*np.array([1e-6,1e6]);b=upper_bound(x,4,30,1e-9);np.testing.assert_allclose(efficiencies([self.x],[a],[0,2,5,7]),efficiencies([x],[b],[0,2,5,7]),rtol=1e-8)
 def test_singular_refusal(self):
  with self.assertRaises(ValueError):upper_bound(np.ones((8,2)),4,2,1e-5)
 def test_replacements(self):
  selected=[0,3,6];candidates=[1,2,4,5,7];w=np.arange(1,9.);scale=np.array([1.,2.,3.]);loss=replacement_coverage(self.v,self.v,w,scale,selected,candidates,block=3)
  for j in range(3):
   for ci,k in enumerate(candidates):
    trial=selected.copy();trial[j]=k;self.assertAlmostEqual(loss[j,ci],coverage(self.v,self.v,w,scale,trial),12)
 def test_weight_metric_invariance(self):
  w=np.ones(8);s=np.array([1.,2.,3.]);a=coverage(self.v,self.v,w,s,[0,3,6]);b=coverage(self.v*2,self.v*2,w*3,s*2,[0,3,6]);self.assertAlmostEqual(a,b)
 def test_separation(self):
  self.assertTrue(separated(np.array([[0,0],[3,4]]),[0,1],5));self.assertFalse(separated(np.array([[0,0],[3,4]]),[0,1],5.01));self.assertFalse(separated(np.array([[0,0],[0,0]]),[0,1],0))
 def test_canonical_coordinate_provenance(self):
  with tempfile.TemporaryDirectory() as directory:
   root=Path(directory);receipt=root/'DONE.json';receipt.write_text('{"rows":3}');part=root/'part-00000.parquet';pq.write_table(pa.table(dict(capture_id=[0,1,2],capture_e=[2600000.,2600001.,2600002.],capture_n=[1200000.,1200001.,1200002.])),part);checkpoint=part.with_suffix('.json');checkpoint.write_text(json.dumps(dict(sha256=digest(part))))
   ids=np.array([2,0]);xy=np.array([[2600002.,1200002.],[2600000.,1200000.]])
   canonical_coordinates(receipt,ids,xy)
   with self.assertRaisesRegex(ValueError,'differ from canonical'):canonical_coordinates(receipt,ids,xy+1)
   with self.assertRaisesRegex(ValueError,'identities'):canonical_coordinates(receipt,ids.astype(float),xy)
   checkpoint.write_text('{"sha256":"changed"}')
   with self.assertRaisesRegex(ValueError,'part changed'):canonical_coordinates(receipt,ids,xy)
 def test_feasible_search(self):
  c=upper_bound(self.x,4,30,1e-9);r=search(self.xy,self.v,self.v,np.ones(8),np.ones(3),[self.x],[c],np.array([.7]),4,0,2,8,8,0);self.assertIsNotNone(r['best']);self.assertGreaterEqual(min(r['best']['efficiency_lower_bounds']),.7)
 def test_resume_active_iteration(self):
  import select_study_design_20261007 as module
  c=upper_bound(self.x,4,10,1e-7);args=(self.xy,self.v,self.v,np.ones(8),np.ones(3),[self.x],[c],np.array([.7]),4,0,2,5,5,7)
  expected=search(*args)
  with tempfile.TemporaryDirectory() as directory:
   path=Path(directory)/'checkpoint.json';original=module.dump;calls=[0]
   def interrupt(p,value):
    original(p,value);calls[0]+=1
    if calls[0]==2:raise RuntimeError('simulated interruption')
   module.dump=interrupt
   try:
    with self.assertRaises(RuntimeError):search(*args,checkpoint=path)
   finally:module.dump=original
   saved=json.loads(path.read_text());actual=search(*args,checkpoint=path,resume=saved);self.assertEqual(actual['best']['selected'],expected['best']['selected']);self.assertAlmostEqual(actual['best']['coverage'],expected['best']['coverage'])
 def test_synthetic_18_cli_and_resume(self):
  with tempfile.TemporaryDirectory() as directory:
   p=Path(directory);n=36;xy=self.rng.uniform(0,10000,(n,2));v=self.rng.normal(size=(n,4));x=np.column_stack([np.ones(n),self.rng.normal(size=(n,2))]);ids=p/'ids.parquet';pq.write_table(pa.table(dict(capture_id=np.arange(n))),ids)
   for name,a in dict(xy=xy,visual=v,weights=np.ones(n),scales=np.ones(4),model=x).items():np.save(p/(name+'.npy'),a)
   receipt=p/'receipt.json';receipt.write_text('{"synthetic":true}');axes=p/'axes.json';axes.write_text(json.dumps(['a','b','c','d']))
   cfg=dict(mode='synthetic_certification',synthetic=True,k=18,candidate_ids=str(ids),candidate_xy=str(p/'xy.npy'),candidate_visual=str(p/'visual.npy'),reference_visual=str(p/'visual.npy'),reference_weights=str(p/'weights.npy'),axis_scales=str(p/'scales.npy'),models=[dict(name='synthetic',matrix=str(p/'model.npy'),ids=str(ids))],minimum_separation_m=0,minimum_relative_efficiency=.5,starts=2,iterations=3,proposals_per_iteration=12,seed=1,relaxation_iterations=10,relaxation_gap=1e-5,population_receipt=str(receipt),eligibility_receipt=str(receipt),release_receipt=str(receipt),all_replacements=True,candidate_visual_ids=str(ids),candidate_xy_ids=str(ids),reference_ids=str(ids),reference_weight_ids=str(ids),reference_id_column='capture_id',axis_ids=str(axes),release_axis_ids=str(axes))
   config=p/'config.json';config.write_text(json.dumps(cfg));cmd=[sys.executable,str(Path(__file__).with_name('select_study_design_20261007.py')),'--config',str(config),'--out',str(p/'out')]
   run=subprocess.run(cmd,capture_output=True,text=True);self.assertEqual(run.returncode,0,run.stderr);out=json.loads((p/'out/DONE.json').read_text());self.assertFalse(out['real_site_selection']);self.assertEqual(len(pq.read_table(p/'out/selected.parquet')),18);self.assertEqual(out['replacement_scope'],'every eligible candidate, each selected slot')
   run=subprocess.run(cmd,capture_output=True,text=True);self.assertEqual(run.returncode,0,run.stderr)
   cfg['seed']=None;config.write_text(json.dumps(cfg));run=subprocess.run(cmd,capture_output=True,text=True);self.assertNotEqual(run.returncode,0);self.assertIn('Missing explicit settings',run.stderr)
   cfg['seed']=1;models=cfg['models'];cfg['models']=[];config.write_text(json.dumps(cfg));run=subprocess.run(cmd,capture_output=True,text=True);self.assertNotEqual(run.returncode,0);self.assertIn('At least one explicit explanatory model',run.stderr)
   cfg['models']=models;cfg['seed']=2;config.write_text(json.dumps(cfg));run=subprocess.run(cmd,capture_output=True,text=True);self.assertNotEqual(run.returncode,0);self.assertIn('Changed-input',run.stderr)
if __name__=='__main__':unittest.main()
