"""Read back the national engineering projection and its final acceptance bindings."""
from pathlib import Path
import json,time
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from assemble_study_population_20261007 import DEFAULT_OUT,digest,dump

def main():
 pa.set_cpu_count(2);root=DEFAULT_OUT;start=time.time();ready=json.loads((root/'READY.json').read_text());bundle=root/'verified_bundle';projection=root/'projection_engineering_r1024';p=json.loads((projection/'DONE.json').read_text())
 bindings={'column_readiness.json':'registry_sha256','verified_bundle/DONE.json':'bundle_receipt_sha256','projection_engineering_r1024/DONE.json':'engineering_projection_receipt_sha256','context_surveys.json':'context_surveys_receipt_sha256'}
 for path,key in bindings.items():assert digest(root/path)==ready[key],path
 for path,expected in ready['native_validation_receipts'].items():assert digest(root/path)==expected,path
 b=json.loads((bundle/'DONE.json').read_text());assert digest(bundle/'FIELDS.json')==b['field_registry_sha256'];registry=json.loads((bundle/'FIELDS.json').read_text())
 assert p['rows']==ready['rows'] and p['all_candidates_preserved'] and not ready['model_values_available'] and not ready['real_sites_selected']
 statistics={c:dict(finite_rows=0,minimum=np.inf,maximum=-np.inf) for c in p['columns']};next_id=0
 captures=sorted((root/'captures').glob('part*.parquet'));assert len(captures)==len(p['outputs'])
 for capture,part in zip(captures,p['outputs']):
  path=Path(part['path']);assert digest(path)==part['sha256'];t=pq.read_table(path);n=len(t);assert n==part['rows'];np.testing.assert_array_equal(t['capture_id'].to_numpy(),np.arange(next_id,next_id+n));next_id+=n
  source=pq.read_table(capture,columns=['capture_id','capture_e','capture_n'])
  for c in source.column_names:np.testing.assert_array_equal(t[c].to_numpy(),source[c].to_numpy())
  assert np.all(t['radius_m'].to_numpy()==p['radius'])
  for c,s in statistics.items():
   v=t[c].to_numpy();v=v[np.isfinite(v)];s['finite_rows']+=len(v)
   if len(v):s['minimum']=min(s['minimum'],float(v.min()));s['maximum']=max(s['maximum'],float(v.max()))
 assert next_id==ready['rows']
 for c,s in statistics.items():
  field=registry[c];key=field['source']+(f"/r{p['radius']:g}" if field['neighborhood'] else '');expected=json.loads((bundle/(key.replace('/','__')+'.json')).read_text())['field_summaries'][c]
  assert s['finite_rows']==expected['finite_rows'],c
  np.testing.assert_allclose([s['minimum'],s['maximum']],[expected['finite_min'],expected['finite_max']],rtol=0,atol=0,err_msg=c)
 for context in json.loads((root/'context_surveys.json').read_text()).values():
  assert digest(Path(context['directory'])/'DONE.json')==context['source_receipt_sha256']
  for item in context['outputs']:assert digest(item['path'])==item['sha256'] and pq.ParquetFile(item['path']).metadata.num_rows==item['rows']
 disposition=json.loads((root/'column_readiness.json').read_text());assert len(disposition['existing_columns'])==67 and len(disposition['proposed_families'])==25
 dump(root/'final_acceptance.json',dict(passed=True,ready_sha256=digest(root/'READY.json'),rows=next_id,projection_parts=len(p['outputs']),projection_statistics=statistics,context_surveys_hashed=True,implementation_sha256=digest(__file__),seconds=time.time()-start))
 print('Final acceptance read-back passed:',next_id,'rows;',len(p['columns']),'projection fields',flush=True)

if __name__=='__main__':main()
