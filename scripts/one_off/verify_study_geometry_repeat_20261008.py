"""Recompute every field of the originally failed tile in one worker."""
import json,time
import numpy as np,pyarrow.parquet as pq
from assemble_study_population_20261007 import DEFAULT_OUT,dump,digest
from national_study_geometry_20261007 import Engine

def main():
 root=DEFAULT_OUT;directory=root/'neighborhood_geometry';table=pq.read_table(directory/'r1024/317_147.parquet',columns=['capture_id','capture_e','capture_n']);start=time.time();values,source=Engine('geometry').measure(317,147,table,[512.,1024.,2048.],8000,2);checked=0
 for radius,data in values.items():
  actual=pq.read_table(directory/f'r{radius:g}/317_147.parquet')
  for name,expected in data.items():
   np.testing.assert_allclose(actual[name].to_numpy(),expected,rtol=1e-12,atol=1e-7,equal_nan=True,err_msg=name);checked+=len(expected)
 report=dict(passed=True,tile=[317,147],capture_records=len(table),radii=[512,1024,2048],scalar_comparisons=checked,source_report=source,scope='Complete rerun of the originally failed tile with one worker; compare every generated field to the resumed production outputs',implementation_sha256=digest(__file__),seconds=time.time()-start);dump(root/'geometry_diagnostics/serial_repeat_validation.json',report);print(json.dumps(report),flush=True)
if __name__=='__main__':main()
