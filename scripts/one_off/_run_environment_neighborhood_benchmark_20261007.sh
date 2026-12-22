#!/usr/bin/env bash
set -euo pipefail
cd /home/jubooz/landscape_signatures
export CUDA_VISIBLE_DEVICES=""
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 GDAL_CACHEMAX=256
OUTPUT_ROOT=/media/jubooz/DISK_2/human_study_metadata_cpu_20261007/completion_v1/neighborhood_benchmark
mkdir -p "$OUTPUT_ROOT"
exec >> "$OUTPUT_ROOT/run.log" 2>&1
PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
"$PY" scripts/one_off/test_environment_neighborhoods_20261007.py > "$OUTPUT_ROOT/certification.log" 2>&1
sha256sum scripts/one_off/derive_environment_neighborhoods_20261007.py scripts/one_off/environment_measurements_20261007.py scripts/one_off/test_environment_neighborhoods_20261007.py v2/environment_neighborhood_certification_20261007.md > "$OUTPUT_ROOT/instrument.sha256"
"$PY" - <<'PY'
from pathlib import Path
import numpy as np,pyarrow as pa,pyarrow.parquet as pq,json
b=Path('/media/jubooz/DISK_2/human_study_metadata_cpu_20261007')
p=b/'completion_v1/neighborhood_benchmark/locations.parquet'
if not p.exists():
 files=sorted((b/'v1/capture_context').glob('part-*.parquet'));sizes=[pq.ParquetFile(f).metadata.num_rows for f in files]
 indices=np.linspace(0,sum(sizes)-1,24,dtype=int);rows=[];offset=0
 for f,n in zip(files,sizes):
  selected=indices[(indices>=offset)&(indices<offset+n)]-offset
  if len(selected):
   t=pq.read_table(f,columns=['capture_id','capture_e','capture_n']).take(pa.array(selected))
   for x in t.to_pylist():rows.append(dict(location_id='engineering_capture_'+str(x['capture_id']),easting=x['capture_e'],northing=x['capture_n']))
  offset+=n
 pq.write_table(pa.Table.from_pylist(rows),p,compression='zstd')
 (p.parent/'SCOPE.json').write_text(json.dumps(dict(scope='Deterministic engineering panel only; no study site selection',capture_row_indices=indices.tolist(),radii=[512,1024,2048]),indent=2)+'\n')
PY
exec "$PY" -u scripts/one_off/derive_environment_neighborhoods_20261007.py --locations "$OUTPUT_ROOT/locations.parquet" --radii 512 1024 2048 --out "$OUTPUT_ROOT/measurements" --dem-manifest geodata/ch.swisstopo.swissalti3d-IpCuIEGd.csv --workers 4
