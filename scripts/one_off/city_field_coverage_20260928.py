"""Read the frozen city field-coverage plan; execution order never changes it."""
from pathlib import Path
import json
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'graph_pipeline/outputs_v2_vitl_sparse_atom_gram_20260925/spatial_regions_adaptive'
def update():return json.loads((OUT/'major_city_catalog.json').read_text())
