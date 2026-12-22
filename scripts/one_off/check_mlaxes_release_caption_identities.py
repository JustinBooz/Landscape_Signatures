"""Metadata-only check of actual caption identity and retained-footprint adapters."""
import json
from pathlib import Path
from types import SimpleNamespace
from explanatory_axes.multilevel import naming
from explanatory_axes.multilevel.store import atomic_json

root=Path('/home/jubooz/landscape_signatures/graph_pipeline/outputs_v2_vitl_multilevel_axes_20261002')
index,stores=naming.inventory(SimpleNamespace(out=root))
path=root/'diagnostics'/'caption_release_identity.json'
atomic_json(path,dict(stores=stores,rows=len(index),eligible=int(index.association_eligible.sum()),
    by_campaign=index.groupby('campaign').association_eligible.agg(['size','sum']).to_dict('index'),
    global_indices=int(index.global_index.nunique()),metadata_only=True,caption_terms_read=False,
    model_fitted=False,test_outcomes_read=False))
print(json.dumps(dict(path=str(path),rows=len(index),eligible=int(index.association_eligible.sum())),indent=2))
