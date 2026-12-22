#!/usr/bin/env python3
"""Independent numerical verification of the JS actual-data fixture."""
import json
from pathlib import Path
import numpy as np
root=Path('/media/jubooz/EXTERNAL_3/human_study_options_20261009')
a=np.load(root/'option_view_coordinates.npz',allow_pickle=False)
t=json.loads(Path('/tmp/study-panel-analytical-fixture.json').read_text())
ix={str(k):i for i,k in enumerate(a['global_index'])};x=a['scores'].astype('float64');rows=t['rows']
dist=np.array([np.linalg.norm(x[ix[r['a']]]-x[ix[r['b']]]) for r in rows])
assert np.allclose(dist,[r['model'] for r in rows],rtol=0,atol=1e-12)
controls=np.array([[1,r['source'],r['season'],r['fov'],r['support']] for r in rows]);z=np.array([r['diff'] for r in rows]);full=np.column_stack([controls,z])
r0=dist-controls@np.linalg.lstsq(controls,dist,rcond=None)[0];r1=dist-full@np.linalg.lstsq(full,dist,rcond=None)[0];fraction=r1@r1/(r0@r0)
assert abs(fraction-t['uniqueModelFraction'])<1e-10
assert np.linalg.matrix_rank(full)==t['designRank']
print(json.dumps({'passed':True,'native_distances':len(rows),'rank':int(np.linalg.matrix_rank(full)),'residual_fraction':float(fraction),'max_distance_error':float(np.max(np.abs(dist-[r['model'] for r in rows])))}))
