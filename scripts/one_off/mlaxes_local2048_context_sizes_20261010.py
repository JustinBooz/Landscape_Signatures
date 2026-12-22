import json, sys
from dataclasses import replace
from pathlib import Path
import numpy as np
sys.path.insert(0, '/home/jubooz/landscape_signatures/graph_pipeline')
from explanatory_axes.multilevel import config as C, identity as ID
from explanatory_axes.multilevel.store import Store
OUT = Path('/media/jubooz/EXTERNAL_1/mlaxes_local2048_release_20261007'); COLD = Path('/media/jubooz/Data_1/mlaxes_local2048_release_20261007')
gen = replace(C.generation('mlaxes_20261002'), out=OUT, cold=COLD / 'cold'); store = Store(gen)
v = ID.load_views(store, 'fit', stage='local_extensions'); ids = v.global_index.to_numpy(np.int64)
root = C.INPUTS['contexts']; rec = json.loads((root / 'contexts.json').read_text())
out = dict(total_views=int(len(ids)), families={})
for f, r in rec['families'].items():
    lab = np.asarray(np.load(root / f'{f}.npy', mmap_mode='r'))[ids]
    out['families'][f] = [int((lab == j).sum()) for j in range(len(r['names']))]
    print(f, sum(out['families'][f]), out['families'][f][:10], flush=True)
Path(sys.argv[1]).write_text(json.dumps(out))
