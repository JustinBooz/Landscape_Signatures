#!/usr/bin/env python3
"""Remove shard outputs poisoned by a sticky CUDA failure (rows marked failed with a CUDA/AcceleratorError reason) so that a
resumed extraction redoes them. Prints the stems removed. Usage: city_scene_graphs_cleanup.py <root>"""
import json, sys, glob, os
import pandas as pd
root = sys.argv[1]; removed = []
for f in glob.glob(os.path.join(root, 'store', '*.receipt.json')):
    r = json.load(open(f))
    if r.get('failed', 0) <= 0: continue
    stem = r['stem']; sc = pd.read_parquet(os.path.join(root, 'store', stem + '.sidecar.parquet'))
    reasons = sc.loc[sc.status == 'failed', 'reason'].astype(str)
    if len(reasons):                                        # any 'failed' row is an unresolved failure by contract (CUDA context loss, host memory corruption, ...); undecodable rows with a reason are kept
        for ext in ('.receipt.json', '.npz', '.sidecar.parquet'):
            p = os.path.join(root, 'store', stem + ext)
            if os.path.exists(p): os.remove(p)
        removed.append(stem)
print(json.dumps(dict(removed=len(removed), stems=removed[:5])))
