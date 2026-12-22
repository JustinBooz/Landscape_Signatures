"""Sustained shuffled read rate of the restored Biel training bundle through the trainer's own lazy view (Addendum 10, CPU only).
Reads random training batches of 32 rows exactly as train_cloud.py's batch_tensors does for the four teacher fields and times them."""
import sys, time, json, numpy as np
from pathlib import Path
REPO = Path(__file__).resolve().parents[2]; sys.path[:0] = [str(REPO / 'scripts/cloud/biel')]
from tensor_store import load_tensors
bundle, seconds, out = sys.argv[1], float(sys.argv[2]), sys.argv[3]; seed = int(sys.argv[4]) if len(sys.argv) > 4 else 20261012
T = load_tensors(bundle); meta = json.loads((Path(bundle) / 'metadata' / 'split.json').read_text()) if (Path(bundle) / 'metadata' / 'split.json').exists() else None
n = T['al_q'].shape[0]; rng = np.random.default_rng(seed)
fields = ['al_q', 'al_s', 'atom_ids_raw', 'atom_act']; rows = 0; nbytes = 0; t0 = time.time(); per = []
while time.time() - t0 < seconds:
    ii = np.sort(rng.choice(n, 32, replace=False)); t = time.time()
    for f in fields: x = T[f][ii]; nbytes += x.nbytes
    per.append(time.time() - t); rows += 32
el = time.time() - t0; per = np.array(per)
r = dict(rows=rows, seconds=round(el, 1), rows_per_s=round(rows / el, 1), mb_per_s=round(nbytes / el / 1e6, 1),
         batch_s_median=round(float(np.median(per)), 3), batch_s_p95=round(float(np.quantile(per, .95)), 3), population=n,
         note='single process, cold random rows over the whole bundle, the trainer lazy view (one np.load per archive and field)')
print(json.dumps(r)); Path(out).write_text(json.dumps(r, indent=1))
