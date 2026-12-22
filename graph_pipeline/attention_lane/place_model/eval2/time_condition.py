"""Cost measurement for a training configuration (registration Addendum 7: arm D's cost at width 128 goes to the user with the width
table before any arm D run). Builds the tensors of a token dataset on a finished run's partition and trains the full condition for
--epochs epochs with the given width / architecture flags; records seconds per epoch (train + validation) and peak card memory.
Nothing is saved but the timing record; no model, no result."""
import argparse, json, sys, time
from pathlib import Path
import numpy as np, pandas as pd, torch
sys.path.insert(0, str(Path(__file__).parents[1]))
import dataset as D, train as TR, model as M
from eval2 import train2 as T2

ap = argparse.ArgumentParser(); ap.add_argument('--root', required=True); ap.add_argument('--tokens', required=True); ap.add_argument('--partition-run', required=True); ap.add_argument('--rows-file', required=True)
ap.add_argument('--d', type=int, default=64); ap.add_argument('--arch', default=None); ap.add_argument('--epochs', type=int, default=1); ap.add_argument('--max-train', type=int, default=0); ap.add_argument('--device', default='cuda'); ap.add_argument('--out', required=True); a = ap.parse_args()
t0 = time.time(); rows = np.loadtxt(a.rows_file, dtype=np.int64)
c = D.load_memmap_cache(a.tokens, set(int(g) for g in rows)) if (Path(a.tokens) / 'memmap_manifest.json').exists() else (lambda c: {k: v[np.isin(c['global_index'], rows)] for k, v in c.items()})(D.load_cache(a.tokens, None))
M.set_grid(int(np.asarray(c['grid']).ravel()[0]) if 'grid' in c else 8); T = TR.build_tensors(c, TR.relation_tables(a.root))
part = pd.read_parquet(Path(a.partition_run) / 'main' / 'partition.parquet').set_index('global_index').loc[c['global_index']]
tr = np.flatnonzero((part.split == 'train').to_numpy()); va = np.flatnonzero((part.split == 'val').to_numpy())
if a.max_train: tr, va = tr[:a.max_train], va[:max(a.max_train // 4, 8)]
cfg = dict(T2.DEFAULT_CFG, epochs=a.epochs, seed=20260930, d=a.d, stop_rule='v2', patience=8, min_delta=1e-3)
if a.arch: cfg['arch'] = {x.split('=')[0]: (int(x.split('=')[1]) if '=' in x else True) for x in a.arch.split(',') if x}
dev = torch.device(a.device); load_s = time.time() - t0
if dev.type == 'cuda': torch.cuda.reset_peak_memory_stats()
model, vocab, rec = T2.train_condition(T, tr, va, cfg, dev, mode='full', log=lambda s: print(s, flush=True))
out = dict(grid=int(M.GRID), d=a.d, arch=cfg.get('arch'), epochs=rec['epochs_run'], train_rows=int(len(tr)), val_rows=int(len(va)), params=rec['params'], load_seconds=round(load_s, 1), train_seconds=round(rec['seconds'], 1), seconds_per_epoch=round(rec['seconds'] / max(rec['epochs_run'], 1), 1),
           peak_allocated_gb=round(torch.cuda.max_memory_allocated() / 1e9, 2) if dev.type == 'cuda' else None, peak_reserved_gb=round(torch.cuda.max_memory_reserved() / 1e9, 2) if dev.type == 'cuda' else None, written=time.strftime('%Y-%m-%dT%H:%M:%S'))
Path(a.out).write_text(json.dumps(out, indent=1)); print(json.dumps(out), flush=True)
