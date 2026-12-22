"""S2 calibration (registration Addendum 4, 'adjust objectives using measured training behaviour'): on a finished full model, the
gradient norm on the shared encoder of every registered head AND of the opt-in retained-content terms, so the weight of the new
terms is chosen from a measurement. Read-only; writes one json."""
import argparse, json, sys
from pathlib import Path
import numpy as np, pandas as pd, torch
sys.path.insert(0, str(Path(__file__).parents[1]))
import dataset as D, train as TR, model as M
from eval2 import grad_audit as GA, train2 as T2
from eval2.model2 import PlaceEncoder2

ap = argparse.ArgumentParser(); ap.add_argument('--root', required=True); ap.add_argument('--tokens', required=True); ap.add_argument('--run', required=True); ap.add_argument('--rows-file', required=True); ap.add_argument('--out', required=True); ap.add_argument('--device', default='cpu'); ap.add_argument('--batches', type=int, default=40); a = ap.parse_args()
rows = np.loadtxt(a.rows_file, dtype=np.int64); dev = torch.device(a.device)
if (Path(a.tokens) / 'memmap_manifest.json').exists(): c = D.load_memmap_cache(a.tokens, set(int(g) for g in rows))
else: c = D.load_cache(a.tokens, None); keep = np.isin(c['global_index'], rows); c = {k: v[keep] for k, v in c.items()}
M.set_grid(int(np.asarray(c['grid']).ravel()[0]) if 'grid' in c else 8); T = TR.build_tensors(c, TR.relation_tables(a.root)); rdir = Path(a.run) / 'main'; cfg = json.loads((Path(a.run) / 'binding.json').read_text())['cfg']
part = pd.read_parquet(rdir / 'partition.parquet').set_index('global_index').loc[c['global_index']]; tr = np.flatnonzero((part.split == 'train').to_numpy())
ck = torch.load(rdir / 'full_model.pt', map_location=dev, weights_only=False); vocab = TR.VocabMap(T['atom_ids_raw'][tr], T['e_cell'][tr]); assert np.array_equal(vocab.atoms, np.asarray(ck['vocab_atoms']))
m = PlaceEncoder2(vocab.size - 1, mode='full', d=cfg['d'], n_layers=cfg['layers'], n_heads=cfg['heads'], use_ranges=cfg['use_ranges'], range_centres=tuple(cfg['range_centres']), **(cfg.get('arch') or {})).to(dev); m.load_state_dict(ck['state'])
m.loss_opts = dict(retain_content=True, balanced_presence=True, retain_cells=2048); sh = GA.shares(m, T, tr, vocab, cfg, dev, 'full', n_batches=a.batches, seed=cfg['seed'])
g = sh['mean_gradient_norm']; reg = {k: v for k, v in g.items() if not k.startswith('content_retained')}; rel = sum(v for k, v in g.items() if k.startswith('relation_')); out = dict(run=a.run, grid=int(M.GRID), mean_gradient_norm=g, mean_loss=sh['mean_loss'], sum_registered=sum(reg.values()), sum_relations=rel, retained=dict(presence=g.get('content_retained_presence'), aligned=g.get('content_retained_aligned')))
Path(a.out).write_text(json.dumps(out, indent=1)); print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in dict(sum_registered=out['sum_registered'], sum_relations=rel, **{f'g_{k}': v for k, v in g.items()}).items()}))
