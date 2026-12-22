"""What the pooled scene code loses (directive 2026-10-01 10:49, item 5; registration Addendum 3). From the same partition, probes
fitted on inner train and scored on the outer test from five representations: patch latents (the model's cell latents),
part latents, the scene code, the pattern expressions (image profile of the recurring-pattern layer) and the pattern residuals;
targets probed separately: content (top-atom presence per cell / image), position (cell index), depth order (pairwise ordering of
valid cells / the image's depth deviation), boundaries (exterior boundary cells). Cell-level targets are probed from cell-level
representations; image-level representations are probed on image-level aggregates of the same targets. Block bootstraps on the
outer test. The bottleneck is the first representation along patch -> part -> scene code where a target's recoverability drops
by more than its interval.
"""
import time
import numpy as np
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from . import boot as BT, depth as DP, relations as RL
from .patterns2 import _encode, _decode, pair_latents, image_profile
import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).parents[1])); import model as M


def _cells(model, T, idx, vocab, device, batch=64):
    """Per-cell latents (n, N, d) and image codes (n, d) of the model for rows idx (no masking)."""
    import torch, train as TR
    cells = []; image = []
    with torch.no_grad():
        for s in range(0, len(idx), batch):
            b = TR.batch_tensors(T, idx[s:s + batch], vocab, device); out = model(b); cells.append(out['cells'].cpu().numpy()); image.append(out['image'].cpu().numpy())
    return np.concatenate(cells), np.concatenate(image)


def boundary_cells(e):
    G = int(np.sqrt(e.shape[1])); m = e.reshape(-1, G, G); pad = np.pad(m, ((0, 0), (1, 1), (1, 1)), constant_values=False); nb = pad[:, :-2, 1:-1] & pad[:, 2:, 1:-1] & pad[:, 1:-1, :-2] & pad[:, 1:-1, 2:]; return (m & ~nb).reshape(e.shape)


def cell_probe_sets(T, idx, rep, rng, n_cells=40000):
    e = T['e_cell'][idx]; ii, cc = np.nonzero(e)
    if len(ii) > n_cells: k = rng.choice(len(ii), n_cells, replace=False); ii, cc = ii[k], cc[k]
    X = rep[ii, cc]; return X, ii, cc


def run(model, T, sets, feats, table, encodings, vocab, device, blocks_all, pat_params=None, seed=0, log=print):
    t0 = time.time(); rng = np.random.default_rng(seed); n = T['e_cell'].shape[0]; tr, te = sets['train'], sets['test']; blocks_te = blocks_all[te]
    cells_tr, img_tr = _cells(model, T, tr, vocab, device); cells_te, img_te = _cells(model, T, te, vocab, device)
    P = np.zeros((n, 8, encodings['test']['parts'].shape[-1]), np.float32)
    for s in ('train', 'val', 'test'): P[sets[s]] = encodings[s]['parts']
    out = dict(cell_level={}, image_level={}, n_test=int(len(te)))
    # ---- cell level: patch latent vs (as a reference) the raw aligned content vector; targets per cell
    def cell_targets(idx, ii, cc):
        top = T['atom_ids_raw'][idx][ii, cc, 0]; pos = T['cell_index'][idx][ii, cc]; bnd = boundary_cells(T['e_cell'][idx])[ii, cc]; return top, pos, bnd
    Xtr, itr, ctr = cell_probe_sets(T, tr, cells_tr, rng); Xte, ite, cte = cell_probe_sets(T, te, cells_te, rng, n_cells=20000)
    top_tr, pos_tr, bnd_tr = cell_targets(tr, itr, ctr); top_te, pos_te, bnd_te = cell_targets(te, ite, cte)
    # content target: top atom restricted to the 256 most frequent (others -> 'other'), balanced accuracy
    freq = np.bincount(top_tr[top_tr >= 0], minlength=32768); keep_atoms = np.argsort(-freq)[:256]; remap = np.full(32769, 256); remap[keep_atoms] = np.arange(256); ytr_c = remap[np.where(top_tr >= 0, top_tr, 32768)]; yte_c = remap[np.where(top_te >= 0, top_te, 32768)]
    def fit_cls(Xa, ya, Xb, yb, C=1.0):
        mu = Xa.mean(0); sd = Xa.std(0) + 1e-6; m = LogisticRegression(C=C, max_iter=200, class_weight='balanced').fit((Xa - mu) / sd, ya); pr = m.predict((Xb - mu) / sd); return float(balanced_accuracy_score(yb, pr)), float((pr == yb).mean())
    raw_tr = np.asarray(T['al_q'][tr][itr, ctr]).astype(np.float32) * np.asarray(T['al_s'][tr][itr, ctr]).astype(np.float32)[:, None]; raw_te = np.asarray(T['al_q'][te][ite, cte]).astype(np.float32) * np.asarray(T['al_s'][te][ite, cte]).astype(np.float32)[:, None]
    for rep_name, (A, B) in dict(aligned_content_vector=(raw_tr, raw_te), patch_latent=(Xtr, Xte)).items():
        r = {}
        r['content_top_atom'] = dict(zip(('balanced_accuracy', 'accuracy'), fit_cls(A, ytr_c, B, yte_c))); r['position_cell_index'] = dict(zip(('balanced_accuracy', 'accuracy'), fit_cls(A, pos_tr, B, pos_te, C=0.1)))
        r['boundary_cell'] = dict(zip(('balanced_accuracy', 'accuracy'), fit_cls(A, bnd_tr.astype(int), B, bnd_te.astype(int))))
        out['cell_level'][rep_name] = r; log(f"  cell level {rep_name}: content {r['content_top_atom']['balanced_accuracy']:.3f} position {r['position_cell_index']['balanced_accuracy']:.3f} boundary {r['boundary_cell']['balanced_accuracy']:.3f}")
    # ---- image level: part latents (concatenated), scene code, pattern profile, pattern residual
    reps = dict(part_latents=(P[tr].reshape(len(tr), -1), P[te].reshape(len(te), -1)), scene_code=(img_tr, img_te))
    if pat_params is not None:
        X_all, both_all = pair_latents(P, feats, table); npairs = X_all.shape[1]; mu, sd = pat_params['mu'], pat_params['sd']
        def prof_and_resid(idx):
            X = X_all[idx].reshape(-1, X_all.shape[-1]); b = both_all[idx].reshape(-1); Z = np.zeros((len(X), pat_params['p']['W_dec'].shape[0]), np.float32); R = np.zeros_like(X)
            Z[b] = _encode(pat_params['p'], (X[b] - mu) / sd, device); R[b] = (X[b] - mu) / sd - _decode(pat_params['p'], Z[b], device)
            prof = image_profile(Z, b, len(idx), npairs); res = np.where(b[..., None], R, 0).reshape(len(idx), npairs, -1).mean(1); return prof, res
        ptr, rtr = prof_and_resid(tr); pte, rte = prof_and_resid(te); reps['pattern_expressions'] = (ptr, pte); reps['pattern_residuals'] = (rtr, rte)
    # image-level targets: content = bag of the 256 frequent top atoms (multi-label; probed as the share of cells carrying each -> ridge R²), position: image-level mean |col| of exterior mass? -> instead the per-cell depth deviation (ridge, as the main experiment), depth order = ordering accuracy, boundary = boundary-cell share pattern (ridge R²)
    means, _ = DP.cell_means(T['logd'], T['e_cell'], tr)
    def bag(idx):
        ids = T['atom_ids_raw'][idx][:, :, 0]; e = T['e_cell'][idx]; B = np.zeros((len(idx), 257), np.float32)
        for i in range(len(idx)):
            v = remap[np.where(ids[i][e[i]] >= 0, ids[i][e[i]], 32768)]; B[i] = np.bincount(v, minlength=257) / max(e[i].sum(), 1)
        return B
    bag_tr, bag_te = bag(tr), bag(te); bnd_tr_img = boundary_cells(T['e_cell'][tr]).astype(np.float32); bnd_te_img = boundary_cells(T['e_cell'][te]).astype(np.float32)
    def ridge_r2(A, Ya, B, Yb, groups):
        mu = A.mean(0); sd = A.std(0) + 1e-6; m = Ridge(alpha=1.0).fit((A - mu) / sd, Ya); pr = m.predict((B - mu) / sd); sse = ((pr - Yb) ** 2).sum(1); sst = ((Yb - Ya.mean(0)) ** 2).sum(1); return BT.r2_from_sums(sse, sst, groups, seed=seed)
    for rep_name, (A, B) in reps.items():
        r = {}
        r['content_atom_bag_r2'] = ridge_r2(A, bag_tr, B, bag_te, blocks_te)
        pred = DP.image_code_probe(A, B, T, tr, te, means); sc = DP.score_depth_predictions(pred, T, te, means, seed=seed); r['depth_deviation_r2'] = BT.r2_from_sums(sc['sse_dev'], sc['sst_dev'], blocks_te, seed=seed); r['depth_ordering'] = float(np.nanmean(sc['ordering']))
        r['boundary_layout_r2'] = ridge_r2(A, bnd_tr_img, B, bnd_te_img, blocks_te)
        out['image_level'][rep_name] = r; log(f"  image level {rep_name}: content bag R² {r['content_atom_bag_r2']['estimate']:.3f} depth dev R² {r['depth_deviation_r2']['estimate']:.3f} ordering {r['depth_ordering']:.3f} boundary layout R² {r['boundary_layout_r2']['estimate']:.3f}")
    out['seconds'] = time.time() - t0; return out
