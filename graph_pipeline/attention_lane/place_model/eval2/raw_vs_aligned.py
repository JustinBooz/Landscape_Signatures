"""Unaligned against language-aligned patch vectors (registration Addendum 11, 2026-10-12 13:23; user 12:57). CPU.
All 30,000 development images, 24 exterior cells each (seed 20261012); inputs aligned / unaligned / both from the native store's
al_q and raw_q (same pixels); one linear read-out family (ridge regression, ridge classification on one-hot targets scored by balanced
accuracy), penalty by inner validation, five folds grouped by 500 m block. Targets: log-depth (metric + rough cells), orientation class,
horizon class, cell position, provider; the correspondence target (6) is a separate stage once established pairs exist.
`sample` extracts the patches once (resumable); `probe` fits and writes the receipt."""
import argparse, hashlib, json, sys, time
from pathlib import Path
import numpy as np

NATIVE = Path('/media/jubooz/DISK_3/biel_native33'); STORE = NATIVE / 'tokens_native_biel33'
PROVIDER = {'apple': 'apple', 'google': 'google', 'flickr': 'flickr', 'commons': 'commons', 'mapillary_sequence': 'mapillary',
            'mapillary_pano': 'mapillary', 'mapillary_pano_ch': 'mapillary', 'mapillary_expansion': 'mapillary'}
CELLS, SEED, FOLDS, BLOCK, LAMBDAS, RULE = 24, 20261012, 5, 500.0, (1.0, 10.0, 100.0, 1000.0, 10000.0), 0.02
def log(m): print(f'[raw-vs-al {time.strftime("%m-%d %H:%M:%S")}] {m}', flush=True)
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def stage_sample(out):
    dst = out / 'patches.npz'
    if dst.exists(): log('sample: done'); return
    gi = np.load(STORE / 'global_index.npy'); e = np.load(STORE / 'e_cell.npy', mmap_mode='r'); rng = np.random.default_rng(SEED)
    cells = {}
    for r in range(len(gi)):
        ex = np.flatnonzero(e[r]); cells[int(gi[r])] = (r, np.sort(rng.choice(ex, min(CELLS, len(ex)), replace=False)) if len(ex) else ex)
    A, W, rows, cidx, srow = [], [], [], [], []
    for f in sorted((NATIVE / 'tokens').glob('*.npz')):
        z = np.load(f); g = z['global_index']; dn = z['done']; take = [(j, int(x)) for j, x in enumerate(g) if dn[j] and int(x) in cells]
        if not take: continue
        alq, als, rwq, rws = z['al_q'], z['al_s'], z['raw_q'], z['raw_s']
        for j, x in take:
            sr, c = cells[x]
            if not len(c): continue
            A.append((alq[j, c].astype(np.float32) * als[j, c, None].astype(np.float32)).astype(np.float16))
            W.append((rwq[j, c].astype(np.float32) * rws[j, c, None].astype(np.float32)).astype(np.float16))
            rows += [x] * len(c); cidx.append(c); srow += [sr] * len(c)
        del alq, rwq; log(f'{f.name}: {len(take)} images, patches so far {len(rows)}')
    np.savez(str(dst) + '.tmp.npz', aligned=np.concatenate(A), raw=np.concatenate(W), global_index=np.array(rows, np.int64),
             cell=np.concatenate(cidx).astype(np.int32), store_row=np.array(srow, np.int64))
    Path(str(dst) + '.tmp.npz').rename(dst); log(f'sample: {len(rows)} patches from {len(set(rows))} images')


def targets(P):
    sr, c = P['store_row'], P['cell']; L = lambda k: np.load(STORE / f'{k}.npy', mmap_mode='r')
    logd, tier, nc, hz = (np.asarray(L(k)[sr, c]) for k in ('logd', 'tier', 'normal_class', 'horizon'))
    src = np.load(STORE / 'source.npy', allow_pickle=True)[sr]; prov = np.array([PROVIDER[s] for s in src]); pv = {p: i for i, p in enumerate(sorted(set(prov)))}
    T = {'log_depth': (np.isfinite(logd) & (tier <= 1), logd.astype(np.float64), None),
         'orientation_class': (nc < 4, nc.astype(np.int64), 4), 'horizon_class': (hz < 3, hz.astype(np.int64), 3),
         'cell_position': (np.ones(len(c), bool), c.astype(np.int64), 1089), 'provider': (np.ones(len(c), bool), np.array([pv[p] for p in prov]), len(pv))}
    e, n = np.load(STORE / 'easting.npy')[sr], np.load(STORE / 'northing.npy')[sr]
    blocks = np.unique(np.c_[np.floor(e / BLOCK), np.floor(n / BLOCK)].astype(np.int64), axis=0, return_inverse=True)[1].ravel()
    perm = np.random.default_rng(SEED).permutation(blocks.max() + 1); fold = perm[blocks] % FOLDS
    return T, fold, sorted(pv)


def score(pred, y, C):
    if C is None: return float(1 - ((pred - y) ** 2).sum() / ((y - y.mean()) ** 2).sum())
    yh = pred.argmax(1); cl = np.unique(y); return float(np.mean([(yh[y == k] == k).mean() for k in cl]))


def fold_stats(X, y, C, fold):
    """Per-fold sufficient statistics; one-hot targets stay implicit (sparse), so 1,089 position classes never materialise N x C."""
    from scipy import sparse
    S = []
    for f in range(FOLDS):
        i = fold == f; x = X[i].astype(np.float64); yy = y[i]
        if C: Ysp = sparse.csr_matrix((np.ones(len(yy)), (np.arange(len(yy)), yy)), shape=(len(yy), C)); B = np.asarray((Ysp.T @ x).T); sy = np.bincount(yy, minlength=C).astype(np.float64)
        else: B = x.T @ yy; sy = yy.sum()
        S.append(dict(n=int(i.sum()), sx=x.sum(0), sy=sy, G=x.T @ x, B=B)); del x
    return S


def fit(S, folds, cols, lam):
    n = sum(S[f]['n'] for f in folds); sx = sum(S[f]['sx'] for f in folds)[cols]; sy = sum(S[f]['sy'] for f in folds)
    G = sum(S[f]['G'] for f in folds)[np.ix_(cols, cols)]; B = sum(S[f]['B'] for f in folds)[cols]
    mx, my = sx / n, sy / n; Gc = G - n * np.outer(mx, mx); Bc = B - n * np.outer(mx, my) if B.ndim == 2 else B - n * mx * my
    sd = np.sqrt(np.maximum(np.diag(Gc) / n, 1e-12)); Gs = Gc / np.outer(sd, sd); Bs = (Bc.T / sd).T
    w = np.linalg.solve(Gs + lam * np.eye(len(cols)), Bs)
    return lambda x: ((x[:, cols].astype(np.float64) - mx) / sd) @ w + my


def stage_probe(out, threads):
    P = dict(np.load(out / 'patches.npz')); X = np.concatenate([P['aligned'], P['raw']], 1); T, fold, providers = targets(P)
    inputs = {'aligned': np.arange(1024), 'unaligned': np.arange(1024, 2048), 'both': np.arange(2048)}; R = {}
    for name, (mask, y, C) in T.items():
        t0 = time.time(); Xm, ym, fm = X[mask], y[mask], fold[mask]
        S = fold_stats(Xm, ym, C, fm); res = {k: [] for k in inputs}; lams = {k: [] for k in inputs}
        for f in range(FOLDS):
            tr = [g for g in range(FOLDS) if g != f]; inner = tr[0]; fit_in = [g for g in tr if g != inner]; vi = fm == inner; te = fm == f
            for k, cols in inputs.items():
                best = max(LAMBDAS, key=lambda l: score(fit(S, fit_in, cols, l)(Xm[vi]), ym[vi], C))
                res[k].append(score(fit(S, tr, cols, best)(Xm[te]), ym[te], C)); lams[k].append(best)
        m = {k: float(np.mean(v)) for k, v in res.items()}
        R[name] = dict(metric='R2' if C is None else 'balanced_accuracy', patches=int(mask.sum()), classes=C, per_fold=res, lambdas=lams, mean=m,
                       both_minus_aligned=m['both'] - m['aligned'], unaligned_minus_aligned=m['unaligned'] - m['aligned'])
        log(f'{name}: ' + ', '.join(f'{k} {v:.3f}' for k, v in m.items()) + f' ({time.time() - t0:.0f} s)')
    geo = ['log_depth', 'orientation_class', 'horizon_class']
    adds = [t for t in geo if R[t]['both_minus_aligned'] > RULE]
    rec = dict(stage='raw_vs_aligned', registration='Addendum 11 (2026-10-12 13:23)', patches=int(len(X)), images=int(len(set(P['global_index'].tolist()))),
               cells_per_image=CELLS, seed=SEED, folds=FOLDS, block_m=BLOCK, lambdas=LAMBDAS, providers=providers, results=R, rule=RULE,
               unaligned_adds_geometry=adds, provider_cost=R['provider']['both_minus_aligned'], correspondence_target='pending (stage 6 after the correspondence check)',
               code_sha256=sha(__file__), patches_sha256=sha(out / 'patches.npz'), blas_threads=threads)
    (out / 'raw_vs_aligned.json').write_text(json.dumps(rec, indent=1)); log('receipt written: ' + json.dumps(dict(adds=adds, provider_cost=rec['provider_cost'])))


def stage_parts(out, threads):
    """Addendum 11, next step: the per-part vectors the full-data archive keeps (aligned and unaligned means over each part of the
    layer-12 partition, the first fit's relation layer), same 30,000 development images, same read-outs, folds and rule. Part targets
    from the same scene store: log median depth (metric + rough tiers), dominant orientation (classes 0-3: one class over half the
    part), horizon position (0-2), provider. Parts with cells only."""
    ROOT = Path('/home/jubooz/landscape_signatures/graph_pipeline/outputs_v2_vitl/attention_lane/scene_graph_campaign/scene_graph_cities_U8E8_20260929/store')
    import pandas as pd
    gi = np.load(STORE / 'global_index.npy'); want = {int(g): r for r, g in enumerate(gi)}; LI = 1
    A, W, Y = [], [], {k: [] for k in ('logd', 'tier', 'ori', 'hz', 'row')}
    for sc in sorted(ROOT.glob('*.sidecar.parquet')):
        s = pd.read_parquet(sc, columns=['global_index', 'array_row', 'status']); s = s[s.global_index.isin(want.keys()) & (s.status == 'ok')]
        if not len(s): continue
        z = np.load(str(sc).replace('.sidecar.parquet', '.npz')); ar = s.array_row.astype(int).to_numpy()
        alq, als, rwq, rws = z['al_q'][ar, LI], z['al_s'][ar, LI], z['raw_q'][ar, LI], z['raw_s'][ar, LI]; cnt = z['cnt'][ar, LI]
        nd, nt, no, nh = z['node_dist'][ar, LI], z['node_tier'][ar, LI], z['node_orientation'][ar, LI], z['node_horizon'][ar, LI]
        for j, g in enumerate(s.global_index.astype(int)):
            ok = cnt[j] > 0
            A.append((alq[j][ok].astype(np.float32) * als[j][ok, None].astype(np.float32)).astype(np.float16)); W.append((rwq[j][ok].astype(np.float32) * rws[j][ok, None].astype(np.float32)).astype(np.float16))
            Y['logd'].append(np.log(np.where(nd[j][ok] > 0, nd[j][ok], np.nan))); Y['tier'].append(nt[j][ok]); Y['ori'].append(no[j][ok]); Y['hz'].append(nh[j][ok]); Y['row'].append(np.full(ok.sum(), want[g]))
    X = np.concatenate([np.concatenate(A), np.concatenate(W)], 1); Y = {k: np.concatenate(v) for k, v in Y.items()}; sr = Y['row']
    src = np.load(STORE / 'source.npy', allow_pickle=True)[sr]; prov = np.array([PROVIDER[x] for x in src]); pv = {p: i for i, p in enumerate(sorted(set(prov)))}
    e, n = np.load(STORE / 'easting.npy')[sr], np.load(STORE / 'northing.npy')[sr]
    blocks = np.unique(np.c_[np.floor(e / BLOCK), np.floor(n / BLOCK)].astype(np.int64), axis=0, return_inverse=True)[1].ravel()
    fold = np.random.default_rng(SEED).permutation(blocks.max() + 1)[blocks] % FOLDS   # independent of the patch stage's block numbering
    T = {'log_depth': (np.isfinite(Y['logd']) & (Y['tier'] <= 1), np.nan_to_num(Y['logd']).astype(np.float64), None),
         'orientation_class': (Y['ori'] < 4, Y['ori'].astype(np.int64), 4), 'horizon_class': (Y['hz'] < 3, Y['hz'].astype(np.int64), 3),
         'provider': (np.ones(len(sr), bool), np.array([pv[p] for p in prov]), len(pv))}
    inputs = {'aligned': np.arange(1024), 'unaligned': np.arange(1024, 2048), 'both': np.arange(2048)}; R = {}
    for name, (mask, y, C) in T.items():
        t0 = time.time(); Xm, ym, fm = X[mask], y[mask], fold[mask]; S = fold_stats(Xm, ym, C, fm); res = {k: [] for k in inputs}; lams = {k: [] for k in inputs}
        for f in range(FOLDS):
            tr = [g for g in range(FOLDS) if g != f]; inner = tr[0]; fit_in = [g for g in tr if g != inner]; vi = fm == inner; te = fm == f
            for k, cols in inputs.items():
                best = max(LAMBDAS, key=lambda l: score(fit(S, fit_in, cols, l)(Xm[vi]), ym[vi], C))
                res[k].append(score(fit(S, tr, cols, best)(Xm[te]), ym[te], C)); lams[k].append(best)
        m = {k: float(np.mean(v)) for k, v in res.items()}
        R[name] = dict(metric='R2' if C is None else 'balanced_accuracy', parts=int(mask.sum()), classes=C, per_fold=res, lambdas=lams, mean=m,
                       both_minus_aligned=m['both'] - m['aligned'], unaligned_minus_aligned=m['unaligned'] - m['aligned'])
        log(f'parts {name}: ' + ', '.join(f'{k} {v:.3f}' for k, v in m.items()) + f' ({time.time() - t0:.0f} s)')
    rec = dict(stage='raw_vs_aligned_parts', registration='Addendum 11 (2026-10-12 13:23), next step', layer='12 (scene-store layer index 1)', parts=int(len(X)), images=int(len(set(sr.tolist()))),
               results=R, rule=RULE, unaligned_adds_geometry=[t for t in ('log_depth', 'orientation_class', 'horizon_class') if R[t]['both_minus_aligned'] > RULE],
               provider_cost=R['provider']['both_minus_aligned'], code_sha256=sha(__file__), blas_threads=threads)
    (out / 'raw_vs_aligned_parts.json').write_text(json.dumps(rec, indent=1)); log('parts receipt written: ' + json.dumps(dict(adds=rec['unaligned_adds_geometry'], provider_cost=rec['provider_cost'])))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('stage', choices=['sample', 'probe', 'all', 'parts']); ap.add_argument('--out', default=str(NATIVE / 'raw_vs_aligned_20261012'))
    ap.add_argument('--threads', type=int, default=8); a = ap.parse_args(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    if a.stage in ('sample', 'all'): stage_sample(out)
    if a.stage in ('probe', 'all'): stage_probe(out, a.threads)
    if a.stage == 'parts': stage_parts(out, a.threads)
