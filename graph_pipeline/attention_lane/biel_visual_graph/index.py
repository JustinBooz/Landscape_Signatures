"""The retrieval index of the eligible Biel reference (220,105 rows): image content vectors and retrieval graphs, built by one resumable pass
over the verified teacher bundle (stored features only; no extraction, no model).

Build: chunks of CHUNK reference rows (cache order), files grouped and read by parallel readers; each chunk is written once to
chunks/<k>.npz with its digest recorded in build_state.json (resumable; a chunk whose digest differs is refused). Assembly concatenates the
chunks into contiguous arrays, fits the PCA-64 candidate projection on a seeded node sample, digests every array into manifest.json and only
then marks the index complete. A partial or altered index is refused by Index().

Per row: content (1024 float16) = normalised mean unit cell vector over retained cells; retrieval nodes (recipe: components >= 2 cells,
largest 24) with int8 features + float16 scale, mass (fraction of retained cells), centroid (grid fraction), component index (graph table
order), cell count, level-3 slot; A (indexed mass) and the retained-cell count."""
import json, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
from .common import BULK, EXPECTED, CONTRACTS, sha_file, sha_array, save_json, load_json, now, code_hashes, digest
from . import graph as G, retrieval as RT

CHUNK, BUDGET, MIN_CELLS, PCA_DIM, PCA_SAMPLE = 4096, 24, 2, 64, 200_000
ROOT = BULK / 'index_g1'


def row_entry(t):
    """(content vector, node records) of one teacher row (graph.build's input, light form)."""
    s33 = np.asarray(t['support33'], np.float64); ret = s33 >= 0.5; nret = int(ret.sum()); u = G.unit(t['al_q'])
    img = u[ret].mean(0) if nret else np.zeros(u.shape[1], np.float32); img = img / max(float(np.linalg.norm(img)), 1e-12)
    lab, table = G.components(t['slot'], ret); idx, a, cen, A = G.retrieval_nodes(table, None, nret, BUDGET, MIN_CELLS)
    F = G.node_features(u, [table[i][2] for i in idx]); q, s = RT.quantize(F)
    return img.astype(np.float16), dict(q=q, s=s, mass=a.astype(np.float32), cen=cen.astype(np.float32), comp=np.array(idx, np.int16), cells=np.array([len(table[i][2]) for i in idx], np.int16),
                                        slot=np.array([table[i][0] for i in idx], np.int8), k=np.array([table[i][1] for i in idx], np.int16)), float(A), nret, len(table)


def _chunk_arrays(bundle, rows, workers):
    by_file = {}
    for i, r in enumerate(rows): by_file.setdefault(int(bundle.file_of[r]), []).append((i, int(r)))
    res = [None] * len(rows)
    def work(item):
        _, lst = item
        for i, r in lst: res[i] = row_entry(bundle.teacher_row(r, light=True))
        return len(lst)
    with ThreadPoolExecutor(workers) as ex: n = sum(ex.map(work, by_file.items()))
    assert n == len(rows)
    content = np.stack([x[0] for x in res]); nn = np.array([len(x[1]['mass']) for x in res], np.int64)
    cat = lambda k: np.concatenate([x[1][k] for x in res]) if nn.sum() else np.zeros(0)
    return dict(content=content, n_nodes=nn, node_q=cat('q'), node_s=cat('s'), node_mass=cat('mass'), node_cen=cat('cen'), node_comp=cat('comp'), node_cells=cat('cells'), node_slot=cat('slot'), node_k=cat('k'),
                indexed_mass=np.array([x[2] for x in res], np.float32), retained=np.array([x[3] for x in res], np.int16), components=np.array([x[4] for x in res], np.int16)), len(by_file)


def build(refs, bundle, root=ROOT, workers=8, limit=None, log=print):
    """Build or resume. refs: archive.reference_table() frame (cache order). limit: a bounded prefix (labelled bounded; never served)."""
    root = Path(root); (root / 'chunks').mkdir(parents=True, exist_ok=True); rows = refs.row.values.astype(np.int64)
    n = len(rows) if limit is None else min(int(limit), len(rows)); sp = root / 'build_state.json'
    ident = dict(rows=int(n), rows_sha256=sha_array(rows[:n]), full_population_rows_sha256=EXPECTED['rows'], bounded=limit is not None, chunk=CHUNK, budget=BUDGET, min_cells=MIN_CELLS,
                 bundle_manifest_sha256=EXPECTED['bundle_manifest'], teacher_index_sha256=EXPECTED['teacher_index'], contracts=CONTRACTS, code=code_hashes())
    st = load_json(sp) if sp.exists() else None
    if st is not None:
        if {k: st['identity'][k] for k in ('rows_sha256', 'chunk', 'budget', 'min_cells', 'bundle_manifest_sha256')} != {k: ident[k] for k in ('rows_sha256', 'chunk', 'budget', 'min_cells', 'bundle_manifest_sha256')}:
            raise ValueError('index refused: the existing build state was written for other rows or another recipe')
        if st['identity']['code'] != ident['code']: log('index: code changed since the build started (recorded per chunk)')
    else: st = dict(identity=ident, chunks={}, started=now()); save_json(sp, st)
    t0 = time.time(); done0 = len(st['chunks'])
    for c0 in range(0, n, CHUNK):
        key = str(c0 // CHUNK); out = root / 'chunks' / f'{key}.npz'
        if key in st['chunks']:
            if not out.exists() or sha_file(out) != st['chunks'][key]['sha256']: raise ValueError(f'index chunk {key} missing or altered; delete it and its state entry to rebuild')
            continue
        t1 = time.time(); arr, nf = _chunk_arrays(bundle, rows[c0:min(c0 + CHUNK, n)], workers); tmp = out.with_name(out.name + '.tmp.npz'); np.savez(tmp, **arr); tmp.replace(out)
        st['chunks'][key] = dict(rows=[c0, min(c0 + CHUNK, n)], sha256=sha_file(out), seconds=round(time.time() - t1, 2), files=nf, nodes=int(arr['n_nodes'].sum()), code=digest(code_hashes())); save_json(sp, st)
        k = len(st['chunks']) - done0; el = time.time() - t0
        log(f'index: chunk {key} ({min(c0 + CHUNK, n)}/{n} rows, {st["chunks"][key]["seconds"]:.1f} s, {(min(c0 + CHUNK, n) - c0) / max(st["chunks"][key]["seconds"], 1e-9):.0f} rows/s; eta {el / k * ((n - c0 - CHUNK) / CHUNK) / 60:.1f} min)')
    return assemble(root, refs, n, st, log)


def assemble(root, refs, n, st, log=print):
    """Stream the chunks into contiguous arrays (memory = one chunk + the PCA sample), fit PCA-64 on a seeded node sample, digest, publish."""
    root = Path(root); keys = sorted(st['chunks'], key=int)
    heads = [np.load(root / 'chunks' / f'{k}.npz') for k in keys]; nn = np.concatenate([h['n_nodes'] for h in heads]); total = int(nn.sum())
    if len(nn) != n: raise ValueError('index assembly: row count differs')
    off = np.zeros(n + 1, np.int64); off[1:] = np.cumsum(nn)
    row_keys, node_keys = ('content', 'indexed_mass', 'retained', 'components'), ('node_q', 'node_s', 'node_mass', 'node_cen', 'node_comp', 'node_cells', 'node_slot', 'node_k')
    proto = {k: heads[0][k] for k in row_keys + node_keys}; out = {}
    for k in row_keys: out[k] = np.lib.format.open_memmap(root / f'{k}.npy', mode='w+', dtype=proto[k].dtype, shape=(n,) + proto[k].shape[1:])
    for k in node_keys: out[k] = np.lib.format.open_memmap(root / f'{k}.npy', mode='w+', dtype=proto[k].dtype, shape=(total,) + proto[k].shape[1:])
    r0 = m0 = 0
    for h in heads:
        rn, mn = len(h['n_nodes']), int(h['n_nodes'].sum())
        for k in row_keys: out[k][r0:r0 + rn] = h[k]
        for k in node_keys: out[k][m0:m0 + mn] = h[k]
        r0 += rn; m0 += mn
    for v in out.values(): v.flush()
    g = np.random.default_rng(20261022); smp = np.sort(g.choice(total, min(PCA_SAMPLE, total), replace=False))
    Fs = RT.dequantize(np.asarray(out['node_q'][smp]), np.asarray(out['node_s'][smp])); mu = Fs.mean(0); _, S, Vt = np.linalg.svd(Fs - mu, full_matrices=False); P = Vt[:PCA_DIM].astype(np.float32)
    ev = float((S[:PCA_DIM] ** 2).sum() / (S ** 2).sum()); del Fs
    pca_nodes = np.lib.format.open_memmap(root / 'node_pca.npy', mode='w+', dtype=np.float16, shape=(total, PCA_DIM))
    for a in range(0, total, 262144):
        b = min(a + 262144, total); pca_nodes[a:b] = ((RT.dequantize(np.asarray(out['node_q'][a:b]), np.asarray(out['node_s'][a:b])) - mu) @ P.T).astype(np.float16)
    pca_nodes.flush(); del pca_nodes, out
    np.save(root / 'node_offsets.npy', off); np.savez(root / 'pca.npz', mean=mu.astype(np.float32), components=P); refs.iloc[:n].to_parquet(root / 'refs.parquet', index=False)
    files = {}
    for k in row_keys + node_keys + ('node_pca', 'node_offsets'):
        a = np.load(root / f'{k}.npy', mmap_mode='r'); files[k] = dict(sha256=sha_file(root / f'{k}.npy'), shape=list(a.shape), dtype=str(a.dtype))
    files['pca'] = dict(sha256=sha_file(root / 'pca.npz')); files['refs'] = dict(sha256=sha_file(root / 'refs.parquet'), rows=int(n))
    ia = np.load(root / 'indexed_mass.npy')
    man = dict(status='complete', contract=CONTRACTS['retrieval'], identity=st['identity'], rows=int(n), nodes=total, files=files, pca=dict(dim=PCA_DIM, sample=int(len(smp)), seed=20261022, explained_variance=ev, use='candidate generation for subgraph queries only'),
               node_stats=dict(per_image_p50=float(np.median(nn)), per_image_p90=float(np.percentile(nn, 90)), indexed_mass_p10=float(np.percentile(ia, 10)), indexed_mass_p50=float(np.median(ia))),
               build_seconds=float(sum(c['seconds'] for c in st['chunks'].values())), written=now())
    save_json(root / 'manifest.json', man); log(f'index: complete ({n} rows, {total} nodes, PCA-64 explains {ev:.3f})'); return man


class Index:
    """Read-only index; refuses an incomplete or altered index (full digests at bind time with verify=True; sizes always)."""
    def __init__(self, root=ROOT, verify=True, require_full=True):
        root = Path(root); self.root = root; man = load_json(root / 'manifest.json')
        if man.get('status') != 'complete': raise ValueError('index incomplete')
        if require_full and (man['identity']['bounded'] or man['identity']['rows_sha256'] != EXPECTED['rows']): raise ValueError('index refused: not the full eligible population')
        for k, f in man['files'].items():
            p = root / (f'{k}.npz' if k == 'pca' else (f'{k}.parquet' if k == 'refs' else f'{k}.npy'))
            if not p.exists(): raise ValueError(f'index file missing: {p.name}')
            if verify and sha_file(p) != f['sha256']: raise ValueError(f'index file altered: {p.name}')
        self.man = man; L = lambda k, mm=None: np.load(root / f'{k}.npy', mmap_mode=mm)
        import pandas as pd
        self.refs = pd.read_parquet(root / 'refs.parquet'); self.n = len(self.refs)
        self.content = L('content').astype(np.float32); self.off = L('node_offsets'); self.q = L('node_q', 'r'); self.s = L('node_s'); self.mass = L('node_mass'); self.cen = L('node_cen'); self.comp = L('node_comp')
        self.cells = L('node_cells'); self.slot = L('node_slot'); self.k = L('node_k'); self.A = L('indexed_mass'); self.retained = L('retained'); self.pca_nodes = L('node_pca').astype(np.float32)
        z = np.load(root / 'pca.npz'); self.pca_mean, self.pca_P = z['mean'], z['components']
        self.node_image = np.repeat(np.arange(self.n), np.diff(self.off)); self.row_pos = {int(r): i for i, r in enumerate(self.refs.row.values)}
        self.identity = dict(root=str(root), manifest_sha256=sha_file(root / 'manifest.json'), rows=self.n, nodes=int(self.off[-1]), bounded=man['identity']['bounded'])

    def graph(self, i):
        a, b = int(self.off[i]), int(self.off[i + 1]); F = RT.dequantize(np.asarray(self.q[a:b]), self.s[a:b])
        ids = [f'c{int(s)}.{int(k)}' for s, k in zip(self.slot[a:b], self.k[a:b])]
        return RT.Graph(F, self.mass[a:b].astype(np.float64), self.cen[a:b].astype(np.float64), ids, float(self.A[i]), int(self.retained[i]))
