"""Identity-bound, resumable cache of clean inference codes and fixed measurement targets (engineering generation 2026-10-16, WP1), and the
code diagnostics that must precede any statement about a representation's spread.

A cache belongs to ONE preserved model (its `field_model.pt` hash and binding), one frozen foundation (seal) and one bundle identity; rows
are the frozen train / validation rows (or a bounded seeded cohort of them), in ascending order, in chunks written atomically with a receipt
line per chunk. The outer test is never requested: every row passes the contract guard. A rerun completes the missing chunks and refuses a
manifest that differs in model, data, rows, code or target definition. Per row: the scene code z (float32), the panel targets of
`targets.fixed_targets` (image mean float16, band means float16, presence bitset, cells, relations, part geometry) and the identities
(coordinates, capture, block, provider, weight, split). Size and read cost are estimated from the first chunk before the rest is built and
written into the manifest; nothing native (patches, teacher cells) is cached and the bundle is never duplicated."""
import json, os, time
from pathlib import Path
import numpy as np, torch
from .common import save_json, load_json, sha_array, sha_file, code_hashes, now, mem, CACHE_FILES
from .targets import fixed_targets, pack_bits, unpack_bits

CACHE_VERSION = 'biel_field_codes_v2_20261016r2'   # v2: per-chunk payload hashes, content identity, effective code support bound (review R1 / R5)
PAYLOAD_KEYS = ('rows', 'z', 'y_img', 'y_bands', 'presence', 'cells', 'cells_ok', 'pos', 'relations', 'pair_a', 'pair_b', 'part_geometry', 'coords', 'coords_ok', 'weight', 'capture', 'block', 'provider', 'exterior', 'split')


def payload_sha(arrs):
    """One digest over every payload array of a chunk in a fixed key order (dtype, shape and bytes)."""
    import hashlib; h = hashlib.sha256()
    for k in PAYLOAD_KEYS:
        a = np.ascontiguousarray(arrs[k]); h.update(k.encode()); h.update(str(a.dtype).encode()); h.update(str(a.shape).encode()); h.update(a.tobytes())
    return h.hexdigest()


def support_of(model): return model.code_support() if hasattr(model, 'code_support') else ('sphere' if getattr(getattr(model, 'adapter', None), 'scene_norm', None) == 'sphere' else 'ambient')
PRECISION = dict(z='float32', y_img='float16', y_bands='float16', presence='uint8 packed bits', cells='int16', pos='float16', relations='int8', part_geometry='float16', coords='float32', weight='float32')


def model_identity(ck_path, ck, model=None):
    return dict(path=str(ck_path), sha256=sha_file(ck_path), binding=ck['binding'], recipe=ck['recipe'], variant=ck['cfg'].get('variant'), best_epoch=ck.get('best_epoch'), development_fold=ck['cfg'].get('development_fold'),
                shared=ck['cfg'].get('shared'), scene_norm_option=ck['cfg'].get('scene_norm'), code_support=support_of(model) if model is not None else None, geo_grad_scale=ck['cfg'].get('geo_grad_scale'), geo_detach=ck['cfg'].get('geo_detach'))


def manifest_binding(man):
    """The part of the manifest a rerun must match exactly."""
    keys = ('version', 'model', 'frozen', 'data_identity', 'rows', 'chunk_rows', 'targets', 'code', 'grid', 'd_z', 'V', 'D', 'Q', 'code_support'); return {k: man.get(k) for k in keys}


def content_identity(man):
    """The content identity of a complete cache: everything a head or export must be bound to (foundation, data, model, support, targets,
    precision, code, rows and every chunk's payload digest)."""
    from .common import digest
    return digest(dict(manifest_binding(man), precision=man.get('precision'), chunks=[(c['index'], c['rows_sha256'], c.get('payload_sha256')) for c in man['chunks']]))


class Cache:
    def __init__(self, folder): self.folder = Path(folder); self.man = load_json(self.folder / 'manifest.json') if (self.folder / 'manifest.json').exists() else None

    def complete(self): return bool(self.man) and self.man.get('status') == 'complete' and all((self.folder / 'chunks' / f"{c['index']:05d}.npz").exists() for c in self.man['chunks'])

    def load(self, keys=None):
        """Materialise the cache once (never index lazily in loops). Returns dict of concatenated arrays + 'manifest' (+ 'content_sha256'). Every chunk is
        verified by its recorded row hash AND its payload digest over all arrays (review R5): a changed code or target is refused."""
        if not self.complete(): raise ValueError(f'cache incomplete or missing: {self.folder}')
        parts = []
        for c in self.man['chunks']:
            f = dict(np.load(self.folder / 'chunks' / f"{c['index']:05d}.npz"))
            if sha_array(f['rows']) != c['rows_sha256']: raise ValueError(f"cache chunk {c['index']} rows differ from the manifest")
            if payload_sha(f) != c.get('payload_sha256'): raise ValueError(f"CACHE REFUSED: chunk {c['index']} payload differs from the manifest digest")
            parts.append({k: v for k, v in f.items() if keys is None or k in keys or k == 'rows'})
        out = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}; out['manifest'] = self.man; out['content_sha256'] = content_identity(self.man)
        if sha_array(out['rows']) != self.man['rows']['all_sha256']: raise ValueError('cache rows differ from the manifest')
        return out


@torch.no_grad()
def build_cache(model, data, rows_train, rows_val, folder, device, log=print, chunk_rows=2048, model_ident=None, generation='biel_field_engineering_20261016', estimate_only=False, max_chunks=None):
    """Build or resume the cache for `model` over the given rows (train / val of the data interface; a bounded cohort is a subset). Returns the manifest."""
    folder = Path(folder); (folder / 'chunks').mkdir(parents=True, exist_ok=True); model.eval(); t_start = time.time()
    rows = np.sort(np.concatenate([np.asarray(rows_train), np.asarray(rows_val)]).astype(np.int64)); split = np.zeros(len(rows), np.int8); split[np.isin(rows, np.asarray(rows_val))] = 1
    if np.intersect1d(np.asarray(rows_train), np.asarray(rows_val)).size: raise ValueError('train and validation rows overlap')
    grid = int(round(data.n_cells ** 0.5)); V = int(data.vocab_size); D = 1024; Q = min(64, data.n_cells); d_z = int(model.d_z); support = support_of(model)
    if model_ident is not None and model_ident.get('code_support') not in (None, support): raise ValueError('model identity support differs from the model route')
    if model_ident is not None: model_ident = dict(model_ident, code_support=support)
    if model_ident is None:   # an in-memory model (synthetic engineering) is bound by the hash of its parameters
        import hashlib; h = hashlib.sha256()
        for k, v in sorted(model.state_dict().items()): h.update(k.encode()); h.update(v.detach().cpu().contiguous().numpy().tobytes())
        model_ident = dict(kind='in-memory model (synthetic engineering)', state_sha256=h.hexdigest(), scene_norm_option=getattr(getattr(model, 'adapter', None), 'scene_norm', None), code_support=support)
    man = dict(version=CACHE_VERSION, generation=generation, model=model_ident, frozen=data.identity.get('frozen') if isinstance(data.identity, dict) else None,
               data_identity={k: v for k, v in data.identity.items() if k not in ('frozen',)} if isinstance(data.identity, dict) else str(data.identity),
               rows=dict(n=int(len(rows)), train=int((split == 0).sum()), val=int((split == 1).sum()), all_sha256=sha_array(rows), train_sha256=sha_array(rows[split == 0]), val_sha256=sha_array(rows[split == 1]), order='ascending row id; split 0 train 1 val'),
               chunk_rows=int(chunk_rows), targets=dict(Q=Q, cell_seed='evaluate.CELL_SEED row-seeded exterior cells', unit='L2-normalised DINO.txt-aligned cell vectors', image='mean of unit cell vectors (no renormalisation)', bands='2 x 2 position bands (upper/lower x left/right), mean of unit vectors per band, concatenated', presence='image-level atom presence over the Q cells (bitset over the frozen vocabulary)', relations='directed depth order / occlusion / touch labels per part pair (-1 unsupported)'),
               code=code_hashes(CACHE_FILES), grid=grid, d_z=d_z, V=V, D=D, Q=Q, code_support=support, support_note='the support of the codes as the representation route produces them (sphere of radius sqrt d, or ambient for frozen v3 codes); every read-out, reference and export of this cache uses this support', dims=dict(n_cells=int(data.n_cells), vocab_size=int(data.vocab_size), d_scene3=int(data.d_scene3), d_local3=int(data.d_local3)), precision=PRECISION, chunks=[], status='building', started=now())
    mp = folder / 'manifest.json'
    if mp.exists():
        old = load_json(mp)
        if manifest_binding(old) != manifest_binding(man): raise ValueError('CACHE REFUSED: existing manifest differs (model, data, rows, chunking, targets or code)')
        man['chunks'] = [c for c in old['chunks'] if (folder / 'chunks' / f"{c['index']:05d}.npz").exists()]; man['started'] = old.get('started', man['started']); man['estimate'] = old.get('estimate')
        log(f"cache resume: {len(man['chunks'])} chunks present")
    starts = list(range(0, len(rows), chunk_rows)); done = {c['index'] for c in man['chunks']}; per_row = None; B = 32
    for ci, s in enumerate(starts):
        if ci in done: continue
        if max_chunks is not None and ci >= max_chunks: break
        idx = rows[s:s + chunk_rows]; sp = split[s:s + chunk_rows]; t0 = time.time(); acc = {}
        def put(k, v): acc.setdefault(k, []).append(np.asarray(v))
        for bn in data.batches([idx[j:j + B] for j in range(0, len(idx), B)], 'cache'):
            b = data.to_device(bn, device); ex = data.extras(bn['rows']); fo = data.frozen_forward(b); z = model(fo, b)['scene']; T = fixed_targets(b, bn['rows'], grid, V, Q)
            # the reader yields VIEWS onto reused shared-memory slots: anything kept past the iteration must be copied (F54, 2026-10-16)
            put('rows', np.array(bn['rows'], copy=True)); put('z', z.float().cpu().numpy()); put('y_img', T['y_img'].cpu().numpy().astype(np.float16)); put('y_bands', T['y_bands'].cpu().numpy().astype(np.float16)); put('presence', pack_bits(T['presence'].cpu().numpy()))
            put('cells', T['cells'].cpu().numpy().astype(np.int16)); put('cells_ok', T['cells_ok'].cpu().numpy()); put('pos', T['pos'].cpu().numpy().astype(np.float16)); put('relations', T['relations'].cpu().numpy().astype(np.int8)); put('pair_a', T['pair_a'].cpu().numpy().astype(np.int8)); put('pair_b', T['pair_b'].cpu().numpy().astype(np.int8))
            put('part_geometry', T['part_geometry'].cpu().numpy().astype(np.float16)); put('coords', ex['coords']); put('coords_ok', ex['coords_ok']); put('weight', ex['weight']); put('capture', ex['capture']); put('block', ex['block']); put('provider', np.asarray(ex['provider']).astype(np.int16)); put('exterior', b['e_cell'].sum(1).cpu().numpy().astype(np.int16))
        arrs = {k: np.concatenate(v) for k, v in acc.items()}; order = np.argsort(arrs['rows'], kind='stable'); arrs = {k: v[order] for k, v in arrs.items()}   # the prefetching reader may deliver batches out of order: sort by row id
        if not np.array_equal(arrs['rows'], idx): raise ValueError('cache chunk rows differ from the requested rows')
        arrs['split'] = sp; tmp = folder / 'chunks' / f'{ci:05d}.npz.tmp'; final = folder / 'chunks' / f'{ci:05d}.npz'
        with open(tmp, 'wb') as f: np.savez(f, **arrs); f.flush(); os.fsync(f.fileno())
        os.replace(tmp, final); dt = time.time() - t0; nbytes = final.stat().st_size
        man['chunks'].append(dict(index=ci, n=int(len(idx)), rows_sha256=sha_array(idx), payload_sha256=payload_sha(arrs), bytes=int(nbytes), seconds=round(dt, 2), written=now())); man['chunks'].sort(key=lambda c: c['index'])
        if per_row is None:
            per_row = nbytes / len(idx); rate = len(idx) / dt; n_pop = 178684 + 41421
            man['estimate'] = dict(bytes_per_row=round(per_row), rows_per_s=round(rate, 1), this_cohort_gb=round(per_row * len(rows) / 1e9, 3), this_cohort_minutes=round(len(rows) / rate / 60, 1), full_population_rows=n_pop, full_population_gb=round(per_row * n_pop / 1e9, 2), full_population_minutes=round(n_pop / rate / 60, 1),
                                   note='one reader pass over the bundle per model (the dominant cost is the teacher-target read, as in training); nothing native is cached; the bundle is not duplicated', measured_on=str(device), rss=mem())
            log(f"cache estimate: {per_row / 1024:.1f} KB/row, {rate:.0f} rows/s -> this cohort {man['estimate']['this_cohort_gb']} GB / {man['estimate']['this_cohort_minutes']} min; population {man['estimate']['full_population_gb']} GB / {man['estimate']['full_population_minutes']} min")
            if estimate_only: man['status'] = 'estimate_only'; save_json(mp, man); return man
        save_json(mp, man); log(f'cache chunk {ci + 1}/{len(starts)} ({len(idx)} rows, {dt:.0f} s)')
    man['status'] = 'complete' if len(man['chunks']) == len(starts) else 'partial'; man['finished'] = now(); man['seconds'] = time.time() - t_start
    if man['status'] == 'complete': man['content_sha256'] = content_identity(man)
    if hasattr(data, 'contract'): man['read_ledger'] = data.contract.ledger_record(); man['outer_test_rows_read'] = 0
    save_json(mp, man); log(f"cache {man['status']}: {len(man['chunks'])} chunks, {sum(c['bytes'] for c in man['chunks']) / 1e9:.3f} GB"); return man


# ============================================================================================================== diagnostics
def _pdist(X):
    """Pairwise Euclidean distances through the Gram matrix (no (n, n, d) broadcast: 2,000 x 2,000 x 4,096 would be 130 GB)."""
    X = np.asarray(X, np.float64); sq = (X * X).sum(1); G = X @ X.T; return np.sqrt(np.maximum(sq[:, None] + sq[None, :] - 2 * G, 0.0))


def _weighted_cov(z, w):
    w = w / w.sum(); mu = (z * w[:, None]).sum(0); zc = z - mu; return mu, zc, (zc * w[:, None]).T @ zc


def effective_rank(eig):
    e = np.clip(np.asarray(eig, np.float64), 0, None); s = e.sum()
    if s <= 0: return dict(participation_ratio=0.0, entropy=0.0)
    p = e / s; return dict(participation_ratio=float(s ** 2 / (e ** 2).sum()), entropy=float(np.exp(-(p[p > 0] * np.log(p[p > 0])).sum())))


@torch.no_grad()
def diagnose(C, model, device, n_sample=2000, seed=0, log=print):
    """Code diagnostics on the TRAINING side of a cache (capture-balanced weights): centred covariance spectrum and effective rank, variation
    relative to the common offset, bounded pair distances (within / between captures, nearest neighbour), decoder sensitivity (finite-difference
    amplification of the decoded image mean along random and principal directions), and content / arrangement retention as retrieval agreement
    between code-space neighbours and target-space neighbours (image mean = content, band means = arrangement). A larger spread is not success."""
    tr = C['split'] == 0; z = C['z'][tr].astype(np.float64); w = C['weight'][tr].astype(np.float64); cap = C['capture'][tr]; g = np.random.default_rng(seed); n = len(z)
    mu, zc, cov = _weighted_cov(z, w); eig = np.linalg.eigvalsh(cov)[::-1]; er = effective_rank(eig); std = np.sqrt(np.clip(np.diag(cov), 0, None))
    out = dict(rows=int(n), d_z=int(z.shape[1]), code_norm_mean=float(np.linalg.norm(z, axis=1).mean()), offset_norm=float(np.linalg.norm(mu)), centred_norm_mean=float(np.linalg.norm(zc, axis=1).mean()),
               variation_relative_to_offset=float(np.linalg.norm(zc, axis=1).mean() / max(np.linalg.norm(mu), 1e-12)), per_dim_std=dict(mean=float(std.mean()), min=float(std.min()), max=float(std.max())),
               covariance_spectrum=dict(top=eig[:16].round(6).tolist(), share_top1=float(eig[0] / max(eig.sum(), 1e-12)), share_top8=float(eig[:8].sum() / max(eig.sum(), 1e-12)), share_top32=float(eig[:32].sum() / max(eig.sum(), 1e-12)), dims_for_90pct=int(np.searchsorted(np.cumsum(eig) / max(eig.sum(), 1e-12), 0.9) + 1)), effective_rank=er)
    # bounded pairs
    s = np.sort(g.choice(n, min(n_sample, n), replace=False)); zs = zc[s]; cs = cap[s]; d = _pdist(zs); np.fill_diagonal(d, np.inf); same = cs[:, None] == cs[None, :]
    nn = d.min(1); within = d[same & np.isfinite(d)]; between = d[~same & np.isfinite(d)]
    out['pair_distances'] = dict(sample_rows=int(len(s)), nearest_neighbour=dict(mean=float(nn.mean()), median=float(np.median(nn)), p10=float(np.percentile(nn, 10)), p90=float(np.percentile(nn, 90))), between_captures=dict(mean=float(between.mean()), median=float(np.median(between))) if len(between) else None,
                                 within_captures=dict(mean=float(within.mean()), median=float(np.median(within)), pairs=int(len(within))) if len(within) else None, within_over_between=float(within.mean() / between.mean()) if len(within) and len(between) else None, note='centred codes; sampled rows only (no population all-pairs)')
    # decoder sensitivity: finite differences of the decoded image mean along random directions and the top principal directions, at the sampled rows
    ns = min(256, len(s)); i = s[:ns]; zt = torch.from_numpy(C['z'][tr][i]).float().to(device); cells = torch.from_numpy(C['cells'][tr][i].astype(np.int64)).to(device); pos = torch.from_numpy(C['pos'][tr][i].astype(np.float32)).to(device); ok = torch.from_numpy(C['cells_ok'][tr][i]).to(device)
    from .evaluate import _decode_unit, image_mean, _project
    sphere = C['manifest'].get('code_support', support_of(model)) == 'sphere'
    def dec(zz): return image_mean(_decode_unit(model, zz[:, None, :], cells, pos, ok), ok)[:, 0]
    base = dec(zt); eps = 0.05 * float(np.sqrt(z.shape[1])); evec = np.linalg.eigh(cov)[1][:, ::-1]; sens = {}
    for name, dirs in (('random', g.normal(size=(ns, z.shape[1]))), ('principal_top1', np.tile(evec[:, 0], (ns, 1))), ('principal_top8_mean', np.tile(evec[:, :8].mean(1), (ns, 1)))):
        u = torch.from_numpy(dirs / np.linalg.norm(dirs, axis=1, keepdims=True)).float().to(device); z2 = _project(zt + eps * u, sphere); d_out = torch.linalg.vector_norm(dec(z2) - base, dim=-1); d_in = torch.linalg.vector_norm(z2 - zt, dim=-1)
        sens[name] = dict(amplification_mean=float((d_out / d_in.clamp(min=1e-12)).mean()), output_change_mean=float(d_out.mean()), input_step_mean=float(d_in.mean()))
    nn_idx = d[:ns].argmin(1); zn = torch.from_numpy(C['z'][tr][s[nn_idx]]).float().to(device); d_nn = torch.linalg.vector_norm(dec(zn) - base, dim=-1); d_in = torch.linalg.vector_norm(zn - zt, dim=-1)
    sens['nearest_neighbour_code'] = dict(output_change_mean=float(d_nn.mean()), input_distance_mean=float(d_in.mean()), amplification_mean=float((d_nn / d_in.clamp(min=1e-12)).mean()))
    sens['note'] = f'finite difference of the decoded image mean (unit vectors over the row cells) per unit code step, step {eps:.3f} on the code sphere; large amplification means small code differences carry the decoded content'
    out['decoder_sensitivity'] = sens
    # retention as retrieval agreement: neighbours in code space vs neighbours in target space (content: image mean; arrangement: band means), sampled queries
    yi = C['y_img'][tr][s].astype(np.float32); yb = C['y_bands'][tr][s].astype(np.float32); zq = zs / np.linalg.norm(zs, axis=1, keepdims=True).clip(1e-12)
    def knn(Xq, k=10):
        dd = _pdist(Xq); np.fill_diagonal(dd, np.inf); return np.argsort(dd, axis=1, kind='stable')[:, :k]
    kz, ki, kb = knn(zq), knn(yi), knn(yb); rec = lambda a, b: float(np.mean([len(set(a[q]) & set(b[q])) / a.shape[1] for q in range(len(a))]))
    chance = kz.shape[1] / max(len(s) - 1, 1)
    out['retention_retrieval'] = dict(sample_rows=int(len(s)), k=10, content_agreement=rec(kz, ki), arrangement_agreement=rec(kz, kb), content_vs_arrangement_targets=rec(ki, kb), chance=float(chance), note='share of the 10 nearest code-space neighbours (centred, cosine) that are also among the 10 nearest target-space neighbours; content = image mean, arrangement = band means')
    out['z_std_mean_unweighted'] = float(z.std(0).mean()); out['note'] = 'spread (z_std) alone is not a verdict: the spectrum, the effective rank, the decoder amplification and the retrieval agreement are read together'
    return out
