"""Token dataset for the place model: one verified scene-graph generation -> per-cell tokens (contract §3).

Per image: the retained exterior cells (E class, <= 64) as tokens. Each token carries
  atoms      top-K atoms by activation from the frozen flat code archive (ids + activations; the full sparse code stays in the archive)
  aligned    the reference-free 1,024-d aligned cell vector from the corpus patch stream (int8 + scale, as stored)
  position   (row, col) of the cell in [0, 1]
  geometry   cell log depth (area-weighted mean of the valid 33x33 patch medians), validity share, tier, log-depth dispersion,
             normal class (sideways / up / down / towards / unknown), horizon relation (above / below / straddles / unknown)
  parts      the eight-part label of the cell at each layer (majority patch area; -1 = none)
Per image: camera frame (FOV known, crop HFOV, gravity source, provider, FOV variant, horizon available), the measured
part-to-part attention (8x8 per layer, with head SD), and the identity / place / capture / coordinate indexes.
Relations are read from the generation's edge and triple tables at training time (targets of scheme D).
Caches one npz per shard under <cache_dir>; resumable; every cache records the generation's verification sha.
"""
import json, os, sys, time, hashlib
from pathlib import Path
import numpy as np
import pandas as pd
ROOT = Path('/home/jubooz/landscape_signatures'); LANE = ROOT / 'graph_pipeline/attention_lane'
sys.path[:0] = [str(LANE), str(ROOT / 'graph_pipeline'), str(ROOT / 'scripts/archive_ingestion'), str(ROOT / 'scripts/one_off')]
TOPK_ATOMS = 32; N_ATOMS = 32768; G = 33; CROP = 518
NORMAL_CLASSES = ('sideways', 'up', 'down', 'towards', 'unknown'); HORIZON = ('above', 'below', 'straddles', 'unknown'); TIERS = ('metric', 'rough', 'order_only', 'no_depth')
GRAVITY = {'camera axes (no reliable gravity)': 0, 'MoGe-3 estimated up': 1, 'Apple recorded rig pitch/roll': 2}
PROVIDERS = ('apple', 'commons', 'flickr', 'google', 'mapillary_expansion', 'mapillary_pano', 'mapillary_pano_ch', 'mapillary_sequence')
FOV_VARIANTS = ('fov90', 'fov_capped', 'native')
VERSION = 'place_tokens_v2_20260930'


def sha_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(8 << 20), b''): h.update(block)
    return h.hexdigest()


def cell_overlap():
    """(1089, 64) share of each patch's area in each 8x8 cell, and patch areas."""
    from scene_graph_pass import overlap_matrix
    return overlap_matrix()


def cell_geometry(cell_depth, cell_valid, cell_normals, labels, W, A, up, horizon_row):
    """Aggregate the 33x33 patch grid to the 64 cells: log-depth mean / dispersion / validity, tier by the registered rule
    (applied at read time with the frame's FOV knowledge), normal class in the gravity frame, horizon relation."""
    import corpus_pass as CP
    d = np.asarray(cell_depth, np.float64).ravel(); v = np.asarray(cell_valid, np.float64).ravel()
    fin = np.isfinite(d) & (d > 0) & (v >= 0.5)
    WA = W * A[:, None]                                    # (1089, 64) patch area inside each cell
    area = WA.sum(0); valid_area = (WA * fin[:, None]).sum(0)
    ld = np.where(fin, np.log(np.where(fin, d, 1.0)), 0.0)
    logd = np.where(valid_area > 0, (WA * (ld * fin)[:, None]).sum(0) / np.maximum(valid_area, 1e-9), np.nan)
    m2 = np.where(valid_area > 0, (WA * ((ld ** 2) * fin)[:, None]).sum(0) / np.maximum(valid_area, 1e-9), np.nan)
    disp = np.sqrt(np.maximum(m2 - logd ** 2, 0)); valid_share = valid_area / np.maximum(area, 1e-9)
    ok = valid_share >= 0.5
    logd = np.where(ok, logd, np.nan); disp = np.where(ok, disp, np.nan)
    n = np.asarray(cell_normals, np.float64).reshape(-1, 3); nok = np.isfinite(n).all(1) & (np.linalg.norm(n, axis=1) > 0.5)
    classes = np.full(len(n), 4, np.int8)
    if up is not None and nok.any(): classes[nok] = CP.orientation_classes(n[nok], CP.orientation_frame(np.asarray(up, float)))
    elif nok.any(): classes[nok] = CP.orientation_classes(n[nok], None)
    ncls = np.full(64, 4, np.int8)
    for c in range(64):
        w = WA[:, c] * nok
        if w.sum() >= 0.5 * area[c]:
            counts = np.bincount(classes[nok], weights=w[nok], minlength=5)[:4]; ncls[c] = int(counts.argmax()) if counts.max() > 0.5 * w.sum() else 4
    rows = (np.arange(64) // 8 + 0.5) * CROP / 8
    hz = np.full(64, 3, np.int8)
    if horizon_row is not None:
        top = (np.arange(64) // 8) * CROP / 8; bottom = top + CROP / 8
        hz = np.where(bottom < horizon_row, 0, np.where(top > horizon_row, 1, 2)).astype(np.int8)
    return logd.astype(np.float32), disp.astype(np.float32), valid_share.astype(np.float32), ncls, hz


def part_of_cells(labels, W, A):
    """(4, 64) majority part per cell per layer by patch area; -1 when the cell has no labelled patch area."""
    out = np.full((labels.shape[0], 64), -1, np.int8); WA = W * A[:, None]
    for li in range(labels.shape[0]):
        lab = np.asarray(labels[li]).astype(int)
        for c in range(64):
            w = WA[:, c]; m = (lab != 255) & (w > 0)
            if not m.any(): continue
            counts = np.bincount(lab[m], weights=w[m], minlength=8); out[li, c] = int(counts.argmax())
    return out


def build_shard(stem, root, cache_dir, W, A, archive, CP, log=print):
    root = Path(root); cache_dir = Path(cache_dir); cache_dir.mkdir(parents=True, exist_ok=True); out = cache_dir / f'{stem}.tokens.npz'
    ver = json.loads((root / 'verify_complete.json').read_text()); vsha = sha_file(root / 'verify_complete.json')
    if not ver.get('complete'): raise ValueError('generation is not verified')
    if out.exists():
        z = np.load(out, allow_pickle=True)
        if str(z['verification_sha256']) == vsha and str(z['version']) == VERSION: return 'done'
    with np.load(root / 'store' / f'{stem}.npz') as zf: z = {k: zf[k] for k in zf.files}      # materialise once: lazy npz access inside the per-row loop is O(rows) per row (2026-09-30, third occurrence)
    sc = pd.read_parquet(root / 'store' / f'{stem}.sidecar.parquet'); scenes = pd.read_parquet(root / 'graphs' / f'{stem}.scenes.parquet').set_index('global_index')
    side = CP.stream_sidecar_rows(stem, sc.row_index_in_file.tolist())
    if side is None: raise ValueError(f'no patch-stream sidecar for {stem}')
    ok = (sc.status == 'ok').to_numpy(); n = int(ok.sum()); rows = np.flatnonzero(ok)
    atoms_id = np.full((n, 64, TOPK_ATOMS), -1, np.int32); atoms_act = np.zeros((n, 64, TOPK_ATOMS), np.float16); atoms_mass_kept = np.zeros((n, 64), np.float16); atoms_count = np.zeros((n, 64), np.int16)
    al_q = np.zeros((n, 64, 1024), np.int8); al_s = np.zeros((n, 64), np.float16); e_cell = np.zeros((n, 64), bool)
    logd = np.full((n, 64), np.nan, np.float32); disp = np.full((n, 64), np.nan, np.float32); vshare = np.zeros((n, 64), np.float32); ncls = np.full((n, 64), 4, np.int8); hz = np.full((n, 64), 3, np.int8); tier = np.full((n, 64), 3, np.int8)
    parts = np.full((n, 4, 64), -1, np.int8); cam = np.zeros((n, 8), np.float32); ident = []
    for k, i in enumerate(rows):
        r = sc.iloc[i]; gi = int(r.global_index); ar = int(r.array_row); camera = json.loads(r.camera_json); scene = scenes.loc[gi]
        cells = archive.cells(gi)
        for c, (ids, acts) in cells.items():
            e_cell[k, c] = True; order = np.argsort(-acts, kind='stable')[:TOPK_ATOMS]
            atoms_id[k, c, :len(order)] = ids[order]; atoms_act[k, c, :len(order)] = acts[order]; atoms_mass_kept[k, c] = float(acts[order].sum() / max(acts.sum(), 1e-9)); atoms_count[k, c] = len(ids)
        al = np.asarray(side['aligned'][i], np.float32); s = np.abs(al).max(1) / 127.0; s = np.where(s > 0, s, 1.0); al_q[k] = np.clip(np.round(al / s[:, None]), -127, 127).astype(np.int8); al_s[k] = s.astype(np.float16)
        up = camera.get('gravity_up'); hrow = camera['cy_crop'] if camera.get('level_by_construction') else None
        ld, dp, vs, nc, h = cell_geometry(z['cell_depth'][ar], z['cell_valid'][ar], z['cell_normals'][ar], z['labels'][ar], W, A, up, hrow)
        logd[k], disp[k], vshare[k], ncls[k], hz[k] = ld, dp, vs, nc, h
        known = bool(z['fov_known'][ar]); dm = np.exp(ld); t = np.asarray(CP.node_tiers(np.where(np.isfinite(dm), dm, np.inf), known)) - 1; tier[k] = np.where(np.isfinite(dm), np.clip(t, 0, 2), 3).astype(np.int8)
        parts[k] = part_of_cells(z['labels'][ar], W, A)
        cam[k] = [float(known), float(camera.get('crop_hfov_deg') or 0.0) / 180.0, GRAVITY.get(camera.get('gravity_source'), 0), PROVIDERS.index(r.source) if r.source in PROVIDERS else -1, FOV_VARIANTS.index(scene.fov_variant) if scene.fov_variant in FOV_VARIANTS else -1, float(hrow is not None), float(hrow or 0) / CROP, float(camera['moge_horizon'].get('pitch_down_deg', 0.0)) / 90.0 if isinstance(camera.get('moge_horizon'), dict) else 0.0]
        ident.append((gi, r.image_uid, int(r.place), r.source, str(scene.capture_date), float(scene.lv95_easting), float(scene.lv95_northing), ar, str(r.sample_key)))
    idf = pd.DataFrame(ident, columns=['global_index', 'image_uid', 'place', 'source', 'capture_date', 'lv95_easting', 'lv95_northing', 'array_row', 'sample_key'])
    tmp = out.with_name(f'{out.name}.{os.getpid()}.tmp.npz')
    np.savez_compressed(tmp, version=np.array(VERSION), verification_sha256=np.array(vsha), stem=np.array(stem), global_index=idf.global_index.to_numpy(np.int64), image_uid=idf.image_uid.to_numpy(dtype=object), place=idf.place.to_numpy(np.int64), source=idf.source.to_numpy(dtype=object), capture_date=idf.capture_date.to_numpy(dtype=object), easting=idf.lv95_easting.to_numpy(np.float64), northing=idf.lv95_northing.to_numpy(np.float64), array_row=idf.array_row.to_numpy(np.int32), sample_key=idf.sample_key.to_numpy(dtype=object),
                        e_cell=e_cell, atoms_id=atoms_id, atoms_act=atoms_act, atoms_mass_kept=atoms_mass_kept, atoms_count=atoms_count, al_q=al_q, al_s=al_s, logd=logd, disp=disp, valid_share=vshare, normal_class=ncls, horizon=hz, tier=tier, parts=parts, camera=cam,
                        pp=z['pp'][rows].astype(np.float16), pp_sd=z['pp_sd'][rows].astype(np.float16), cls_part=z['cls_part'][rows].astype(np.float16), nonE=z['nonE_share'][rows].astype(np.float16), cnt=z['cnt'][rows].astype(np.int16))
    os.replace(tmp, out); return 'ok'


_W = {}
def _build_one(args):
    stem, root, cache_dir = args
    if 'archive' not in _W:
        from scene_graph_pass import AtomArchive
        import corpus_pass as CP
        _W['W'], _W['A'] = cell_overlap(); _W['archive'] = AtomArchive(); _W['CP'] = CP
    try: return stem, build_shard(stem, root, cache_dir, _W['W'], _W['A'], _W['archive'], _W['CP'], lambda m: None)
    except Exception as e: return stem, f'error: {type(e).__name__}: {e}'


def build(root, cache_dir, stems=None, log=print, workers=None):
    """Token caches for every shard of the generation (resumable; one process pool; a lock so that concurrent callers sharing one
    cache directory build it once). Fails if any shard errors."""
    import fcntl
    from multiprocessing import get_context
    root = Path(root); cache_dir = Path(cache_dir); cache_dir.mkdir(parents=True, exist_ok=True)
    stems = stems or sorted(p.name.removesuffix('.receipt.json') for p in (root / 'graphs').glob('*.receipt.json')); t0 = time.time(); done = 0
    vsha = sha_file(root / 'verify_complete.json'); marker = cache_dir / 'tokens_complete.json'
    with open(cache_dir / '.build.lock', 'w') as lf:
        fcntl.flock(lf, fcntl.LOCK_EX)
        if marker.exists():
            rec = json.loads(marker.read_text())
            if rec.get('complete') and rec.get('verification_sha256') == vsha and rec.get('version') == VERSION and rec.get('shards') == len(stems): return rec
        workers = workers or int(os.environ.get('SG_PLACE_TOKEN_WORKERS', '6')); errors = []
        with get_context('fork').Pool(workers) as pool:
            for stem, r in pool.imap_unordered(_build_one, [(s, str(root), str(cache_dir)) for s in stems], chunksize=4):
                done += 1
                if r.startswith('error'): errors.append((stem, r)); log(f'tokens {stem}: {r}')
                if done % 100 == 0 or (r == 'ok' and done < 5): log(f'tokens {done}/{len(stems)} {stem}: {r} {time.time() - t0:.0f}s')
        if errors: raise RuntimeError(f'{len(errors)} shards failed to build tokens; first: {errors[0]}')
        rec = dict(complete=True, version=VERSION, root=str(root), cache_dir=str(cache_dir), shards=len(stems), verification_sha256=vsha, topk_atoms=TOPK_ATOMS, workers=workers, seconds=time.time() - t0, written=time.strftime('%Y-%m-%dT%H:%M:%S'))
        marker.write_text(json.dumps(rec, indent=1)); return rec


def load_cache(cache_dir, city_filter=None):
    """Concatenate the shard caches into one dict of arrays (memory: ~150 KB per image at 64 cells)."""
    fs = sorted(Path(cache_dir).glob('*.tokens.npz')); keys = None; chunks = {}
    want = np.asarray(sorted(city_filter), np.int64) if city_filter is not None else None
    for f in fs:                                                          # filter per shard: memory stays at the population's size, never the generation's
        p = np.load(f, allow_pickle=True)
        if keys is None: keys = [k for k in p.files if k not in ('version', 'verification_sha256', 'stem') and p[k].ndim > 0]   # per-row arrays only; shard-level scalars (dictionary name / sha of the 11 x 11 datasets) are skipped
        gi = p['global_index']; keep = np.isin(gi, want) if want is not None else np.ones(len(gi), bool)
        if not keep.any(): continue
        for k in keys: chunks.setdefault(k, []).append(p[k][keep])
    return {k: np.concatenate(v) for k, v in chunks.items()}


def load_memmap_cache(cache_dir, city_filter=None):
    """A dataset written as one .npy per key (`memmap_manifest.json` lists the keys): the large per-cell arrays (al_q, al_s, atoms_id,
    atoms_act) stay memory-mapped, the rest is loaded; `city_filter` (a set of global_index) selects rows by a boolean index into
    the memmaps (fancy indexing materialises, so the filter is applied only to the small keys and recorded as `row_mask`; callers
    index the memmaps through `rows`). Native 33 x 33 datasets (1,089 tokens per image, 33 GB of int8) need this (arm D)."""
    d = Path(cache_dir); man = json.loads((d / 'memmap_manifest.json').read_text()); big = set(man.get('memmap_keys', ['al_q', 'al_s', 'atoms_id', 'atoms_act'])); out = {}
    for k in man['keys']:
        out[k] = np.load(d / f'{k}.npy', mmap_mode='r' if k in big else None, allow_pickle=(k not in big))
    gi = np.asarray(out['global_index']); keep = np.isin(gi, np.asarray(sorted(city_filter), np.int64)) if city_filter is not None else np.ones(len(gi), bool)
    if not keep.all():
        rows = np.flatnonzero(keep)
        for k in list(out):
            if k not in big: out[k] = out[k][rows]
        out['_memmap_rows'] = rows        # the memmapped keys stay full; build_tensors wraps them with this row map
    return out


class _RowView:
    """Row-mapped view of a memmap: v[idx] -> memmap[rows[idx]] (materialised per access); shape and dtype of the view."""
    def __init__(self, arr, rows): self.arr = arr; self.rows = np.asarray(rows); self.shape = (len(self.rows),) + tuple(arr.shape[1:]); self.dtype = arr.dtype; self.ndim = arr.ndim
    def __getitem__(self, key):
        if isinstance(key, tuple): first, rest = key[0], key[1:]; return self.arr[(self.rows[first],) + rest]
        return self.arr[self.rows[key]]
    def __len__(self): return len(self.rows)
    def astype(self, dt): return self


if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser(); ap.add_argument('--root', required=True); ap.add_argument('--cache', required=True); a = ap.parse_args()
    print(json.dumps(build(a.root, a.cache)))
