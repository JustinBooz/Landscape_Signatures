#!/usr/bin/env python
"""encode_scenes.py — the spatial leg: frozen 3-D foundation encoder → one embedding per scene.

Design contract: SPATIAL_ANALYSIS_DESIGN_DRAFT.md §2A. Place-based input (all returns within a horizontal
radius R of the scene position, densest available source, noise removed), no heading, no view window.
Encoders: utonia (primary), sonata (same-family control), concerto (image-aligned probe) — all frozen.
Granularity: coordinates are multiplied by `scale` before the encoder's fixed 0.01 voxel (Utonia) / 0.02 (Sonata,
Concerto), so the effective voxel is grid/scale metres; `scale` is stage-0 measurand #1.
Pooling: mean over every hierarchy level (5 vectors) + the demo-style upcast finest-level mean; all persisted.
Runs in the `spatial3d` conda env on the GPU given by CUDA_VISIBLE_DEVICES. Resumable per output file.
"""
import argparse, json, math, os, re, sys, time
from pathlib import Path
import numpy as np, pandas as pd, torch

ROOT = Path(__file__).resolve().parent
PILOT = ROOT / 'pilot'; OUT = ROOT / 'embed'; OUT.mkdir(exist_ok=True)
TILE = (2559, 1142); BLOCK_X0, BLOCK_Y0 = (TILE[0] - 1) * 1000, (TILE[1] - 1) * 1000
CLASS_NOISE = (7, 18)
NG = 10
CLASS_GROUPS = {2: 0, 3: 1, 6: 2, 9: 3, 17: 4, 14: 5, 15: 5, 26: 6, 27: 7, 1: 8}   # swissSURFACE3D gen-1/gen-2; 9 = other
CLASS_NAMES = ['ground', 'vegetation', 'building_roof', 'water', 'bridge', 'wire_tower', 'facade', 'ext27', 'unclassified', 'other']
# Cross-schema rule (2026-09-04, agreed with the Euler lane): codes map BY MEANING into the same 10 groups. Noise codes are
# REMOVED first. Any code not in a source's map -> group 9 'other': pooled in the scene pools (all returns), never in a named
# class pool. A named group a schema lacks (e.g. façade) is simply absent for that source; provenance carries the schema.
SOURCE_CLASS_MAPS = {
    'swisssurface3d': CLASS_GROUPS,
    'ne_lidar2022': {1: 8, 2: 0, 3: 1, 4: 1, 5: 1, 6: 2, 9: 3, 17: 4, 31: 9},          # 31 = custom SITN code; semantics pending the SITN legend
    'ag_lidar2024':  {1: 8, 2: 0, 3: 1, 6: 2, 9: 3, 17: 4, 64: 5},                     # 64 = lines/masts (AGIS)
    'ge_lidar2025':  {1: 8, 2: 0, 3: 1, 4: 1, 5: 1, 6: 2, 9: 3, 17: 4},                # TerraScan legend: extend once read from SITG
}
SOURCE_NOISE_CODES = {'swisssurface3d': (7, 18), 'ne_lidar2022': (7, 18), 'ag_lidar2024': (7,), 'ge_lidar2025': (7, 18)}
def class_groups_for(source_id):
    return SOURCE_CLASS_MAPS.get(source_id, CLASS_GROUPS), SOURCE_NOISE_CODES.get(source_id, CLASS_NOISE)

class PointBlock:
    """3x3 km block of one swissSURFACE3D cycle, sorted into 20 m cells (numpy only; mirrors pilot/render_pano)."""
    CELL = 20.0
    def __init__(self, cycle, data_dir=None, tile=(2559, 1142), source_id='swisssurface3d'):
        import laspy
        self.source_id = source_id; class_map, noise = class_groups_for(source_id)
        self.tile = tuple(tile); self.X0, self.Y0 = (self.tile[0] - 1) * 1000, (self.tile[1] - 1) * 1000
        if data_dir is None:
            data_dir = PILOT / 'data' / 'surface3d' if self.tile == (2559, 1142) else PILOT / 'data' / f'{self.tile[0]}-{self.tile[1]}' / 'surface3d'
        xs, ys, zs, cl, it = [], [], [], [], []
        allf = sorted(Path(data_dir).glob('*.laz')) + sorted(Path(data_dir).glob('*.las'))
        assert allf, f'no point-cloud files in {data_dir}'
        # provenance sidecar (asset layout): {"source_id":..., "years": {"<file name>": year}} — lets non-swisstopo names (AG "2643_1235.laz") carry a year
        prov = {}
        pj = Path(data_dir) / 'provenance.json'
        if pj.exists():
            try: prov = json.load(open(pj))
            except Exception: prov = {}
        if prov.get('source_id') and source_id == 'swisssurface3d':
            source_id = prov['source_id']; self.source_id = source_id; class_map, noise = class_groups_for(source_id)
        def fkey(f):
            m = re.match(r'swisssurface3d_(\d{4})_(\d{4}-\d{4})', f.name)
            if m: return int(m.group(1)), m.group(2)
            m = re.match(r'(?:.*_)?(\d{4})_(\d{4})\.la[sz]$', f.name)                     # AGIS-style <E>_<N>.laz
            yr = int(prov.get('years', {}).get(f.name, prov.get('year', 0)) or 0)
            return yr, (f'{m.group(1)}-{m.group(2)}' if m else f.stem)
        keys = {f: fkey(f) for f in allf}; years = sorted({k[0] for k in keys.values()})
        n_tiles = len({k[1] for k in keys.values()})
        if cycle not in ('latest', None) and int(cycle) in years and sum(k[0] == int(cycle) for k in keys.values()) >= 0.8 * n_tiles:
            self.files = [f for f in allf if keys[f][0] == int(cycle)]; self.cycle_actual = int(cycle); self.years_used = [int(cycle)]
        else:
            # per 1-km tile, the LATEST survey available (a site may mix survey years; Zermatt = 8 tiles 2021 + 1 tile 2022)
            best = {}
            for f in allf:
                yr, tid = keys[f]
                if tid not in best or yr > keys[best[tid]][0]: best[tid] = f
            self.files = sorted(best.values()); self.years_used = sorted({keys[f][0] for f in self.files}); self.cycle_actual = max(self.years_used)
            if cycle not in ('latest', None):
                print(f'PointBlock: cycle {cycle} not (fully) present in {Path(data_dir).name} (years {years}) -> per-tile latest, years used {self.years_used}', flush=True)
        for f in self.files:
            las = laspy.read(f)
            xs.append((np.asarray(las.x) - self.X0).astype(np.float32)); ys.append((np.asarray(las.y) - self.Y0).astype(np.float32))
            zs.append(np.asarray(las.z).astype(np.float32)); cl.append(np.asarray(las.classification).astype(np.uint8))
            it.append(np.asarray(las.intensity).astype(np.float32))
        x = np.concatenate(xs); y = np.concatenate(ys); z = np.concatenate(zs); cls = np.concatenate(cl); inten = np.concatenate(it)
        keep = ~np.isin(cls, noise)
        x, y, z, cls, inten = x[keep], y[keep], z[keep], cls[keep], inten[keep]
        grp = np.full(len(cls), NG - 1, np.uint8)                         # default group 9 'other'
        for c, g in class_map.items():
            grp[cls == c] = g
        self.class_histogram = {int(c): int(n) for c, n in zip(*np.unique(cls, return_counts=True))}
        self.nc = int(math.ceil(3000 / self.CELL))
        cx = np.clip((x / self.CELL).astype(np.int32), 0, self.nc - 1); cy = np.clip((y / self.CELL).astype(np.int32), 0, self.nc - 1)
        key = cy.astype(np.int64) * self.nc + cx; order = np.argsort(key, kind='stable')
        self.x, self.y, self.z, self.cls, self.inten, self.grp = x[order], y[order], z[order], cls[order], inten[order], grp[order]
        counts = np.bincount(key[order], minlength=self.nc * self.nc)
        self.start = np.concatenate([[0], np.cumsum(counts)]).astype(np.int64); self.n = len(x); self.cycle = cycle
    @classmethod
    def from_asset(cls, asset_root, tile, cycle='latest'):
        """Load the 3x3 neighbourhood of `tile` from the NATIONAL SCENE ASSET layout agreed with the Euler lane (2026-09-04):
        <asset_root>/<tx>-<ty>/*.laz (swisstopo names; cantonal sources with their registry prefix) + optional provenance.json.
        Same cell index and the same per-tile-latest-survey rule as the pilot loader."""
        import tempfile, shutil
        root = Path(asset_root); tx, ty = tile
        tmp = Path(tempfile.mkdtemp(prefix='asset_block_'))
        try:
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    d = root / f'{tx + dx}-{ty + dy}'
                    if d.is_dir():
                        for f in d.glob('*.laz'):
                            (tmp / f.name).symlink_to(f.resolve())
            # merge the nine tiles' sidecars: per-file years from every neighbour, source_id from the central tile
            merged = {'years': {}}
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    pj = root / f'{tx + dx}-{ty + dy}' / 'provenance.json'
                    if not pj.exists(): continue
                    try: pv = json.load(open(pj))
                    except Exception: continue
                    merged['years'].update(pv.get('years', {}))
                    if pv.get('year') and not pv.get('years'):
                        for f in (root / f'{tx + dx}-{ty + dy}').glob('*.laz'): merged['years'].setdefault(f.name, pv['year'])
                    if (dx, dy) == (0, 0) and pv.get('source_id'): merged['source_id'] = pv['source_id']
            if merged['years'] or merged.get('source_id'): json.dump(merged, open(tmp / 'provenance.json', 'w'))
            blk = cls(cycle, data_dir=tmp, tile=tile); blk.asset_root = str(root)
            prov = [root / f'{tx + dx}-{ty + dy}' / 'provenance.json' for dx in (-1, 0, 1) for dy in (-1, 0, 1)]
            blk.asset_provenance = [json.load(open(p)) for p in prov if p.exists()]
            return blk
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def gather(self, vx, vy, r):
        cx0 = max(0, int((vx - r) / self.CELL)); cx1 = min(self.nc - 1, int((vx + r) / self.CELL))
        cy0 = max(0, int((vy - r) / self.CELL)); cy1 = min(self.nc - 1, int((vy + r) / self.CELL))
        parts = [np.arange(self.start[cy * self.nc + cx0], self.start[cy * self.nc + cx1 + 1]) for cy in range(cy0, cy1 + 1)]
        idx = np.concatenate(parts) if parts else np.zeros(0, np.int64)
        d2 = (self.x[idx] - vx) ** 2 + (self.y[idx] - vy) ** 2
        return idx[d2 <= r * r]

def load_encoder(name, device, variant=None):
    """returns (model, make_transform(scale), n_levels). flash-attn used if importable, else the patch-size fallback."""
    try:
        import flash_attn; has_flash = True
    except ImportError:
        has_flash = False
    cc = None if has_flash else dict(enc_patch_size=[1024] * 5, enable_flash=False)
    if name == 'utonia':
        import utonia as pkg
        model = pkg.load('utonia', repo_id='Pointcept/Utonia', custom_config=cc)
        base_grid = 0.01
        def make_tf(scale): return pkg.transform.default(scale=scale, apply_z_positive=True, normalize_coord=False)
    elif name == 'sonata':
        import sonata as pkg
        model = pkg.load('sonata', repo_id='facebook/sonata', custom_config=cc)
        base_grid = 0.02
        def make_tf(scale):
            return pkg.transform.Compose([
                dict(type='RandomScale', scale=[scale, scale]), dict(type='CenterShift', apply_z=True),
                dict(type='GridSample', grid_size=base_grid, hash_type='fnv', mode='train', return_grid_coord=True, return_inverse=True),
                dict(type='NormalizeColor'), dict(type='ToTensor'),
                dict(type='Collect', keys=('coord', 'grid_coord', 'color', 'inverse'), feat_keys=('coord', 'color', 'normal'))])
    elif name == 'concerto':
        import concerto as pkg
        model = pkg.load(variant or 'concerto_large', repo_id='Pointcept/Concerto', custom_config=cc)
        base_grid = 0.02
        def make_tf(scale):
            return pkg.transform.Compose([
                dict(type='RandomScale', scale=[scale, scale]), dict(type='CenterShift', apply_z=True),
                dict(type='GridSample', grid_size=base_grid, hash_type='fnv', mode='train', return_grid_coord=True, return_inverse=True),
                dict(type='NormalizeColor'), dict(type='ToTensor'),
                dict(type='Collect', keys=('coord', 'grid_coord', 'color', 'inverse'), feat_keys=('coord', 'color', 'normal'))])
    else:
        raise ValueError(name)
    model = model.to(device).eval()
    return model, make_tf, base_grid, has_flash

@torch.inference_mode()
def encode_one(model, transform, coord, device, amp=False):
    """coord (N,3) float32 metres, centred on the scene. Returns dict of pooled vectors + counts."""
    pt = dict(coord=coord.astype(np.float32), color=np.zeros_like(coord, dtype=np.float32), normal=np.zeros_like(coord, dtype=np.float32))
    pt = transform(pt)
    n_vox = int(pt['coord'].shape[0])
    for k in pt.keys():
        if isinstance(pt[k], torch.Tensor): pt[k] = pt[k].to(device, non_blocking=True)
    with torch.autocast('cuda', dtype=torch.bfloat16, enabled=amp):
        point = model(pt)
    # walk the hierarchy from coarsest to finest, mean-pooling each level; also build the demo-style upcast feature
    levels = []; cur = point
    while True:
        levels.append(cur.feat.float().mean(0).cpu().numpy())
        if 'pooling_parent' not in cur.keys(): break
        cur = cur['pooling_parent']
    levels = levels[::-1]                       # finest → coarsest
    # upcast (demo convention): concat the three coarsest levels, propagate to the finest
    p = point
    for _ in range(2):
        parent = p.pop('pooling_parent'); inv = p.pop('pooling_inverse'); parent.feat = torch.cat([parent.feat, p.feat[inv]], -1); p = parent
    while 'pooling_parent' in p.keys():
        parent = p.pop('pooling_parent'); inv = p.pop('pooling_inverse'); parent.feat = p.feat[inv]; p = parent
    upcast = p.feat.float().mean(0).cpu().numpy()
    return dict(levels=levels, upcast=upcast, n_vox=n_vox)

def merge_shards(pattern):
    """merge embed/<run>_w<k>of<n>.npz shards into embed/<run>.npz (call after all workers finished)."""
    import glob, re
    files = sorted(glob.glob(str(OUT / f'{pattern}_w*of*.npz')))
    if not files: return None
    parts = [dict(np.load(f)) for f in files]; keys = [k for k in parts[0] if k != 'meta']
    merged = {k: np.concatenate([p[k] for p in parts]) for k in keys}
    m = json.loads(str(parts[0]['meta'])); m['n_scenes'] = int(len(merged['scene_id'])); m['shards'] = [Path(f).name for f in files]
    out = OUT / f'{pattern}.npz'; np.savez_compressed(out, meta=json.dumps(m), **merged); return out

@torch.inference_mode()
def encode_dense(model, transform, coord, device, amp=False, grp=None):
    """Per-VOXEL features (finest level, upcast demo convention) with voxel centroids in the input frame (metres, relative to
    the window centre) and, if `grp` (per input point) is given, a majority class group per voxel (-1 if unknown)."""
    n_in = len(coord)
    pt = dict(coord=coord.astype(np.float32), color=np.zeros_like(coord, dtype=np.float32), normal=np.zeros_like(coord, dtype=np.float32))
    pt = transform(pt); inv = pt['inverse'].cpu().numpy() if isinstance(pt['inverse'], torch.Tensor) else np.asarray(pt['inverse'])
    n_vox = int(pt['coord'].shape[0])
    for k in pt.keys():
        if isinstance(pt[k], torch.Tensor): pt[k] = pt[k].to(device, non_blocking=True)
    with torch.autocast('cuda', dtype=torch.bfloat16, enabled=amp):
        point = model(pt)
    p = point
    for _ in range(2):
        parent = p.pop('pooling_parent'); i2 = p.pop('pooling_inverse'); parent.feat = torch.cat([parent.feat, p.feat[i2]], -1); p = parent
    while 'pooling_parent' in p.keys():
        parent = p.pop('pooling_parent'); i2 = p.pop('pooling_inverse'); parent.feat = p.feat[i2]; p = parent
    feat = p.feat.float().cpu().numpy()                                   # (n_vox, D)
    cnt = np.bincount(inv, minlength=n_vox).astype(np.float32); cnt[cnt == 0] = 1
    cen = np.stack([np.bincount(inv, weights=coord[:, d], minlength=n_vox) / cnt for d in range(3)], 1).astype(np.float32)
    g = None
    if grp is not None:
        g = np.full(n_vox, -1, np.int64); gg = np.asarray(grp).astype(np.int64)
        # majority group per voxel via a (voxel, group) histogram
        key = inv.astype(np.int64) * 16 + np.clip(gg, 0, 15); h = np.bincount(key, minlength=n_vox * 16).reshape(n_vox, 16); g[h.sum(1) > 0] = h.argmax(1)[h.sum(1) > 0]
    return dict(feat=feat, coord=cen, grp=g, n_in=n_in, n_vox=n_vox)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--encoder', required=True, choices=['utonia', 'sonata', 'concerto'])
    ap.add_argument('--cycle', type=int, default=2024); ap.add_argument('--radius', type=float, default=100.0)
    ap.add_argument('--scales', default='0.05'); ap.add_argument('--limit', type=int, default=0); ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--tag', default=''); ap.add_argument('--variant', default=None, help='checkpoint name, e.g. concerto_large_outdoor')
    ap.add_argument('--amp', action='store_true', help='bf16 autocast forward (~halves activation memory; embedding delta vs fp32 is a measurand)')
    ap.add_argument('--worker', type=int, default=0); ap.add_argument('--nworkers', type=int, default=1, help='shard scenes across processes/GPUs; outputs get _w<k> suffix, merge with merge_shards()')
    args = ap.parse_args()
    device = 'cuda'
    sc = pd.read_parquet(PILOT / 'out' / 'scenes.parquet')
    rng = np.random.default_rng(args.seed); order = rng.permutation(len(sc))
    if args.limit: order = order[:args.limit]
    if args.nworkers > 1: order = order[args.worker::args.nworkers]; args.tag += f'_w{args.worker}of{args.nworkers}'
    if args.amp: args.tag += '_amp'
    t0 = time.time(); blk = PointBlock(args.cycle); print(f'cycle {args.cycle}: {blk.n:,} points loaded in {time.time()-t0:.0f}s', flush=True)
    model, make_tf, base_grid, has_flash = load_encoder(args.encoder, device, args.variant)
    print(f'{args.encoder}: flash={has_flash} params={sum(p.numel() for p in model.parameters())/1e6:.1f}M', flush=True)
    for scale in [float(s) for s in args.scales.split(',')]:
        fout = OUT / f'{args.encoder}_c{args.cycle}_r{int(args.radius)}_s{scale:g}{args.tag}.npz'
        if fout.exists(): print('have', fout.name); continue
        tf = make_tf(scale); recs = []; t_enc = []; t_all = time.time()
        for j, si in enumerate(order):
            row = sc.iloc[si]; vx, vy = float(row.x) - BLOCK_X0, float(row.y) - BLOCK_Y0
            idx = blk.gather(vx, vy, args.radius)
            if len(idx) < 100: recs.append(None); continue
            coord = np.stack([blk.x[idx] - vx, blk.y[idx] - vy, blk.z[idx]], 1)
            t = time.time()
            try:
                r = encode_one(model, tf, coord, device, amp=args.amp)
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache(); print(f'OOM scene {row.scene_id} n={len(idx)}', flush=True); recs.append(None); continue
            torch.cuda.synchronize(); t_enc.append(time.time() - t)
            r['scene_id'] = int(row.scene_id); r['n_in'] = int(len(idx)); recs.append(r)
            if j % 100 == 0:
                print(f'  scale {scale:g} {j+1}/{len(order)} scene {row.scene_id} n_in {len(idx)} n_vox {r["n_vox"]} enc {t_enc[-1]:.2f}s '
                      f'mem {torch.cuda.max_memory_allocated()/1e9:.1f}GB elapsed {(time.time()-t_all)/60:.1f}min', flush=True)
        ok = [r for r in recs if r is not None]
        if not ok: print('nothing encoded'); continue
        nl = len(ok[0]['levels'])
        np.savez_compressed(fout, scene_id=np.array([r['scene_id'] for r in ok]), n_in=np.array([r['n_in'] for r in ok]),
                            n_vox=np.array([r['n_vox'] for r in ok]), upcast=np.stack([r['upcast'] for r in ok]),
                            **{f'level{l}': np.stack([r['levels'][l] for r in ok]) for l in range(nl)},
                            meta=json.dumps(dict(encoder=args.encoder, variant=args.variant, amp=args.amp, gpu=torch.cuda.get_device_name(0), cycle=args.cycle, radius=args.radius, scale=scale, base_grid=base_grid,
                                                 voxel_m=base_grid / scale, flash=has_flash, n_scenes=len(ok), n_failed=len(recs) - len(ok),
                                                 enc_s_median=float(np.median(t_enc)), enc_s_p90=float(np.percentile(t_enc, 90)),
                                                 max_mem_gb=torch.cuda.max_memory_allocated() / 1e9, level_dims=[int(v.shape[0]) for v in ok[0]['levels']],
                                                 upcast_dim=int(ok[0]['upcast'].shape[0]), built=time.strftime('%Y-%m-%d %H:%M:%S'))))
        print(f'wrote {fout.name}: {len(ok)} scenes, voxel {base_grid/scale:.3f} m, median enc {np.median(t_enc):.2f}s, {(time.time()-t_all)/60:.1f} min', flush=True)

if __name__ == '__main__':
    main()
