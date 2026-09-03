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
import argparse, json, math, os, sys, time
from pathlib import Path
import numpy as np, pandas as pd, torch

ROOT = Path(__file__).resolve().parent
PILOT = ROOT / 'pilot'; OUT = ROOT / 'embed'; OUT.mkdir(exist_ok=True)
TILE = (2559, 1142); BLOCK_X0, BLOCK_Y0 = (TILE[0] - 1) * 1000, (TILE[1] - 1) * 1000
CLASS_NOISE = (7, 18)

class PointBlock:
    """3x3 km block of one swissSURFACE3D cycle, sorted into 20 m cells (numpy only; mirrors pilot/render_pano)."""
    CELL = 20.0
    def __init__(self, cycle, data_dir=PILOT / 'data' / 'surface3d'):
        import laspy
        xs, ys, zs, cl, it = [], [], [], [], []
        self.files = sorted(data_dir.glob(f'swisssurface3d_{cycle}_*'))
        for f in self.files:
            las = laspy.read(f)
            xs.append((np.asarray(las.x) - BLOCK_X0).astype(np.float32)); ys.append((np.asarray(las.y) - BLOCK_Y0).astype(np.float32))
            zs.append(np.asarray(las.z).astype(np.float32)); cl.append(np.asarray(las.classification).astype(np.uint8))
            it.append(np.asarray(las.intensity).astype(np.float32))
        x = np.concatenate(xs); y = np.concatenate(ys); z = np.concatenate(zs); cls = np.concatenate(cl); inten = np.concatenate(it)
        keep = ~np.isin(cls, CLASS_NOISE)
        x, y, z, cls, inten = x[keep], y[keep], z[keep], cls[keep], inten[keep]
        self.nc = int(math.ceil(3000 / self.CELL))
        cx = np.clip((x / self.CELL).astype(np.int32), 0, self.nc - 1); cy = np.clip((y / self.CELL).astype(np.int32), 0, self.nc - 1)
        key = cy.astype(np.int64) * self.nc + cx; order = np.argsort(key, kind='stable')
        self.x, self.y, self.z, self.cls, self.inten = x[order], y[order], z[order], cls[order], inten[order]
        counts = np.bincount(key[order], minlength=self.nc * self.nc)
        self.start = np.concatenate([[0], np.cumsum(counts)]).astype(np.int64); self.n = len(x); self.cycle = cycle
        self.X0, self.Y0 = BLOCK_X0, BLOCK_Y0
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
