#!/usr/bin/env python
"""encode_windows.py — the spatial FIELD (adopted 2026-09-03): features computed once per window, read once per consumer.

One frozen forward per WINDOW (a disc of radius R at the level's voxel, ~budget voxels). From its per-voxel features:
  * FIELD cells — a grid of spacing `grid` over the window's inner region; each cell = mean of voxel features within
    `grid` of the cell centre (+ n_voxels, source/class mix). This is the primary artefact: a queryable feature field
    (SLFM third-tower target; element pools read from it later).
  * SCENE reads — every scene assigned to this window (nearest window centre; stride R/√2 keeps any support <= R/2 fully
    inside) gets mean-pooled features within each radius in `pool_radii`, with the clipped fraction recorded.
  * CLASS reads — per scene, mean features of voxels of one LiDAR class group within `class_radius`
    (ground / vegetation / building-roof / facade) — the element-family form embeddings for the Atlas.
Windows exist only where scenes exist. Provenance per window: tile, cycle/years, source, voxel, budget, encoder, amp, GPU.
Output: field/<encoder>_<tile>_c<cycle>_W<k>_r<R>.npz (resumable per file). --dry-run tiles the windows and reports counts.
"""
import argparse, json, math, sys, time
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parent; OUT = ROOT / 'field'; OUT.mkdir(exist_ok=True); PILOT = ROOT / 'pilot' / 'out'
sys.path.insert(0, str(ROOT))
from scene_cloud import LEVELS, Rasters, scene_cloud, level_voxel, source_for, BUDGET
CLASS_GROUPS = {'ground': (0,), 'vegetation': (1,), 'building_roof': (2,), 'facade': (6,)}     # groups from encode_scenes.CLASS_GROUPS

def window_centres(xs, ys, R, stride_div=math.sqrt(2)):
    """centres on a square grid of stride R/stride_div (default R/√2: any point <= R/2 from its nearest centre), only
    where scenes exist. stride_div=2 is quality lever B (denser overlap; 2026-09-05 ruling 1, seven-site re-test)."""
    stride = R / stride_div
    x0, y0 = xs.min() - stride, ys.min() - stride
    cx = np.floor((xs - x0) / stride).astype(np.int64); cy = np.floor((ys - y0) / stride).astype(np.int64)
    cells = np.unique(cx * 1_000_003 + cy)
    gx = (cells // 1_000_003) * stride + x0 + stride / 2; gy = (cells % 1_000_003) * stride + y0 + stride / 2
    return np.stack([gx, gy], 1), stride

def assign(xs, ys, centres):
    from scipy.spatial import cKDTree
    d, i = cKDTree(centres).query(np.stack([xs, ys], 1)); return i, d

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--encoder', default='utonia', choices=['utonia', 'sonata', 'concerto']); ap.add_argument('--variant', default=None)
    ap.add_argument('--tile', default='2559-1142'); ap.add_argument('--cycle', type=int, default=2024)
    ap.add_argument('--level', type=int, default=1, help='window level k: R = LEVELS[k] (default 1 = 100 m)')
    ap.add_argument('--budget', type=int, default=BUDGET); ap.add_argument('--grid', type=float, default=25.0, help='field cell spacing (m)')
    ap.add_argument('--pool-radii', default='25,50,100'); ap.add_argument('--class-radius', type=float, default=50.0)
    ap.add_argument('--amp', dest='amp', action='store_true', default=True); ap.add_argument('--no-amp', dest='amp', action='store_false')
    ap.add_argument('--limit', type=int, default=0, help='max windows (dry-run / smoke)'); ap.add_argument('--worker', type=int, default=0); ap.add_argument('--nworkers', type=int, default=1)
    ap.add_argument('--dry-run', action='store_true'); ap.add_argument('--tag', default='')
    ap.add_argument('--stride-div', type=float, default=math.sqrt(2), help='window stride = R / stride-div (default √2; lever B = 2)')
    ap.add_argument('--export-centres', action='store_true', help='write field/windows_<tile>_W<k>.csv (window id, x, y, stride, R) for the Euler identity check')
    ap.add_argument('--asset', default=None, help='scene-asset root (<root>/<tx>-<ty>/*.copc.laz); default = the pilot site data')
    args = ap.parse_args()
    tile = tuple(int(v) for v in args.tile.split('-')); sfx = '' if tile == (2559, 1142) else '_' + args.tile
    R = float(LEVELS[args.level]); voxel = level_voxel(R, budget=args.budget); src = source_for(voxel, R)
    pool_radii = [float(r) for r in args.pool_radii.split(',')]
    sc = pd.read_parquet(PILOT / f'scenes{sfx}.parquet'); xs, ys = sc.x.to_numpy(), sc.y.to_numpy()
    centres, stride = window_centres(xs, ys, R, args.stride_div); wid, wd = assign(xs, ys, centres)
    order = np.arange(len(centres))
    if args.nworkers > 1: order = order[args.worker::args.nworkers]
    if args.limit: order = order[:args.limit]
    print(f'level W{args.level} R={R:.0f} voxel {voxel:.2f} m ({src}) | {len(centres)} windows for {len(sc)} scenes (stride {stride:.1f} m; '
          f'scenes/window median {np.median(np.bincount(wid)):.0f}, max offset {wd.max():.1f} m) | pools r={pool_radii}, field grid {args.grid} m', flush=True)
    if args.export_centres:
        pd.DataFrame(dict(window=np.arange(len(centres)), x=centres[:, 0], y=centres[:, 1], stride=stride, R=R, level=args.level, tile=args.tile)).to_csv(OUT / f'windows_{args.tile}_W{args.level}.csv', index=False)
        print('wrote', OUT / f'windows_{args.tile}_W{args.level}.csv')
    fout = OUT / f'{args.encoder}{sfx}_c{args.cycle}_W{args.level}_r{int(R)}{args.tag}{"_amp" if args.amp else ""}{f"_w{args.worker}of{args.nworkers}" if args.nworkers > 1 else ""}.npz'
    if fout.exists() and not args.dry_run: print('have', fout.name); return
    from encode_scenes import PointBlock
    if src == 'points':
        blk = PointBlock.from_asset(args.asset, tile, args.cycle) if args.asset else PointBlock(args.cycle, tile=tile)
    else:
        blk = None
    ras = Rasters(tile)
    if args.dry_run:
        n_in = []; t0 = time.time()
        for j in order[:min(len(order), 30)]:
            c = scene_cloud(float(centres[j, 0]), float(centres[j, 1]), R, blk, ras, budget=args.budget); n_in.append(c['meta']['n_vox_est'])
        print(f'DRY: {len(order)} windows this worker; voxels/window median {int(np.median(n_in))} max {max(n_in)}; cloud {(time.time()-t0)/len(n_in):.2f} s/window'); return
    import torch
    from encode_scenes import load_encoder, encode_dense
    model, make_tf, base_grid, has_flash = load_encoder(args.encoder, 'cuda', args.variant); tf = make_tf(base_grid / voxel)
    cells, sreads, creads, wins = [], [], [], []; t_all = time.time(); t_enc = []
    for n_done, j in enumerate(order):
        cx, cy = float(centres[j, 0]), float(centres[j, 1])
        c = scene_cloud(cx, cy, R, blk, ras, budget=args.budget); m = c['meta']
        if m['n_points'] < 100: continue
        grp = blk.grp[blk.gather(cx - blk.X0, cy - blk.Y0, R)] if src == 'points' else None   # per-input-point class group (points level only)
        t1 = time.time()
        try:
            d = encode_dense(model, tf, c['coord'], 'cuda', amp=args.amp, grp=grp)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache(); print(f'OOM window {j} n={m["n_points"]}', flush=True); continue
        torch.cuda.synchronize(); t_enc.append(time.time() - t1)
        F, P, G = d['feat'], d['coord'], d['grp']                       # (Nv, D) f32, (Nv, 3) m rel. to window centre, (Nv,) group or -1
        # ---- pooling from a 2 m grid accumulator (pool_grid.GridPool): O(cells) per read instead of O(voxels)
        from pool_grid import GridPool
        gp = GridPool(F, P, G, cell=2.0, groups=CLASS_GROUPS if G is not None else None)
        # field cells: inner region (|offset| <= stride/2) so neighbouring windows tile without gaps
        gx = np.arange(-stride / 2, stride / 2 + 1e-6, args.grid); cxs, cys = np.meshgrid(gx, gx, indexing='xy'); cxs = cxs.ravel(); cys = cys.ravel()
        cf, cn = gp.discs(cxs, cys, args.grid)
        for q in np.flatnonzero(cn >= 5):
            gm = np.zeros(10, int)
            if G is not None:
                for nm, codes in CLASS_GROUPS.items():
                    _, k = gp.disc(cxs[q], cys[q], args.grid, nm, min_n=1); gm[codes[0]] = k
            cells.append(dict(x=cx + cxs[q], y=cy + cys[q], feat=cf[q].astype(np.float16), n=int(cn[q]), window=j, grp_mix=gm))
        # scene reads
        sidx = np.flatnonzero(wid == j)
        if len(sidx):
            oxs = xs[sidx] - cx; oys = ys[sidx] - cy; offs = np.hypot(oxs, oys)
            for r in pool_radii:
                sf, sn = gp.discs(oxs, oys, r)
                for q in np.flatnonzero(sn >= 5):
                    clipped = 0.0 if offs[q] + r <= R else float(1.0 - min(1.0, (R - offs[q]) / r) ** 2)   # crude: fraction of the disc beyond the window
                    sreads.append(dict(scene_id=int(sc.scene_id.iat[sidx[q]]), r=r, feat=sf[q].astype(np.float16), n=int(sn[q]), offset=float(offs[q]), clipped=clipped, window=j))
            if G is not None:
                for nm in CLASS_GROUPS:
                    gf, gn = gp.discs(oxs, oys, args.class_radius, nm)
                    for q in np.flatnonzero(gn >= 5):
                        creads.append(dict(scene_id=int(sc.scene_id.iat[sidx[q]]), group=nm, feat=gf[q].astype(np.float16), n=int(gn[q])))
        wins.append(dict(window=j, x=cx, y=cy, n_in=m['n_points'], n_vox=len(F), voxel=m['voxel'], src_mix=m['src_mix'], t_enc=t_enc[-1]))
        if n_done % 20 == 0:
            print(f'  W{args.level} {n_done+1}/{len(order)} window {j} n_in {m["n_points"]} vox {len(F)} enc {t_enc[-1]:.2f}s cells {len(cells)} reads {len(sreads)} elapsed {(time.time()-t_all)/60:.1f}min', flush=True)
    if not wins: print('nothing encoded'); return
    pack = lambda rows, keys: {k: np.array([r[k] for r in rows]) for k in keys}
    np.savez_compressed(fout,
        **{f'cell_{k}': v for k, v in pack(cells, ('x', 'y', 'feat', 'n', 'window', 'grp_mix')).items()},
        **{f'scene_{k}': v for k, v in pack(sreads, ('scene_id', 'r', 'feat', 'n', 'offset', 'clipped', 'window')).items()},
        **({f'class_{k}': v for k, v in pack(creads, ('scene_id', 'group', 'feat', 'n')).items()} if creads else {}),
        **{f'win_{k}': v for k, v in pack(wins, ('window', 'x', 'y', 'n_in', 'n_vox', 'voxel', 't_enc')).items()},
        meta=json.dumps(dict(encoder=args.encoder, variant=args.variant, tile=args.tile, cycle=args.cycle, years_used=(blk.years_used if blk else None), level=args.level, R=R,
                             voxel=voxel, budget=args.budget, source=src, stride=stride, grid=args.grid, pool_radii=pool_radii, class_radius=args.class_radius,
                             amp=args.amp, flash=has_flash, gpu=torch.cuda.get_device_name(0), n_windows=len(wins), n_cells=len(cells), n_scene_reads=len(sreads),
                             n_class_reads=len(creads), enc_s_median=float(np.median(t_enc)), max_mem_gb=torch.cuda.max_memory_allocated() / 1e9, built=time.strftime('%Y-%m-%d %H:%M:%S'))))
    print(f'wrote {fout.name}: {len(wins)} windows, {len(cells)} field cells, {len(sreads)} scene reads, {len(creads)} class reads, enc {np.median(t_enc):.2f}s, {(time.time()-t_all)/60:.1f} min', flush=True)

if __name__ == '__main__':
    main()
