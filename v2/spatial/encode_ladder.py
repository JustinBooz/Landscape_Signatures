#!/usr/bin/env python
"""encode_ladder.py — the radius ladder (spec C–E, 2026-09-03): frozen-encoder embedding per scene per level.

Levels R_k = 50·2^k m (k = 0..12, to 204.8 km). Per level the point set comes from scene_cloud (points -> DSM -> DTM ->
GLO-30, voxel ∝ R, ~600k voxels, hard cap 750k) and the encoder's granularity scale is set so its internal grid equals
the level voxel — the same knob the spike swept, now tied to R. Levels with R >= GRID_SHARE_FROM are encoded once per
grid node (node spacing R/8) and each scene takes its nearest node's embedding (node id + distance recorded).
Output: embed/<encoder>_c<cycle>_L<k>_r<R>[_amp][_w..].npz with the spike's fields + level provenance.
Resumable per file; --dry-run builds every input and reports counts/timings without touching the GPU.
"""
import argparse, json, math, sys, time
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parent; OUT = ROOT / 'embed'; PILOT = ROOT / 'pilot' / 'out'
sys.path.insert(0, str(ROOT))
from scene_cloud import LEVELS, Rasters, scene_cloud, level_voxel, source_for, BUDGET
# Adopted 2026-09-03: every level above L0 is grid-shared. Node spacing per level (m); L0 (50 m) stays per scene; levels >= 5 use R/8.
SHARE_SPACING = {1: 25.0, 2: 50.0, 3: 100.0, 4: 200.0}
def node_spacing(k, R):
    return None if k == 0 else SHARE_SPACING.get(k, R / 8)

def node_grid(xs, ys, spacing):
    """square grid of node centres covering the scenes' bbox (+ half spacing margin)."""
    x0, x1 = xs.min() - spacing / 2, xs.max() + spacing / 2; y0, y1 = ys.min() - spacing / 2, ys.max() + spacing / 2
    gx = np.arange(x0 + spacing / 2, x1, spacing); gy = np.arange(y0 + spacing / 2, y1, spacing)
    nx, ny = np.meshgrid(gx, gy, indexing='xy'); return np.stack([nx.ravel(), ny.ravel()], 1)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--encoder', default='utonia', choices=['utonia', 'sonata', 'concerto']); ap.add_argument('--variant', default=None)
    ap.add_argument('--cycle', type=int, default=2024); ap.add_argument('--levels', default='0,1,2,3,4,5,6,7,8,9,10,11,12,13')
    ap.add_argument('--limit', type=int, default=0); ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--amp', dest='amp', action='store_true', default=True, help='bf16 autocast (default ON, adopted 2026-09-03)')
    ap.add_argument('--no-amp', dest='amp', action='store_false', help='fp32 reference forward')
    ap.add_argument('--budget', type=int, default=BUDGET, help='voxels per full disc (default 300k, adopted 2026-09-03)')
    ap.add_argument('--worker', type=int, default=0); ap.add_argument('--nworkers', type=int, default=1)
    ap.add_argument('--dry-run', action='store_true', help='build inputs only (CPU): counts, voxel, source mix, timings')
    ap.add_argument('--tag', default=''); ap.add_argument('--tile', default='2559-1142')
    ap.add_argument('--nodes', default=None, help='CSV with x,y (LV95): encode these node centres instead of a tile (far levels >= 5 only; national rasters); output name uses _national')
    args = ap.parse_args()
    tile = tuple(int(v) for v in args.tile.split('-')); sfx = '' if tile == (2559, 1142) else '_' + args.tile
    levels = [int(k) for k in args.levels.split(',')]
    if args.nodes:
        assert min(levels) >= 5, '--nodes is for the far levels (raster-only, no PointBlock)'
        NODES = pd.read_csv(args.nodes); sfx = '_' + (Path(args.nodes).stem.split('_')[0]); sc = pd.DataFrame(dict(scene_id=np.arange(len(NODES)), x=NODES.x.to_numpy(float), y=NODES.y.to_numpy(float)))
    else:
        NODES = None; sc = pd.read_parquet(PILOT / f'scenes{sfx}.parquet')
    rng = np.random.default_rng(args.seed); order = rng.permutation(len(sc))
    if args.limit: order = order[:args.limit]
    tag = args.tag + ('_amp' if args.amp else '') + (f'_w{args.worker}of{args.nworkers}' if args.nworkers > 1 else '')
    from encode_scenes import PointBlock
    blk = PointBlock(args.cycle, tile=tile) if any(source_for(level_voxel(LEVELS[k], budget=args.budget), LEVELS[k]) == 'points' for k in levels) else None
    ras = Rasters(tile)
    model = make_tf = base_grid = None
    if not args.dry_run:
        import torch
        from encode_scenes import load_encoder, encode_one
        model, make_tf, base_grid, has_flash = load_encoder(args.encoder, 'cuda', args.variant)
        print(f'{args.encoder}: flash={has_flash}', flush=True)
    else:
        base_grid = 0.01 if args.encoder == 'utonia' else 0.02
    for k in levels:
        R = float(LEVELS[k]); fout = OUT / f'{args.encoder}{sfx}_c{args.cycle}_L{k}_r{int(R)}{tag}.npz'
        if fout.exists() and not args.dry_run: print('have', fout.name); continue
        spacing = node_spacing(k, R); shared = spacing is not None
        xs, ys = sc.x.to_numpy()[order], sc.y.to_numpy()[order]
        if NODES is not None:
            targets = np.stack([sc.x.to_numpy(), sc.y.to_numpy()], 1)
            if args.nworkers > 1: targets = targets[args.worker::args.nworkers]
        elif shared:
            nodes = node_grid(sc.x.to_numpy(), sc.y.to_numpy(), spacing)
            # keep only nodes that actually serve a scene (a road-following corpus leaves most cells of a square grid empty)
            sx, sy = sc.x.to_numpy(), sc.y.to_numpy()
            occ = np.unique(np.floor((sx - nodes[:, 0].min() + spacing / 2) / spacing).astype(np.int64) * 1_000_003 + np.floor((sy - nodes[:, 1].min() + spacing / 2) / spacing).astype(np.int64))
            nk = np.floor((nodes[:, 0] - nodes[:, 0].min() + spacing / 2) / spacing).astype(np.int64) * 1_000_003 + np.floor((nodes[:, 1] - nodes[:, 1].min() + spacing / 2) / spacing).astype(np.int64)
            nodes = nodes[np.isin(nk, occ)]
            if args.limit: nodes = nodes[:max(args.limit, 1)] if len(nodes) > args.limit and spacing < 400 else nodes
            if args.nworkers > 1: nodes = nodes[args.worker::args.nworkers]
            targets = nodes
        else:
            sel = order if args.nworkers == 1 else order[args.worker::args.nworkers]
            targets = np.stack([sc.x.to_numpy()[sel], sc.y.to_numpy()[sel]], 1); tsid = sc.scene_id.to_numpy()[sel]
        recs = []; t_lvl = time.time(); t_enc = []; t_cloud = []
        for j, (tx, ty) in enumerate(targets):
            t0 = time.time(); c = scene_cloud(float(tx), float(ty), R, blk, ras, budget=args.budget); m = c['meta']; t_cloud.append(time.time() - t0)
            rec = dict(x=float(tx), y=float(ty), n_in=m['n_points'], n_vox_est=m['n_vox_est'], voxel=m['voxel'], source=m['source'], src_mix=m['src_mix'], t_cloud=t_cloud[-1])
            if not args.dry_run:
                scale = base_grid / m['voxel']; tf = make_tf(scale); t1 = time.time()
                try:
                    r = encode_one(model, tf, c['coord'], 'cuda', amp=args.amp)
                except torch.cuda.OutOfMemoryError:
                    torch.cuda.empty_cache(); print(f'OOM level {k} target {j} n={m["n_points"]}', flush=True); continue
                torch.cuda.synchronize(); t_enc.append(time.time() - t1)
                rec.update(levels=r['levels'], upcast=r['upcast'], n_vox=r['n_vox'], t_enc=t_enc[-1])
            if not shared: rec['scene_id'] = int(tsid[j])
            recs.append(rec)
            if j % 100 == 0 or (shared and (j % 10 == 0 or j == len(targets) - 1)):
                print(f'  L{k} R={int(R)} {j+1}/{len(targets)} {"node" if shared else "scene"} n_in {m["n_points"]} vox~{m["n_vox_est"]} voxel {m["voxel"]:.2f} {m["source"]}'
                      + (f' enc {t_enc[-1]:.2f}s' if t_enc else '') + f' elapsed {(time.time()-t_lvl)/60:.1f}min', flush=True)
        if args.dry_run:
            print(f'DRY L{k} R={int(R)}: {len(recs)} {"nodes" if shared else "scenes"}, voxel {np.median([r["voxel"] for r in recs]):.2f}, vox~ median {int(np.median([r["n_vox_est"] for r in recs]))} max {max(r["n_vox_est"] for r in recs)}, '
                  f'n_in median {int(np.median([r["n_in"] for r in recs]))} max {max(r["n_in"] for r in recs)}, cloud {np.median(t_cloud):.2f}s', flush=True)
            continue
        if not recs: print(f'nothing encoded at level {k}'); continue
        nl = len(recs[0]['levels'])
        srcmix = np.array([[r['src_mix'].get(nm, 0) for nm in ('points', 'dsm05', 'alti2', 'glo30', 'dsm2')] for r in recs])
        out = dict(level=k, R=R, shared=shared, src_mix=srcmix, fill_frac=srcmix.sum(1) / float(args.budget), x=np.array([r['x'] for r in recs]), y=np.array([r['y'] for r in recs]),
                   n_in=np.array([r['n_in'] for r in recs]), n_vox=np.array([r['n_vox'] for r in recs]), voxel=np.array([r['voxel'] for r in recs]),
                   upcast=np.stack([r['upcast'] for r in recs]), **{f'level{l}': np.stack([r['levels'][l] for r in recs]) for l in range(nl)})
        if NODES is not None:
            out.update(scene_id=sc.scene_id.to_numpy()[args.worker::args.nworkers] if args.nworkers > 1 else sc.scene_id.to_numpy(), node_of_scene=np.arange(len(recs)))
        elif shared:
            # assign every scene to its nearest node
            nx = out['x']; ny = out['y']; sx = sc.x.to_numpy(); sy = sc.y.to_numpy()
            d2 = (sx[:, None] - nx[None]) ** 2 + (sy[:, None] - ny[None]) ** 2; nn = d2.argmin(1)
            out.update(scene_id=sc.scene_id.to_numpy(), node_of_scene=nn, node_dist=np.sqrt(d2[np.arange(len(sx)), nn]))
        else:
            out['scene_id'] = np.array([r['scene_id'] for r in recs])
        out['meta'] = json.dumps(dict(encoder=args.encoder, tile=args.tile, glo_source=ras.glo_source, variant=args.variant, cycle=args.cycle, cycle_actual=(blk.cycle_actual if blk is not None else None), years_used=(blk.years_used if blk is not None else None), level=k, R=R, shared=shared, node_spacing=spacing, budget=args.budget,
                                      voxel_median=float(np.median(out['voxel'])), source=recs[0]['source'], amp=args.amp, gpu=torch.cuda.get_device_name(0),
                                      enc_s_median=float(np.median(t_enc)), cloud_s_median=float(np.median(t_cloud)), max_mem_gb=torch.cuda.max_memory_allocated() / 1e9,
                                      level_dims=[int(v.shape[0]) for v in recs[0]['levels']], n_targets=len(recs), built=time.strftime('%Y-%m-%d %H:%M:%S')))
        np.savez_compressed(fout, **out)
        print(f'wrote {fout.name}: {len(recs)} {"nodes" if shared else "scenes"}, voxel {np.median(out["voxel"]):.2f} m, enc {np.median(t_enc):.2f}s, {(time.time()-t_lvl)/60:.1f} min', flush=True)

if __name__ == '__main__':
    main()
