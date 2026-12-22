#!/usr/bin/env python3
"""Exact recurrence (far-analogue) search for the 500 m multilevel maps (Claude, 2026-10-09; the user handed the New Maps lane
to Claude). Replaces the bounded search of update_multilevel_atlas_20261009.derive, which took the 4096 nearest visual
neighbours of each cell and then discarded those within the radius, leaving a cell unresolved when all 4096 lay inside it
(0-1.9 % of cells at 150 km, up to 12.3 % for the different-dominant-source variant).

Same estimand, same inputs, same output layout: for each 500 m cell, the full-profile Euclidean distance (all 2,112 frozen
axes, equal-capture cell means, observed.npy) to its 1st / 5th / 20th nearest cell among ALL cells at least r away
(r = 20, 50, 100, 150 km; cell centres, cells.parquet), and the same restricted to cells of a different dominant source.
Exact: every cell is a candidate (masked full distance rows on the GPU, bounded query batches, no N x N matrix kept); the
float32 screen keeps the 64 nearest eligible candidates per (radius, variant), whose distances are then recomputed in
float64 and re-sorted. A float64 brute-force check on random query cells is run and recorded.
"""
import json, os, sys, time, hashlib
from pathlib import Path
import numpy as np, pandas as pd

OUT = Path(os.environ.get('MAP_OUTPUT', '/media/jubooz/DISK_4/multilevel_maps_500m_20261009'))
RADII = [20000, 50000, 100000, 150000]; RANKS = [1, 5, 20]; SCREEN = 64
BATCH = int(os.environ.get('RECURRENCE_BATCH', '512')); CHECK_QUERIES = 256


def log(m): print(f'[{time.strftime("%H:%M:%S")}] recurrence_exact: {m}', flush=True)


def main():
    import torch
    torch.backends.cuda.matmul.allow_tf32 = False; torch.set_float32_matmul_precision('highest')
    cells = pd.read_parquet(OUT / 'cells.parquet'); x64 = np.load(OUT / 'observed.npy').astype(np.float64); n, k = x64.shape
    xy = cells[['e', 'n']].to_numpy(np.float64)
    source_cols = [c for c in cells if c.startswith('source_')]; dominant = cells[source_cols].to_numpy().argmax(1)
    mu = x64.mean(0); xc64 = x64 - mu                                     # centring reduces float32 cancellation; distances unchanged
    devices = [0, 1] if torch.cuda.device_count() > 1 else [0]
    state = []
    for d in devices:
        dev = torch.device(f'cuda:{d}')
        X32 = torch.as_tensor(xc64.astype(np.float32), device=dev); N32 = (X32 * X32).sum(1)
        X64 = torch.as_tensor(xc64, device=dev)
        P = torch.as_tensor(xy, device=dev); D = torch.as_tensor(dominant, device=dev)
        state.append(dict(dev=dev, X32=X32, N32=N32, X64=X64, P=P, D=D))
    log(f'{n} cells x {k} axes on {[torch.cuda.get_device_name(s["dev"]) for s in state]}; batch {BATCH}, float32 screen top-{SCREEN}, float64 re-rank')
    R2 = torch.tensor([float(r) ** 2 for r in RADII], dtype=torch.float64)
    dist = np.full((n, len(RADII), len(RANKS)), np.nan, np.float64); analogue = np.full((n, len(RADII), len(RANKS)), -1, np.int32)
    cross = np.full((n, len(RADII), len(RANKS)), np.nan, np.float64)
    rank_idx = [r - 1 for r in RANKS]

    def run(s, ids):
        with torch.inference_mode():
            dev = s['dev']; q = torch.as_tensor(ids, device=dev)
            d2 = (s['N32'][q][:, None] + s['N32'][None, :] - 2 * (s['X32'][q] @ s['X32'].T)).clamp_min_(0)      # (b, n) float32 screen
            sp2 = ((s['P'][q][:, None, :] - s['P'][None, :, :]) ** 2).sum(2)                                       # (b, n) float64 spatial
            other = s['D'][q][:, None] != s['D'][None, :]
            out = []
            for j in range(len(RADII)):
                far = sp2 >= float(RADII[j]) ** 2
                for variant, mask in (('all', far), ('cross', far & other)):
                    m = torch.where(mask, d2, torch.full_like(d2, float('inf')))
                    kk = min(SCREEN, n); val, cand = torch.topk(m, kk, dim=1, largest=False, sorted=True)
                    ok = torch.isfinite(val)                                                                         # eligible candidates
                    diff = s['X64'][cand] - s['X64'][q][:, None, :]                                                  # (b, kk, k) float64
                    exact = (diff * diff).sum(2); exact = torch.where(ok, exact, torch.full_like(exact, float('inf')))
                    ev, order = torch.sort(exact, dim=1); ci = torch.gather(cand, 1, order)
                    out.append((j, variant, ev[:, rank_idx].cpu().numpy(), ci[:, rank_idx].cpu().numpy()))
                    del m, val, cand, diff, exact, ev, order, ci
            del d2, sp2, other
            return out

    from concurrent.futures import ThreadPoolExecutor
    pool = ThreadPoolExecutor(max_workers=len(state)); t0 = time.time()
    starts = list(range(0, n, BATCH))
    for b in range(0, len(starts), len(state)):
        futures = []
        for s, st in zip(state, starts[b:b + len(state)]):
            ids = np.arange(st, min(st + BATCH, n)); futures.append((ids, pool.submit(run, s, ids)))
        for ids, f in futures:
            for j, variant, ev, ci in f.result():
                fin = np.isfinite(ev)
                if variant == 'all':
                    dist[ids, j, :] = np.where(fin, np.sqrt(ev), np.nan); analogue[ids, j, :] = np.where(fin, ci, -1)
                else:
                    cross[ids, j, :] = np.where(fin, np.sqrt(ev), np.nan)
        if (b // len(state)) % 20 == 0: log(f'{min(n, starts[min(b + len(state), len(starts)) - 1] + BATCH)}/{n} cells ({time.time() - t0:.0f} s)')
    log(f'search done in {time.time() - t0:.0f} s')
    # float64 brute-force check on random query cells (CPU, all candidates, no screen)
    rng = np.random.default_rng(20261009); qs = np.sort(rng.choice(n, CHECK_QUERIES, replace=False)); bad = 0; worst = 0.
    for i in qs:
        dd = np.sqrt(((xc64 - xc64[i]) ** 2).sum(1)); sp = np.sqrt(((xy - xy[i]) ** 2).sum(1))
        for j, r in enumerate(RADII):
            for variant, mask in (('all', sp >= r), ('cross', (sp >= r) & (dominant != dominant[i]))):
                srt = np.sort(dd[mask]); ref = np.array([srt[t] if t < len(srt) else np.nan for t in rank_idx])
                got = (dist if variant == 'all' else cross)[i, j]
                both = np.isfinite(ref) & np.isfinite(got)
                if not np.array_equal(np.isfinite(ref), np.isfinite(got)) or (both.any() and np.max(np.abs(ref[both] - got[both]) / np.maximum(ref[both], 1e-12)) > 1e-9):
                    bad += 1
                if both.any(): worst = max(worst, float(np.max(np.abs(ref[both] - got[both]) / np.maximum(ref[both], 1e-12))))
    log(f'float64 brute-force check on {CHECK_QUERIES} cells x {len(RADII)} radii x 2 variants: {bad} mismatches; max relative difference {worst:.2e}')
    if bad: raise SystemExit('exact recurrence failed its brute-force check; outputs not written')
    np.savez(OUT / 'recurrence_exact.npz', distance=dist.astype(np.float32), analogue=analogue, cross_dominant_source_distance=cross.astype(np.float32),
             radii=RADII, neighbor_ranks=RANKS)
    rec = dict(method='exact masked full search: every cell at least r away is a candidate; float32 screen (centred profiles) keeps the '
                      f'{SCREEN} nearest eligible per radius and variant; float64 re-rank; ranks {RANKS}; radii {RADII}',
               replaces='bounded 4096-neighbour search (update_multilevel_atlas_20261009.derive); preserved as recurrence_bounded4096.npz',
               cells=int(n), axes=int(k), seconds=time.time() - t0, devices=[str(s['dev']) for s in state],
               brute_force_check=dict(queries=CHECK_QUERIES, mismatches=bad, max_relative_difference=worst),
               unresolved=dict(all=[[int(np.isnan(dist[:, j, t]).sum()) for t in range(3)] for j in range(4)],
                               cross=[[int(np.isnan(cross[:, j, t]).sum()) for t in range(3)] for j in range(4)]),
               code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), finished=time.strftime('%Y-%m-%d %H:%M:%S'))
    (OUT / 'RECURRENCE_EXACT.json').write_text(json.dumps(rec, indent=1)); log(f'written; unresolved all={rec["unresolved"]["all"]} cross={rec["unresolved"]["cross"]}')


if __name__ == '__main__':
    main()
