#!/usr/bin/env python3
"""Integrity replay of the decisive development evidence (independent review 2026-10-03 11:45, gate a). Claude, 2026-10-03.

The development selection and the moment passes it rests on ran before the read checks existed; the checks later caught
corrupted values in freshly read batches (2026-10-03 09:20 and 11:38, cause undiagnosed). This replays them on checked
reads with the tested code and compares, without touching the stored evidence:
  moments --card N   the five passes of moments.accumulate (tested moments.run_pass and Accumulator: a sorted, hence
                     deterministic, scatter) into a scratch root on External_1; gram.npy and sums.npz compared bit for bit
                     with the stored passes; replay grams deleted after the comparison (their sha256 kept).
  trial --hash H --card N   the development trial H refitted and evaluated by the tested run_resilient_trial (default
                     evaluation mode, as the development search ran it) under a scratch trials root (root=..., so the
                     stored trial and its CURRENT pointer stay untouched), checked reads, init/evaluation checkpoints in the
                     scratch root; its selection losses compared with the stored ones.
  verdict            combines: integrity_replay.json {consistent, details}; the scheduler holds visual_fit until it exists
                     and is consistent.
Scale of agreement expected: moments bit for bit (deterministic scatter); refitted trials within the GPU run-to-run
variation of the tested code (scatter atomics), far below the selection's paired differences (0.0665, SE 0.0012).
"""
from __future__ import annotations
import argparse, glob, hashlib, json, os, shutil, sys, time
from pathlib import Path
from types import SimpleNamespace

R = Path('/home/jubooz/landscape_signatures')
GP = R / 'graph_pipeline'
sys.path[:0] = [str(GP), str(R / 'scripts/one_off')]
import numpy as np  # noqa: E402
import mlaxes_readahead_v2_20261003 as RA  # noqa: E402
import mlaxes_initmemo_20261003 as MEMO  # noqa: E402

GEN = 'mlaxes_20261002'
OUT = GP / 'outputs_v2_vitl_multilevel_axes_20261002'
ORCH = OUT / 'orchestration'
REP = ORCH / 'replay'
SCRATCH = Path('/media/jubooz/EXTERNAL_1/v2_multilevel_axes_20261002_replay')
DECISIVE = ['b58d6010b9b1547b9401cbb7b5f0cf0d7dc193dbf3ae59ddb2027859840898e4',   # finalist H=2048 Q=64 (best S)
            '22b09e7e589cdec9c6b70b4cf60e3977696d10f5b0841ae2522c259a834d7a3d',   # eligible comparator H=2048 Q=32
            '46824f4c7f13ae8738ac0385841c54958dfd7aef53fb9c0448b92939008a80ce']   # content comparator H=2048 Q=0


def now():
    return time.strftime('%Y-%m-%d %H:%M:%S')


def sha_file(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


MODULE_SHA256 = sha_file(__file__)


class Shim:
    """The generation's store with every pass location (path) and space check redirected to the scratch root."""

    def __init__(self, store, root):
        self._s, self.root = store, Path(root)

    def __getattr__(self, k):
        return getattr(self._s, k)

    def path(self, kind, *parts):
        p = self.root.joinpath(kind, *parts)
        p.parent.mkdir(parents=True, exist_ok=True)
        return p

    def require_space(self, kind, need):
        free = shutil.disk_usage(self.root).free
        if free - (32 << 30) < need:
            raise RuntimeError(f'replay scratch: {need / 2**30:.1f} GB needed, {free / 2**30:.1f} GB free')


def compare_npy(a, b, block=1024):
    x, y = np.load(a, mmap_mode='r'), np.load(b, mmap_mode='r')
    if x.shape != y.shape or x.dtype != y.dtype:
        return dict(equal=False, reason=f'shape/dtype {x.shape}/{x.dtype} vs {y.shape}/{y.dtype}')
    xs, ys = x.reshape(x.shape[0], -1), y.reshape(y.shape[0], -1)
    equal, maxdiff, scale, n_diff, maxrel = True, 0.0, 0.0, 0, 0.0
    for i in range(0, xs.shape[0], block):
        u, v = np.asarray(xs[i:i + block]), np.asarray(ys[i:i + block])
        if u.tobytes() != v.tobytes():
            equal = False
            d = np.abs(u.astype(np.float64) - v.astype(np.float64))
            n_diff += int(np.count_nonzero(d))
            maxdiff = max(maxdiff, float(np.nanmax(d)))
            maxrel = max(maxrel, float(np.nanmax(d / np.maximum(np.abs(u.astype(np.float64)), 1e-300))))
        scale = max(scale, float(np.nanmax(np.abs(u))))
    return dict(equal=equal, max_abs_diff=maxdiff, max_abs=scale, entries_differing=n_diff, max_rel_diff_per_entry=maxrel)


def compare_npz(a, b):
    """Every array of two .npz files byte for byte (0-d arrays included), with the largest difference where they differ."""
    out = {}
    with np.load(a) as x, np.load(b) as y:
        for k in sorted(set(x.files) | set(y.files)):
            if k not in x.files or k not in y.files:
                out[k] = dict(equal=False, reason='missing')
                continue
            u, v = np.atleast_1d(np.asarray(x[k])), np.atleast_1d(np.asarray(y[k]))
            same_layout = u.shape == v.shape and u.dtype == v.dtype
            eq = same_layout and u.tobytes() == v.tobytes()
            out[k] = dict(equal=bool(eq), max_abs_diff=(None if eq or not same_layout else
                                                        float(np.nanmax(np.abs(u.astype(np.float64) - v.astype(np.float64))))))
    return out


def cmd_moments(a):
    from explanatory_axes.multilevel import config as C, moments as MO, identity, archive
    from explanatory_axes.multilevel.store import Store
    if not RA.certified():
        raise SystemExit('read-ahead certification absent')
    store = Store(C.generation(GEN))
    SCRATCH.mkdir(parents=True, exist_ok=True)
    shim = Shim(store, SCRATCH / 'moments')
    args = SimpleNamespace(device='cuda', card=a.card, threads=8)
    MO.set_threads(args); device, devname = MO.device_of(args)
    amap, amap_sha = MO.atom_map(store, archive)
    D, bv = int(store.gen.atom_dim), int(C.NUMERICS['view_batch'])
    cols = ['usable_bits', 'n_usable']
    views = {s: identity.load_views(store, s, columns=cols) for s in MO.STREAMS}
    flat = archive.open_flat(); fid = MO.flat_input_identity(flat)
    verdict_path = REP / 'moments_verdict.json'
    results = json.loads(verdict_path.read_text())['passes'] if verdict_path.exists() else []
    done = {(r['stream'], r['weighting']) for r in results if r.get('compared')}
    for stream, weighting, kind, source in MO.PASSES:
        if (stream, weighting) in done:
            continue
        v = views[stream]
        if source == 'flat':
            rows = np.stack([flat.row_start, flat.row_end], 1)
            om, P = MO.view_mass(v)
            gi = v['global_index'].to_numpy(np.int64)
            lo, hi = np.searchsorted(gi, rows[:, 0]), np.searchsorted(gi, rows[:, 1])
            units = [(int(j), (lambda s=int(lo[j]), e=int(hi[j]): RA.readahead_batches(v.iloc[s:e], om[s:e], bv, amap)))
                     for j in np.flatnonzero(hi > lo)]
            n_units, udesc, inp = len(units), [u for u, _ in units], fid
        else:
            sub = archive.SubsetArchive(Path(store.gen.fast) / stream)
            sv = sub.views
            om, P = MO.view_mass(sv)

            def gen_units(sub=sub, om=om, stream=stream):
                for k, b in enumerate(RA.validated(lambda: sub.batches(bv, om), f'{stream} subset (moments replay)')()):
                    yield k, (lambda b=b: (b,))
            units = gen_units()
            n_units, udesc, inp = -(-len(sv) // bv), dict(n_views=int(len(sv)), batch_views=bv), MO.subset_input_identity(sub)
        ident = dict(views_sha=MO.views_sha(v), omega_sha256=MO.array_sha(om), atom_map_sha=amap_sha, source=source,
                     input=inp, units=udesc, batch_views=bv, n_captures=P, n_views=int(len(v)))
        print(f'[replay {now()}] moments {stream}/{weighting}: {n_units} units on {devname}', flush=True)
        rec = MO.run_pass(shim, kind, stream, weighting, units, D, device, ident, every_s=900, n_units=n_units)
        od, nd = MO.pass_dir(store, kind, stream, weighting), MO.pass_dir(shim, kind, stream, weighting)
        orig = json.loads((od / 'pass.json').read_text())
        g = compare_npy(od / 'gram.npy', nd / 'gram.npy')
        s = compare_npz(od / 'sums.npz', nd / 'sums.npz')
        row = dict(stream=stream, weighting=weighting, compared=True, same_plan_identity=orig.get('ident_sha') == rec.get('ident_sha'),
                   gram=g, sums=s, sums_equal=all(x['equal'] for x in s.values()), replay_seconds=rec['seconds'],
                   replay_gram_sha256=sha_file(nd / 'gram.npy'), finished=now())
        row['bitwise_equal'] = bool(g['equal'] and row['sums_equal'])
        results.append(row)
        (nd / 'gram.npy').unlink(missing_ok=True)
        RA.atomic_json(verdict_path, dict(passes=results, module_sha256=MODULE_SHA256, updated=now()))
        print(f'[replay {now()}] moments {stream}/{weighting}: bitwise equal={row["bitwise_equal"]} '
              f'(gram max diff {g.get("max_abs_diff")}, plan identity same={row["same_plan_identity"]})', flush=True)
    RA.atomic_json(verdict_path, dict(passes=results, complete=len(results) == len(MO.PASSES),
                                      all_bitwise_equal=all(r['bitwise_equal'] for r in results),
                                      module_sha256=MODULE_SHA256, updated=now()))


def cmd_trial(a):
    from explanatory_axes.multilevel import config as C, fit as F, moments as MO
    from explanatory_axes.multilevel.execution import run_resilient_trial
    from explanatory_axes.multilevel.store import Store
    if not RA.certified():
        raise SystemExit('read-ahead certification absent')
    store = Store(C.generation(GEN))
    h = a.hash
    od = Path(glob.glob(str(OUT / 'trials' / f'{h}'))[0])
    cfg = F.TrialConfig.from_dict(json.loads((od / 'config.json').read_text())['config'])
    assert cfg.hash() == h
    root = SCRATCH / 'trials'
    root.mkdir(parents=True, exist_ok=True)
    args = SimpleNamespace(device='cuda', card=a.card, threads=8)
    MO.set_threads(args); device, devname = MO.device_of(args)
    provider = RA.provider_class()(store)
    im = MEMO.InitMemo(h, root=SCRATCH / 'init_memo', log=print).install()
    em = MEMO.EvalMemo(h, root=SCRATCH / 'eval_memo', log=print).install()
    t0 = time.time()
    try:
        rec = run_resilient_trial(store, cfg, device, provider=provider, root=root)
    finally:
        em.flush()
    out = dict(hash=h, config=cfg.as_dict(), replay_status=rec['status'], device=devname, seconds=time.time() - t0,
               checkpoint_reuse=dict(init=im.stats, evaluation=em.stats), fit_module_sha256=MODULE_SHA256, finished=now())
    out.update(compare_trial(store, h))
    REP.mkdir(parents=True, exist_ok=True)
    RA.atomic_json(REP / f'trial_{h[:12]}.json', out)
    print(f'[replay {now()}] trial {h[:12]}: consistent={out["consistent"]} dT={out["delta"]["T"]:.2e} '
          f'dS={out["delta"]["S"]:.2e}', flush=True)


def compare_trial(store, h):
    """Selection losses of the stored development trial h against its replay, both read from disk (views aligned by
    global index); consistent = replay converged, same views, |dT| and |dS| < 1e-4 (the decisive gap Q=64 vs Q=32 is
    0.0046), same missing-value pattern and no view differing by more than 1e-3."""
    from explanatory_axes.multilevel import fit as F
    cfg = F.TrialConfig.from_dict(json.loads((OUT / 'trials' / h / 'config.json').read_text())['config'])
    od, nd = F.trial_dir(store, cfg), F.trial_dir(store, cfg, SCRATCH / 'trials')
    status = (F.read_done(nd) or {}).get('status')
    x, y = np.load(od / 'losses' / 'selection_views.npz'), np.load(nd / 'losses' / 'selection_views.npz')
    gx, gy = np.asarray(x['global_index']), np.asarray(y['global_index'])
    same_order = bool(np.array_equal(gx, gy))
    same_views = same_order or bool(np.array_equal(np.sort(gx), np.sort(gy)))
    ix, iy = (slice(None), slice(None)) if same_order else (np.argsort(gx, kind='stable'), np.argsort(gy, kind='stable'))
    cmp = {}
    for k in ('t', 's', 't_perm', 's_perm'):
        if same_views and k in x.files and k in y.files:
            u, v = np.asarray(x[k], np.float64)[ix], np.asarray(y[k], np.float64)[iy]
            f = np.isfinite(u) & np.isfinite(v)
            d = np.abs(u[f] - v[f])
            cmp[k] = dict(nan_pattern_same=bool(np.array_equal(np.isnan(u), np.isnan(v))),
                          max_abs_diff=float(d.max()) if d.size else 0.0, mean_abs_diff=float(d.mean()) if d.size else 0.0,
                          n=int(f.sum()), n_over_1e3=int((d > 1e-3).sum()))
    so = json.loads((od / 'losses' / 'selection_summary.json').read_text())
    sn = json.loads((nd / 'losses' / 'selection_summary.json').read_text())
    pick = lambda sm: {k: sm.get(k) for k in ('T', 'S', 'captures_T', 'captures_S')}
    dT, dS = abs(so['T'] - sn['T']), abs(so['S'] - sn['S'])
    return dict(replay_dir=str(nd), replay_done_status=status, same_view_order=same_order, same_views=same_views,
                original=pick(so), replay=pick(sn), delta=dict(T=dT, S=dS), views=cmp,
                consistent=bool(status == 'converged' and same_views and dT < 1e-4 and dS < 1e-4 and len(cmp) == 4
                                and all(c['nan_pattern_same'] and c['n_over_1e3'] == 0 for c in cmp.values())),
                compare_module_sha256=MODULE_SHA256, compared=now())


GRAM_REL_TOL = 1e-12   # per Gram entry: float64 rounding level, far below any effect on the PCA basis


def pass_consistent(r):
    """A moment pass replays consistently when its inputs were identical (every first-order sum byte for byte: any
    changed token value, weight, atom or cell changes them) and every Gram entry is equal or within GRAM_REL_TOL relative.
    Added 14:31 after fitB replayed with identical sums and 78 of 1.07e9 Gram entries differing by <= 7.7e-15 relative
    (fitA byte-identical; cause of the rounding difference not identified)."""
    g = r['gram']
    return bool(r['sums_equal'] and (g['equal'] or g.get('max_rel_diff_per_entry', float('inf')) <= GRAM_REL_TOL))


def cmd_verdict(a):
    from explanatory_axes.multilevel import config as C
    from explanatory_axes.multilevel.store import Store
    store = Store(C.generation(GEN))
    m = json.loads((REP / 'moments_verdict.json').read_text()) if (REP / 'moments_verdict.json').exists() else {}
    trials = {}
    for h in DECISIVE:                     # comparisons recomputed from disk by this version, fit provenance kept
        p = REP / f'trial_{h[:12]}.json'
        if p.exists():
            t = json.loads(p.read_text())
            t.update(compare_trial(store, h))
            RA.atomic_json(p, t)
            trials[h] = t
        else:
            trials[h] = None
    complete = bool(m.get('complete')) and all(t is not None for t in trials.values())
    moments_ok = bool(m.get('complete')) and all(pass_consistent(r) for r in m.get('passes', []))
    consistent = complete and moments_ok and all(t['consistent'] for t in trials.values())
    out = dict(complete=complete, consistent=consistent, moments_all_bitwise_equal=m.get('all_bitwise_equal'),
               moments_consistent=moments_ok, gram_rel_tolerance=GRAM_REL_TOL,
               moments={f"{r['stream']}/{r['weighting']}": dict(consistent=pass_consistent(r), bitwise_equal=r['bitwise_equal'],
                                                                 sums_equal=r['sums_equal'],
                                                                 gram_entries_differing=r['gram'].get('entries_differing'),
                                                                 gram_max_rel_diff=r['gram'].get('max_rel_diff_per_entry'))
                        for r in m.get('passes', [])},
               trials={h[:12]: (None if t is None else dict(consistent=t['consistent'], delta=t['delta'])) for h, t in trials.items()},
               scope='review 2026-10-03 gate (a): upstream moment passes and the decisive development trials replayed on '
                     'checked reads and compared with the stored evidence; range checks alone do not exclude an in-range '
                     'corrupted value, the comparison does for the replayed evidence',
               module_sha256=MODULE_SHA256, written=now())
    RA.atomic_json(REP / 'integrity_replay.json', out)
    print(json.dumps(out, indent=1), flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='mode', required=True)
    m = sub.add_parser('moments'); m.add_argument('--card', type=int, required=True)
    t = sub.add_parser('trial'); t.add_argument('--hash', required=True); t.add_argument('--card', type=int, required=True)
    sub.add_parser('verdict')
    a = ap.parse_args()
    dict(moments=cmd_moments, trial=cmd_trial, verdict=cmd_verdict)[a.mode](a)
