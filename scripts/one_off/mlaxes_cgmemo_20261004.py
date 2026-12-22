#!/usr/bin/env python3
"""Checkpointed conjugate gradients for the geographic head fits. Claude, 2026-10-04; warm-start-only repair 2026-10-05.

The head-fit solver calls geo_heads.cg_blocks for every matrix-free L solve; one solve of the first screen fit ran about
an hour on the 5090 and died twice with a CUDA launch failure (2026-10-04 19:56, 21:13). CGMemo replaces
geo_heads.cg_blocks in this process with the same iteration, which also saves its iterate x every `every_s` seconds.

Repair 2026-10-05 (v2/multilevel_geographic_solver_repair_20261005.md, "Checkpoint correctness"). The version of
2026-10-04 returned a finished save whenever shapes, settings and rounded norms matched and the rhs agreed to 1e-6,
without evaluating the current operator: a different operator with the same rhs got the old x with the old convergence
flag (fresh residual 1.0 in the October 5 reproduction). At the cg_blocks level the wrapper sees a matvec closure, rhs,
x0, tol, maxiter and a preconditioner closure, never D, ridge, features or cache, so it cannot bind a completed result.
Now every saved x (this version's saves, finished or interrupted, and saves of earlier versions) is only a warm-start
candidate: candidates are found by an approximate key (a lookup aid only), their residual is recomputed against the
current operator and rhs, and the best start among zero, the caller's x0 and the candidates begins the unchanged CG
iteration; r, p and rz are never restored. A start whose fresh residual already meets tol is returned after that check
(0 iterations), the only form of reuse. The convergence flag is the fresh residual ||rhs - A x|| / ||rhs|| <= tol of the
returned x (one extra matvec; an exactly zero rhs returns x = 0). Round 2 (2026-10-05): a zero rhs is detected by its
largest absolute entry and every norm is scaled by its largest entry, so a nonzero rhs with tiny entries (near 1e-200,
whose squared norm underflows to 0) is never taken for zero; geo_heads.LSolver restarts CG from the returned x when the
iteration claimed tol but the fresh residual misses (it does not stop on this flag). Iterations and maxiter count only
this call. Files of earlier versions (*.state.pt, *.done.pt, *.adopted) are read only, never renamed, overwritten or
deleted; this version
writes *.v3.state.pt / *.v3.done.pt and logs which file seeded each warm start in warm_starts.jsonl. geo_heads.LSolver
verifies every L solve again with its own fresh streamed residual and objective. Self-test: `selftest`.
"""
from __future__ import annotations
import argparse, hashlib, json, math, os, sys, tempfile, time
from pathlib import Path

GP = Path('/home/jubooz/landscape_signatures/graph_pipeline')
sys.path.insert(0, str(GP))
VERSION = 3


def sha_file(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


MODULE_SHA256 = sha_file(__file__)


def _amax(xs):
    """Largest absolute entry of a list of tensors (0.0 only when every entry is exactly zero; nan / inf if one is)."""
    vals = [float(v.abs().max()) for v in xs if v.numel()]
    if any(not math.isfinite(v) for v in vals):
        return float('nan') if any(math.isnan(v) for v in vals) else float('inf')
    return max(vals, default=0.0)


def _nrm(xs):
    """Frobenius norm of a list of tensors scaled by the largest entry: tiny or huge entries neither underflow nor overflow
    in the squares (repair round 2026-10-05: a squared norm of rhs entries near 1e-200 is 0.0 and once made a nonzero rhs
    look zero)."""
    s = _amax(xs)
    if s == 0.0 or not math.isfinite(s):
        return s
    return s * math.sqrt(sum(float(((v / s) ** 2).sum()) for v in xs))


class CGMemo:
    def __init__(self, root, every_s=300, log=print):
        from explanatory_axes.multilevel import geo_heads as GH
        self.GH, self.root, self.every_s, self.log = GH, Path(root), float(every_s), log
        self.root.mkdir(parents=True, exist_ok=True)
        self.saved = GH.cg_blocks
        self.stats = dict(warm=0, verified=0, fresh=0, checkpoints=0, converged=0, unconverged=0)

    def _save(self, path, obj):
        import torch
        tmp = path.with_name(path.name + '.tmp')
        torch.save(obj, tmp)
        os.replace(tmp, path)

    def _candidates(self, key, rhs):
        """Saved iterates with this solve's shapes: this version's saves of the key, then the most advanced save of an
        earlier version (read only). Each is a warm-start candidate, never a result."""
        import torch
        shapes = [tuple(v.shape) for v in rhs]
        out = []
        for name in (f'{key}.v3.state.pt', f'{key}.v3.done.pt'):
            p = self.root / name
            if p.exists():
                try:
                    z = torch.load(p, map_location='cpu', weights_only=False)
                except Exception:
                    continue
                if [tuple(v.shape) for v in z['x']] == shapes:
                    out.append((p, z['x']))
        legacy = []
        for p in sorted(self.root.glob('*.pt')):
            if '.v3.' in p.name or not (p.name.endswith('.state.pt') or p.name.endswith('.done.pt')):
                continue
            try:
                z = torch.load(p, map_location='cpu', weights_only=False)
            except Exception:
                continue
            if 'x' in z and [tuple(v.shape) for v in z['x']] == shapes:
                it = int(z.get('it', (z.get('info') or {}).get('iterations', 0)))
                legacy.append((p.name.startswith(key), it, p, z['x']))
        if legacy:
            _, _, p, x = max(legacy, key=lambda e: (e[0], e[1]))
            out.append((p, x))
        return out

    def __call__(self, matvec, rhs, x0=None, tol=1e-10, maxiter=None, precond=None):
        import torch
        _dot, _axpy = self.GH._dot, self.GH._axpy
        nrm = _nrm                                          # scaled norm (never a squared norm that can underflow)
        bn = nrm(rhs)
        if _amax(rhs) == 0.0:                               # exactly zero rhs (every entry 0): x = 0 is the solution
            return [torch.zeros_like(v) for v in rhs], dict(iterations=0, matvecs=0, rel_residual=0.0, fresh_residual=0.0,
                                                            converged=True, tol=tol, warm_start_from=None, zero_rhs=True)
        if not (math.isfinite(bn) and bn > 0):              # a non-finite rhs cannot be solved or certified
            return [torch.zeros_like(v) for v in rhs], dict(iterations=0, matvecs=0, rel_residual=float('nan'),
                                                            fresh_residual=float('nan'), converged=False, tol=tol,
                                                            warm_start_from=None, nonfinite_rhs=True)
        dev, dt = rhs[0].device, rhs[0].dtype
        mv = lambda t: [v.to(dev, dt) for v in t]
        shapes = ';'.join('x'.join(map(str, v.shape)) for v in rhs)
        key = hashlib.sha256((f'{shapes}:{tol!r}:{maxiter!r}:{precond is not None}:{bn:.4e}:'
                              + (f'{nrm(x0):.4e}' if x0 is not None else 'none')).encode()).hexdigest()[:32]   # lookup aid
        state_p, done_p = self.root / f'{key}.v3.state.pt', self.root / f'{key}.v3.done.pt'
        matvecs = 0
        # starts: zero (residual = rhs, no matvec), the caller's x0 and the saved candidates, all against this system
        best = (None, [torch.zeros_like(v) for v in rhs], [v.clone() for v in rhs], 1.0)
        starts = ([('x0', [v.clone() for v in x0])] if x0 is not None else []) + \
                 [(str(p), mv(x)) for p, x in self._candidates(key, rhs)]
        for src, xs in starts:
            r_s = _axpy(-1.0, matvec(xs), rhs)
            matvecs += 1
            rel_s = nrm(r_s) / bn
            if math.isfinite(rel_s) and rel_s < best[3]:
                best = (src, xs, r_s, rel_s)
        src, x, r, rel0 = best
        warm = None if src is None else dict(source=src, rel_residual=rel0)
        if src is not None and src != 'x0':
            self.stats['warm'] += 1
            with open(self.root / 'warm_starts.jsonl', 'a') as fh:
                fh.write(json.dumps(dict(time=time.strftime('%Y-%m-%d %H:%M:%S'), key=key, source=src,
                                         rel_residual=rel0, memo_sha256=MODULE_SHA256)) + '\n')
            self.log(f'cg memo {key[:10]}: warm start from {Path(src).name} (fresh relative residual {rel0:.2e})')
        else:
            self.stats['fresh'] += 1
        maxiter = int(maxiter or 10 * sum(v.numel() for v in rhs))
        it, last = 0, time.time()
        if rel0 > tol:
            # --- the tested iteration (geo_heads.cg_blocks), started from the fresh residual of the chosen start
            z_ = precond(r) if precond is not None else r
            p = [v.clone() for v in z_]
            rz = _dot(r, z_)
            rr = float(_dot(r, r))
            while it < maxiter and rr > tol * tol * bn * bn:
                Ap = matvec(p)
                matvecs += 1
                alpha = rz / _dot(p, Ap)
                x = _axpy(alpha, p, x)
                r = _axpy(-alpha, Ap, r)
                z_ = precond(r) if precond is not None else r
                rz_new = _dot(r, z_)
                p = _axpy(rz_new / rz, p, z_)
                rz = rz_new
                rr = float(_dot(r, r))
                it += 1
                if time.time() - last >= self.every_s:
                    self._save(state_p, dict(version=VERSION, x=[v.cpu() for v in x], it=it, key=key,
                                             saved=time.strftime('%H:%M:%S'), rel_residual=math.sqrt(rr) / bn))
                    self.stats['checkpoints'] += 1
                    last = time.time()
                    self.log(f'cg memo {key[:10]}: iteration {it}, recursive relative residual {math.sqrt(rr) / bn:.2e} '
                             f'(target {tol:.0e})')
            rec = math.sqrt(rr) / bn
            fresh = nrm(_axpy(-1.0, matvec(x), rhs)) / bn   # the returned x against this operator and rhs
            matvecs += 1
        else:
            rec = fresh = rel0
            self.stats['verified'] += 1
        conv = bool(fresh <= tol)
        self.stats['converged' if conv else 'unconverged'] += 1
        info = dict(iterations=it, matvecs=matvecs, rel_residual=rec, fresh_residual=fresh, converged=conv, tol=tol,
                    warm_start_from=warm, resumed_from=None, memo_version=VERSION)
        self._save(done_p, dict(version=VERSION, x=[v.cpu() for v in x], info=info, key=key))
        return x, info

    def install(self):
        self.GH.cg_blocks = self
        return self

    def uninstall(self):
        self.GH.cg_blocks = self.saved


def selftest():
    """CPU: (1) a solve interrupted mid-way and resumed starts from its saved iterate, recomputes the residual against
    the current system and meets tol freshly; (2) a repeated identical solve is returned only after its fresh residual
    check (0 iterations); (3) the October 5 reproduction: identical rhs with a different SPD operator, and a slightly
    perturbed rhs, both get solutions of the current system, never the stale convergence flag; (4) a save of an earlier
    version (with poisoned r / p) keeps its name and bytes and its r / p are never used."""
    import torch
    from explanatory_axes.multilevel import geo_heads as GH
    F64 = torch.float64
    g = torch.Generator().manual_seed(3)
    A = [torch.randn(40, 40, generator=g, dtype=F64) for _ in range(2)]
    A = [a @ a.T + 40 * torch.eye(40, dtype=F64) for a in A]
    rhs = [torch.randn(40, 3, generator=g, dtype=F64) for _ in range(2)]
    mv = lambda X: [a @ x for a, x in zip(A, X)]
    pc = lambda R: [r / torch.diagonal(a)[:, None] for a, r in zip(A, R)]
    fresh = lambda op, x, b: math.sqrt(sum(float(((bi - yi) ** 2).sum()) for bi, yi in zip(b, op(x)))) / \
        math.sqrt(sum(float((bi ** 2).sum()) for bi in b))
    ref, rinfo = GH.cg_blocks(mv, rhs, None, 1e-12, 200, pc)
    with tempfile.TemporaryDirectory() as tmp:
        legacy = Path(tmp) / 'aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa.state.pt'
        torch.save(dict(x=[torch.zeros(40, 3, dtype=F64)] * 2, r=[torch.full((40, 3), float('nan'), dtype=F64)] * 2,
                        p=[torch.full((40, 3), float('nan'), dtype=F64)] * 2, rz=float('nan'), it=5), legacy)
        legacy_sha = sha_file(legacy)
        m1 = CGMemo(tmp, every_s=0.0, log=lambda s: None).install()
        calls = {'n': 0}

        def crashing(X):
            calls['n'] += 1
            if calls['n'] > 8:
                raise RuntimeError('simulated crash')
            return mv(X)
        try:
            GH.cg_blocks(crashing, rhs, None, 1e-12, 200, pc)
            raise AssertionError('no crash')
        except RuntimeError:
            pass
        m1.uninstall()
        m2 = CGMemo(tmp, every_s=0.0, log=lambda s: None).install()
        try:
            out, info = GH.cg_blocks(mv, rhs, None, 1e-12, 200, pc)
            again, info2 = GH.cg_blocks(mv, rhs, None, 1e-12, 200, pc)
            A2 = [2.0 * a for a in A]
            mv2 = lambda X: [a @ x for a, x in zip(A2, X)]
            other, info3 = GH.cg_blocks(mv2, rhs, None, 1e-12, 200, pc)
            noisy = [rhs[0].clone(), rhs[1].clone()]
            noisy[0][0, 0] += 1e-7
            pert, info4 = GH.cg_blocks(mv, noisy, None, 1e-12, 200, pc)
        finally:
            m2.uninstall()
        err = max(float((a - b).abs().max()) for a, b in zip(out, ref)); scale = max(float(b.abs().max()) for b in ref)
        assert info['converged'] and info['warm_start_from'] and err <= 1e-9 * scale, (info, err)
        assert fresh(mv, out, rhs) <= 1e-12 and info['fresh_residual'] <= 1e-12
        assert info2['iterations'] == 0 and info2['converged'] and fresh(mv, again, rhs) <= 1e-12, info2
        assert info3['converged'] and fresh(mv2, other, rhs) <= 1e-12, info3
        assert info4['converged'] and fresh(mv, pert, noisy) <= 1e-12, info4
        assert legacy.exists() and sha_file(legacy) == legacy_sha
        assert all(bool(torch.isfinite(v).all()) for v in out + again + other + pert)
        # the October 5 reproduction: A = diag(1, 2), rhs (1, 2), then A = diag(2, 4) with the same rhs
        m3 = CGMemo(Path(tmp) / 'repro', every_s=0.0, log=lambda s: None).install()
        try:
            b = [torch.tensor([[1.0], [2.0]], dtype=F64)]
            d1 = lambda X: [torch.tensor([[1.0], [2.0]], dtype=F64) * X[0]]
            d2 = lambda X: [torch.tensor([[2.0], [4.0]], dtype=F64) * X[0]]
            x1, _ = GH.cg_blocks(d1, b, None, 1e-10, None, None)
            x2, i2 = GH.cg_blocks(d2, b, None, 1e-10, None, None)
            x3, i3 = GH.cg_blocks(d1, [b[0] + torch.tensor([[1e-7], [0.0]], dtype=F64)], None, 1e-10, None, None)
        finally:
            m3.uninstall()
        assert i2['converged'] and fresh(d2, x2, b) <= 1e-10 and torch.allclose(x2[0], torch.tensor([[.5], [.5]], dtype=F64))
        assert i3['converged'] and fresh(d1, x3, [b[0] + torch.tensor([[1e-7], [0.0]], dtype=F64)]) <= 1e-10
        # (5) round 2: a nonzero rhs whose squared norm underflows (entries near 1e-200) is never taken for zero, and a
        # convergence claim must survive an independent scaled residual (x = 0 has relative residual 1)
        m4 = CGMemo(Path(tmp) / 'tiny', every_s=0.0, log=lambda s: None).install()
        try:
            bt = [torch.tensor([[1e-200], [2e-200]], dtype=F64)]
            xt, it_ = GH.cg_blocks(d1, bt, None, 1e-10, None, None)
        finally:
            m4.uninstall()
        rt = _nrm([bt[0] - d1(xt)[0]]) / _nrm(bt)
        assert not it_.get('zero_rhs') and float((bt[0] ** 2).sum()) == 0.0 < _nrm(bt), it_
        assert (it_['converged'] and rt <= 1e-10) or (not it_['converged'] and abs(it_['fresh_residual'] - rt) <= 1e-12), (it_, rt)
    assert GH.cg_blocks.__name__ == 'cg_blocks'
    print(f'cg memo selftest PASSED: resumed solve meets tol freshly ({rinfo["iterations"]} reference iterations); a '
          f'repeated solve is returned only after its fresh check; a different operator or a perturbed rhs is solved, '
          f'never served the stale result; earlier-version saves untouched and their r/p unused; a tiny nonzero rhs is '
          f'never taken for zero', flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('mode', choices=['selftest']); ap.parse_args()
    selftest()
