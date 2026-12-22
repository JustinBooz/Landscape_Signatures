#!/usr/bin/env python3
"""Per-iteration checkpoints for the field initialisation of the multilevel-axes trials. Claude, 2026-10-03.

User, 2026-10-03 09:5x: "Losing multiple hours of work isn't acceptable. Checkpoints need to happen more often."

The tested model.init_B (subspace iteration, one data pass per iteration, up to 50 iterations: 7-9 hours on the full
fitting stream) keeps its iterate only in memory, so a crash restarts it from the beginning; the fit passes after it
already checkpoint every pass. This module saves the result of every iteration's data pass, model._residual_apply(...)
= (K Om), to orchestration/init_memo/<trial>/it_NNN.pt together with its probe Om and a fingerprint of the state, and
on a restart returns the saved result when the same iteration is asked again for the same trial and state with the
same probe (max |Om - saved Om| <= 1e-10; the probes of a restart are recomputed by the tested code from its recorded
seed). init_B itself, its seed, its stopping rule and all arithmetic between data passes are the tested code's; a
restart only skips data passes whose results already exist. Any mismatch recomputes.

EvalMemo does the same for the trial's evaluation pass (about an hour, one pass over the selection stream): the
per-batch outputs of model.token_T_losses and model.S_task_losses are saved (orchestration/eval_memo/<trial>/part_*.pt,
flushed every 200 calls or 2 minutes) and returned on a restart when the same call meets the same batch (counts, bits,
atom and value checksums), the same state and the same query bits. Self-test: `selftest`.
"""
from __future__ import annotations
import argparse, hashlib, os, sys, tempfile, time
from pathlib import Path

GP = Path('/home/jubooz/landscape_signatures/graph_pipeline')
sys.path.insert(0, str(GP))
MEMO_ROOT = GP / 'outputs_v2_vitl_multilevel_axes_20261002' / 'orchestration' / 'init_memo'
TOL = 1e-10


def sha_file(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


MODULE_SHA256 = sha_file(__file__)


class InitMemo:
    """Installed into model._residual_apply for one trial in one process; stats in .stats."""

    def __init__(self, trial_hash, root=MEMO_ROOT, log=print):
        from explanatory_axes.multilevel import model as M
        self.M = M
        self.saved = self.compute = M._residual_apply      # the tested function (restored by uninstall)
        self.dir = Path(root) / trial_hash
        self.dir.mkdir(parents=True, exist_ok=True)
        self.trial, self.log, self.i = trial_hash, log, 0
        self.stats = dict(reused=0, computed=0, mismatched=0)
        self._fp = {}

    def fingerprint(self, state):
        import torch
        key = tuple(int(t.data_ptr()) for t in (state.W, state.B, state.mu_c, state.pi))
        if key not in self._fp:
            h = hashlib.sha256()
            for t in (state.W, state.B, state.mu_c, state.mu, state.pi):
                h.update(str(tuple(t.shape)).encode())
                h.update(t.detach().to('cpu', torch.float64).contiguous().numpy().tobytes())
            self._fp[key] = h.hexdigest()
        return self._fp[key]

    def __call__(self, batches, state, shrink, Om, f, gemm):
        import torch
        self.i += 1
        i, fp = self.i, self.fingerprint(state)
        meta = dict(trial=self.trial, iteration=i, state=fp, shrink=repr(shrink), f=repr(f), gemm=repr(gemm),
                    shape=tuple(Om.shape))
        p = self.dir / f'it_{i:03d}.pt'
        if p.exists():
            try:
                z = torch.load(p, map_location='cpu', weights_only=False)
                same = all(z['meta'].get(k) == v for k, v in meta.items())
                if same and float((z['Om'].to(Om.device, Om.dtype) - Om).abs().max()) <= TOL:
                    self.stats['reused'] += 1
                    self.log(f'init memo {self.trial[:12]}: iteration {i} reused from {p.name}')
                    return z['Y'].to(Om.device, torch.float64)
                self.stats['mismatched'] += 1
                self.log(f'init memo {self.trial[:12]}: iteration {i} saved for another probe/state; recomputed')
            except Exception as error:   # an unreadable checkpoint is recomputed, never trusted
                self.stats['mismatched'] += 1
                self.log(f'init memo {self.trial[:12]}: iteration {i} unreadable ({type(error).__name__}); recomputed')
        Y = self.compute(batches, state, shrink, Om, f, gemm)
        tmp = p.with_name(p.name + '.tmp')
        torch.save(dict(Y=Y.detach().to('cpu', torch.float64), Om=Om.detach().to('cpu', torch.float64), meta=meta,
                        saved=time.strftime('%Y-%m-%d %H:%M:%S')), tmp)
        os.replace(tmp, p)
        self.stats['computed'] += 1
        return Y

    def install(self):
        self.M._residual_apply = self
        return self

    def uninstall(self):
        self.M._residual_apply = self.saved

    def clear(self):
        for q in self.dir.glob('it_*.pt*'):
            q.unlink(missing_ok=True)
        try:
            self.dir.rmdir()
        except OSError:
            pass


EVAL_ROOT = Path('/media/jubooz/EXTERNAL_1/v2_multilevel_axes_20261002_memo/eval_memo')   # ext4, 850 GB free


class EvalMemo:
    """Per-batch memo of model.token_T_losses / model.S_task_losses for one trial's evaluation in one process.

    Memory-bounded (2026-10-03 16:3x, after the first version held every saved output in RAM: 67 GB for one development
    evaluation): RAM holds only the outputs not yet flushed (flushed at flush_bytes, flush_every calls or flush_s seconds)
    and, on a restart, one saved part at a time. Saved parts are indexed by their keys (a small .keys.pt sidecar; parts
    written before the sidecars existed are indexed once by loading them one at a time) and read when the evaluation
    reaches them; calls repeat in order, so each part is read once."""

    def __init__(self, trial_hash, root=EVAL_ROOT, log=print, flush_every=200, flush_s=120, flush_bytes=256 << 20):
        import torch
        from explanatory_axes.multilevel import model as M
        self.M, self.log = M, log
        self.saved = dict(T=M.token_T_losses, S=M.S_task_losses)
        self.dir = Path(root) / trial_hash
        self.dir.mkdir(parents=True, exist_ok=True)
        self.memo = {}                                  # key -> saved part path (the index; outputs stay on disk)
        for q in sorted(p for p in self.dir.glob('part_*.pt') if not p.name.endswith('.keys.pt')):
            side = q.with_name(q.stem + '.keys.pt')
            try:
                if side.exists():
                    keys = torch.load(side, map_location='cpu', weights_only=False)
                else:
                    part = torch.load(q, map_location='cpu', weights_only=False)
                    keys = list(part.keys()); del part
                    tmp = side.with_name(side.name + '.tmp'); torch.save(keys, tmp); os.replace(tmp, side)
                for k in keys:
                    self.memo[k] = q
            except Exception as error:
                log(f'eval memo {trial_hash[:12]}: {q.name} unreadable ({type(error).__name__}); ignored')
        self._part_path, self._part = None, None        # the one saved part held in RAM
        self.n = dict(T=0, S=0)
        self.new, self.new_bytes, self.last = {}, 0, time.time()
        self.flush_every, self.flush_s, self.flush_bytes, self.trial = flush_every, flush_s, flush_bytes, trial_hash
        self.stats = dict(reused=0, computed=0)
        self._fp = {}

    @staticmethod
    def batch_fp(tb):
        import torch
        return (int(tb.V), int(tb.T), int(tb.idx.shape[0]), hashlib.sha256(tb.bits.to('cpu').numpy().tobytes()).hexdigest()[:24],
                int(tb.idx.sum()), int(tb.val.contiguous().view(torch.int32).to(torch.int64).sum()), int(tb.tok_cell.sum()))   # exact integer checksums

    def state_fp(self, *tensors):
        import torch
        key = tuple(int(t.data_ptr()) if isinstance(t, torch.Tensor) else id(t) for t in tensors)
        if key not in self._fp:
            h = hashlib.sha256()
            for t in tensors:
                if isinstance(t, torch.Tensor):
                    h.update(str(tuple(t.shape)).encode()); h.update(t.detach().to('cpu', torch.float64).contiguous().numpy().tobytes())
                else:
                    h.update(repr(t).encode())
            self._fp[key] = h.hexdigest()
        return self._fp[key]

    def _get(self, key, dev):
        import torch
        path = self.memo.get(key)
        if path is None:
            return None
        if path != self._part_path:                     # drop the previous part before reading the next
            self._part_path, self._part = None, None
            try:
                self._part = torch.load(path, map_location='cpu', weights_only=False)
                self._part_path = path
            except Exception as error:                  # unreadable: recompute, never trust
                self.log(f'eval memo {self.trial[:12]}: {path.name} unreadable ({type(error).__name__}); recomputed')
                for k in [k for k, v in self.memo.items() if v == path]:
                    del self.memo[k]
                return None
        out = self._part.get(key)
        if out is None:
            return None
        self.stats['reused'] += 1
        return {k: (v.to(dev) if isinstance(v, torch.Tensor) else v) for k, v in out.items()}

    def _put(self, key, out):
        import torch
        cpu = {k: (v.detach().to('cpu') if isinstance(v, torch.Tensor) else v) for k, v in out.items()}
        self.new[key] = cpu
        self.new_bytes += sum(v.numel() * v.element_size() for v in cpu.values() if isinstance(v, torch.Tensor))
        self.stats['computed'] += 1
        if (len(self.new) >= self.flush_every or self.new_bytes >= self.flush_bytes
                or time.time() - self.last >= self.flush_s):
            self.flush()

    def flush(self):
        import torch
        if not self.new:
            return
        p = self.dir / f'part_{time.time_ns()}.pt'
        side = p.with_name(p.stem + '.keys.pt')
        tmp, stmp = p.with_name(p.name + '.tmp'), side.with_name(side.name + '.tmp')
        torch.save(list(self.new.keys()), stmp); torch.save(self.new, tmp)
        os.replace(stmp, side); os.replace(tmp, p)          # the part is the commit point; a lone sidecar is ignored
        self.new, self.new_bytes, self.last = {}, 0, time.time()

    def T(self, tb, W, mu_c, mu=None, cuts=None, gemm=None):
        self.n['T'] += 1
        key = ('T', self.n['T'], self.batch_fp(tb), self.state_fp(W, mu_c, mu), repr(cuts), repr(gemm))
        out = self._get(key, tb.val.device)
        if out is None:
            out = self.saved['T'](tb, W, mu_c, mu, cuts=cuts, gemm=gemm)
            self._put(key, out)
        return out

    def S(self, tb, state, query_bits, shrink='kappa', gemm=None):
        import numpy as np
        import torch
        self.n['S'] += 1
        tb = self.M.as_torch(tb, state.device)
        qb = query_bits.to('cpu').numpy() if isinstance(query_bits, torch.Tensor) else np.asarray(query_bits)
        key = ('S', self.n['S'], self.batch_fp(tb), hashlib.sha256(np.ascontiguousarray(qb).tobytes()).hexdigest()[:24],
               self.state_fp(state.W, state.B, state.mu_c, state.pi, state.pen), repr(shrink), repr(gemm))
        out = self._get(key, tb.val.device)
        if out is None:
            out = self.saved['S'](tb, state, query_bits, shrink, gemm=gemm)
            self._put(key, out)
        return out

    def install(self):
        self.M.token_T_losses, self.M.S_task_losses = self.T, self.S
        return self

    def uninstall(self):
        self.flush()
        self.M.token_T_losses, self.M.S_task_losses = self.saved['T'], self.saved['S']

    def clear(self):
        for q in self.dir.glob('part_*.pt*'):
            q.unlink(missing_ok=True)
        try:
            self.dir.rmdir()
        except OSError:
            pass


def selftest(device='cpu'):
    """CPU: an init_B interrupted after 3 iterations and restarted with the memo equals the uninterrupted init_B
    bit for bit and reuses exactly those 3 data passes; a different state reuses nothing."""
    import torch
    from dataclasses import replace
    from explanatory_axes.multilevel import model as M, synth_engine as SE
    b = SE.make_batch(51, n_captures=12)
    dev = torch.device(device)
    st = SE.make_state([b], H=5, Q=0, device=dev)
    # GPU: the tested code itself differs between two uninterrupted runs (scatter atomics; measured 6.8e-8 on B after 8
    # iterations), so a resumed run is held to that scale; an exact replay is checked separately below.
    same = (lambda x, y: torch.equal(x, y)) if dev.type == 'cpu' else (lambda x, y: bool(torch.allclose(x, y, atol=1e-6, rtol=1e-6)))
    ref, rref = M.init_B([b], st, 'kappa', 3, seed=4, iters=8, tol=1e-30)      # all 8 iterations
    with tempfile.TemporaryDirectory() as tmp:
        memo = InitMemo('selftest', root=tmp, log=lambda m: None).install()
        orig = memo.saved
        calls = {'n': 0}

        def crashing(*a):
            calls['n'] += 1
            if calls['n'] > 3:
                raise RuntimeError('simulated crash')
            return orig(*a)
        memo.compute = crashing
        try:
            M.init_B([b], st, 'kappa', 3, seed=4, iters=8, tol=1e-30)
            raise AssertionError('the simulated crash did not happen')
        except RuntimeError:
            pass
        memo.uninstall()
        assert memo.stats['computed'] == 3, memo.stats
        memo2 = InitMemo('selftest', root=tmp, log=lambda m: None).install()
        try:
            out, rout = M.init_B([b], st, 'kappa', 3, seed=4, iters=8, tol=1e-30)
        finally:
            memo2.uninstall()
        assert memo2.stats['reused'] == 3 and memo2.stats['computed'] == 5, memo2.stats
        assert same(out.B, ref.B) and rout['iterations'] == rref['iterations']
        memo4 = InitMemo('selftest', root=tmp, log=lambda m: None).install()      # all 8 saved now: a pure replay
        try:
            rep, _ = M.init_B([b], st, 'kappa', 3, seed=4, iters=8, tol=1e-30)
        finally:
            memo4.uninstall()
        assert memo4.stats['reused'] == 8 and torch.equal(rep.B, out.B), memo4.stats   # replay continues exactly
        other = replace(st, W=torch.linalg.qr(st.W + 0.01)[0])
        memo3 = InitMemo('selftest', root=tmp, log=lambda m: None).install()
        try:
            M.init_B([b], other, 'kappa', 3, seed=4, iters=8, tol=1e-30)
        finally:
            memo3.uninstall()
        assert memo3.stats['reused'] == 0 and memo3.stats['mismatched'] == 8, memo3.stats
    assert M._residual_apply is orig and orig.__name__ == '_residual_apply'
    # evaluation memo: a restarted evaluation reuses saved per-batch outputs exactly; other batches/states recompute
    import numpy as np
    st2 = SE.make_state([b], H=5, Q=2, device=dev)
    tb = M.as_torch(b, dev)
    qb = np.full(int(tb.V), np.uint64(0b1010), np.uint64)
    refT = M.token_T_losses(tb, st2.W, st2.mu_c, st2.mu)
    refS = M.S_task_losses(tb, st2, qb, 'kappa')
    with tempfile.TemporaryDirectory() as tmp:
        e1 = EvalMemo('selftest', root=tmp, log=lambda m: None).install()
        try:
            a1 = M.token_T_losses(tb, st2.W, st2.mu_c, st2.mu); s1 = M.S_task_losses(tb, st2, qb, 'kappa')
        finally:
            e1.uninstall()
        assert e1.stats == dict(reused=0, computed=2)
        e2 = EvalMemo('selftest', root=tmp, log=lambda m: None).install()
        try:
            a2 = M.token_T_losses(tb, st2.W, st2.mu_c, st2.mu); s2 = M.S_task_losses(tb, st2, qb, 'kappa')
            a3 = M.token_T_losses(tb, st2.W, st2.mu_c, st2.mu)           # a third call: not saved before, computed
        finally:
            e2.uninstall()
        assert e2.stats == dict(reused=2, computed=1), e2.stats
        for x, y in ((refT, a1), (refT, a2), (refT, a3)):
            assert all(same(x[k], y[k]) if torch.is_floating_point(x[k]) else torch.equal(x[k], y[k]) for k in x if isinstance(x[k], torch.Tensor))
        for x, y in ((refS, s1), (refS, s2)):
            assert all(torch.equal(x[k], y[k]) if not torch.is_floating_point(x[k]) else same(torch.nan_to_num(x[k], 7.), torch.nan_to_num(y[k], 7.)) for k in x if isinstance(x[k], torch.Tensor))
        e3 = EvalMemo('selftest', root=tmp, log=lambda m: None).install()
        try:
            M.S_task_losses(tb, st2, np.full(int(tb.V), np.uint64(0b0101), np.uint64), 'kappa')
        finally:
            e3.uninstall()
        assert e3.stats == dict(reused=0, computed=1), e3.stats
    # bounded memory: one part per call (flush_every=1); a restart indexes without loading outputs, reads one part at a
    # time in call order, reuses everything exactly; a part written without a sidecar (first version) is indexed too
    with tempfile.TemporaryDirectory() as tmp:
        f1 = EvalMemo('bounded', root=tmp, log=lambda m: None, flush_every=1).install()
        try:
            outs = [M.token_T_losses(tb, st2.W, st2.mu_c, st2.mu) for _ in range(4)]
        finally:
            f1.uninstall()
        assert not f1.new and f1._part is None and f1.stats == dict(reused=0, computed=4), f1.stats
        parts = sorted(p for p in Path(tmp, 'bounded').glob('part_*.pt') if not p.name.endswith('.keys.pt'))
        assert len(parts) == 4, parts
        parts[0].with_name(parts[0].stem + '.keys.pt').unlink()          # simulate a first-version part
        f2 = EvalMemo('bounded', root=tmp, log=lambda m: None, flush_every=1).install()
        assert f2._part is None and len(f2.memo) == 4 and all(isinstance(v, Path) for v in f2.memo.values())
        try:
            again = []
            for _ in range(4):
                again.append(M.token_T_losses(tb, st2.W, st2.mu_c, st2.mu))
                assert f2._part is not None and len(f2._part) == 1          # exactly one saved part held
        finally:
            f2.uninstall()
        assert f2.stats == dict(reused=4, computed=0), f2.stats
        assert parts[0].with_name(parts[0].stem + '.keys.pt').exists()    # sidecar written on first index
        for x, y in zip(outs, again):
            assert all(torch.equal(x[k], y[k]) for k in x if isinstance(x[k], torch.Tensor))
        f2.clear(); assert not Path(tmp, 'bounded').exists()
    assert M.token_T_losses.__name__ == 'token_T_losses' and M.S_task_losses.__name__ == 'S_task_losses'
    print('eval memo selftest PASSED: restarted evaluation reuses saved per-batch outputs exactly; other inputs recompute',
          flush=True)
    print(f'init memo selftest PASSED on {device}: interrupted+resumed equals uninterrupted ' + ('bit for bit' if dev.type == 'cpu' else 'within the tested code\'s own GPU run-to-run scale, and an exact replay') + ' (3 reused, 5 computed); another state reuses nothing', flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', choices=['selftest'])
    ap.add_argument('--device', default='cpu')
    selftest(ap.parse_args().device)
