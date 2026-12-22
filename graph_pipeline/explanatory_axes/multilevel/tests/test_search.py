"""search.py (stage development_fit) on CPU without model passes: the queue as a function of saved results (B1 content
cells with the edge extension, B2 penalty coordinate descent and rule 7 stop against the incumbent, B3 doubling, B4 blocked
rows, B5 / B6 around the path winner, B7 continuation), the budget meter with reservations and its exhausted path, the
ledger, the job board's flock claims with two processes, and the B4 reason of a non-smoke generation."""
import json
import multiprocessing as mp
import os
import time
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault('CUDA_VISIBLE_DEVICES', '')
import numpy as np
import pandas as pd
import pytest

from explanatory_axes.multilevel import config as C, search as S, fit as F


# ------------------------------------------------------------------------------------------------------------ fakes
def true_S(cfg):
    """A deterministic synthetic selection S of a configuration: content improves with H, Q helps up to Q = 2 at small H,
    penalties have an interior optimum at lambda_a = 1e-2, lambda_q = 1e-1 and an edge optimum at lambda_B = 1e-1."""
    s = 1.0 / (1.0 + 0.05 * cfg.H)
    s -= 0.02 * min(cfg.Q, 2) - 0.004 * max(cfg.Q - 2, 0)
    s += 0.001 * abs(np.log10(max(cfg.lambda_a, 1e-9)) + 2.0)
    if cfg.Q:
        s += 0.001 * abs(np.log10(max(cfg.lambda_q, 1e-9)) + 1.0) - 0.0005 * min(cfg.lambda_B, 1.0)
    if cfg.reassign_positions:
        s += 0.01
    return float(s)


class FakeResults:
    """Finished records by configuration hash, per-capture S with a shared noise pattern (paired comparisons)."""

    def __init__(self, n=60, seconds=1.0):
        self.done, self.n, self.seconds = {}, n, seconds
        self.noise = np.random.default_rng(0).normal(0, 1e-4, n)

    def run(self, cfg, status='converged'):
        h = cfg.hash()
        self.done[h] = dict(hash=h, trial_status=status, converged=status == 'converged', passes=3,
                            gpu_seconds=self.seconds, T=1.0 / (1 + cfg.H), S=true_S(cfg), R_T=0.5, D_eval=1.0,
                            framing_baseline=0.2, captures_S=self.n, fit_reason=None, dir=None, evaluated=True)
        return self.done[h]

    def get(self, cfg):
        return self.done.get(cfg.hash())

    def running(self, h):
        return False

    def caps(self, rec):
        return pd.DataFrame(dict(capture_id=np.arange(self.n), group_id=np.arange(self.n) // 2,
                                 s=rec['S'] + self.noise))


def spec(**kw):
    out = dict(D=4096, H_start=8, Q_rungs=[0, 2, 4], ceiling=32, ceiling_source=dict(source='test'), B3_H=[8, 16, 32],
               B1_H=[8, 16, 32, 64], B4_blocked='test: geographic modules absent', budget_s=1e9, smoke=True)
    out.update(kw)
    return out


def drive(sp, res, max_rounds=5000, fail=None, one=False):
    """Run the planner to exhaustion, finishing the runnable entries with the fake results (one per round = a worker that
    re-plans before every claim)."""
    for _ in range(max_rounds):
        plan = S.Planner(sp, res, S.PathRule(None, res, reason='test: point rule'),
                         S.Budget(sp['budget_s'], res_spent(res))).run()
        todo = plan.runnable()
        if not todo:
            return plan
        for e in (todo[:1] if one else todo):
            res.run(e['cfg'], status='failed' if (fail and fail(e['cfg'])) else 'converged')
            res.block[e['hash']] = e['block']
    raise AssertionError('the queue did not finish')


def res_spent(res):
    out = {g: 0.0 for g in S.GROUPS}
    for h, r in res.done.items():
        out[S.GROUP_OF[res.block.get(h, 'B1')]] += r['gpu_seconds']
    return out


@pytest.fixture
def res():
    r = FakeResults()
    r.block = {}
    return r


# ------------------------------------------------------------------------------------------------------------ helpers
def test_helpers():
    assert S.matched_H(64, 4, 32768) == 65 and S.matched_H(4096, 64, 32768) == 4096 + 512 and S.matched_H(8, 2, 4096) == 9
    assert S.matched_H(16, 0, 4096) == 16
    assert S.edge_ext(1.0, S.LA_GRID) == 10.0 and S.edge_ext(1e-4, S.LA_GRID) == pytest.approx(1e-5)
    assert S.edge_ext(0.0, S.LB_GRID) is None and S.edge_ext(0.1, S.LB_GRID) == pytest.approx(1.0)
    assert S.edge_ext(1e-2, S.LA_GRID) is None
    assert S.geo_midpoints(8, [0, 4, 8, 16])[0] == [6, 11]
    m, na = S.geo_midpoints(2, [0, 2, 4])
    assert m == [3] and len(na) == 1
    assert S.doubling(8, 64) == [8, 16, 32, 64]
    c = S.cfg_of(16, 0, 0.1)
    assert c.init == 'closed_form' and c.lambda_q == 0.0 and c.lambda_B == 0.0 and c == c.canonical()
    assert S.cfg_of(16, 2).init == 'pca' and S.cfg_of(16, 2).lambda_q == 0.01
    assert S.n_par(64, 4, 32768) == 32768 * 64 + 64 * 64 * 4


# ------------------------------------------------------------------------------------------------------------ the queue
def test_queue_runs_every_block(res):
    plan = drive(spec(), res)
    df = plan.table()
    assert set(df['block']) >= {'B1', 'B2', 'B3', 'B4', 'B5', 'B6', 'B7'}
    assert not (df['status'] == 'waiting').any() and not (df['status'] == 'runnable').any()
    # B1: every H of the ladder has the 5-value lambda_a grid and the pseudoinverse control; edges extended only at edges
    b1 = df[df['kind'].isin(['content','content_pseudoinverse','content_edge'])]
    for H in (8, 16, 32, 64):
        g = b1[b1['H'] == H]
        assert set(np.round(g['lambda_a'], 8)) >= set(S.LA_GRID) | {0.0}
    for k, d in plan.decisions.items():
        if isinstance(k, tuple) and k[0] == 'content':
            assert d['lambda_a'] == pytest.approx(1e-2) and d['edge_extension'] is None
    # B2: penalty coordinate descent from .01, two cycles; lambda_B's best is the grid edge .1 -> one x10 extension
    b2 = plan.decisions['B2']
    assert [c['Q'] for c in b2['path']] == [2, 4]
    c2 = b2['path'][0]['cell']
    assert (c2['lambda_a'], c2['lambda_q']) == (pytest.approx(1e-2), pytest.approx(1e-1))
    assert c2['lambda_B'] == pytest.approx(1.0) and c2['edges'] == {'lambda_B': 'edge unresolved'}
    assert 12 <= c2['settings'] <= 23
    # rule 7 against the incumbent: Q = 2 passes against Q = 0, Q = 4 fails against Q = 2 (the incumbent)
    assert b2['path'][0]['passed'] and not b2['path'][1]['passed'] and b2['Q_inc'] == 2
    # reassigned and parameter-matched controls of each Q rung
    kinds = df.groupby('kind').size()
    assert kinds['reassigned'] >= 2 and kinds['matched'] >= 2
    assert ((df['kind'] == 'reassigned') & (df['reassign_positions'] == True)).sum() == kinds['reassigned']   # noqa: E712
    # B3: (16, Q_inc) and (32, Q_inc) cells with the retest against Q = 0
    assert [c['H'] for c in plan.decisions['B3']['cells']] == [16, 32]
    assert all(c['retest_against_Q0'] is not None for c in plan.decisions['B3']['cells'])
    # B4: blocked rows only, with the reason
    b4 = df[df['block'] == 'B4']
    assert len(b4) >= 9 and b4['status'].str.startswith('blocked: test').all() and b4['hash'].isna().all()
    # path winner at the highest completed capacity; B5 challengers and B6 sensitivities around it
    w = plan.decisions['winner']
    assert w['H'] == 32 and w['Q'] == 2
    assert set(plan.decisions['B5']) == {'2H_0', '2H_Q', 'H_nextQ'}
    b6 = df[df['block'] == 'B6']
    assert (b6['kind'] == 'sensitivity').all() and (b6['status'] == 'not applicable').any()
    assert set(np.round(b6.loc[b6['note'] == 'lambda_a x0.5', 'lambda_a'], 8)) == {0.005}
    # B7 continues the doubling beyond the ceiling up to the atom dimension
    assert [c['H'] for c in plan.decisions['B7']['cells']] == [64, 128, 256, 512, 1024, 2048, 4096]
    # every trial hash appears once
    h = df['hash'].dropna()
    assert h.is_unique


def test_q_stop_after_two_failures(res, monkeypatch):
    sp = spec(Q_rungs=[0, 2, 4, 8, 16], B3_H=[8], ceiling=8, B1_H=[8, 16])
    monkeypatch.setattr(sys_modules_true_S(), 'true_S', lambda cfg: 0.5 + 0.001 * cfg.Q + (0.01 if cfg.reassign_positions else 0))
    plan = drive(sp, res)
    b2 = plan.decisions['B2']
    assert [c['Q'] for c in b2['path']] == [2, 4] and b2['Q_inc'] == 0
    df = plan.table()
    stop = df[(df['block'] == 'B2') & df['status'].str.startswith('not run: rule 7')]
    assert sorted(stop['Q'].tolist()) == [8, 16]


def sys_modules_true_S():
    import sys
    return sys.modules[__name__]


def test_failed_trials_are_kept_and_skipped(res):
    plan = drive(spec(B7=None), res, fail=lambda c: c.Q == 2 and c.lambda_q == 1.0)
    df = plan.table()
    f = df[df['status'] == 'failed']
    assert len(f) >= 1 and (f['lambda_q'] == 1.0).all()
    assert plan.decisions['B2']['path'][0]['cell']['lambda_q'] != 1.0


def test_budget_exhausted_path(res):
    """A deliberately small budget: launches stop at the boundary and every unrun entry is recorded unsearched."""
    sp = spec(budget_s=30.0)
    plan = drive(sp, res, one=True)
    df = plan.table()
    spent = sum(r['gpu_seconds'] for r in res.done.values())
    assert spent <= 30.0 + 2.0                              # at most the active fits beyond the boundary
    uns = df[df['status'].str.startswith('unsearched')]
    assert len(uns) > 0 and not (df['status'] == 'runnable').any()
    assert uns['status'].str.contains('budget|reservation').all()
    # the B1-B3 reservation (55 %) stops the ladder first
    b = S.Budget(30.0, res_spent(res))
    al = b.allowances({'B1-B3'}, {'B4'})
    assert al['B1-B3'] == pytest.approx(0.55 * 30.0) and b.held == pytest.approx(0.25 * 30.0)


def test_budget_allowances_roll_forward():
    b = S.Budget(100.0, {'B1-B3': 40.0})
    al = b.allowances({'B1-B3'}, {'B4'})
    # B1-B3 used 40 of 55: 15 rolls through the blocked B4 (which holds its own 25) into B5
    assert al['B4'] == pytest.approx(25 + 15) and al['B5'] == pytest.approx(12 + 15) and b.held == pytest.approx(25)
    assert al['B7'] == pytest.approx(100 - 25 - 40)
    ok, why = b.can_launch('B5', {'B1-B3'}, {'B4'})
    assert ok
    b2 = S.Budget(100.0, {'B1-B3': 56.0})
    assert b2.can_launch('B1-B3', set(), set()) == (False, 'reservation B1-B3')
    b3 = S.Budget(100.0, {'B1-B3': 50.0, 'B5': 30.0})
    assert b3.can_launch('B7', {'B1-B3', 'B5', 'B6'}, {'B4'}) == (False, 'budget')


def test_ledger_is_written_atomically(tmp_path, res):
    plan = drive(spec(), res)
    store = SimpleNamespace(path=lambda kind, *p: _mk(tmp_path.joinpath(*p)), gen=SimpleNamespace(smoke=True, name='t'))
    df = S.write_ledger(store, plan, S.Budget(1e9, res_spent(res)))
    d = tmp_path / 'search'
    back = pd.read_parquet(d / 'ledger.parquet')
    assert list(back.columns) == S.LEDGER_COLUMNS and len(back) == len(df)
    assert not (d / 'ledger.parquet.tmp').exists()
    b = json.loads((d / 'budget.json').read_text())
    assert b['budget_s'] == 1e9 and 'B4' in b['blocked_groups']
    s = json.loads((d / 'search.json').read_text())
    assert s['decisions']['B2']['Q_inc'] == 2 and 'winner' in s['decisions']


def _mk(p):
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


# ------------------------------------------------------------------------------------------------------------ job board
def _worker(root, hashes, out, hold):
    store = SimpleNamespace(path=lambda kind, *p: _mk(Path(root).joinpath(*p)))
    mine = []
    pending = list(hashes)
    while pending:
        progressed = False
        for h in list(pending):
            done = Path(root) / 'done' / h
            if done.exists():
                pending.remove(h)
                progressed = True
                continue
            with S.claim(store, h) as got:
                if not got:
                    continue
                if done.exists():                         # finished by the other process since the scan
                    pending.remove(h)
                    progressed = True
                    continue
                time.sleep(hold)                          # the trial
                _mk(done).write_text(str(os.getpid()))
                mine.append(h)
                pending.remove(h)
                progressed = True
                break
        if not progressed:
            time.sleep(0.01)
    Path(out).write_text(json.dumps(mine))


def test_two_processes_claim_disjoint_trials(tmp_path):
    hashes = [f'{i:064x}' for i in range(24)]
    ctx = mp.get_context('spawn')
    ps = [ctx.Process(target=_worker, args=(str(tmp_path), hashes, str(tmp_path / f'w{k}.json'), 0.05)) for k in range(2)]
    for p in ps:
        p.start()
    for p in ps:
        p.join(60)
        assert p.exitcode == 0
    a, b = (set(json.loads((tmp_path / f'w{k}.json').read_text())) for k in range(2))
    assert a.isdisjoint(b) and a | b == set(hashes) and a and b


def test_claim_is_exclusive_while_held(tmp_path):
    store = SimpleNamespace(path=lambda kind, *p: _mk(tmp_path.joinpath(*p)))
    h = 'a' * 64
    with S.claim(store, h) as got:
        assert got
        # a second open file description of the same claim (another process would see the same) is refused
        import fcntl
        with open(tmp_path / 'search' / 'claims' / f'{h}.lock', 'a') as f:
            with pytest.raises(BlockingIOError):
                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
    with S.claim(store, h) as got:
        assert got


# ------------------------------------------------------------------------------------------------------------ gates
def test_b4_reason_production_is_pending(tmp_path):
    """The visual blocks need no amended item; in a non-smoke generation B4 is recorded blocked by the pending geographic
    items (AmendmentPending caught, never raised), and nothing is written by computing the reason."""
    from .test_evaluate import production_store
    st = production_store(tmp_path)
    before = sorted(p.name for p in (tmp_path / 'o').rglob('*'))
    used = dict(C._AMENDMENTS_USED)
    r = S.b4_reason(st)
    assert r.startswith('amendment pending') and 'shrinkage_vs_geographic_weight' in r
    assert sorted(p.name for p in (tmp_path / 'o').rglob('*')) == before
    assert C._AMENDMENTS_USED == used                       # a probe records no amendment mode
    with pytest.raises(C.AmendmentPending):
        C.require_amendment('shrinkage_vs_geographic_weight', st.gen)


def test_b4_reason_smoke_names_the_missing_delegation(tmp_path):
    from .test_evaluate import make_store
    st = make_store(tmp_path)
    r = S.b4_reason(st)
    assert ('joint.py' in r) or ('run_head_screen' in r) or ('not wired' in r)


def test_reservation_stop_then_later_blocks_take_over(res):
    """B1-B3 stops at its 55 % reservation inside the B3 ladder; B5 / B7 (own allowances) take over the unsearched cells
    (ids §5.3 B7 "resume B3 at higher H"), and the journal-style charging follows the block that ran them."""
    sp = spec(budget_s=100.0)
    plan = drive(sp, res, one=True)
    df = plan.table()
    b3 = set(df.loc[(df['block'] == 'B3') & df['hash'].notna(), 'hash'])
    took = {h for h in b3 if res.block.get(h) in ('B5', 'B7')}     # queued in B3, run (and charged) by a later block
    assert took and plan.decisions['B7']['resumed_B3']
    sp_ = res_spent(res)
    assert sp_['B1-B3'] <= 0.55 * 100 + 1.0 and (sp_['B5'] + sp_['B7']) > 0
    assert sum(sp_.values()) <= 100.0 - 0.25 * 100 + 1.0      # B4's reservation is held while B4 is blocked
    assert not (df['status'] == 'runnable').any()
