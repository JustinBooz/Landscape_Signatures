"""Development search of the multilevel axes (stage `development_fit`; generation mlaxes_20261002): the trial queue B1-B7 of
the visual path (beta = 0), worked trial by trial from a flock job board by one or two processes (one per card), with the
GPU-seconds budget meter, an atomic ledger and exact resume.

Sources: "amendment" v2/multilevel_axis_amendment_20261002.md §3, §5 (governs); "contract" v2/multilevel_axis_implementation_
20261002.md (readings R11, R13, R15, R23, R24, R36, R37, R38, R61, R76 of config.READINGS); "spec"
v2/multilevel_axis_model_design_20261001.md §7; "ids" design_notes_20261002/identity_partition_selection_design.md §5.3-5.5.

Queue (ids §5.3 with the contract's corrections and the amendment's order, §5 steps 2-5; all on the development stream,
evaluated on selection):
  B1  content controls (Order step 1): the closed-form Q = 0, alpha = 0 model at every H of the search ladder, on the
      lambda_a grid plus the ridge-zero pseudoinverse control (R34) and one x10 edge extension of the best grid value; the
      mu_c and mu baselines are the constant controls every evaluation stores (d1, s0; d0).
  B2  Q rungs at the starting H (Order step 2): each Q > 0 rung with the penalty coordinate descent (R37: start 0.01, sweep
      lambda_a, lambda_q, lambda_B over their grids, two cycles, one x10 edge extension after cycle 2, an extension that wins
      is adopted and flagged "edge unresolved"), its position-reassigned control (R23) and its parameter-matched Q = 0
      control H' = H + ceil(64 H Q / D) (R24; = ceil(HQ/512) at D = 32,768); each rung is tested against the INCUMBENT rung
      (R24); stop after two consecutive failures (spec §7 rule 7).
  B3  H doubling (Order step 3): (H, Q_inc) with its penalty search, reassigned and parameter-matched controls, for H = 2 H_0,
      4 H_0, ... up to the ceiling; the incumbent Q retested against (H, 0) (recorded; the path keeps Q_inc).
  B4  geographic heads and joint candidates (amendment §5 steps 3-4): head screening of all octave lengths on the full-fit
      cached statistics with beta = 0 W / B frozen; joint alpha in {.25, .5, 1} x beta in {.1, 1, 10} as a sequential
      comparison with beta = 0 controls and the alpha = 0 post-hoc control. Gated by the two geographic amendments and
      delegated to geo_heads / joint (another builder's modules): every entry is recorded "blocked: <reason>" until both
      the gates and the delegation entry point exist; a rerun of the stage picks them up.
  B5  challengers around the path winner (Order step 5): (2 H_w, 0), (2 H_w, Q*) and (H_w, next Q).
  B6  factor-of-two sensitivities of the path winner, report-only (R38): each penalty x1/2 and x2, Q at the geometric
      midpoints to its neighbouring rungs (rounded); alpha midpoints are not applicable at alpha* = 0.
  B7  continuation while budget remains: H doubling beyond the ceiling with the incumbent Q (up to the atom dimension).

Path decisions (rule 7's incumbent, the B5 / B6 path winner) are functions of saved per-capture selection losses. They use
the frozen block design and the paired block bootstrap of evaluate.py when its amended item is available (smoke; production
once certified): a rung passes when the primary (descriptive when inference is unresolved) 95 % envelope of S(incumbent) -
S(rung) lies above zero. Without the item (production before certification) the path uses the point estimate (delta > 0)
and says so in every row; select re-applies the registered rules to the saved losses and lists any rung the path did not
visit as unsearched. The visual blocks need no amended item (amendment §5 step 2: "beta = 0 fits can start as soon as this
path and its evaluation/driver are ready").

Budget (R15): GPU-seconds of trial fits and evaluations (each trial's meter) summed over cards, journalled per completed
run; reservations of ids §5.5 as scheduling parameters (B1-B3 55 %, B4 25 %, B5 12 %, B6 8 %, B7 the rest), unused
allowance of a finished block rolls forward, a blocked block holds its own reservation. At the boundary the active fit
finishes and nothing further is launched; every unrun entry is recorded "unsearched (budget)" (or "(reservation <block>)").

Job board: claims are exclusive flocks on <out>/search/claims/<hash>.lock held while a trial runs (a dead process releases
its claim; its trial resumes from its checkpoint). Every process recomputes the plan from the saved trial records before each
claim, so two processes agree on the queue and claim disjoint trials. The ledger <out>/search/ledger.parquet is rewritten
atomically (under a lock) after every trial; budget.json and journal.jsonl beside it.

Entry points: `run_development_fit(store, args)` (cli.py; the coordinator: works the queue, waits for the other process's
running trials, writes the receipt), `run_worker(store, args)` (a second card: `python -m explanatory_axes.multilevel.search
worker --gen ... --device cuda --card N`, no stage lock and no receipt).
"""
from __future__ import annotations
from dataclasses import replace
import argparse
import contextlib
import fcntl
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

from . import config as C
from . import evaluate as EV
from . import fit as F
from .store import StageRefused, require, log, atomic_json, clean, rss_gb, fast_identity

STAGE = 'development_fit'
CON = C.CONTRACT
LA_GRID = [float(x) for x in CON['lambda_a_grid']['value']]
LQ_GRID = [float(x) for x in CON['lambda_q_grid']['value']]
LB_GRID = [float(x) for x in CON['lambda_B_grid']['value']]
PEN0 = {k: float(v) for k, v in CON['penalty_start']['value'].items()}
Q_STOP = int(CON['Q_stop_failures']['value'])
ALPHA_JOINT = [float(x) for x in CON['alpha_joint_grid']['value']]
BETA_GRID = [float(x) for x in CON['beta_grid']['value']]
GROUPS = ('B1-B3', 'B4', 'B5', 'B6', 'B7')                   # reservation groups in queue order (ids §5.5)
GROUP_OF = dict(B1='B1-B3', B2='B1-B3', B3='B1-B3', B4='B4', B5='B5', B6='B6', B7='B7')
RESERVATION = {'B1-B3': 0.80, 'B4': 0.0, 'B5': 0.12, 'B6': 0.08, 'B7': 0.0}  # B4 now has its own geographic tranche
SMOKE_BUDGET_S = 900.0          # smoke scaling of the 12 GPU-hour budget (seconds; CPU)
POLL_S = dict(smoke=0.5, production=20.0)
PATH_PURPOSE = 'search-path'    # resample vectors of the path comparisons (store.stream; shared by both models)
EDGE = 10.0
LEDGER_COLUMNS = ['order', 'block', 'kind', 'hash', 'status', 'H', 'Q', 'alpha', 'beta', 'lambda_a', 'lambda_q', 'lambda_B',
                  'lambda_f', 'reassign_positions', 'init', 'stream', 'trial_status', 'converged', 'passes', 'gpu_seconds',
                  'T', 'S', 'R_T', 'D_eval', 'framing_baseline', 'captures_S', 'fit_reason', 'decision', 'note']


# ============================================================================================================ configurations
def cfg_of(H, Q=0, lambda_a=None, lambda_q=None, lambda_B=None, alpha=0.0, reassign=False, stream='dev'):
    """The canonical TrialConfig of a visual development trial (fit.TrialConfig.canonical: Q = 0 drops lambda_q, lambda_B and
    the seed and is the closed form at alpha = 0)."""
    la = PEN0['lambda_a'] if lambda_a is None else lambda_a
    lq = PEN0['lambda_q'] if lambda_q is None else lambda_q
    lb = PEN0['lambda_B'] if lambda_B is None else lambda_B
    init = 'closed_form' if (Q == 0 and alpha == 0.0) else 'pca'
    return F.TrialConfig(stream=stream, H=int(H), Q=int(Q), alpha=float(alpha), lambda_a=float(la), lambda_q=float(lq),
                         lambda_B=float(lb), init=init, reassign_positions=bool(reassign)).canonical()


def matched_H(H, Q, D):
    """Parameter-matched Q = 0 capacity (R24): H' = H + ceil(64 H Q / D) (n_par = D H + 64 H Q; = ceil(HQ/512) at 32,768)."""
    return int(H + math.ceil(64 * H * Q / D)) if Q > 0 else int(H)


def n_par(H, Q, D, heads_params=0):
    """Fitted decoder / field / head parameters (spec §7 rule 2; ids §5.6): D H + 64 H Q + sum_b M_b (H + Q)."""
    return int(D * H + 64 * H * Q + heads_params)


def doubling(start, stop):
    out, h = [], int(start)
    while h <= stop:
        out.append(h)
        h *= 2
    return out


def edge_ext(value, grid):
    """One x10 extension of a best value at a grid edge (R37); None inside the grid; lambda_B = 0 has no lower extension."""
    lo, hi = min(grid), max(grid)
    if value == hi:
        return value * EDGE
    if value == lo and lo > 0:
        return value / EDGE
    return None


def geo_midpoints(q, rungs):
    """Q at the geometric midpoints to its neighbouring rungs (R38), rounded to the nearest integer; a neighbour at 0 has no
    geometric midpoint (recorded as not applicable)."""
    rs = sorted(set(int(r) for r in rungs))
    out, na = [], []
    if q not in rs:
        return out, ['Q* not on the rung list']
    i = rs.index(q)
    for j in (i - 1, i + 1):
        if 0 <= j < len(rs):
            if rs[j] == 0 or q == 0:
                na.append(f'midpoint of {q} and {rs[j]} undefined (geometric mean with 0)')
            else:
                m = int(round(math.sqrt(q * rs[j])))
                if m not in (q, rs[j]):
                    out.append(m)
    return out, na


# ============================================================================================================ results
def summary_of(done):
    """Ledger numbers of a finished trial record (done.json with its selection evaluation)."""
    ev = (done.get('eval') or {}).get('selection') or {}
    return dict(hash=done['hash'], trial_status=done['status'], converged=bool(done.get('converged')),
                passes=done.get('passes'), gpu_seconds=float(done.get('gpu_seconds') or 0.0), T=ev.get('T'), S=ev.get('S'),
                R_T=ev.get('R_T'), D_eval=ev.get('D_eval'), framing_baseline=ev.get('framing_baseline'),
                captures_S=ev.get('captures_S'), fit_reason=done.get('reason'), dir=done.get('dir'),
                evaluated='selection' in (done.get('eval') or {}))


class StoreResults:
    """Finished trial records of a generation (fit.trial_record: same configuration hash, same code, state present) and the
    claims of live processes (flock probes)."""

    def __init__(self, store):
        self.store = store
        self.claims = search_dir(store) / 'claims'
        self.claims.mkdir(parents=True, exist_ok=True)
        self._caps = {}

    def get(self, cfg):
        done = F.trial_record(self.store, cfg)
        if done is None:
            return None
        if done['status'] != 'failed' and 'selection' not in (done.get('eval') or {}):
            return None                                   # fitted, not yet evaluated: the trial is resumed by its runner
        return summary_of(dict(done, dir=str(F.trial_dir(self.store, cfg))))

    def running(self, h):
        p = self.claims / f'{h}.lock'
        if not p.exists():
            return False
        with open(p, 'a') as f:
            try:
                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                return True
            fcntl.flock(f, fcntl.LOCK_UN)
        return False

    def caps(self, rec):
        """Per-capture selection losses of a finished trial (capture_id, group_id, s, t)."""
        key = rec['hash']
        if key not in self._caps:
            self._caps[key] = EV.load_capture_losses(Path(rec['dir']) / 'losses', 'selection', reference=False)
        return self._caps[key]


class PathRule:
    """Path comparisons on saved per-capture selection S (rule 7's incumbent; the path winner's one-SE envelope): the paired
    block bootstrap on the frozen block design when its amended item is available, else the point estimate (recorded)."""

    def __init__(self, store, results, design=None, reason=None):
        self.store, self.results = store, results
        self.design, self.reason = design, reason
        if design is None and reason is None and store is not None:
            try:
                self.design = EV.block_design(store)
            except C.AmendmentPending as e:
                self.reason = f'block design gated (AmendmentPending: {e}); path by the point estimate'
            except StageRefused as e:
                self.reason = f'block design unavailable ({e}); path by the point estimate'
        self.rule = 'paired block bootstrap (primary B envelope; descriptive when inference is unresolved)' \
            if self.design is not None else 'point estimate of the paired S gain (delta > 0)'
        self._memo = {}

    def describe(self):
        return dict(rule=self.rule, reason=self.reason,
                    design=None if self.design is None else self.design.describe())

    def compare(self, cand, comp):
        """Paired S gain of `cand` over `comp` (positive = cand predicts better): dict(passed, delta, lo, hi, se, status)."""
        key = (cand['hash'], comp['hash'])
        if key in self._memo:
            return self._memo[key]
        a, b = self.results.caps(cand), self.results.caps(comp)
        require(np.array_equal(a['capture_id'].to_numpy(), b['capture_id'].to_numpy()), 'path comparison: captures differ')
        sa, sb = a['s'].to_numpy(np.float64), b['s'].to_numpy(np.float64)
        ok = np.isfinite(sa) & np.isfinite(sb)
        delta = float((sb[ok] - sa[ok]).mean()) if ok.any() else float('nan')
        out = dict(delta=delta, lo=None, hi=None, se=None, status=None, rule=self.rule, n_captures=int(ok.sum()))
        if self.design is not None:
            pb = EV.paired_bootstrap(sa, sb, a['group_id'].to_numpy(np.int64), self.design, purpose=PATH_PURPOSE)
            out.update(lo=pb['lo'], hi=pb['hi'], se=pb['se'], status=pb['inference_status'])
            primary_ok=pb['inference_status'] in (EV.STATUS_ELIGIBLE,EV.STATUS_REGISTERED_SCALE)
            out['passed'] = bool(pb['lo'] is not None and pb['lo'] > 0.0 and primary_ok)
            out['advance'] = out['passed'] if primary_ok else bool(delta > 0)
            out['descriptive_only'] = not primary_ok
        else:
            out['passed'] = False
            out['advance'] = bool(np.isfinite(delta) and delta > 0.0)
            out['descriptive_only'] = True
        self._memo[key] = out
        return out


# ============================================================================================================ budget
class Budget:
    """Spent GPU-seconds by reservation group (journal) and the launch allowance of each group (ids §5.5): allowance =
    reservation + roll-forward of finished groups' unused allowance; a blocked group holds its own reservation."""

    def __init__(self, total_s, spent):
        self.total = float(total_s)
        self.spent = {g: float(spent.get(g, 0.0)) for g in GROUPS}

    @property
    def spent_total(self):
        return float(sum(self.spent.values()))

    def allowances(self, finished, blocked):
        out, carry, held = {}, 0.0, 0.0
        for g in GROUPS:
            if g == 'B7':
                out[g] = self.total - held - sum(self.spent[x] for x in GROUPS if x != 'B7')
                continue
            a = RESERVATION[g] * self.total + carry
            out[g] = a
            if g in blocked:
                held += max(0.0, RESERVATION[g] * self.total - self.spent[g])
                carry = a - RESERVATION[g] * self.total            # its own reservation stays; the roll-in passes on
            elif g in finished:
                carry = a - self.spent[g]
            else:
                carry = 0.0
        self.held = held
        return out

    def can_launch(self, group, finished, blocked):
        al = self.allowances(finished, blocked)
        if self.spent_total >= self.total - self.held:
            return False, 'budget'
        if self.spent[group] >= al[group]:
            return False, f'reservation {group}'
        return True, None


# ============================================================================================================ the planner
class _Wait(Exception):
    """A decision needs a result that is not available yet (running or runnable)."""


class Planner:
    """The queue as a deterministic function of the saved trial records: entries with their status ('done', 'failed',
    'runnable', 'running', 'waiting', 'blocked: ...', 'unsearched (...)', 'not run: ...'). `results` gives finished
    records (get(cfg)), live claims (running(hash)) and per-capture losses; `rule` the path comparisons; `budget` the
    launch allowances."""

    def __init__(self, spec, results, rule, budget):
        self.spec, self.results, self.rule, self.budget = spec, results, rule, budget
        self.entries, self.index, self.decisions = [], {}, {}
        self.finished_groups, self.blocked_groups = set(), set()
        self.stopped = {}

    # ---- entries
    def add(self, block, kind, cfg, note=None):
        """Register a trial entry; returns its finished record or None (not available)."""
        h = cfg.hash()
        if h in self.index:
            e = self.entries[self.index[h]]
            if e.get('rec') is not None:
                return e['rec']
            if e['status'].startswith('unsearched') and GROUP_OF[block] != GROUP_OF[e['block']]:
                ok, why = self.budget.can_launch(GROUP_OF[block], self.finished_groups, self.blocked_groups)
                if ok:                                     # a later block takes over an entry its own block could not run
                    e['note'] = f"{e.get('note') or ''} (queued in {e['block']}, {e['status']} there; taken over by " \
                                f"{block})".strip()
                    e['block'], e['kind'] = block, kind
                    e['status'] = 'running' if self.results.running(h) else 'runnable'
            return None
        rec = self.results.get(cfg)
        e = dict(order=len(self.entries), block=block, kind=kind, hash=h, cfg=cfg, note=note, rec=rec)
        if rec is not None:
            e['status'] = 'failed' if rec['trial_status'] == 'failed' else 'done'
        elif self.results.running(h):
            e['status'] = 'running'
        else:
            ok, why = self.budget.can_launch(GROUP_OF[block], self.finished_groups, self.blocked_groups)
            e['status'] = 'runnable' if ok else f'unsearched ({why})'
            if not ok:
                self.stopped[GROUP_OF[block]] = why
        self.index[h] = len(self.entries)
        self.entries.append(e)
        return rec

    def row(self, block, kind, status, note=None, **fields):
        """A queue entry without a trial (blocked, not applicable, unsearched cells)."""
        self.entries.append(dict(order=len(self.entries), block=block, kind=kind, hash=None, cfg=None, status=status,
                                 note=note, rec=None, **fields))

    def pending(self, hashes):
        """True if any of these entries can still finish (runnable or running): the decision waits."""
        return any(self.entries[self.index[h]]['status'] in ('runnable', 'running') for h in hashes if h in self.index)

    @staticmethod
    def valid(rec):
        return rec is not None and rec['trial_status'] == 'converged' and rec.get('S') is not None

    # ---- cells
    def content_cell(self, H, block):
        """Q = 0 cell at H (B1): the lambda_a grid, the pseudoinverse control and one edge extension; the representative is
        the minimum-S grid (or extension) value. Returns (representative record or None, info)."""
        recs = {la: self.add(block, 'content', cfg_of(H, 0, la)) for la in LA_GRID}
        self.add(block, 'content_pseudoinverse', cfg_of(H, 0, 0.0), note='ridge-zero pseudoinverse control (R34)')
        if any(r is None for r in recs.values()):
            if self.pending([cfg_of(H, 0, la).hash() for la in LA_GRID]):
                raise _Wait(f'content cell H={H}')
        ok = {la: r for la, r in recs.items() if self.valid(r)}
        if not ok:
            return None, dict(H=H, Q=0, status='unsearched')
        best = min(ok, key=lambda la: (ok[la]['S'], la))
        ext = edge_ext(best, LA_GRID)
        info = dict(H=H, Q=0, lambda_a=best, edge_extension=ext, edge_unresolved=False,
                    incomplete=len(ok) < len(LA_GRID))
        if ext is not None:
            r = self.add(block, 'content_edge', cfg_of(H, 0, ext), note='one x10 edge extension (R37)')
            if r is None and self.pending([cfg_of(H, 0, ext).hash()]):
                raise _Wait(f'content edge H={H}')
            if self.valid(r) and r['S'] < ok[best]['S']:
                best, info['edge_unresolved'] = ext, True
                ok[ext] = r
        info['lambda_a'] = best
        return ok[best], info

    def penalty_cell(self, H, Q, block, start=None):
        """Penalty coordinate descent of an alpha = 0 cell with Q > 0 (R37; ids §5.4): start lambda_a = lambda_q = lambda_B =
        .01; cycles 1 and 2 sweep lambda_a, lambda_q, lambda_B over their grids with the others fixed, adopting the minimum
        selection S (T is the PCA's at alpha = 0 whatever the penalties); after cycle 2 one x10 extension per coordinate at
        a grid edge (adopted and flagged "edge unresolved" when it wins). An interrupted search keeps its best completed
        setting, flagged incomplete. Returns (representative record or None, info)."""
        cur = dict(PEN0 if start is None else start)
        seen, incomplete = {}, False
        grids = (('lambda_a', LA_GRID), ('lambda_q', LQ_GRID), ('lambda_B', LB_GRID))

        def key(p):
            return (p['lambda_a'], p['lambda_q'], p['lambda_B'])

        for cycle in (1, 2):
            for coord, grid in grids:
                cand = {}
                for v in grid:
                    p = dict(cur, **{coord: v})
                    c = cfg_of(H, Q, **p)
                    r = self.add(block, 'cell', c, note=f'cycle {cycle} sweep {coord}')
                    cand[v] = (r, c)
                    if self.valid(r):
                        seen[key(p)] = r
                if any(r is None for r, _ in cand.values()):
                    if self.pending([c.hash() for _, c in cand.values()]):
                        raise _Wait(f'cell ({H}, {Q}) cycle {cycle} {coord}')
                    incomplete = True
                ok = {v: r for v, (r, _) in cand.items() if self.valid(r)}
                if not ok:
                    return self._cell_end(H, Q, cur, seen, incomplete=True)
                cur[coord] = min(ok, key=lambda v: (ok[v]['S'], v))
        edge = {}
        for coord, grid in grids:
            ext = edge_ext(cur[coord], grid)
            if ext is None:
                continue
            p = dict(cur, **{coord: ext})
            c = cfg_of(H, Q, **p)
            r = self.add(block, 'cell_edge', c, note=f'edge extension {coord} (R37)')
            if r is None:
                if self.pending([c.hash()]):
                    raise _Wait(f'cell ({H}, {Q}) edge {coord}')
                incomplete = True
                continue
            if self.valid(r):
                seen[key(p)] = r
                if r['S'] < seen[key(cur)]['S']:
                    cur = p
                    edge[coord] = 'edge unresolved'
        return self._cell_end(H, Q, cur, seen, incomplete, edge)

    def _cell_end(self, H, Q, cur, seen, incomplete, edge=None):
        if not seen:
            return None, dict(H=H, Q=Q, status='unsearched')
        k = (cur['lambda_a'], cur['lambda_q'], cur['lambda_B'])
        if k not in seen:                               # interrupted: the best completed setting
            k = min(seen, key=lambda x: (seen[x]['S'], x))
        rep = seen[k]
        return rep, dict(H=H, Q=Q, lambda_a=k[0], lambda_q=k[1], lambda_B=k[2], incomplete=bool(incomplete),
                         edges=edge or {}, settings=len(seen))

    def controls(self, rep, info, block):
        """The position-reassigned control (R23) and the parameter-matched Q = 0 control (R24) of a cell representative."""
        H, Q = info['H'], info['Q']
        if Q == 0:
            return
        self.add(block, 'reassigned', cfg_of(H, Q, info['lambda_a'], info['lambda_q'], info['lambda_B'], reassign=True),
                 note='same-capacity control with cell positions reassigned (R23)')
        Hm = matched_H(H, Q, self.spec['D'])
        if Hm <= self.spec['D']:
            la0 = self.decisions.get(('content', H), {}).get('lambda_a', PEN0['lambda_a'])
            self.add(block, 'matched', cfg_of(Hm, 0, la0),
                     note=f'parameter-matched Q = 0 control H\' = {Hm} at the (H, 0) cell lambda_a (R24)')

    # ---- the queue
    def run(self):
        sp = self.spec
        try:
            self._adequate_first()
            self._b1()
            self._b2()
            self._b3()
            # Remaining content comparisons follow the first configuration path.
            for H in self.spec['B1_H']:
                self._content(H, 'B1')
            self.finished_groups.add('B1-B3')
            self._b4()
            win = self._winner()
            self._visual_joint(win)
            self._b5(win)
            self.finished_groups.add('B5')
            self._b6(win)
            self.finished_groups.add('B6')
            self._b7()
        except _Wait as w:
            self.row('-', 'waiting', 'waiting', note=f'later entries wait for: {w}')
        return self

    def _adequate_first(self):
        """Measured target capacity before low-H exhaustive tuning; same 12-hour budget."""
        H=self.spec['ceiling'];H0=self.spec['H_start']
        if H<=H0:return
        content=self.add('B3','adequate_priority',cfg_of(H),note='measured fidelity capacity; scheduling priority')
        seeds=[]
        for q in self.spec['Q_rungs']:
            if not q:continue
            cfg=cfg_of(H0,q);rec=self.results.get(cfg)
            if self.valid(rec):seeds.append((rec['S'],q,cfg))
        seeds.sort(key=lambda x:(x[0],x[1]))
        selected=None
        for _,q,seed in seeds:
            cfg=replace(seed,H=H).canonical()
            rec=self.add('B3','adequate_priority',cfg,note='configuration seed ranked by completed starting-H S; no low-H exhaustive grid')
            if rec is None and self.pending([cfg.hash()]):raise _Wait('adequate-capacity configuration')
            if self.valid(rec):selected=rec;break
        if content is None and self.pending([cfg_of(H).hash()]):raise _Wait('adequate-capacity content control')
        self.decisions['adequate_priority']=dict(H=H,content=None if content is None else content['hash'],
            configuration=None if selected is None else selected['hash'],
            incomplete=not(self.valid(content) and selected is not None))

    def _b1(self):
        for H in [self.spec['H_start']]:
            try:
                rep, info = self.content_cell(H, 'B1')
            except _Wait:
                continue                                   # B1 cells are independent; their decisions are read later
            self.decisions[('content', H)] = dict(info, hash=None if rep is None else rep['hash'])

    def _content(self, H, block):
        if ('content', H) not in self.decisions:
            rep, info = self.content_cell(H, block)
            self.decisions[('content', H)] = dict(info, hash=None if rep is None else rep['hash'])
        d = self.decisions[('content', H)]
        if d.get('hash') is None:
            return None, d
        return self.entries[self.index[d['hash']]]['rec'], d

    def _b2(self):
        sp = self.spec
        H0 = sp['H_start']
        inc, inc_info = self._content(H0, 'B1')
        if inc is None:
            raise _Wait(f'the Q = 0 control at H = {H0}')
        path, fails = [], 0
        rungs = [q for q in sp['Q_rungs'] if q > 0]
        q_inc = 0
        for i, Q in enumerate(rungs):
            rep, info = self.penalty_cell(H0, Q, 'B2')
            if rep is None:
                path.append(dict(Q=Q, status=info.get('status', 'unsearched')))
                if 'B1-B3' not in self.stopped:
                    self.row('B2','cell','incomplete: no converged fit',H=H0,Q=Q,
                             note='Numerical failure is not a Q-step scientific failure; continue later rungs')
                    continue
                why = self.stopped.get('B1-B3', 'budget')
                for Q2 in rungs[i + 1:]:
                    self.row('B2', 'cell', f'unsearched ({why})', H=H0, Q=Q2,
                             note=f'the path stopped at the unsearched rung Q = {Q}')
                break
            self.controls(rep, info, 'B2')
            t = self.rule.compare(rep, inc)
            passed = t.get('advance', t['passed'])
            path.append(dict(Q=Q, rep=rep['hash'], incumbent=inc['hash'], test=t, passed=passed, cell=info))
            if passed:
                inc, inc_info, q_inc, fails = rep, info, Q, 0
            else:
                fails += 1
                if fails >= Q_STOP:
                    for Q2 in rungs[i + 1:]:
                        self.row('B2', 'cell', f'not run: rule 7 stop after {Q_STOP} consecutive failures', H=H0, Q=Q2)
                    break
        self.decisions['B2'] = dict(H=H0, Q_inc=q_inc, incumbent=inc['hash'], incumbent_cell=inc_info, path=path)

    def _b3(self):
        sp = self.spec
        q = self.decisions['B2']['Q_inc']
        cells = []
        for H in [h for h in sp['B3_H'] if h > sp['H_start']]:
            if q == 0:
                rep, info = self._content(H, 'B3')
            else:
                rep, info = self.penalty_cell(H, q, 'B3')
                if rep is not None:
                    self.controls(rep, info, 'B3')
            if rep is None:
                cells.append(dict(H=H, Q=q, status=info.get('status', 'unsearched')))
                continue
            retest = None
            if q > 0:
                c0, _ = self._content(H, 'B3')
                if c0 is not None:
                    retest = self.rule.compare(rep, c0)
            cells.append(dict(H=H, Q=q, rep=rep['hash'], cell=info, retest_against_Q0=retest))
        self.decisions['B3'] = dict(Q_inc=q, cells=cells, ceiling=sp['ceiling'], ceiling_source=sp['ceiling_source'])

    def _b4(self):
        """Amendment §5 steps 3-4: every entry blocked until the geographic gates and the delegation exist (recorded)."""
        reason = self.spec['B4_blocked']
        self.blocked_groups.add('B4')
        lengths = self.spec.get('lengths') or 'all octave lengths of the amended length schedule (geo_local.length_schedule)'
        self.row('B4', 'head_screen', f'blocked: {reason}',
                 note=f'head screening on the full-fit cached statistics, beta = 0 W/B frozen; lengths: {lengths}; '
                      'length / rank / ridge by selection G (amendment §5 step 3)')
        for a in ALPHA_JOINT:
            self.row('B4', 'joint', f'blocked: {reason}', alpha=a, beta=1.0,
                     note='joint candidate, beta initialised at 1 at the selected head family (amendment §5 step 4)')
        for b in [x for x in BETA_GRID if x != 1.0]:
            self.row('B4', 'joint', f'blocked: {reason}', beta=b, note='the other beta values at the selected alpha')
        self.row('B4', 'joint', f'blocked: {reason}', note='one decade beta extension if the winner is on a beta edge')
        for a in ALPHA_JOINT:
            self.row('B4', 'joint_beta0_control', f'blocked: {reason}', alpha=a, beta=0.0,
                     note='beta = 0 control of the joint comparison (runs with B4: it is part of one sequential comparison)')
        self.row('B4', 'posthoc_control', f'blocked: {reason}', alpha=0.0,
                 note='alpha = 0 post-hoc control: W and B frozen at the visual winner, heads fitted after')

    def _visual_joint(self, win):
        """Already implemented alpha>0, beta=0 controls do not wait for geography."""
        if win is None:
            return
        cfg = self.entries[self.index[win['hash']]]['cfg'] if 'hash' in win else None
        if cfg is None:
            return
        from dataclasses import replace
        for alpha in ALPHA_JOINT:
            self.add('B5', 'visual_joint', replace(cfg, alpha=alpha, init='pca').canonical(),
                     note='joint visual W/B fit; beta=0, no geographic head needed')

    def _candidates(self):
        """Visual cell representatives (alpha = 0, beta = 0, true positions) known to the path, by (H, Q)."""
        out = {}
        for key, d in self.decisions.items():
            if isinstance(key, tuple) and key[0] == 'content' and d.get('hash'):
                out[(key[1], 0)] = d['hash']
        for c in self.decisions.get('B2', {}).get('path', []):
            if c.get('rep'):
                out[(self.spec['H_start'], c['Q'])] = c['rep']
        for c in self.decisions.get('B3', {}).get('cells', []):
            if c.get('rep'):
                out[(c['H'], c['Q'])] = c['rep']
        return out

    def _winner(self):
        """Path winner for B5 / B6: among the visual cell representatives at the highest completed capacity of the B3 path
        (H_w), the minimum selection S; with the block design, the one-SE simplicity rule of spec §7 rule 2 (smallest n_par,
        then lower Q, then hash) inside S_min + SE (largest SE across the B origins)."""
        cand = self._candidates()
        Hs = sorted({H for (H, Q) in cand if H <= self.spec['ceiling']})
        q_inc = self.decisions['B2']['Q_inc']
        path_H = [c['H'] for c in self.decisions['B3']['cells'] if c.get('rep')] + [self.spec['H_start']]
        Hw = max(path_H) if path_H else None
        if Hw is None:
            raise _Wait('no completed capacity')
        pool = {(H, Q): h for (H, Q), h in cand.items() if H == Hw}
        recs = {k: self.entries[self.index[h]]['rec'] for k, h in pool.items()}
        recs = {k: r for k, r in recs.items() if self.valid(r)}
        if not recs:
            self.row('B5', 'winner', f'not run: no valid visual candidate at H = {Hw}')
            return None
        kmin = min(recs, key=lambda k: (recs[k]['S'], k[1], recs[k]['hash']))
        chosen, env = kmin, None
        if self.rule.design is not None:
            ses = {}
            for k, r in recs.items():
                if k != kmin:
                    t = self.rule.compare(recs[kmin], r)
                    ses[k] = t
            inside = [kmin] + [k for k, t in ses.items() if t['se'] is not None
                               and recs[k]['S'] - recs[kmin]['S'] <= t['se']]
            chosen = min(inside, key=lambda k: (n_par(k[0], k[1], self.spec['D']), k[1], recs[k]['hash']))
            env = dict(inside=[list(k) for k in inside], se={f'{k[0]},{k[1]}': t['se'] for k, t in ses.items()})
        H, Q = chosen
        info = self.decisions[('content', H)] if Q == 0 else next(
            (c['cell'] for c in self.decisions['B2']['path'] + self.decisions['B3']['cells']
             if c.get('rep') == pool[chosen]), None)
        w = dict(H=H, Q=Q, hash=pool[chosen], cell=info, min_S=list(kmin), envelope=env, rule=self.rule.rule,
                 pool=[list(k) for k in recs], Q_inc=q_inc, capacity_rungs=Hs)
        self.decisions['winner'] = w
        return w

    def _b5(self, w):
        sp = self.spec
        if w is None:
            return
        H, Q = w['H'], w['Q']
        out = {}
        if 2 * H <= sp['D']:
            rep, info = self._content(2 * H, 'B5')
            out['2H_0'] = None if rep is None else rep['hash']
            if Q > 0:
                rep, info = self.penalty_cell(2 * H, Q, 'B5')
                if rep is not None:
                    self.controls(rep, info, 'B5')
                out['2H_Q'] = None if rep is None else rep['hash']
        else:
            self.row('B5', 'challenger', 'unavailable at boundary', H=2 * H, Q=Q, note='2 H_w exceeds the atom dimension')
        nxt = [q for q in sp['Q_rungs'] if q > Q]
        if nxt:
            rep, info = self.penalty_cell(H, nxt[0], 'B5')
            if rep is not None:
                self.controls(rep, info, 'B5')
            out['H_nextQ'] = None if rep is None else rep['hash']
        else:
            self.row('B5', 'challenger', 'unavailable at boundary', H=H, note='no Q rung above Q*')
        self.decisions['B5'] = out

    def _b6(self, w):
        """Report-only one-at-a-time perturbations of the path winner (R38); they never enter selection."""
        if w is None:
            return
        H, Q, c = w['H'], w['Q'], w['cell'] or {}
        la = c.get('lambda_a', PEN0['lambda_a'])
        lq, lb = c.get('lambda_q', PEN0['lambda_q']), c.get('lambda_B', PEN0['lambda_B'])
        for f in (0.5, 2.0):
            self.add('B6', 'sensitivity', cfg_of(H, Q, la * f, lq, lb), note=f'lambda_a x{f}')
            if Q > 0:
                self.add('B6', 'sensitivity', cfg_of(H, Q, la, lq * f, lb), note=f'lambda_q x{f}')
                if lb > 0:
                    self.add('B6', 'sensitivity', cfg_of(H, Q, la, lq, lb * f), note=f'lambda_B x{f}')
        if Q > 0 and lb == 0:
            self.row('B6', 'sensitivity', 'not applicable', note='lambda_B* = 0: x1/2 and x2 are the same model')
        mids, na = geo_midpoints(Q, self.spec['Q_rungs'])
        for m in mids:
            self.add('B6', 'sensitivity', cfg_of(H, m, la, lq if m else None, lb if m else None),
                     note=f'Q at the geometric midpoint {m} (rounded)')
        for x in na:
            self.row('B6', 'sensitivity', 'not applicable', note=f'Q midpoint: {x}')
        self.row('B6', 'sensitivity', 'not applicable', note='alpha midpoints: alpha* = 0 (the geometric mean with 0 is 0)')

    def _b7(self):
        """Continuation while budget remains (ids §5.3 B7, "resume B3 at higher H"): the B3 rungs its reservation left
        unsearched, then H doubling beyond the ceiling with the incumbent Q, up to the atom dimension."""
        sp = self.spec
        q = self.decisions['B2']['Q_inc']
        done3 = {c['H'] for c in self.decisions['B3']['cells'] if c.get('rep') and not (c.get('cell') or {}).get('incomplete')}
        Hs = [h for h in sp['B3_H'] if h > sp['H_start'] and h not in done3] + doubling(sp['ceiling'] * 2, sp['D'])
        cells = []
        for i, H in enumerate(Hs):
            if q > 0:
                rep, info = self.penalty_cell(H, q, 'B7')
                if rep is not None:
                    self.controls(rep, info, 'B7')
                self._content(H, 'B7')
            else:
                rep, info = self._content(H, 'B7')
            cells.append(dict(H=H, Q=q, rep=None if rep is None else rep['hash'],
                              incomplete=bool((info or {}).get('incomplete'))))
            if rep is None or (info or {}).get('incomplete'):
                for H2 in Hs[i + 1:]:
                    self.row('B7', 'cell', f'unsearched ({self.stopped.get("B7", "budget")})', H=H2, Q=q)
                break
        self.decisions['B7'] = dict(cells=cells, resumed_B3=[h for h in Hs if h <= sp['ceiling']])

    # ---- outputs
    def runnable(self):
        return [e for e in self.entries if e['status'] == 'runnable']

    def running(self):
        return [e for e in self.entries if e['status'] == 'running']

    def outside(self, records):
        """Finished trials this search ran (journal) that the current plan does not reach: kept in the ledger (every trial
        stays in the saved tables)."""
        for h, (block, rec, cfg) in records.items():
            if h not in self.index and rec is not None:
                self.entries.append(dict(order=len(self.entries), block=block, kind='outside_plan', hash=h, cfg=cfg,
                                         status='failed' if rec['trial_status'] == 'failed' else 'done',
                                         note='finished trial of this search that the current plan does not reach', rec=rec))
                self.index[h] = len(self.entries) - 1

    def table(self):
        import pandas as pd
        rows = []
        for e in self.entries:
            c, r = e.get('cfg'), e.get('rec') or {}
            row = dict(order=e['order'], block=e['block'], kind=e['kind'], hash=e['hash'], status=e['status'],
                       note=e.get('note'), decision=None)
            if c is not None:
                row.update(H=c.H, Q=c.Q, alpha=c.alpha, beta=c.beta, lambda_a=c.lambda_a, lambda_q=c.lambda_q,
                           lambda_B=c.lambda_B, lambda_f=c.lambda_f, reassign_positions=c.reassign_positions, init=c.init,
                           stream=c.stream)
            else:
                row.update({k: e.get(k) for k in ('H', 'Q', 'alpha', 'beta')})
            for k in ('trial_status', 'converged', 'passes', 'gpu_seconds', 'T', 'S', 'R_T', 'D_eval', 'framing_baseline',
                      'captures_S', 'fit_reason'):
                row[k] = r.get(k)
            rows.append(row)
        df = pd.DataFrame(rows, columns=LEDGER_COLUMNS)
        for k in ('H', 'Q', 'passes', 'captures_S'):
            df[k] = pd.array(df[k], dtype='Int64')
        for k in ('alpha', 'beta', 'lambda_a', 'lambda_q', 'lambda_B', 'lambda_f', 'gpu_seconds', 'T', 'S', 'R_T', 'D_eval',
                  'framing_baseline'):
            df[k] = pd.to_numeric(df[k], errors='coerce').astype('float64')
        for k in ('reassign_positions', 'converged'):
            df[k] = pd.array(df[k], dtype='boolean')
        for k in ('block', 'kind', 'hash', 'status', 'init', 'stream', 'trial_status', 'fit_reason', 'decision', 'note'):
            df[k] = df[k].astype('object').where(df[k].notna(), None).astype('str').where(df[k].notna(), None)
        return df


# ============================================================================================================ spec
def search_dir(store):
    return store.path('out', 'search', '.x').parent


def budget_seconds(store):
    """R15: CONTRACT budget_gpu_hours in production; the smoke scales it to SMOKE_BUDGET_S (CPU seconds)."""
    return float(SMOKE_BUDGET_S if store.gen.smoke else float(CON['budget_gpu_hours']['value']) * 3600.0)


def ceiling_of(store):
    """The B3 ceiling: the decisive H of the verified `fidelity` stage (amendment §3; smallest full-fit PCA rung reaching .95
    on selection, the largest computed rank when not reached); without it, the smallest doubling rung at or above the
    production-ladder .95 crossing of moments.spectra (R11, adopted). The smoke caps the search at its largest H rung
    (smoke scaling; the remainder is B7 continuation within the smoke budget)."""
    gen = store.gen
    D = int(gen.atom_dim)
    H0 = int(gen.H_rungs[0])
    src, H = None, None
    try:
        store.verify('fidelity')
        fj = json.loads((store.out / 'fidelity' / 'fidelity.json').read_text())
        dec = fj['decisive']
        H = dec['H'] if dec.get('H') is not None else dec.get('largest_computed_rank')
        src = dict(source='fidelity', decisive=dec)
    except (StageRefused, FileNotFoundError, KeyError):
        # Smoke may compute the amended algebra directly; production needs its receipt.
        require(gen.smoke, 'Adaptive capacity selection waits for the verified fidelity receipt')
        from . import fidelity
        fj, _ = fidelity.build(store)
        dec = fj['decisive']
        H = dec['H'] if dec.get('H') is not None else dec.get('largest_computed_rank')
        src = dict(source='amended fidelity algebra (smoke)', decisive=dec)
    require(H is not None, 'No measured fidelity capacity is available')
    H = int(min(max(H, H0), D))
    H = max(h for h in doubling(H0, D) if h <= max(H, H0))
    if gen.smoke:
        src['smoke_cap'] = int(max(gen.H_rungs))
        H = min(H, int(max(gen.H_rungs)))
    return H, src


def gate_open(item, gen):
    """Whether config.require_amendment(item, gen) would pass, without recording a mode (a probe: nothing geographic runs
    here; the delegated B4 code calls require_amendment itself)."""
    it = C.PENDING[item]
    if it['certified'] and it['value'] is not None:
        return True, 'certified'
    if gen.smoke and gen.placeholder_amendments:
        return True, 'uncertified (smoke)'
    return False, (f'{item}: the design is recorded (amendment {it["amendment"]}); production waits for its {it["needs"]}')


def b4_reason(store):
    """Why B4 cannot run now (recorded in every B4 row): the geographic gates, then the delegation modules."""
    for item in F.GEO_ITEMS:
        ok, why = gate_open(item, store.gen)
        if not ok:
            return f'amendment pending (AmendmentPending: {why})'
    import importlib
    try:
        jm = importlib.import_module('.joint', __package__)
    except ModuleNotFoundError as e:
        return f'joint.py absent ({e.name}); geo_heads / joint are written by the geographic builder'
    except Exception as e:                                # a module that does not import is reported, never fixed here
        return f'joint.py does not import ({type(e).__name__}: {str(e)[:120]})'
    if not hasattr(jm, 'run_head_screen'):
        return 'joint.run_head_screen (the head-screening entry point search.py delegates B4 to) is not provided'
    return 'the delegation of B4 to joint.run_head_screen is not wired in this version of search.py'


def make_spec(store):
    gen = store.gen
    D = int(gen.atom_dim)
    H0 = int(gen.H_rungs[0])
    ceiling, src = ceiling_of(store)
    B3_H = doubling(H0, ceiling)
    B1_H = sorted(set(doubling(H0, min(D, 2 * ceiling))) | {int(h) for h in gen.H_rungs if int(h) <= D})
    return dict(D=D, H_start=H0, Q_rungs=[int(q) for q in gen.Q_rungs], ceiling=ceiling, ceiling_source=src, B3_H=B3_H,
                B1_H=B1_H, B4_blocked=b4_reason(store), budget_s=budget_seconds(store), smoke=bool(gen.smoke))


# ============================================================================================================ journal, ledger
@contextlib.contextmanager
def _locked(path):
    with open(path, 'a') as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(f, fcntl.LOCK_UN)


def read_journal(store):
    p = search_dir(store) / 'journal.jsonl'
    if not p.exists():
        return []
    out = []
    for line in p.read_text().splitlines():
        line = line.strip()
        if line:
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                continue                                  # a torn last line of a killed process: ignored, counted below
    return out


def journal(store, row):
    d = search_dir(store)
    with _locked(d / 'journal.lock'):
        with open(d / 'journal.jsonl', 'a') as f:
            f.write(json.dumps(clean(row), sort_keys=True) + '\n')
            f.flush()
            os.fsync(f.fileno())


def spent_by_group(rows):
    out = {g: 0.0 for g in GROUPS}
    for r in rows:
        out[r['group']] = out.get(r['group'], 0.0) + float(r.get('gpu_seconds_charged') or 0.0)
    return out


def write_ledger(store, plan, budget, extra=None):
    """ledger.parquet (atomic, under the ledger lock), budget.json and search.json beside it."""
    d = search_dir(store)
    df = plan.table()
    with _locked(d / 'ledger.lock'):
        tmp = d / 'ledger.parquet.tmp'
        df.to_parquet(tmp, index=False)
        os.replace(tmp, d / 'ledger.parquet')
        counts = df['status'].map(lambda s: s.split(':')[0].split(' (')[0]).value_counts().to_dict()
        by_block = {b: df.loc[df['block'] == b, 'status'].value_counts().to_dict() for b in sorted(df['block'].unique())}
        al = budget.allowances(plan.finished_groups, plan.blocked_groups)
        atomic_json(d / 'budget.json', dict(
            budget_s=budget.total, spent_s=budget.spent_total, spent_by_group=budget.spent, allowances=al,
            held_s=getattr(budget, 'held', 0.0), reservations=RESERVATION, finished_groups=sorted(plan.finished_groups),
            blocked_groups=sorted(plan.blocked_groups), stopped=plan.stopped, journal_runs=len(read_journal(store)),
            meter='R15: GPU-seconds of development fits and their evaluations (each trial\'s meter), summed over cards; '
                  'charged per completed run (journal.jsonl)', smoke_scaled=bool(store.gen.smoke),
            updated=time.strftime('%Y-%m-%d %H:%M:%S')))
        atomic_json(d / 'search.json', clean(dict(
            generation=store.gen.name, spec=plan.spec, path_rule=plan.rule.describe(), decisions=_decisions_json(plan),
            status_counts=counts, by_block=by_block, entries=int(len(df)), extra=extra or {},
            updated=time.strftime('%Y-%m-%d %H:%M:%S'))))
    return df


def _decisions_json(plan):
    out = {}
    for k, v in plan.decisions.items():
        out[k if isinstance(k, str) else f'{k[0]}_H{k[1]}'] = v
    return out


# ============================================================================================================ workers
@contextlib.contextmanager
def claim(store, h):
    """Exclusive claim of a trial (flock on claims/<hash>.lock, held while it runs); yields False when another live process
    holds it."""
    p = search_dir(store) / 'claims' / f'{h}.lock'
    p.parent.mkdir(parents=True, exist_ok=True)
    f = open(p, 'a')
    try:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            yield False
            return
        try:
            atomic_json(p.with_suffix('.json'), dict(hash=h, pid=os.getpid(), card=os.environ.get('MLAXES_CARD'),
                                                     claimed=time.strftime('%Y-%m-%d %H:%M:%S')))
            yield True
        finally:
            fcntl.flock(f, fcntl.LOCK_UN)
    finally:
        f.close()


def plan_now(store, spec, results=None, rule=None):
    results = results or StoreResults(store)
    rule = rule or PathRule(store, results)
    rows = read_journal(store)
    budget = Budget(spec['budget_s'], spent_by_group(rows))
    plan = Planner(spec, results, rule, budget).run()
    ran_by = {r['hash']: r['block'] for r in rows}
    for e in plan.entries:                         # a finished entry is listed under the block that ran it (journal)
        b = ran_by.get(e.get('hash'))
        if b and e.get('rec') is not None and b != e['block']:
            e['note'] = f"{e.get('note') or ''} (queued in {e['block']}, run by {b})".strip()
            e['block'] = b
    extra = {}
    for r in rows:
        if r['hash'] in plan.index or r['hash'] in extra:
            continue
        d = F.trial_dir(store, r['hash'])
        if (d / 'config.json').exists():
            cfg = F.TrialConfig.from_dict(json.loads((d / 'config.json').read_text())['config'])
            extra[r['hash']] = (r['block'], results.get(cfg), cfg)
    plan.outside(extra)
    return plan, budget


def work(store, device, spec=None, role='coordinator', poll=None, provider=None, max_trials=None, on_trial=None):
    """Work the queue until it is exhausted (no runnable entry and no trial running in another process): plan from the
    saved records, claim the first runnable trial that no live process holds, run it (fit.run_trial: fit on dev, evaluate on
    selection; resumes from its checkpoint), journal its GPU-seconds, rewrite the ledger. Returns (plan, budget, ran)."""
    spec = spec or make_spec(store)
    poll = float(poll if poll is not None else POLL_S['smoke' if store.gen.smoke else 'production'])
    prov = provider or F.StoreProvider(store)
    results = StoreResults(store)
    rule = PathRule(store, results)
    ran = []
    while True:
        plan, budget = plan_now(store, spec, results, rule)
        write_ledger(store, plan, budget, extra=dict(role=role))
        todo, busy = plan.runnable(), plan.running()
        if not todo and not busy:
            return plan, budget, ran
        if max_trials is not None and len(ran) >= max_trials:
            return plan, budget, ran
        did = False
        for e in todo:
            with claim(store, e['hash']) as got:
                if not got:
                    continue
                prior = results.get(e['cfg'])
                if prior is not None:                     # finished by another process since the plan was made
                    did = True
                    break
                before = F.read_done(F.trial_dir(store, e['cfg']))
                before_s = float(before.get('gpu_seconds') or 0.0) if (before and F.trial_record(store, e['cfg'])) else 0.0
                t0 = time.time()
                log(STAGE, f"{role}: {e['block']} {e['kind']} H={e['cfg'].H} Q={e['cfg'].Q} la={e['cfg'].lambda_a:g} "
                           f"lq={e['cfg'].lambda_q:g} lB={e['cfg'].lambda_B:g} reassign={e['cfg'].reassign_positions} "
                           f"{e['hash'][:12]}")
                from .execution import run_resilient_trial
                rec = run_resilient_trial(store, e['cfg'], device, provider=prov)
                charged = max(0.0, float(rec.get('gpu_seconds') or 0.0) - before_s)
                journal(store, dict(hash=e['hash'], block=e['block'], group=GROUP_OF[e['block']], kind=e['kind'],
                                    status=rec.get('status'), gpu_seconds=rec.get('gpu_seconds'),
                                    gpu_seconds_charged=charged, wall_s=time.time() - t0, role=role, pid=os.getpid(),
                                    card=os.environ.get('MLAXES_CARD'), device=str(device),
                                    completed=time.strftime('%Y-%m-%d %H:%M:%S')))
                ran.append(e['hash'])
                if on_trial is not None:
                    on_trial(e, rec)
                did = True
                break
        if not did:
            time.sleep(poll)


# ============================================================================================================ stages
def _upstream(store):
    """moments.spectra must verify; benchmark must verify in production (the smoke records a stale receipt and continues)."""
    store.verify('moments.spectra')
    if not store.gen.smoke:
        from .certification import load_certifications
        load_certifications()
        store.verify('fidelity')
        store.verify('dependence')
    try:
        store.verify('benchmark')
        return dict(benchmark='verified')
    except StageRefused as e:
        require(store.gen.smoke, f'development_fit: upstream benchmark does not verify ({e})')
        log(STAGE, f'smoke: benchmark receipt not reusable ({e}); recorded, continuing')
        return dict(benchmark=f'stale on the smoke: {e}')


def _device(args):
    from . import moments as MO
    threads = MO.set_threads(args)
    device, name = MO.device_of(args)
    return device, name, threads


def run_development_fit(store, args):
    """Stage development_fit (the coordinator): work the queue with this process's device until it is exhausted (waiting
    for trials another process is running), then write the ledger, budget.json, search.json and the receipt. No amended
    item is needed for the visual blocks; B4 entries are recorded blocked with their reason."""
    t0 = time.time()
    up = _upstream(store)
    device, devname, threads = _device(args)
    from threadpoolctl import threadpool_limits
    with threadpool_limits(threads):
        with store.progress(STAGE, None, 'trials', checkpoint=str(search_dir(store) / 'ledger.parquet'),
                            dependency='moments.spectra, benchmark') as pg:
            plan, budget, ran = work(store, device, role='coordinator',
                                     on_trial=lambda e, r: pg.update(add=1, trial=e['hash'][:12], block=e['block']))
    df = write_ledger(store, plan, budget, extra=dict(role='coordinator', upstream=up))
    products = finish_products(store, plan)
    counts = dict(entries=int(len(df)), trials=int(df['hash'].notna().sum()),
                  status=df['status'].value_counts().to_dict(), spent_s=budget.spent_total, budget_s=budget.total,
                  ran_here=len(ran))
    store.write_receipt(STAGE, products, counts=counts, started=t0,
                        split_sha256=(store.read_receipt('partitions') or {}).get('split_sha256'),
                        extra=dict(upstream=up, device=devname, threads=threads, path_rule=plan.rule.describe(),
                                   B4=plan.spec['B4_blocked'], ceiling=plan.spec['ceiling'],
                                   ceiling_source=plan.spec['ceiling_source'], memory=rss_gb()))
    log(STAGE, f"queue exhausted: {counts['trials']} trials ({counts['status']}); {budget.spent_total:.1f} of "
               f"{budget.total:.0f} GPU-seconds")
    return dict(plan=plan, budget=budget, ledger=df)


def finish_products(store, plan):
    """Products bound by the receipt: the ledger, budget, search summary and journal, and every finished trial's done.json
    and selection losses."""
    d = search_dir(store)
    out = [d / 'ledger.parquet', d / 'budget.json', d / 'search.json']
    if (d / 'journal.jsonl').exists():
        out.append(d / 'journal.jsonl')
    for e in plan.entries:
        r = e.get('rec')
        if r is None or not r.get('dir'):
            continue
        td = Path(r['dir'])
        out.append(td / 'done.json')
        for f in ('selection_views.npz', 'selection_captures.parquet', 'selection_summary.json'):
            if (td / 'losses' / f).exists():
                out.append(td / 'losses' / f)
    return out


def run_worker(store, args):
    """A second process (one per card): works the same queue with no stage lock and writes no receipt."""
    up = _upstream(store)
    device, devname, threads = _device(args)
    from threadpoolctl import threadpool_limits
    with threadpool_limits(threads):
        plan, budget, ran = work(store, device, role=f'worker:{devname}')
    log(STAGE, f'worker {devname}: ran {len(ran)} trials; queue exhausted ({budget.spent_total:.1f} GPU-seconds spent)')
    return dict(ran=ran, upstream=up)


def main(argv=None):
    """python -m explanatory_axes.multilevel.search worker --gen <generation> [--placeholder-amendments] [--device cuda
    --card N] [--threads N]: the second process of the job board (cli.py holds the stage lock of the coordinator)."""
    p = argparse.ArgumentParser(prog='explanatory_axes.multilevel.search')
    p.add_argument('role', choices=['worker'])
    p.add_argument('--gen', required=True, choices=[C.GEN_PRODUCTION, C.GEN_SMOKE, C.GEN_SMOKE_CARD])
    p.add_argument('--placeholder-amendments', action='store_true')
    p.add_argument('--device', default='cpu')
    p.add_argument('--card', type=int, default=None)
    p.add_argument('--threads', type=int, default=None)
    a = p.parse_args(argv)
    if a.threads:
        for v in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMBA_NUM_THREADS'):
            os.environ[v] = str(a.threads)
    from .store import Store
    try:
        gen = C.generation(a.gen, placeholder_amendments=a.placeholder_amendments)
    except C.AmendmentPending as e:
        log(STAGE, f'REFUSED: {e}')
        return 2
    store = Store(gen)
    store.args = dict(vars(a), stage='development_fit worker')
    try:
        run_worker(store, a)
        return 0
    except StageRefused as e:
        log(STAGE, f'REFUSED: {e}')
        return 2


if __name__ == '__main__':
    sys.exit(main())
