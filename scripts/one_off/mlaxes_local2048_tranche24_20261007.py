"""24-hour local tranche of the geographic campaign (user ruling 2026-10-07 13:09 CEST: "we need comprehensive results in 24
hours"). Numerical algorithms, acceptance checks and every fit that runs are unchanged; the tranche only decides WHICH
registered fits run in this version, and every omitted fit is recorded through the campaign's own 'unsearched_resource' /
'incomplete' paths (a ledger row with its reason), never silently.

Installed over mlaxes_local2048_scope_20261007 (Codex) in the same style: runtime wrappers and source-level replacements
compiled into the module namespace, asserted to match exactly once.

In this tranche:
  geographic head screen  : every registered length >= 2048 m x every ridge at the initial rank (80 fits; recorded results
                            adopted through geo_route.adopt with its validation and fresh local re-check)
  search on the incumbent : rank increments, length additions, half-octave probes, the ridge-edge extension, the second
                            initialisation, landmark doublings and the origin shift are UNSEARCHED (large-route fits at
                            2,048 m that float64 on this hardware cannot deliver in the tranche); the screen's selection-
                            omitted diagnostics still run; the selected head is the screen's incumbent
  joint trials            : the post-hoc model and the three alpha values at beta = 1 (the registered first level);
                            the beta sweep, the two penalty cycles and the edge extensions are omitted
Everything omitted is deferred to the next version of this release and is not evidence of absence.
"""
import fcntl, hashlib, inspect, json, math, os, textwrap, time
from pathlib import Path

MODULE_SHA = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
RULING = 'user 2026-10-07 13:09 CEST: comprehensive results within 24 hours (local hardware, no new cloud spend)'
OMITTED_SEARCH = ['rank_increments', 'length_additions', 'half_octave_probes', 'ridge_extension', 'second_initialization',
                  'landmark_doublings', 'origin_shift']
OMITTED_JOINT = ['beta_sweep', 'penalty_cycles', 'edge_extensions']
SCOPE = dict(tranche='local_24h_20261007', ruling=RULING, omitted_search=OMITTED_SEARCH, omitted_joint=OMITTED_JOINT,
             omitted_means='deferred to the next version of this release; not evidence of absence', adapter_sha256=MODULE_SHA)
LOCK_POLL_S = 120
# MLAXES_TRANCHE_JOINT: 'first_level' (post-hoc + the three alpha values at beta 1) or 'none' (user 2026-10-07 15:58 CEST:
# 'finish a bounded analysis of the candidates already available': no joint trial is fitted; the campaign's own refusal path
# writes the partial report with the complete head screen and the visual winner, and the downstream proceeds on it).
JOINT_MODE = os.environ.get('MLAXES_TRANCHE_JOINT', 'first_level')
assert JOINT_MODE in ('first_level', 'none'), JOINT_MODE
SCOPE['joint_mode'] = JOINT_MODE
if JOINT_MODE == 'none':
    SCOPE['omitted_joint'] = ['frozen_visual_posthoc', 'initial_beta_one (alpha 0.25, 0.5, 1.0)'] + OMITTED_JOINT


def _log(msg):
    print(f'[{time.strftime("%Y-%m-%d %H:%M:%S")}] tranche24: {msg}', flush=True)


def _replace(module, name, pairs, filename):
    fn = getattr(module, name)
    src = textwrap.dedent(inspect.getsource(fn))
    before = hashlib.sha256(src.encode()).hexdigest()
    for old, new in pairs:
        assert src.count(old) == 1, f'{name}: anchor not unique: {old!r}'
        src = src.replace(old, new)
    ns = {}
    exec(compile(src, filename, 'exec'), fn.__globals__, ns)
    setattr(module, name, ns[name])
    return before


def install(screen_directory):
    """screen_directory: the scoped head_screen directory (its schedule.json defines the tranche's screen)."""
    from explanatory_axes.multilevel import geo_route as RT, geographic_campaign as GC, fit as F
    from explanatory_axes.multilevel.store import atomic_json
    schedule = json.loads((Path(screen_directory) / 'schedule.json').read_text())
    lengths = [float(x) for x in schedule['lengths'] if float(x) >= 2048.]
    ridges = [float(x) for x in schedule['ridges']]
    rank = int(schedule['initial_rank'])
    assert lengths and ridges and rank > 0
    counts = dict(features_refused=0, fits_refused=0)

    # --- 1. the screen's fits run; every other geographic fit is unsearched in this tranche --------------------------
    def in_screen(features, ranks, lam, initial, purpose):
        return (len(features) == 1 and float(features[0].length) in lengths and [int(r) for r in ranks] == [rank]
                and any(math.isclose(float(lam), r, rel_tol=1e-9) for r in ridges) and initial is None
                and purpose == 'geo-output-rank-svd')
    original_fit_any, original_feature_for_any = RT.fit_any, RT.feature_for_any

    def fit_any(store, state, training, selection, features, ranks, lam, directory, initial=None,
                purpose='geo-output-rank-svd', **kw):
        if in_screen(features, ranks, lam, initial, purpose):
            return original_fit_any(store, state, training, selection, features, ranks, lam, directory, initial=initial,
                                    purpose=purpose, **kw)
        counts['fits_refused'] += 1
        what = (f'lengths {[float(f.length) for f in features]} ranks {list(ranks)} ridge {lam} purpose {purpose}'
                f'{" from a prior" if initial is not None else ""}')
        raise RT.LargeRouteUnavailable(f'24 h local tranche ({RULING}): {what} is unsearched in this version')

    def feature_for_any(store, cache, length, directory, device, budget=None, reserve=None, check=None, doublings=0, origin=None):
        if not doublings and (origin is None or not any(origin)) and float(length) in lengths:
            return original_feature_for_any(store, cache, length, directory, device, budget=budget, reserve=reserve,
                                            check=check, doublings=doublings, origin=origin)
        counts['features_refused'] += 1
        what = f'features at {float(length)} m (doublings {doublings}, origin {origin})'
        raise RT.LargeRouteUnavailable(f'24 h local tranche ({RULING}): {what} are unsearched in this version')
    RT.fit_any, RT.feature_for_any = fit_any, feature_for_any

    # --- 2. the joint stage stops after the registered first level ---------------------------------------------------
    GC.TRANCHE_SCOPE = dict(SCOPE)
    campaign_sha = _replace(GC, '_campaign', [
        ("current=choose([current]+[trial(replace(cfg,beta=b),'beta_sweep') for b in (.1,10.)])", "current=choose([current])"),
        ("for cycle in (1,2):", "for cycle in ():"),
        ("for coordinate,grid in grids+[('beta',[.1,1.,10.])]:", "for coordinate,grid in []:"),
        ("report=dict(generation=store.gen.name,head_screen=screen,", "report=dict(execution_scope=TRANCHE_SCOPE,generation=store.gen.name,head_screen=screen,"),
        ("status='Training/selection campaign complete; final model not yet confirmed')",
         "status='24 h local tranche complete: head screen + first-level joint comparison; search refinements, beta sweep, penalty descent and edges unsearched (deferred); final model not yet confirmed')"),
    ], __file__)

    # --- 3. a trial another process is fitting (the second-card sidecar) is waited for, then reused by identity --------
    original_joint = GC.J.run_resilient_joint

    def run_resilient_joint(store, cfg, device, provider, *, budget=None):
        if JOINT_MODE == 'none':
            from explanatory_axes.multilevel.store import StageRefused
            raise StageRefused(f'24 h local tranche ({RULING}; joint mode none): joint trial {cfg.hash()[:12]} (alpha {cfg.alpha}, '
                               f'beta {cfg.beta}) is deferred to the next version; the release proceeds on the candidates already '
                               f'available (visual winner + head screen)')
        d = F.trial_dir(store, cfg)
        waited = 0
        while True:
            try:
                with open(d / 'lock', 'a') as f:
                    fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    fcntl.flock(f, fcntl.LOCK_UN)
                break
            except FileNotFoundError:
                break
            except BlockingIOError:
                if waited == 0:
                    _log(f'trial {cfg.hash()[:12]} is being fitted by another process; waiting (reuse by identity when done)')
                waited += LOCK_POLL_S
                time.sleep(LOCK_POLL_S)
        if waited:
            _log(f'trial {cfg.hash()[:12]} released after {waited / 3600:.2f} h of waiting')
        return original_joint(store, cfg, device, provider, budget=budget)
    GC.J.run_resilient_joint = run_resilient_joint

    # --- 3b. storage reserve of the resource session: the release's bulk (view scores, capture reductions, place
    # predictions) is redirected by symlinks to DISK_1 / Data_1 (2026-10-07 17:13), so the 64 GiB reserve on the trials root
    # (EXTERNAL_1, 51 GB free) protects nothing there; MLAXES_GEO_STORAGE_RESERVE_GIB sets it (default 64 = unchanged).
    from explanatory_axes.multilevel import resources as RS
    reserve_gib = float(os.environ.get('MLAXES_GEO_STORAGE_RESERVE_GIB', '64'))
    original_open = RS.open_session
    def open_session(path, storage, *a, **kw):
        s = original_open(path, storage, *a, **kw)
        if s.reserve_bytes != int(reserve_gib * 2 ** 30):
            s.reserve_bytes = int(reserve_gib * 2 ** 30)
            _log(f'resource session storage reserve set to {reserve_gib:g} GiB on {[str(x) for x in s.storage]} (MLAXES_GEO_STORAGE_RESERVE_GIB)')
        return s
    RS.open_session = open_session
    # The older Tranche budget (local_extensions: MLAXES_LOCAL_HOURS; characterize: MLAXES_NAMING_HOURS) hard-codes the same 64 GiB
    # reserve on the trials root; local_extensions closed partial after 3 min on 2026-10-09 02:58 for that reason. Same reserve, same env.
    import shutil as _shutil, time as _time, json as _json
    def _tranche_check(self, reserve_fraction=0.):
        if self.path.exists(): self.record = _json.loads(self.path.read_text())
        current = max(0., _time.monotonic() - self.clock - (self.record['seconds'] - self.charged))
        if self.record['seconds'] + current >= self.limit * (1 - reserve_fraction):
            raise RS.Boundary('geographic compute tranche boundary; remaining combinations unsearched')
        if _shutil.disk_usage(self.storage).free < int(reserve_gib * 2 ** 30):
            raise RS.Boundary(f'geographic storage boundary: less than {reserve_gib:g} GiB reserve')
    RS.Tranche.check = _tranche_check
    SCOPE['storage_reserve_gib'] = reserve_gib

    # --- 3c. calibration scope (NOT active unless MLAXES_CALIBRATE_PRIMARY_ONLY=1): calibrate and final-test only the primary
    # instrument; the fallback models' calibration and test passes are deferred (each is two full partition passes plus a
    # quantile fit; ~5 h per model on this card). final_test iterates calibration.json's keys, so it follows automatically.
    # --- 3c/3d. calibration scope and deferral (both patch calibrate.run; one compile): MLAXES_CALIBRATE_PRIMARY_ONLY=1 restricts
    # calibration and final test to the primary instrument (fallbacks deferred; user 20:33); MLAXES_DEFER_PLACE_CALIBRATION=1 defers the
    # primary's place-error calibration to the fallback addendum (user 21:10 'Ok defer it'); place PREDICTIONS are unaffected.
    primary_only = os.environ.get('MLAXES_CALIBRATE_PRIMARY_ONLY', '0') == '1'
    defer_place = os.environ.get('MLAXES_DEFER_PLACE_CALIBRATION', '0') == '1'
    if primary_only or defer_place:
        from explanatory_axes.multilevel import calibrate as CAL
        CAL.TRANCHE_DEFER_PLACE = defer_place
        pairs = []
        if primary_only:
            pairs.append(("    for key in final['models']:\n", "    for key in [final['primary']]:   # tranche: primary only (MLAXES_CALIBRATE_PRIMARY_ONLY=1)\n"))
            SCOPE['calibration_scope'] = 'primary instrument only; fallback models deferred (not calibrated, not final-tested in this version)'
        if defer_place:
            pairs.append(("        place=dict(status='not applicable: no geographic head in this visual instrument')\n",
                          "        place=dict(status=('deferred: place-error calibration queued in the fallback addendum (user 2026-10-07 21:10); place predictions unaffected' if state.heads is not None else 'not applicable: no geographic head in this visual instrument'))\n"))
            pairs.append(("        if state.heads is not None:\n            if support is None:support=PC.training_support(store)\n",
                          "        if state.heads is not None and not TRANCHE_DEFER_PLACE:\n            if support is None:support=PC.training_support(store)\n"))
            SCOPE['place_error_calibration'] = 'deferred to the fallback addendum (user 2026-10-07 21:10)'
        _replace(CAL, 'run', pairs, __file__)
        _log(f'calibrate.run patched: primary_only={primary_only}, defer_place={defer_place}')

    # --- 3e. (NOT active unless MLAXES_DEFER_TEST_COVERAGE=1) the final test's simulated-mask coverage pass on the test block
    # (one more full pass, ~2.7 h) is deferred to the addendum like the place-error calibration; claims and evaluations unchanged.
    if os.environ.get('MLAXES_DEFER_TEST_COVERAGE', '0') == '1':
        from explanatory_axes.multilevel import final_test as FT
        _replace(FT, 'run', [("    for key,c in calibration.items():\n", "    for key,c in []:   # tranche: mask-coverage pass deferred to the addendum (MLAXES_DEFER_TEST_COVERAGE=1)\n")], __file__)
        SCOPE['test_mask_coverage'] = 'deferred to the fallback addendum (MLAXES_DEFER_TEST_COVERAGE=1)'
        _log('final_test: simulated-mask coverage pass deferred (MLAXES_DEFER_TEST_COVERAGE=1); claims and evaluations unchanged')

    # --- 3f. (NOT active unless MLAXES_CHARACTERIZE_AXES is set, e.g. '0-31') scoped characterization: the registered per-term
    # fits for a declared axis set only (user 2026-10-09 09:5x: 'I need words with axes'), in the stage's own directory so the
    # one-time nuisance fits are reused; per-axis candidate words are dumped after each axis (words_so_far.json).
    naming_pairs = []                                                   # every patch of naming.run is compiled ONCE, below
    axes_spec = os.environ.get('MLAXES_CHARACTERIZE_AXES', '')
    if axes_spec:
        from explanatory_axes.multilevel import naming as NM
        axes = []
        for part in axes_spec.split(','):
            a, _, b = part.partition('-'); axes += list(range(int(a), int(b or a) + 1))
        NM.TRANCHE_AXES = axes
        # Worker mode (MLAXES_CHARACTERIZE_WORKER=<name>, user 2026-10-09 16:55: the 5090 helps after the fallback calibration): a second
        # process in the SAME stage directory walks the axes from the top down and computes the per-batch head files (the expensive
        # part, cached by path); it stops when it reaches the axis the main process (bottom up, development.json) is on; it writes its
        # own development_<name>.json / words_<name>.json, never claims.json, and returns before confirmation and the receipt. The
        # main process reuses the worker's head files when it reaches those axes and does the single confirmation over all axes.
        worker = os.environ.get('MLAXES_CHARACTERIZE_WORKER', '')
        NM.DEV_FILE = f'development_{worker}.json' if worker else 'development.json'
        NM.WORDS_FILE = f'words_{worker}.json' if worker else 'words_so_far.json'
        NM.WORKER = worker
        def _main_caught_up(directory, axis):
            try: rows = json.loads((Path(directory) / 'development.json').read_text()).get('rows', [])
            except (OSError, ValueError): rows = []
            done = {int(r['axis']) for r in rows}
            current = (max(done) + 1) if done else min(axes)
            return axis in done or axis <= current
        NM.MAIN_CAUGHT_UP = _main_caught_up
        if worker: NM.TRANCHE_AXES = sorted(axes, reverse=True)
        naming_pairs += [
            ("        for axis in range(scores['axes']):\n", "        for axis in TRANCHE_AXES:   # scoped characterization (MLAXES_CHARACTERIZE_AXES)\n"
             "            if WORKER and MAIN_CAUGHT_UP(directory,axis):break   # worker: stop where the main process is\n"),
            ("                atomic_json(directory/'development.json',dict(rows=rows,resource_boundary=boundary))\n",
             "                atomic_json(directory/DEV_FILE,dict(rows=rows,resource_boundary=boundary,axes_scope=TRANCHE_AXES,worker=WORKER or None))\n"
             "                atomic_json(directory/WORDS_FILE,dict(axes_done=[r['axis'] for r in rows],candidates=claims))\n"),
            ("        # Only completed axis searches can nominate a pair. Later unsearched axes\n",
             "        if WORKER:return None   # worker: head files written; claims, confirmation and receipt belong to the main process\n"
             "        # Only completed axis searches can nominate a pair. Later unsearched axes\n"),
        ]
        if worker: _log(f'characterization WORKER {worker}: axes top-down from {max(axes)}, stops at the main process; no claims, no receipt')
        SCOPE['characterization_axes'] = axes_spec
        _log(f'characterization restricted to axes {axes_spec} ({len(axes)} axes); nuisance fits reused from the stage directory')

    # --- 3g. characterization design fix (user 2026-10-09 10:20): a registered minimum support for the vocabulary
    # (MLAXES_VOCAB_MIN_SUPPORT captions in the training split, per language) and a GPU Newton solver for the SAME per-term
    # ridge-logistic objective (MLAXES_NEWTON_SOLVER=1), accepted on the same gradient residual (1e-5) as the L-BFGS path.
    # The stage directory gets a tag so nothing fitted under the unrestricted vocabulary is reused by batch index.
    vocab_min = int(os.environ.get('MLAXES_VOCAB_MIN_SUPPORT', '0'))
    newton = os.environ.get('MLAXES_NEWTON_SOLVER', '0') == '1'
    if vocab_min or newton:
        from explanatory_axes.multilevel import naming as NM
        import collections
        NM.Counter = collections.Counter; NM.VOCAB_MIN_SUPPORT = vocab_min
        pairs = [("    directory=store.out/'release'/'language'/(scores['model'][:12]+'-'+sha(Path(__file__))[:16]);directory.mkdir(parents=True,exist_ok=True)\n",
                  "    directory=store.out/'release'/'language'/(scores['model'][:12]+'-'+sha(Path(__file__))[:16]+'-vocab%d%s'%(VOCAB_MIN_SUPPORT,'-newton' if NEWTON_SOLVER else ''));directory.mkdir(parents=True,exist_ok=True)\n")]
        if vocab_min:
            pairs.append(("    vocabulary=sorted({(str(r.lang),str(t)) for r in development[train].itertuples() for t in r.terms})\n",
                          "    _support=Counter((str(r.lang),str(t)) for r in development[train].itertuples() for t in set(map(str,r.terms)))\n"
                          "    vocabulary=sorted(k for k,c in _support.items() if c>=VOCAB_MIN_SUPPORT)   # registered minimum support (MLAXES_VOCAB_MIN_SUPPORT)\n"))
        NM.NEWTON_SOLVER = newton
        naming_pairs += pairs
        if newton:
            import numpy as _np
            _warm = {}                                                        # warm start across the ridge grid of one batch (same X, Y)
            def fit_logistic_many_newton(X, Y, w, ridge, device='cpu', check_budget=lambda: None, max_iter=80, residual_tol=1e-7, chunk=32768):
                """Same objective as naming.fit_logistic_many (weighted mean logistic loss + ridge on the non-intercept coefficients,
                independent per term), solved by damped Newton steps batched over the terms; converged when max |gradient| <= 1e-5."""
                import torch
                x = torch.as_tensor(_np.asarray(X), dtype=torch.float64, device=device)
                y = torch.as_tensor(_np.asarray(Y), dtype=torch.float64, device=device)
                weight = torch.as_tensor(_np.asarray(w) / _np.sum(w), dtype=torch.float64, device=device)
                n, d = x.shape; K = y.shape[1]
                key = (id(Y), Y.shape, X.shape)
                b = _warm[key][1].clone() if key in _warm and _warm[key][0] is Y else torch.zeros(d, K, dtype=torch.float64, device=device)
                reg = torch.zeros(d, d, dtype=torch.float64, device=device); reg[1:, 1:] = torch.eye(d - 1, dtype=torch.float64, device=device) * 2 * ridge
                def value_grad_hess(b, need_hess=True):
                    val = torch.zeros(K, dtype=torch.float64, device=device); g = torch.zeros(d, K, dtype=torch.float64, device=device)
                    H = torch.zeros(K, d, d, dtype=torch.float64, device=device) if need_hess else None
                    for s0 in range(0, n, chunk):
                        xs = x[s0:s0 + chunk]; ys = y[s0:s0 + chunk]; ws = weight[s0:s0 + chunk]
                        eta = xs @ b; p = torch.sigmoid(eta)
                        val += (ws[:, None] * (torch.nn.functional.softplus(eta) - ys * eta)).sum(0)
                        g += xs.T @ (ws[:, None] * (p - ys))
                        if need_hess:
                            sw = ws[:, None] * p * (1 - p)                                   # (n_c, K)
                            H += (xs.unsqueeze(0) * sw.T.unsqueeze(2)).transpose(1, 2) @ xs       # (K, d, d) via batched GEMM
                    val += ridge * (b[1:] ** 2).sum(0); g[1:] += 2 * ridge * b[1:]
                    if need_hess: H += reg[None]
                    return val, g, H
                val, g, H = value_grad_hess(b); it = 0; converged = torch.zeros(K, dtype=torch.bool, device=device)
                while it < max_iter:
                    check_budget()
                    converged = g.abs().amax(0) <= residual_tol
                    if bool(converged.all()): break
                    step = torch.linalg.solve(H, g.T.unsqueeze(2)).squeeze(2).T                  # (d, K) Newton direction
                    t = torch.ones(K, dtype=torch.float64, device=device); accepted = torch.zeros(K, dtype=torch.bool, device=device)
                    for _ in range(25):                                                      # backtracking on each term's own objective
                        cand = b - step * t[None, :]
                        v2, _, _ = value_grad_hess(cand, need_hess=False)
                        ok = (v2 <= val - 1e-4 * t * (g * step).sum(0)) | converged
                        newly = ok & ~accepted
                        b = torch.where(newly[None, :], cand, b); accepted |= ok
                        if bool(accepted.all()): break
                        t = torch.where(accepted, t, t * 0.5)
                    val, g, H = value_grad_hess(b); it += 1
                converged = g.abs().amax(0) <= residual_tol
                _warm.clear(); _warm[key] = (Y, b.detach().clone())
                coef = b.cpu().numpy(); res = g.abs().amax(0).cpu().numpy(); conv = converged.cpu().numpy()
                return [dict(coefficients=coef[:, j].tolist(), converged=bool(conv[j]), reason='newton: gradient residual <= 1e-7' if conv[j] else 'newton: max iterations',
                             ridge=ridge, gradient_residual=float(res[j]), numerical_gradient_tolerance=residual_tol, iterations=it, solver='gpu-newton') for j in range(K)]
            NM.fit_logistic_many_lbfgs = NM.fit_logistic_many
            NM.fit_logistic_many = fit_logistic_many_newton
        SCOPE['characterization_design'] = dict(vocab_min_support=vocab_min, solver='gpu-newton' if newton else 'lbfgs', adapter_sha256=MODULE_SHA)
        _log(f'characterization design: vocabulary min support {vocab_min}; solver {"gpu-newton" if newton else "lbfgs"}; fresh stage directory tag')

    if naming_pairs:
        from explanatory_axes.multilevel import naming as NM2
        _replace(NM2, 'run', naming_pairs, __file__)
        _log(f'naming.run patched once with {len(naming_pairs)} replacements')

    # --- 4. the screen record carries the tranche (before the receipt binds it) --------------------------------------
    from explanatory_axes.multilevel import geographic as G
    inner = G.screen

    def screen(store, state, cfg, provider, directory, budget=None):
        heads, result = inner(store, state, cfg, provider, directory, budget)
        path = Path(directory) / 'screen.json'
        r = json.loads(path.read_text())
        r.setdefault('execution_scope', {})
        r['execution_scope']['tranche_24h'] = dict(SCOPE, refused=dict(counts))
        atomic_json(path, r)
        return heads, json.loads(path.read_text())
    G.screen = screen
    _log(f'installed: screen lengths {[int(x) for x in lengths]} x {len(ridges)} ridges at rank {rank}; search refinements '
         f'and joint descent unsearched; _campaign source before patch {campaign_sha[:12]}')
    return dict(adapter_sha256=MODULE_SHA, campaign_source_sha256_before=campaign_sha, scope=SCOPE,
                screen=dict(lengths=lengths, ridges=ridges, rank=rank), counts=counts)
