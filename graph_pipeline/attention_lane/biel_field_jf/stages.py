"""Stage orchestration of the joint field: bound inputs, one run lock per folder, atomic writes, resumable and immutable outputs.

  inputs    arm A authenticated (its final bundle re-verified; every reused artefact digested), table identity equal to arm A's, the capture-
            time and view sidecars copied from arm A and verified, protocols (rows equal to arm A's), the cell store identity  -> inputs/identity.json
  cells     the retained-cell store (cells.py; built once on EXTERNAL_2, outside any run folder; bound by digest)
  pairs     per protocol: the fit-only training pool, the stop set, the held-out evaluation sets (different-unit, same-unit)  -> runs/<p>/pairs/
  lambda    per protocol: lam_c measured at the arm-B initial state on fixed seeded fit batches (shared by every arm)         -> runs/<p>/lambda.json
  pretrain  per protocol: the cell adapter pretrained on fit rows (reconstruction only; stop rows' reconstruction stops it)  -> runs/<p>/adapter/
  fit       per protocol and arm (B | C_b | C_f | C), checkpointed, exact resume, immutable when complete                      -> runs/<p>/fits/<arm>/
Bindings digest this package's code identity (which includes arm A's and r3's), the table identity, the protocol row hashes, the atoms
binding, the arm spec, every upstream artefact's digest (pairs, lambda, adapter) and the recipe sha256; a folder holding another binding is
refused; a complete artefact is never rewritten. No fold starts from the descriptive fit; every fit is fresh from its seed (C and C_f from
the fold's own pretrained adapter)."""
import json, math, time
from pathlib import Path
import numpy as np, torch
from .common import (REPO, SC_OUT, SC_RECIPE, R3_OUT, FOOTPRINT, code_hashes, digest, sha_file, sha_array, save_json, load_json, save_npz, owned, now, mem, runtime, resolve as rpath)
from . import pairs as PR, jfield as JF, cells as CE, adapter as AD, fitting as JFT
from biel_field_sc import data as DA, scfield as SF, fitting as FT, stages as SCST, release as SCR
from biel_field_ms_r3 import spatial as R3SP

RHO_GRID = (0.1, 0.3, 1.0, 3.0)   # equals the recipe's lambda_c.rho_grid (checked)
ARMS = dict(B=dict(embedding='free', fit='sc', residual=True, W0='registered', alias='the selected weight-grid fit (selection.json)'),
            **{f'B_rho{r:g}': dict(embedding='free', fit='sc', residual=True, W0='registered', rho=r) for r in RHO_GRID}, C_b=dict(embedding='band_pca', fit='sc', residual=True, W0='registered'),
            C_f=dict(embedding='adapter_frozen', fit='sc', residual=True, W0='registered'), C=dict(embedding='adapter_joint', fit='joint', residual=True, W0='registered'),
            C_free=dict(embedding='adapter_joint', fit='joint', residual=False, W0=None, role='identifiability sensitivity of the exported field: residual-free limit (descriptive protocol only)'),
            C_weak=dict(embedding='adapter_joint', fit='joint', residual=True, W0='weak', role='identifiability sensitivity of the exported field: 8 x weaker prior (descriptive protocol only)'))
tag, run_dir = SCST.tag, SCST.run_dir


def load_recipe(path): return load_json(path), sha_file(path)


def table(cfg, out, log): return DA.SCTable(cfg['inputs']['cache'], out=out, log=log)


def table_and_protocol(cfg, protocol, out, log, T=None, rsha=None):
    """Arm A's resolver on this generation's bound identity (rows must equal the identity written by the inputs stage)."""
    return SCST.table_and_protocol(cfg, protocol, out, log, T, rsha)


# ------------------------------------------------------------------------------------------------------------------- inputs
def arm_a_identity(cfg, log):
    """Arm A authenticated: its final bundle verifies (pooled verdict recomputed, receipt, final.done), its pooled / receipt / final.done digests
    equal the recipe's, every reused fit and evaluation authenticates. Returns the identity record."""
    I = cfg['inputs']; scc, scr = SCST.load_recipe(str(rpath(I['sc_recipe'])))
    if scr != I['sc_recipe_sha256']: raise ValueError('arm A recipe differs from the one this recipe binds')
    for k, f in (('sc_pooled_sha256', 'pooled/pooled.json'), ('sc_receipt_sha256', 'engineering_receipt.json'), ('sc_final_done_sha256', 'logs/final.done')):
        if sha_file(SC_OUT / f) != I[k]: raise ValueError(f'arm A {f} differs from the recipe digest')
    ok, info = SCR.verify_final(scc, SC_OUT, scr, production=True, check_marker=True)
    if not ok: raise ValueError(f'arm A final bundle does not verify: {info}')
    rec = dict(sc_out=str(SC_OUT), recipe_sha256=scr, pooled_sha256=I['sc_pooled_sha256'], receipt_sha256=I['sc_receipt_sha256'], final_done_sha256=I['sc_final_done_sha256'], final_bundle='verified', protocols={})
    for p in cfg['protocol']['all']:
        if not p.startswith('campaign_fold:'): continue
        ok, info, c = SCR.authenticate_evaluation(SC_OUT, p, True)
        if not ok: raise ValueError(f'arm A evaluation of {p} refused: {info}')
        rec['protocols'][p] = dict(evaluation_complete_sha256=sha_file(SC_OUT / 'runs' / tag(p) / 'evaluation' / 'complete.json'), rows_npz_sha256=c['rows_npz_sha256'], fits={v: dict(binding=f['binding'], model_sha256=f['model_sha256']) for v, f in c['fits'].items()})
    log('inputs: arm A final bundle verified; ' + ', '.join(f'{p}: {len(v["fits"])} fits' for p, v in rec['protocols'].items())); return rec, scc, scr


def copy_sidecars(out, log):
    """The capture-time and view sidecars of arm A, copied with their digests verified (byte-identical)."""
    import shutil
    for name in ('capture_time_sidecar', 'view_sidecar'):
        for ext in ('.parquet', '.json'):
            src = SC_OUT / 'inputs' / f'{name}{ext}'; dst = Path(out) / 'inputs' / f'{name}{ext}'
            if dst.exists():
                if sha_file(dst) != sha_file(src): raise ValueError(f'{dst} differs from arm A\'s {name}')
                continue
            dst.parent.mkdir(parents=True, exist_ok=True); tmp = dst.with_name(dst.name + '.tmp'); shutil.copyfile(src, tmp); tmp.replace(dst)
            if sha_file(dst) != sha_file(src): raise ValueError(f'{name} copy differs from its source')
    log('inputs: sidecars copied from arm A (byte-identical)')


def inputs_stage(cfg, rsha, out, log, require_cells=True):
    out = Path(out); arm_a, scc, scr = arm_a_identity(cfg, log); copy_sidecars(out, log); T = table(cfg, out, log)
    sc_id = load_json(SC_OUT / 'inputs' / 'identity.json')
    if sc_id['table'] != T.identity: raise ValueError('table identity differs from arm A\'s')
    folds, fsha = DA.load_folds()
    if fsha != sc_id['folds_sha256']: raise ValueError('development folds differ from arm A')
    cells = None
    if require_cells:
        st = CE.Store(T, rpath(cfg['cells']['store']), verify=True); cells = st.identity
    ident = dict(table=T.identity, sidecar_check=T.sidecar_check, folds_sha256=fsha, arm_a=arm_a, cells=cells, protocols={}, code=code_hashes(), recipe_sha256=rsha, written=None)
    for prot in cfg['protocol']['all']:
        P = cfg['protocol']; pr = DA.resolve(T, prot, folds, P['stop_share'], P['seed']); a = sc_id['protocols'][prot]
        if any(a[f'{k}_rows_sha256'] != pr[f'{k}_rows_sha256'] for k in ('fit', 'stop', 'scored')): raise ValueError(f'{prot}: rows differ from arm A')
        ident['protocols'][prot] = dict(sizes=pr['sizes'], disclosure=pr['disclosure'], fit_rows_sha256=pr['fit_rows_sha256'], stop_rows_sha256=pr['stop_rows_sha256'], scored_rows_sha256=pr['scored_rows_sha256'],
                                        scored_units=int(len(np.unique(pr['unit'][pr['scored']]))) if len(pr['scored']) else 0)
    ident['written'] = now(); save_json(out / 'inputs' / 'identity.json', ident); log('inputs: ' + json.dumps({p: v['sizes'] for p, v in ident['protocols'].items()})); return 0


def cells_stage(cfg, rsha, out, log, limit=None, workers=8):
    """The store is built outside any run folder, from arm A's verified table view (its sidecar, read-only), so it precedes `inputs`."""
    import biel_field.codes as CD
    T = table(cfg, SC_OUT, log); Cc = CD.Cache(DA.CACHE_ROOT / cfg['inputs']['cache']).load(['rows', 'cells', 'cells_ok'])
    if not np.array_equal(Cc['rows'], T.rows): raise ValueError('cache cell rows differ from the table rows')
    CE.build(T, Cc['cells'], Cc['cells_ok'], log, rpath(cfg['cells']['store']), workers, limit); return 0


# ------------------------------------------------------------------------------------------------------------------- atoms (authenticated reuse)
def load_atoms(protocol, keys=SCST.ATOM_KEYS):
    """r3 atoms for campaign folds, arm A's own atoms for descriptive_campaign (both authenticated by their recorded digests)."""
    return SCST.load_atoms(SC_OUT, protocol, keys)


# ------------------------------------------------------------------------------------------------------------------- pairs
def pairs_binding(cfg, T, pr, rsha): return digest(dict(code=code_hashes(), table=T.identity, protocol={k: pr[k] for k in ('protocol', 'fit_rows_sha256', 'stop_rows_sha256', 'scored_rows_sha256')}, pairs=cfg['pairs'], recipe_sha256=rsha))


def edges_of(cfg): return tuple(float('inf') if e == 'inf' else float(e) for e in cfg['pairs']['edges_m'])


def pairs_stage(cfg, rsha, protocol, out, log):
    folder = run_dir(out, protocol) / 'pairs'; Pc = cfg['pairs']; E = edges_of(cfg)
    with owned(folder):
        T, pr, _ = table_and_protocol(cfg, protocol, out, log, rsha=rsha); b = pairs_binding(cfg, T, pr, rsha); jp = folder / 'pairs.json'
        if jp.exists():
            j = load_json(jp)
            if j.get('binding') != b: raise ValueError(f'pairs refused: {folder} holds a different binding')
            if j.get('status') == 'complete': log(f'pairs complete ({protocol}); immutable'); return 0
        unit = pr['unit']; sets = dict(train=(pr['fit'], Pc['pool_per_bin'], 'different_unit', 0), stop=(pr['stop'], Pc['stop_per_bin'], 'different_unit', 1))
        if len(pr['scored']): sets.update(eval_diff=(pr['scored'], Pc['eval_per_bin'], 'different_unit', 2), eval_same=(pr['scored'], Pc['eval_same_unit_per_bin'], 'same_unit', 3))
        rec = dict(status='building', binding=b, protocol=protocol, sets={}); t0 = time.time()
        for name, (rows, nb, rel, off) in sets.items():
            P = PR.build(T, rows, unit, nb, Pc['seed'] + off, rel, E); save_npz(folder / f'{name}.npz', **{k: P[k] for k in ('i', 'j', 'bin', 'sep_m')})
            rec['sets'][name] = dict(npz_sha256=sha_file(folder / f'{name}.npz'), relation=rel, population=P['population'], captures=P['captures'], counts=P['counts'], attempts=P['attempts'], skipped=P['skipped'], seed=P['seed'], n_per_bin=P['n_per_bin'],
                                     unsupported_bins=[k for k, v in P['counts'].items() if v == 0])
            log(f"pairs {protocol} {name}: {int(sum(P['counts'].values()))} pairs ({sum(1 for v in P['counts'].values() if v == 0)} empty bins)")
        rec.update(status='complete', edges_m=list(cfg['pairs']['edges_m']), seconds=round(time.time() - t0, 1), code=code_hashes(), written=now()); save_json(jp, rec)
    return 0


def load_pairs(out, protocol, name):
    folder = run_dir(out, protocol) / 'pairs'; j = load_json(folder / 'pairs.json')
    if j.get('status') != 'complete': raise ValueError(f'pairs of {protocol} incomplete')
    s = j['sets'].get(name)
    if s is None: raise ValueError(f'{protocol}: pair set {name} absent')
    if sha_file(folder / f'{name}.npz') != s['npz_sha256']: raise ValueError(f'{protocol}: pair set {name} differs from its recorded sha256')
    with np.load(folder / f'{name}.npz') as z: return {k: z[k] for k in z.files}, j


# ------------------------------------------------------------------------------------------------------------------- shared setup
def base_setup(cfg, rsha, protocol, out, log, T=None, atoms=None):
    """Everything every arm needs, from FIT rows only (arm A's setup without its model): table, protocol, atoms, capped weights, campaign
    index, atom units, the starting log-marginal."""
    F = cfg['field']; Bc = cfg['balancing']; fp = load_json(FOOTPRINT)
    T, pr, ident = table_and_protocol(cfg, protocol, out, log, T, rsha); A, am = atoms if atoms is not None else load_atoms(protocol); fit, stop = pr['fit'], pr['stop']
    if not np.array_equal(A['fit'], fit) or not np.array_equal(A['stop'], stop): raise ValueError('atoms were built for different fit / stop rows')
    unit = pr['unit']; atoms_ = A['atoms']; atom_unit = unit[atoms_]
    if (atom_unit < 0).any(): raise ValueError('an atom has no campaign unit')
    w, wrep = DA.capped_weights(T, fit, unit, Bc['radius_m'], Bc['tau_captures']); CI = DA.campaign_index(T, fit)
    ok = np.array([np.any(atom_unit != u) for u in np.unique(unit[fit])])
    if not ok.all(): raise ValueError('a campaign unit owns every atom: own-campaign masking would leave no admissible atom')
    marg = np.bincount(A['nearest_atom_fit'], weights=w, minlength=len(atoms_)) + 1e-6
    return dict(T=T, pr=pr, ident=ident, A=A, am=am, fit=fit, stop=stop, unit=unit, atoms=atoms_, atom_unit=atom_unit, w=w, wrep=wrep, CI=CI, log_marg=np.log(marg / marg.sum()), fp=fp)


def new_model(cfg, S, arm, embeddings=None, adapter_state=None):
    F = cfg['field']; R = cfg['residual']; CI = S['CI']; torch.manual_seed(F['seed'])
    args = (len(S['atoms']), S['fp'], F['cell_sizes_m'], F['features_per_level'], F['hidden'], S['log_marg'], CI['provider'], CI['omega_p'], CI['omega_kp'], R['rank_q'], ARMS[arm]['residual'], F['seed'])
    if ARMS[arm]['embedding'] == 'free': return SF.SharedCampaignField(*args)
    m = JF.FactorisedField(*args, d_lat=cfg['adapter']['d_lat'], embeddings=embeddings)
    if ARMS[arm]['embedding'] == 'adapter_joint':
        am = AD.AdapterModel(cfg['adapter']); am.load_state_dict(adapter_state); m.adapter = am.enc; m.decoders = am.dec
    return m


# ------------------------------------------------------------------------------------------------------------------- lambda_c
def lambda_binding(cfg, S, pairs_rec, rsha): return digest(dict(code=code_hashes(), table=S['T'].identity, protocol={k: S['pr'][k] for k in ('protocol', 'fit_rows_sha256')}, atoms=S['am']['binding'], pairs=pairs_rec['binding'], lambda_c=cfg['lambda_c'], field=cfg['field'], recipe_sha256=rsha))


def lambda_stage(cfg, rsha, protocol, out, log, device='cpu'):
    path = run_dir(out, protocol) / 'lambda.json'
    with owned(path.parent, 'lambda.lock'):
        S = base_setup(cfg, rsha, protocol, out, log); P, pj = load_pairs(out, protocol, 'train'); b = lambda_binding(cfg, S, pj, rsha)
        if path.exists():
            j = load_json(path)
            if j.get('binding') != b: raise ValueError('lambda refused: another binding')
            log(f"lambda {protocol}: complete (base rate {j['lam_c_base']:.4f}); immutable"); return 0
        dev = torch.device(device); model = new_model(cfg, S, 'B').to(dev); L = cfg['lambda_c']; F = cfg['field']; fns = make_objective(cfg, S, P, dev)
        g = np.random.default_rng(L['seed']); obs, pair = [], []
        for k in range(L['batches']):
            sl = np.sort(g.choice(len(S['fit']), min(F['batch'], len(S['fit'])), replace=False)); rng = np.random.default_rng([L['seed'], k])
            obs.append(lambda sl=sl, rng=rng: fns['obs'](model, sl, np.random.default_rng(rng.integers(2 ** 63)), dev)[0]); pair.append(lambda rng=rng: fns['pair'](model, np.random.default_rng(rng.integers(2 ** 63)), dev)[0])
        rec = JF.measure_lambda_c(model, obs, pair, 1.0); rec['lam_c_base'] = rec.pop('lam_c'); rec.update(binding=b, protocol=protocol, device=device, rho_grid=list(L['rho_grid']), code=code_hashes(), written=now()); save_json(path, rec)
        log(f"lambda {protocol}: base rate {rec['lam_c_base']:.4f} (G_obs {rec['G_obs']:.4f}, G_pair {rec['G_pair']:.4f}); weights {[round(r * rec['lam_c_base'], 4) for r in L['rho_grid']]}")
    return 0


def load_lambda(out, protocol):
    j = load_json(run_dir(out, protocol) / 'lambda.json'); return j


# ------------------------------------------------------------------------------------------------------------------- objective (all arms)
def make_objective(cfg, S, P, dev, lam_c=None):
    """Batch closures: 'obs' (arm A's objective: pointwise ES + neighbourhood term, own codes, own-campaign masking, capped weights) and 'pair'
    (the recurring pair term on n_b pairs per bin from the fit-only pool on campaign-marginal laws, its own random stream: the pair
    sample and the campaign draws). lam_c None = the pair term is not added."""
    T, A = S['T'], S['A']; F = cfg['field']; fit = S['fit']; X = T.coords[fit]; d = A['d_bands_fit']; cap = T.capture[fit]; unit = S['unit'][fit]; kidx = S['CI']['row_kidx']; w = S['w']
    ac = torch.as_tensor(T.capture[S['atoms']], device=dev); au = torch.as_tensor(S['atom_unit'], device=dev); Dpp = torch.as_tensor(A['Dpp_bands'], dtype=torch.float32, device=dev); W_total = float(w.sum())
    rungs, pos_in_fit, fac = [], None, None
    if F['lam'] > 0:
        I = R3SP.CaptureIndex(T.coords, T.capture, fit, T.campaign, T.provider); rungs = [(I, R3SP.lattice_nodes(I, r, S['fp'])[1]) for r in F['nbr_radii_m']]
        pos_in_fit = np.full(T.n, -1, np.int64); pos_in_fit[fit] = np.arange(len(fit)); _, inv, cnt = np.unique(cap, return_inverse=True, return_counts=True); fac = w * cnt[inv]
    t = lambda a, dt=None: torch.as_tensor(a if dt is None else np.asarray(a, dt), device=dev)
    def obs(m, sl, rng, dev_):
        nodes = SCST.node_batch(rungs, pos_in_fit, rng, F['nodes_per_rung'], F['members_per_node'], X, d, cap, unit, kidx, fac, dev_) if F['lam'] > 0 else None
        return SF.batch_loss(m, t(X[sl]), t(d[sl], np.float32), t(w[sl], np.float32), t(cap[sl]), t(unit[sl]), t(kidx[sl]), ac, au, Dpp, 'own_campaign', W_total, nodes, F['lam'])
    pos_fit = np.full(T.n, -1, np.int64); pos_fit[fit] = np.arange(len(fit)); bins_idx = PR.by_bin(P); n_bins = len(cfg['pairs']['edges_m']) - 1; nb = cfg['pairs']['batch_per_bin']; law = cfg['pairs'].get('law', 'campaign_marginal')
    if (pos_fit[P['i']] < 0).any() or (pos_fit[P['j']] < 0).any(): raise ValueError('a training pair holds a row outside the fit rows')
    def pair(m, rng, dev_):
        q = PR.batch_from(bins_idx, nb, rng); i, j = pos_fit[P['i'][q]], pos_fit[P['j'][q]]; delta = torch.linalg.vector_norm(t(T.bands(fit[i])) - t(T.bands(fit[j])), dim=-1)
        return JF.pair_loss(m, t(X[i]), t(X[j]), t(kidx[i]), t(kidx[j]), t(cap[i]), t(cap[j]), t(unit[i]), t(unit[j]), delta, t(P['bin'][q].astype(np.int64)), ac, au, Dpp, n_bins, rng, law)
    return dict(obs=obs, pair=pair, W_total=W_total, X=X, d=d, cap=cap, unit=unit, kidx=kidx, w=w, ac=ac, au=au, Dpp=Dpp)


def make_stop(cfg, S, Pstop, dev, lam_c):
    """Stop rule: arm A's, exactly (unseen-campaign provider-law ES on the stop campaigns, original weights): every arm stops on photograph
    prediction (a combined rule stopped a synthetic boundary fit early and worsened its held-out pair score); the stop pairs' pair score under
    the unseen-campaign provider laws of both photographs (independent across campaigns) is computed every epoch and REPORTED in the curves.
    Returns (stop_fn, parts_fn)."""
    T, A = S['T'], S['A']; stop = S['stop']; Xs = T.coords[stop]; ds = A['d_bands_stop']; ws = DA.capture_weights(T.capture, stop); ps = T.provider[stop]; Dpp = torch.as_tensor(A['Dpp_bands'], dtype=torch.float32, device=dev)
    pos = np.full(T.n, -1, np.int64); pos[stop] = np.arange(len(stop)); i, j = pos[Pstop['i']], pos[Pstop['j']]
    if (i < 0).any() or (j < 0).any(): raise ValueError('a stop pair holds a row outside the stop rows')
    delta = np.linalg.norm(T.bands(stop[i]) - T.bands(stop[j]), axis=1).astype(np.float32); bins = Pstop['bin'].astype(np.int64); n_bins = len(cfg['pairs']['edges_m']) - 1
    def laws(m, dev_):
        out = np.empty((len(stop), len(S['atoms'])), np.float32)
        with torch.no_grad():
            for s in range(0, len(stop), 4096): out[s:s + 4096] = SF.predictive(m, torch.from_numpy(Xs[s:s + 4096]).to(dev_), torch.as_tensor(ps[s:s + 4096], device=dev_).long(), 'provider').cpu().numpy()
        return out
    def parts(m, dev_):
        Pl = laws(m, dev_); tot = 0.0; wt = 0.0
        with torch.no_grad():
            for s in range(0, len(stop), 4096):
                es = SF.es_mixture(torch.from_numpy(Pl[s:s + 4096]).to(dev_), torch.from_numpy(np.asarray(ds[s:s + 4096], np.float32)).to(dev_), Dpp); ww = torch.from_numpy(ws[s:s + 4096].astype(np.float32)).to(dev_); tot += float((es * ww).sum()); wt += float(ww.sum())
            mu = JF.expected_pair_distance(torch.from_numpy(Pl[i]).to(dev_), torch.from_numpy(Pl[j]).to(dev_), Dpp); sc_ = JF.pair_score(torch.from_numpy(delta).to(dev_), mu).cpu().numpy()
        per = {int(b): float(sc_[bins == b].mean()) for b in np.unique(bins)}; pair = float(np.mean(list(per.values()))) if per else 0.0
        return dict(es=tot / wt, pair=pair, per_bin=per, stop=tot / wt)   # arm A's stop rule; the stop pairs' score is reported, never used to stop
    return (lambda m, dev_: parts(m, dev_)['stop']), parts


# ------------------------------------------------------------------------------------------------------------------- adapter pretraining
def adapter_inputs(cfg, T, store, rows, dev):
    """Unit cells, positions, validity and relation profiles of table rows (positions / validity from the cache, directions from the store)."""
    q = store.directions(rows); ok = T.cells_ok[rows]; u = torch.as_tensor(CE.unit(q, ok), device=dev); pos = torch.as_tensor(np.asarray(T.cell_pos[rows], np.float32), device=dev)
    return u, pos, torch.as_tensor(np.asarray(ok, bool), device=dev), torch.as_tensor(T.rel(rows), device=dev)


def attach_cells(cfg, T):
    """Cell positions / validity of every cache row (the cached `pos` and `cells_ok`), attached to the table once."""
    if getattr(T, 'cell_pos', None) is not None: return T
    import biel_field.codes as CD
    Cc = CD.Cache(DA.CACHE_ROOT / cfg['inputs']['cache']).load(['rows', 'cells', 'cells_ok', 'pos'])
    if not np.array_equal(Cc['rows'], T.rows): raise ValueError('cache cell rows differ from the table rows')
    T.cells, T.cells_ok, T.cell_pos = Cc['cells'], Cc['cells_ok'], Cc['pos']; return T


def pretrain_binding(cfg, S, store, rsha): return digest(dict(code=code_hashes(), table=S['T'].identity, protocol={k: S['pr'][k] for k in ('protocol', 'fit_rows_sha256', 'stop_rows_sha256')}, cells=store.identity, adapter=cfg['adapter'], recipe_sha256=rsha))


def pretrain_stage(cfg, rsha, protocol, out, log, device='cpu', stop_after_batches=None, epochs=None, deadline_unix=None):
    folder = run_dir(out, protocol) / 'adapter'
    with owned(folder, 'run.lock'):
        S = base_setup(cfg, rsha, protocol, out, log); T = attach_cells(cfg, S['T']); store = CE.Store(T, rpath(cfg['cells']['store'])); Ac = cfg['adapter']; Pc = dict(Ac['pretrain'])
        if epochs is not None: Pc['epochs'] = int(epochs)
        b = pretrain_binding(cfg, S, store, rsha); dev = torch.device(device); torch.manual_seed(Pc['seed']); model = AD.AdapterModel(Ac)
        fit, stop = S['fit'], S['stop']; base, base_rows = pretrain_baselines(cfg, S, T, store)
        def terms(m, rows, dev_):
            u, pos, ok, rel = adapter_inputs(cfg, T, store, rows, dev_); e = m.enc(u, pos, ok, rel)
            return AD.rec_terms(m.dec, e, torch.as_tensor(T.bands(rows), device=dev_), torch.as_tensor(T.img(rows), device=dev_), rel, u, pos, ok)
        def batch_fn(m, sl, rng, dev_):
            loss, fr = AD.rec_loss(terms(m, fit[np.sort(sl)], dev_), base); return loss, dict(obs=float(loss.detach()), **fr)
        def stop_fn(m, dev_):
            tot, n = 0.0, 0
            with torch.no_grad():
                for s in range(0, len(stop), 1024): l, _ = AD.rec_loss(terms(m, stop[s:s + 1024], dev_), base); k = len(stop[s:s + 1024]); tot += float(l) * k; n += k
            return tot / n
        D = dict(n_fit=len(fit), batch_fn=batch_fn, stop_fn=stop_fn)
        cfg_fit = dict(epochs=Pc['epochs'], batch=Pc['batch'], lr_grid=0.0, lr_mlp=Pc['lr'], weight_decay=Pc['weight_decay'], patience=Pc['patience'], min_delta=Pc['min_delta'], seed=Pc['seed'], lr_residual=0.0)
        st = FT.fit(model, D, cfg_fit, folder, device, log, b, cfg['field']['checkpoint_seconds'], stop_after_batches, deadline_unix, None, registered_epochs=Ac['pretrain']['epochs'])
        if st.get('status') == 'complete' and not (folder / 'baselines.json').exists(): save_json(folder / 'baselines.json', dict(baselines=base, rows=int(len(base_rows)), rows_sha256=sha_array(T.rows[base_rows]), binding=b, written=now()))
        if st.get('status') == 'complete' and not (folder / 'reconstruction.json').exists():   # per-path reconstruction of the stop rows at the best state (diagnostic record)
            best = AD.AdapterModel(Ac); best.load_state_dict(torch.load(folder / 'field_model.pt', map_location='cpu', weights_only=False)['model']); best.to(dev).eval(); acc = {}
            with torch.no_grad():
                for s0 in range(0, len(stop), 1024):
                    r_ = stop[s0:s0 + 1024]
                    for k, v in terms(best, r_, dev).items(): acc[k] = acc.get(k, 0.0) + float(v) * len(r_)
            save_json(folder / 'reconstruction.json', dict(stop_rows=int(len(stop)), mean_loss={k: v / len(stop) for k, v in acc.items()}, fraction_of_baseline={k: (v / len(stop)) / base[k] for k, v in acc.items() if base.get(k, 0) > 0},
                                                          definition='per access path: mean loss on the stop rows / the fit-row constant predictor\'s loss (bands, image, relations MSE; cells 1 - cosine)', binding=b, written=now()))
        return 0 if st.get('status') in ('complete', 'interrupted') else (3 if st.get('status') == 'deadline' else 1)


def pretrain_baselines(cfg, S, T, store):
    """The reconstruction baselines (fit-row mean predictors' losses) on a seeded sample of fit rows: deterministic, so a reader recomputes
    and compares them rather than trusting the stored file."""
    Ac = cfg['adapter']; g = np.random.default_rng(Ac['pretrain']['seed']); base_rows = np.sort(g.choice(S['fit'], min(Ac['baseline_rows'], len(S['fit'])), replace=False))
    def chunks():   # one 2,048-row chunk of unit cells in memory at a time (a full 16,384-row float64 copy would be 8.6 GB)
        for s0 in range(0, len(base_rows), 2048):
            u, pos, ok, rel = adapter_inputs(cfg, T, store, base_rows[s0:s0 + 2048], 'cpu'); yield u.numpy(), ok.numpy()
    return AD.baselines(T.bands(base_rows), T.img(base_rows), T.rel(base_rows), None, None, cells=AD.cells_baseline(chunks)), base_rows


def load_adapter(cfg, rsha, protocol, out, log, S=None):
    """The protocol's pretrained adapter, verified: complete, model digest, binding equal to the current setup, and the stored
    reconstruction baselines equal to their recomputation (they scale the joint arm's reconstruction term)."""
    folder = run_dir(out, protocol) / 'adapter'; st = load_json(folder / 'status.json')
    if st.get('status') != 'complete': raise ValueError(f'adapter of {protocol} incomplete')
    if sha_file(folder / 'field_model.pt') != st['field_model_sha256']: raise ValueError('adapter model differs from its recorded sha256')
    S = S or base_setup(cfg, rsha, protocol, out, log); T = attach_cells(cfg, S['T']); store = CE.Store(T, rpath(cfg['cells']['store']))
    if pretrain_binding(cfg, S, store, rsha) != st['binding']: raise ValueError('adapter binding differs from the current setup')
    ck = torch.load(folder / 'field_model.pt', map_location='cpu', weights_only=False); base = load_json(folder / 'baselines.json'); again, _ = pretrain_baselines(cfg, S, T, store)
    if base.get('binding') != st['binding'] or set(base['baselines']) != set(again) or any(abs(base['baselines'][k] - again[k]) > 1e-9 * max(1.0, abs(again[k])) for k in again):
        raise ValueError('adapter baselines differ from their recomputation')
    return ck['model'], st, base, store


@torch.no_grad()
def atom_embeddings(cfg, enc, T, store, atoms, dev, batch=512):
    enc = enc.to(dev).eval(); out = []
    for s in range(0, len(atoms), batch): u, pos, ok, rel = adapter_inputs(cfg, T, store, atoms[s:s + batch], dev); out.append(enc(u, pos, ok, rel).float().cpu())
    return torch.cat(out)


# ------------------------------------------------------------------------------------------------------------------- weight selection
def selection_binding(cfg, grid_status, a_status_sha, rsha): return digest(dict(code=code_hashes(), grid={k: v['binding'] for k, v in sorted(grid_status.items())}, arm_a=a_status_sha, rule=cfg['lambda_c']['selection'], margin=cfg['lambda_c']['selection_margin'], recipe_sha256=rsha))


def choose_rho(grid, ref_es, margin):
    """The registered selection rule over {rho: (stop ES at the best epoch, stop-pair score at the best epoch)}: admissible = stop ES <= arm
    A's stop ES + margin (a fit that buys pair score with photograph prediction, e.g. a collapsed broad law, is excluded); rho* = the
    admissible rho with the lowest stop-pair score (exact ties: the smaller rho); none admissible: the smallest rho, flagged. Returns
    (rho*, admissible, flagged)."""
    ok = sorted(r for r, (es, pr) in grid.items() if es <= ref_es + margin)
    if not ok: return min(grid), [], True
    return min(ok, key=lambda r: (grid[r][1], r)), ok, False


def select_stage(cfg, rsha, protocol, out, log, device='cpu'):
    """rho* of a protocol from its weight-grid fits by choose_rho on the fold's STOP campaigns only (never scored rows). Arm A (exactly the
    lam_c = 0 limit of arm B) is the reference: its authenticated fit is re-scored on the same stop rows and stop pairs; its recomputed stop
    ES must equal its recorded best stop score (tolerance 1e-4) or the stage refuses."""
    L = cfg['lambda_c']
    if [float(r) for r in L['rho_grid']] != list(RHO_GRID): raise ValueError(f"the recipe's rho grid {L['rho_grid']} differs from the package's {RHO_GRID}")
    path = run_dir(out, protocol) / 'selection.json'; grid = {}
    for r in RHO_GRID:
        f = run_dir(out, protocol) / 'fits' / f'B_rho{r:g}'; st = load_json(f / 'status.json')
        if st.get('status') != 'complete' or sha_file(f / 'field_model.pt') != st['field_model_sha256'] or st.get('curves_sha256') is None or sha_file(f / 'curves.json') != st['curves_sha256']: raise ValueError(f'grid fit B_rho{r:g} of {protocol} incomplete or altered')
        grid[r] = st
    af = SC_OUT / 'runs' / tag(protocol) / 'fits' / 'sc'; ast = load_json(af / 'status.json')
    if ast.get('status') != 'complete' or sha_file(af / 'field_model.pt') != ast['field_model_sha256']: raise ValueError('arm A fit of this protocol incomplete or altered')
    b = selection_binding(cfg, {f'{r:g}': st for r, st in grid.items()}, sha_file(af / 'status.json'), rsha)
    with owned(path.parent, 'select.lock'):
        if path.exists():
            j = load_json(path)
            if j.get('binding') != b: raise ValueError('selection refused: another binding')
            log(f"select {protocol}: complete (rho* {j['rho']:g}); immutable"); return 0
        vals = {}
        for r, st in grid.items():
            cv = [c for c in load_json(run_dir(out, protocol) / 'fits' / f'B_rho{r:g}' / 'curves.json') if c['epoch'] == st['best_epoch']]
            if len(cv) != 1 or 'stop_parts' not in cv[0] or abs(cv[0]['stop_parts']['es'] - st['best_stop']) > 1e-9: raise ValueError(f'grid fit B_rho{r:g}: the best epoch has no matching stop parts')
            vals[r] = (float(cv[0]['stop_parts']['es']), float(cv[0]['stop_parts']['pair']))
        S = base_setup(cfg, rsha, protocol, out, log); Ps, _ = load_pairs(out, protocol, 'stop'); dev = torch.device(device)
        scc, scr = SCST.load_recipe(str(SC_RECIPE)); mA = SCST.load_fit(scc, scr, protocol, 'sc', SC_OUT, log, T=S['T'], atoms=(S['A'], S['am']))[0].to(dev)
        pa = make_stop(cfg, S, Ps, dev, 0.0)[1](mA, dev); auth = abs(pa['es'] - float(ast['best_stop']))
        if auth > 1e-4: raise ValueError(f"arm A's recomputed stop ES {pa['es']:.6f} differs from its recorded best stop score {ast['best_stop']:.6f}")
        ref = float(ast['best_stop']); margin = float(L['selection_margin']); rho, ok, flagged = choose_rho(vals, ref, margin)
        rec = dict(binding=b, protocol=protocol, rho=rho, admissible=ok, flagged=flagged, margin=margin, rule=L['selection'],
                   arm_a=dict(best_stop=ref, recomputed_stop_es=pa['es'], stop_pair=pa['pair'], stop_pair_per_bin=pa['per_bin'], authentication_abs_diff=auth),
                   grid={f'{r:g}': dict(lam_c=None, stop_es=vals[r][0], stop_pair=vals[r][1], best_epoch=st['best_epoch'], epochs_run=st['epochs_run'], stopped_by=st['stopped_by'], binding=st['binding'], curves_sha256=st['curves_sha256']) for r, st in grid.items()},
                   lam_c_base=load_lambda(out, protocol)['lam_c_base'], device=device, code=code_hashes(), written=now())
        for r in grid: rec['grid'][f'{r:g}']['lam_c'] = r * rec['lam_c_base']
        save_json(path, rec)
    log(f"select {protocol}: rho* {rho:g} (admissible {ok}; arm A stop ES {ref:.5f}, stop pair {pa['pair']:.5f}; grid " + ', '.join(f'{r:g}: ES {e:.5f} pair {q:.5f}' for r, (e, q) in vals.items()) + ')' + (' FLAGGED: no admissible weight' if flagged else ''))
    return 0


def load_selection(out, protocol):
    j = load_json(run_dir(out, protocol) / 'selection.json'); return j


def resolve_arm(out, protocol, arm):
    """'B' is the selected weight-grid fit; every other arm is itself."""
    return f"B_rho{float(load_selection(out, protocol)['rho']):g}" if arm == 'B' else arm


# ------------------------------------------------------------------------------------------------------------------- fits
def fit_setup(cfg, rsha, protocol, arm, out, log, T=None, atoms=None, device='cpu'):
    """Setup of one arm's fit: the base setup, the pair pools, lam_c, the arm's embeddings / adapter and the binding (every upstream digest)."""
    if arm == 'B': raise ValueError('arm B is resolved to its selected weight-grid fit (resolve_arm); it is never fitted under that name')
    S = base_setup(cfg, rsha, protocol, out, log, T, atoms); P, pj = load_pairs(out, protocol, 'train'); Ps, _ = load_pairs(out, protocol, 'stop'); lam = dict(load_lambda(out, protocol))
    if lam.get('binding') != lambda_binding(cfg, S, pj, rsha): raise ValueError('lambda record binding differs from the current setup')
    if 'rho' in ARMS[arm]: lam.update(rho=ARMS[arm]['rho'], lam_c=ARMS[arm]['rho'] * lam['lam_c_base'], selection=None)
    else:
        sj = load_selection(out, protocol); lam.update(rho=sj['rho'], lam_c=sj['rho'] * lam['lam_c_base'], selection=sj['binding'])
    emb, ad_state, ad_rec, store = None, None, None, None; Ae = ARMS[arm]['embedding']
    if Ae == 'band_pca':
        emb, ad_rec = JF.band_pca_embeddings(S['T'].bands(S['fit']), S['T'].bands(S['atoms']), cfg['adapter']['d_lat'])
    elif Ae in ('adapter_frozen', 'adapter_joint'):
        ad_state, st, base, store = load_adapter(cfg, rsha, protocol, out, log, S); ad_rec = dict(adapter_binding=st['binding'], adapter_model_sha256=st['field_model_sha256'], baselines=base['baselines'])
        am_ = AD.AdapterModel(cfg['adapter']); am_.load_state_dict(ad_state); emb = atom_embeddings(cfg, am_.enc, S['T'], store, S['atoms'], device)
    spec = dict(arm=arm, A=ARMS[arm], field=cfg['field'], residual=cfg['residual'], balancing=cfg['balancing'], pairs=pj['binding'], lam_c=lam['lam_c'], rho=lam['rho'], selection=lam['selection'], lambda_binding=lam['binding'], adapter=ad_rec if Ae != 'band_pca' else None,
                band_pca=ad_rec if Ae == 'band_pca' else None, joint=cfg['adapter']['joint'] if Ae == 'adapter_joint' else None, init='fresh', seed=cfg['field']['seed'])
    binding = digest(dict(code=code_hashes(), table=S['T'].identity, protocol={k: S['pr'][k] for k in ('protocol', 'fit_rows_sha256', 'stop_rows_sha256')}, atoms=S['am']['binding'], spec=spec, recipe_sha256=rsha))
    model = new_model(cfg, S, arm, emb, ad_state); S.update(P=P, Ps=Ps, lam=lam, spec=spec, binding=binding, model=model, arm=arm, store=store, ad_base=(ad_rec or {}).get('baselines'))
    return S


def fit_stage(cfg, rsha, protocol, arm, out, log, device='cpu', stop_after_batches=None, epochs=None, deadline_unix=None):
    folder = run_dir(out, protocol) / 'fits' / arm
    with owned(folder, 'run.lock'):
        S = fit_setup(cfg, rsha, protocol, arm, out, log, device=device); st = train(cfg, S, folder, device, log, stop_after_batches, epochs, deadline_unix)
        return 0 if st.get('status') in ('complete', 'interrupted') else (3 if st.get('status') == 'deadline' else 1)


def train(cfg, S, folder, device, log, stop_after_batches=None, epochs=None, deadline_unix=None):
    """Fit one arm from its setup (fit_setup, or synthetic.setup in the battery): arm A's prior calibration and post-fit diagnostics, the
    objective of make_objective with lam_c x the pair term, the stop rule of make_stop; the joint arm adds the reconstruction term and
    recomputes the atom embeddings every step (geographic gradient scaled by gamma)."""
    F = dict(cfg['field']); R = cfg['residual']; arm = S['arm']; joint = ARMS[arm]['embedding'] == 'adapter_joint'; residual = ARMS[arm]['residual']
    Rw = dict(registered=(R['W0_campaign'], R['W0_provider']), weak=(R['W0_campaign_weak'], R['W0_provider_weak'])).get(ARMS[arm]['W0'])
    if epochs is not None: F['epochs'] = int(epochs)
    st0 = FT.complete_status(folder, S['binding'], F['epochs'])
    if st0 is not None: log(f'fit complete: {folder.name} is immutable; a complete fit is not re-entered'); return st0
    dev = torch.device(device); model = S['model'].to(dev); lam_c = float(S['lam']['lam_c']); fns = make_objective(cfg, S, S['P'], dev); stop_fn, stop_parts = make_stop(cfg, S, S['Ps'], dev, lam_c)
    X, d, cap, unit, kidx, w = fns['X'], fns['d'], fns['cap'], fns['unit'], fns['kidx'], fns['w']; T = S['T']; Jc = cfg['adapter']['joint']
    if joint:
        T = attach_cells(cfg, T); store = S['store']; atoms_t = adapter_inputs(cfg, T, store, S['atoms'], 'cpu'); atoms_t = tuple(x.to(dev) for x in atoms_t); base = S['ad_base']
    def refresh(m):   # the joint arm's embeddings for no-gradient passes (prior calibration, stop rule): recomputed from the current adapter
        if joint:
            with torch.no_grad(): m.set_embeddings(None); m.E.copy_(m.adapter(*atoms_t))
    def epoch_start(m, dev_, epoch):
        refresh(m); kap = SF.measure_kappa(m, X, d, w, cap, unit, T.capture[S['atoms']], S['atom_unit'], S['A']['Dpp_bands'], 'own_campaign', R['kappa_rows'], F['seed'], device, kidx=kidx, strict=(epoch == 0))
        if kap['positive']: rec = dict(SF.set_prior(m, kap['kappa'], *Rw), measurement=kap, epoch=int(epoch), kept_previous=False)
        else: rec = dict(lambda_campaign=float(m.lam_e), lambda_provider=float(m.lam_mu), measurement=kap, epoch=int(epoch), kept_previous=True)
        log(f"prior (epoch {epoch}): h {kap['h']:.5f}, lambda_campaign {rec['lambda_campaign']:.5f}"); return rec
    fit_rows = S['fit']
    def batch_fn(m, sl, rng, dev_):
        if joint:
            E = m.adapter(*atoms_t); m.set_embeddings(E.detach() + Jc['gamma'] * (E - E.detach()))
        loss, parts = fns['obs'](m, sl, rng, dev_)
        if lam_c > 0:
            pl, per = fns['pair'](m, np.random.default_rng([F['seed'], 7, int(rng.integers(2 ** 31))]), dev_); loss = loss + lam_c * pl; parts['pair'] = float(pl.detach())
        if joint:
            rr = np.sort(np.random.default_rng([F['seed'], 11, int(rng.integers(2 ** 31))]).choice(len(fit_rows), Jc['rec_batch'], replace=False)); rows = fit_rows[rr]
            u, pos, ok, rel = adapter_inputs(cfg, T, store, rows, dev_); e = m.adapter(u, pos, ok, rel)
            lr_, fr = AD.rec_loss(AD.rec_terms(m.decoders, e, torch.as_tensor(T.bands(rows), device=dev_), torch.as_tensor(T.img(rows), device=dev_), rel, u, pos, ok), base)
            loss = loss + Jc['beta'] * lr_; parts['rec'] = float(lr_.detach()); m.set_embeddings(None)
        return loss, parts
    def stop_wrapped(m, dev_): refresh(m); return stop_fn(m, dev_)
    def parts_wrapped(m, dev_): refresh(m); p = stop_parts(m, dev_); return dict(es=p['es'], pair=p['pair'], per_bin=p['per_bin'])
    def post_fit(m, folder_):
        refresh(m)
        if not residual: return {}
        t0 = time.time(); res, prov = SF.residual_diagnostics(m, X, d, w, cap, unit, kidx, T.capture[S['atoms']], S['atom_unit'], S['A']['Dpp_bands'], 'own_campaign', device)
        save_npz(folder_ / 'residuals.npz', keys=S['CI']['keys'], key_names=S['CI']['key_names'].astype(str), provider=S['CI']['provider'], captures=S['CI']['captures'], date_known=S['CI']['date_known'], omega_kp=S['CI']['omega_kp'],
                 provider_code=prov['code'], provider_shrinkage=prov['shrinkage'], provider_shrinkage_mean=prov['shrinkage_mean'], provider_status=prov['status'], provider_H_trace=prov['H_trace'],
                 definition=np.asarray(SF.DIAGNOSTICS_DEFINITION), uncertainty=np.asarray('withheld: unavailable (no calibrated uncertainty estimator is certified)'), **{k: v for k, v in res.items() if k != 'status_names'})
        return dict(residuals_npz_sha256=sha_file(folder_ / 'residuals.npz'), residual_diagnostics_seconds=round(time.time() - t0, 1))
    D = dict(n_fit=len(fit_rows), batch_fn=batch_fn, stop_fn=stop_wrapped, stop_parts=parts_wrapped, prox=(lambda m: dict(mu=float(m.lam_mu) / fns['W_total'], e=float(m.lam_e) / fns['W_total'])) if residual else None,
             epoch_start=epoch_start if residual else None)
    Fc = dict(F, lr_residual=R['lr'], lr_adapter=Jc['lr'], weight_decay_adapter=Jc['weight_decay'], clip_adapter=Jc['clip'])
    st = JFT.fit(model, D, Fc, folder, device, log, S['binding'], F['checkpoint_seconds'], stop_after_batches, deadline_unix, post_fit, registered_epochs=cfg['field']['epochs'])
    if st.get('status') == 'complete' and not (folder / 'fit_record.json').exists():
        path = [c['epoch_record'] for c in load_json(folder / 'curves.json') if 'epoch_record' in c]
        save_json(folder / 'fit_record.json', dict(arm=arm, spec=S['spec'], lam_c=lam_c, prior=dict(path=path, lambda_campaign=float(model.lam_e), lambda_provider=float(model.lam_mu)) if residual else None, balancing=S['wrep'],
                                                 parameters=int(sum(p.numel() for p in model.parameters())), runtime=runtime(), mem=mem(), device=device,
                                                 gpu_peak_allocated_gb=(round(torch.cuda.max_memory_allocated() / 2 ** 30, 3) if str(device).startswith('cuda') and torch.cuda.is_available() else None), code=code_hashes(), written=now()))
    return st


def load_fit(cfg, rsha, protocol, arm, out, log, S=None, T=None, atoms=None, device='cpu'):
    """A complete fit, verified (model file digest, residual diagnostics digest, binding equal to the current setup). Returns (model, status,
    setup). 'B' loads the selected weight-grid fit."""
    arm = resolve_arm(out, protocol, arm); folder = run_dir(out, protocol) / 'fits' / arm; st = load_json(folder / 'status.json')
    if st.get('status') != 'complete': raise ValueError(f'fit {arm} incomplete')
    if sha_file(folder / 'field_model.pt') != st.get('field_model_sha256'): raise ValueError(f'fit {arm} refused: field_model.pt differs from its recorded sha256')
    if ARMS[arm]['residual'] and sha_file(folder / 'residuals.npz') != st.get('residuals_npz_sha256'): raise ValueError(f'fit {arm} refused: residuals.npz differs from its recorded sha256')
    S = S or fit_setup(cfg, rsha, protocol, arm, out, log, T, atoms, device)
    if S['binding'] != st['binding']: raise ValueError(f'fit {arm} refused: its binding differs from the current setup (code, inputs or recipe changed)')
    ck = torch.load(folder / 'field_model.pt', map_location='cpu', weights_only=False)
    if ck.get('binding') != st.get('binding'): raise ValueError(f'fit {arm} refused: model binding differs from its status')
    m = S['model']; m.load_state_dict(ck['model']); m.eval(); return m, st, S
