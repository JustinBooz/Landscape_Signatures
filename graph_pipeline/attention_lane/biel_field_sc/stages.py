"""Stage orchestration with bound inputs, one run lock per folder, atomic writes and resumable outputs.

  inputs    table identity (must equal r3's), capture-time sidecar copied and verified, view sidecar, protocols, r3 baseline digests -> inputs/identity.json
  overlap   per protocol: the support-aware overlap inventory of the FIT rows (overlap.py)                                      -> runs/<p>/overlap/
  atoms     descriptive_campaign only (campaign folds reuse the authenticated r3 atoms of the identical fit rows)               -> runs/<p>/atoms/
  fit       per protocol and variant (control | sc | sc_free | sc_weak), checkpointed, exact resume, immutable when complete      -> runs/<p>/fits/<v>/
  evaluate  evaluate.py; pooled / export / examples: release.py, query.py
Bindings digest the code identity, the table identity, the protocol row hashes, the atoms binding, the variant and recipe sections and the
recipe sha256; a folder holding a different binding is refused and a complete artefact is never rewritten. No fold is initialised from the
descriptive fit: every fit starts fresh from its own seed (recorded as init='fresh')."""
import json, math, time
from pathlib import Path
import numpy as np, torch
from .common import (REPO, OUT, R3_OUT, R3_LAUNCH, R3_RECIPE, FOOTPRINT, code_hashes, digest, sha_file, sha_array, save_json, load_json, save_npz, owned, now, mem, runtime, resolve as rpath)
from . import data as DA, overlap as OV, scfield as SF, fitting as FT
from biel_field_ms_r3 import prototypes as R3PR, spatial as R3SP

VARIANTS = dict(
    control=dict(residual=False, mask='own_capture', stop='plain', W0=None, role='matched control: campaign-capped balancing only (r3 atom field, own-capture masking, no residual)'),
    sc=dict(residual=True, mask='own_campaign', stop='provider', W0='registered', role='the shared / campaign field (registered prior)'),
    sc_free=dict(residual=False, mask='own_campaign', stop='plain', W0=None, role='identifiability sensitivity: the residual-free limit (W0 -> infinity) of the same field'),
    sc_weak=dict(residual=True, mask='own_campaign', stop='provider', W0='weak', role='identifiability sensitivity: an 8 x weaker residual prior'))


def tag(protocol): return protocol.replace(':', '_')
def run_dir(out, protocol): return Path(out) / 'runs' / tag(protocol)
def load_recipe(path): return load_json(path), sha_file(path)


def table(cfg, out, log, with_view=False): return DA.SCTable(cfg['inputs']['cache'], out=out, log=log, with_view=with_view)


def table_and_protocol(cfg, protocol, out, log, T=None, rsha=None):
    """The table (verified sidecar of `out`) and the resolved protocol, checked against the bound inputs identity (and, with rsha, the
    recipe the inputs were bound under: a recipe edited after the inputs stage is refused)."""
    T = T or table(cfg, out, log); folds, fsha = DA.load_folds(); P = cfg['protocol']; pr = DA.resolve(T, protocol, folds, P['stop_share'], P['seed'])
    ident = load_json(Path(out) / 'inputs' / 'identity.json'); rec = ident['protocols'].get(protocol)
    if rsha is not None and ident.get('recipe_sha256') != rsha: raise ValueError('the recipe differs from the one the inputs were bound under (rerun inputs in a new generation)')
    if rec is None: raise ValueError(f'protocol {protocol} absent from the bound inputs identity')
    if any(rec[f'{k}_rows_sha256'] != pr[f'{k}_rows_sha256'] for k in ('fit', 'stop', 'scored')): raise ValueError(f'protocol {protocol}: rows differ from the bound inputs identity')
    if ident['table'] != T.identity: raise ValueError('table identity differs from the bound inputs identity')
    return T, pr, ident


# ------------------------------------------------------------------------------------------------------------------- inputs
def inputs_stage(cfg, rsha, out, log, view_source=None):
    I = cfg['inputs']; out = Path(out); B = I['baseline']
    # the r3 baseline must be byte-identical to the one acknowledged in the handoff (any change refuses the whole generation)
    got = {k: sha_file(rpath(p)) for k, p in B['files'].items()}; bad = {k: (got[k], B['sha256'][k]) for k in got if got[k] != B['sha256'][k]}
    if bad: raise ValueError(f'r3 baseline digests differ from the acknowledged baseline: {bad}')
    rec = DA.copy_sidecar_from(R3_OUT, out, log); T = table(cfg, out, log)
    r3id = load_json(R3_OUT / 'inputs' / 'identity.json')
    if r3id['table'] != T.identity: raise ValueError('table identity differs from the r3 table identity')
    vrec = DA.build_view_sidecar(T, out, log, source_out=rpath(view_source) if view_source else None)
    folds, fsha = DA.load_folds()
    if fsha != r3id['folds_sha256']: raise ValueError('development folds differ from r3')
    ident = dict(table=T.identity, sidecar_check=T.sidecar_check, view_sidecar=dict(sha256=vrec['view_sidecar_sha256'], availability=vrec.get('availability')), folds_sha256=fsha, protocols={}, r3_baseline=dict(files=got),
                 code=code_hashes(), recipe_sha256=rsha, written=None)
    from biel_field_ms_r3 import release as R3R
    for prot in cfg['protocol']['all']:
        P = cfg['protocol']; pr = DA.resolve(T, prot, folds, P['stop_share'], P['seed']); r = dict(sizes=pr['sizes'], disclosure=pr['disclosure'], fit_rows_sha256=pr['fit_rows_sha256'], stop_rows_sha256=pr['stop_rows_sha256'],
                                                                                                 scored_rows_sha256=pr['scored_rows_sha256'], units=pr['units_report'])
        if prot.startswith('campaign_fold:'):
            r3p = r3id['protocols'][prot]
            if any(r3p[f'{k}_rows_sha256'] != pr[f'{k}_rows_sha256'] for k in ('fit', 'stop', 'scored')): raise ValueError(f'{prot}: rows differ from the r3 protocol')
            ok, info, c = R3R.authenticate_evaluation(R3_OUT, prot, production=True)
            if not ok: raise ValueError(f'{prot}: the r3 evaluation does not authenticate: {info}')
            am = load_json(R3_OUT / 'runs' / tag(prot) / 'atoms' / 'atoms.json')
            r['r3'] = dict(evaluation_complete_sha256=sha_file(R3_OUT / 'runs' / tag(prot) / 'evaluation' / 'complete.json'), rows_npz_sha256=c['rows_npz_sha256'], atoms_binding=am['binding'], atoms_npz_sha256=am['atoms_npz_sha256'],
                           fits={v: dict(binding=f['binding'], model_sha256=f['model_sha256']) for v, f in c['fits'].items() if v in ('multires', 'blind')},
                           supported_pairs_sha256=load_json(R3_OUT / 'runs' / tag(prot) / 'supported_pairs.json')['sha256'])
        ident['protocols'][prot] = r
    ident['written'] = now(); save_json(out / 'inputs' / 'identity.json', ident); log('inputs: ' + json.dumps({p: v['sizes'] for p, v in ident['protocols'].items()})); return 0


# ------------------------------------------------------------------------------------------------------------------- overlap
def overlap_binding(cfg, T, pr, rsha): return digest(dict(code=code_hashes(), table=T.identity, protocol={k: pr[k] for k in ('protocol', 'fit_rows_sha256')}, overlap=cfg['overlap'], recipe_sha256=rsha))


def overlap_stage(cfg, rsha, protocol, out, log):
    folder = run_dir(out, protocol) / 'overlap'
    with owned(folder):
        T, pr, _ = table_and_protocol(cfg, protocol, out, log, rsha=rsha); T.view = DA.load_view_sidecar(T.rows, out); b = overlap_binding(cfg, T, pr, rsha)
        if (folder / 'overlap.json').exists():
            j = load_json(folder / 'overlap.json')
            if j.get('binding') != b: raise ValueError(f'overlap refused: {folder} holds a different binding')
            if j.get('status') == 'complete': log(f'overlap complete ({protocol}); immutable'); return 0
        t0 = time.time(); O = cfg['overlap']; rep, arrays = OV.inventory(T, pr['fit'], tuple(O['radii_m']), O['robust_min_captures'], O['chunk'], list(DA.PROVIDER_NAMES), T.view, log)
        save_npz(folder / 'overlap.npz', **arrays)
        rep.update(status='complete', binding=b, protocol=protocol, seconds=round(time.time() - t0, 1), overlap_npz_sha256=sha_file(folder / 'overlap.npz'), code=code_hashes(), written=now()); save_json(folder / 'overlap.json', rep)
    return 0


def load_overlap(out, protocol):
    folder = run_dir(out, protocol) / 'overlap'; j = load_json(folder / 'overlap.json')
    if j.get('status') != 'complete' or sha_file(folder / 'overlap.npz') != j['overlap_npz_sha256']: raise ValueError(f'overlap of {protocol} incomplete or changed')
    return dict(np.load(folder / 'overlap.npz', allow_pickle=True)), j


# ------------------------------------------------------------------------------------------------------------------- atoms
ATOM_KEYS = ('atoms', 'atom_capture', 'fit', 'stop', 'scored', 'Dpp_bands', 'Dpp_img', 'log_marginal', 'nearest_atom_fit', 'd_bands_fit', 'd_bands_stop', 'd_img_fit', 'd_img_stop', 'd_bands_scored', 'd_img_scored')


def atoms_source(protocol): return 'r3' if protocol.startswith('campaign_fold:') else 'own'


def load_atoms(out, protocol, keys=ATOM_KEYS):
    """(arrays, manifest) of a protocol's atoms, authenticated: r3 atoms (campaign folds) or this generation's (descriptive_campaign). Only the
    requested arrays are read (the r3 archives also hold code-space distances this generation never uses)."""
    folder = (R3_OUT if atoms_source(protocol) == 'r3' else Path(out)) / 'runs' / tag(protocol) / 'atoms'; m = load_json(folder / 'atoms.json')
    if m.get('status') != 'complete': raise ValueError(f'atoms of {protocol} incomplete')
    if sha_file(folder / 'atoms.npz') != m['atoms_npz_sha256']: raise ValueError(f'atoms.npz of {protocol} differs from its recorded sha256')
    with np.load(folder / 'atoms.npz') as z: A = {k: z[k] for k in keys if k in z.files}
    return A, m


def atoms_stage(cfg, rsha, protocol, out, log, device='cpu'):
    if atoms_source(protocol) == 'r3': log(f'atoms {protocol}: the authenticated r3 atoms of the identical fit rows are used (nothing to build)'); return 0
    A = cfg['atoms']; folder = run_dir(out, protocol) / 'atoms'
    with owned(folder):
        T, pr, _ = table_and_protocol(cfg, protocol, out, log, rsha=rsha); b = digest(dict(code=code_hashes(), table=T.identity, protocol={k: pr[k] for k in ('protocol', 'fit_rows_sha256', 'stop_rows_sha256', 'scored_rows_sha256')}, atoms=A, recipe_sha256=rsha))
        if (folder / 'atoms.json').exists():
            m = load_json(folder / 'atoms.json')
            if m.get('binding') != b: raise ValueError(f'atoms refused: {folder} holds a different binding')
            if m.get('status') == 'complete': log(f'atoms complete ({protocol}); immutable'); return 0
        fit, stop = pr['fit'], pr['stop']; w = DA.capture_weights(T.capture, fit); t0 = time.time(); idx, msd = R3PR.kmeanspp(T.y_bands[fit], w, A['M'], A['seed'], device, log=log); atoms = fit[idx]; t_seed = time.time() - t0
        Ab, Ai = T.bands(atoms), T.img(atoms); arrs = {}; t0 = time.time()
        for name, rows in (('fit', fit), ('stop', stop)): arrs[f'd_bands_{name}'] = R3PR.distances(T.y_bands[rows], Ab, device); arrs[f'd_img_{name}'] = R3PR.distances(T.y_img[rows], Ai, device)
        t_dist = time.time() - t0; near = arrs['d_bands_fit'].argmin(1); marg = np.bincount(near, weights=w, minlength=A['M']) + 1e-6
        save_npz(folder / 'atoms.npz', atoms=atoms, atom_capture=T.capture[atoms], fit=fit, stop=stop, scored=pr['scored'], Dpp_bands=R3PR.distances(Ab, Ab, device, out_dtype=np.float32), Dpp_img=R3PR.distances(Ai, Ai, device, out_dtype=np.float32),
                 log_marginal=np.log(marg / marg.sum()), nearest_atom_fit=near, **arrs)
        save_json(folder / 'atoms.json', dict(status='complete', binding=b, protocol=protocol, M=int(A['M']), seed=int(A['seed']), atom_rows_sha256=sha_array(T.rows[atoms]), distinct_atom_captures=int(len(np.unique(T.capture[atoms]))),
                                              fit_mean_squared_distance_to_nearest_atom=msd, seconds=dict(seed=round(t_seed, 1), distances=round(t_dist, 1)), device=device, runtime=runtime(), mem=mem(),
                                              atoms_npz_sha256=sha_file(folder / 'atoms.npz'), code=code_hashes(), written=now(), note='atoms are real FIT rows (the r3 rule); stop rows never enter the atom set'))
        log(f"atoms {protocol}: M={A['M']} seed {t_seed:.0f} s, distances {t_dist:.0f} s")
    return 0


# ------------------------------------------------------------------------------------------------------------------- fit
def fit_setup(cfg, rsha, protocol, variant, out, log, T=None, atoms=None):
    """Everything a fit (or an evaluation of it) needs, built from FIT rows only: table, protocol, atoms, capped weights, campaign index,
    atom units, the model (fresh initialisation) and its binding."""
    V = VARIANTS[variant]; F = cfg['field']; R = cfg['residual']; Bc = cfg['balancing']; fp = load_json(FOOTPRINT)
    T, pr, ident = table_and_protocol(cfg, protocol, out, log, T, rsha); A, am = atoms if atoms is not None else load_atoms(out, protocol); fit, stop = pr['fit'], pr['stop']
    if not np.array_equal(A['fit'], fit) or not np.array_equal(A['stop'], stop): raise ValueError('atoms were built for different fit / stop rows')
    unit = pr['unit']; atoms = A['atoms']; atom_unit = unit[atoms]
    if (atom_unit < 0).any(): raise ValueError('an atom has no campaign unit')
    w, wrep = DA.capped_weights(T, fit, unit, Bc['radius_m'], Bc['tau_captures']); CI = DA.campaign_index(T, fit)
    if V['mask'] == 'own_campaign':   # every fit row must keep at least one atom of another campaign
        au = atom_unit; ok = np.array([np.any(au != u) for u in np.unique(unit[fit])])
        if not ok.all(): raise ValueError('a campaign unit owns every atom: own-campaign masking would leave no admissible atom')
    marg = np.bincount(A['nearest_atom_fit'], weights=w, minlength=len(atoms)) + 1e-6; log_marg = np.log(marg / marg.sum())   # the capped-weight atom marginal (starting law)
    W0 = None if V['W0'] is None else dict(registered=(R['W0_campaign'], R['W0_provider']), weak=(R['W0_campaign_weak'], R['W0_provider_weak']))[V['W0']]
    spec = dict(variant=variant, V=V, field=F, residual=R if V['residual'] else None, W0=W0, balancing=Bc, init='fresh', seed=F['seed'])
    binding = digest(dict(code=code_hashes(), table=T.identity, protocol={k: pr[k] for k in ('protocol', 'fit_rows_sha256', 'stop_rows_sha256')}, atoms=am['binding'], spec=spec, recipe_sha256=rsha))
    torch.manual_seed(F['seed']); model = SF.SharedCampaignField(len(atoms), fp, F['cell_sizes_m'], F['features_per_level'], F['hidden'], log_marg, CI['provider'], CI['omega_p'], CI['omega_kp'], R['rank_q'], V['residual'], F['seed'])
    return dict(T=T, pr=pr, A=A, am=am, fit=fit, stop=stop, unit=unit, atoms=atoms, atom_unit=atom_unit, w=w, wrep=wrep, CI=CI, W0=W0, spec=spec, binding=binding, model=model, V=V, fp=fp)


def fit_stage(cfg, rsha, protocol, variant, out, log, device='cpu', stop_after_batches=None, epochs=None, deadline_unix=None):
    """Returns 0 (complete, or a bounded interruption), 3 (stopped at a checkpoint by the generation deadline; resumable, NOT complete), 1."""
    folder = run_dir(out, protocol) / 'fits' / variant
    with owned(folder, 'run.lock'):
        S = fit_setup(cfg, rsha, protocol, variant, out, log); st = train(S, cfg, folder, device, log, stop_after_batches, epochs, deadline_unix)
        return 0 if st.get('status') in ('complete', 'interrupted') else (3 if st.get('status') == 'deadline' else 1)


def node_batch(rungs, pos_in_set, rng, n_nodes, cap_members, set_X, set_d, set_cap, set_unit, set_kidx, set_fac, device):
    """The r3 node sampler (field.node_batch: same random calls in the same order) with this generation's member fields: per rung, n_nodes
    supported nodes and <= cap_members captures per node (capture-uniform); member weights are the r3 view weights times each member's
    campaign-cap factor, renormalised within the node (left untouched when every factor is 1, so tau = infinity reproduces r3 exactly)."""
    from biel_field_ms_r3.spatial import sample_members
    out = []
    for index, members in rungs:
        if not len(members): continue
        pick = rng.choice(len(members), min(n_nodes, len(members)), replace=False); R, W, NO = [], [], []
        for j, nid in enumerate(pick):
            rows, w = sample_members(index, members[nid], cap_members, rng); f = set_fac[pos_in_set[rows]]
            if not np.all(f == 1.0): w = w * f; w = w / w.sum()
            R.append(rows); W.append(w); NO.append(np.full(len(rows), j))
        rows = np.concatenate(R); p = pos_in_set[rows]
        if (p < 0).any(): raise ValueError('a node member is not in the fit set')
        t = lambda a: torch.from_numpy(np.ascontiguousarray(a)).to(device)
        out.append((t(set_X[p]), t(np.asarray(set_d[p], np.float32)), t(np.concatenate(W).astype(np.float32)), t(set_cap[p]), t(set_unit[p]), t(set_kidx[p]), t(np.concatenate(NO)), len(pick)))
    return out


def train(S, cfg, folder, device, log, stop_after_batches=None, epochs=None, deadline_unix=None):
    """Fit one variant from its setup S (fit_setup, or synthetic.setup in the battery): the prior scale measured on fit rows, the training
    batches (campaign-capped weights, the variant's mask, own codes), the stop rule (the unseen-campaign law of the stop campaigns, original
    capture weights) and the post-fit residual diagnostics. Returns the fit status."""
    T, A, fit, stop, model, V = S['T'], S['A'], S['fit'], S['stop'], S['model'], S['V']; F = dict(cfg['field']); R = cfg['residual']
    if epochs is not None: F['epochs'] = int(epochs)
    st0 = FT.complete_status(folder, S['binding'], F['epochs'])   # a complete fit is immutable: nothing is measured or trained again
    if st0 is not None: log(f'fit complete: {folder.name} is immutable; a complete fit is not re-entered'); return st0
    dev = torch.device(device); model.to(dev); X = T.coords[fit]; d = A['d_bands_fit']; cap = T.capture[fit]; unit = S['unit'][fit]; kidx = S['CI']['row_kidx']; w = S['w']
    atom_cap = T.capture[S['atoms']]; ac = torch.as_tensor(atom_cap, device=dev); au = torch.as_tensor(S['atom_unit'], device=dev); Dpp = torch.as_tensor(A['Dpp_bands'], dtype=torch.float32, device=dev); W_total = float(w.sum())
    if V['residual'] and R.get('kappa_calibration') != 'every_epoch': raise ValueError("recipe residual.kappa_calibration must be 'every_epoch'")
    def epoch_start(m, dev_, epoch):   # the prior's calibration at the rows' current laws (own codes), before the epoch's first batch
        kap = SF.measure_kappa(m, X, d, w, cap, unit, atom_cap, S['atom_unit'], A['Dpp_bands'], V['mask'], R['kappa_rows'], F['seed'], device, kidx=kidx, strict=(epoch == 0))
        if kap['positive']: rec = dict(SF.set_prior(m, kap['kappa'], *S['W0']), measurement=kap, epoch=int(epoch), kept_previous=False)
        else: rec = dict(lambda_campaign=float(m.lam_e), lambda_provider=float(m.lam_mu), W0_campaign=float(S['W0'][0]), W0_provider=float(S['W0'][1]), kappa=float(m.lam_e) / float(S['W0'][0]) if math.isfinite(float(S['W0'][0])) else None,
                         measurement=kap, epoch=int(epoch), kept_previous=True)   # the measured mean curvature is not positive: the previous epoch's prior stays (recorded)
        log(f"prior (epoch {epoch}): h {kap['h']:.5f}{' (not positive: previous prior kept)' if rec['kept_previous'] else ''}, lambda_campaign {rec['lambda_campaign']:.5f}, lambda_provider {rec['lambda_provider']:.5f}"); return rec
    rungs, pos_in_fit, fac = [], None, None
    if F['lam'] > 0:   # the r3 neighbourhood term: lattice nodes per rung over the FIT captures (true coordinates)
        I = R3SP.CaptureIndex(T.coords, T.capture, fit, T.campaign, T.provider); rungs = [(I, R3SP.lattice_nodes(I, r, S['fp'])[1]) for r in F['nbr_radii_m']]
        pos_in_fit = np.full(T.n, -1, np.int64); pos_in_fit[fit] = np.arange(len(fit)); _, inv, cnt = np.unique(cap, return_inverse=True, return_counts=True); fac = w * cnt[inv]   # each fit row's campaign-cap factor
    def batch_fn(m, sl, rng, dev_):
        t = lambda a, dt=None: torch.as_tensor(a if dt is None else np.asarray(a, dt), device=dev_)
        nodes = node_batch(rungs, pos_in_fit, rng, F['nodes_per_rung'], F['members_per_node'], X, d, cap, unit, kidx, fac, dev_) if F['lam'] > 0 else None
        return SF.batch_loss(m, t(X[sl]), t(d[sl], np.float32), t(w[sl], np.float32), t(cap[sl]), t(unit[sl]), t(kidx[sl]), ac, au, Dpp, V['mask'], W_total, nodes, F['lam'])
    Xs = T.coords[stop]; ds = A['d_bands_stop']; ws = DA.capture_weights(T.capture, stop); ps = T.provider[stop]
    def stop_fn(m, dev_):   # the unseen-campaign law of the stop campaigns (no code of theirs exists), original capture weights
        tot = 0.0; wt = 0.0
        with torch.no_grad():
            for s in range(0, len(stop), 4096):   # the r3 stop-score chunking
                x = torch.from_numpy(Xs[s:s + 4096]).to(dev_); p = SF.predictive(m, x, torch.as_tensor(ps[s:s + 4096], device=dev_).long(), V['stop'] if V['stop'] != 'plain' else 'shared')
                es = SF.es_mixture(p, torch.from_numpy(np.asarray(ds[s:s + 4096], np.float32)).to(dev_), Dpp); ww = torch.from_numpy(ws[s:s + 4096].astype(np.float32)).to(dev_); tot += float((es * ww).sum()); wt += float(ww.sum())
        return tot / wt
    def post_fit(m, folder_):
        if not V['residual']: return {}
        t0 = time.time(); res, prov = SF.residual_diagnostics(m, X, d, w, cap, unit, kidx, atom_cap, S['atom_unit'], A['Dpp_bands'], V['mask'], device)
        save_npz(folder_ / 'residuals.npz', keys=S['CI']['keys'], key_names=S['CI']['key_names'].astype(str), provider=S['CI']['provider'], captures=S['CI']['captures'], date_known=S['CI']['date_known'], omega_kp=S['CI']['omega_kp'],
                 provider_code=prov['code'], provider_shrinkage=prov['shrinkage'], provider_shrinkage_mean=prov['shrinkage_mean'], provider_status=prov['status'], provider_H_trace=prov['H_trace'],
                 definition=np.asarray(SF.DIAGNOSTICS_DEFINITION), uncertainty=np.asarray('withheld: unavailable (no calibrated uncertainty estimator is certified)'), **{k: v for k, v in res.items() if k != 'status_names'})
        return dict(residuals_npz_sha256=sha_file(folder_ / 'residuals.npz'), residual_diagnostics_seconds=round(time.time() - t0, 1))
    D = dict(n_fit=len(fit), batch_fn=batch_fn, stop_fn=stop_fn, prox=(lambda m: dict(mu=float(m.lam_mu) / W_total, e=float(m.lam_e) / W_total)) if V['residual'] else None,
             epoch_start=epoch_start if V['residual'] else None)
    Fc = dict(F, lr_residual=R['lr']); st = FT.fit(model, D, Fc, folder, device, log, S['binding'], F['checkpoint_seconds'], stop_after_batches, deadline_unix, post_fit, registered_epochs=cfg['field']['epochs'])
    if st.get('status') == 'complete' and not (folder / 'fit_record.json').exists():
        path = [c['epoch_record'] for c in load_json(folder / 'curves.json') if 'epoch_record' in c]
        prior = None if not V['residual'] else dict(rule='lambda = (h / 2) x W0, h re-measured at the rows\' current laws at the start of every epoch', path=path,
                                                     at_best=next((p for p in path if p['epoch'] == st['best_epoch']), None), lambda_campaign=float(model.lam_e), lambda_provider=float(model.lam_mu))
        save_json(folder / 'fit_record.json', dict(variant=S['spec']['variant'], spec=S['spec'], prior=prior, balancing=S['wrep'], campaigns=dict(K=int(len(S['CI']['keys'])), by_provider={DA.PROVIDER_NAMES[p]: int((S['CI']['provider'] == p).sum()) for p in range(len(DA.PROVIDER_NAMES))}),
                                                 fit_capture_equivalents=W_total, parameters=int(sum(p.numel() for p in model.parameters())), runtime=runtime(), mem=mem(), device=device,
                                                 gpu_peak_allocated_gb=(round(torch.cuda.max_memory_allocated() / 2 ** 30, 3) if str(device).startswith('cuda') and torch.cuda.is_available() else None), code=code_hashes(), written=now()))
    return st


def load_fit(cfg, rsha, protocol, variant, out, log, S=None, T=None, atoms=None):
    """A complete fit, verified: model file matches the sha256 recorded at completion and carries the same binding; the residual
    diagnostics (residual variants) match theirs. Returns (model, status, setup)."""
    folder = run_dir(out, protocol) / 'fits' / variant; st = load_json(folder / 'status.json')
    if st.get('status') != 'complete': raise ValueError(f'fit {variant} incomplete')
    if sha_file(folder / 'field_model.pt') != st.get('field_model_sha256'): raise ValueError(f'fit {variant} refused: field_model.pt differs from its recorded sha256')
    if VARIANTS[variant]['residual'] and sha_file(folder / 'residuals.npz') != st.get('residuals_npz_sha256'): raise ValueError(f'fit {variant} refused: residuals.npz differs from its recorded sha256')
    S = S or fit_setup(cfg, rsha, protocol, variant, out, log, T, atoms)
    if S['binding'] != st['binding']: raise ValueError(f'fit {variant} refused: its binding differs from the current setup (code, inputs or recipe changed)')
    ck = torch.load(folder / 'field_model.pt', map_location='cpu', weights_only=False)
    if ck.get('binding') != st.get('binding'): raise ValueError(f'fit {variant} refused: model binding differs from its status')
    m = S['model']; m.load_state_dict(ck['model']); m.eval(); return m, st, S


# ------------------------------------------------------------------------------------------------------------------- export / examples
def export_stage(cfg, rsha, protocol, out, log, name, device='cpu'):
    """Export the registered field and its two identifiability sensitivity fields of `protocol` (descriptive_campaign), published atomically."""
    from . import query as QY
    with owned(Path(out) / 'export', f'{name}.lock'):
        T = table(cfg, out, log); fits = {}; S0 = None
        for v in ('sc', 'sc_free', 'sc_weak'):
            m, st, S = load_fit(cfg, rsha, protocol, v, out, log, T=T, atoms=None if S0 is None else (S0['A'], S0['am'])); fits[v] = (m, st, S); S0 = S0 or S
        ov, _ = load_overlap(out, protocol)
        QY.build_export(cfg, T, S0['pr'], S0['A'], S0['am'], fits, Path(out) / 'export' / name, log, device, ov, run_dir(out, protocol) / 'fits' / 'sc' / 'residuals.npz')
    return 0


def examples_stage(cfg, out, log, name):
    """Deterministic example queries (no hand-picked places, campaigns or words): the three best-supported 200 m nodes, three seeded random
    supported nodes, one withheld node (single-campaign isolated, if any) and the unsupported lattice point farthest from every capture; the
    largest campaign of each provider, a seeded single-capture campaign and an undated one; the three most frequent measured terms, two seeded
    bridge terms and one non-vocabulary string; two seeded fit photographs by row and a third passed as its vectors."""
    from . import query as QY
    E = cfg['examples']; d = Path(out) / 'export' / name; q = QY.SCQuery(d); g = np.random.default_rng(E['seed']); fp = q.fp; res = dict(export=name, manifest_sha256=sha_file(d / 'manifest.json'), written=None, places=[], campaigns=[], words=[], photos=[])
    nd = q.nodes[200.0]; sup = nd['captures']; ok = ~nd['withheld']; best = np.argsort(-np.where(ok, sup, -1))[:3]; pool = np.setdiff1d(np.flatnonzero(ok), best); rnd = g.choice(pool, min(3, len(pool)), replace=False)
    picks = list(best) + list(rnd); iso = np.flatnonzero(np.asarray(nd['flag_names'])[nd['flag']] == 'single_campaign_isolated')
    if len(iso): picks.append(int(g.choice(iso)))
    cmp_ = np.asarray(nd['comparability_names'])[nd['comparability']]
    for cls in ('main_other_excluded', 'other_component', 'mixed_other_components'):   # one seeded node of each comparability class present (review r1, R1-2)
        idx = np.flatnonzero(cmp_ == cls)
        if len(idx): picks.append(int(g.choice(idx)))
    for i in picks: res['places'].append(q.place(float(nd['centres'][i, 0]), float(nd['centres'][i, 1]), 200.0))
    grid = np.stack(np.meshgrid(fp['e_min'] + np.arange(0, fp['width_m'], 250.0), fp['n_min'] + np.arange(0, fp['width_m'], 250.0), indexing='ij'), -1).reshape(-1, 2); dd, _ = q.index.tree.query(grid, k=1); u = grid[int(np.argmax(dd))]
    res['places'].append(q.place(float(u[0]), float(u[1]), 200.0))
    c = q.camp; keys = [c[c.provider == p].sort_values('captures', ascending=False).key.iloc[0] for p in DA.PROVIDER_NAMES if (c.provider == p).any()]
    single = c[c.captures == 1].key.values; undated = c[~c.date_known].key.values
    if len(single): keys.append(str(g.choice(single)))
    if len(undated): keys.append(str(g.choice(undated)))
    keys.append('not_a_fit_campaign')
    for k in keys: res['campaigns'].append(q.campaign(k))
    words = q.vocab.sort_values('n_frames', ascending=False).term.head(3).tolist() + q.vocab[q.vocab.bridge_top400].term.sample(2, random_state=E['seed']).tolist() + ['not_a_measured_term']
    for wd in words: res['words'].append(q.word(wd, 200.0))
    for r in g.choice(q.S['rows'], 2, replace=False): res['photos'].append(q.photo(row=int(r)))
    j = int(g.integers(len(q.S['rows']))); res['photos'].append(q.photo(y_bands=np.asarray(q.S['y_bands'][j], np.float32), y_img=np.asarray(q.S['y_img'][j], np.float32)))
    res['written'] = now(); save_json(d / 'examples.json', res); log(f"examples written ({len(res['places'])} places, {len(res['campaigns'])} campaigns, {len(res['words'])} words, {len(res['photos'])} photos)"); return 0
