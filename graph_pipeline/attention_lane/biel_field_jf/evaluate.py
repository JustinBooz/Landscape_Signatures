"""Evaluation of one campaign fold (design section 8). Every score compares a law over the fold's 4,096 REAL atoms with fixed original
measurements (2 x 2 bands, image means, relation profiles; presence / co-occurrence; exchangeable ranks); nothing is scored in a learned
space. Arm A's laws are re-derived from its AUTHENTICATED models (its stored row panels are reused and the recomputation is checked against
them); every intermediate is a resumable part bound by digest; the completion record is written last and authenticates every payload.

Laws on the held-out (scored) rows: <arm>_pp (unseen-campaign law given the provider), <arm>_any (marginalised over providers: the genuine
probability-marginalised unknown-provider route), <arm>_shared (reference shared law, a convention) for arms A, B, C_b, C_f, C; plus A_control
(balancing only), A_free (residual-free), r3_multires, r3_blind and arm A's stored references (16 nearest captures, empirical marginal,
provider-aware blind law).
Endpoints (per fold; pooled by release.py):
  E1  pointwise panel (arm A's): es_bands / es_image / es_rel, presence and co-occurrence Brier, effective atoms, exchangeable ranks
  E2  held-out photograph-pair scores: pairs of different campaign units (fixed seeded sets per separation bin): delta = |y_i - y_j|,
      mu = P_i' D P_j under each law's unseen-campaign laws (independent across campaigns), S = (delta - mu)^2; same-unit pairs under the
      field's joint law with a SHARED unknown code (mixture over the provider's fit codes; exact for providers with <= the recipe's maximum
      of fit campaigns, other pairs counted and not evaluated); code-free laws state independence for every pair
  E3  recurring node-pair contrasts at the recipe radii (contrast.recurring_terms; observed and each law's expectation over the same pairs)
  E4  r3 area persistence and capture-clustered contrasts (continuity with arm A's registered P3)
  E5  in-sample description of the fit rows (own code, own capture masked)
  E7  representation diagnostics of the C family (latents, sensitivity, reconstruction, an independent arrangement target, decoder
      amplification, campaign-identity probe, law entropy)"""
import json, math, time
from pathlib import Path
import numpy as np, torch
from .common import SC_OUT, SC_RECIPE, R3_OUT, FOOTPRINT, BUNDLE, code_hashes, digest, sha_file, sha_array, save_json, load_json, save_npz, owned, now, runtime, resolve as rpath
from . import stages as ST, contrast as K, adapter as AD, cells as CE, jfield as JF
from biel_field_sc import data as DA, laws as LW, stages as SCST, release as SCR, scfield as SF
from biel_field_ms_r3 import evaluate as R3E, stages as R3ST, spatial as R3SP

DEADLINE_UNIX = None


class DeadlineReached(RuntimeError): pass


NEW_ARMS = ('B', 'C_b', 'C_f', 'C')
MODES = (('pp', 'provider'), ('any', 'any'), ('shared', 'shared'))
A_MODELS = (('A_pp', 'sc', 'provider'), ('A_any', 'sc', 'any'), ('A_shared', 'sc', 'shared'), ('A_control', 'control', 'plain'), ('A_free', 'sc_free', 'plain'))
A_ROW_KEYS = dict(A_pp='sc_pp', A_any='sc_any', A_shared='sc_shared', A_control='control', A_free='free', A_weak_pp='weak_pp', A_weak_shared='weak_shared', r3_multires='r3_multires', r3_blind='r3_blind',
                  ref_k16='ref_k16', marginal_empirical='marginal_empirical', blind_provider='blind_provider')
CODE_FREE = ('A_control', 'A_free', 'r3_multires', 'r3_blind')


def law_names(arms):
    return [f'{a}_{m}' for a in ('A',) + tuple(arms) for m, _ in MODES] + ['A_control', 'A_free', 'r3_multires', 'r3_blind']


def _part(folder, name, binding, fn, log, kind='npz'):
    """Resumable part: parts/<name>.(npz|npy) + .json with its binding and digest; recomputed only when missing, bound differently or altered."""
    pf = folder / 'parts' / f'{name}.{kind}'; pj = folder / 'parts' / f'{name}.json'; note = None
    if pf.exists() and pj.exists():
        rec = load_json(pj)
        if rec.get('binding') == binding:
            if sha_file(pf) == rec.get('sha256'):
                if kind == 'npy': return np.load(pf, mmap_mode='r')
                with np.load(pf, allow_pickle=False) as z: return {k: z[k] for k in z.files}
            note = 'recomputed: the cached part did not match its recorded sha256'; log(f'  part {name}: {note}')
    if DEADLINE_UNIX is not None and time.time() > DEADLINE_UNIX: raise DeadlineReached(f'deadline reached before part {name} (completed parts are kept; resumable)')
    t0 = time.time(); val = fn(); pf.parent.mkdir(parents=True, exist_ok=True)
    if kind == 'npy':
        tmp = pf.with_name(pf.name + '.tmp.npy'); np.save(tmp, np.asarray(val, np.float32)); tmp.replace(pf)
    else: save_npz(pf, **val)
    save_json(pj, dict(binding=binding, sha256=sha_file(pf), seconds=round(time.time() - t0, 1), written=now(), note=note)); log(f'  part {name}: {time.time() - t0:.0f} s')
    return np.load(pf, mmap_mode='r') if kind == 'npy' else val


def a_models(protocol, T, A, am, log):
    """Arm A's authenticated models (sc, control, sc_free) and the r3 atom / blind fields of the identical fold."""
    scc, scr = SCST.load_recipe(str(SC_RECIPE)); ms = {}
    for v in ('sc', 'control', 'sc_free'): ms[v] = SCST.load_fit(scc, scr, protocol, v, SC_OUT, log, T=T, atoms=(A, am))[0]
    fp = load_json(FOOTPRINT); F3 = load_json(SCST.R3_RECIPE)['field']
    for v3, name in (('multires', 'r3_multires'), ('blind', 'r3_blind')): ms[name] = R3ST.load_field(R3_OUT, protocol, v3, am['M'], fp, F3)[0]
    return ms


def a_rows(protocol, T, sc):
    """Arm A's per-row panels of the identical rows (authenticated by its completion record)."""
    ok, info, c = SCR.authenticate_evaluation(SC_OUT, protocol, True)
    if not ok: raise ValueError(f'arm A evaluation refused: {info}')
    with np.load(SC_OUT / 'runs' / ST.tag(protocol) / 'evaluation' / 'rows.npz') as z: R = {k: z[k] for k in z.files}
    if not np.array_equal(R['rows'], T.rows[sc]): raise ValueError('arm A evaluated rows differ from this fold\'s scored rows')
    return R


# ------------------------------------------------------------------------------------------------------------------- E2 joint law
@torch.no_grad()
def same_unit_mu(model, T, rows_i, rows_j, A, CI, Dpp, max_campaigns, device='cpu', batch=512):
    """Expected pair distance of two photographs of the SAME unseen campaign under the field's joint law: the campaign's unknown code is
    shared, so mu = sum_k omega_k|p (softmax(s_i + t_k))' D softmax(s_j + t_k) over the provider's fit campaigns k. NaN where the provider has
    more fit campaigns than max_campaigns (counted by the caller)."""
    dev = torch.device(device); model = model.to(dev).eval(); D = torch.as_tensor(Dpp, dtype=torch.float32, device=dev); out = np.full(len(rows_i), np.nan, np.float32)
    Tk = model.tilts(); cp = model.campaign_provider; w = model.omega_kp; prov = T.provider[rows_i]
    for p in np.unique(prov):
        ks = torch.nonzero(cp == int(p)).flatten()
        if not len(ks) or len(ks) > max_campaigns: continue
        idx = np.flatnonzero(prov == p)
        for s in range(0, len(idx), batch):
            q = idx[s:s + batch]; li = model.logits(torch.from_numpy(T.coords[rows_i[q]]).to(dev)); lj = model.logits(torch.from_numpy(T.coords[rows_j[q]]).to(dev)); acc = torch.zeros(len(q), device=dev)
            for k in ks.tolist():
                pi = torch.softmax(li + Tk[k], -1); pj = torch.softmax(lj + Tk[k], -1); acc += w[k] * ((pi @ D) * pj).sum(-1)
            out[q] = acc.cpu().numpy()
    return out


# ------------------------------------------------------------------------------------------------------------------- E7 representation
@torch.no_grad()
def latents(cfg, arm, model, S, T, store, rows, device, batch=512):
    """Scored-row latents: C_b the band-PCA projection (the fixed embedding rule applied to a photograph's own band target), C_f / C the adapter."""
    if arm == 'C_b':
        E, _ = JF.band_pca_embeddings(T.bands(S['fit']), T.bands(rows), cfg['adapter']['d_lat']); return E.numpy()
    enc = model.adapter if arm == 'C' else S['_enc']; enc = enc.to(device).eval(); out = []
    for s in range(0, len(rows), batch): u, pos, ok, rel = ST.adapter_inputs(cfg, T, store, rows[s:s + batch], device); out.append(enc(u, pos, ok, rel).float().cpu().numpy())
    return np.concatenate(out)


def alt_cells(cfg, T, rows, seed):
    """An INDEPENDENT arrangement target: 64 other row-seeded exterior cells per photograph (never used in training), read from the verified
    bundle; returns (unit vectors (n, 64, D), positions (n, 64, 2), validity (n, 64))."""
    e = np.load(BUNDLE / 'derived/e_cell.npy', mmap_mode='r'); pos_all = np.load(BUNDLE / 'derived/pos.npy', mmap_mode='r'); cells, ok, P = [], [], []
    for r in rows:
        g_ = int(T.rows[r]); en = np.asarray(e[g_], bool).copy(); en[np.asarray(T.cells[r], np.int64)[np.asarray(T.cells_ok[r], bool)]] = False
        sc_ = np.random.default_rng(seed * 1000003 + g_).random(len(en)); sc_[~en] = -1.0; top = np.argsort(-sc_, kind='stable')[:64]; v = en[top]
        cells.append(top); ok.append(v); P.append(np.asarray(pos_all[g_][top], np.float32))
    cells = np.asarray(cells); ok = np.asarray(ok); q = np.zeros((len(rows), 64, 1024), np.int8); CE.Bundle().read(T, rows, cells, q)
    return CE.unit(q, ok), np.asarray(P), ok


@torch.no_grad()
def decoder_amplification(dec, E, iters=20, seed=0):
    """Mean spectral norm of the band decoder's Jacobian at latents E (power iteration with forward-mode products)."""
    g = torch.Generator().manual_seed(seed); out = []
    for e in E:
        e = e[None]; v = torch.randn(e.shape, generator=g); v = v / v.norm(); s = 0.0
        for _ in range(iters):
            with torch.enable_grad():
                _, jv = torch.autograd.functional.jvp(lambda x: dec.bands(x), e, v); _, vj = torch.autograd.functional.vjp(lambda x: dec.bands(x), e, jv)
            s = float(jv.norm()); v = vj / vj.norm().clamp(min=1e-12)
        out.append(s)
    return float(np.mean(out))


def campaign_probe(Z, units, top=64, seed=0):
    """Campaign-identity probe: multinomial logistic regression (torch, L-BFGS) from latents to the campaign unit among the `top` largest units
    of the given rows, trained on even-ranked photographs within each unit and tested on the odd ones. Returns held-out accuracy and chance."""
    u, cnt = np.unique(units, return_counts=True); keep = u[np.argsort(-cnt)[:top]]; m = np.isin(units, keep)
    Zk = torch.as_tensor(Z[m], dtype=torch.float32); yk = torch.as_tensor(np.searchsorted(np.sort(keep), units[m])); order = np.zeros(int(m.sum()), np.int64)
    for c in np.unique(yk.numpy()): idx = np.flatnonzero(yk.numpy() == c); order[idx] = np.arange(len(idx))
    tr = torch.as_tensor(order % 2 == 0); te = ~tr; mu, sd = Zk[tr].mean(0), Zk[tr].std(0).clamp(min=1e-6); X = (Zk - mu) / sd
    torch.manual_seed(seed); W = torch.zeros(X.shape[1], len(keep), requires_grad=True); b = torch.zeros(len(keep), requires_grad=True); opt = torch.optim.LBFGS([W, b], max_iter=200)
    def closure():
        opt.zero_grad(); l = torch.nn.functional.cross_entropy(X[tr] @ W + b, yk[tr]) + 1e-3 * (W ** 2).sum(); l.backward(); return l
    opt.step(closure)
    with torch.no_grad(): acc = float(((X[te] @ W + b).argmax(1) == yk[te]).float().mean())
    return dict(accuracy=acc, units=int(len(keep)), test_rows=int(te.sum()), chance=float(np.max(np.bincount(yk[te].numpy())) / max(int(te.sum()), 1)))


# ------------------------------------------------------------------------------------------------------------------- the stage
def evaluate_stage(cfg, rsha, protocol, out, log, device='cpu', rows_limit=None):
    E = cfg['evaluation']; Pc = cfg['pairs']; rd = ST.run_dir(out, protocol); folder = rd / 'evaluation'; Bn, seed = E['bootstrap'], E['seed']; fp = load_json(FOOTPRINT)
    if not protocol.startswith('campaign_fold:'): raise ValueError('only campaign folds are evaluated (the descriptive protocol serves the export)')
    with owned(folder):
        S0 = ST.base_setup(cfg, rsha, protocol, out, log); T = ST.attach_cells(cfg, S0['T']); pr, A, am, atoms = S0['pr'], S0['A'], S0['am'], S0['atoms']; fit, sc = pr['fit'], pr['scored']
        sel = np.arange(len(sc))
        if rows_limit is not None and rows_limit < len(sc): sel = np.sort(np.random.default_rng(seed).choice(len(sc), rows_limit, replace=False))
        scr_rows = sc[sel]; d_b = A['d_bands_scored'][sel]; d_i = A['d_img_scored'][sel]; pos_sc = np.full(T.n, -1, np.int64); pos_sc[scr_rows] = np.arange(len(scr_rows))
        fits, setups, missing = {}, {}, []
        for arm in NEW_ARMS:
            if arm == 'B' and not (rd / 'selection.json').exists(): missing.append(arm); log('  B: no weight selection (skipped, reported)'); continue
            stp = rd / 'fits' / ST.resolve_arm(out, protocol, arm) / 'status.json'
            if not stp.exists() or load_json(stp).get('status') != 'complete': missing.append(arm); log(f'  {arm}: no complete fit (skipped, reported)'); continue
            m, st, S = ST.load_fit(cfg, rsha, protocol, arm, out, log, T=T, atoms=(A, am), device=device); fits[arm] = (m, st); setups[arm] = S
        mA = a_models(protocol, T, A, am, log); Ra = a_rows(protocol, T, sc)
        selection = load_json(rd / 'selection.json') if 'B' in fits else None
        base = digest(dict(code=code_hashes(), table=T.identity, atoms=am['binding'], rows_sha256=sha_array(T.rows[scr_rows]), evaluation=E, pairs=cfg['pairs'], fits={a: st['binding'] for a, (m, st) in fits.items()}, selection=None if selection is None else selection['binding'],
                           arm_a=load_json(Path(out) / 'inputs' / 'identity.json')['arm_a']['protocols'][protocol], recipe_sha256=rsha))
        log(f'evaluate {protocol}: {len(scr_rows)} rows of {len(sc)}; arms {sorted(fits)} (missing {missing})')
        # ---- laws (resumable float32 parts)
        laws = {}
        for name, v, mode in A_MODELS: laws[name] = _part(folder, f'law_{name}', digest(dict(base=base, law=name)), lambda v=v, mode=mode: LW.field_pi(mA[v], T, scr_rows, mode, device=device), log, 'npy')
        for name in ('r3_multires', 'r3_blind'): laws[name] = _part(folder, f'law_{name}', digest(dict(base=base, law=name)), lambda name=name: LW.field_pi(mA[name], T, scr_rows, 'plain', device=device), log, 'npy')
        for arm, (m, st) in fits.items():
            for mm, mode in MODES: laws[f'{arm}_{mm}'] = _part(folder, f'law_{arm}_{mm}', digest(dict(base=base, law=f'{arm}_{mm}', fit=st['binding'])), lambda m=m, mode=mode: LW.field_pi(m, T, scr_rows, mode, device=device), log, 'npy')
        # ---- E1 pointwise panels (arm A's stored panels reused; its recomputation checked)
        sp = np.load(R3_OUT / 'runs' / ST.tag(protocol) / 'supported_pairs.npy')
        if sha_array(sp) != load_json(R3_OUT / 'runs' / ST.tag(protocol) / 'supported_pairs.json')['sha256']: raise ValueError('r3 supported pairs differ from their recorded digest')
        P_atoms = R3E.unpack(T.presence[atoms], T.V).astype(np.float32); Q_atoms = R3E.pairs_targets(T.presence[atoms], T.V, sp).astype(np.float32); t2 = R3E.pairs_targets(T.presence[scr_rows], T.V, sp)
        panels = {k: {kk.split('__', 1)[1]: Ra[kk][sel] for kk in Ra if kk.startswith(v + '__')} for k, v in A_ROW_KEYS.items()}
        for name in [n for n in laws if not n.startswith('A_') and n not in ('r3_multires', 'r3_blind')]:
            panels[name] = _part(folder, f'panel_{name}', digest(dict(base=base, panel=name)), lambda name=name: LW.panel(np.asarray(laws[name]), d_b, d_i, A, T, atoms, scr_rows, P_atoms, Q_atoms, t2, E['rank_samples'], seed, device), log)
        chk = _part(folder, 'check_A_pp', digest(dict(base=base, check='A_pp')), lambda: dict(es_bands=LW.es_panel(np.asarray(laws['A_pp']), d_b, d_i, A['Dpp_bands'], A['Dpp_img'], T.rel(scr_rows), T.rel(atoms), device)['es_bands']), log)
        repro = float(np.nanmax(np.abs(chk['es_bands'] - panels['A_pp']['es_bands'])))
        if repro > 1e-3: raise ValueError(f'arm A recomputation differs from its authenticated panel (max {repro:.2e})')
        # ---- E2 held-out photograph pairs
        Dpp = A['Dpp_bands']; D32 = torch.as_tensor(Dpp, dtype=torch.float32); pair_out = {}
        for set_name in ('eval_diff', 'eval_same'):
            P, _ = ST.load_pairs(out, protocol, set_name); keep = (pos_sc[P['i']] >= 0) & (pos_sc[P['j']] >= 0); i, j = P['i'][keep], P['j'][keep]
            def fn(set_name=set_name, i=i, j=j, P=P, keep=keep):
                res = dict(i=i, j=j, bin=P['bin'][keep], sep_m=P['sep_m'][keep], delta=np.linalg.norm(T.bands(i) - T.bands(j), axis=1).astype(np.float32), block_i=T.block[i], block_j=T.block[j], unit_i=pr['unit'][i], unit_j=pr['unit'][j])
                for name, L in laws.items():
                    Li, Lj = torch.from_numpy(np.asarray(L[pos_sc[i]])), torch.from_numpy(np.asarray(L[pos_sc[j]]))
                    if set_name == 'eval_same' and name.endswith('_pp') and name not in CODE_FREE:
                        arm = name[:-3]; model = mA['sc'] if arm == 'A' else fits[arm][0]; res[f'mu_{name}'] = same_unit_mu(model, T, i, j, A, None, Dpp, Pc['same_unit_exact_max_campaigns'], device)
                    elif set_name == 'eval_same' and not (name in CODE_FREE): continue   # any / shared modes of the residual arms: no joint-law claim for same-unit pairs
                    else: res[f'mu_{name}'] = JF.expected_pair_distance(Li, Lj, D32).numpy()
                    res[f'S_{name}'] = (res['delta'] - res[f'mu_{name}']) ** 2
                return res
            pair_out[set_name] = _part(folder, f'pairs_{set_name}', digest(dict(base=base, pairs=set_name)), fn, log) if len(i) else dict(i=i)
        # ---- E3 recurring node-pair contrasts
        node_out = {}; unit = pr['unit']; g = np.random.default_rng(seed)
        rec_laws = [n for n in laws if n.endswith('_pp') or n.endswith('_any')] + ['r3_multires']
        def pd_fn(n_):   # L D once per law: a pair's model terms are then small products of rows
            L = np.asarray(laws[n_]); out_ = np.empty_like(L)
            for s0 in range(0, len(L), 4096): out_[s0:s0 + 4096] = (torch.from_numpy(np.ascontiguousarray(L[s0:s0 + 4096])) @ D32).numpy()
            return out_
        PDs = {n_: _part(folder, f'pd_{n_}', digest(dict(base=base, pd=n_)), lambda n_=n_: pd_fn(n_), log, 'npy') for n_ in rec_laws}
        for r in E['recurring_radii_m']:
            def fn(r=r):
                I = R3SP.CaptureIndex(T.coords, T.capture, scr_rows, T.campaign, T.provider); centres, members, rep = R3SP.lattice_nodes(I, r, fp, min_captures=2); gg = np.random.default_rng([seed, int(r)])
                S_ = [R3SP.sample_members(I, mm, E['recurring_cap'], gg) for mm in members]
                if len(centres) < 3: return dict(a=np.zeros(0))
                from scipy.spatial import cKDTree
                n = len(centres); _, nn = cKDTree(centres).query(centres, k=2); pa = np.stack([np.arange(n), nn[:, 1]], 1); prr = np.stack([gg.integers(0, n, E['recurring_max_pairs']), gg.integers(0, n, E['recurring_max_pairs'])], 1)
                prr = prr[prr[:, 0] != prr[:, 1]]; pairs = np.unique(np.sort(np.concatenate([pa, prr]), 1), axis=0)
                if len(pairs) > E['recurring_max_pairs']: pairs = pairs[gg.choice(len(pairs), E['recurring_max_pairs'], replace=False)]
                cols = {k: [] for k in ['a', 'b', 'ca_e', 'ca_n', 'cb_e', 'cb_n', 'sep_m', 'supported', 'obs', 'dom_a', 'dom_b', 'campaigns_a', 'campaigns_b'] + [f'pred_{n_}' for n_ in rec_laws]}
                for ia, ib in pairs:
                    ra, wa = S_[ia]; rb, wb = S_[ib]; kp = ~np.isin(T.capture[rb], T.capture[ra]); rb, wb = rb[kp], wb[kp]
                    if len(np.unique(T.capture[rb])) < 2: continue
                    wb = wb / wb.sum(); t = lambda x, dt=torch.float64: torch.as_tensor(x, dtype=dt); ka, kb = t(unit[ra], torch.long), t(unit[rb], torch.long)
                    o = K.recurring_ed(t(T.bands(ra)), t(wa), ka, t(T.bands(rb)), t(wb), kb); dom = lambda rr, ww: int(np.unique(unit[rr])[np.argmax(np.bincount(np.unique(unit[rr], return_inverse=True)[1], weights=ww))])
                    for k_, v_ in (('a', ia), ('b', ib), ('ca_e', float(centres[ia, 0])), ('ca_n', float(centres[ia, 1])), ('cb_e', float(centres[ib, 0])), ('cb_n', float(centres[ib, 1])), ('sep_m', float(np.linalg.norm(centres[ia] - centres[ib]))), ('supported', o['supported']), ('obs', o['ed']), ('dom_a', dom(ra, wa)), ('dom_b', dom(rb, wb)), ('campaigns_a', o['campaigns_a']), ('campaigns_b', o['campaigns_b'])): cols[k_].append(v_)
                    for n_ in rec_laws:
                        La, Lb = t(np.asarray(laws[n_][pos_sc[ra]])), t(np.asarray(laws[n_][pos_sc[rb]])); LaD, LbD = t(np.asarray(PDs[n_][pos_sc[ra]])), t(np.asarray(PDs[n_][pos_sc[rb]]))
                        cols[f'pred_{n_}'].append(K.recurring_terms(LaD @ Lb.T, LaD @ La.T, LbD @ Lb.T, t(wa), ka, t(wb), kb)['ed'])
                return {k: np.asarray(v, np.float64) for k, v in cols.items()}
            node_out[str(r)] = _part(folder, f'recurring_r{r:g}', digest(dict(base=base, recurring=r)), fn, log)
        # ---- E4 r3 area level (continuity), on the arms' pp / any laws
        area = {}; cert = load_json(rpath(E['interval_certification'])) if E.get('interval_certification') else None; pos_fit = np.full(T.n, -1, np.int64); pos_fit[fit] = np.arange(len(fit))
        area_laws = {n: laws[n] for n in laws if n in ('A_pp', 'A_any', 'r3_blind') or (n.endswith('_pp') or n.endswith('_any')) and not n.startswith('A_')}
        for r in E['area_radii_m']:
            def fn(r=r):
                rec, nodes = R3E.area_level(T, fit, scr_rows, r, fp, area_laws, pos_sc, d_b, Dpp, 'r3_blind', E['area_cap'], E['area_max_nodes'], E['area_max_pairs'], seed, device, A['nearest_atom_fit'], pos_fit, None, certification=cert)
                return dict({k: np.asarray(v) for k, v in nodes.items()}, __rec=np.frombuffer(json.dumps(rec, default=lambda o: o.item() if hasattr(o, 'item') else str(o)).encode(), np.uint8))
            arr = dict(_part(folder, f'area_r{r:g}', digest(dict(base=base, area=r)), fn, log)); area[str(r)] = json.loads(bytes(arr.pop('__rec')).decode())
        # ---- E5 in-sample description of fit rows (own code, own capture masked)
        desc = {}; ac = T.capture[atoms]; au = S0['atom_unit']; kx = S0['CI']['row_kidx']
        for arm, (m, st) in fits.items():
            desc[arm] = _part(folder, f'desc_{arm}', digest(dict(base=base, desc=arm, fit=st['binding'])), lambda m=m: LW.es_panel(LW.field_pi(m, T, fit, 'full', 'own_capture', unit=pr['unit'], kidx=kx, atom_cap=ac, atom_unit=au, device=device),
                                                                                                                                    A['d_bands_fit'], A['d_img_fit'], A['Dpp_bands'], A['Dpp_img'], T.rel(fit), T.rel(atoms), device), log)
        with np.load(SC_OUT / 'runs' / ST.tag(protocol) / 'evaluation' / 'description_rows.npz') as z: desc['A'] = dict(es_bands=z['sc_full_capture__es_bands'], es_image=z['sc_full_capture__es_image'], es_rel=z['sc_full_capture__es_rel'])
        # ---- E7 representation diagnostics (C family)
        rep = {}; Rc = E['representation']
        if any(a in fits for a in ('C_b', 'C_f', 'C')):
            store = CE.Store(T, rpath(cfg['cells']['store'])); gsub = np.random.default_rng([seed, 5]); sub = np.sort(gsub.choice(len(scr_rows), min(4096, len(scr_rows)), replace=False)); rows_sub = scr_rows[sub]
            alt = _part(folder, 'alt_cells', digest(dict(base=base, alt=cfg['cells']['alt_seed'])), lambda: dict(zip(('u', 'pos', 'ok'), alt_cells(cfg, T, rows_sub, cfg['cells']['alt_seed']))), log) if Rc.get('alt_cells') else None
            for arm in ('C_b', 'C_f', 'C'):
                if arm not in fits: continue
                m, st = fits[arm]; S = setups[arm]
                if arm == 'C_f':
                    ad_state, _, base_ad, _ = ST.load_adapter(cfg, rsha, protocol, out, log, S0); am_ = AD.AdapterModel(cfg['adapter']); am_.load_state_dict(ad_state); S['_enc'] = am_.enc; S['_dec'] = am_.dec
                def fn(arm=arm, m=m, S=S):
                    Z = latents(cfg, arm, m, S, T, store, rows_sub, device); Ez = m.E.detach().cpu().numpy(); o = dict(Z=Z.astype(np.float32), atom_E=Ez.astype(np.float32))
                    return o
                L_ = _part(folder, f'latents_{arm}', digest(dict(base=base, latents=arm)), fn, log); Z = torch.as_tensor(np.asarray(L_['Z'])); Ea = torch.as_tensor(np.asarray(L_['atom_E']))
                r_ = dict(effective_rank_scored=AD.effective_rank(Z), effective_rank_atoms=AD.effective_rank(Ea), relative_spread_scored=AD.relative_spread(Z), relative_spread_atoms=AD.relative_spread(Ea))
                Zn = torch.nn.functional.normalize(Z, dim=-1); cs = (Zn[:1024] @ Zn[:1024].T); r_['mean_pairwise_cosine'] = float((cs.sum() - cs.diag().sum()) / (1024 * 1023)) if len(Zn) >= 1024 else None
                lw = np.asarray(laws[f'{arm}_pp']); r_['law_entropy_mean'] = float(np.mean(-(lw * np.log(np.clip(lw, 1e-30, 1))).sum(1)))
                if arm in ('C_f', 'C'):
                    enc = m.adapter if arm == 'C' else S['_enc']; dec = m.decoders if arm == 'C' else S['_dec']; enc.eval(); dec.eval(); bse = S['ad_base']
                    with torch.no_grad():
                        u, pos, ok, rel = ST.adapter_inputs(cfg, T, store, rows_sub[:1024], 'cpu'); e = enc.cpu()(u, pos, ok, rel); perm = torch.argsort(torch.rand(pos.shape[:2], generator=torch.Generator().manual_seed(seed)), 1)
                        e_shuf = enc(u, torch.gather(pos, 1, perm[..., None].expand(-1, -1, 2)), ok, rel); e_zero = enc(torch.zeros_like(u), pos, ok, rel)
                        r_['sensitivity_positions_shuffled'] = float(((e_shuf - e).norm(dim=-1) / e.norm(dim=-1)).mean()); r_['sensitivity_content_zeroed'] = float(((e_zero - e).norm(dim=-1) / e.norm(dim=-1)).mean())
                        terms = AD.rec_terms(dec.cpu(), e, torch.as_tensor(T.bands(rows_sub[:1024])), torch.as_tensor(T.img(rows_sub[:1024])), rel, u, pos, ok); r_['reconstruction_fraction'] = {k: float(v) / bse[k] for k, v in terms.items()}
                        r_['independent_cells_fraction'] = None; r_['independent_cells_status'] = 'withheld: no independent arrangement target (evaluation.representation.alt_cells is off)'
                        if alt is not None:
                            ua, pa_, oka = torch.as_tensor(np.asarray(alt['u'][:1024])), torch.as_tensor(np.asarray(alt['pos'][:1024], np.float32)), torch.as_tensor(np.asarray(alt['ok'][:1024], bool)); ca = dec.cells(e, pa_)
                            r_['independent_cells_fraction'] = float(((1 - (ca * ua).sum(-1)) * oka.float()).sum() / oka.float().sum().clamp(min=1)) / bse['cells']; r_['independent_cells_status'] = 'measured: 64 other seeded exterior cells per photograph, never used in training'
                    r_['decoder_amplification'] = decoder_amplification(dec.cpu(), e[:64].detach(), Rc['jacobian_iters'], seed)
                    Zf = latents(cfg, arm, m, S, T, store, fit[np.sort(np.random.default_rng([seed, 9]).choice(len(fit), min(8192, len(fit)), replace=False))], device)
                    r_['campaign_probe'] = campaign_probe(Zf, pr['unit'][fit[np.sort(np.random.default_rng([seed, 9]).choice(len(fit), min(8192, len(fit)), replace=False))]], Rc['probe_units'], Rc['probe_seed'])
                rep[arm] = r_
        # ---- summaries (per fold; pooled intervals by release.py)
        w = DA.capture_weights(T.capture, scr_rows); blocks = T.block[scr_rows]; units = pr['unit'][scr_rows]; Sm = dict(protocol=protocol, rows=int(len(scr_rows)), rows_of=int(len(sc)), bounded=bool(rows_limit is not None or any(st.get('bounded') for m, st in fits.values())),
                                                                                                                     arms=sorted(fits), missing_arms=missing, selection=None if selection is None else dict(rho=selection['rho'], admissible=selection['admissible'], flagged=selection['flagged'], binding=selection['binding'], fit=ST.resolve_arm(out, protocol, 'B')), arm_a_recomputation_max_abs=repro, laws={}, pairs={}, recurring={}, area=area, representation=rep, written=None)
        for name, pnl in panels.items():
            Sm['laws'][name] = {k: K.multiway_bootstrap(pnl[k], {'block': [blocks], 'unit': [units]}, w, Bn, seed) for k in ('es_bands', 'es_image', 'es_img', 'es_rel') if k in pnl}
        for set_name, Pz in pair_out.items():
            if not len(Pz.get('i', [])): Sm['pairs'][set_name] = dict(status='unsupported', reason='no held-out pair of this relation in this fold'); continue
            Sm['pairs'][set_name] = {k[2:]: K.multiway_bootstrap(Pz[k], {'block': [Pz['block_i'], Pz['block_j']], 'unit': [Pz['unit_i'], Pz['unit_j']]}, None, Bn, seed) for k in Pz if k.startswith('S_')}
            Sm['pairs'][set_name]['_pairs'] = int(len(Pz['i'])); Sm['pairs'][set_name]['_excluded_nonfinite'] = {k[2:]: int((~np.isfinite(Pz[k])).sum()) for k in Pz if k.startswith('S_')}
        for r, Nd in node_out.items():
            if not len(Nd.get('a', [])) or not Nd['supported'].astype(bool).any(): Sm['recurring'][r] = dict(status='unsupported', reason='no node pair with two campaign units on both sides', pairs=int(len(Nd.get('a', [])))); continue
            su = Nd['supported'].astype(bool); fac = {'node': [Nd['a'][su], Nd['b'][su]], 'unit': [Nd['dom_a'][su], Nd['dom_b'][su]]}
            Sm['recurring'][r] = dict(pairs=int(len(su)), supported=int(su.sum()), observed=K.multiway_bootstrap(Nd['obs'][su], fac, None, Bn, seed),
                                      laws={n_: dict(mean=K.multiway_bootstrap(Nd[f'pred_{n_}'][su], fac, None, Bn, seed), difference=K.multiway_bootstrap(Nd[f'pred_{n_}'][su] - Nd['obs'][su], fac, None, Bn, seed),
                                                     squared_error=K.multiway_bootstrap((Nd[f'pred_{n_}'][su] - Nd['obs'][su]) ** 2, fac, None, Bn, seed), ratio=K.multiway_bootstrap(Nd[f'pred_{n_}'][su], fac, None, Bn, seed, stat='ratio', denominators=Nd['obs'][su]))
                                            for n_ in rec_laws})
        Sm['written'] = now(); Sm['code'] = code_hashes(); Sm['runtime'] = runtime(); save_json(folder / 'scores.json', Sm)
        save_npz(folder / 'rows.npz', rows=T.rows[scr_rows], weight=w, block=blocks, unit=units, **{f'{n}__{k}': v for n, pnl in panels.items() for k, v in pnl.items() if isinstance(v, np.ndarray) and v.shape[:1] == (len(scr_rows),)},
                 **{k: Ra[k][sel] for k in Ra if k.startswith('stratum__') or k.startswith('covariate__')})
        save_npz(folder / 'description_rows.npz', rows=T.rows[fit], **{f'{a}__{k}': np.asarray(v) for a, d in desc.items() for k, v in d.items()})
        comp = dict(status='complete', protocol=protocol, bounded=Sm['bounded'], rows_npz_sha256=sha_file(folder / 'rows.npz'), scores_json_sha256=sha_file(folder / 'scores.json'), description_npz_sha256=sha_file(folder / 'description_rows.npz'),
                    parts={p.stem: sha_file(p) for p in sorted((folder / 'parts').glob('*.np*'))}, evaluated_rows_sha256=sha_array(T.rows[scr_rows]), fits={a: dict(binding=st['binding'], model_sha256=st['field_model_sha256'], bounded=bool(st.get('bounded'))) for a, (m, st) in fits.items()},
                    selection_sha256=sha_file(rd / 'selection.json') if (rd / 'selection.json').exists() and 'B' in fits else None,
                    arm_a=load_json(Path(out) / 'inputs' / 'identity.json')['arm_a']['protocols'][protocol], code=code_hashes(), written=now())
        save_json(folder / 'complete.json', comp); log(f'evaluation written: {folder}'); return 0


def authenticate_evaluation(out, protocol, production=True):
    """(ok, info, record): the completion record exists, every payload matches its digest, every fit it consumed is unchanged since (status
    binding, model digest; arm B through the selection it recorded), and in production no bounded fit or row limit."""
    rd = ST.run_dir(out, protocol); ev = rd / 'evaluation'
    try: c = load_json(ev / 'complete.json')
    except (FileNotFoundError, ValueError): return False, 'completion record missing or unreadable', None
    if c.get('status') != 'complete': return False, 'evaluation incomplete', None
    for f, k in (('rows.npz', 'rows_npz_sha256'), ('scores.json', 'scores_json_sha256'), ('description_rows.npz', 'description_npz_sha256')):
        if not (ev / f).exists() or sha_file(ev / f) != c[k]: return False, f'{f} differs from its recorded sha256', None
    for stem, h in c['parts'].items():
        cand = [p for p in (ev / 'parts').glob(f'{stem}.np*')]
        if len(cand) != 1 or sha_file(cand[0]) != h: return False, f'part {stem} differs from its recorded sha256', None
    if 'B' in c.get('fits', {}):
        if not (rd / 'selection.json').exists() or sha_file(rd / 'selection.json') != c.get('selection_sha256'): return False, 'the weight selection changed since the evaluation', None
    for arm, f in c.get('fits', {}).items():
        try: fa = ST.resolve_arm(out, protocol, arm); st = load_json(rd / 'fits' / fa / 'status.json'); mh = sha_file(rd / 'fits' / fa / 'field_model.pt')
        except (FileNotFoundError, ValueError, KeyError): return False, f'fit {arm} record missing', None
        if st.get('binding') != f.get('binding') or mh != f.get('model_sha256') or st.get('field_model_sha256') != mh: return False, f'fit {arm} changed since the evaluation', None
        if production and (st.get('bounded') or f.get('bounded')): return False, f'fit {arm} is a bounded engineering fit', None
    if production and c.get('bounded'): return False, 'a bounded evaluation cannot serve a production result', None
    return True, 'authenticated', c
