"""Stage orchestration of the multiscale field with bound inputs, one run lock per folder, atomic writes and resumable outputs.

  inputs    table identity, capture-time sidecar, protocol identity against campaign 2            -> inputs/identity.json
  ladder    support and sensitivity of every rung on the descriptive population (model-free)    -> ladder/ladder.json
  atoms     per protocol: atoms from FIT rows, distances of fit / stop / scored rows to the atoms -> runs/<p>/atoms/
  fit       per protocol and variant: the learned field (checkpointed, exact resume, immutable)  -> runs/<p>/fits/<variant>/
  evaluate  per protocol: per-row panel of every law, area-level persistence / contrasts, strata -> runs/<p>/evaluation/
  export    the descriptive field + atoms + query interface, published atomically             -> export/<p>/
Bindings: every stage's binding digests the code hashes, the table identity, the protocol row hashes, its recipe section and the hashes of
its upstream artefacts; a folder holding a different binding is refused, a complete artefact is never rewritten."""
import json, time
from pathlib import Path
import numpy as np, torch
from .common import REPO as REPO_ROOT, OUT, CAMPAIGN2, FOOTPRINT, code_hashes, digest, sha_file, sha_array, save_json, load_json, save_npz, owned, now, mem, runtime, publish_dir
from . import data as DA, spatial as SP, prototypes as PR, field as FD, reference as RF, evaluate as EV, scores as SC, neighbours as NB

VARIANTS = dict(multires=dict(kind='multires', lam=None, coords='true', geometry='bands'), multires_obs=dict(kind='multires', lam=0.0, coords='true', geometry='bands'),
                fourier=dict(kind='fourier', lam=None, coords='true', geometry='bands'), blind=dict(kind='blind', lam=None, coords='true', geometry='bands'),
                multires_reassigned=dict(kind='multires', lam=None, coords='reassigned', geometry='bands'),
                # representation diagnostics: the SAME field and atoms, trained with distances in the frozen visual representation's codes z
                # (detached adapter / frozen-v3 control), always scored in the fixed teacher space; tests whether z is a bottleneck for the field
                multires_zgeom_detached=dict(kind='multires', lam=None, coords='true', geometry='z:prod_geo_detached'),
                multires_zgeom_control=dict(kind='multires', lam=None, coords='true', geometry='z:prod_frozen_v3_heads'),
                # the neighbour field: learned location-dependent weighting of the actual K nearest fit captures (starts as the k = K reference)
                neighbour=dict(kind='neighbour', lam=0.0, coords='true', geometry='bands'), neighbour_reassigned=dict(kind='neighbour', lam=0.0, coords='reassigned', geometry='bands'),
                # review F5 ablation: the neighbour field with the multi-neighbourhood term (lam = neighbour.lam_nbr; masked node energy distance)
                neighbour_nbr=dict(kind='neighbour', lam='neighbour.lam_nbr', coords='true', geometry='bands'))


def tag(protocol): return protocol.replace(':', '_')
def run_dir(out, protocol): return Path(out) / 'runs' / tag(protocol)


def load_recipe(path): r = load_json(path); return r, sha_file(path)


def table_and_protocol(cfg, protocol, log, out):
    """The table (its capture-time sidecar lives in, and is verified against, THIS generation folder `out`) and the resolved protocol."""
    T = DA.Table(cfg['inputs']['cache'], out=out, log=log); folds, fsha = DA.load_folds(); pr = DA.resolve_protocol(T, protocol, folds, cfg['protocol']['stop_share'], cfg['protocol']['seed'])
    return T, pr, fsha


# ------------------------------------------------------------------------------------------------------------------- inputs
def inputs_stage(cfg, out, log):
    T = DA.Table(cfg['inputs']['cache'], out=out, log=log); folds, fsha = DA.load_folds(); ident = dict(table=T.identity, folds_sha256=fsha, code=code_hashes(), written=now(), protocols={})
    for prot in cfg['protocol']['all']:
        pr = DA.resolve_protocol(T, prot, folds, cfg['protocol']['stop_share'], cfg['protocol']['seed']); rec = dict(sizes=pr['sizes'], disclosure=pr['disclosure'], fit_rows_sha256=pr['fit_rows_sha256'], stop_rows_sha256=pr['stop_rows_sha256'], scored_rows_sha256=pr['scored_rows_sha256'])
        cp = CAMPAIGN2 / 'readout' / f"{cfg['inputs']['cache']}__{tag(prot)}" / 'protocol.json'
        if cp.exists(): c = load_json(cp); rec['campaign2_identical'] = dict(fit=c['fit_rows_sha256'] == pr['fit_rows_sha256'], stop=c['stop_rows_sha256'] == pr['stop_rows_sha256'], scored=c['scored_rows_sha256'] == pr['scored_rows_sha256'])
        ident['protocols'][prot] = rec
    # the fixed measurement space must not depend on the adapter: teacher targets byte-identical across the production caches (every chunk)
    other = [c for c in cfg['atoms'].get('z_geometry_caches', []) if c != cfg['inputs']['cache']]; same = {}
    for oc in other:
        man_a = load_json(CAMPAIGN2 / 'cache' / cfg['inputs']['cache'] / 'manifest.json'); bad = []
        for ch in man_a['chunks']:
            a = np.load(CAMPAIGN2 / 'cache' / cfg['inputs']['cache'] / 'chunks' / f"{ch['index']:05d}.npz"); b = np.load(CAMPAIGN2 / 'cache' / oc / 'chunks' / f"{ch['index']:05d}.npz")
            if not all(np.array_equal(a[k], b[k]) for k in ('rows', 'y_img', 'y_bands', 'presence', 'coords', 'capture', 'relations', 'pair_a', 'pair_b', 'part_geometry')): bad.append(int(ch['index']))
        same[oc] = dict(chunks=len(man_a['chunks']), differing_chunks=bad, identical=not bad)
    ident['targets_identical_across_caches'] = same
    if any(not v['identical'] for v in same.values()): raise ValueError(f'teacher targets differ across caches: {same}')
    save_json(Path(out) / 'inputs' / 'identity.json', ident); log('inputs: ' + json.dumps({p: v['sizes'] for p, v in ident['protocols'].items()}) + f' | targets identical across caches: {same}'); return 0


# ------------------------------------------------------------------------------------------------------------------- ladder
@torch.no_grad()
def ladder_stage(cfg, out, log, device='cpu'):
    """Model-free description of where geographic variation lives across scales, on all frozen training rows: per metric rung, support of the
    overlapping neighbourhoods, their within-neighbourhood dispersion, the change of the distribution when the radius doubles, and the
    contrast between adjacent neighbourhoods (unbiased energy statistics on bounded capture-uniform subsamples). Every rung is reported."""
    L = cfg['ladder']; folder = Path(out) / 'ladder'
    with owned(folder):
        T = DA.Table(cfg['inputs']['cache'], out=out, log=log); tr = np.flatnonzero(T.split == 0); I = SP.CaptureIndex(T.coords, T.capture, tr, T.campaign, T.provider); fp = load_json(FOOTPRINT); g = np.random.default_rng(L['seed']); dev = torch.device(device)
        rep = dict(population='all frozen training rows (descriptive; not a held-out test)', rows=int(len(tr)), captures=int(I.n_captures), rungs={}, code=code_hashes(), table=T.identity, written=None)
        rep['support'] = SP.ladder_support(I, T.coords[tr], T.capture[tr], T.campaign[tr], radii=L['metric_radii_m'], ks=L['support_k'], sample=L['support_queries'], seed=L['seed'])
        for r in L['metric_radii_m']:
            t0 = time.time(); centres, members, lat = SP.lattice_nodes(I, r, fp); n = len(centres); pick = np.sort(g.choice(n, min(n, L['max_nodes']), replace=False)) if n else np.zeros(0, int)
            parent = I.tree.query_ball_point(centres[pick], 2 * r, return_sorted=True) if n else []; within, change, contrast, views, undefined_change, undefined_contrast = [], [], [], [], [], []
            from scipy.spatial import cKDTree
            kt = cKDTree(centres) if n > 1 else None
            for j, nid in enumerate(pick):
                ra, wa = SP.sample_members(I, members[nid], L['cap'], g); Ya = torch.from_numpy(T.bands(ra)).to(dev); wa_t = torch.from_numpy(wa.astype(np.float32)).to(dev); ca_t = torch.from_numpy(T.capture[ra]).to(dev)
                within.append(float(SC.within_clustered(Ya, wa_t, ca_t)))   # between captures of the neighbourhood
                same = (ca_t[:, None] == ca_t[None, :]) & ~torch.eye(len(ra), dtype=torch.bool, device=dev)
                if same.any(): views.append(float((torch.cdist(Ya, Ya) * same).sum() / same.sum()))   # between headings of one capture (descriptive: not assumed similar)
                ring = np.setdiff1d(np.asarray(parent[j], np.int64), members[nid])   # the annulus r..2r: DISJOINT from the disk (shared photographs would bias the energy distance downwards)
                if len(ring):
                    rp, wp = SP.sample_members(I, ring, L['cap'], g); v_ = float(SC.energy_distance_clustered(Ya, wa_t, ca_t, torch.from_numpy(T.bands(rp)).to(dev), torch.from_numpy(wp.astype(np.float32)).to(dev), torch.from_numpy(T.capture[rp]).to(dev)))
                    (change if np.isfinite(v_) else undefined_change).append(v_)   # a single-capture ring has no capture-level dispersion: undefined, counted
                if kt is not None:
                    _, nb = kt.query(centres[nid], k=2); other = np.setdiff1d(members[nb[1]], members[nid])   # neighbour minus the shared captures
                    if len(other):
                        rb, wb = SP.sample_members(I, other, L['cap'], g); v_ = float(SC.energy_distance_clustered(Ya, wa_t, ca_t, torch.from_numpy(T.bands(rb)).to(dev), torch.from_numpy(wb.astype(np.float32)).to(dev), torch.from_numpy(T.capture[rb]).to(dev)))
                        (contrast if np.isfinite(v_) else undefined_contrast).append(v_)
            q = lambda a: dict(mean=float(np.mean(a)), median=float(np.median(a)), p10=float(np.quantile(a, .1)), p90=float(np.quantile(a, .9))) if len(a) else None
            rep['rungs'][str(r)] = dict(radius_m=r, lattice=lat, nodes_measured=int(len(pick)), within_dispersion_between_captures=q(within), between_headings_of_one_capture=q(views), disk_vs_annulus_to_2r=q(change), adjacent_contrast_disjoint=q(contrast), undefined=dict(disk_vs_annulus=len(undefined_change), adjacent=len(undefined_contrast), note='one side holds a single capture: no capture-level dispersion'),
                                        adjacent_contrast_over_within=float(np.mean(contrast) / max(np.mean(within), 1e-12)) if contrast else None, seconds=round(time.time() - t0, 1))
            log(f"ladder r={r:g} m: nodes {n} (measured {len(pick)}), within {np.mean(within) if within else float('nan'):.4f}, disk vs annulus {np.mean(change) if change else float('nan'):.4f}, adjacent (disjoint) {np.mean(contrast) if contrast else float('nan'):.4f}")
        rep['written'] = now(); save_json(folder / 'ladder.json', rep)
    return 0


# ------------------------------------------------------------------------------------------------------------------- atoms
def atoms_binding(cfg, T, pr, rsha): return digest(dict(code=code_hashes(), table=T.identity, protocol={k: pr[k] for k in ('protocol', 'fit_rows_sha256', 'stop_rows_sha256', 'scored_rows_sha256')}, atoms=cfg['atoms'], recipe_sha256=rsha))


def atoms_stage(cfg, rsha, protocol, out, log, device='cpu'):
    A = cfg['atoms']; rd = run_dir(out, protocol); folder = rd / 'atoms'
    with owned(folder):
        T, pr, fsha = table_and_protocol(cfg, protocol, log, out); b = atoms_binding(cfg, T, pr, rsha); man = folder / 'atoms.json'
        if man.exists():
            m = load_json(man)
            if m.get('binding') != b: raise ValueError(f'atoms refused: {folder} holds a different binding')
            if m.get('status') == 'complete': log(f'atoms complete ({protocol}); immutable'); return 0
        save_json(rd / 'protocol.json', dict({k: pr[k] for k in ('protocol', 'disclosure', 'stop_share', 'seed', 'sizes', 'fit_rows_sha256', 'stop_rows_sha256', 'scored_rows_sha256')}, folds_sha256=fsha, table=T.identity, written=now()))
        fit, stop, sc = pr['fit'], pr['stop'], pr['scored']; w = DA.capture_weights(T.capture, fit); t0 = time.time()
        idx, msd = PR.kmeanspp(T.y_bands[fit], w, A['M'], A['seed'], device, log=log); atoms = fit[idx]; t_seed = time.time() - t0; Ab, Ai = T.bands(atoms), T.img(atoms); arrs = {}
        t0 = time.time()
        for name, rows in (('fit', fit), ('stop', stop), ('scored', sc)):
            arrs[f'd_bands_{name}'] = PR.distances(T.y_bands[rows], Ab, device); arrs[f'd_img_{name}'] = PR.distances(T.y_img[rows], Ai, device)
        for zc in A.get('z_geometry_caches', []):   # code-space distances for the representation diagnostics (same atoms, same rows)
            Z = DA.Table(zc, with_z=True, out=out, log=log).z; Za = np.asarray(Z[atoms], np.float32); key = zc
            for name, rows in (('fit', fit), ('stop', stop)): arrs[f'd_z_{key}_{name}'] = PR.distances(Z[rows], Za, device)
            arrs[f'Dpp_z_{key}'] = PR.distances(Za, Za, device, out_dtype=np.float32); del Z
        t_dist = time.time() - t0; Dpp_b = PR.distances(Ab, Ab, device, out_dtype=np.float32); Dpp_i = PR.distances(Ai, Ai, device, out_dtype=np.float32)
        near = arrs['d_bands_fit'].argmin(1); marg = np.bincount(near, weights=w, minlength=A['M']) + 1e-6; nn_sc = arrs['d_bands_scored'].astype(np.float32).min(1) if len(sc) else np.zeros(0)
        save_npz(folder / 'atoms.npz', atoms=atoms, atom_capture=T.capture[atoms], fit=fit, stop=stop, scored=sc, Dpp_bands=Dpp_b, Dpp_img=Dpp_i, log_marginal=np.log(marg / marg.sum()), nearest_atom_fit=near, **arrs)
        q = lambda a: dict(mean=float(a.mean()), median=float(np.median(a)), p90=float(np.quantile(a, .9))) if len(a) else None
        rep = dict(status='complete', binding=b, protocol=protocol, M=int(A['M']), seed=int(A['seed']), code=code_hashes(), atom_rows_sha256=sha_array(T.rows[atoms]), distinct_atom_captures=int(len(np.unique(T.capture[atoms]))),
                   fit_mean_squared_distance_to_nearest_atom=msd, scored_nearest_atom_distance_bands=q(nn_sc), seconds=dict(seed=round(t_seed, 1), distances=round(t_dist, 1)), device=device, runtime=runtime(), mem=mem(),
                   atoms_npz_sha256=sha_file(folder / 'atoms.npz'), written=now(), note='atoms are real FIT rows; stop and scored rows never enter the atom set')
        save_json(man, rep); log(f"atoms {protocol}: M={A['M']} seed {t_seed:.0f} s, distances {t_dist:.0f} s"); return 0


def load_atoms(out, protocol):
    folder = run_dir(out, protocol) / 'atoms'; m = load_json(folder / 'atoms.json')
    if m.get('status') != 'complete': raise ValueError('atoms incomplete')
    if sha_file(folder / 'atoms.npz') != m['atoms_npz_sha256']: raise ValueError('atoms.npz changed since it was written')
    return dict(np.load(folder / 'atoms.npz')), m


# ------------------------------------------------------------------------------------------------------------------- fit
def fit_stage(cfg, rsha, protocol, variant, out, log, device='cpu', stop_after_batches=None, epochs=None, deadline_unix=None):
    """Returns 0 (complete, or a bounded interruption), 3 (stopped at a checkpoint by the generation deadline; resumable, NOT complete), 1."""
    V = VARIANTS[variant]; F = dict(cfg['field']); F['lam'] = F['lam'] if V['lam'] is None else (cfg['neighbour']['lam_nbr'] if V['lam'] == 'neighbour.lam_nbr' else V['lam'])
    if epochs is not None: F['epochs'] = int(epochs)
    folder = run_dir(out, protocol) / 'fits' / variant
    with owned(folder, 'run.lock'):
        T, pr, _ = table_and_protocol(cfg, protocol, log, out); At, am = load_atoms(out, protocol); fit, stop = pr['fit'], pr['stop']
        if not np.array_equal(At['fit'], fit) or not np.array_equal(At['stop'], stop): raise ValueError('atoms were built for different fit / stop rows')
        X = T.coords if V['coords'] == 'true' else RF.reassign_within_provider(T, np.concatenate([fit, stop]), F['seed']); fp = load_json(FOOTPRINT)
        if V['kind'] == 'neighbour':
            N = cfg['neighbour']; F.update(batch=N['batch_captures'], nodes_per_rung=N['nodes_per_rung'], members_per_node=N['members_per_node']); Y = torch.from_numpy(np.asarray(T.y_bands)); NI_fit = NB.NeighbourIndex(T, X, fit, fit, N['K']); NI_stop = NB.NeighbourIndex(T, X, fit, stop, N['K'])
            nrungs = NB.node_members(NI_fit, N['nbr_radii_m'], fp) if F['lam'] > 0 else None
            binding = digest(dict(code=code_hashes(), table=T.identity, atoms=am['binding'], variant=variant, spec=V, field=F, neighbour=N, recipe_sha256=rsha))
            torch.manual_seed(F['seed']); model = NB.NeighbourField(fp, F['cell_sizes_m'], F['features_per_level'], T.y_bands.shape[1], N['key_dim'], N['hidden'], N['scale_m'])
            bf, sf = NB.make_fns(model, T, NI_fit, NI_stop, Y, F, nrungs); D = dict(fit=dict(n=NI_fit.n_captures), stop=dict(n=NI_stop.n_captures), batch_fn=bf, stop_fn=sf)
            st = FD.fit(model, D, F, folder, device, log, binding, F['checkpoint_seconds'], stop_after_batches, deadline_unix)
            if st.get('status') == 'complete' and not (folder / 'fit_record.json').exists():
                save_json(folder / 'fit_record.json', dict(variant=variant, spec=V, field=F, neighbour=N, coords=V['coords'], parameters=int(sum(p.numel() for p in model.parameters())), K=N['K'], R=NI_fit.R, fit_captures=NI_fit.n_captures,
                                                         runtime=runtime(), mem=mem(), device=device, gpu_peak_allocated_gb=(round(torch.cuda.max_memory_allocated() / 2 ** 30, 3) if str(device).startswith('cuda') and torch.cuda.is_available() else None), code=code_hashes(), written=now()))
            return 0 if st.get('status') in ('complete', 'interrupted') else (3 if st.get('status') == 'deadline' else 1)
        w = DA.capture_weights(T.capture, fit); I = SP.CaptureIndex(X, T.capture, fit, T.campaign, T.provider); fp = load_json(FOOTPRINT)
        rungs = [(I, SP.lattice_nodes(I, r, fp)[1]) for r in F['nbr_radii_m']] if F['lam'] > 0 else []; pos = np.full(T.n, -1, np.int64); pos[fit] = np.arange(len(fit))
        geo = V['geometry']; gk = 'bands' if geo == 'bands' else 'z_' + geo.split(':', 1)[1]
        if f'd_{gk}_fit' not in At: raise ValueError(f'atoms lack the {geo} distances (atoms.z_geometry_caches)')
        Dg = At['Dpp_bands'] if geo == 'bands' else At[f'Dpp_{gk}']   # the stop rule always uses the fixed teacher space (comparable across geometries)
        D = dict(fit=dict(X=X[fit], d=At[f'd_{gk}_fit'], w=w, cap=T.capture[fit]), stop=dict(X=X[stop], d=At['d_bands_stop'], w=DA.capture_weights(T.capture, stop), cap=T.capture[stop]),
                 atom_cap=At['atom_capture'], Dpp=torch.from_numpy(Dg), Dpp_stop=torch.from_numpy(At['Dpp_bands']), rungs=rungs, pos_in_fit=pos)
        binding = digest(dict(code=code_hashes(), table=T.identity, atoms=am['binding'], variant=variant, spec=V, field=F, recipe_sha256=rsha))
        torch.manual_seed(F['seed']); model = FD.FieldModel(V['kind'], am['M'], fp, F['cell_sizes_m'], F['features_per_level'], F['hidden'], At['log_marginal'], tuple(F['fourier_scales_m']))
        st = FD.fit(model, D, F, folder, device, log, binding, F['checkpoint_seconds'], stop_after_batches, deadline_unix)
        if st.get('status') == 'complete' and not (folder / 'fit_record.json').exists():
            save_json(folder / 'fit_record.json', dict(variant=variant, spec=V, field=F, coords=V['coords'], parameters=int(sum(p.numel() for p in model.parameters())), rungs={str(r): int(len(m)) for r, (_, m) in zip(F['nbr_radii_m'], rungs)},
                                                     runtime=runtime(), mem=mem(), device=device, gpu_peak_allocated_gb=(round(torch.cuda.max_memory_allocated() / 2 ** 30, 3) if str(device).startswith('cuda') and torch.cuda.is_available() else None), code=code_hashes(), written=now()))
        return 0 if st.get('status') in ('complete', 'interrupted') else (3 if st.get('status') == 'deadline' else 1)


def load_field(out, protocol, variant, M, fp, F):
    """A complete fit, verified (review F4): the model file must match the sha256 recorded at completion and carry the same binding."""
    folder = run_dir(out, protocol) / 'fits' / variant; st = load_json(folder / 'status.json')
    if st.get('status') != 'complete': raise ValueError(f'fit {variant} incomplete')
    if sha_file(folder / 'field_model.pt') != st.get('field_model_sha256'): raise ValueError(f'fit {variant} refused: field_model.pt differs from the sha256 recorded at completion')
    ck = torch.load(folder / 'field_model.pt', map_location='cpu', weights_only=False); V = VARIANTS[variant]
    if ck.get('binding') != st.get('binding'): raise ValueError(f'fit {variant} refused: model binding differs from its status')
    if V['kind'] == 'neighbour':
        N = load_json(folder / 'fit_record.json')['neighbour']; m = NB.NeighbourField(fp, F['cell_sizes_m'], F['features_per_level'], 4 * 1024, N['key_dim'], N['hidden'], N['scale_m'])
    else: m = FD.FieldModel(V['kind'], M, fp, F['cell_sizes_m'], F['features_per_level'], F['hidden'], None, tuple(F['fourier_scales_m']))
    m.load_state_dict(ck['model']); m.eval(); return m, st


# ------------------------------------------------------------------------------------------------------------------- evaluate
def supported_pairs_for(cfg, T, pr, folder, log, device='cpu'):
    """The supported co-occurrence pairs of a protocol (biel_field.targets.supported_pairs definition on the FIT rows). Reused from campaign 2
    when its read-out of the same protocol has the identical fit rows and the stored array matches its recorded hash; otherwise computed
    exactly (pair counts over the fit rows, chunked) and written with its hash."""
    p = folder / 'supported_pairs.npy'
    if p.exists(): return np.load(p), load_json(folder / 'supported_pairs.json')
    E = cfg['evaluation']; cd = CAMPAIGN2 / 'readout' / f"{cfg['inputs']['cache']}__{tag(pr['protocol'])}"
    if (cd / 'protocol.json').exists():
        c = load_json(cd / 'protocol.json'); arr = np.load(cd / 'supported_pairs.npy')
        if c['fit_rows_sha256'] == pr['fit_rows_sha256'] and sha_array(arr) == c['supported_pairs_sha256'] and c['pairs_cfg'] == dict(M=E['pairs'], min_count=E['pair_min_count']):
            np.save(p, arr); rec = dict(source='campaign 2 read-out of the identical fit rows', path=str(cd / 'supported_pairs.npy'), sha256=sha_array(arr), cfg=c['pairs_cfg']); save_json(folder / 'supported_pairs.json', rec); return arr, rec
    arr, keep_n = top_pairs_sparse(T.presence, pr['fit'], T.V, E['pairs'], E['pair_min_count'])
    np.save(p, arr); rec = dict(source='computed on the fit rows (sparse co-occurrence; the campaign-2 selection rule)', sha256=sha_array(arr), cfg=dict(M=E['pairs'], min_count=E['pair_min_count']), atoms_considered=int(keep_n))
    save_json(folder / 'supported_pairs.json', rec); return arr, rec


def top_pairs_sparse(presence, rows, V, M, min_count, chunk=8192, K0=1024, unpack=None):
    """biel_field.targets.supported_pairs exactly (the M most frequent co-present pairs among atoms present in >= min_count rows, ordered by
    descending count with ties in upper-triangle row-major order over the kept atoms, zero counts dropped), with bounded memory: a pair's count
    is at most the smaller of its atoms' counts, so counting pairs exactly among the atoms with count >= theta is sufficient as soon as the M-th
    selected count is >= theta (every excluded pair then counts < theta). theta is lowered (the atom set doubled) until that holds.
    The dense keep x keep matrix and its triangle index (which exhausted a 32 GB card) are never formed."""
    unpack = unpack or EV.unpack; rows = np.asarray(rows); cnt = np.zeros(V, np.int64)
    for s in range(0, len(rows), chunk): cnt += unpack(presence[rows[s:s + chunk]], V).sum(0)
    keep = np.flatnonzero(cnt >= min_count); kc = cnt[keep]; order = np.argsort(-kc, kind='stable'); K = min(K0, len(keep))
    while True:
        A = np.sort(order[:K]); theta = int(kc[order[K - 1]]); outside_max = int(kc[order[K]]) if K < len(keep) else -1; C = np.zeros((K, K), np.float64)
        for s in range(0, len(rows), chunk):
            X = unpack(presence[rows[s:s + chunk]], V)[:, keep[A]].astype(np.float32); C += (X.T @ X).astype(np.float64)
        iu = np.triu_indices(K, 1); c = C[iu].astype(np.int64); ok = c > 0; ii, jj, cc = A[iu[0][ok]], A[iu[1][ok]], c[ok]   # positions in keep (ascending atom id)
        sel = np.lexsort((jj, ii, -cc))[:M]
        if len(keep) == K or (len(sel) == M and cc[sel[-1]] > outside_max): break
        K = min(len(keep), 2 * K)
    return np.stack([keep[ii[sel]], keep[jj[sel]]], 1).astype(np.int64), len(keep)


DEADLINE_UNIX = None   # set by the CLI from the generation budget (release.budget); checked before every new evaluation part


class DeadlineReached(RuntimeError): pass


def _part(folder, name, binding, fn, log):
    """Resumable evaluation part: folder/parts/<name>.npz with its binding; recomputed only when missing or bound differently."""
    pf = folder / 'parts' / f'{name}.npz'; pj = folder / 'parts' / f'{name}.json'; note = None
    if pf.exists() and pj.exists():
        rec = load_json(pj)
        if rec.get('binding') == binding:
            if sha_file(pf) == rec.get('npz_sha256'): return dict(np.load(pf, allow_pickle=False))
            note = 'recomputed: the cached part did not match its recorded sha256'; log(f'  part {name}: {note}')
    if DEADLINE_UNIX is not None and time.time() > DEADLINE_UNIX: raise DeadlineReached(f'deadline reached before part {name} (completed parts are kept; resumable)')
    t0 = time.time(); arrs = fn(); save_npz(pf, **arrs); save_json(pj, dict(binding=binding, npz_sha256=sha_file(pf), seconds=round(time.time() - t0, 1), written=now(), note=note)); log(f'  part {name}: {time.time() - t0:.0f} s'); return arrs


def evaluate_stage(cfg, rsha, protocol, out, log, device='cpu', rows_limit=None):
    E = cfg['evaluation']; F = cfg['field']; rd = run_dir(out, protocol); folder = rd / 'evaluation'; fp = load_json(FOOTPRINT)
    with owned(folder):
        T, pr, _ = table_and_protocol(cfg, protocol, log, out); At, am = load_atoms(out, protocol); fit, stop = pr['fit'], pr['stop']; sc_all = pr['scored'] if len(pr['scored']) else pr['stop']
        if not len(pr['scored']): log('descriptive protocol: the stop rows (capture-disjoint from fit) are scored; the descriptive in-sample summaries are the ladder and the area-level tables')
        sel = np.arange(len(sc_all))
        if rows_limit is not None and rows_limit < len(sc_all): sel = np.sort(np.random.default_rng(E['seed']).choice(len(sc_all), rows_limit, replace=False))
        sc = sc_all[sel]; d_key = 'scored' if len(pr['scored']) else 'stop'; d_b, d_i = At[f'd_bands_{d_key}'][sel], At[f'd_img_{d_key}'][sel]; atoms = At['atoms']
        base = digest(dict(code=code_hashes(), table=T.identity, atoms=am['binding'], scored_rows_sha256=sha_array(T.rows[sc]), evaluation=E, recipe_sha256=rsha)); log(f'evaluate {protocol}: {len(sc)} scored rows (of {len(sc_all)})')
        pairs, prec = supported_pairs_for(cfg, T, pr, rd, log, device); P_atoms = EV.unpack(T.presence[atoms], T.V).astype(np.float32); Q_atoms = EV.pairs_targets(T.presence[atoms], T.V, pairs).astype(np.float32); t2 = EV.pairs_targets(T.presence[sc], T.V, pairs)
        laws = {}; pis = {}; nbfields = {}; fit_bindings = {}
        for variant in VARIANTS:
            st = rd / 'fits' / variant / 'status.json'
            if not st.exists() or load_json(st).get('status') != 'complete': log(f'  {variant}: no complete fit (skipped, reported)'); continue
            m, s_ = load_field(out, protocol, variant, am['M'], fp, F); fb = digest(dict(base=base, fit=s_['binding'])); fit_bindings[variant] = s_['binding']
            if VARIANTS[variant]['kind'] == 'neighbour':
                m = m.to(torch.device(device)); N = cfg['neighbour']; Yb = torch.from_numpy(np.asarray(T.y_bands)); Yi = torch.from_numpy(np.asarray(T.y_img))
                Xc = T.coords if VARIANTS[variant]['coords'] == 'true' else RF.reassign_within_provider(T, np.concatenate([fit, stop]), F['seed'])
                NI = NB.NeighbourIndex(T, Xc, fit, sc, N['K']); nbfields[variant] = (m, NI, Yb)
                Yr = torch.from_numpy(T.y_rel)
                laws[f'field_{variant}'] = _part(folder, f'field_{variant}', fb, lambda: NB.law_rows_neighbour(m, NI, T, Yb, Yi, pairs=pairs, S=E['rank_samples'], seed=E['seed'], device=device, Yr=Yr), log)
                if variant == 'neighbour':
                    NIo = NB.NeighbourIndex(T, Xc, fit, sc, N['K'], restrict='other_campaign')
                    laws['field_neighbour_other_campaign'] = _part(folder, 'field_neighbour_other_campaign', digest(dict(fb=fb, r='oc')), lambda: NB.law_rows_neighbour(m, NIo, T, Yb, Yi, pairs=pairs, S=E['rank_samples'], seed=E['seed'], device=device, presence=False, Yr=Yr), log)
                continue
            with torch.no_grad(): pis[variant] = np.concatenate([m.pi(torch.from_numpy(T.coords[sc[i:i + 4096]])).numpy() for i in range(0, len(sc), 4096)])
            laws[f'field_{variant}'] = _part(folder, f'field_{variant}', fb, lambda: dict(EV.law_rows(pis[variant], d_b, d_i, At['Dpp_bands'], At['Dpp_img'], T.bands(atoms), T.img(atoms), T.bands(sc), T.img(sc), P_atoms, T.presence[sc], T.V, Q_atoms, t2, S=E['rank_samples'], seed=E['seed'], device=device),
                                                                                   es_rel=EV.es_mixture_space(pis[variant], T.rel(sc), T.rel(atoms), device)), log)
        Ifit = SP.CaptureIndex(T.coords, T.capture, fit, T.campaign, T.provider)
        SP3 = ('bands', 'img', 'rel')
        for r in E['reference_radii_m']: laws[f'ref_r{r:g}'] = _part(folder, f'ref_r{r:g}', digest(dict(base=base, scale=r)), lambda: RF.score_reference(T, Ifit, sc, ('r', r), E['reference_cap'], E['seed'], device=device, ranks=E['rank_samples'], spaces=SP3), log)
        for k in E['reference_k']: laws[f'ref_k{k}'] = _part(folder, f'ref_k{k}', digest(dict(base=base, scale=k)), lambda: RF.score_reference(T, Ifit, sc, ('k', k), E['reference_cap'], E['seed'], device=device, ranks=E['rank_samples'], spaces=SP3), log)
        for restrict in ('other_campaign', 'other_provider'):
            for k in E['restricted_k']: laws[f'ref_k{k}_{restrict}'] = _part(folder, f'ref_k{k}_{restrict}', digest(dict(base=base, scale=k, restrict=restrict)), lambda: RF.score_reference(T, Ifit, sc, ('k', k), E['reference_cap'], E['seed'], restrict=restrict, device=device, spaces=SP3), log)
        # review F1 matched controls: at a FIXED radius, the other-campaign law vs an unrestricted law built from the SAME NUMBER of captures
        # drawn at random inside the radius (distance budget and support matched; the member distances of both are reported)
        for r in E['matched_radii_m']:
            laws[f'ref_r{r:g}_other_campaign'] = _part(folder, f'ref_r{r:g}_other_campaign', digest(dict(base=base, scale=r, restrict='other_campaign')), lambda: RF.score_reference(T, Ifit, sc, ('r', r), E['reference_cap'], E['seed'], restrict='other_campaign', device=device, spaces=SP3), log)
            mcount = laws[f'ref_r{r:g}_other_campaign']['captures']
            laws[f'ref_r{r:g}_support_matched'] = _part(folder, f'ref_r{r:g}_support_matched', digest(dict(base=base, scale=r, support='other_campaign')), lambda: RF.score_reference(T, Ifit, sc, ('r', r), E['reference_cap'], E['seed'] + 1, device=device, spaces=SP3, match_counts=mcount), log)
            # provider-matched: the query's provider on OTHER days vs the same number of random same-provider captures in the radius
            laws[f'ref_r{r:g}_other_campaign_same_provider'] = _part(folder, f'ref_r{r:g}_other_campaign_same_provider', digest(dict(base=base, scale=r, restrict='other_campaign_same_provider')), lambda: RF.score_reference(T, Ifit, sc, ('r', r), E['reference_cap'], E['seed'], restrict='other_campaign_same_provider', device=device, spaces=SP3), log)
            mcp = laws[f'ref_r{r:g}_other_campaign_same_provider']['captures']
            laws[f'ref_r{r:g}_same_provider_support_matched'] = _part(folder, f'ref_r{r:g}_same_provider_support_matched', digest(dict(base=base, scale=r, support='other_campaign_same_provider')), lambda: RF.score_reference(T, Ifit, sc, ('r', r), E['reference_cap'], E['seed'] + 1, restrict='same_provider', device=device, spaces=SP3, match_counts=mcp), log)
            # distance- AND support-matched controls (review F1 r3): each restricted member paired with the pool capture at the closest distance
            for tagd, restr, pool in (('', 'other_campaign', None), ('_same_provider', 'other_campaign_same_provider', 'same_provider')):
                ms = RF.restricted_sets(T, Ifit, sc, ('r', r), restr)
                laws[f'ref_r{r:g}{tagd}_distance_matched'] = _part(folder, f'ref_r{r:g}{tagd}_distance_matched', digest(dict(base=base, scale=r, distance_matched=restr)), lambda ms=ms, pool=pool: RF.score_reference(T, Ifit, sc, ('r', r), E['reference_cap'], E['seed'] + 2, restrict=pool, device=device, spaces=SP3, match_sets=ms), log)
        Cr = RF.reassign_within_provider(T, np.concatenate([fit, stop]), F['seed']); Ire = SP.CaptureIndex(Cr, T.capture, fit, T.campaign, T.provider)
        for k in E['restricted_k']: laws[f'ref_k{k}_reassigned'] = _part(folder, f'ref_k{k}_reassigned', digest(dict(base=base, scale=k, reassigned=F['seed'])), lambda: RF.score_reference(T, Ire, sc, ('k', k), E['reference_cap'], E['seed'], device=device, spaces=SP3), log)
        laws['ref_k16_capture_means'] = _part(folder, 'ref_k16_capture_means', digest(dict(base=base, cm=16)), lambda: RF.score_reference(T, Ifit, sc, ('k', 16), 10 ** 6, E['seed'], members='capture_means', device=device, spaces=('img',)), log)
        def quantised():
            sets, _ = RF.neighbour_captures(Ifit, T.coords[sc], ('k', 16), T.capture[sc]); near = At['nearest_atom_fit']; pos = np.full(T.n, -1, np.int64); pos[fit] = np.arange(len(fit)); pi = np.zeros((len(sc), am['M']), np.float32)
            for i, a in enumerate(sets):
                rr, w = Ifit.capture_rows(a); np.add.at(pi[i], near[pos[rr]], w / w.sum())
            o = EV.law_rows(pi, d_b, d_i, At['Dpp_bands'], At['Dpp_img'], T.bands(atoms), T.img(atoms), T.bands(sc), T.img(sc), S=E['rank_samples'], seed=E['seed'], device=device); return {k: v for k, v in o.items() if k.startswith('es_')}
        laws['ref_k16_quantised'] = _part(folder, 'ref_k16_quantised', digest(dict(base=base, q=16)), quantised, log)
        def marginal():
            g = np.random.default_rng(E['seed']); caps = g.choice(Ifit.n_captures, E['marginal_captures'], replace=False); rr, w = Ifit.capture_rows(np.sort(caps)); w = w / w.sum(); o = {}
            for space, Y in (('bands', T.y_bands), ('img', T.y_img), ('rel', T.y_rel)):
                X = torch.from_numpy(np.asarray(Y[rr], np.float32)); W = torch.from_numpy(w.astype(np.float32))
                # review F2 audit: the marginal law's pair term from a capture sample, by the capture-cluster finite-population estimator
                pair = float(SC.capture_cluster_pair(torch.cdist(X, X)[None], W[None], torch.from_numpy(T.capture[rr])[None], torch.tensor([float(len(caps))]), torch.tensor([float(Ifit.n_captures)]))[0])
                o[f'es_{space}'] = np.concatenate([((torch.cdist(torch.from_numpy(np.asarray(Y[sc[i:i + 2048]], np.float32)), X) * W[None]).sum(-1) - 0.5 * pair).numpy() for i in range(0, len(sc), 2048)]).astype(np.float32)
            return o
        laws['marginal_empirical'] = _part(folder, 'marginal_empirical', digest(dict(base=base, marg=E['marginal_captures'])), marginal, log)
        existing = {}
        for cache in E['existing_head_caches']:
            pp = CAMPAIGN2 / 'readout' / f'{cache}__{tag(protocol)}' / 'evaluation' / 'predictions.npz'
            if not pp.exists(): continue
            Z = np.load(pp); prow = Z['rows']; loc = np.searchsorted(prow, T.rows[sc]); okk = (loc < len(prow)) & (prow[np.minimum(loc, len(prow) - 1)] == T.rows[sc])
            if not okk.all(): log(f'  existing heads {cache}: {int((~okk).sum())} scored rows absent (skipped)'); continue
            for h in E['existing_heads']:
                o = {}
                for k in ('es_image', 'es_bands', 'presence_brier', 'cooccurrence_brier'):
                    if f'{h}__{k}' in Z.files: o[k] = Z[f'{h}__{k}'][loc]
                if o: existing[f'existing_{cache}_{h}'] = o
        for k, v in existing.items(): laws[k] = v
        # ---- strata (columns) and aggregates
        w = DA.capture_weights(T.capture, sc); blocks = T.block[sc]; s100 = np.array([len(a) for a in Ifit.ball(T.coords[sc], 100.0, T.capture[sc])])
        oc100 = np.array([int(np.sum(Ifit.campaign[a] != T.campaign[q])) for a, q in zip(Ifit.ball(T.coords[sc], 100.0, T.capture[sc]), sc)]); nn_atom = d_b.astype(np.float32).min(1); rare = np.searchsorted(np.quantile(nn_atom, np.linspace(0.1, 0.9, 9)), nn_atom)
        # review F1 covariates: distance to the nearest fit capture, whether it shares the query's provider, same-campaign fit support within 100 m
        nn_set, d1 = Ifit.knn(T.coords[sc], 1, T.capture[sc]); nn_c = np.array([a[0] if len(a) else -1 for a in nn_set]); prov_match = np.where(nn_c >= 0, Ifit.provider[np.maximum(nn_c, 0)] == T.provider[sc], False)
        sc100 = np.array([int(np.sum(Ifit.campaign[a] == T.campaign[q])) for a, q in zip(Ifit.ball(T.coords[sc], 100.0, T.capture[sc]), sc)])
        strata = dict(provider=T.provider[sc], support_100m=np.digitize(s100, [1, 3, 9, 33]), other_campaign_100m=(oc100 > 0).astype(np.int8), rarity_decile=rare,
                      nearest_fit_m=np.digitize(d1, E['matched_distance_edges_m']), nearest_provider_match=prov_match.astype(np.int8), same_campaign_100m=(sc100 > 0).astype(np.int8))
        covariates = dict(nearest_fit_m=d1.astype(np.float32), nearest_provider_match=prov_match.astype(np.int8), support_100m=s100.astype(np.int32), same_campaign_100m=sc100.astype(np.int32), other_campaign_100m=oc100.astype(np.int32))
        def key_es(law):
            v = laws[law]; return v.get('es_bands', v.get('es_image')), v.get('es_img', v.get('es_image'))
        S = dict(protocol=protocol, disclosure=pr['disclosure'], scored_rows=int(len(sc)), scored_of=int(len(sc_all)), bounded=bool(len(sc) < len(sc_all)), atoms=dict(M=am['M'], binding=am['binding']), supported_pairs=prec, laws={}, paired={}, strata={}, calibration={}, area={},
                 exposure='the field reads only fixed teacher targets (DINO.txt-aligned cells of the frozen teacher, cached relation labels / part geometry) and camera positions: no adapter is involved; held-out captures (campaign folds: held-out campaigns) entered no atom, reference, node, fit or stop statistic. The existing coordinate heads read codes of a production adapter that saw these captures (campaign-2 disclosure).',
                 written=None)
        for law, v in laws.items():
            rec = {}
            for k in ('es_bands', 'es_img', 'es_image', 'es_rel', 'presence_brier', 'cooccurrence_brier', 'eff_atoms'):
                if k in v: rec[k] = EV.bb(v[k], blocks, w, E['bootstrap'], E['seed'])
            if 'captures' in v: rec['undefined_rows'] = int(np.isnan(v.get('es_bands', v.get('es_img'))).sum()); rec['captures_median'] = float(np.median(v['captures'])); rec['radius_m_median'] = float(np.nanmedian(v['radius_m'])) if 'radius_m' in v else None
            if 'member_dist_m' in v: rec['member_dist_m_median'] = float(np.nanmedian(v['member_dist_m']))
            S['laws'][law] = rec
        ref_names = [n for n in laws if n.startswith('ref_r') or (n.startswith('ref_k') and len(n.split('_')) == 2)]   # unrestricted rungs only
        base_laws = [n for n in ('field_blind', 'field_fourier', 'field_multires', 'field_multires_obs', 'marginal_empirical', 'ref_k16', f"ref_k{cfg['neighbour']['K']}") if n in laws] + [n for n in laws if n.startswith('existing_')]
        for a in [n for n in laws if n.startswith('field_')]:
            for b in base_laws + ref_names:
                if a == b: continue
                for k_a, k_b, sp in (('es_bands', 'es_bands', 'bands'), ('es_image', 'es_img', 'image'), ('es_rel', 'es_rel', 'rel')):
                    va = laws[a].get(k_a); vb = laws[b].get(k_b, laws[b].get(k_a))
                    if va is not None and vb is not None: S['paired'][f'{a}_minus_{b}__es_{sp}'] = EV.bb(va - vb, blocks, w, E['bootstrap'], E['seed'])
        for name, st_ in strata.items():
            S['strata'][name] = {}
            for val in np.unique(st_):
                m = st_ == val; S['strata'][name][str(int(val))] = dict(rows=int(m.sum()), **{law: float(np.nansum(laws[law][k][m] * w[m]) / max(np.sum(w[m] * np.isfinite(laws[law][k][m])), 1e-12)) for law in laws for k in ('es_bands',) if k in laws[law]})
        # review F1: paired differences inside cells of (distance to the nearest fit capture) x (nearest fit capture shares the provider);
        # the matched-radius other-campaign vs support-matched contrast on rows where both are defined
        S['matched'] = EV.matched_cells(laws, E['matched_comparisons'], strata['nearest_fit_m'], strata['nearest_provider_match'], blocks, w, E['bootstrap'], E['seed'], E['matched_distance_edges_m'])
        S['matched_radius'] = {}
        for r in E['matched_radii_m']:
            for tagm, an, bn in (('any_provider', f'ref_r{r:g}_other_campaign', f'ref_r{r:g}_support_matched'), ('same_provider', f'ref_r{r:g}_other_campaign_same_provider', f'ref_r{r:g}_same_provider_support_matched'),
                                 ('any_provider_distance_matched', f'ref_r{r:g}_other_campaign', f'ref_r{r:g}_distance_matched'), ('same_provider_distance_matched', f'ref_r{r:g}_other_campaign_same_provider', f'ref_r{r:g}_same_provider_distance_matched')):
                a, b = laws.get(an), laws.get(bn)
                if a is None or b is None: continue
                S['matched_radius'].setdefault(str(r), {})[tagm] = {}
                for sp in ('bands', 'img', 'rel'):
                    ok = np.isfinite(a[f'es_{sp}']) & np.isfinite(b[f'es_{sp}']) & (a['captures'] >= 2) & (b['captures'] == a['captures'])
                    if ok.sum() < 50: S['matched_radius'][str(r)][tagm][sp] = dict(rows=int(ok.sum()), status='too few rows with >= 2 other-campaign captures'); continue
                    S['matched_radius'][str(r)][tagm][sp] = dict(rows=int(ok.sum()), other_campaign_minus_support_matched=EV.bb((a[f'es_{sp}'] - b[f'es_{sp}'])[ok], blocks[ok], w[ok], E['bootstrap'], E['seed']),
                                                                 member_dist_m_median=dict(other_campaign=float(np.nanmedian(a['member_dist_m'][ok])), support_matched=float(np.nanmedian(b['member_dist_m'][ok]))),
                                                                 captures_median=float(np.median(a['captures'][ok])), providers=sorted(int(x) for x in np.unique(T.provider[sc][ok])),
                                                                 member_dist_m_mean=dict(other_campaign=float(np.nanmean(a['member_dist_m'][ok])), matched=float(np.nanmean(b['member_dist_m'][ok]))),
                                                                 distance_mismatch_m_median=(float(np.nanmedian(b['distance_mismatch_m'][ok])) if 'distance_mismatch_m' in b else None),
                                                                 rows_dropped_unmatched=int((np.isfinite(a[f'es_{sp}']) & (a['captures'] >= 2) & ~ok).sum()))
        import biel_field.calibration as BCAL
        for law, v in laws.items():
            for sp in ('image', 'bands'):
                r = v.get(f'rank_{sp}')
                if r is not None and (r >= 0).any(): S['calibration'][f'{law}__{sp}'] = BCAL.histogram(r[r >= 0], E['rank_samples'], w[r >= 0])
        # ---- area level (held-out protocols only)
        # area-level intervals only where certified (review F3 r3); no bound certification table -> intervals withheld (fail closed)
        cert, cert_rec = None, dict(status='absent: area-level intervals withheld (descriptive means only)')
        cp = E.get('interval_certification')
        if cp and (Path(cp) if Path(cp).is_absolute() else REPO_ROOT / cp).exists():
            cpp = Path(cp) if Path(cp).is_absolute() else REPO_ROOT / cp; cert = load_json(cpp); cert_rec = dict(path=str(cpp), sha256=sha_file(cpp), method=cert['method'], rule=cert.get('rule'))
        S['interval_certification'] = cert_rec
        if len(pr['scored']) and pis:
            pos_sc = np.full(T.n, -1, np.int64); pos_sc[sc] = np.arange(len(sc))
            for r in E['area_radii_m']:
                pos_fit = np.full(T.n, -1, np.int64); pos_fit[fit] = np.arange(len(fit))
                row_laws = {v: (lambda rows, w, m=m, NI=NI, Yb=Yb: NB.member_draws(m, NI, Yb, rows, w, E.get('area_member_draws', 12), E['seed'], device)) for v, (m, NI, Yb) in nbfields.items()}
                # each radius is a resumable, deadline-checked part (review F6: a long evaluation stops before a new part, never mid-way)
                def area_fn(r=r, row_laws=row_laws, pos_fit=pos_fit):
                    rec, nodes = EV.area_level(T, fit, sc, r, fp, pis, pos_sc, d_b, At['Dpp_bands'], 'blind', E['area_cap'], E['area_max_nodes'], E['area_max_pairs'], E['seed'], device, At['nearest_atom_fit'], pos_fit, row_laws, certification=cert)
                    return dict({k: np.asarray(v) for k, v in nodes.items()}, __rec=np.frombuffer(json.dumps(rec, default=lambda o: o.item() if hasattr(o, 'item') else str(o)).encode(), np.uint8))
                arrs = dict(_part(folder, f'area_r{r:g}', digest(dict(base=base, area=r, fits=fit_bindings, cert=cert_rec.get('sha256'), E={k: E[k] for k in ('area_cap', 'area_max_nodes', 'area_max_pairs', 'area_member_draws') if k in E})), area_fn, log))
                rec = json.loads(bytes(arrs.pop('__rec')).decode()); nodes = arrs
                S['area'][str(r)] = rec; save_npz(folder / f'area_nodes_r{r:g}.npz', **nodes); log(f"  area r={r:g}: {rec.get('nodes')} nodes" + ('' if 'persistence' not in rec else ' ' + json.dumps({k: round(v['mean'], 4) for k, v in rec['persistence'].items()})))
        S['strata_definitions'] = dict(provider='frozen provider code', support_100m='fit captures within 100 m: 0 | 1-2 | 3-8 | 9-32 | >32', other_campaign_100m='any fit capture of another provider x day campaign within 100 m', rarity_decile='decile of the distance to the nearest atom (bands); 9 = rarest',
                                       nearest_fit_m=f"bin of the distance to the nearest fit capture over edges {E['matched_distance_edges_m']} m", nearest_provider_match='the nearest fit capture has the query provider (1) or not (0)',
                                       same_campaign_100m='any fit capture of the query campaign within 100 m (0 by construction in campaign folds)')
        S['written'] = now(); S['code'] = code_hashes(); S['runtime'] = runtime(); save_json(folder / 'scores.json', S)
        save_npz(folder / 'rows.npz', rows=T.rows[sc], weight=w, block=blocks, **{f'{law}__{k}': v for law, vv in laws.items() for k, v in vv.items() if isinstance(v, np.ndarray) and v.shape[:1] == (len(sc),)}, **{f'stratum__{k}': v for k, v in strata.items()},
                 **{f'covariate__{k}': v for k, v in covariates.items()})
        # review R4-2: the completion record is written LAST, atomically: digests of the row-score payload and the summary, the rows actually
        # scored and every upstream identity the evaluation consumed. Release verification and the cross-family comparison authenticate against it.
        from .release import completion_record
        fits_now = {v: load_json(rd / 'fits' / v / 'status.json') for v in fit_bindings}
        save_json(folder / 'complete.json', completion_record(folder, protocol, pr, T.rows[sc], bool(S['bounded']), am, fits_now, cert_rec, code_hashes()))
        log(f'evaluation written: {folder}'); return 0


# ------------------------------------------------------------------------------------------------------------------- export / examples
def export_stage(cfg, rsha, protocol, variant, out, log, name=None):
    """Export the atom field `variant` (global vocabulary field) and, when fitted, the neighbour field of the same protocol."""
    from . import query as QY
    name = name or f'{tag(protocol)}__{variant}'; F = cfg['field']; fp = load_json(FOOTPRINT)
    with owned(Path(out) / 'export', f'{name}.lock'):
        T, pr, _ = table_and_protocol(cfg, protocol, log, out); At, am = load_atoms(out, protocol); m, st = load_field(out, protocol, variant, am['M'], fp, F); nbx = None
        nst = run_dir(out, protocol) / 'fits' / 'neighbour' / 'status.json'
        if nst.exists() and load_json(nst).get('status') == 'complete':
            nm, ns = load_field(out, protocol, 'neighbour', am['M'], fp, F); nbx = dict(state=nm.state_dict(), neighbour=load_json(run_dir(out, protocol) / 'fits' / 'neighbour' / 'fit_record.json')['neighbour'], field=F, fit_binding=ns['binding'], stopped_by=ns['stopped_by'], best_epoch=ns['best_epoch'])
        QY.build_export(T, pr, At, am, m.state_dict(), dict(VARIANTS[variant], name=variant, fit_binding=st['binding'], stopped_by=st['stopped_by'], best_epoch=st['best_epoch'], epochs_run=st['epochs_run']), F, Path(out) / 'export' / name, log, neighbour=nbx)
    return 0


def examples_stage(cfg, out, log, name):
    """Deterministic example queries (no hand-picked places or words): the three best-supported 200 m neighbourhoods, three seeded random
    supported neighbourhoods and one unsupported lattice point; the three most frequent measured terms, two seeded terms of the bridge set and
    one non-vocabulary string; two photographs (seeded fit rows) and one held-out row passed as vectors."""
    from . import query as QY
    import pandas as pd
    E = cfg['examples']; q = QY.FieldQuery(Path(out) / 'export' / name); g = np.random.default_rng(E['seed']); fp = q.fp; res = dict(export=name, written=None, places=[], words=[], photos=[])
    c, mm, _ = SP.lattice_nodes(q.index, 200.0, fp); sup = np.array([len(x) for x in mm]); best = np.argsort(-sup)[:3]; rnd = g.choice(np.setdiff1d(np.arange(len(c)), best), 3, replace=False)
    for i in list(best) + list(rnd): res['places'].append(q.place(float(c[i, 0]), float(c[i, 1]), radius_m=200.0))
    grid = np.stack(np.meshgrid(fp['e_min'] + np.arange(0, fp['width_m'], 250.0), fp['n_min'] + np.arange(0, fp['width_m'], 250.0), indexing='ij'), -1).reshape(-1, 2); dd, _ = q.index.tree.query(grid, k=1); u = grid[int(np.argmax(dd))]
    res['places'].append(q.place(float(u[0]), float(u[1]), radius_m=200.0)); v = pd.read_parquet(QY.MEASURED_VOCAB / 'vocabulary.parquet', columns=['term', 'n_frames', 'bridge_top400'])
    words = v.sort_values('n_frames', ascending=False).term.head(3).tolist() + v[v.bridge_top400].term.sample(2, random_state=E['seed']).tolist() + ['not_a_measured_term']
    for wd in words: res['words'].append(q.word(wd, 200.0))
    for r in g.choice(q.S['rows'], 2, replace=False): res['photos'].append(q.photo(row=int(r)))
    res['written'] = now(); save_json(Path(out) / 'export' / name / 'examples.json', res); log(f'examples written ({len(res["places"])} places, {len(res["words"])} words, {len(res["photos"])} photos)'); return 0
