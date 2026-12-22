"""Export and query interface of the shared / campaign field (descriptive_campaign fit). Machine-readable, digest-bound, photograph-linked.

Export (published atomically; every file digest in the manifest; the query refuses a changed file):
  fields.pt          the registered field (sc) and the two identifiability sensitivity fields (sc_free, sc_weak), with their campaign index
  atoms.npz / atoms_identity.parquet      the 4,096 real configurations: LV95 camera position, provider, campaign, fixed targets, inherited terms
  support.npz / support_identity.parquet  the fit photographs (positions, campaign, provider, nearest atom, fixed targets)
  campaigns.parquet  campaign appearance profiles: provider, date status, support, capped weight, the centred code, its norm, the local
                     curvature shrinkage PROXIES (scfield.DIAGNOSTICS_DEFINITION; no uncertainty is estimated: withheld as unavailable), overlap
                     connectivity (any-overlap and robust components at the flag radius, component size, main-component membership), the most
                     up- / down-weighted configurations (total tilt against the central campaign, and the campaign's own part against its provider)
  providers.json     provider codes (norm, shrinkage proxies)
  overall.npz        the overall shared law (mean over the fit capture positions) for the prior-sensitivity rule
  nodes_r<R>.npz     per supported lattice node at each export scale: LV95 centre, support (captures, campaigns, providers, undated), flag,
                     comparability (overlap.COMPARABILITY), bridge, the main component, the captures decomposed and those of other components,
                     WITHHELD status, and the neighbourhood laws as top-64 configurations + the remaining mass: observed (EVERY member snapped to
                     its nearest configuration: the observed fallback), shared (softmax(s) aggregated over the DECOMPOSED members' positions),
                     predictive_any (the unseen-campaign law, provider unknown, same members) and the separation stability (exact energy distances
                     between the shared laws of the registered, residual-free and weak-prior fields, and to the overall shared law)
Comparability (review r1, R1-2): a neighbourhood is decomposed only within one overlap component; cross-place comparisons and rankings use only
nodes of the main component (overlap.COMPARABLE) with a reported flag; other components are component-specific and never ranked against it.
Exact distributions at any position are recomputed from fields.pt by the query (the node files are summaries).
ROLES: shared = configurations recurring across campaigns at the place (a centring convention defines its zero; never presented as a
prediction); predictive = the law for a new campaign (probabilities averaged over the fitted campaign codes of a provider, or of all
providers); observed = what the fit photographs show. Words are INHERITED DINO.txt alignment (cosine of measured term vectors with
teacher-aligned configuration vectors), reported separately and tied to photographs; no concept is learned and no name is invented."""
import json
from pathlib import Path
import numpy as np, pandas as pd, torch
from .common import MEASURED_VOCAB, FOOTPRINT, sha_file, sha_array, save_json, save_npz, save_torch, load_json, digest, code_hashes, now, publish_dir
from . import data as DA, overlap as OV, scfield as SF, laws as LW
from biel_field_ms_r3.spatial import CaptureIndex, lattice_nodes

PROVENANCE = dict(
    fitted=['shared component s(x): learned location-dependent weights over 4,096 real fit configurations, each campaign\'s own configurations never explaining its own photographs (trained here)',
            'campaign / provider appearance codes and directions (trained here, shrunk towards the provider and the centre)'],
    measured=['teacher targets per photograph (2 x 2 band configurations, image means, presence; frozen DINO.txt-aligned teacher; not trained here)',
              'relation profiles: summaries of cached teacher relation labels (teacher estimates, not surveyed geometry; not trained here)',
              'observed neighbourhoods: the fit photographs near a place with providers, campaigns, dates and support'],
    inherited=['words: cosine similarity between measured DINO.txt term vectors and teacher-aligned configuration vectors (inherited; no concept learned; no name invented)'],
    not_claimed='newly trained visual features, conceptual learning, surveyed geometry, causal separation of geography from campaign, a landscape type or meaning')
QUALIFIER = ('inherited DINO.txt alignment: cosine of measured term vectors with teacher-aligned configuration vectors; not new conceptual learning; no landscape name is assigned; '
             'a measured term that reads like a place name or a non-English word is a similarity of vectors, not evidence about the place')
TOP = 64


def F_norm(a): a = np.asarray(a, np.float32); return a / np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), 1e-12)


def _top(L, k=TOP):
    idx = np.argsort(-L, 1)[:, :k].astype(np.int32); wts = np.take_along_axis(L, idx, 1).astype(np.float32); return idx, wts, (1.0 - wts.sum(1)).astype(np.float32)


@torch.no_grad()
def _capture_laws(model, xy, mode, device, provider=None, batch=512):
    out = np.empty((len(xy), model.M), np.float32); dev = torch.device(device); model = model.to(dev).eval()
    for s in range(0, len(xy), batch):
        x = torch.from_numpy(xy[s:s + batch]).to(dev); pv = None if provider is None else torch.full((len(x),), int(provider), device=dev, dtype=torch.long)
        out[s:s + batch] = SF.predictive(model, x, pv if pv is not None else torch.zeros(len(x), dtype=torch.long, device=dev), mode).float().cpu().numpy()
    return out


def _ed_rows(La, Lb, Dpp, device):
    return LW.atom_ed(La.astype(np.float32), Lb.astype(np.float32), Dpp, device)


def build_export(cfg, T, pr, A, am, fits, out_dir, log, device='cpu', ov=None, residuals_path=None):
    """fits: {variant: (model, status, setup)} for sc, sc_free, sc_weak (descriptive_campaign). Writes the export folder atomically."""
    X = cfg['export']; out_dir = Path(out_dir); tmp = out_dir.with_name(out_dir.name + '.tmp'); tmp.mkdir(parents=True, exist_ok=True)
    sc, st, S = fits['sc']; CI = S['CI']; fit = pr['fit']; atoms = A['atoms']; dev = device; fp = S['fp']   # the footprint the fields were built with
    vocab = pd.read_parquet(MEASURED_VOCAB / 'vocabulary.parquet', columns=['term', 'term_id', 'n_frames']); Tm = F_norm(np.load(MEASURED_VOCAB / 'text_patch_matrix.npy').astype(np.float32)); meta = load_json(MEASURED_VOCAB / 'text_patch_matrix_meta.json')
    Ai = T.img(atoms); Ab = T.bands(atoms); Sim = F_norm(Ai) @ Tm.T; top = np.argsort(-Sim, 1)[:, :20]
    band_top = np.stack([np.argsort(-(F_norm(Ab[:, b * T.D:(b + 1) * T.D]) @ Tm.T), 1)[:, :5] for b in range(4)], 1)
    save_npz(tmp / 'atoms.npz', atom_rows=T.rows[atoms], atom_index=atoms, coords=T.coords[atoms], capture=T.capture[atoms], provider=T.provider[atoms], campaign=T.campaign[atoms], unit=pr['unit'][atoms], y_img=T.y_img[atoms], y_bands=T.y_bands[atoms], y_rel=T.y_rel[atoms],
             top_terms=top.astype(np.int32), top_scores=np.take_along_axis(Sim, top, 1).astype(np.float32), band_top_terms=band_top.astype(np.int32), Dpp_bands=A['Dpp_bands'])
    pd.DataFrame(dict(atom=np.arange(len(atoms)), row=T.rows[atoms], observation_id=T.observation_id[atoms], provider=T.provider_name[atoms], captured_at=T.captured_at[atoms], campaign_key=T.campaign_key[atoms])).to_parquet(tmp / 'atoms_identity.parquet', index=False)
    save_npz(tmp / 'support.npz', rows=T.rows[fit], coords=T.coords[fit], capture=T.capture[fit], provider=T.provider[fit], campaign=T.campaign[fit], kidx=CI['row_kidx'], nearest_atom=A['nearest_atom_fit'], y_img=T.y_img[fit], y_bands=T.y_bands[fit], y_rel=T.y_rel[fit])
    pd.DataFrame(dict(row=T.rows[fit], observation_id=T.observation_id[fit], provider=T.provider_name[fit], captured_at=T.captured_at[fit], campaign_key=T.campaign_key[fit])).to_parquet(tmp / 'support_identity.parquet', index=False)
    save_torch(tmp / 'fields.pt', dict({v: dict(state=m.state_dict(), binding=s_['binding'], spec=S_['spec'], residual=bool(getattr(m, 'residual', False)), epochs_cap=s_.get('epochs_cap'), bounded=bool(s_.get('bounded'))) for v, (m, s_, S_) in fits.items()},
                                       index=dict(keys=CI['keys'], key_names=CI['key_names'].astype(str), provider=CI['provider'], omega_p=CI['omega_p'], omega_kp=CI['omega_kp'], captures=CI['captures'], date_known=CI['date_known']),
                                       field=cfg['field'], residual=cfg['residual'], M=int(len(atoms)), footprint=fp))
    # ---- campaign appearance profiles
    with np.load(residuals_path, allow_pickle=False) as Rz: R = {k: Rz[k] for k in Rz.files}
    with torch.no_grad():
        U = sc.U().cpu().numpy(); mu, e = sc.centred(); tot = (sc.codes() @ sc.U().T).cpu().numpy(); own = (e @ sc.U().T).cpu().numpy()
    up = np.argsort(-tot, 1)[:, :8]; dn = np.argsort(tot, 1)[:, :8]; oup = np.argsort(-own, 1)[:, :8]
    fr = cfg['overlap']['flag_radius_m']; ctx = OV.component_context(ov, fr); okeys = ov['campaign_keys']; kpos = {int(k): i for i, k in enumerate(okeys)}
    oi = np.array([kpos.get(int(k), -1) for k in CI['keys']]); terms = vocab.term.values
    if (oi < 0).any(): raise ValueError('a fit campaign is absent from the overlap inventory of the same fit rows')
    camp = pd.DataFrame(dict(campaign=CI['keys'], key=CI['key_names'].astype(str), provider=[DA.PROVIDER_NAMES[p] for p in CI['provider']], date_known=CI['date_known'], captures=CI['captures'].astype(np.int64), rows=R['rows'], capped_weight=R['weight'],
                             code_norm=R['code_norm'], own_code_norm=R['e_norm'], shrinkage_proxy_best_direction=R['shrinkage'], shrinkage_proxy_average_directions=R['shrinkage_mean'],
                             shrinkage_proxy_status=[str(SF.SHRINK_STATUS[s]) for s in R['status']], uncertainty_status='withheld: unavailable (no calibrated uncertainty estimator is certified)',
                             overlap_component=ctx['comp'][oi], overlap_component_robust=ctx['comp_robust'][oi], overlap_component_size=ctx['size'][oi], overlap_isolated=ctx['size'][oi] == 1, in_main_component=ctx['comp'][oi] == ctx['main'],
                             up_atoms=[list(map(int, x)) for x in up], down_atoms=[list(map(int, x)) for x in dn], own_up_atoms=[list(map(int, x)) for x in oup],
                             up_terms=[[str(terms[top[a, 0]]) for a in x[:5]] for x in up], down_terms=[[str(terms[top[a, 0]]) for a in x[:5]] for x in dn]))
    for j in range(R['code'].shape[1]): camp[f'code_{j}'] = R['code'][:, j]
    camp.to_parquet(tmp / 'campaigns.parquet', index=False)
    save_json(tmp / 'providers.json', {DA.PROVIDER_NAMES[p]: dict(code=[float(x) for x in R['provider_code'][p]], code_norm=float(np.linalg.norm(R['provider_code'][p])), shrinkage_proxy_best_direction=float(R['provider_shrinkage'][p]),
                                                                  shrinkage_proxy_average_directions=float(R['provider_shrinkage_mean'][p]), uncertainty='withheld: unavailable') for p in range(len(DA.PROVIDER_NAMES))})
    # ---- per-capture laws, then node aggregates at every export scale
    I = CaptureIndex(T.coords, T.capture, fit, T.campaign, T.provider); xy = I.xy; log(f'export: per-capture laws at {len(xy)} capture positions')
    Ls = _capture_laws(sc, xy, 'shared', dev); La = _capture_laws(sc, xy, 'any', dev); Lf = _capture_laws(fits['sc_free'][0], xy, 'shared', dev); Lw = _capture_laws(fits['sc_weak'][0], xy, 'shared', dev)
    near = A['nearest_atom_fit']; pos_fit = np.full(T.n, -1, np.int64); pos_fit[fit] = np.arange(len(fit)); g_shared = Ls.mean(0); M = len(atoms)
    save_npz(tmp / 'overall.npz', overall_shared=g_shared.astype(np.float32)); files = []
    for r in X['scales_m']:
        centres, members, tab = OV.node_flags(T, fit, ov, r, fp, fr, min_captures=1); n = len(centres); emp = np.zeros((n, M), np.float32); agg = {k: np.zeros((n, M), np.float32) for k in ('shared', 'any', 'free', 'weak')}
        for i, m in enumerate(members):
            if not len(m): continue
            rows, w_ = I.capture_rows(m); np.add.at(emp[i], near[pos_fit[rows]], w_ / w_.sum()); md = tab['decompose'][i]   # observed: every member; the decomposition: one component only
            if not len(md): continue
            cw = np.ones(len(md)) / len(md)
            for k, L in (('shared', Ls), ('any', La), ('free', Lf), ('weak', Lw)): agg[k][i] = cw @ L[md]
        ed_w = _ed_rows(agg['shared'], agg['weak'], A['Dpp_bands'], dev); ed_f = _ed_rows(agg['shared'], agg['free'], A['Dpp_bands'], dev); ed_g = _ed_rows(agg['shared'], np.repeat(g_shared[None], n, 0), A['Dpp_bands'], dev)
        withheld = np.isin(tab['flag_names'][tab['flag']], OV.WITHHELD); prior_sensitive = ed_w > X['prior_sensitivity_fraction'] * np.maximum(ed_g, 1e-12)
        d = dict(centres=centres, **{k: v for k, v in tab.items() if k not in ('lattice', 'decompose')}, withheld=withheld, prior_sensitive=prior_sensitive & ~withheld, ed_shared_weak=ed_w, ed_shared_free=ed_f, ed_shared_overall=ed_g)
        for k, L in (('observed', emp), ('shared', agg['shared']), ('predictive_any', agg['any'])): idx, wts, rest = _top(L); d.update({f'{k}_atoms': idx, f'{k}_weights': wts, f'{k}_rest': rest})
        save_npz(tmp / f'nodes_r{r:g}.npz', **d); files.append(f'nodes_r{r:g}.npz'); log(f"export r={r:g} m: {n} nodes, withheld {int(withheld.sum())}, prior-sensitive {int(prior_sensitive.sum())}")
    man = dict(protocol=pr['protocol'], disclosure=pr['disclosure'], atoms_binding=am['binding'], diagnostics_definition=SF.DIAGNOSTICS_DEFINITION, uncertainty='withheld: unavailable (no calibrated uncertainty estimator is certified)',
               comparability=dict(names=list(OV.COMPARABILITY), comparable=list(OV.COMPARABLE), bridge=list(OV.BRIDGE), main_component=int(ctx['main']), flag_radius_m=fr,
                                  rule='each neighbourhood is decomposed within one overlap component; captures of other components are observed only; cross-place rankings use only reported nodes of the main component; weak bridges are labelled',
                                  identification='overlap is necessary support, not proof: within a component the split is identified only under the model assumptions and comparable local distributions; numerical centring alone identifies nothing'),
               prior_sensitivity_fraction=float(X['prior_sensitivity_fraction']), fits={v: dict(binding=s_['binding'], stopped_by=s_['stopped_by'], best_epoch=s_['best_epoch'], epochs_run=s_['epochs_run'], epochs_cap=s_.get('epochs_cap'), bounded=bool(s_.get('bounded'))) for v, (m, s_, S_) in fits.items()},
               bounded=any(bool(s_.get('bounded')) or s_.get('epochs_cap') is None for v, (m, s_, S_) in fits.items()),
               scales_m=X['scales_m'], flags=dict(names=list(OV.FLAGS), withheld=list(OV.WITHHELD), flag_radius_m=fr, prior_sensitive=f"ED(shared registered, shared weak prior) > {X['prior_sensitivity_fraction']} x ED(shared, overall shared law): the separation at the node moves with the prior"),
               text=dict(vocabulary=str(MEASURED_VOCAB / 'vocabulary.parquet'), vocabulary_sha256=sha_file(MEASURED_VOCAB / 'vocabulary.parquet'), matrix=str(MEASURED_VOCAB / 'text_patch_matrix.npy'), matrix_sha256=sha_file(MEASURED_VOCAB / 'text_patch_matrix.npy'),
                         vocab_sha1=meta.get('vocab_sha1'), terms=int(len(vocab)), provenance=meta.get('provenance')),
               table=T.identity, code=code_hashes(), qualifier=QUALIFIER, provenance=PROVENANCE, files={p.name: sha_file(p) for p in sorted(tmp.iterdir()) if p.is_file()}, written=now(),
               claims='engineering artefact: measured summaries of the fixed teacher space and the fitted fields; no landscape type, meaning, causal separation or human validity is claimed')
    save_json(tmp / 'manifest.json', man); publish_dir(tmp, out_dir); log(f'export published: {out_dir}'); return out_dir


class SCQuery:
    def __init__(self, export_dir, device='cpu'):
        self.dir = Path(export_dir); self.man = load_json(self.dir / 'manifest.json')
        for name, sha in self.man['files'].items():
            if sha_file(self.dir / name) != sha: raise ValueError(f'export file changed since publication: {name}')
        t = self.man['text']
        if sha_file(t['matrix']) != t['matrix_sha256'] or sha_file(t['vocabulary']) != t['vocabulary_sha256']: raise ValueError('measured vocabulary / text matrix changed since export')
        self.vocab = pd.read_parquet(t['vocabulary'], columns=['term', 'n_frames', 'bridge_top400']); self.terms = self.vocab.term.tolist(); self.term_index = {s: i for i, s in enumerate(self.terms)}; self.Tm = F_norm(np.load(t['matrix']).astype(np.float32))
        self.A = dict(np.load(self.dir / 'atoms.npz')); self.Aid = pd.read_parquet(self.dir / 'atoms_identity.parquet'); self.S = dict(np.load(self.dir / 'support.npz')); self.Sid = pd.read_parquet(self.dir / 'support_identity.parquet')
        self.camp = pd.read_parquet(self.dir / 'campaigns.parquet'); self.prov = load_json(self.dir / 'providers.json'); ck = torch.load(self.dir / 'fields.pt', map_location='cpu', weights_only=False); self.fp = ck['footprint']; ix = ck['index']; f = ck['field']; self.ix = ix
        self.models = {}
        for v in ('sc', 'sc_free', 'sc_weak'):
            m = SF.SharedCampaignField(ck['M'], self.fp, f['cell_sizes_m'], f['features_per_level'], f['hidden'], np.zeros(ck['M']), ix['provider'], ix['omega_p'], ix['omega_kp'], ck['residual']['rank_q'], ck[v]['residual'], 0)
            m.load_state_dict(ck[v]['state']); m.eval(); self.models[v] = m
        n = len(self.S['rows']); self.index = CaptureIndex(self.S['coords'], self.S['capture'], np.arange(n), self.S['campaign'], self.S['provider']); self.D = self.A['y_img'].shape[1]; self.Dpp = self.A['Dpp_bands']
        self.nodes = {float(p.stem[7:]): dict(np.load(p, allow_pickle=True)) for p in sorted(self.dir.glob('nodes_r*.npz'))}; self.atom_img_n = F_norm(self.A['y_img']); self.key_of = dict(zip(self.camp.key, range(len(self.camp))))
        # per capture position of the support index: its campaign's overlap components (the same arrays the export's node files used)
        cmp_ = self.man['comparability']; self.main = int(cmp_['main_component']); self.overall = np.load(self.dir / 'overall.npz')['overall_shared']; self.psf = float(self.man['prior_sensitivity_fraction'])
        crow = pd.Series(np.arange(len(self.camp)), index=self.camp.campaign.values); first = self.index.rows_by_capture[self.index.start]
        ci = crow.reindex(self.S['campaign'][first]).values
        if np.isnan(ci.astype(np.float64)).any(): raise ValueError('a support capture has no campaign profile')
        ci = ci.astype(np.int64); self.cap_campaign = self.camp.campaign.values[ci]; self.cap_provider = self.S['provider'][first]
        self.cap_comp = self.camp.overlap_component.values[ci]; self.cap_comp_r = self.camp.overlap_component_robust.values[ci]; self.cap_size = self.camp.overlap_component_size.values[ci]

    def _terms(self, v, k=12):
        s = self.Tm @ F_norm(v[None])[0]; o = np.argsort(-s)[:k]; return [dict(term=self.terms[i], score=round(float(s[i]), 4)) for i in o]

    def _atom(self, m, weight=None):
        r = self.Aid.iloc[int(m)]
        return dict(atom=int(m), weight=None if weight is None else round(float(weight), 4), observation_id=r.observation_id, provider=r.provider, captured_at=r.captured_at, campaign=r.campaign_key,
                    camera_e=round(float(self.A['coords'][m, 0]), 1), camera_n=round(float(self.A['coords'][m, 1]), 1))

    def _atom_words(self, m):
        return dict(atom=int(m), terms=[dict(term=self.terms[t], score=round(float(s), 4)) for t, s in zip(self.A['top_terms'][m][:6], self.A['top_scores'][m][:6])],
                    band_terms={b: [self.terms[t] for t in self.A['band_top_terms'][m, i][:3]] for i, b in enumerate(('upper_left', 'upper_right', 'lower_left', 'lower_right'))})

    @torch.no_grad()
    def _law(self, v, xy, mode, provider=0):
        x = torch.from_numpy(np.atleast_2d(np.asarray(xy, np.float64))); return SF.predictive(self.models[v], x, torch.full((len(x),), int(provider), dtype=torch.long), mode).numpy()

    def _support(self, caps):
        """overlap.support_of over the query neighbourhood's captures (the function the export's node files used)."""
        caps = np.asarray(caps, np.int64); return OV.support_of(self.cap_campaign[caps], self.cap_provider[caps], self.cap_comp[caps], self.cap_comp_r[caps], self.cap_size[caps], self.main)

    def _flag(self, caps): return self._support(caps)['flag']

    def _node_meta(self, nd, i):
        return dict(e=round(float(nd['centres'][i, 0]), 1), n=round(float(nd['centres'][i, 1]), 1), flag=str(nd['flag_names'][nd['flag'][i]]), comparability=str(nd['comparability_names'][nd['comparability'][i]]),
                    bridge=str(nd['bridge_names'][nd['bridge'][i]]), prior_sensitive=bool(nd['prior_sensitive'][i]))

    def _rankable(self, nd):
        """Nodes that may enter a cross-place ranking: a reported (not withheld) decomposition in the main component; the rest counted."""
        comp_ok = np.isin(nd['comparability_names'][nd['comparability']], OV.COMPARABLE); ok = comp_ok & ~nd['withheld']
        return ok, dict(ranked=int(ok.sum()), withheld=int(nd['withheld'].sum()), other_component_not_comparable=int((~comp_ok & ~nd['withheld']).sum()),
                        weak_bridge_labelled=int((ok & (nd['bridge_names'][nd['bridge']] == 'weak')).sum()), prior_sensitive_labelled=int((ok & nd['prior_sensitive']).sum()))

    def place(self, e, n, radius_m=200.0, top=8):
        fp = self.fp
        if not (fp['e_min'] <= e <= fp['e_min'] + fp['width_m'] and fp['n_min'] <= n <= fp['n_min'] + fp['width_m']): return dict(status='unavailable', reason='outside the 15 km footprint')
        xy = np.array([[e, n]], np.float64); caps = self.index.ball(xy, float(radius_m))[0]; sup = self._support(caps); flag = sup['flag']; withheld = flag in OV.WITHHELD
        cnote = dict(main='every capture here belongs to the main overlap component', main_other_excluded=f"{sup['n_other_captures']} capture(s) of {sup['other_components']} other overlap component(s) are observed only, not decomposed (their split against the main component is set by the prior and the centring convention)",
                     other_component='component-specific decomposition: NOT comparable with places of the main overlap component (relative level set by the prior and the centring convention)',
                     mixed_other_components='captures of several non-main overlap components: the decomposition is withheld', none='no capture')[sup['comparability']]
        ans = dict(status='measured', query=dict(e=e, n=n, radius_m=float(radius_m)), flag=flag, separation='withheld' if withheld else 'reported',
                   comparability=dict(class_=sup['comparability'], component=sup['component'], main_component=self.main, bridge=sup['bridge'], decomposed_captures=int(sup['decompose'].sum()), other_component_captures=sup['n_other_captures'], note=cnote,
                                      bridge_note='the decomposed campaigns meet only through non-robust overlap: the split rests on few shared places and is prior-sensitive' if sup['bridge'] == 'weak' else None,
                                      identification='overlap is necessary support, not proof: the split is identified only under the model assumptions and comparable local distributions'),
                   provenance=dict(fitted='shared / predictive entries', measured='support, observed entries', inherited='words (separate)'))
        if not len(caps): ans['note'] = 'no fit photograph in this neighbourhood: nothing observed; the fields are not interpreted here'; return ans
        rows, w = self.index.capture_rows(caps); w = w / w.sum(); ids = self.Sid.iloc[rows]; days = ids.captured_at.astype(str).str.slice(0, 10)
        ans['support'] = dict(captures=int(len(caps)), views=int(len(rows)), campaigns=sorted(set(ids.campaign_key.tolist()))[:20], campaign_count=int(ids.campaign_key.nunique()), providers=sorted(set(ids.provider.tolist())),
                              dates=[str(days.min()), str(days.max())], note='camera positions are observation locations, not object coordinates; sampling follows roads and photographers')
        emp = np.zeros(len(self.A['atom_rows'])); np.add.at(emp, self.S['nearest_atom'][rows], w); oe = np.argsort(-emp)[:top]
        ans['observed'] = dict(note='the fit photographs here, each snapped to its nearest configuration (the observed-description fallback)', top_configurations=[dict(self._atom(m, emp[m]), member_photographs=ids.observation_id.values[self.S['nearest_atom'][rows] == m][:3].tolist()) for m in oe],
                               relation_profile_mean=[round(float(x), 4) for x in (np.asarray(self.S['y_rel'][rows], np.float32) * w[:, None]).sum(0)])
        if withheld:
            ans['shared'] = ans['predictive'] = dict(status='withheld', reason=f'{flag}: the shared / campaign split is not supported here (observed description and campaign residuals are kept)')
        else:
            cxy = self.index.xy[caps[sup['decompose']]]; cw = np.ones(len(cxy)) / len(cxy)
            shared = cw @ self._law('sc', cxy, 'shared'); anyp = cw @ self._law('sc', cxy, 'any'); free = cw @ self._law('sc_free', cxy, 'shared'); weak = cw @ self._law('sc_weak', cxy, 'shared')
            ed = lambda a, b: float(2 * a @ self.Dpp @ b - a @ self.Dpp @ a - b @ self.Dpp @ b); ew, eg = ed(shared, weak), ed(shared, self.overall)
            ans['separation_stability'] = dict(ed_shared_vs_weak_prior=round(ew, 5), ed_shared_vs_residual_free=round(ed(shared, free), 5), ed_observed_vs_shared=round(ed(emp, shared), 5), ed_shared_vs_overall=round(eg, 5),
                                               prior_sensitive=bool(ew > self.psf * max(eg, 1e-12)), rule=f'prior-sensitive when ED(shared, weak-prior shared) > {self.psf} x ED(shared, overall shared law) (the export rule)')
            os_ = np.argsort(-shared)[:top]; oa = np.argsort(-anyp)[:top]
            ans['shared'] = dict(note='the reference shared component (zero code: the capture-weighted central campaign; a convention, not a prediction)' + ('; rests on one campaign whose code is identified elsewhere' if flag == 'single_campaign' else '')
                                 + ('; component-specific (not comparable with the main component)' if sup['comparability'] == 'other_component' else '') + ('; prior-sensitive here' if ans['separation_stability']['prior_sensitive'] else ''),
                                 top_configurations=[self._atom(m, shared[m]) for m in os_])
            ans['predictive'] = dict(note='the law for a NEW campaign with unknown provider: probabilities averaged over every fitted campaign code', top_configurations=[self._atom(m, anyp[m]) for m in oa],
                                     by_provider={pv: [self._atom(m, None)['observation_id'] for m in np.argsort(-(cw @ self._law('sc', cxy, 'provider', p)))[:3]] for p, pv in enumerate(DA.PROVIDER_NAMES)})
        present = ids.campaign_key.value_counts().head(5).index.tolist()
        ans['campaign_residuals'] = [self.campaign(k, brief=True) for k in present]
        ans['words'] = dict(note=QUALIFIER, observed_mean_configuration=self._terms((np.asarray(self.S['y_img'][rows], np.float32) * w[:, None]).sum(0)),
                            shared=None if withheld else self._terms(shared @ np.asarray(self.A['y_img'], np.float32)))
        return ans

    def campaign(self, key, brief=False, top=6):
        if key not in self.key_of: return dict(status='unavailable', key=key, reason='not a fit campaign of this export (held-out or unknown campaigns have no fitted code)')
        r = self.camp.iloc[self.key_of[key]]
        bd, ad = float(r.shrinkage_proxy_best_direction), float(r.shrinkage_proxy_average_directions)
        ans = dict(status='measured', key=key, provider=r.provider, date_known=bool(r.date_known), captures=int(r.captures), rows=int(r.rows), capped_weight=round(float(r.capped_weight), 2), code_norm=round(float(r.code_norm), 4), own_code_norm=round(float(r.own_code_norm), 4),
                   shrinkage_proxy=dict(best_direction=round(bd, 3), average_directions=None if not np.isfinite(ad) else round(ad, 3), status=str(r.shrinkage_proxy_status), definition='local curvature proxy of the raw code at the fitted state (all fit rows through the centring; neighbourhood term excluded): not a measured fraction removed'),
                   uncertainty=dict(status=str(r.uncertainty_status)),
                   overlap=dict(component=int(r.overlap_component), component_robust=int(r.overlap_component_robust), component_campaigns=int(r.overlap_component_size), isolated=bool(r.overlap_isolated), in_main_component=bool(r.in_main_component)),
                   note='appearance code of a provider x capture-day campaign (a proxy unit); the code tilts the shared law; the most up-weighted configurations show what this campaign photographs more often than the central campaign'
                        + ('' if bool(r.in_main_component) else '; this campaign lies outside the main overlap component: its level against main-component campaigns is set by the prior and the centring convention'))
        if brief: return dict({k: ans[k] for k in ('key', 'provider', 'captures', 'code_norm')}, shrinkage_proxy_average_directions=ans['shrinkage_proxy']['average_directions'], in_main_component=bool(r.in_main_component),
                              uncertainty=ans['uncertainty']['status'], up=[self._atom(m)['observation_id'] for m in list(r.up_atoms)[:3]])
        ans['up_configurations'] = [dict(self._atom(m), words=self._atom_words(m)) for m in list(r.up_atoms)[:top]]; ans['down_configurations'] = [dict(self._atom(m), words=self._atom_words(m)) for m in list(r.down_atoms)[:top]]
        ans['own_part_up_configurations'] = [self._atom(m) for m in list(r.own_up_atoms)[:top]]; return ans

    def word(self, term, scale_m=200.0, top=8):
        if term not in self.term_index: return dict(status='unavailable', term=term, reason='not a term of the measured vocabulary (no invented or free-text terms are admitted)', vocabulary_terms=len(self.terms))
        t = self.term_index[term]; s_atoms = self.atom_img_n @ self.Tm[t]; o = np.argsort(-s_atoms)[:top]; nd = self.nodes.get(float(scale_m))
        if nd is None: return dict(status='unavailable', reason=f'no node file at {scale_m} m (export scales {sorted(self.nodes)})')
        def expect(prefix): return (np.take(s_atoms, nd[f'{prefix}_atoms']) * nd[f'{prefix}_weights']).sum(1) / np.maximum(nd[f'{prefix}_weights'].sum(1), 1e-12)
        sh = expect('shared'); ob = expect('observed'); ok, counts = self._rankable(nd); idx = np.flatnonzero(ok)[np.argsort(-sh[ok])[:top]]
        return dict(status='measured', term=term, qualifier=QUALIFIER, configurations=[dict(self._atom(m), term_score=round(float(s_atoms[m]), 4)) for m in o],
                    geography=dict(scale_m=scale_m, law='shared, ranked only over reported nodes of the main overlap component (other components are not comparable; withheld nodes excluded)', ranking=counts,
                                   top_places=[dict(self._node_meta(nd, i), shared_expected_score=round(float(sh[i]), 4), observed_expected_score=round(float(ob[i]), 4)) for i in idx],
                                   shared_vs_observed_spearman=float(pd.Series(sh[ok]).corr(pd.Series(ob[ok]), method='spearman')) if ok.sum() > 2 else None),
                    note='top-64 summaries per node (the exact law is recomputed per place by place()); a high score is similarity to the term vector, not a verified description')

    def photo(self, row=None, y_bands=None, y_img=None, scale_m=200.0, top=5):
        if row is not None:
            hit = np.flatnonzero(self.S['rows'] == row)
            if not len(hit): return dict(status='unavailable', reason='row not in the support index (only fit rows are indexed; held-out rows are passed as vectors)')
            y_bands, y_img = np.asarray(self.S['y_bands'][hit[0]], np.float32), np.asarray(self.S['y_img'][hit[0]], np.float32)
        if y_bands is None or y_img is None: return dict(status='unavailable', reason='a photograph needs its fixed-target configuration vectors (y_bands, y_img)')
        d_atoms = np.linalg.norm(np.asarray(self.A['y_bands'], np.float32) - np.asarray(y_bands, np.float32)[None], axis=1); oa = np.argsort(d_atoms)[:top]; nd = self.nodes.get(float(scale_m))
        mass = (np.isin(nd['shared_atoms'], oa) * nd['shared_weights']).sum(1); ok, counts = self._rankable(nd); idx = np.flatnonzero(ok)[np.argsort(-mass[ok])[:top]]
        return dict(status='measured', nearest_configurations=[dict(self._atom(m), distance=round(float(d_atoms[m]), 4)) for m in oa], ranking=counts,
                    where_the_shared_law_places_them=[dict(self._node_meta(nd, i), shared_mass=round(float(mass[i]), 4)) for i in idx],
                    words=dict(note=QUALIFIER, terms=self._terms(np.asarray(y_img, np.float32))))
