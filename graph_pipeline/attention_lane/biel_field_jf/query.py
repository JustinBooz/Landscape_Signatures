"""Export and query of the joint field (descriptive protocol): arm A's export builder and query interface reused for everything they
already certify (atoms with measured cells' inherited terms, support photographs, campaign profiles, provider codes, the overall shared law,
nodes at every export scale with flags, comparability, weak bridges, WITHHELD status and prior sensitivity: labels survive export and every
query), with the joint field (C) in the registered role and its residual-free (C_free) and weak-prior (C_weak) siblings in the sensitivity
roles. Added for the joint representation (jf_manifest.json binds every file of the export by digest; a query refuses an export without it):
  latents.npz      the atoms' latents e_m (the adapter of C applied to each atom photograph's retained cells), unit-free directions on a
                   sphere of fixed radius, and per node at every export scale the expected latent of the shared and unknown-provider laws
  query paths      photograph (its retained cells) -> latent -> nearest atoms by latent cosine AND by fixed band distance -> where the field
                   gives those atoms mass (support labels attached); latent direction -> atoms -> measured terms (inherited) and places;
                   place -> arm A's place report + the decoded summary (bands / image / relations decoded from the law's expected latent:
                   a summary of the law, labelled as such, never an observation)
Words remain inherited DINO.txt associations of measured cells; no landscape name is invented and no new concept is claimed."""
import json
from pathlib import Path
import numpy as np, torch
from .common import SC_OUT, sha_file, save_json, save_npz, load_json, now, code_hashes, digest
from . import stages as ST, adapter as AD, jfield as JF
from biel_field_sc import query as SCQY, stages as SCST, scfield as SF, overlap as OV
from biel_field_ms_r3.spatial import CaptureIndex

ROLE_OF = dict(sc='C', sc_free='C_free', sc_weak='C_weak')


def export_stage(cfg, rsha, protocol, out, log, name, device='cpu'):
    """Export the joint field of `protocol` (descriptive_campaign) with its two sensitivity siblings, then the joint-field additions."""
    from .common import owned
    with owned(Path(out) / 'export', f'{name}.lock'):
        S0 = ST.base_setup(cfg, rsha, protocol, out, log); T = ST.attach_cells(cfg, S0['T']); fits = {}
        for role, arm in ROLE_OF.items():
            m, st, S = ST.load_fit(cfg, rsha, protocol, arm, out, log, T=T, atoms=(S0['A'], S0['am']), device=device); fits[role] = (m, st, S)
        ov, ovj = SCST.load_overlap(SC_OUT, protocol); dest = Path(out) / 'export' / name
        write_export(cfg, T, S0, fits, ov, dest, ST.run_dir(out, protocol) / 'fits' / 'C' / 'residuals.npz', log, device)
        log(f'export {name}: written')
    return 0


def write_export(cfg, T, S0, fits, ov, dest, residuals, log, device='cpu'):
    """Arm A's export of the three role fits, then the joint-field latents and jf_manifest.json (every file bound by digest)."""
    SCQY.build_export(cfg, T, S0['pr'], S0['A'], S0['am'], fits, dest, log, device, ov, residuals)
    add_latents(cfg, fits, S0, T, dest, log, device, ov)
    man = load_json(dest / 'manifest.json'); files = {p.name: sha_file(p) for p in sorted(dest.iterdir()) if p.is_file() and p.name not in ('jf_manifest.json', 'examples.json')}
    save_json(dest / 'jf_manifest.json', dict(protocol=S0['pr']['protocol'], arms=ROLE_OF, files=files, sc_manifest_sha256=sha_file(dest / 'manifest.json'), bounded=bool(man.get('bounded')) or any(bool(st.get('bounded')) for m, st, S in fits.values()),
                                              latent=dict(definition='the adapter of C on an atom photograph\'s retained cells; norm fixed at sqrt(d_lat) (structural)', d_lat=cfg['adapter']['d_lat'], adapter_cfg=cfg['adapter']),
                                              roles=dict(C='registered joint field', C_free='residual-free sensitivity (W0 -> infinity)', C_weak='8 x weaker prior sensitivity'),
                                              decoded='decoded summaries are functions of a law\'s expected latent: summaries, never observations', words=SCQY.QUALIFIER, code=code_hashes(), written=now()))
    log(f'export: joint-field manifest written ({len(files)} files)'); return dest


@torch.no_grad()
def add_latents(cfg, fits, S0, T, dest, log, device, ov):
    m = fits['sc'][0].to(device).eval(); E = m.E.detach().cpu().numpy(); I = CaptureIndex(T.coords, T.capture, S0['fit'], T.campaign, T.provider); xy = I.xy
    Ls = SCQY._capture_laws(m, xy, 'shared', device); La = SCQY._capture_laws(m, xy, 'any', device); out = dict(atom_E=E.astype(np.float32))
    fr = cfg['overlap']['flag_radius_m']
    for r in cfg['export']['scales_m']:
        centres, members, tab = OV.node_flags(T, S0['fit'], ov, r, S0['fp'], fr, min_captures=1); es, ea = np.zeros((len(centres), E.shape[1]), np.float32), np.zeros((len(centres), E.shape[1]), np.float32)
        for i, mm in enumerate(members):
            if len(mm): es[i] = Ls[mm].mean(0) @ E; ea[i] = La[mm].mean(0) @ E
        out[f'node_shared_latent_r{r:g}'] = es; out[f'node_any_latent_r{r:g}'] = ea
    save_npz(dest / 'latents.npz', **out); log('export: latents written')


class JFQuery(SCQY.SCQuery):
    """Arm A's query interface over a joint-field export: every stored field is rebuilt as the factorised field it was, with the adapter and
    decoders of its joint fit; arm A's place / word / photo / campaign routes and their labels apply unchanged, plus the latent routes."""
    def __init__(self, export_dir, device='cpu'):
        d = Path(export_dir); jm = load_json(d / 'jf_manifest.json')
        for name, sha in jm['files'].items():
            if sha_file(d / name) != sha: raise ValueError(f'export file changed since publication: {name}')
        if sha_file(d / 'manifest.json') != jm['sc_manifest_sha256']: raise ValueError('export manifest changed since publication')
        orig = SF.SharedCampaignField; acfg = jm['latent']['adapter_cfg']; d_lat = int(jm['latent']['d_lat'])
        def factory(*args, **kw):
            m = JF.FactorisedField(*args, d_lat=d_lat); am = AD.AdapterModel(acfg); m.adapter = am.enc; m.decoders = am.dec; return m
        try:
            SF.SharedCampaignField = factory; super().__init__(d, device)
        finally: SF.SharedCampaignField = orig
        self.jm = jm; self.L = dict(np.load(d / 'latents.npz')); self.Ehat = self.L['atom_E'] / np.linalg.norm(self.L['atom_E'], axis=1, keepdims=True)
        self.labels = dict(decoded=jm['decoded'], words=SCQY.QUALIFIER, latent=jm['latent']['definition'])

    @torch.no_grad()
    def photo_latent(self, u, pos, ok, rel, k=16, scale=200.0, places=5):
        """A photograph given by its retained cells (unit vectors (Q, D), positions (Q, 2), validity (Q,), relation profile) -> its latent ->
        the k nearest atoms by latent cosine and by fixed band distance -> the export nodes (scale `scale`) where the registered field's shared
        law gives those atoms the most mass, ranked by arm A's rule (reported main-component nodes only; withheld and other-component nodes
        counted, never ranked), each with arm A's support labels."""
        from .synthetic import targets
        m = self.models['sc']; t = lambda x, dt=torch.float32: torch.as_tensor(np.asarray(x)[None], dtype=dt)
        e = m.adapter(t(u), t(pos), t(ok, torch.bool), t(rel))[0].numpy(); eh = e / np.linalg.norm(e); near_lat = np.argsort(-(self.Ehat @ eh))[:k]
        bands, _ = targets(np.asarray(u, np.float32)[None] * np.asarray(ok, np.float32)[None, :, None], np.asarray(pos, np.float32)[None]); near_band = np.argsort(np.linalg.norm(self.A['y_bands'].astype(np.float32) - bands[0], axis=1))[:k]
        nd = self.nodes[float(scale)]; mass = np.zeros(len(nd['centres']))
        for j in range(len(mass)):
            idx, w = nd['shared_atoms'][j], nd['shared_weights'][j]; mass[j] = float(w[np.isin(idx, near_lat)].sum())
        okr, counts = self._rankable(nd); order = [int(j) for j in np.flatnonzero(okr)[np.argsort(-mass[okr])[:places]]]   # arm A's ranking rule: main-component, reported nodes only
        return dict(latent_norm=float(np.linalg.norm(e)), nearest_atoms_latent=[self._atom(int(a)) for a in near_lat], nearest_atoms_bands=[self._atom(int(a)) for a in near_band],
                    overlap_latent_vs_bands=int(len(set(near_lat.tolist()) & set(near_band.tolist()))), places=[self.place(float(nd['centres'][j, 0]), float(nd['centres'][j, 1]), float(scale)) for j in order],
                    place_mass=[float(mass[j]) for j in order], ranking=counts, labels=self.labels)

    def latent_direction(self, j, k=12):
        """Atoms ranked along latent direction j with their measured photographs and inherited terms."""
        order = np.argsort(-self.L['atom_E'][:, j])[:k]; return dict(direction=int(j), atoms=[dict(self._atom(int(a)), terms=self._terms(self.A['y_img'][a], 5)) for a in order], labels=self.labels)

    @torch.no_grad()
    def place_decoded(self, e, n, scale=200.0):
        """The nearest export node's expected latent (shared and unknown-provider laws) decoded to bands / image / relations, with the decoded
        image's inherited terms: a SUMMARY of the law (labelled), never an observation; arm A's place report attached."""
        nd = self.nodes[float(scale)]; j = int(np.argmin(np.linalg.norm(nd['centres'] - np.array([e, n]), axis=1))); dec = self.models['sc'].decoders; out = dict(node=j, report=self.place(float(nd['centres'][j, 0]), float(nd['centres'][j, 1]), float(scale)), labels=self.labels)
        for law in ('shared', 'any'):
            z = torch.as_tensor(self.L[f'node_{law}_latent_r{scale:g}'][j][None], dtype=torch.float32); img = dec.img(z)[0].numpy()
            out[law] = dict(latent_norm=float(np.linalg.norm(z.numpy())), decoded_image_terms=self._terms(img, 8), decoded_relations=[round(float(x), 4) for x in dec.rel(z)[0].numpy()])
        return out


def examples_stage(cfg, out, log, name):
    """Deterministic example queries (arm A's selection rules: best-supported, seeded, withheld and unsupported places; providers' largest,
    single-capture and undated campaigns; frequent, seeded bridge and non-vocabulary words; seeded photographs) plus the joint-field routes:
    two seeded latent directions, the decoded summary of the best-supported 200 m node and one seeded support photograph through its cells."""
    from biel_field_sc import data as DA
    from .common import resolve as rpath
    from . import cells as CE
    E = cfg['examples']; d = Path(out) / 'export' / name; q = JFQuery(d); g = np.random.default_rng(E['seed'])
    res = dict(export=name, jf_manifest_sha256=sha_file(d / 'jf_manifest.json'), written=None, places=[], campaigns=[], words=[], photos=[], latent_directions=[], decoded=[], photo_latent=[])
    nd = q.nodes[200.0]; sup = nd['captures']; ok = ~nd['withheld']; best = np.argsort(-np.where(ok, sup, -1))[:3]; pool = np.setdiff1d(np.flatnonzero(ok), best); rnd = g.choice(pool, min(3, len(pool)), replace=False)
    for i in list(best) + list(rnd): res['places'].append(q.place(float(nd['centres'][i, 0]), float(nd['centres'][i, 1]), 200.0))
    iso = np.flatnonzero(np.asarray(nd['flag_names'])[nd['flag']] == 'single_campaign_isolated')
    if len(iso): res['places'].append(q.place(float(nd['centres'][int(g.choice(iso)), 0]), float(nd['centres'][int(g.choice(iso)), 1]), 200.0))
    c = q.camp; keys = [c[c.provider == p].sort_values('captures', ascending=False).key.iloc[0] for p in DA.PROVIDER_NAMES if (c.provider == p).any()] + ['not_a_fit_campaign']
    for k in keys: res['campaigns'].append(q.campaign(k))
    for wd in q.vocab.sort_values('n_frames', ascending=False).term.head(3).tolist() + ['not_a_measured_term']: res['words'].append(q.word(wd, 200.0))
    for r in g.choice(q.S['rows'], 2, replace=False): res['photos'].append(q.photo(row=int(r)))
    for j in g.choice(q.L['atom_E'].shape[1], 2, replace=False): res['latent_directions'].append(q.latent_direction(int(j)))
    res['decoded'].append(q.place_decoded(float(nd['centres'][best[0], 0]), float(nd['centres'][best[0], 1]), 200.0))
    T = ST.attach_cells(cfg, ST.table(cfg, SC_OUT, log)); store = CE.Store(T, rpath(cfg['cells']['store'])); r = int(g.choice(q.S['rows'])); i = int(np.searchsorted(T.rows, r))
    u, pos, okc, rel = ST.adapter_inputs(cfg, T, store, np.array([i]), 'cpu'); res['photo_latent'].append(q.photo_latent(u[0].numpy(), pos[0].numpy(), okc[0].numpy(), rel[0].numpy()))
    res['written'] = now(); save_json(d / 'examples.json', res); log(f"examples written ({len(res['places'])} places, {len(res['words'])} words, {len(res['photo_latent'])} photograph latents)"); return 0
