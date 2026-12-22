"""Connected query interface and export (recipe s.5): three entry points into ONE representation (the atoms are real observed
configurations; the field and the empirical neighbourhoods are distributions over them).

  place(e, n, radius_m | k)   support -> empirical neighbourhood configurations (photographs, providers, dates) -> the field's aggregate law
                              -> measured DINO.txt terms of both (whole image and per 2 x 2 band) -> unsupported variation
  word(term)                  a term of the measured vocabulary only -> its best-supported configurations and photographs -> the field's
                              geographic distribution of the term at a scale, with support, beside the empirical one
  photo(row | vector)         an observation's configuration -> nearest atoms and nearest observed configurations -> where the field
                              places those configurations -> measured terms
ROLES (review F5): when the export holds a neighbour field, it is the PRIMARY law of every route (place: its law at the point and its
aggregate over the neighbourhood's member captures, each leave-own-capture-out; word: the field-expected term score per neighbourhood; photo:
the field mass of the photograph's nearest observed configurations per neighbourhood). The atom field is reported beside it as a COMPARATOR
(a quantised global-vocabulary summary), never mixed into the primary answer. Relation profiles (relations.py) are reported per place for the
empirical and the primary law (class indices of the teacher's labels, verbatim; no class names are invented).
Language access is INHERITED DINO.txt alignment (cosine between measured term vectors and teacher-aligned configuration vectors); it is not
new conceptual learning and certifies no meaning. No invented names; a term outside the measured vocabulary returns 'unavailable'. Every
answer carries support, provenance and the variation it does not capture."""
import json
from pathlib import Path
import numpy as np, pandas as pd, torch, torch.nn.functional as F
from .common import MEASURED_VOCAB, FOOTPRINT, sha_file, sha_array, save_json, save_npz, save_torch, load_json, digest, code_hashes, now, publish_dir, owned
from .spatial import CaptureIndex, lattice_nodes
from .field import FieldModel

PROVENANCE = dict(   # review F5 (r3): every answer states what is fitted, what is measured and what is inherited
    fitted=['neighbour field: learned location-dependent weights over the actual nearest observed captures (trained here on fixed teacher targets)',
            'atom field (comparator): learned location -> mixture weights over 4,096 real fit configurations (trained here)'],
    measured=['teacher targets per photograph: 2 x 2 band configurations, image means, atom presence (frozen DINO.txt-aligned teacher; not trained here)',
              'relation profiles: summaries of the cached teacher relation labels (depth order / occlusion / touch) and part geometry (teacher estimates, not surveyed geometry; not trained here)',
              'empirical neighbourhoods: the photographs observed near a place, with providers, dates and support'],
    inherited=['words: cosine similarity between measured DINO.txt term vectors and teacher-aligned configuration vectors (inherited alignment; no concept is learned here; no name is invented)'],
    not_claimed='a jointly trained visual-spatial-conceptual representation; learned relations between photographs or places; conceptual learning')
QUALIFIER = ('inherited DINO.txt alignment: cosine of measured term vectors with teacher-aligned configuration vectors; not new conceptual learning; no landscape name is assigned; '
             'a measured term that reads like a place name or a non-English word is a similarity of vectors, not evidence about the place')


def build_export(T, pr, At, am, model_state, variant_spec, F, out_dir, log, top_terms=20, neighbour=None):
    """Write the export folder atomically: field state, atoms table (+ their targets and measured terms), the fit-row support index, text
    identities and the binding. Returns the published folder."""
    out_dir = Path(out_dir); tmp = out_dir.with_name(out_dir.name + '.tmp'); tmp.mkdir(parents=True, exist_ok=True)
    vocab = pd.read_parquet(MEASURED_VOCAB / 'vocabulary.parquet', columns=['term', 'term_id', 'n_frames']); Tm = F_norm(np.load(MEASURED_VOCAB / 'text_patch_matrix.npy').astype(np.float32)); meta = load_json(MEASURED_VOCAB / 'text_patch_matrix_meta.json')
    atoms = At['atoms']; fit = pr['fit']; Ai = T.img(atoms); Ab = T.bands(atoms); S = F_norm(Ai) @ Tm.T; top = np.argsort(-S, 1)[:, :top_terms]
    band_top = np.stack([np.argsort(-(F_norm(Ab[:, b * T.D:(b + 1) * T.D]) @ Tm.T), 1)[:, :5] for b in range(4)], 1)
    save_npz(tmp / 'atoms.npz', atom_rows=T.rows[atoms], atom_index=atoms, coords=T.coords[atoms], capture=T.capture[atoms], provider=T.provider[atoms], y_img=T.y_img[atoms], y_bands=T.y_bands[atoms],
             top_terms=top.astype(np.int32), top_scores=np.take_along_axis(S, top, 1).astype(np.float32), band_top_terms=band_top.astype(np.int32), Dpp_bands=At['Dpp_bands'])
    pd.DataFrame(dict(atom=np.arange(len(atoms)), row=T.rows[atoms], observation_id=T.observation_id[atoms], provider=T.provider_name[atoms], captured_at=T.captured_at[atoms])).to_parquet(tmp / 'atoms_identity.parquet', index=False)
    save_npz(tmp / 'support.npz', rows=T.rows[fit], coords=T.coords[fit], capture=T.capture[fit], provider=T.provider[fit], campaign=T.campaign[fit], nearest_atom=At['nearest_atom_fit'], y_img=T.y_img[fit], y_bands=T.y_bands[fit], y_rel=T.y_rel[fit])
    pd.DataFrame(dict(row=T.rows[fit], observation_id=T.observation_id[fit], provider=T.provider_name[fit], captured_at=T.captured_at[fit])).to_parquet(tmp / 'support_identity.parquet', index=False)
    save_torch(tmp / 'field.pt', dict(state=model_state, spec=variant_spec, field=F, M=int(len(atoms)), footprint=load_json(FOOTPRINT)))
    if neighbour is not None: save_torch(tmp / 'neighbour.pt', dict(neighbour, footprint=load_json(FOOTPRINT)))   # the neighbour field over the support index
    man = dict(protocol=pr['protocol'], disclosure=pr['disclosure'], atoms_binding=am['binding'], variant=variant_spec, text=dict(vocabulary=str(MEASURED_VOCAB / 'vocabulary.parquet'), vocabulary_sha256=sha_file(MEASURED_VOCAB / 'vocabulary.parquet'),
               matrix=str(MEASURED_VOCAB / 'text_patch_matrix.npy'), matrix_sha256=sha_file(MEASURED_VOCAB / 'text_patch_matrix.npy'), vocab_sha1=meta.get('vocab_sha1'), terms=int(len(vocab)), provenance=meta.get('provenance')),
               table=T.identity, code=code_hashes(), qualifier=QUALIFIER, provenance=PROVENANCE, files={p.name: sha_file(p) for p in sorted(tmp.iterdir()) if p.is_file()}, written=now(),
               claims='engineering artefact: the answers are measured summaries of the fixed teacher space and the fitted field; no landscape type, meaning or human validity is claimed')
    save_json(tmp / 'manifest.json', man); publish_dir(tmp, out_dir); log(f'export published: {out_dir}'); return out_dir


def F_norm(a): a = np.asarray(a, np.float32); return a / np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), 1e-12)


class FieldQuery:
    def __init__(self, export_dir, device='cpu'):
        self.dir = Path(export_dir); self.man = load_json(self.dir / 'manifest.json')
        for name, sha in self.man['files'].items():
            if sha_file(self.dir / name) != sha: raise ValueError(f'export file changed since publication: {name}')
        t = self.man['text']
        if sha_file(t['matrix']) != t['matrix_sha256'] or sha_file(t['vocabulary']) != t['vocabulary_sha256']: raise ValueError('measured vocabulary / text matrix changed since export')
        self.vocab = pd.read_parquet(t['vocabulary'], columns=['term', 'n_frames']); self.terms = self.vocab.term.tolist(); self.term_index = {s: i for i, s in enumerate(self.terms)}; self.Tm = F_norm(np.load(t['matrix']).astype(np.float32))
        self.A = dict(np.load(self.dir / 'atoms.npz')); self.Aid = pd.read_parquet(self.dir / 'atoms_identity.parquet'); self.S = dict(np.load(self.dir / 'support.npz')); self.Sid = pd.read_parquet(self.dir / 'support_identity.parquet')
        ck = torch.load(self.dir / 'field.pt', map_location='cpu', weights_only=False); f = ck['field']; self.fp = ck['footprint']
        self.model = FieldModel(ck['spec']['kind'], ck['M'], self.fp, f['cell_sizes_m'], f['features_per_level'], f['hidden'], None, tuple(f['fourier_scales_m'])); self.model.load_state_dict(ck['state']); self.model.eval()
        n = len(self.S['rows']); self.index = CaptureIndex(self.S['coords'], self.S['capture'], np.arange(n), self.S['campaign'], self.S['provider']); self.D = self.A['y_img'].shape[1]
        self.Dpp = torch.from_numpy(self.A['Dpp_bands']); self.atom_img_n = F_norm(self.A['y_img'])
        nn = self._nearest_atom_distance(np.arange(n)); self.nn_atom_p90 = float(np.quantile(nn, 0.9)); self.nb = None
        if (self.dir / 'neighbour.pt').exists():
            from .neighbours import NeighbourField
            nb = torch.load(self.dir / 'neighbour.pt', map_location='cpu', weights_only=False); N = nb['neighbour']; f2 = nb['field']
            self.nb = NeighbourField(self.fp, f2['cell_sizes_m'], f2['features_per_level'], self.S['y_bands'].shape[1], N['key_dim'], N['hidden'], N['scale_m']); self.nb.load_state_dict(nb['state']); self.nb.eval(); self.nb_K = int(N['K'])
        days = pd.Series(self.Sid.captured_at.values).str.slice(0, 10); self.day_ok = days.str.match(r'^\d{4}-\d{2}-\d{2}$').fillna(False).to_numpy(dtype=bool); self.days = days.to_numpy(dtype=object)

    def _nearest_atom_distance(self, rows):
        Y = torch.from_numpy(np.asarray(self.S['y_bands'][rows], np.float32)); A = torch.from_numpy(np.asarray(self.A['y_bands'], np.float32)); return np.concatenate([torch.cdist(Y[i:i + 8192], A).min(1).values.numpy() for i in range(0, len(Y), 8192)])

    def _terms(self, v, k=12):
        s = self.Tm @ F_norm(v[None])[0]; o = np.argsort(-s)[:k]; return [dict(term=self.terms[i], score=round(float(s[i]), 4)) for i in o]

    def _atom(self, m, weight=None):
        r = self.Aid.iloc[int(m)]; return dict(atom=int(m), weight=None if weight is None else round(float(weight), 4), observation_id=r.observation_id, provider=r.provider, captured_at=r.captured_at, camera_e=round(float(self.A['coords'][m, 0]), 1), camera_n=round(float(self.A['coords'][m, 1]), 1),
                                              terms=[dict(term=self.terms[t], score=round(float(s), 4)) for t, s in zip(self.A['top_terms'][m][:6], self.A['top_scores'][m][:6])], band_terms={b: [self.terms[t] for t in self.A['band_top_terms'][m, i][:3]] for i, b in enumerate(('upper_left', 'upper_right', 'lower_left', 'lower_right'))})

    @torch.no_grad()
    def _pi(self, xy): return self.model.pi(torch.from_numpy(np.atleast_2d(np.asarray(xy, np.float64)))).numpy()

    def place(self, e, n, radius_m=200.0, k=None, top=8):
        xy = np.array([[e, n]], np.float64); fp = self.fp
        if not (fp['e_min'] <= e <= fp['e_min'] + fp['width_m'] and fp['n_min'] <= n <= fp['n_min'] + fp['width_m']): return dict(status='unavailable', reason='outside the 15 km footprint')
        if k is not None: sets, rad = self.index.knn(xy, int(k)); scale = dict(k_nearest_captures=int(k), radius_reached_m=round(float(rad[0]), 1))
        else: sets = self.index.ball(xy, float(radius_m)); scale = dict(radius_m=float(radius_m))
        caps = sets[0]; dist0 = float(self.index.tree.query(xy, k=1)[0][0])
        ans = dict(status='supported' if len(caps) >= 2 else ('single_capture' if len(caps) == 1 else 'unsupported'), query=dict(e=e, n=n), scale=scale, nearest_capture_m=round(dist0, 1), qualifier=QUALIFIER, provenance=dict(fitted='neighbour_field / atom_field_comparator entries', measured='support, empirical, relation_profile entries', inherited='terms (mean_configuration_terms, band_terms)'))
        if not len(caps):
            pi = self._pi(xy)[0]; o = np.argsort(-pi)[:top]
            ans['primary_law'] = 'none (unsupported: no observation in this neighbourhood)'
            ans['atom_field_extrapolation'] = dict(note='EXTRAPOLATION: no observation in this neighbourhood; the atom field value is not supported by any capture here', top_configurations=[self._atom(m, pi[m]) for m in o]); return ans
        rows, w = self.index.capture_rows(caps); w = w / w.sum(); prov = self.S['provider'][rows]; ids = self.Sid.iloc[rows]
        dk = self.days[rows][self.day_ok[rows]]
        ans['support'] = dict(captures=int(len(caps)), views=int(len(rows)), providers=sorted(set(ids.provider.tolist())), campaigns=int(len(np.unique(self.S['campaign'][rows]))), dates=[str(min(dk)), str(max(dk))] if len(dk) else None, undated_views=int(len(rows) - len(dk)),
                              note='camera positions are observation locations, not object coordinates; sampling follows roads and photographers, not equal area')
        emp = np.zeros(len(self.A['atom_rows'])); np.add.at(emp, self.S['nearest_atom'][rows], w); oe = np.argsort(-emp)[:top]
        members_by_atom = {int(m): ids.observation_id.values[self.S['nearest_atom'][rows] == m][:3].tolist() for m in oe}
        ans['empirical'] = dict(top_configurations=[dict(self._atom(m, emp[m]), member_photographs=members_by_atom[int(m)]) for m in oe], mean_configuration_terms=self._terms((np.asarray(self.S['y_img'][rows], np.float32) * w[:, None]).sum(0)),
                                band_terms={b: [t['term'] for t in self._terms((np.asarray(self.S['y_bands'][rows][:, i * self.D:(i + 1) * self.D], np.float32) * w[:, None]).sum(0), 4)] for i, b in enumerate(('upper_left', 'upper_right', 'lower_left', 'lower_right'))})
        piN = (self._pi(self.S['coords'][rows]) * w[:, None]).sum(0); of = np.argsort(-piN)[:top]
        ed = float(2 * emp @ self.Dpp.numpy() @ piN - emp @ self.Dpp.numpy() @ emp - piN @ self.Dpp.numpy() @ piN)
        atom = dict(note='COMPARATOR: the atom field aggregate over the members\' camera positions (quantised to the global atom vocabulary)', top_configurations=[self._atom(m, piN[m]) for m in of],
                    mean_configuration_terms=self._terms(piN @ np.asarray(self.A['y_img'], np.float32)), energy_distance_to_empirical_in_atom_space=round(ed, 5))
        ans['empirical']['relation_profile'] = self._relation_profile(rows, w)
        if self.nb is not None:
            ans['primary_law'] = 'neighbour_field'; ans['neighbour_field'] = self._neighbour_law(e, n, top); ans['atom_field_comparator'] = atom
            cr, ca = self._capture_laws(); cpos = self._capture_pos(caps); acc = {}
            for c in cpos:
                for r_, a_ in zip(cr[c][cr[c] >= 0], ca[c][cr[c] >= 0]): acc[int(r_)] = acc.get(int(r_), 0.0) + float(a_) / len(cpos)
            ar = np.array(sorted(acc)); aw = np.array([acc[r_] for r_ in ar])
            ans['neighbour_field']['aggregate_over_members'] = dict(note='mean of the members\' neighbour laws, each leave-own-capture-out (the law the field gives at the members\' positions)', effective_observations=round(float(1 / (aw ** 2).sum()), 1),
                                                                   mean_configuration_terms=self._terms((np.asarray(self.S['y_img'][ar], np.float32) * aw[:, None]).sum(0)), relation_profile=self._relation_profile(ar, aw))
        else: ans['primary_law'] = 'atom_field'; ans['field'] = atom
        nn = self._nearest_atom_distance(rows)
        ans['unsupported_variation'] = dict(share_of_views_poorly_represented_by_any_atom=round(float((w * (nn > self.nn_atom_p90)).sum()), 4), empirical_mass_outside_top_configurations=round(float(1 - emp[oe].sum()), 4),
                                           field_mass_outside_top_configurations=round(float(1 - piN[of].sum()), 4), note='what the listed configurations and terms do not capture; poorly represented = farther from every atom than 90 % of fit views are')
        return ans

    def word(self, term, scale_m=200.0, top=8):
        if term not in self.term_index: return dict(status='unavailable', term=term, reason='not a term of the measured vocabulary (no invented or free-text terms are admitted)', vocabulary_terms=len(self.terms))
        t = self.term_index[term]; s_atoms = self.atom_img_n @ self.Tm[t]; o = np.argsort(-s_atoms)[:top]; s_rows = F_norm(self.S['y_img']) @ self.Tm[t]
        centres, members, rep = lattice_nodes(self.index, scale_m, self.fp); exp_field, emp_node, sup = [], [], []
        for c, mm in zip(centres, members):
            rows, w = self.index.capture_rows(mm); w = w / w.sum(); piN = (self._pi(self.S['coords'][rows]) * w[:, None]).sum(0); exp_field.append(float(piN @ s_atoms)); emp_node.append(float((s_rows[rows] * w).sum())); sup.append(len(mm))
        exp_field, emp_node, sup = map(np.asarray, (exp_field, emp_node, sup))
        def geo(vals, label):
            of_ = np.argsort(-vals)[:top]
            return dict(law=label, scale_m=scale_m, nodes=int(len(centres)), top_places=[dict(e=round(float(centres[i, 0]), 1), n=round(float(centres[i, 1]), 1), captures=int(sup[i]), field_expected_score=round(float(vals[i]), 4), empirical_mean_score=round(float(emp_node[i]), 4)) for i in of_],
                        field_vs_empirical_spearman=float(pd.Series(vals).corr(pd.Series(emp_node), method='spearman')) if len(centres) > 2 else None)
        atom_geo = geo(exp_field, 'atom_field (comparator)'); primary = atom_geo
        if self.nb is not None:
            cr, ca = self._capture_laws(); e_cap = np.where(cr >= 0, ca * s_rows[np.maximum(cr, 0)], 0.0).sum(1); nbv = np.array([float(e_cap[self._capture_pos(mm)].mean()) for mm in members]); primary = geo(nbv, 'neighbour_field (primary; members leave-own-capture-out)')
        return dict(status='measured', term=term, qualifier=QUALIFIER, provenance=dict(inherited='the term and its scores (DINO.txt cosine)', fitted='geography from the neighbour field (primary) and the atom field (comparator)', measured='empirical_mean_score per neighbourhood'), caption_frames=int(self.vocab.n_frames.iloc[t]), configurations=[dict(self._atom(m), term_score=round(float(s_atoms[m]), 4)) for m in o],
                    primary_law='neighbour_field' if self.nb is not None else 'atom_field', geography=primary, atom_field_comparator_geography=atom_geo if self.nb is not None else None,
                    term_score_distribution=dict(p10=float(np.quantile(s_rows, .1)), median=float(np.median(s_rows)), p90=float(np.quantile(s_rows, .9)), max=float(s_rows.max())),
                    note='scores are cosines in the inherited DINO.txt space; a high score is evidence of similarity to the term vector, not a verified description')

    def photo(self, row=None, y_bands=None, y_img=None, scale_m=200.0, top=5):
        if row is not None:
            hit = np.flatnonzero(self.S['rows'] == row)
            if not len(hit): return dict(status='unavailable', reason='row not in the support index (only fit rows are indexed; held-out rows are passed as vectors)')
            y_bands, y_img = np.asarray(self.S['y_bands'][hit[0]], np.float32), np.asarray(self.S['y_img'][hit[0]], np.float32); own = int(self.S['capture'][hit[0]])
        else: own = None
        if y_bands is None or y_img is None: return dict(status='unavailable', reason='a photograph needs its fixed-target configuration vectors (y_bands, y_img) as the teacher adapter writes them')
        d_atoms = np.linalg.norm(np.asarray(self.A['y_bands'], np.float32) - y_bands[None], axis=1); oa = np.argsort(d_atoms)[:top]
        Y = torch.from_numpy(np.asarray(self.S['y_bands'], np.float32)); d_rows = np.concatenate([torch.cdist(torch.from_numpy(y_bands[None]), Y[i:i + 16384])[0].numpy() for i in range(0, len(Y), 16384)])
        if own is not None: d_rows[self.S['capture'] == own] = np.inf
        orr = np.argsort(d_rows)[:top]; centres, members, _ = lattice_nodes(self.index, scale_m, self.fp); mass = []
        for mm in members:
            rows, w = self.index.capture_rows(mm); w = w / w.sum(); mass.append(float(((self._pi(self.S['coords'][rows]) * w[:, None]).sum(0)[oa]).sum()))
        mass = np.asarray(mass); om = np.argsort(-mass)[:top]; primary = None
        if self.nb is not None:
            near = np.argsort(d_rows)[:50]; cr, ca = self._capture_laws(); inn = np.isin(cr, near) & (cr >= 0); m_cap = np.where(inn, ca, 0.0).sum(1)
            nbm = np.array([float(m_cap[self._capture_pos(mm)].mean()) for mm in members]); on = np.argsort(-nbm)[:top]
            primary = dict(law='neighbour_field (primary)', note='per supported neighbourhood: the mean over member captures (leave-own-capture-out) of the field weight on the 50 observed configurations nearest to this photograph',
                           places=[dict(e=round(float(centres[i, 0]), 1), n=round(float(centres[i, 1]), 1), field_mass=round(float(nbm[i]), 4)) for i in on])
        return dict(status='measured', qualifier=QUALIFIER, provenance=dict(measured='nearest_configurations / nearest_observations (teacher-space distances)', fitted='where_the_*_field_places_* maps', inherited='terms (DINO.txt cosine)'), primary_law='neighbour_field' if self.nb is not None else 'atom_field', where_the_neighbour_field_places_similar_observations=primary,
                    nearest_configurations=[dict(self._atom(m), distance=round(float(d_atoms[m]), 4)) for m in oa],
                    nearest_observations=[dict(observation_id=self.Sid.observation_id.iloc[i], provider=self.Sid.provider.iloc[i], captured_at=self.Sid.captured_at.iloc[i], camera_e=round(float(self.S['coords'][i, 0]), 1), camera_n=round(float(self.S['coords'][i, 1]), 1), distance=round(float(d_rows[i]), 4)) for i in orr],
                    where_the_atom_field_places_these_configurations=[dict(e=round(float(centres[i, 0]), 1), n=round(float(centres[i, 1]), 1), field_mass=round(float(mass[i]), 4)) for i in om], terms=self._terms(y_img),
                    note='own capture excluded from the nearest observations; the field map is the mass of the nearest configurations in each supported neighbourhood')


    @torch.no_grad()
    def _neighbour_law_at(self, e, n):
        sets, rad = self.index.knn(np.array([[e, n]], np.float64), self.nb_K); rows, w = self.index.capture_rows(sets[0])
        xq = torch.tensor([[e, n]], dtype=torch.float64); xn = torch.from_numpy(self.S['coords'][rows])[None]; yn = torch.from_numpy(np.asarray(self.S['y_bands'][rows], np.float32))[None]
        a = self.nb.alpha(xq, xn, yn, torch.from_numpy(np.log(w).astype(np.float32))[None], torch.ones(1, len(rows), dtype=torch.bool))[0].numpy(); return rows, a, float(rad[0])

    def _neighbour_law(self, e, n, top=8):
        rows, a, rad = self._neighbour_law_at(e, n); o = np.argsort(-a)[:top]; ids = self.Sid.iloc[rows]
        return dict(note='the learned weighting of the actual nearest observed captures at this point (K = %d; radius reached %.0f m); every configuration is a real photograph' % (self.nb_K, rad),
                    top_observations=[dict(observation_id=ids.observation_id.iloc[i], provider=ids.provider.iloc[i], captured_at=ids.captured_at.iloc[i], weight=round(float(a[i]), 4), camera_e=round(float(self.S['coords'][rows[i], 0]), 1), camera_n=round(float(self.S['coords'][rows[i], 1]), 1),
                                           terms=[t['term'] for t in self._terms(np.asarray(self.S['y_img'][rows[i]], np.float32), 5)]) for i in o],
                    mean_configuration_terms=self._terms((np.asarray(self.S['y_img'][rows], np.float32) * a[:, None]).sum(0)), effective_observations=round(float(1 / (a ** 2).sum()), 1))

    def _capture_pos(self, caps):
        """Capture positions (index order) are what lattice_nodes / ball return; identity map kept explicit for readability."""
        return np.asarray(caps, np.int64)

    @torch.no_grad()
    def _capture_laws(self, batch=32):
        """Lazily: the neighbour law at every support capture's position, leave-own-capture-out (rows (C, R) support-row indices, -1 pad;
        weights (C, R)). Computed once per export instance."""
        if getattr(self, '_claws', None) is not None: return self._claws
        I = self.index; sets, _ = I.knn(I.xy, self.nb_K, I.capture_ids); R = max(int(I.count[a].sum()) for a in sets); C = I.n_captures
        rows = np.full((C, R), -1, np.int64); wts = np.zeros((C, R), np.float32)
        for c0 in range(0, C, batch):
            cs = np.arange(c0, min(C, c0 + batch)); rr = [I.capture_rows(sets[c]) for c in cs]; Rb = max(len(x[0]) for x in rr)
            xn = np.zeros((len(cs), Rb, 2)); yn = np.zeros((len(cs), Rb, self.S['y_bands'].shape[1]), np.float32); lp = np.full((len(cs), Rb), -np.inf, np.float32); va = np.zeros((len(cs), Rb), bool)
            for j, (r_, w_) in enumerate(rr): k = len(r_); xn[j, :k] = self.S['coords'][r_]; yn[j, :k] = self.S['y_bands'][r_]; lp[j, :k] = np.log(w_); va[j, :k] = True; rows[cs[j], :k] = r_
            a = self.nb.alpha(torch.from_numpy(I.xy[cs]), torch.from_numpy(xn), torch.from_numpy(yn), torch.from_numpy(lp), torch.from_numpy(va)).numpy(); wts[cs, :Rb] = np.where(va, a, 0.0)[:, :R]
        self._claws = (rows, wts); return self._claws

    def _relation_profile(self, rows, w):
        """Weighted mean relation profile (relations.py layout) of support rows; class indices verbatim from the teacher labels."""
        from .relations import TYPES
        if 'y_rel' not in self.S: return None
        v = (np.asarray(self.S['y_rel'][rows], np.float32) * (np.asarray(w, np.float32) / np.sum(w))[:, None]).sum(0); out = {}; col = 0
        for name, k in TYPES:
            out[name] = dict(class_shares=[round(float(x), 4) for x in v[col:col + k]], supported_pair_share=round(float(v[36 + [t[0] for t in TYPES].index(name)]), 4)); col += k
        out['vertical_arrangement_shares'] = dict(a_above_b=round(float(v[39]), 4), level=round(float(v[40]), 4), a_below_b=round(float(v[41]), 4)); return out
