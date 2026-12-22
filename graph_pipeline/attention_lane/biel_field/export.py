"""Export of a fitted Biel field and the three inference entry points into the same representation: a photograph (its teacher tensors
as the inspector's adapter writes them), an in-footprint location, and a supported linguistic query (a term of the measured
vocabulary with a sha-stamped DINO.txt vector). Each returns connected evidence; unsupported inputs return a structured
`unavailable` answer. A retrieval bank (validation-cohort codes from the evaluation stage) supplies "other supported observations";
its bounded size is reported with every answer. No answer names a landscape type."""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd, torch, torch.nn.functional as F
from .common import OUT, MEASURED_VOCAB, FOOTPRINT, save_json, load_json, sha_file, now, code_hashes
from . import frozen as FZ
from .model import BielField, FourierCoords
from .train import build_model


def export_stage(a, out, log):
    run = out / 'fits' / (a.run or a.variant); ck = torch.load(run / 'field_model.pt', map_location='cpu', weights_only=False); ex = out / 'export' / (a.run or a.variant); ex.mkdir(parents=True, exist_ok=True)
    vocab = pd.read_parquet(MEASURED_VOCAB / 'vocabulary.parquet', columns=['term', 'term_id']); meta = load_json(MEASURED_VOCAB / 'text_patch_matrix_meta.json')
    payload = dict(recipe=ck['recipe'], cfg=ck['cfg'], state=ck['state'], binding=ck['binding'], identity=ck['identity'], best_epoch=ck['best_epoch'], frozen=FZ.seal(), text=dict(vocabulary=str(MEASURED_VOCAB / 'vocabulary.parquet'), matrix=str(MEASURED_VOCAB / 'text_patch_matrix.npy'),
                   matrix_sha256=sha_file(MEASURED_VOCAB / 'text_patch_matrix.npy'), vocab_sha1=meta.get('vocab_sha1'), terms=int(len(vocab))), footprint=load_json(FOOTPRINT), code=code_hashes(), exported=now())
    torch.save(payload, ex / 'field_export.pt'); bank = out / 'evaluation' / (a.run or a.variant) / 'predictions_val.npz'
    api = dict(entry_points=dict(photo='Inference.photo(tensors) -> codes, location likelihood map, nearest supported observations, top measured terms', location='Inference.location(e, n) -> mixture components in scene coordinates, capture support within 250 m, decoded terms per component, nearest supported observations',
                                 text='Inference.text(term) -> the term vector (measured vocabulary only), supported observations ranked by the distilled scene read-out, their locations'),
               bank='validation-cohort codes from the evaluation stage' if bank.exists() else 'absent: run evaluate first; photo / text retrieval then returns unavailable', unsupported=['terms outside the measured vocabulary', 'locations outside the registered footprint', 'photographs the exterior-mask rule does not admit', 'relational phrases (no paired text)'],
               claims='none: the export is an engineering artefact; empirical and human validation not run', export=str(ex / 'field_export.pt'), export_sha256=sha_file(ex / 'field_export.pt'))
    save_json(ex / 'api.json', api); log(f'export written: {ex}'); return 0


def bind_bank_rows(bank_path, override_path, mapping_path, n_bank):
    """F54 recovered rows for a bank file: accepted only when `mapping.json` binds THIS bank file's sha256 to THIS recovered-rows file's sha256 and the
    lengths agree. Returns (rows, source description)."""
    if mapping_path is None: raise ValueError('bank_rows_override needs the recovery mapping.json that binds the bank file to the recovered rows')
    m = load_json(mapping_path); bsha = sha_file(bank_path); osha = sha_file(override_path); hit = None
    for key, ent in m.get('files', {}).items():
        if ent.get('original_sha256') == bsha and ent.get('recovered_rows_sha256') == osha: hit = key; break
    if hit is None: raise ValueError('bank_rows_override refused: mapping.json does not bind this bank file to this recovered-rows file')
    rows = np.load(override_path)
    if len(rows) != n_bank: raise ValueError('bank rows override length differs from the bank')
    return rows, f'override {hit}: recovered rows {osha[:12]} bound to bank {bsha[:12]} by {mapping_path} (F54)'


class Inference:
    def __init__(self, export_path, device='cpu', bank_path=None, frozen=None, bank_rows_override=None, bank_mapping=None):
        """`bank_rows_override`: a .npy of recovered row ids for a bank whose saved `rows` are wrong (F54), accepted only together with the recovery
        `mapping.json` that binds the bank file's sha256 to the recovered-rows file's sha256 (`bind_bank_rows`); the source is reported in every answer."""
        self.p = torch.load(export_path, map_location='cpu', weights_only=False); self.cfg = self.p['cfg']; self.device = torch.device(device)
        self.frozen = frozen or FZ.FrozenV3(device); self.t3 = self.frozen.t3; self.m3 = sys.modules['model3']
        self.model = BielField(self.cfg, self.frozen.grid ** 2, self.frozen.vocab.size - 1, self.frozen.d_scene, self.frozen.cfg['d']).to(self.device); self.model.load_state_dict(self.p['state']); self.model.eval()
        self.fp = self.p['footprint']; self.cx, self.cy, self.hw = self.fp['center'][0], self.fp['center'][1], self.fp['width_m'] / 2
        v = pd.read_parquet(self.p['text']['vocabulary'], columns=['term', 'term_id']); self.terms = v.term.tolist(); self.term_index = {t: i for i, t in enumerate(self.terms)}
        if sha_file(self.p['text']['matrix']) != self.p['text']['matrix_sha256']: raise ValueError('text matrix changed since export')
        self.Tm = torch.from_numpy(np.load(self.p['text']['matrix']).astype(np.float32)).to(self.device); self.Tm = F.normalize(self.Tm, dim=-1)
        self.bank = None
        if bank_path and Path(bank_path).exists():
            P = np.load(bank_path); rows = P['rows']; self.bank_rows_source = 'saved'
            if bank_rows_override is not None: rows, self.bank_rows_source = bind_bank_rows(bank_path, bank_rows_override, bank_mapping, len(P['rows']))
            self.bank = dict(z=torch.from_numpy(P['z'].astype(np.float32)).to(self.device), coords=P['coords'], rows=rows, capture=P['capture'], provider=P['provider'])
            self.bank['lang'] = F.normalize(self.model.lang_scene(self.bank['z']), dim=-1).detach()

    def _norm(self, e, n): return torch.tensor([[(e - self.cx) / self.hw, (n - self.cy) / self.hw]], dtype=torch.float32, device=self.device)
    def _denorm(self, x): return [float(x[0] * self.hw + self.cx), float(x[1] * self.hw + self.cy)]

    def _terms(self, vec, k=8):
        s = F.normalize(vec, dim=-1) @ self.Tm.t(); top = s.topk(k, dim=-1); return [[dict(term=self.terms[int(i)], cosine=float(c)) for c, i in zip(cs, ids)] for cs, ids in zip(top.values, top.indices)]

    def _neighbours(self, z, k=10):
        if self.bank is None: return dict(status='unavailable', reason='no retrieval bank exported (run the evaluate stage)')
        s = F.cosine_similarity(z[:, None, :], self.bank['z'][None], dim=-1)[0]; top = s.topk(min(k, len(s)))
        return dict(status='available', bank_rows=int(len(s)), bank_rows_source=self.bank_rows_source, items=[dict(row=int(self.bank['rows'][i]), cosine=float(c), easting_northing=self._denorm(self.bank['coords'][i]), capture=int(self.bank['capture'][i])) for c, i in zip(top.values, top.indices)])

    @torch.no_grad()
    def photo(self, T, grid=48):
        """T: the single-image tensor dict from the inspector's `teacher_adapter.one_tensors` (status measured)."""
        try: b = self.t3.TR.batch_tensors(T, np.array([0]), self.frozen.vocab, self.device)
        except Exception as exc: return dict(status='unavailable', reason=f'tensors not admitted: {exc!r}')
        fo = self.frozen.forward(b); o = self.model(fo, b); z = o['scene']
        g = torch.linspace(-1, 1, grid, device=self.device); X = torch.stack(torch.meshgrid(g, g, indexing='xy'), -1).reshape(-1, 2); lp = self.model.geo.log_prob(z.expand(len(X), -1), X) / self.model.d_z
        post = torch.softmax(lp * self.model.d_z, 0).reshape(grid, grid)
        return dict(status='available', scene_code=z[0].cpu().numpy().tolist(), location_likelihood=dict(grid=grid, log_density_per_dim=lp.reshape(grid, grid).cpu().numpy().tolist(), posterior_uniform_prior=post.cpu().numpy().tolist(),
                    footprint=self.fp, meaning='density of this configuration code at each location under the learned conditional; not a position estimate of the photograph'),
                    terms=self._terms(self.model.lang_scene(z))[0], neighbours=self._neighbours(z), qualification='codes from the frozen v3 outputs and the field adapter; terms are inherited DINO.txt alignment, not validated concepts')

    @torch.no_grad()
    def location(self, e, n, radius_m=250.0):
        x = self._norm(e, n)
        if not (abs(x[0, 0]) <= 1 and abs(x[0, 1]) <= 1): return dict(status='unavailable', reason='outside the registered 15 km footprint')
        logpi, mu, sigma = self.model.geo.params(x); comps = []
        for k in range(mu.shape[1]):
            comps.append(dict(weight=float(logpi[0, k].exp()), sigma_mean=float(sigma[0, k].mean()), terms=self._terms(self.model.lang_scene(mu[:, k]))[0], neighbours=self._neighbours(mu[:, k], 5)))
        support = None
        if self.bank is not None: d = np.linalg.norm((self.bank['coords'] - x[0].cpu().numpy()) * self.hw, axis=1); support = dict(bank_rows_within_radius=int((d <= radius_m).sum()), bank_captures_within_radius=int(len(np.unique(self.bank['capture'][d <= radius_m]))), radius_m=radius_m, note='support from the exported bank only, a bounded cohort; absence of bank rows is a missing observation, not a demonstrated absence')
        return dict(status='available', easting_northing=[e, n], components=sorted(comps, key=lambda c: -c['weight']), support=support, bank_rows_source=getattr(self, 'bank_rows_source', None), qualification='a distribution over configuration codes at a camera position; components are density components, not landscape types')

    @torch.no_grad()
    def text(self, term, k=20):
        i = self.term_index.get(term)
        if i is None: return dict(status='unavailable', reason='term not in the measured vocabulary (no prompts or invented terms)', vocabulary_terms=len(self.terms))
        if self.bank is None: return dict(status='unavailable', reason='no retrieval bank exported (run the evaluate stage)', term=term)
        s = self.bank['lang'] @ self.Tm[i]; top = s.topk(min(k, len(s)))
        return dict(status='available', term=term, vocab_sha1=self.p['text']['vocab_sha1'], bank_rows_source=self.bank_rows_source, items=[dict(row=int(self.bank['rows'][j]), cosine=float(c), easting_northing=self._denorm(self.bank['coords'][j])) for c, j in zip(top.values, top.indices)],
                    qualification='ranking by the distilled scene read-out against the inherited DINO.txt term vector over a bounded bank; a word identifies a set of compatible configurations, not one scene; not a validated concept')


# ============================================================================================================== 2026-10-16: read-out export
def export_readout(a, out, log):
    """Export the read-out heads of a readout run with the identities they are bound to (cache model, cache rows, protocol, registry); the
    inference below implements the SAME predictive law as `readout.evaluate_heads` (one shared sampling routine)."""
    import os
    from .common import sha_file as _sha
    from .train import deterministic
    from . import codes as CD, stages_20261016 as S16
    from .readout import runtime_identity
    deterministic(); run = out / 'readout' / a.out_name; lock = S16._lock(run); prot0 = load_json(run / 'protocol.json'); C = CD.Cache(out / 'cache' / prot0['cache']).load(); prot, idx, verified, pairs = S16.verify_run(run, C, a.campaign, 'cpu', log); heads = {}
    for name in verified: heads[name] = torch.load(run / 'heads' / name / 'head.pt', map_location='cpu', weights_only=False)
    sup = prot['code_support']
    if sup not in ('sphere', 'ambient') or any(h.get('support') != sup for h in heads.values()): raise SystemExit('EXPORT REFUSED: code support missing, invalid or inconsistent between the protocol and the heads')
    cm = prot['cache_model']
    if 'path' in cm:   # a preserved campaign model: the checkpoint file must still hash to the cache model identity
        fm = Path(cm['path']); fm_sha = _sha(fm)
        if fm_sha != cm['sha256']: raise SystemExit('EXPORT REFUSED: the field checkpoint differs from the cache model identity')
        field_model = dict(path=str(fm), sha256=fm_sha, binding=cm['binding'], verified_on_export=True)
    else: field_model = dict(cm, verified_on_export=False, reason='in-memory model (synthetic engineering): identity is its parameter hash')
    ex = out / 'export' / ('readout_' + a.out_name); ex.mkdir(parents=True, exist_ok=True)
    payload = dict(generation='biel_field_engineering_20261016_r3', readout=a.out_name, protocol=prot, heads=heads, code_support=sup, cache_content_sha256=prot['cache_content_sha256'], field_model=field_model, footprint=load_json(FOOTPRINT), frozen=FZ.seal(), code=code_hashes(), runtime=runtime_identity('cpu'), exported=now())
    tmp = ex / 'readout_export.pt.tmp'
    with open(tmp, 'wb') as f: torch.save(payload, f); f.flush(); os.fsync(f.fileno())
    os.replace(tmp, ex / 'readout_export.pt')
    api = dict(entry_points=dict(location='ReadoutInference.location(e, n, head) -> mixture components (weights, scale) and S decoded-law samples on request; outside the footprint: unavailable', sample='ReadoutInference.sample(e, n, S, seed, head) -> predictive codes, identical to the evaluation sampling for the same seed'),
               heads={n: dict(kind=h['spec']['kind'], K=h['spec']['K'], objective=h['spec']['objective'], best_epoch=h['best_epoch'], stopped_by=h['stopped_by'], binding=h['binding']) for n, h in heads.items()}, law=f"mixture in code space on the route's support ({prot['code_support']}: projected to the code sphere only when the route normalises), decoded by the frozen decoder of the cache model (the evaluation law)", code_support=prot['code_support'], cache_content_sha256=prot['cache_content_sha256'],
               claims='none: engineering artefact; no geographic field or human validity', export=str(ex / 'readout_export.pt'), export_sha256=_sha(ex / 'readout_export.pt'), model_exports_in_this_folder=1)
    save_json(ex / 'api.json', api); log(f'readout export written: {ex}'); lock.close(); return 0   # save_json is already tmp + os.replace


class ReadoutInference:
    """Location inference through an exported read-out: the same heads, the same sampling routine as the evaluation."""
    def __init__(self, readout_export, device='cpu'):
        from .readout import head_from_spec
        self.p = torch.load(readout_export, map_location='cpu', weights_only=False); self.device = torch.device(device); self.fp = self.p['footprint']; self.cx, self.cy, self.hw = self.fp['center'][0], self.fp['center'][1], self.fp['width_m'] / 2; self.heads = {}
        d_z = next(iter(self.p['heads'].values()))['state']['mu0'].shape[1]
        for n, h in self.p['heads'].items(): m = head_from_spec(h['spec'], d_z).to(self.device); m.load_state_dict(h['state']); m.eval(); self.heads[n] = m
        sup = self.p.get('code_support'); prot_sup = self.p.get('protocol', {}).get('code_support'); head_sups = {n: h.get('support') for n, h in self.p['heads'].items()}
        if sup not in ('sphere', 'ambient'): raise ValueError(f'export code support missing or invalid: {sup!r}')
        if prot_sup != sup or any(v != sup for v in head_sups.values()): raise ValueError(f'export code support {sup!r} conflicts with the protocol ({prot_sup!r}) or a head ({head_sups})')   # review R1 follow-up: one valid, consistent support throughout
        self.sphere = sup == 'sphere'; self.code_support = sup

    def _norm(self, e, n): return torch.tensor([[(e - self.cx) / self.hw, (n - self.cy) / self.hw]], dtype=torch.float32, device=self.device)

    @torch.no_grad()
    def location(self, e, n, head=None):
        x = self._norm(e, n)
        if not (abs(x[0, 0]) <= 1 and abs(x[0, 1]) <= 1): return dict(status='unavailable', reason='outside the registered 15 km footprint')
        head = head or next(iter(self.heads)); h = self.heads[head]; logpi, mu, sigma = h.params(x)
        return dict(status='available', head=head, easting_northing=[e, n], components=[dict(weight=float(logpi[0, k].exp()), sigma_mean=float(sigma[0, k].mean())) for k in range(mu.shape[1])], qualification='density components over configuration codes at a camera position; not landscape types; engineering artefact')

    @torch.no_grad()
    def sample(self, e, n, S=32, seed=0, head=None):
        from .readout import sample_mixture
        x = self._norm(e, n); head = head or next(iter(self.heads)); gen = torch.Generator().manual_seed(seed); return sample_mixture(self.heads[head], x, S, gen, self.sphere)
