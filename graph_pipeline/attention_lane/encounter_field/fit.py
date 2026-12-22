"""Fitting with atomic checkpoints and exact resume, revision r4 (review r2 findings F2, F3 closed in r3; r3 residual F5a closed here with stages.py).

Fit-internal split (F2): the held-out validation slice is chosen by PROTECTED GROUP (the transitive closure of settings and duplicate components carried on
every item), never by setting; after the split the training and validation items are asserted disjoint in duplicate components and groups and the
forbidden captures (evaluation targets, held-out observations) are asserted absent. Represented preservation (F3): groups holding an outer evaluation
setting are never placed in the validation slice, so every represented evaluation setting is in the actual optimiser input; the property is recorded and
asserted against the final training list. The split is computed once per cohort (stages.split_stage), saved with item keys and digests, and every arm /
budget loads that same list. Persisted-split authentication (F5a): `verify_split` re-derives the membership digest from the stored key lists and
re-asserts every invariant (unique keys, disjoint lists, an exact partition of the admitted fit items, no shared component / group, forbidden captures
absent, represented settings in training) at EVERY use; a stored claim is never trusted. Checkpoints carry the digest of the training keys they
consumed and refuse a different list on resume; completed fits are reused only when their recorded optimiser membership equals the current list.
Checkpoints carry tensor digests; export parity compares pre-export predictions."""
import hashlib, time
import numpy as np, torch
from .common import save_torch, save_json, now, deterministic, save_npz, sha_file
from . import arms as A, model as MD, metrics as ME


class Sampler:
    def __init__(self, n, batch, seed): self.n, self.batch, self.seed = n, batch, seed; self.epoch, self.cursor = 0, 0; self._perm = None
    def perm(self):
        if self._perm is None: self._perm = np.random.default_rng(self.seed * 7919 + self.epoch).permutation(self.n)
        return self._perm
    def next(self):
        p = self.perm(); b = p[self.cursor:self.cursor + self.batch]; self.cursor += len(b)
        if self.cursor >= self.n: self.epoch += 1; self.cursor = 0; self._perm = None
        return b
    def state(self): return dict(epoch=self.epoch, cursor=self.cursor)
    def load(self, s): self.epoch, self.cursor, self._perm = int(s['epoch']), int(s['cursor']), None


def state_digest(sd): h = hashlib.sha256(); [h.update(k.encode()) or h.update(v.detach().cpu().contiguous().numpy().tobytes()) for k, v in sd.items()]; return h.hexdigest()


def split_fit_items(items, val_fraction, seed, forbidden=(), preserve_settings=()):
    """Group-wise fit-internal split. items carry group, setting, context_component, target_component. Groups containing a setting in preserve_settings
    (the outer represented evaluation settings) stay in training. Asserts: no forbidden capture anywhere; training and validation share no duplicate
    component and no group; every preserved setting is in training. Returns (train, val, record)."""
    forbidden = set(forbidden); bad = [it['pair_id'] for it in items if it['context'] in forbidden or it['target'] in forbidden]
    if bad: raise RuntimeError(f'fit items touch forbidden captures: {bad[:5]}')
    preserve = set(int(s) for s in preserve_settings); keep_groups = {int(it['group']) for it in items if int(it['setting']) in preserve}
    G = sorted({int(it['group']) for it in items}); g = np.random.default_rng(seed); cand = [x for x in G if x not in keep_groups]; vs = set(np.array(cand, dtype=np.int64)[g.random(len(cand)) < val_fraction].tolist()) if cand else set()
    tr = [it for it in items if int(it['group']) not in vs]; va = [it for it in items if int(it['group']) in vs]
    if not tr: tr, va = items, []
    comps = lambda L: {it['context_component'] for it in L} | {it['target_component'] for it in L}
    shared_c = comps(tr) & comps(va); shared_g = {int(it['group']) for it in tr} & {int(it['group']) for it in va}
    if shared_c or shared_g: raise RuntimeError(f'fit-internal split leaks: shared components {len(shared_c)}, shared groups {len(shared_g)}')
    missing = preserve - {int(it['setting']) for it in tr}
    if missing: raise RuntimeError(f'represented evaluation settings absent from the optimiser input after the split: {sorted(missing)[:10]}')
    rec = dict(rule='group-wise holdout; groups holding an outer evaluation setting stay in training', val_fraction=val_fraction, seed=seed, train_items=len(tr), val_items=len(va), train_groups=len({it['group'] for it in tr}), val_groups=len(vs),
               train_settings=len({it['setting'] for it in tr}), val_settings=len({it['setting'] for it in va}), preserved_settings=len(preserve), preserved_settings_in_train=bool(not missing), shared_components=0, shared_groups=0, train_keys=[it['item_key'] for it in tr], val_keys=[it['item_key'] for it in va])
    return tr, va, rec


def keys_digest(items): return hashlib.sha256('\n'.join(it['item_key'] for it in items).encode()).hexdigest()
def split_digest(train_keys, val_keys): return hashlib.sha256(('\n'.join(map(str, train_keys)) + '\n--\n' + '\n'.join(map(str, val_keys))).encode()).hexdigest()


def verify_split(s, items, forbidden=(), preserve_settings=()):
    """Authenticate a persisted split against the admitted fit items: unique keys, disjoint lists, exact partition, no shared duplicate component or
    group, forbidden captures absent, preserved settings in training, and the membership digest re-derived from the ACTUAL lists equal to the stored
    claim. Returns (train items, val items, canonical digest) or raises."""
    tk, vk = [str(k) for k in s['train_keys']], [str(k) for k in s['val_keys']]; by = {it['item_key']: it for it in items}
    if len(set(tk)) != len(tk) or len(set(vk)) != len(vk): raise RuntimeError('split refused: duplicate item keys in a list')
    both = set(tk) & set(vk)
    if both: raise RuntimeError(f'split refused: {len(both)} item keys in both training and validation')
    if set(tk) | set(vk) != set(by): raise RuntimeError(f'split refused: the lists are not a partition of the admitted fit items ({len(set(tk) | set(vk))} listed, {len(by)} admitted)')
    tr, va = [by[k] for k in tk], [by[k] for k in vk]; forbidden = set(forbidden); bad = [it['pair_id'] for it in tr + va if it['context'] in forbidden or it['target'] in forbidden]
    if bad: raise RuntimeError(f'split refused: items touch forbidden captures {bad[:5]}')
    comps = lambda L: {it['context_component'] for it in L} | {it['target_component'] for it in L}; shared_c = comps(tr) & comps(va); shared_g = {int(it['group']) for it in tr} & {int(it['group']) for it in va}
    if shared_c or shared_g: raise RuntimeError(f'split refused: training and validation share {len(shared_c)} duplicate components / {len(shared_g)} protected groups')
    missing = set(int(x) for x in preserve_settings) - {int(it['setting']) for it in tr}
    if missing: raise RuntimeError(f'split refused: represented evaluation settings absent from the training list {sorted(missing)[:10]}')
    d = split_digest(tk, vk)
    if s.get('split_sha256') != d: raise RuntimeError('split refused: the stored lists do not reproduce the recorded membership digest (changed after writing)')
    return tr, va, d


@torch.no_grad()
def validate(model, items, cache, per_view, seed, batch, device='cpu', max_items=None):
    model.eval(); its = items[:max_items] if max_items else items; vals = []
    for i in range(0, len(its), batch):
        b = A.collate(its[i:i + batch], cache, per_view, seed, device=device); pred = model(b['ctx'], b['qry']); vals.append(ME.score_pair(pred, b['obs'], b['scored'])['primary_band'].cpu().numpy())
    model.train(); return float(np.concatenate(vals).mean()) if vals else None


def load_checkpoint(path, device='cpu'):
    s = torch.load(path, map_location=device, weights_only=False)
    if state_digest(s['model']) != s['model_digest']: raise RuntimeError(f'checkpoint {path}: model tensors differ from their digest (corrupt): refused')
    return s


def train(cfg, arm, tr, va, cache, folder, log=print, device='cpu', stop_after_steps=None, split_sha256=None):
    """Train `arm` on the bound training items `tr` with the bound validation items `va` (both from stages.split_stage)."""
    fc = cfg['fit']; deterministic(fc['seed']); torch.set_num_threads(fc.get('threads', 4)); model = MD.build(cfg['model'], arm).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=fc['lr'], weight_decay=fc['weight_decay']); smp = Sampler(len(tr), fc['batch'], fc['seed'])
    tg = torch.Generator().manual_seed(fc['seed'] + 2); step = 0; hist = []; vhist = []; ck = folder / 'checkpoint.pt'
    if ck.exists():
        s = load_checkpoint(ck, device)
        if s.get('split_sha256') != split_sha256: raise RuntimeError('checkpoint belongs to another fit-internal split: refused')
        if s.get('train_item_keys_sha256') != keys_digest(tr): raise RuntimeError('checkpoint was trained on another training list (optimiser membership differs): refused')
        model.load_state_dict(s['model']); opt.load_state_dict(s['opt']); step = int(s['step']); smp.load(s['sampler']); tg.set_state(s['torch_rng']); hist, vhist = s['hist'], s['vhist']; torch.set_rng_state(s['global_torch_rng']); log(f'resumed at step {step}')
    if step >= fc['steps']: return _finish(folder, model, cfg, arm, step, hist, vhist, tr, va, cache, split_sha256)
    t0 = time.time(); model.train()
    while step < fc['steps']:
        idx = smp.next(); b = A.collate([tr[i] for i in idx], cache, fc['tokens_per_view'], fc['seed'], device=device); pred = model(b['ctx'], b['qry']); loss = MD.feature_loss(pred, b['obs'], b['scored'])
        if not torch.isfinite(loss): raise RuntimeError(f'{arm}: non-finite loss at step {step + 1} (fail closed)')
        opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), fc['clip']); opt.step(); step += 1; hist.append((step, float(loss.detach())))
        if step % fc['val_every'] == 0 or step == fc['steps']:
            v = validate(model, va, cache, fc['tokens_per_view'], fc['seed'] + 3, fc['batch'], device, fc.get('val_max_items')); vhist.append((step, v)); log(f'{arm} step {step} loss {float(loss):.4f} fit-val primary {v if v is None else round(v, 4)} ({time.time() - t0:.0f}s)')
        if step % fc['ckpt_every'] == 0 or step == fc['steps'] or (stop_after_steps is not None and step >= stop_after_steps):
            sd = model.state_dict(); save_torch(ck, dict(model=sd, model_digest=state_digest(sd), opt=opt.state_dict(), step=step, sampler=smp.state(), torch_rng=tg.get_state(), global_torch_rng=torch.get_rng_state(), hist=hist, vhist=vhist, arm=arm, budget=model.budget, split_sha256=split_sha256, train_item_keys_sha256=keys_digest(tr)))
        if stop_after_steps is not None and step >= stop_after_steps: log(f'stopped after {step} steps (interruption)'); return dict(stopped=True, step=step)
    return _finish(folder, model, cfg, arm, step, hist, vhist, tr, va, cache, split_sha256)


def _finish(folder, model, cfg, arm, step, hist, vhist, tr, va, cache, split_sha256):
    model.eval(); fc = cfg['fit']; fx = tr[:min(4, len(tr))]
    with torch.no_grad(): b = A.collate(fx, cache, fc['tokens_per_view'], fc['seed'] + 7); pre = model(b['ctx'], b['qry']).cpu().numpy()
    save_npz(folder / 'export_fixture.npz', pred=pre, item_keys=np.array([it['item_key'] for it in fx], dtype=str)); sd = model.state_dict()
    save_torch(folder / 'final.pt', dict(model=sd, model_digest=state_digest(sd), arm=arm, model_cfg=cfg['model'], step=step, split_sha256=split_sha256)); model.train()
    rec = dict(arm=arm, steps=step, parameters=model.parameter_counts(), train_items=len(tr), fit_val_items=len(va), train_settings=len({it['setting'] for it in tr}), fit_val_settings=len({it['setting'] for it in va}), train_item_keys_sha256=keys_digest(tr), val_item_keys_sha256=keys_digest(va), split_sha256=split_sha256,
               final_loss=hist[-1][1] if hist else None, first_loss=hist[0][1] if hist else None, fit_val_primary=vhist[-1][1] if vhist else None, loss_history=hist[-200:], fit_val_history=vhist, finished=now(), final_sha256=sha_file(folder / 'final.pt'), export_fixture_sha256=sha_file(folder / 'export_fixture.npz'))
    save_json(folder / 'fit_stats.json', rec); return rec


def load_final(folder, device='cpu'):
    s = torch.load(folder / 'final.pt', map_location=device, weights_only=False)
    if state_digest(s['model']) != s['model_digest']: raise RuntimeError(f'{folder}/final.pt: tensors differ from their digest (corrupt): refused')
    m = MD.build(s['model_cfg'], s['arm']).to(device); m.load_state_dict(s['model']); m.eval(); return m, s


def export_reload_parity(folder, items, cache, per_view, seed, device='cpu'):
    z = np.load(folder / 'export_fixture.npz'); keys = [str(k) for k in z['item_keys']]; fx = [it for k in keys for it in items if it['item_key'] == k]
    if len(fx) != len(keys): raise RuntimeError('export fixture items not found among the given items')
    m, _ = load_final(folder, device); b = A.collate(fx, cache, per_view, seed + 7, device=device)
    with torch.no_grad(): p = m(b['ctx'], b['qry']).cpu().numpy()
    return float(np.abs(p - z['pred']).max())
