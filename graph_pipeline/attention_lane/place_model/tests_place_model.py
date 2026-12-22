"""Engineering battery of the place model (contract §4 access rules, §8 tests). CPU only, synthetic tokens, no generation needed.
Run: CUDA_VISIBLE_DEVICES= python tests_place_model.py
"""
import json, sys, time, unittest
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, str(Path(__file__).parent))
import train as TR, evaluate as EV
from model import PlaceEncoder, losses, range_weights, N_CELLS


def synthetic_tensors(n=240, seed=0, planted='arrangement'):
    """Synthetic token tensors in the training layout. Content: each image draws 6 latent factors -> atoms. Arrangement:
    positions and depths drawn independently; 'arrangement' plants a rule (log depth = a + b * row) with a per-image slope."""
    rng = np.random.default_rng(seed); V = 400
    e = np.zeros((n, N_CELLS), bool); atom_ids = np.full((n, N_CELLS, 32), -1, np.int64); atom_act = np.zeros((n, N_CELLS, 32), np.float32); al_q = np.zeros((n, N_CELLS, 1024), np.int8); al_s = np.ones((n, N_CELLS), np.float32) / 127
    logd = np.full((n, N_CELLS), np.nan, np.float32); disp = np.zeros((n, N_CELLS), np.float32); vs = np.zeros((n, N_CELLS), np.float32); tier = np.full((n, N_CELLS), 3, np.int64); normal = np.full((n, N_CELLS), 4, np.int64); horizon = np.full((n, N_CELLS), 3, np.int64); parts = np.full((n, N_CELLS), -1, np.int64)
    B = rng.random((6, V)) < 0.05; slope = rng.uniform(-1.5, 1.5, n); truth = []
    for i in range(n):
        k = rng.integers(24, 65); cells = rng.choice(N_CELLS, k, replace=False); e[i, cells] = True; z = np.abs(rng.standard_normal(6))
        for c in cells:
            row = c // 8; zc = z.copy(); zc[row // 3] *= 3.0                      # content structured by image row (sky-like top, ground-like bottom): withheld positions are identifiable
            act = zc @ B * rng.random(V); ids = np.argsort(-act)[:32]; atom_ids[i, c] = ids; atom_act[i, c] = act[ids]
            al_q[i, c] = np.clip(np.round(rng.standard_normal(1024) * 30), -127, 127); row = c // 8
            ld = 2.5 + (slope[i] if planted == 'arrangement' else 0.0) * (row - 3.5) / 3.5 + rng.normal(0, 0.1)
            if rng.random() > 0.2: logd[i, c] = ld; vs[i, c] = 1.0; tier[i, c] = 0 if ld < np.log(45) else 1; normal[i, c] = rng.integers(0, 4)
            horizon[i, c] = 0 if row < 3 else (1 if row > 4 else 2); parts[i, c] = min(7, c // 8)
        truth.append(dict(slope=float(slope[i]), z=z))
    pos = np.stack([np.arange(N_CELLS) // 8, np.arange(N_CELLS) % 8], 1).astype(np.float32) / 7.0
    T = dict(global_index=np.arange(n), e_cell=e, atom_ids_raw=atom_ids, atom_act=atom_act, al_q=al_q, al_s=al_s, cell_index=np.tile(np.arange(N_CELLS), (n, 1)), pos=np.tile(pos, (n, 1, 1)), logd=logd, disp=disp, valid_share=vs, tier=tier, normal=normal, horizon=horizon, part_labels=parts, camera=np.zeros((n, 8), np.float32))
    rw = range_weights(torch.from_numpy(logd)).numpy(); T['band_shares'] = ((rw * e[..., None]).sum(1) / np.maximum(e.sum(1), 1)[:, None]).astype(np.float32)
    O = len(TR.ORDERED); T.update(pair_a=np.tile(np.array([a for a, b in TR.ORDERED]), (n, 1)), pair_b=np.tile(np.array([b for a, b in TR.ORDERED]), (n, 1)), rel_depth=np.full((n, O), -1), rel_occl=np.full((n, O), -1), rel_touch=np.full((n, O), -1), pair_attention=np.full((n, O), np.nan, np.float32))
    return T, truth


class AccessRules(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0); self.T, _ = synthetic_tensors(32, 1); self.vocab = TR.VocabMap(self.T['atom_ids_raw'], self.T['e_cell']); self.model = PlaceEncoder(self.vocab.size - 1, d=32, n_layers=1).eval(); self.dev = torch.device('cpu')

    def _out(self, T, masks):
        b = TR.batch_tensors(T, np.arange(8), self.vocab, self.dev)
        with torch.no_grad(): return self.model(b, **masks)['cells'].numpy(), b

    def test_withheld_group_cannot_leak(self):
        """Changing a withheld feature on masked tokens changes nothing; changing it on visible tokens does."""
        e = torch.from_numpy(self.T['e_cell'][:8]); m = e.clone(); m[:, ::2] = False          # withhold on every other E cell
        for group, keys in (('m_content', ('atom_ids_raw', 'atom_act', 'al_q')), ('m_position', ('cell_index', 'pos')), ('m_geometry', ('logd', 'disp', 'valid_share', 'tier', 'normal', 'horizon'))):
            base, _ = self._out(self.T, {group: m}); T2 = {k: v.copy() for k, v in self.T.items()}
            for k in keys:                                                        # perturb the withheld features on the masked tokens only
                arr = T2[k][:8]; mm = m.numpy()
                if k == 'atom_ids_raw': arr[mm] = np.where(arr[mm] >= 0, (arr[mm] + 7) % 32768, -1)
                elif k in ('cell_index',): arr[mm] = (arr[mm] + 5) % N_CELLS
                elif k in ('tier', 'normal', 'horizon'): arr[mm] = (arr[mm] + 1) % (4 if k != 'normal' else 5)
                elif k == 'al_q': arr[mm] = -arr[mm]
                else: arr[mm] = np.nan_to_num(arr[mm]) + 1.0
            alt, _ = self._out(T2, {group: m}); self.assertLess(float(np.abs(alt - base).max()), 1e-5, group)
            vis, _ = self._out(T2, {group: torch.zeros_like(m)}); self.assertGreater(float(np.abs(vis - base).max()), 1e-4, group + ' visible')

    def test_token_order_invariance(self):
        b = TR.batch_tensors(self.T, np.arange(4), self.vocab, self.dev)
        with torch.no_grad(): base = self.model(b)['image'].numpy()
        perm = torch.from_numpy(np.random.default_rng(3).permutation(N_CELLS)); bp = {k: (v[:, perm] if torch.is_tensor(v) and v.dim() >= 2 and v.shape[1] == N_CELLS else v) for k, v in b.items()}
        with torch.no_grad(): alt = self.model(bp)['image'].numpy()
        self.assertLess(float(np.abs(alt - base).max()), 1e-4)

    def test_prior_mode_ignores_arrangement(self):
        """In prior mode a within-image permutation of positions and geometry cannot change the output."""
        b = TR.batch_tensors(self.T, np.arange(4), self.vocab, self.dev); b2 = TR.batch_tensors(self.T, np.arange(4), self.vocab, self.dev, scramble='within_image')
        with torch.no_grad(): a = self.model(b, prior=True)['image'].numpy(); c = self.model(b2, prior=True)['image'].numpy()
        self.assertLess(float(np.abs(a - c).max()), 1e-4)

    def test_relation_labels_never_inputs(self):
        b = TR.batch_tensors(self.T, np.arange(4), self.vocab, self.dev); b2 = dict(b); b2['rel_depth'] = torch.zeros_like(b['rel_depth']); b2['pair_attention'] = torch.ones_like(b['pair_attention'])
        with torch.no_grad(): a = self.model(b)['image'].numpy(); c = self.model(b2)['image'].numpy()
        self.assertLess(float(np.abs(a - c).max()), 1e-6)


class Planted(unittest.TestCase):
    """Planted synthetic: content fixes only the row band of a cell; each image has its own depth-vs-row slope. Identifiable:
    withheld depth from the visible scene (the slope), the slope itself from the latent, and the latent's dependence on which
    content sits where. Not identifiable by construction: exact cell positions beyond the band (so no position-accuracy claim)."""
    def _run(self, planted, seed=5, composition_only=False, n=960, epochs=20):
        torch.manual_seed(seed); T, truth = synthetic_tensors(n, seed, planted); groups = np.arange(n) // 4; folds = TR.make_folds(groups, 5, seed)
        tr = np.flatnonzero(folds != 0); va = np.flatnonzero(folds == 0); cfg = dict(TR.DEFAULT_CFG, epochs=epochs, patience=epochs, d=32, batch=32, seed=seed, composition_only=composition_only)
        model, vocab, rec = TR.train_fold(T, tr, va, cfg, torch.device('cpu'), log=lambda m: None); dev = torch.device('cpu')
        sens = EV.sensitivity(model, T, va, vocab, dev, groups[va], 'within_image'); ovt = EV.observed_vs_typical(model, T, va, vocab, dev)
        enc_tr = TR.encode(model, T, tr, vocab, dev)['image']; enc_va = TR.encode(model, T, va, vocab, dev)['image']
        from sklearn.linear_model import Ridge
        y = np.array([t['slope'] for t in truth]); m = Ridge(alpha=1.0).fit(enc_tr, y[tr]); p = m.predict(enc_va); r2 = 1 - ((p - y[va]) ** 2).sum() / ((y[va] - y[va].mean()) ** 2).sum()
        return sens, ovt, float(r2)

    def test_planted_arrangement_recovered_and_null_not(self):
        sens, ovt, r2 = self._run('arrangement')
        self.assertGreater(sens['median_ratio'], 0.3, sens)                                   # the latent depends on which content sits where
        self.assertGreater(r2, 0.15, r2)                                                      # the planted per-image slope is readable from the latent
        sens0, _, r20 = self._run('arrangement', composition_only=True)
        self.assertLess(sens0['median_ratio'], 1e-4, sens0); self.assertLess(r20, 0.1, r20)   # the composition-only control cannot see it
        _, _, r2n = self._run('null'); self.assertLess(r2n, 0.1, r2n)                         # no planted slope -> nothing to read

    def test_masked_geometry_beats_prior(self):
        _, ovt, _ = self._run('arrangement'); self.assertGreater(ovt['prior']['logd_mae'] - ovt['masked']['logd_mae'], 0.02, ovt)   # scene evidence beats the content-only prior on withheld depth (lower error)


if __name__ == '__main__':
    t0 = time.time(); res = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromModule(sys.modules[__name__]))
    rec = dict(complete=res.wasSuccessful(), tests=res.testsRun, failures=len(res.failures), errors=len(res.errors), failed=[str(t[0]) for t in res.failures + res.errors], seconds=time.time() - t0, written=time.strftime('%Y-%m-%dT%H:%M:%S'))
    import hashlib; rec['code'] = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(Path(__file__).parent.glob('*.py'))}
    Path('/home/jubooz/landscape_signatures/graph_pipeline/outputs_v2_vitl/attention_lane/place_model').mkdir(parents=True, exist_ok=True); Path('/home/jubooz/landscape_signatures/graph_pipeline/outputs_v2_vitl/attention_lane/place_model/battery.json').write_text(json.dumps(rec, indent=1)); print(json.dumps({k: rec[k] for k in ('complete', 'tests', 'failures', 'errors', 'failed')})); sys.exit(0 if res.wasSuccessful() else 1)
