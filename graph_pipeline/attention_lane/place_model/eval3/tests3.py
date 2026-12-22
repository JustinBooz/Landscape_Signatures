"""Engineering checks (i)-(x) of registration Addendum 12 for recipe v3. CPU, synthetic tokens on the 8 x 8 grid.
Run: CUDA_VISIBLE_DEVICES= python -m unittest eval3.tests3 (from place_model/)."""
import sys, tempfile, unittest, inspect
from pathlib import Path
import numpy as np, torch
HERE = Path(__file__).parent; sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE))
import model as M
M.set_grid(8)
from tests_place_model import synthetic_tensors
import train as TR
import data3 as D3
import train3 as T3
from model3 import PlaceEncoder3, losses3, PRESERVATION_TERMS, CONTENT_PATHWAY, ACQUISITION_CAMERA


def tensors(n=24, seed=3):
    T, _ = synthetic_tensors(n, seed); rng = np.random.default_rng(seed)
    T['part_raw_q'] = rng.integers(-127, 128, (n, 8, 1024)).astype(np.int8); T['part_raw_s'] = (rng.random((n, 8)) * 0.02 + 0.01).astype(np.float16)
    T['part_raw_ok'] = np.ones((n, 8), bool); T['camera'] = rng.random((n, 8)).astype(np.float32)
    T['rel_depth'] = rng.integers(-1, 3, T['rel_depth'].shape); T['pair_attention'] = rng.random(T['pair_attention'].shape).astype(np.float32)
    T['tier'] = np.where(np.isfinite(T['logd']), rng.integers(0, 3, T['tier'].shape), 3); return T


def setup(n=24, d=16):
    torch.manual_seed(0); T = tensors(n); vocab = TR.VocabMap(T['atom_ids_raw'], T['e_cell']); model = PlaceEncoder3(vocab.size - 1, d=d, d_content=d, n_layers=1, n_heads=2, d_dec=32)
    b = D3.to_device(D3.batch_numpy(T, np.arange(8), vocab), torch.device('cpu')); b['use_attention'] = True
    rng = np.random.default_rng(1); e = b['e_cell']; u = torch.from_numpy(rng.random(e.shape) < 0.3) & e
    third = torch.arange(8)[:, None] % 3; mc, mp, mg = u & (third == 0), u & (third == 1), u & (third == 2)   # every scheme present in one batch
    return T, vocab, model, b, mc, mp, mg


def grads(model, loss):
    model.zero_grad(set_to_none=True); loss.backward(retain_graph=True)
    return {n: (p.grad is not None and bool(p.grad.abs().sum() > 0)) for n, p in model.named_parameters()}


class GradientIsolation(unittest.TestCase):
    def test_content_pathway_only_preservation(self):
        """(i) every non-preservation term leaves the content pathway untouched; preservation terms touch no arrangement parameter."""
        T, vocab, model, b, mc, mp, mg = setup(); out = model(b, mc, mp, mg); L = losses3(model, out, b, mc, mp, mg, torch.Generator().manual_seed(0), 64, 64, 16)
        self.assertTrue(set(PRESERVATION_TERMS) <= set(L)); self.assertIn('scene_content_presence', L); self.assertIn('part_unaligned', L); self.assertIn('local_geometry_order', L)
        for name, v in L.items():
            g = grads(model, v); content = {n: x for n, x in g.items() if n.split('.')[0] in CONTENT_PATHWAY}
            if name in PRESERVATION_TERMS:
                self.assertTrue(any(content.values()), name); self.assertFalse(any(x for n, x in g.items() if n not in content), name)
            else: self.assertFalse(any(content.values()), name)

    def test_attention_head_reads_detached_parts(self):
        """(iii) the attention term trains only its own head."""
        T, vocab, model, b, mc, mp, mg = setup(); out = model(b, mc, mp, mg); L = losses3(model, out, b, mc, mp, mg, torch.Generator().manual_seed(0), 64, 64, 16)
        g = grads(model, L['attention']); self.assertTrue(any(x for n, x in g.items() if n.startswith('h_attention')))
        self.assertFalse(any(x for n, x in g.items() if not n.startswith('h_attention')))


class SceneDecoder(unittest.TestCase):
    def test_no_patch_shortcut(self):
        """(ii) the decoder takes the scene code and positions only; its terms are unchanged when patch latents change with the scene fixed."""
        self.assertEqual(list(inspect.signature(PlaceEncoder3.decode_scene).parameters), ['self', 'scene', 'cell_index', 'pos'])
        T, vocab, model, b, mc, mp, mg = setup(); model.eval(); out = model(b, mc, mp, mg)
        L1 = losses3(model, out, b, mc, mp, mg, torch.Generator().manual_seed(5), 64, 64, 16)
        L2 = losses3(model, dict(out, cells=torch.randn_like(out['cells'])), b, mc, mp, mg, torch.Generator().manual_seed(5), 64, 64, 16)
        L3 = losses3(model, dict(out, scene=torch.randn_like(out['scene'])), b, mc, mp, mg, torch.Generator().manual_seed(5), 64, 64, 16)
        for k in L1:
            if k.startswith('scene_'): self.assertEqual(float(L1[k]), float(L2[k]), k)
        self.assertNotEqual(float(L1['scene_content_aligned']), float(L3['scene_content_aligned']))

    def test_four_full_width_slots(self):
        """(vii) scene code = 4 x d with independent slot parameters."""
        T, vocab, model, b, mc, mp, mg = setup(d=16); out = model(b); self.assertEqual(tuple(out['scene'].shape), (8, 64)); self.assertEqual(tuple(out['slot_attention'].shape), (8, 4, M.N_CELLS))
        self.assertEqual(len({id(m.weight) for m in model.slot_k}), 4); self.assertEqual(len({id(m.weight) for m in model.slot_v}), 4)

    def test_reassignment_changes_scene(self):
        """(viii) content reassigned among a scene's own cells changes the scene code."""
        T, vocab, model, b, mc, mp, mg = setup(); model.eval(); s1 = model(b)['scene']
        bs = TR.batch_tensors(T, np.arange(8), vocab, torch.device('cpu'), scramble='content'); b2 = dict(b, atom_ids=bs['atom_ids'], atom_act=bs['atom_act'], aligned=bs['aligned'])
        self.assertGreater(float((model(b2)['scene'] - s1).abs().max()), 1e-4)


class AccessRules(unittest.TestCase):
    def test_withheld_groups_do_not_leak(self):
        """(iv) changing a withheld cell's content, position or geometry changes no representation."""
        T, vocab, model, b, mc, mp, mg = setup(); model.eval(); m = mc | mp | mg; base = model(b, m, m, m)
        b2 = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in b.items()}
        b2['aligned'][m] = torch.randn_like(b2['aligned'][m]); b2['atom_act'][m] = b2['atom_act'][m] * 3; b2['logd'][m] = b2['logd'][m] + 1.0; b2['tier'][m] = 0; b2['normal'][m] = 1
        b2['pos'][m] = torch.rand_like(b2['pos'][m]); b2['cell_index'][m] = 0
        new = model(b2, m, m, m)
        for k in ('cells', 'scene'): self.assertTrue(torch.allclose(base[k], new[k]), k)
        vis = (~m) & b['e_cell']; self.assertTrue(torch.allclose(base['content'][vis], new['content'][vis]))

    def test_acquisition_camera_columns_ignored(self):
        """(v) gravity-source, provider and field-of-view-variant columns have no effect; the physical columns do."""
        T, vocab, model, b, mc, mp, mg = setup(); model.eval(); base = model(b)['scene']
        cam = b['camera'].clone(); cam[:, list(ACQUISITION_CAMERA)] = torch.rand(8, 3) * 9; self.assertTrue(torch.allclose(base, model(dict(b, camera=cam))['scene']))
        cam = b['camera'].clone(); cam[:, 1] += 0.3; self.assertFalse(torch.allclose(base, model(dict(b, camera=cam))['scene']))


class Geometry(unittest.TestCase):
    def test_order_only_supervises_order_not_metres(self):
        """(vi) order-only cells: no metric term, an order term."""
        T, vocab, model, b, mc, mp, mg = setup(); out = model(b, mc, mp, mg); b2 = dict(b, tier=torch.where(torch.isfinite(b['logd']), torch.full_like(b['tier'], 2), b['tier']))
        L = losses3(model, out, b2, mc, mp, mg, torch.Generator().manual_seed(0), 64, 64, 16)
        self.assertNotIn('local_geometry_logd', L); self.assertNotIn('scene_geometry_logd', L); self.assertGreater(float(L['local_geometry_order']), 0.0); self.assertGreater(float(L['scene_geometry_order']), 0.0)


class Training(unittest.TestCase):
    def _fit(self, out, stop=None, workers=0):
        T = tensors(40, 7); cfg = dict(T3.CFG, d=16, d_content=16, layers=1, heads=2, d_dec=32, batch=8, epochs=2, patience=8, preserve_cells=64, local_content_cells=64, scene_queries=16)
        tr, va = np.arange(0, 32), np.arange(32, 40); log = lambda *a, **k: None
        return T3.fit3(T, tr, va, cfg, out, dict(kind='synthetic'), torch.device('cpu'), workers=workers, depth=3, checkpoint_seconds=10 ** 6, stop_after_batches=stop, log=log)

    def test_resume_equals_uninterrupted(self):
        """(ix) interrupted mid-epoch and resumed equals the uninterrupted fit on CPU."""
        with tempfile.TemporaryDirectory() as a, tempfile.TemporaryDirectory() as c:
            full = self._fit(a)
            self.assertIsNone(self._fit(c, stop=3)); self.assertIsNone(self._fit(c, stop=4)); res = self._fit(c)   # two interruptions: mid training epoch 0, then inside validation
            for k, v in full[0].state_dict().items(): self.assertTrue(torch.equal(v, res[0].state_dict()[k]), k)
            self.assertEqual([round(x['val']['total'], 10) for x in full[2]['curves']], [round(x['val']['total'], 10) for x in res[2]['curves']])

    def test_prefetching_loader_parity(self):
        """(x) the prefetching loader yields exactly the synchronous batches; dequantisation equals train.batch_tensors."""
        T = tensors(40, 9); vocab = TR.VocabMap(T['atom_ids_raw'], T['e_cell']); idx = [np.arange(s, s + 8) for s in range(0, 40, 8)]
        pf = D3.Prefetcher(T, vocab, workers=2, depth=2)
        try:
            for ii, bn in zip(idx, pf.batches(idx)):
                ref = D3.batch_numpy(T, ii, vocab)
                for k in ref: self.assertTrue(np.array_equal(ref[k], bn[k], equal_nan=ref[k].dtype.kind == 'f'), k)
                old = TR.batch_tensors(T, ii, vocab, torch.device('cpu')); new = D3.to_device(bn, torch.device('cpu'))
                self.assertTrue(torch.equal(old['aligned'], new['aligned'])); self.assertTrue(torch.equal(old['atom_ids'], new['atom_ids']))
        finally: pf.close()


if __name__ == '__main__':
    unittest.main()
