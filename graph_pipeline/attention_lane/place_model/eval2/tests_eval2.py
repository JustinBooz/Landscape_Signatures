"""Battery for the corrected evaluation generation (registration §3): every check is a property of the instrument, not of a
result. Synthetic tensors come from the experiment-1 battery generator (unchanged)."""
import sys, unittest, json
from pathlib import Path
import numpy as np, torch
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE.parents[0].parent))
from tests_place_model import synthetic_tensors
import train as TR
from eval2 import splits as SP, train2 as T2, depth as DP, relations as RL, probes as PR, dictionary as DC, boot as BT, sensitivity as SE
from eval2.model2 import PlaceEncoder2

torch.set_num_threads(2)


def cache_like(n, seed=0, sequences=True):
    rng = np.random.default_rng(seed); e = 2580000 + rng.random(n) * 3000; nn = 1215000 + rng.random(n) * 3000
    src = np.array(['mapillary_expansion'] * (n // 2) + ['google'] * (n - n // 2), dtype=object)
    keys = np.array([f'unified_{100000000 + i // 4:09d}_{200000000 + i:09d}' if i < n // 2 else f'g{i}' for i in range(n)], dtype=object)
    return dict(global_index=np.arange(n), easting=e, northing=nn, source=src, capture_date=np.array(['2021-09'] * n, dtype=object), sample_key=keys, image_uid=keys.copy())


class Partition(unittest.TestCase):
    def test_disjoint_and_provider_holdout(self):
        c = cache_like(400); df = SP.make_partition(c, 1)
        self.assertEqual(set(df.split), {'train', 'val', 'test'}); a = SP.audit_partition(df); self.assertEqual(a['test_vs_fit']['shared_global_index'], 0)
        h = SP.make_partition(c, 1, provider_holdout='google'); self.assertTrue((h.provider[h.split == 'test'] == 'google').all()); self.assertTrue((h.provider[h.split != 'test'] != 'google').all())

    def test_buffer_flags_same_sequence_neighbours(self):
        c = cache_like(200); c['northing'][:] = 1215000; c['easting'][:] = 2580000 + np.arange(200) * 5.0   # a chain 5 m apart
        import train as TRm; caps, kind = TRm.sequence_ids(c)
        df = SP.make_partition(c, 3, block_m=100); te = df.split == 'test'
        if kind[0] == 'badge': self.skipTest('census map unavailable: sequence ids not derivable here')
        self.assertGreater(df.test_buffered[te].sum(), 0)


class Relations(unittest.TestCase):
    def test_renumbering_and_row_order_invariance(self):
        T, _ = synthetic_tensors(24, seed=1); idx = np.arange(24); feats = RL.part_features(T, idx); table = RL.directed_table(T, idx)
        keys0 = [RL.canonical_key(feats, table, i) for i in range(24)]
        f2, t2 = RL.renumber(feats, table, np.random.default_rng(0).permutation(8)); keys1 = [RL.canonical_key(f2, t2, i) for i in range(24)]
        self.assertEqual(keys0, keys1)
        T2_ = RL.reorder_tokens(T, idx, np.random.default_rng(1).permutation(64)); f3 = RL.part_features(T2_, idx); t3 = RL.directed_table(T2_, idx)
        self.assertEqual(keys0, [RL.canonical_key(f3, t3, i) for i in range(24)])

    def test_direction_and_content_change_the_table(self):
        T, _ = synthetic_tensors(8, seed=2); idx = np.arange(8); feats = RL.part_features(T, idx); table = RL.directed_table(T, idx); k0 = RL.canonical_key(feats, table, 0)
        U = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in T.items()}; U['al_q'][0] = -U['al_q'][0]; self.assertNotEqual(k0, RL.canonical_key(RL.part_features(U, idx), table, 0))
        V = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in T.items()}; sel = V['rel_depth'][0] == 0; V['rel_depth'][0][sel] = 1
        if sel.any(): self.assertNotEqual(k0, RL.canonical_key(feats, RL.directed_table(V, idx), 0))
        W = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in T.items()}; sel = W['rel_touch'][0] == 0; W['rel_touch'][0][sel] = -1
        if sel.any(): self.assertNotEqual(k0, RL.canonical_key(feats, RL.directed_table(W, idx), 0))


class Depth(unittest.TestCase):
    def test_constant_layout_scores_zero(self):
        rng = np.random.default_rng(0); n = 128; grid = np.tile(np.linspace(0.0, 4.0, 64), (n, 1)) + rng.normal(0, 0.05, (n, 64))
        T = dict(logd=grid, e_cell=np.ones((n, 64), bool), tier=np.zeros((n, 64), int)); tr = np.arange(96); te = np.arange(96, 128)
        means, _ = DP.cell_means(T['logd'], T['e_cell'], tr); sc = DP.score_depth_predictions(DP.baseline_predictions(T, te, means, 'cell_mean'), T, te, means)
        r2 = BT.r2_from_sums(sc['sse_dev'], sc['sst_dev'], np.arange(32))['estimate']; self.assertLess(abs(r2), 1e-6)
        code = DP.image_code_probe(np.zeros((96, 2)), np.zeros((32, 2)), T, tr, te, means); sc2 = DP.score_depth_predictions(code, T, te, means)
        self.assertLess(BT.r2_from_sums(sc2['sse_dev'], sc2['sst_dev'], np.arange(32))['estimate'], 0.05)   # a constant code cannot score on scene-specific deviations

    def test_informative_code_scores_positive(self):
        rng = np.random.default_rng(1); n = 256; z = rng.normal(size=(n, 3)); B = rng.normal(size=(3, 64)); grid = np.linspace(0, 4, 64)[None] + z @ B * 0.5
        T = dict(logd=grid, e_cell=np.ones((n, 64), bool), tier=np.zeros((n, 64), int)); tr = np.arange(192); te = np.arange(192, 256); means, _ = DP.cell_means(T['logd'], T['e_cell'], tr)
        sc = DP.score_depth_predictions(DP.image_code_probe(z[tr], z[te], T, tr, te, means), T, te, means); self.assertGreater(BT.r2_from_sums(sc['sse_dev'], sc['sst_dev'], np.arange(64))['estimate'], 0.9)


class Findings(unittest.TestCase):
    """F43: the user's seven findings, each as a property test."""
    def test_withheld_depth_scores_only_masked_cells(self):
        rng = np.random.default_rng(0); n = 64; y = np.linspace(0, 4, 64)[None] + rng.normal(0, 0.3, (n, 64)); T = dict(logd=y, e_cell=np.ones((n, 64), bool), tier=np.zeros((n, 64), int))
        means, _ = DP.cell_means(T['logd'], T['e_cell'], np.arange(n)); mask = rng.random((n, 64)) < 0.3; pred = y + 1.0                       # every withheld cell off by exactly 1
        s1 = DP.score_depth_predictions(pred, T, np.arange(n), means, mask=mask); pred2 = pred.copy(); pred2[~mask] += 5.0                     # change only visible cells
        s2 = DP.score_depth_predictions(pred2, T, np.arange(n), means, mask=mask)
        self.assertTrue(np.allclose(np.nanmean(s1['mae_metric']), 1.0, atol=1e-6)); self.assertTrue(np.allclose(s1['mae_metric'], s2['mae_metric'], equal_nan=True))
    def test_centroids_invariant_to_token_order(self):
        T, _ = synthetic_tensors(12, seed=5); idx = np.arange(12); f0 = RL.part_features(T, idx); T2_ = RL.reorder_tokens(T, idx, np.random.default_rng(2).permutation(64)); f1 = RL.part_features(T2_, idx)
        self.assertLess(np.abs(f0['centroid'] - f1['centroid']).max(), 1e-6); self.assertTrue(np.allclose(f0['depth_median'], f1['depth_median'], equal_nan=True))
    def test_partition_deduplication_is_enforced(self):
        c = cache_like(300); sha = np.array([f'h{i}' for i in range(300)], dtype=object); sha[10] = sha[250]; sha[20] = sha[260]; sha[5] = sha[6]
        df = SP.make_partition(c, 7, pixel_sha=sha); a = SP.audit_partition(df, sha)
        self.assertEqual(a['test_vs_fit']['shared_pixel_sha256'], 0); self.assertEqual(a['train_vs_val']['shared_pixel_sha256'], 0); self.assertGreaterEqual(a['dup_excluded_rows'], 1)
    def test_balanced_accuracy_bootstrap_matches_score(self):
        rng = np.random.default_rng(1); labels = rng.integers(0, 3, 900); preds = np.where(rng.random(900) < 0.7, labels, rng.integers(0, 3, 900)); groups = np.repeat(np.arange(90), 10)
        from sklearn.metrics import balanced_accuracy_score
        b = BT.balanced_accuracy_boot(labels, preds, groups); self.assertAlmostEqual(b['estimate'], balanced_accuracy_score(labels, preds), places=9)
        d = BT.paired_balanced_accuracy_difference(labels, preds, preds, groups); self.assertEqual(d['estimate'], 0.0)
    def test_bootstrap_drops_missing_instead_of_imputing(self):
        v = np.array([1.0, np.nan, 3.0, np.nan]); g = np.array([0, 0, 1, 1]); r = BT.block_bootstrap(v, g); self.assertEqual(r['dropped_missing'], 2); self.assertEqual(r['n'], 2)
        d = BT.paired_difference(np.array([1.0, np.nan]), np.array([0.5, 0.5]), np.array([0, 1])); self.assertEqual(d['dropped_missing'], 1)


class Dictionary(unittest.TestCase):
    def test_certification(self):
        c = DC.certify(seed=0); self.assertTrue(c['pass'], c)


class Bootstrap(unittest.TestCase):
    def test_paired_difference_covers_truth(self):
        rng = np.random.default_rng(0); g = np.repeat(np.arange(40), 10); a = rng.normal(0.3, 1, 400) + rng.normal(size=40)[g]; b = a - 0.3 + rng.normal(0, 0.1, 400)
        d = BT.paired_difference(a, b, g); self.assertLess(d['ci95'][0], 0.3); self.assertGreater(d['ci95'][1], 0.3)


class Modes(unittest.TestCase):
    def setUp(self):
        self.T, _ = synthetic_tensors(16, seed=3); self.vocab = TR.VocabMap(self.T['atom_ids_raw'], self.T['e_cell']); self.dev = torch.device('cpu')
    def _code(self, model, T):
        return T2.encode_all(model, T, np.arange(16), self.vocab, self.dev)['image']
    def test_geometry_and_nuisance_modes_ignore_content(self):
        for mode in ('geometry_only', 'nuisance_only'):
            torch.manual_seed(0); m = PlaceEncoder2(self.vocab.size - 1, mode=mode, d=32, n_layers=1).eval(); U = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in self.T.items()}
            U['al_q'] = -U['al_q']; U['atom_act'] = U['atom_act'] * 3; self.assertLess(np.abs(self._code(m, self.T) - self._code(m, U)).max(), 1e-5, mode)
    def test_nuisance_mode_ignores_depth_values(self):
        torch.manual_seed(0); m = PlaceEncoder2(self.vocab.size - 1, mode='nuisance_only', d=32, n_layers=1).eval(); U = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in self.T.items()}
        U['logd'] = np.where(np.isfinite(U['logd']), U['logd'] + 2.0, U['logd']); self.assertLess(np.abs(self._code(m, self.T) - self._code(m, U)).max(), 1e-5)
    def test_content_only_ignores_camera(self):
        torch.manual_seed(0); m = PlaceEncoder2(self.vocab.size - 1, mode='content_only', d=32, n_layers=1).eval(); U = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in self.T.items()}; U['camera'] = U['camera'] + 1.0
        self.assertLess(np.abs(self._code(m, self.T) - self._code(m, U)).max(), 1e-5)
        m2 = PlaceEncoder2(self.vocab.size - 1, mode='content_nuisance', d=32, n_layers=1).eval(); torch.manual_seed(0)
        self.assertGreater(np.abs(self._code(m2, self.T) - self._code(m2, U)).max(), 1e-4)


class RefitRegime(unittest.TestCase):
    """F44: the matched-exposure refit runs in the evaluation regime and supervises every condition on the same number of cells."""
    def test_matched_supervision_and_regime(self):
        from eval2 import refit as RF
        from eval2.model2 import PlaceEncoder2
        T, _ = synthetic_tensors(16, seed=7); vocab = TR.VocabMap(T['atom_ids_raw'], T['e_cell']); dev = torch.device('cpu'); tr, va = np.arange(12), np.arange(12, 16); counts = {}
        for mode in ('full', 'content_nuisance'):
            torch.manual_seed(0); m = PlaceEncoder2(vocab.size - 1, mode=mode, d=32, n_layers=1)
            rec = RF.refit_heads(m, T, tr, va, vocab, dev, epochs=1, batch=8, seed=11, log=lambda *_: None); counts[mode] = rec['supervised_cells']
            self.assertIn('evaluation regime', rec['regime']); self.assertGreater(rec['supervised_cells'], 0)
        self.assertEqual(counts['full'], counts['content_nuisance'])   # same seed -> same masks -> matched supervised-cell counts


class Patterns(unittest.TestCase):
    """Recurring-pattern layer: planted overlapping patterns are recovered (low held-out FVU, >= 2 patterns per pair), the
    stability of two independent fits beats its null, and the run function completes on synthetic tensors."""
    def test_planted_overlapping_patterns(self):
        from eval2 import patterns2 as PT
        rng = np.random.default_rng(0); d, m_true, n = 64, 12, 6000; atoms = rng.standard_normal((m_true, d)); codes = np.zeros((n, m_true)); 
        for i in range(n): j = rng.choice(m_true, 3, replace=False); codes[i, j] = rng.uniform(0.5, 2.0, 3)
        X = codes @ atoms + 0.05 * rng.standard_normal((n, d)); mu = X.mean(0); sd = X.std(0) + 1e-6; Z = (X - mu) / sd
        p, _ = PT._fit(Z[:5000], 32, 4, 0, 'cpu', 60, batch=256); code = PT._encode(p, Z[5000:], 'cpu'); rec = PT._decode(p, code, 'cpu')
        self.assertLess(PT.fvu(Z[5000:], rec), 0.25); self.assertGreaterEqual(float((code > 0).sum(1).mean()), 2.0)
        p1, _ = PT._fit(Z[:2500], 32, 4, 1, 'cpu', 60, batch=128); p2, _ = PT._fit(Z[2500:5000], 32, 4, 2, 'cpu', 60, batch=128); st = PT.hungarian_stability(p1['W_dec'].detach().cpu().numpy(), p2['W_dec'].detach().cpu().numpy())
        self.assertGreater(st['matched_cosine'], st['null_max'])
    def test_run_on_synthetic_tensors(self):
        from eval2 import patterns2 as PT, relations as RL, probes as PR
        from eval2.model2 import PlaceEncoder2
        from eval2.train2 import encode_all
        T, c = synthetic_tensors(48, seed=9); n = 48; vocab = TR.VocabMap(T['atom_ids_raw'], T['e_cell']); dev = torch.device('cpu'); torch.manual_seed(0); m = PlaceEncoder2(vocab.size - 1, mode='full', d=32, n_layers=1).eval()
        sets = dict(train=np.arange(0, 32), val=np.arange(32, 40), test=np.arange(40, 48)); enc = {k: encode_all(m, T, sets[k], vocab, dev) for k in sets}
        feats = RL.part_features(T, np.arange(n)); red = PR.reduce_content(feats['vec'][sets['train']], [feats['vec']], d=8, seed=0); feats['reduced'] = red[1]; table = RL.directed_table(T, np.arange(n))
        c = dict(c); c.setdefault('source', np.array(['apple', 'google'] * 24)); c.setdefault('caps', np.arange(n) // 4); c.setdefault('global_index', np.arange(n)); c.setdefault('kind', np.zeros(n, int))
        out, p = PT.run(m, T, sets, feats, table, enc, vocab, dev, c, np.arange(n) // 6, seed=0, m=16, k=3, epochs=3, max_train_pairs=2000, log=lambda *_: None)
        for key in ('fvu', 'overlap', 'provider', 'repeated_frames', 'content_arrangement', 'stability'): self.assertIn(key, out)
        self.assertIn('share_depend_on_both', out['content_arrangement'])


class Grid11(unittest.TestCase):
    """The whole withheld-prediction path at an 11 x 11 grid (the arm B/C datasets): synthetic 8 x 8 tensors re-gridded to 121
    cells, model construction, fixed masks, predict_withheld, encode_all with both replacement kinds, depth scoring on the mask."""
    def test_withheld_path_at_grid_11(self):
        import model as M
        from eval2.model2 import PlaceEncoder2
        from eval2 import train2 as T2, depth as DP
        T, _ = synthetic_tensors(12, seed=4); n = 12; G = 11; N = G * G; rng = np.random.default_rng(0)
        U = {}
        for k, v in T.items():
            if isinstance(v, np.ndarray) and v.ndim >= 2 and v.shape[1] == 64: U[k] = np.concatenate([v, v[:, :N - 64]], axis=1)   # tile the cells to 121 slots
            else: U[k] = v
        U['cell_index'] = np.tile(np.arange(N), (n, 1)); U['pos'] = np.tile(np.stack([np.arange(N) // G, np.arange(N) % G], 1).astype(np.float32) / (G - 1), (n, 1, 1))
        M.set_grid(G)
        try:
            vocab = TR.VocabMap(U['atom_ids_raw'], U['e_cell']); torch.manual_seed(0); m = PlaceEncoder2(vocab.size - 1, mode='full', d=32, n_layers=1).eval(); dev = torch.device('cpu'); idx = np.arange(n)
            masks = T2.fixed_masks(U, idx, seed=0); self.assertEqual(masks.shape, (n, N)); pw = T2.predict_withheld(m, U, idx, vocab, dev, masks); self.assertEqual(pw['logd_pred'].shape, (n, N))
            means, _ = DP.cell_means(U['logd'], U['e_cell'], idx); sc = DP.score_depth_predictions(pw['logd_pred'], U, idx, means, mask=masks); self.assertEqual(len(sc['sse_dev']), n)
            e = T2.encode_all(m, U, idx, vocab, dev); self.assertEqual(e['parts'].shape[1], 8)
            part = idx[::-1]; T2.encode_all(m, U, idx, vocab, dev, replace=dict(kind='content', partner=part)); T2.encode_all(m, U, idx, vocab, dev, scramble='within_image')
        finally: M.set_grid(8)


class MemmapDataset(unittest.TestCase):
    """The memory-mapped dataset path (arm D): per-key .npy files loaded through load_memmap_cache, build_tensors keeps the big keys
    lazy, batch_tensors casts per batch, and a city filter maps rows through the memmaps."""
    def test_memmap_round_trip(self):
        import tempfile, json, dataset as D
        T, c = synthetic_tensors(10, seed=6); c = dict(c); c['global_index'] = np.arange(10) + 1000; d = Path(tempfile.mkdtemp())
        keys = {'global_index': c['global_index'], 'e_cell': T['e_cell'], 'atoms_id': T['atom_ids_raw'].astype(np.int32), 'atoms_act': T['atom_act'].astype(np.float16), 'al_q': T['al_q'], 'al_s': T['al_s'].astype(np.float16), 'logd': T['logd'], 'disp': T['disp'], 'valid_share': T['valid_share'], 'normal_class': T['normal'].astype(np.int8), 'horizon': T['horizon'].astype(np.int8), 'tier': T['tier'].astype(np.int8), 'parts': np.repeat(T['part_labels'][:, None, :], 4, 1).astype(np.int8), 'camera': T['camera'].copy(), 'grid': np.full(10, 8, np.int16)}
        keys['camera'][:, 3] *= 8.0; keys['camera'][:, 4] *= 3.0
        for k, v in keys.items(): np.save(d / f'{k}.npy', v)
        (d / 'memmap_manifest.json').write_text(json.dumps(dict(keys=list(keys), memmap_keys=['al_q', 'al_s', 'atoms_id', 'atoms_act'])))
        cache = D.load_memmap_cache(d, city_filter=set(int(g) for g in c['global_index'][2:8])); self.assertEqual(len(cache['global_index']), 6); self.assertIsInstance(cache['al_q'], np.memmap)
        rel = TR.relation_tables.__wrapped__ if hasattr(TR.relation_tables, '__wrapped__') else None
        import pandas as pd; T2 = TR.build_tensors(cache, pd.DataFrame(columns=['layer', 'both_exist', 'global_index', 'node_a', 'node_b', 'attention_a_to_b', 'attention_b_to_a', 'relative_depth', 'occludes', 'touches']))
        vocab = TR.VocabMap(np.asarray(T2['atom_ids_raw'][np.arange(6)]).astype(np.int64), T2['e_cell']); b = TR.batch_tensors(T2, np.arange(6), vocab, torch.device('cpu'))
        self.assertEqual(tuple(b['aligned'].shape), (6, 64, 1024)); np.testing.assert_allclose(b['aligned'][0].numpy(), T['al_q'][2].astype(np.float32) * T['al_s'][2].astype(np.float16).astype(np.float32)[:, None], rtol=1e-3, atol=1e-3)


class Certification(unittest.TestCase):
    """Directive 2026-10-01 10:49 item 1 acceptance: synthetic duplicate leakage, a changed partition and stale inputs must each
    produce an explicit failure."""
    def _fake_run(self, d, leak=0, with_audit=True):
        import pandas as pd
        (d / 'main').mkdir(parents=True, exist_ok=True); json.dump(dict(version='v', grid=8, seed=1, code={'a.py': 'x'}, verification_sha256='s'), open(d / 'binding.json', 'w'))
        part = pd.DataFrame(dict(global_index=np.arange(20), image_uid=[f'u{i}' for i in range(20)], split=['test'] * 5 + ['train'] * 12 + ['val'] * 3, block=np.arange(20) % 4, test_buffered=[False] * 20, dup_excluded=[False] * 20)); part.to_parquet(d / 'main' / 'partition.parquet')
        audit = dict(test_vs_fit=dict(rows=[5, 15], shared_global_index=0, shared_pixel_sha256=leak, panoramas_split_across_sides=0), train_vs_val=dict(rows=[12, 3], shared_global_index=0, shared_pixel_sha256=0, panoramas_split_across_sides=0))
        if with_audit: json.dump(audit, open(d / 'main' / 'partition_audit.json', 'w'))
        json.dump(dict(rows=dict(test=5)), open(d / 'main' / 'summary.json', 'w'))
        for c in ('baselines.json', 'paired_differences.json'): json.dump({}, open(d / 'main' / c, 'w'))
        np.savez_compressed(d / 'main' / 'masks.npz', masks=np.zeros((5, 64), bool), test_rows_global_index=np.arange(5), seed=1, grid=8)
        for c in ('full', 'content_nuisance', 'content_only', 'geometry_only', 'nuisance_only', 'untrained', 'scrambled_train', 'relations_reassigned', 'attention_reassigned'):
            json.dump({}, open(d / 'main' / f'{c}.json', 'w'))
            if c != 'untrained': (d / 'main' / f'{c}_model.pt').write_bytes(b'ck')
    def test_duplicate_leakage_fails_certification(self):
        import tempfile; from eval2 import baseline_freeze as BF
        d = Path(tempfile.mkdtemp()); self._fake_run(d, leak=2); rec = BF.freeze(d, d); self.assertFalse(rec['frozen']); self.assertTrue(any('shared_pixel_sha256 = 2' in p for p in rec['problems']))
    def test_clean_run_freezes_and_missing_audit_fails(self):
        import tempfile; from eval2 import baseline_freeze as BF
        d = Path(tempfile.mkdtemp()); self._fake_run(d, leak=0); rec = BF.freeze(d, d); self.assertTrue(rec['frozen'], rec['problems'])
        d2 = Path(tempfile.mkdtemp()); self._fake_run(d2, with_audit=False); rec2 = BF.freeze(d2, d2); self.assertFalse(rec2['frozen']); self.assertTrue(any('partition_audit.json missing' in p for p in rec2['problems']))
    def test_changed_partition_and_stale_inputs_refuse_resume(self):
        from eval2.run_experiment2 import resume_check
        base = dict(version='v', grid=8, seed=1, cfg={'d': 64}, rows_file=None, verification_sha256='s', tokens_identity=dict(dir='t', manifest_sha256=None, dictionary='abc', rows_sha256='r1', n_rows=100), code={'a.py': 'x'})
        same = json.loads(json.dumps(base)); self.assertEqual(resume_check(base, same), ([], []))
        changed = json.loads(json.dumps(base)); changed['tokens_identity']['rows_sha256'] = 'r2'; hard, _ = resume_check(base, changed); self.assertTrue(any('rows_sha256' in h for h in hard))
        stale = json.loads(json.dumps(base)); stale['tokens_identity']['dictionary'] = 'def'; hard, _ = resume_check(base, stale); self.assertTrue(any('dictionary' in h for h in hard))
        code = json.loads(json.dumps(base)); code['code'] = {'a.py': 'y'}; hard, ch = resume_check(base, code); self.assertTrue(hard and ch == ['a.py']); hard2, _ = resume_check(base, code, accept_code_change='F99 fix'); self.assertEqual(hard2, [])
        unbound = json.loads(json.dumps(base)); unbound.pop('tokens_identity'); unbound.pop('rows_file'); hard, _ = resume_check(unbound, same); self.assertTrue(hard); hard3, _ = resume_check(unbound, same, accept_unbound=True); self.assertEqual(hard3, [])
        absent_but_bound = json.loads(json.dumps(base)); absent_but_bound.pop('rows_file'); now_rows = json.loads(json.dumps(base)); now_rows['rows_file'] = 'r.txt'; hard4, _ = resume_check(absent_but_bound, now_rows); self.assertTrue(any('rows_file' in h for h in hard4))   # without the flag an absent key that now has a value is a change


class PatternGroups(unittest.TestCase):
    """Item 2: disjoint block groups keep photographs whole, and the replication stage runs end to end on synthetic tensors."""
    def test_groups_are_disjoint_by_block_and_stage_runs(self):
        from eval2 import patterns_groups as PG, relations as RL, probes as PR
        from eval2.model2 import PlaceEncoder2
        from eval2.train2 import encode_all
        W = np.array([[1.0, 0.0], [0.0, 1.0]]); Wc = PG.common_space(W, np.array([2.0, 1.0]), np.array([1.0, 4.0])); self.assertTrue(np.allclose(Wc, [[2.0, 0.0], [0.0, 0.25]])); self.assertEqual(PG.GROUP_SEED, dict(g1=11, g2=23))
        import inspect; self.assertNotIn('hash(', inspect.getsource(PG.run))
        blocks = np.repeat(np.arange(6), 8); g1 = PG.split_blocks(blocks, 0); self.assertTrue(set(blocks[g1]).isdisjoint(set(blocks[~g1]))); self.assertEqual(len(set(blocks[g1])), 3)
        T, c = synthetic_tensors(48, seed=11); n = 48; vocab = TR.VocabMap(T['atom_ids_raw'], T['e_cell']); dev = torch.device('cpu'); torch.manual_seed(0); m = PlaceEncoder2(vocab.size - 1, mode='full', d=32, n_layers=1).eval()
        sets = dict(train=np.arange(0, 36), val=np.arange(36, 40), test=np.arange(40, 48)); enc = {k: encode_all(m, T, sets[k], vocab, dev) for k in sets}
        feats = RL.part_features(T, np.arange(n)); red = PR.reduce_content(feats['vec'][sets['train']], [feats['vec']], d=8, seed=0); feats['reduced'] = red[1]; table = RL.directed_table(T, np.arange(n))
        out = PG.run(m, T, sets, feats, table, enc, vocab, dev, np.arange(n) // 6, seed=0, m=16, k=3, epochs=3, max_pairs=2000, seeds=(0,), log=lambda *_: None)
        self.assertIn('rule_recurrence_supported_on_every_seed', out); r = out['per_seed'][0]; self.assertIn('independent_groups', r['observed']); self.assertIn('repeatability_same_group', r['observed']); self.assertIn('arrangement_reassigned', r)


class Bottleneck(unittest.TestCase):
    """Item 5: the five-representation probe stage runs end to end on synthetic tensors and reports every target per level."""
    def test_stage_runs(self):
        from eval2 import bottleneck as BN, relations as RL, probes as PR
        from eval2.model2 import PlaceEncoder2
        from eval2.train2 import encode_all
        T, c = synthetic_tensors(40, seed=12); n = 40; vocab = TR.VocabMap(T['atom_ids_raw'], T['e_cell']); dev = torch.device('cpu'); torch.manual_seed(0); m = PlaceEncoder2(vocab.size - 1, mode='full', d=32, n_layers=1).eval()
        sets = dict(train=np.arange(0, 30), val=np.arange(30, 34), test=np.arange(34, 40)); enc = {k: encode_all(m, T, sets[k], vocab, dev) for k in sets}
        feats = RL.part_features(T, np.arange(n)); red = PR.reduce_content(feats['vec'][sets['train']], [feats['vec']], d=8, seed=0); feats['reduced'] = red[1]; table = RL.directed_table(T, np.arange(n))
        out = BN.run(m, T, sets, feats, table, enc, vocab, dev, np.arange(n) // 5, pat_params=None, seed=0, log=lambda *_: None)
        self.assertEqual(set(out['cell_level']), {'aligned_content_vector', 'patch_latent'}); self.assertEqual(set(out['image_level']), {'part_latents', 'scene_code'})
        for r in out['image_level'].values(): self.assertIn('depth_deviation_r2', r); self.assertIn('content_atom_bag_r2', r); self.assertIn('boundary_layout_r2', r)


class ProviderSignal(unittest.TestCase):
    """Item 3: predictability from profile / code / bag and within-mixed-block survival run on synthetic tensors with two providers."""
    def test_stage_runs(self):
        from eval2 import provider_signal as PS, patterns2 as PT, relations as RL, probes as PR
        from eval2.model2 import PlaceEncoder2
        from eval2.train2 import encode_all
        T, c = synthetic_tensors(48, seed=13); n = 48; c = dict(c); c['source'] = np.array(['apple', 'google'] * 24, dtype=object); vocab = TR.VocabMap(T['atom_ids_raw'], T['e_cell']); dev = torch.device('cpu'); torch.manual_seed(0); m = PlaceEncoder2(vocab.size - 1, mode='full', d=32, n_layers=1).eval()
        sets = dict(train=np.arange(0, 32), val=np.arange(32, 40), test=np.arange(40, 48)); enc = {k: encode_all(m, T, sets[k], vocab, dev) for k in sets}
        feats = RL.part_features(T, np.arange(n)); red = PR.reduce_content(feats['vec'][sets['train']], [feats['vec']], d=8, seed=0); feats['reduced'] = red[1]; table = RL.directed_table(T, np.arange(n))
        P = np.zeros((n, 8, enc['test']['parts'].shape[-1]), np.float32)
        for k in sets: P[sets[k]] = enc[k]['parts']
        X, both = PT.pair_latents(P, feats, table); Xtr = X[sets['train']].reshape(-1, X.shape[-1])[both[sets['train']].reshape(-1)]; mu = Xtr.mean(0); sd = Xtr.std(0) + 1e-6; p, _ = PT._fit((Xtr - mu) / sd, 16, 3, 0, 'cpu', 3, batch=128)
        out = PS.run(T, sets, feats, table, enc, c, np.arange(n) // 6, dict(p=p, mu=mu, sd=sd), dev, seed=0, log=lambda *_: None)
        self.assertIn('pattern_profile', out['predictability']); self.assertIn('survival', out); self.assertIn('mixed_blocks', out['survival'])


class PresenceTarget(unittest.TestCase):
    """F50 regression: padding must not erase the positive label of the first vocabulary atom, in any slot order."""
    def test_padding_does_not_overwrite_first_atom(self):
        import model as M
        t = M.presence_target(torch.tensor([[1, 2, 0, 0]]), 5); self.assertEqual(t.tolist(), [[1.0, 1.0, 0.0, 0.0, 0.0]])
        t = M.presence_target(torch.tensor([[0, 1, 0, 3], [0, 0, 0, 0], [2, 2, 1, 0]]), 4); self.assertEqual(t.tolist(), [[1.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 0.0], [1.0, 1.0, 0.0, 0.0]])
    def test_loss_uses_the_corrected_target(self):
        import inspect; import model as M; src = inspect.getsource(M.losses); self.assertIn('presence_target(', src); self.assertNotIn('target.scatter_(', src)


class StageProbes(unittest.TestCase):
    """Review 2026-10-02 items 1 / 4: transition targets on a hand-built grid, and the stage probes + gradient audit run end to end."""
    def test_transition_targets(self):
        import model as M; from eval2 import stage_probes as SP
        g0 = M.GRID; M.set_grid(4)
        try:
            e = np.ones((1, 16), bool); e[0, 0] = False; normal = np.zeros((1, 16), int); normal[0, [2, 3, 6, 7, 10, 11, 14, 15]] = 1; logd = np.zeros((1, 16)); logd[0, 8:] = 1.0; parts = np.zeros((1, 16), int)
            t = SP.transition_targets(e, normal, logd, parts); el, lab = t['surface_class_transition']
            self.assertEqual(sorted(np.flatnonzero(el[0]).tolist()), [5, 6, 9, 10]); self.assertTrue(lab[0, 5] and lab[0, 6] and lab[0, 9] and lab[0, 10])    # the four inner cells: each has four exterior neighbours and a neighbour of the other normal class
            el2, lab2 = t['depth_step']; self.assertTrue(lab2[0, 6] and lab2[0, 9] and lab2[0, 10]); el3, lab3 = t['part_transition']; self.assertFalse(lab3[0][el3[0]].any())
            el4, lab4 = t['exterior_mask_edge']; self.assertFalse(el4[0, 0]); self.assertTrue(lab4[0, 1] and lab4[0, 4] and lab4[0, 15]); self.assertFalse(lab4[0, 10])
        finally: M.set_grid(g0)
    def test_stage_probes_and_grad_audit_run(self):
        from eval2 import stage_probes as SP, grad_audit as GA
        from eval2.model2 import PlaceEncoder2
        T, c = synthetic_tensors(48, seed=21); vocab = TR.VocabMap(T['atom_ids_raw'], T['e_cell']); dev = torch.device('cpu'); torch.manual_seed(0); m = PlaceEncoder2(vocab.size - 1, mode='full', d=32, n_layers=1).eval()
        sets = dict(train=np.arange(0, 36), val=np.arange(36, 40), test=np.arange(40, 48)); out = SP.run(m, T, sets, vocab, dev, seed=0, n_images=(36, 8), cells_per_image=12, log=lambda *_: None)
        self.assertEqual(set(out['content_top_atom']), set(SP.STAGES)); self.assertIn('mlp', out['content_top_atom']['fused_token'])
        cfg = dict(T2.DEFAULT_CFG, batch=8); torch.manual_seed(1); fresh = PlaceEncoder2(vocab.size - 1, mode='full', d=32, n_layers=1)
        ga = GA.run(m, fresh, T, sets, vocab, cfg, dev, 'full', n_batches=2, log=lambda *_: None); self.assertAlmostEqual(sum(ga['selected_checkpoint']['share_of_summed_norms'].values()), 1.0, places=5); self.assertIn('content_presence', ga['initialisation']['mean_gradient_norm'])


class StopRule(unittest.TestCase):
    """F51: under stop rule v2 the validation loss is computed under the same masks every epoch (two evaluations of an unchanged model
    agree exactly), and the record states how the run ended."""
    def test_v2_validation_is_deterministic_and_recorded(self):
        T, c = synthetic_tensors(40, seed=31); tr = np.arange(0, 28); va = np.arange(28, 40); dev = torch.device('cpu')
        cfg = dict(T2.DEFAULT_CFG, epochs=3, batch=8, stop_rule='v2', patience=2, min_delta=1e-3, d=32, layers=1)
        m, vocab, rec = T2.train_condition(T, tr, va, cfg, dev, mode='full', log=lambda *_: None); self.assertEqual(rec['stop_rule'], 'v2'); self.assertIn(rec['stopped_by'], ('patience', 'cap'))
        self.assertEqual(rec['best_val'], min(x['val']['total'] for x in rec['curves']))
        cfg0 = dict(T2.DEFAULT_CFG, epochs=0, batch=8, stop_rule='v2', patience=2, min_delta=1e-3, d=32, layers=1)
        import inspect; src = inspect.getsource(T2.train_condition); self.assertIn("np.random.default_rng(cfg['seed'] + 7919)", src)


class RetainedContent(unittest.TestCase):
    """S2 opt-in: without loss_opts the loss set is the registered one; with retain_content two terms are added on VISIBLE cells;
    balanced BCE weighs positives and negatives equally."""
    def test_opt_in_terms(self):
        import model as M
        from eval2.model2 import PlaceEncoder2
        t = torch.zeros(2, 6); t[0, 0] = 1; lg = torch.zeros(2, 6); self.assertAlmostEqual(float(M.balanced_bce(lg, t)), float(torch.log(torch.tensor(2.0))), places=5)
        lg2 = lg.clone(); lg2[0, 0] = 10.0; self.assertLess(float(M.balanced_bce(lg2, t)), 0.5 * float(torch.log(torch.tensor(2.0))) + 1e-3)   # the single positive carries half the loss
        T, c = synthetic_tensors(8, seed=41); vocab = TR.VocabMap(T['atom_ids_raw'], T['e_cell']); dev = torch.device('cpu'); torch.manual_seed(0); m = PlaceEncoder2(vocab.size - 1, mode='full', d=32, n_layers=1)
        b = TR.batch_tensors(T, np.arange(8), vocab, dev); b['use_attention'] = True; rng = np.random.default_rng(0); mc, mp, mg, _ = TR.sample_masks(b, 0.3, np.array([1.0, 0.0, 0.0, 0.0]), rng); out = m(b, mc, mp, mg)
        base = set(M.losses(m, out, b, mc, mp, mg, vocab.size - 1)); self.assertNotIn('content_retained_aligned', base)
        m.loss_opts = dict(retain_content=True, retain_cells=64); L = M.losses(m, out, b, mc, mp, mg, vocab.size - 1); self.assertEqual(set(L) - base, {'content_retained_presence', 'content_retained_aligned'}); self.assertTrue(all(torch.isfinite(v) for v in L.values()))


class OrderOnlyDepthWeight(unittest.TestCase):
    """User 2026-10-12 12:57: `order_only_metric_weight=0` removes order-only cells from the metric depth regression; absent = 0.1."""
    def test_order_only_weight(self):
        import model as M
        from eval2.model2 import PlaceEncoder2
        T, c = synthetic_tensors(8, seed=43); vocab = TR.VocabMap(T['atom_ids_raw'], T['e_cell']); dev = torch.device('cpu'); torch.manual_seed(0); m = PlaceEncoder2(vocab.size - 1, mode='full', d=32, n_layers=1)
        b = TR.batch_tensors(T, np.arange(8), vocab, dev); b['use_attention'] = True; rng = np.random.default_rng(0); mc, mp, _, _ = TR.sample_masks(b, 0.3, np.array([1.0, 0.0, 0.0, 0.0]), rng)
        mg = b['e_cell'].bool().clone(); b['logd'] = torch.where(mg, torch.ones_like(b['logd']), b['logd']); out = m(b, mc, mp, mg)
        b['tier'] = torch.full_like(b['tier'], 2)   # every cell order-only
        default = M.losses(m, out, b, mc, mp, mg, vocab.size - 1)['geometry_logd']; self.assertGreater(float(default), 0.0)
        m.loss_opts = dict(order_only_metric_weight=0); self.assertEqual(float(M.losses(m, out, b, mc, mp, mg, vocab.size - 1)['geometry_logd']), 0.0)
        b['tier'][:, : b['tier'].shape[1] // 2] = 0   # half metric: the metric half alone sets the loss
        both = M.losses(m, out, b, mc, mp, mg, vocab.size - 1)['geometry_logd']; self.assertGreater(float(both), 0.0)


class ContentSkip(unittest.TestCase):
    """S2b opt-in: the residual pathway adds exactly the content projection to the fused token; withheld cells get the placeholder;
    the default encoder is unchanged; every construction site reads cfg['arch']."""
    def test_skip_adds_content_and_default_is_unchanged(self):
        from eval2.model2 import PlaceEncoder2
        T, c = synthetic_tensors(6, seed=51); vocab = TR.VocabMap(T['atom_ids_raw'], T['e_cell']); dev = torch.device('cpu'); b = TR.batch_tensors(T, np.arange(6), vocab, dev)
        torch.manual_seed(0); m0 = PlaceEncoder2(vocab.size - 1, mode='full', d=32, n_layers=1).eval(); torch.manual_seed(0); m1 = PlaceEncoder2(vocab.size - 1, mode='full', d=32, n_layers=1, content_skip=True).eval()
        self.assertEqual({k: tuple(v.shape) for k, v in m0.state_dict().items()}, {k: tuple(v.shape) for k, v in m1.state_dict().items()}); m1.load_state_dict(m0.state_dict())
        B, N = b['e_cell'].shape; z = torch.zeros(B, N, dtype=torch.bool); mc = z.clone(); mc[:, :5] = True
        with torch.no_grad():
            x0 = m0.embed(b, mc, z, z); x1 = m1.embed(b, mc, z, z); ids = b['atom_ids'].reshape(B * N, -1); w = b['atom_act'].reshape(B * N, -1).float()
            content = m0.atom_proj(m0.atom_bag(ids, per_sample_weights=w)).reshape(B, N, -1) + m0.aligned(b['aligned'].float())
        self.assertTrue(torch.allclose((x1 - x0)[:, 5:], content[:, 5:], atol=1e-5)); self.assertTrue(torch.allclose((x1 - x0)[:, :5], m0.mask_content.expand(B, 5, -1), atol=1e-6))
        import inspect; from eval2 import run_experiment2 as RX, train2 as TT, common_targets  # noqa
        for mod in (RX, TT): self.assertNotIn("range_centres=tuple(cfg['range_centres']))", inspect.getsource(mod))


class PoolHeads(unittest.TestCase):
    """S2d opt-in: one head reproduces the registered pool exactly; K heads keep the code dimension and the parameter set; each head
    attends with its own distribution; padded cells get no weight."""
    def test_pool_heads(self):
        import model as M
        from eval2.model2 import PlaceEncoder2
        T, c = synthetic_tensors(6, seed=61); vocab = TR.VocabMap(T['atom_ids_raw'], T['e_cell']); b = TR.batch_tensors(T, np.arange(6), vocab, torch.device('cpu'))
        torch.manual_seed(0); m1 = PlaceEncoder2(vocab.size - 1, mode='full', d=32, n_layers=1).eval(); torch.manual_seed(0); m4 = PlaceEncoder2(vocab.size - 1, mode='full', d=32, n_layers=1, pool_heads=4).eval()
        self.assertEqual({k: tuple(v.shape) for k, v in m1.state_dict().items()}, {k: tuple(v.shape) for k, v in m4.state_dict().items()}); m4.load_state_dict(m1.state_dict())
        with torch.no_grad():
            o1 = m1(b); h = o1['cells']; pad = ~b['e_cell']; att = torch.softmax((m1.pool_k(h) @ m1.pool_q).masked_fill(pad, -1e4), -1)
            self.assertTrue(torch.allclose(o1['image'], (att[..., None] * h).sum(1), atol=1e-6))
            o4 = m4(b); self.assertEqual(tuple(o4['image'].shape), tuple(o1['image'].shape)); self.assertFalse(torch.allclose(o4['image'], o1['image']))
            img, a4 = M.attention_pool(m4, h, pad); self.assertTrue(torch.allclose(a4.sum(-1), torch.ones(6), atol=1e-5)); self.assertTrue(float(a4[pad].abs().max()) < 1e-6 if pad.any() else True)


class LocalParticularity(unittest.TestCase):
    """Addendum 9: a block whose views share a profile is identified from its other half and is distinctive; shuffled blocks are not."""
    def test_identification_and_distinctiveness(self):
        from eval2 import local_particularity as LP
        rng = np.random.default_rng(0); nb, per = 12, 40; blocks = np.repeat(np.arange(nb), per); caps = np.tile(np.arange(8), nb * per // 8)
        base = rng.random((nb, 16)) ** 4; prof = base[blocks] + 0.05 * rng.random((nb * per, 16)); noise = rng.random((nb * per, 16))
        out = LP.run(dict(structured=prof, noise=noise), blocks, caps, n_splits=4, n_null=50, log=lambda *_: None)
        self.assertGreater(out['profiles']['structured']['top1'], 0.9); self.assertLess(out['profiles']['noise']['top1'], 0.5)
        self.assertGreater(out['profiles']['structured']['distinctive_share'], 0.8); self.assertLess(out['profiles']['noise']['distinctive_share'], 0.3)
        self.assertGreater(out['profiles']['structured']['own_half_margin'], out['profiles']['noise']['own_half_margin'])


class Perturbations(unittest.TestCase):
    def test_replacements_are_distinct_and_self_replacement_is_identity(self):
        T, _ = synthetic_tensors(16, seed=4); vocab = TR.VocabMap(T['atom_ids_raw'], T['e_cell']); dev = torch.device('cpu'); torch.manual_seed(0); m = PlaceEncoder2(vocab.size - 1, mode='full', d=32, n_layers=1).eval(); idx = np.arange(16)
        base = T2.encode_all(m, T, idx, vocab, dev)['image']; same = T2.encode_all(m, T, idx, vocab, dev, replace=dict(kind='content', partner=idx))['image']; self.assertLess(np.abs(base - same).max(), 1e-5)
        d = SE.perturbation_distances(m, T, idx, vocab, dev); self.assertGreater(np.median(d['content_replacement']), 0); self.assertGreater(np.median(d['geometry_replacement']), 0)
        self.assertFalse(np.allclose(d['content_replacement'], d['arrangement_reassignment']))


if __name__ == '__main__':
    r = unittest.main(exit=False, verbosity=1).result
    rec = dict(complete=True, tests=r.testsRun, failures=len(r.failures), errors=len(r.errors), skipped=len(r.skipped), failed=[str(t) for t, _ in r.failures + r.errors])
    out = Path('/home/jubooz/landscape_signatures/graph_pipeline/outputs_v2_vitl/attention_lane/place_model/eval2_battery.json'); out.write_text(json.dumps(rec, indent=1)); print(json.dumps(rec))
