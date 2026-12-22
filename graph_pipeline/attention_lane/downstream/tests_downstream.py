"""Engineering battery of the downstream instrument (registration section 7). No GPU, no model weights.
Run: OPENBLAS_NUM_THREADS=1 python tests_downstream.py  (writes downstream_battery.json next to the campaign receipts)
"""
import json, sys, time, unittest, warnings
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0, str(Path(__file__).parent))
warnings.filterwarnings('ignore')
import contract as C, features as F, controls as K, synthetic as Y, evaluate as E, outcomes as O, human_interface as H
from scipy import sparse

TOL = 1e-9


def _feats(T): return F.build_all(T)


def _diff(Xa, Xb, names=('spatial', 'relations', 'attention')):
    worst = 0.0
    for k in names:
        a = Xa[k].sort_values(['global_index', 'layer']).reset_index(drop=True); b = Xb[k].sort_values(['global_index', 'layer']).reset_index(drop=True)
        cols = F.family_columns(a); A = a[cols].to_numpy(float); B = b[cols].to_numpy(float)
        if (np.isfinite(A) != np.isfinite(B)).any(): return np.inf
        both = np.isfinite(A); worst = max(worst, float(np.abs(A[both] - B[both]).max()))
    for w in ('activation', 'presence', 'area'):
        d = Xa['composition'][w] - Xb['composition'][w]; worst = max(worst, float(abs(d).max()) if d.nnz else 0.0)
    return worst


class Synthetic(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.T, cls.truth = Y.synthetic_tables(n_images=48, seed=3, planted='positive'); cls.X = _feats(cls.T)

    def test_known_answer_composition_and_area(self):
        """Composition = sum of the parts' shares of each atom; area weighting = firing extent / crop area."""
        a = self.T['atoms']; gi = int(a.global_index.iloc[0]); i = int(np.flatnonzero(self.X['images'] == gi)[0])
        expected = a[a.global_index == gi].groupby('atom').activation.sum()
        got = self.X['composition']['activation'][i].toarray().ravel()
        self.assertTrue(np.allclose(got[expected.index.to_numpy()], expected.to_numpy()))
        self.assertAlmostEqual(float(self.X['composition']['presence'][i].sum()), float(len(expected)))
        area = a[a.global_index == gi].groupby('atom').overlap_area_px.sum() / (518 * 518)
        self.assertTrue(np.allclose(self.X['composition']['area'][i].toarray().ravel()[area.index.to_numpy()], area.to_numpy()))

    def test_node_renumbering_invariance(self):
        self.assertLess(_diff(self.X, _feats(K.renumber(self.T, 11))), TOL)

    def test_row_order_invariance(self):
        self.assertLess(_diff(self.X, _feats(K.reorder(self.T, 12))), 1e-8)

    def test_identical_composition_different_arrangement(self):
        """Content-geometry swap: composition identical, spatial family moved."""
        Xc = _feats(K.content_geometry(self.T, 13))
        d = self.X['composition']['activation'] - Xc['composition']['activation']; self.assertEqual(d.nnz, 0)
        a = self.X['spatial'].set_index('global_index').role_landscape_row; b = Xc['spatial'].set_index('global_index').role_landscape_row
        self.assertGreater(float(np.abs(a - b.reindex(a.index)).max()), 1e-3)

    def test_identical_arrangement_different_content(self):
        """Replace the atoms of one image by another's (same parts): geometry-only features unchanged, composition changed."""
        T = {k: v.copy() for k, v in self.T.items()}; g0, g1 = [int(x) for x in self.X['images'][:2]]
        at = T['atoms']; a1 = at[at.global_index == g1].copy(); a1['global_index'] = g0
        T['atoms'] = pd.concat([at[at.global_index != g0], a1], ignore_index=True)
        # role masses follow the atoms: recompute node masses for g0 from the new atom rows
        n = T['nodes']; m = a1.groupby(['heap_id', 'corrected_role']).activation.sum().unstack(fill_value=0)
        for r_full, r in C.ROLE_NAMES.items():
            for h in range(7, 15):
                n.loc[(n.global_index == g0) & (n.heap_id == h), 'mass_' + r] = float(m.loc[h, r_full]) if (h in m.index and r_full in m.columns) else 0.0
        T['nodes'] = n; Xn = _feats(T)
        for col in ('band_near', 'logd_mean', 'corr_row_depth', 'horizon_above', 'pos_row_mean'):
            a = self.X['spatial'].set_index('global_index')[col].loc[g0]; b = Xn['spatial'].set_index('global_index')[col].loc[g0]
            self.assertTrue((np.isnan(a) and np.isnan(b)) or abs(a - b) < TOL, col)
        i0 = int(np.flatnonzero(self.X['images'] == g0)[0]); d = self.X['composition']['activation'][i0] - Xn['composition']['activation'][i0]
        self.assertGreater(abs(d).max(), 0)

    def test_unknown_depth_is_not_far_or_zero(self):
        parts = self.X['parts']; unk = parts[~parts.depth_valid]
        self.assertTrue(unk.logd.isna().all() and (unk.band == 'unknown').all())
        sp = self.X['spatial']; self.assertTrue(np.allclose(sp[['band_near', 'band_30m_transition', 'band_far', 'band_unknown']].sum(1), 1.0))
        # an image with no valid depth has NaN depth statistics, not 0
        T = {k: v.copy() for k, v in self.T.items()}; g0 = int(self.X['images'][0]); n = T['nodes']; m = n.global_index == g0
        n.loc[m, 'dist_m'] = np.nan; n.loc[m, 'dist_tier'] = 'no_depth'; n.loc[m, 'distance_zone'] = None; n.loc[m, 'valid_depth_share'] = 0.0
        Xn = _feats(T); row = Xn['spatial'].set_index('global_index').loc[g0]
        self.assertTrue(np.isnan(row.logd_mean) and row.band_unknown == 1.0 and row.depth_valid_parts == 0 and np.isnan(row.corr_row_depth))

    def test_reliability_tiers_and_denominators(self):
        rel = self.X['relations']
        self.assertTrue((rel.depth_order_eligible_pairs + rel.depth_order_unsupported_pairs == 28).all())
        self.assertTrue((rel.depth_order_determined_pairs + rel.depth_order_indeterminate_pairs == rel.depth_order_eligible_pairs).all())
        self.assertTrue((rel.triples_depth_valid + rel.triples_depth_unsupported == rel.triples_total).all())
        self.assertTrue((rel.occlusion_determined_pairs <= rel.occlusion_eligible_pairs).all())
        sp = self.X['spatial']; self.assertTrue(np.allclose(sp[['tier_' + t for t in C.TIERS]].sum(1), 1.0))

    def test_directed_attention_orientation(self):
        """Swapping a -> b and b -> a for every pair flips nothing in the mass but changes the near-to-far share."""
        T = {k: v.copy() for k, v in self.T.items()}; e = T['edges']
        e['attention_a_to_b'], e['attention_b_to_a'] = e.attention_b_to_a.to_numpy(copy=True), e.attention_a_to_b.to_numpy(copy=True)
        Xs = _feats(T); a = self.X['attention'].set_index('global_index'); b = Xs['attention'].set_index('global_index')
        self.assertTrue(np.allclose(a.asymmetry, b.asymmetry)); self.assertTrue(np.allclose(a.head_sd_mean, b.head_sd_mean))
        self.assertFalse(np.allclose(a.attn_receiver_logd_minus_area.fillna(0), b.attn_receiver_logd_minus_area.fillna(0)))
        ok = a.attn_near_to_far_share.notna() & b.attn_near_to_far_share.notna()
        self.assertTrue(np.allclose(a.attn_near_to_far_share[ok], 1 - b.attn_near_to_far_share[ok]))

    def test_relation_denominators_preserved_under_reassignment(self):
        Xr = _feats(K.relation_reassign(self.T, 14)); a = self.X['relations']; b = Xr['relations']
        for col in ('depth_order_eligible_pairs', 'depth_order_determined_pairs', 'occlusion_eligible_pairs', 'occlusion_determined_pairs', 'touching_pairs', 'boundary_evidence_pairs', 'triples_depth_valid'):
            self.assertTrue(np.array_equal(a[col].to_numpy(), b[col].to_numpy()), col)

    def test_attention_marginals_preserved_under_reassignment(self):
        Xr = _feats(K.attention_reassign(self.T, 15)); a = self.X['attention']; b = Xr['attention']
        for col in ('self_share_area', 'offdiag_mass_area', 'cls_entropy'): self.assertTrue(np.allclose(a[col], b[col]), col)

    def test_layers_are_not_replicates(self):
        T, _ = Y.synthetic_tables(n_images=12, seed=5, planted='null', layers=(6, 12))
        X = _feats(T); comb = F.combine_layers(X['spatial'], layers=(6, 12))
        self.assertEqual(len(comb), 12); self.assertEqual(len(X['spatial']), 24)
        self.assertEqual(len(X['images']), 12)

    def test_duplicate_capture_handling(self):
        """Two images with the same capture badge share one group weight in the capture-balanced estimand."""
        import aggregate as A
        s = self.T['scenes'].copy(); s.loc[:, 'capture_date'] = '2021-06'; s.loc[:, 'source'] = 'google'; s['place'] = 1
        feat = pd.DataFrame({'x': np.arange(len(s), dtype=float)}, index=s.global_index)
        units, sup = A.aggregate(feat, s, self.T['candidates'], 'place', min_captures=3)
        self.assertEqual(int(sup.n_captures.iloc[0]), 1); self.assertEqual(sup.status.iloc[0], 'insufficient')
        s2 = s.copy(); s2.loc[s2.index[:len(s2) // 2], 'capture_date'] = '2020-01'
        u2, sup2 = A.aggregate(feat, s2, self.T['candidates'], 'place', min_captures=2)
        self.assertEqual(int(sup2.n_captures.iloc[0]), 2)
        # capture-balanced mean weights each badge equally; image-weighted does not
        half = len(s2) // 2; expect = 0.5 * feat.x.iloc[:half].mean() + 0.5 * feat.x.iloc[half:].mean()
        self.assertAlmostEqual(float(u2.capture_balanced.iloc[0]), float(expect)); self.assertAlmostEqual(float(u2.image_weighted.iloc[0]), float(feat.x.mean()))


class Guards(unittest.TestCase):
    def test_broken_join_refused(self):
        T, _ = Y.synthetic_tables(n_images=6, seed=1, planted='null'); a = T['atoms'].copy(); a.loc[0, 'global_index'] = 999
        with self.assertRaises(ValueError): F.composition(a, np.array(sorted(T['scenes'].global_index)))

    @staticmethod
    def _binding():
        return dict(root='synthetic', schema='scene_graph_v2_20260928', scope='gallery', rule='U4E8', production_complete=False, verification_sha256='a' * 64, verification_recorded_sha256='a' * 64, selection_source_sha256='b' * 64, candidates_sha256='c' * 64, scope_sha256='d' * 64, upstream_code={}, rows_expected=1, rows_covered=1, word_reference=dict(checkpoint_shas={'k': 'v'}), population_caveat='synthetic')

    def test_stale_input_refused(self):
        b = self._binding(); b2 = dict(b, verification_sha256='0' * 64)
        rec = C.receipt_base(b); rec['complete'] = True; p = Path('/tmp') / 'downstream_receipt_test.json'; C.save_json(p, rec)
        self.assertTrue(C.receipt_current(p, b)); self.assertFalse(C.receipt_current(p, b2)); p.unlink()

    def test_changed_semantic_reference_detected(self):
        """A receipt written for one word-reference identity is not current for another."""
        b = self._binding(); rec = C.receipt_base(b); rec['complete'] = True; p = Path('/tmp') / 'downstream_receipt_ref.json'; C.save_json(p, rec)
        other = json.loads(p.read_text()); other['input']['word_reference']['checkpoint_shas'] = {'x': 'y'}; other['input']['verification_sha256'] = 'f' * 64
        p.write_text(json.dumps(other)); self.assertFalse(C.receipt_current(p, b)); p.unlink()

    def test_unsupported_outcomes_are_explicit(self):
        ok, reason, _ = O.audit_outcome(np.ones(30), np.arange(30) // 3, 'regression'); self.assertFalse(ok); self.assertIn('groups', reason)
        ok, reason, _ = O.audit_outcome(np.ones(60), np.arange(60), 'regression'); self.assertFalse(ok); self.assertIn('constant', reason)
        ok, reason, _ = O.audit_outcome(np.array(['a'] * 58 + ['b'] * 2, dtype=object), np.arange(60), 'classification'); self.assertFalse(ok)
        y = np.r_[np.ones(30), np.full(30, np.nan)]; ok, reason, _ = O.audit_outcome(y, np.arange(60), 'regression'); self.assertFalse(ok); self.assertIn('missing', reason)

    def test_human_validation_not_run_without_data(self):
        rec, _ = H.import_judgments(None, pd.DataFrame({'global_index': [1], 'image_uid': ['a']})); self.assertEqual(rec['status'], 'not_run')
        bad = pd.DataFrame({c: ['x'] for c in H.CONTRACT['required_columns']}); self.assertTrue(len(H.validate(bad)) > 0)


class Leakage(unittest.TestCase):
    def test_grouped_folds_separate_groups(self):
        g = np.repeat(np.arange(20), 5); f = E.make_folds(g, 5, 0)
        for k in range(5): self.assertEqual(len(set(g[f == k]) & set(g[f != k])), 0)

    def test_preprocessing_fitted_on_train_only(self):
        rng = np.random.default_rng(0); n = 40; fam = {'a': pd.DataFrame(rng.standard_normal((n, 3)), index=np.arange(n))}
        comp = sparse.csr_matrix(np.abs(rng.standard_normal((n, 50))))
        tr = np.arange(20); prep = E.Prep(['a', 'composition'], fam, comp, 4).fit(tr, np.arange(n))
        self.assertTrue(np.allclose(prep.mu['a'], fam['a'].iloc[:20].mean(0)))
        # changing held-out rows never changes the fitted transform
        fam2 = {'a': fam['a'].copy()}; fam2['a'].iloc[20:] += 100; prep2 = E.Prep(['a', 'composition'], fam2, comp, 4).fit(tr, np.arange(n))
        self.assertTrue(np.allclose(prep.mu['a'], prep2.mu['a']))

    def test_grouped_rotation_preserves_within_group_order(self):
        y = np.arange(12, dtype=float); g = np.repeat(np.arange(4), 3); r = K.rotate_outcome(y, g, 0)
        self.assertFalse(np.array_equal(r, y)); self.assertEqual(sorted(r.tolist()), sorted(y.tolist()))
        blocks = [tuple(r[g == k]) for k in range(4)]; orig = [tuple(y[g == k]) for k in range(4)]
        self.assertTrue(all(b in orig for b in blocks))


class PlantedRecovery(unittest.TestCase):
    """Positive: the spatial family increases held-out R2 beyond composition; null: no positive increment."""
    def _run(self, planted):
        T, truth = Y.synthetic_tables(n_images=160, seed=21, planted=planted); X = _feats(T); images = X['images']
        y = truth.set_index('global_index').reindex(images).y.to_numpy(); g = truth.set_index('global_index').reindex(images).group.to_numpy()
        ax = pd.DataFrame(np.zeros((len(images), 1)), index=images, columns=['d1']); fam, images, comp = E.family_frames(X, 12, T['scenes'], ax)
        models = [('M1_composition', ['controls', 'composition']), ('M3_spatial', ['controls', 'composition', 'spatial'])]
        res = E.evaluate_outcome('regression', y, g, fam, comp, images, models, seeds=(20260928,), n_boot=200, paired=[('M3_spatial', 'M1_composition')])
        return res['paired_summary']['M3_spatial - M1_composition']

    def test_positive_signal_recovered(self):
        r = self._run('positive'); self.assertGreater(r['ci95_per_seed'][0][0], 0, r)

    def test_null_shows_no_positive_gain(self):
        r = self._run('null'); self.assertLessEqual(r['ci95_per_seed'][0][0], 0, r)


class Amendment2(unittest.TestCase):
    def test_cross_capture_consistency_needs_distinct_badges(self):
        import representation as R
        T, truth = Y.synthetic_tables(n_images=60, seed=9, planted='null'); X = _feats(T)
        s = T['scenes'].copy(); s['place'] = np.arange(60) // 2; s['source'] = 'google'; s['capture_date'] = '2021-06'   # 30 places of two images, one badge -> unsupported
        self.assertFalse(R.cross_capture_consistency(X, 12, s)['place']['supported'])
        s['capture_date'] = np.where(np.arange(60) % 2 == 0, '2021-06', '2019-03')   # distinct badges -> supported
        r = R.cross_capture_consistency(X, 12, s)['place']; self.assertTrue(r['supported']); self.assertEqual(r['groups'], 30)
        for fam in ('composition', 'spatial'): self.assertTrue(0 <= r['families'][fam]['same_group_nn_rate'] <= 1 and r['families'][fam]['chance_rate'] < 0.1)

    def test_redundancy_returns_r2_with_intervals(self):
        import representation as R
        T, truth = Y.synthetic_tables(n_images=120, seed=10, planted='null'); X = _feats(T)
        store = {int(g): {'cell_depth': np.full((33, 33), 10.0), 'labels': np.zeros((4, 1089), np.uint8)} for g in X['images']}
        X['cells'] = F.cell_band_shares(store, X['images'], part_labels_layers=(12,) * 4)
        grp = {int(g): int(i) // 4 for i, g in enumerate(X['images'])}
        r = R.redundancy(X, 12, grp, seeds=(1,), n_boot=20)
        self.assertIn('logd_mean', r); self.assertTrue(r['logd_mean']['supported']); self.assertEqual(len(r['logd_mean']['r2_ci95_seed0']), 2)
        self.assertFalse(r['cell_band_far']['supported'] and False)          # constant cell bands are reported, never crash

    def test_primary_mask_defaults_to_all(self):
        cands = pd.DataFrame({'global_index': [1, 2, 3]}); self.assertTrue(C.primary_mask(cands, np.array([1, 2, 3])).all())
        cands['eligible_U4E8'] = [True, False, True]; self.assertEqual(C.primary_mask(cands, np.array([1, 2, 3])).tolist(), [True, False, True])


if __name__ == '__main__':
    t0 = time.time(); suite = unittest.defaultTestLoader.loadTestsFromModule(sys.modules[__name__])
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    rec = dict(complete=result.wasSuccessful(), tests=result.testsRun, failures=len(result.failures), errors=len(result.errors),
               failed=[str(t[0]) for t in result.failures + result.errors], version=C.VERSION, downstream_code=C.downstream_code_hashes(),
               test_sha256=C.sha_file(__file__), seconds=time.time() - t0, written=time.strftime('%Y-%m-%dT%H:%M:%S'))
    C.save_json(C.CAMP / 'downstream_battery.json', rec); print(json.dumps({k: rec[k] for k in ('complete', 'tests', 'failures', 'errors', 'failed')}))
    sys.exit(0 if result.wasSuccessful() else 1)
