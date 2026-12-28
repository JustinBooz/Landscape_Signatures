import numpy as np
import pytest

from scripts.landscape_qualification.national import e3_feasibility_benchmark as e3


def test_m0_and_m1_known_answers_and_unseen_category_fallback():
    xy = np.array([[0., 0.], [1., 0.], [2., 0.], [3., 0.]])
    y = np.array([[0., 1.], [2., 3.], [10., 11.], [14., 15.]])
    cat = np.array([0, 0, 1, 1])
    evxy = np.array([[4., 0.], [5., 0.]])
    evcat = np.array([1, 9])
    p0, edf0, _ = e3.fit_predict("M0", xy, y, cat, evxy, evcat)
    np.testing.assert_allclose(p0, np.tile(y.mean(axis=0), (2, 1)))
    assert edf0 == 1
    p1, edf1, unseen = e3.fit_predict("M1", xy, y, cat, evxy, evcat)
    np.testing.assert_allclose(p1[0], y[cat == 1].mean(axis=0))
    np.testing.assert_allclose(p1[1], y.mean(axis=0))
    assert edf1 == 2 and unseen == 1


def test_evaluation_targets_do_not_change_any_training_fit():
    xy = np.array([[0., 0.], [1., 0.], [0., 1.], [1., 1.], [2., 0.], [2., 1.]])
    train = np.array([0, 1, 2, 3])
    ev = np.array([4, 5])
    y = np.column_stack((xy[:, 0] + 2 * xy[:, 1], xy[:, 0] - xy[:, 1]))
    cat = np.array([0, 0, 1, 1, 7, 7])
    before, _, _ = e3.fit_predict("M4", xy[train], y[train], cat[train], xy[ev], cat[ev], capacity=2, ridge=1.0, seed=17)
    changed = y.copy()
    changed[ev] += 10000
    after, _, _ = e3.fit_predict("M4", xy[train], changed[train], cat[train], xy[ev], cat[ev], capacity=2, ridge=1.0, seed=17)
    np.testing.assert_array_equal(before, after)


def test_hard_soft_comparison_uses_identical_fold_training_support_points():
    xy = np.array([[0., 0.], [1., 0.], [0., 1.], [1., 1.], [4., 0.], [4., 1.]])
    centers_hard = e3._centers(xy, 3, 31)
    centers_soft = e3._centers(xy, 3, 31)
    np.testing.assert_array_equal(centers_hard, centers_soft)
    hard = e3._features(xy, centers_hard, "hard", 1.5)
    soft = e3._features(xy, centers_soft, "soft", 1.5)
    assert hard.shape == soft.shape == (len(xy), 3)
    np.testing.assert_array_equal(hard.sum(axis=1), np.ones(len(xy)))
    np.testing.assert_allclose(soft.sum(axis=1), 1.0)


def test_spatial_fold_buffer_excludes_neighboring_training_cells():
    from scipy.spatial import cKDTree
    xy = np.array([[2483.5 + i, 1072.5] for i in range(0, 100, 5)])
    folds = e3.block_ids(xy)
    exercised = 0
    # For whichever fold has support, no retained training point is within the
    # exact 2 km neighborhood of an evaluation point.
    for fold in range(e3.OUTER_FOLDS):
        tr, te = e3.buffered_masks(xy, folds, fold)
        if te.any() and tr.any():
            exercised += 1
            assert not (tr & te).any()
            distance, _ = cKDTree(xy[te]).query(xy[tr], k=1)
            assert np.min(distance) >= e3.BUFFER_KM
    assert exercised == e3.OUTER_FOLDS


def test_candidate_selection_pools_both_inner_folds():
    grid = [(8, 0.1), (16, 0.1)]
    fold_rows = {
        grid[0]: [(0.1 * e3.D, 1), (0.9 * e3.D, 1)],
        grid[1]: [(0.4 * e3.D, 1), (0.4 * e3.D, 1)],
    }
    curve, chosen = e3.pooled_candidate_curve(grid, fold_rows, expected_folds=2)
    assert chosen == grid[1]
    np.testing.assert_allclose([r["pooled_inner_mse"] for r in curve], [0.5, 0.4])
    with np.testing.assert_raises(ValueError):
        e3.pooled_candidate_curve(grid, {grid[0]: fold_rows[grid[0]]}, expected_folds=2)


def test_m4_joint_additive_fit_recovers_known_field_and_type_effect():
    ztr = np.array([[i % 3, i // 3] for i in range(12)], dtype=np.float64)
    cat = np.array([0, 0, 1, 1] * 3)
    y = np.column_stack((2 + 3*ztr[:, 0] - ztr[:, 1] + (cat == 1)*4,
                         -1 + ztr[:, 0] + 2*ztr[:, 1] - (cat == 1)*5))
    zev = np.array([[2.5, 3.], [3.5, 2.]])
    ceval = np.array([1, 9])  # unseen type gets the training-prevalence mean effect
    pred, edf, unseen = e3._m4_fit_predict(ztr, zev, cat, ceval, y, lam=0.0)
    expected_seen = np.array([2 + 3*2.5 - 3 + 4, -1 + 2.5 + 6 - 5])
    # The unseen label gets the 50/50 training-prevalence weighted type effect.
    expected_unseen = np.array([2 + 3*3.5 - 2 + 2, -1 + 3.5 + 4 - 2.5])
    np.testing.assert_allclose(pred[0], expected_seen, atol=1e-10)
    np.testing.assert_allclose(pred[1], expected_unseen, atol=1e-10)
    assert edf == 4.0 and unseen == 1


def test_m4_unseen_effect_is_invariant_to_official_category_label_permutation():
    ztr = np.array([[i % 3, i // 3] for i in range(12)], dtype=np.float64)
    cat = np.array([0, 0, 1, 1] * 3)
    y = np.column_stack((2 + 3*ztr[:, 0] - ztr[:, 1] + (cat == 1)*4,
                         -1 + ztr[:, 0] + 2*ztr[:, 1] - (cat == 1)*5))
    zev = np.array([[2.5, 3.]])
    p1, _, _ = e3._m4_fit_predict(ztr, zev, cat, np.array([999]), y, lam=0.3)
    permuted = np.where(cat == 0, 50, 10)
    p2, _, _ = e3._m4_fit_predict(ztr, zev, permuted, np.array([-88]), y, lam=0.3)
    np.testing.assert_allclose(p1, p2, rtol=1e-11, atol=1e-11)


def test_cli_plan_never_reads_target_values(tmp_path, capsys):
    assert e3.main(["--plan", "--fields", str(tmp_path / "absent"), "--membership", str(tmp_path / "missing.npz")]) == 0
    out = capsys.readouterr().out
    assert "prior globally fit target" in out
    assert "3 outer x 2 complete inner folds" in out


def test_candidate_selection_rejects_nonfinite_or_negative_errors():
    key = (8, 0.1)
    for bad in (np.nan, np.inf, -1.0):
        with pytest.raises(ValueError, match="candidate squared error"):
            e3.pooled_candidate_curve([key], {key: [(bad, 1), (1.0, 1)]}, 2)


def test_actual_admission_refusal_does_not_open_or_create_outputs(tmp_path, monkeypatch):
    monkeypatch.setattr(e3, "load_inputs", lambda *_: pytest.fail("outcomes opened"))
    dest = tmp_path / "refused"
    with pytest.raises(SystemExit, match="exact root admission"):
        e3.main(["--run", "--out", str(dest)])
    assert not dest.exists()


def test_source_hash_mismatch_stops_before_loading_outcomes(tmp_path, monkeypatch):
    fields = tmp_path / "fields"
    fields.mkdir()
    sizes = {}
    for name in e3.EXPECTED_SIZES:
        f = fields / name
        f.write_bytes(b"fixture")
        sizes[name] = f.stat().st_size
    monkeypatch.setattr(e3, "EXPECTED_SIZES", sizes)
    monkeypatch.setattr(e3, "load_inputs", lambda *_: pytest.fail("outcomes opened"))
    with pytest.raises(SystemExit, match="accepted STL receipt hashes"):
        e3.main(["--run", "--admit", e3.ADMISSION, "--fields", str(fields),
                 "--membership", str(fields / "membership.npz"), "--out", str(tmp_path / "run")])
    assert not (tmp_path / "run/result.json").exists()


def test_output_cap_refuses_before_atomic_publication(tmp_path, monkeypatch):
    monkeypatch.setattr(e3, "OUTPUT_CAP", 16)
    with pytest.raises(ValueError, match="output exceeds"):
        e3.atomic_json(tmp_path / "result.json", {"message": "x" * 40})
    assert not list(tmp_path.iterdir())


def test_spatial_effective_dimension_includes_fitted_intercept():
    xy = np.array([[i, j] for i in range(4) for j in range(3)], dtype=float)
    y = np.full((len(xy), 2), 3.0)
    cat = np.zeros(len(xy), dtype=int)
    pred, edf, _ = e3.fit_predict("M3", xy, y, cat, xy, cat, capacity=2, ridge=1.0)
    np.testing.assert_allclose(pred, y)
    assert 1 < edf <= 2
