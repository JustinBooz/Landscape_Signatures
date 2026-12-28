"""Generated-data checks only; no released E3 source is opened."""
import numpy as np
import pytest

from scripts.landscape_qualification.national import e3_matched_capacity as mc


def test_edf_equals_direct_hat_trace_and_augmented_least_squares():
    rng = np.random.default_rng(18)
    a = rng.normal(size=(85, 42))
    b = rng.normal(size=(9, 42))
    y = rng.normal(size=(85, 3))
    fit = mc.RidgeDesign(a, y, b)
    mu, sd = a.mean(axis=0), a.std(axis=0)
    az = (a-mu)/sd
    bz = (b-mu)/sd
    for edf in mc.EDF_GRID:
        pred, meta = fit.predict(edf)
        lam = meta["lambda"]
        assert lam > 0
        aug_a = np.vstack((np.column_stack((np.ones(len(a)), az)),
                           np.column_stack((np.zeros((a.shape[1], 1)), np.sqrt(lam)*np.eye(a.shape[1])))))
        aug_y = np.vstack((y, np.zeros((a.shape[1], y.shape[1]))))
        coef = np.linalg.lstsq(aug_a, aug_y, rcond=None)[0]
        expected = np.column_stack((np.ones(len(b)), bz)) @ coef
        np.testing.assert_allclose(pred, expected, rtol=1e-10, atol=1e-10)
        hat = np.linalg.solve(aug_a.T@aug_a, np.column_stack((np.ones(len(a)), az)).T)
        trace = np.trace(np.column_stack((np.ones(len(a)), az)) @ hat)
        np.testing.assert_allclose(meta["achieved_edf"], trace, rtol=0, atol=1e-8)
        np.testing.assert_allclose(trace, edf, rtol=0, atol=1e-8)
        assert meta["numerical_rank"] == 42


def test_rank_refusal_including_equal_to_rank_plus_intercept():
    rng = np.random.default_rng(14)
    a = rng.normal(size=(50, 7))
    fit = mc.RidgeDesign(a, rng.normal(size=(50, 2)), a[:3])
    assert fit.rank == 7
    with pytest.raises(ValueError, match="unsupported by training numerical rank"):
        fit.predict(8)
    flat = mc.RidgeDesign(np.ones((50, 40)), rng.normal(size=(50, 2)), np.ones((3, 40)))
    with pytest.raises(ValueError, match="unsupported by training numerical rank"):
        flat.predict(8)


def test_unseen_m1_category_is_training_mean_and_m4_retains_spatial_effect():
    rng = np.random.default_rng(19)
    n = 780
    xy = rng.uniform(0, 200, size=(n, 2))
    cats = np.arange(n) % 39
    target = np.column_stack((xy[:, 0]/10 + cats/2, xy[:, 1]/8-cats/3))
    evxy = np.array([[11.0, 20.0], [170.0, 155.0]])
    unseen = np.array([999, 999])
    m1, count = mc.fit_design("M1", xy, target, cats, evxy, unseen, seed=2)
    p1, _ = m1.predict(8)
    np.testing.assert_allclose(p1, np.tile(target.mean(axis=0), (2, 1)), atol=1e-10)
    assert count == 2
    m4, count = mc.fit_design("M4", xy, target, cats, evxy, unseen, seed=2)
    p4, _ = m4.predict(8)
    assert count == 2
    assert np.linalg.norm(p4[0]-p4[1]) > 1.0


def test_all_model_designs_have_supported_grid_on_generated_data():
    rng = np.random.default_rng(31)
    n = 900
    xy = rng.uniform((2483, 1072), (2800, 1300), size=(n, 2))
    cats = np.arange(n) % 39
    y = rng.normal(size=(n, 4))
    for model in mc.MODELS:
        fit, _ = mc.fit_design(model, xy, y, cats, xy[:10], cats[:10], seed=88)
        for edf in mc.EDF_GRID:
            p, meta = fit.predict(edf)
            assert p.shape == (10, 4)
            assert abs(meta["achieved_edf"]-edf) <= 1e-8


def test_pooled_squared_error_uses_both_folds_and_smaller_edf_tie():
    d = mc.base.D
    rows = {8: [(0.1*d, 1), (0.9*d, 1)],
            16: [(0.4*d, 1), (0.4*d, 1)],
            32: [(0.4*d, 1), (0.4*d, 1)]}
    curve, chosen = mc.pooled_edf_curve(rows)
    assert chosen == 16
    np.testing.assert_allclose([r["pooled_inner_mse"] for r in curve], [0.5, 0.4, 0.4])
    with pytest.raises(ValueError, match="complete valid inner-fold support"):
        mc.pooled_edf_curve({8: rows[8], 16: rows[16], 32: rows[32][:1]})


def test_evaluation_only_response_perturbation_cannot_change_training_config():
    rng = np.random.default_rng(7)
    xy = rng.uniform(0, 200, size=(780, 2))
    cats = np.arange(780) % 39
    y = rng.normal(size=(780, 5))
    train, ev = np.arange(700), np.arange(700, 780)
    before, _ = mc.fit_design("M4", xy[train], y[train], cats[train], xy[ev], cats[ev], seed=91)
    p1, config1 = before.predict(16)
    y[ev] += 10**6
    after, _ = mc.fit_design("M4", xy[train], y[train], cats[train], xy[ev], cats[ev], seed=91)
    p2, config2 = after.predict(16)
    np.testing.assert_array_equal(p1, p2)
    assert config1 == config2


def test_plan_and_admission_do_not_open_sources(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(mc.base, "load_inputs", lambda *_: pytest.fail("outcomes opened"))
    assert mc.main(["--plan", "--fields", str(tmp_path/"absent")]) == 0
    assert "development_only" in capsys.readouterr().out
    with pytest.raises(SystemExit, match="exact root admission"):
        mc.main(["--run", "--out", str(tmp_path/"actual")])
    assert not (tmp_path/"actual").exists()


def test_all_inner_fit_metadata_and_outer_result_counts(monkeypatch):
    n = 1200
    xy = np.column_stack((np.arange(n, dtype=float), np.zeros(n)))
    y = np.ones((n, 2))
    cats = np.arange(n) % 39
    monkeypatch.setattr(mc.base, "block_ids", lambda xy: np.zeros(len(xy), dtype=int))
    def outer_masks(xy, blocks, fold):
        tr = np.zeros(n, bool); tr[:800] = True
        te = ~tr
        return tr, te
    monkeypatch.setattr(mc.base, "buffered_masks", outer_masks)
    monkeypatch.setattr(mc.base, "inner_masks", lambda xy, tr, fold:
                        (np.arange(400, 800), np.arange(400)) if fold == 0 else
                        (np.arange(400), np.arange(400, 800)))
    class FakeDesign:
        def __init__(self, size, directions):
            self.size = size
            self.directions = directions
        def predict(self, edf):
            return np.zeros((self.size, self.directions)), {
                "target_edf": edf, "achieved_edf": float(edf), "lambda": 1.0,
                "numerical_rank": 40, "rank_eigenvalue_tolerance": 1e-9}
    monkeypatch.setattr(mc, "fit_design", lambda model, xtr, ytr, ctr, xev, cev, seed:
                        (FakeDesign(len(xev), ytr.shape[1]), 0))
    result = mc.nested_benchmark(xy, y, cats)
    assert result["fit_count"] == 111
    assert len(result["inner_fits"]) == 72
    assert len([r for r in result["scores"] if r["selection"] == "fixed_edf"]) == 36
    assert len([r for r in result["scores"] if r["selection"] == "baseline"]) == 3
    assert len([r for r in result["scores"] if r["selection"] == "nested_selected"]) == 12
    for r in result["inner_fits"]:
        assert set(("outer_fold", "inner_fold", "model", "target_edf", "achieved_edf",
                    "lambda", "numerical_rank", "rank_eigenvalue_tolerance",
                    "train_cells", "validation_cells", "unseen_category_cells",
                    "squared_error_sum")) <= r.keys()


def test_generated_full_shape_benchmark():
    """Finite operation rehearsal at the admitted population and response shape."""
    rng = np.random.default_rng(62)
    n = 24000
    xy = rng.uniform((2483.5, 1072.5), (2833.5, 1299.5), size=(n, 2))
    cat = np.arange(n) % 39
    # Bounded generated signal; never derived from the released target.
    signal = np.column_stack((np.sin(xy[:, 0]/30), np.cos(xy[:, 1]/25), cat/39))
    y = signal @ rng.normal(size=(3, 256)) + rng.normal(scale=.1, size=(n, 256))
    result = mc.nested_benchmark(xy, y, cat, max_wall_seconds=120)
    assert result["complete"] and result["fit_count"] == 111
    assert len(result["scores"]) == 3*(1+4*3+4)
    assert len(result["selected"]) == 3
    for row in result["scores"]:
        assert np.isfinite(row["mse"])
