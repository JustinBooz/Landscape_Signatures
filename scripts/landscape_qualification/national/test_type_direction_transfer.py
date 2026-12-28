import numpy as np
import pytest

from scripts.landscape_qualification.national import type_direction_transfer as e1


def test_projection_energy_known_answer_captures_axis_and_rejects_orthogonal_axis():
    basis = np.array([[1.], [0.]])
    mean = np.array([2., 3.])
    assert e1._energy(np.array([[5., 3.]]), mean, basis) == pytest.approx(9.)
    assert e1._energy(np.array([[2., 8.]]), mean, basis) == pytest.approx(0.)
    assert e1._residual_energy(np.array([[5., 3.]]), mean, basis) == pytest.approx(0.)
    assert e1._residual_energy(np.array([[2., 8.]]), mean, basis) == pytest.approx(25.)


def test_rank_deficient_maximum_keeps_lower_rank_basis_available():
    x = np.array([[i, 2*i, 0.] for i in range(10)], dtype=float)
    basis, mean, meta = e1._basis(x, 8)
    assert meta["numerical_rank"] == 1
    assert basis.shape == (3, 3)  # directions retained; support is assessed per requested k
    assert e1._support_reason(10, 2, 2, 2, meta["numerical_rank"], 1) == []
    assert e1._support_reason(10, 2, 2, 2, meta["numerical_rank"], 4) == ["numerical_rank_below_requested_rank"]


def test_integrated_transfer_uses_type_training_mean_and_keeps_lower_supported_rank(monkeypatch):
    # Two types have different training means (dimension 2) and orthogonal
    # within-type directions (dimensions 0 and 1). Fold helper is replaced only
    # to make this compact synthetic fixture deterministic; all production
    # projections and aggregation run through transfer_diagnostic.
    rows = []
    for category in range(2):
        for i in range(70):
            y = np.zeros(256)
            t = float(i - 34.5)
            y[category] = t
            y[2] = category * 1000.0
            xy = [20.0 * i, 30.0 * category]
            rows.append((xy, y, category))
    xy = np.array([r[0] for r in rows])
    y = np.array([r[1] for r in rows])
    labels = np.array([r[2] for r in rows])
    n = len(y)
    # Each fold holds out two rows per type at distinct 20-km coordinates.
    def masks(_xy, _blocks, fold, _buffer):
        te = np.zeros(n, dtype=bool)
        for cat in range(2):
            te[cat*70 + fold*2:cat*70 + fold*2 + 2] = True
        return ~te, te
    monkeypatch.setattr(e1.e3, "block_ids", lambda _xy: np.zeros(n, dtype=int))
    monkeypatch.setattr(e1.e3, "buffered_masks", masks)

    out = e1.transfer_diagnostic(xy, y, labels, ["a", "b"])
    rank1 = [r for r in out["type_fold_rank_records"] if r["rank"] == 1]
    a0 = next(r for r in rank1 if r["category"] == 0 and r["fold"] == 0)
    assert a0["supported"] is True
    assert a0["train_cells"] == 68 and a0["supported_test_cells"] == 2
    # Type-A training mean, not the pooled national mean, is the shared center.
    assert a0["local_projection_energy"] > a0["pooled_projection_energy"]
    assert a0["local_projection_energy"] == pytest.approx(a0["total_test_energy"])
    assert a0["pooled_projection_energy"] < a0["local_projection_energy"] * 1e-5
    assert all(len(r["test_block_energy_sums"]) == 2 for r in rank1)
    rank4 = [r for r in out["type_fold_rank_records"] if r["rank"] == 4]
    assert all(not r["supported"] and "numerical_rank_below_requested_rank" in r["reason"] for r in rank4)


def test_aggregate_pools_supported_folds_then_equal_weights_types_with_coverage():
    rows = [
        dict(fold=0, category=0, numerator_local=1., numerator_pooled=2., denominator=10.),
        dict(fold=1, category=0, numerator_local=9., numerator_pooled=8., denominator=90.),
        dict(fold=0, category=1, numerator_local=4., numerator_pooled=2., denominator=10.),
    ]
    out = e1.aggregate_energy(rows, ["a", "b"], folds=2)
    assert out["pooled_local_fraction"] == pytest.approx(14/110)
    assert out["pooled_national_fraction"] == pytest.approx(12/110)
    assert out["pooled_local_minus_pooled_energy"] == pytest.approx(2.)
    assert out["pooled_local_minus_pooled_fraction"] == pytest.approx(2/110)
    # Type A pools both folds to .1; type B has supported-fold fraction .4.
    assert out["equal_type_supported_local_fraction"] == pytest.approx(.25)
    assert out["equal_type_supported_count"] == 2
    assert out["equal_type_coverage_by_type"] == {"0": 2, "1": 1}
    assert out["equal_type_complete_all_folds_count"] == 1
    assert out["equal_type_complete_all_folds_local_fraction"] == pytest.approx(.1)
    assert [r["supported_types"] for r in out["fold_sums"]] == [2, 1]


def test_cli_plan_is_read_free_and_run_requires_root_token(tmp_path, monkeypatch, capsys):
    assert e1.main(["--plan", "--fields", str(tmp_path / "absent"), "--membership", str(tmp_path / "missing.npz")]) == 0
    out = capsys.readouterr().out
    assert "actual_reads_enabled_by_default" in out
    with pytest.raises(SystemExit, match="exact root admission"):
        e1.main(["--run", "--out", str(tmp_path / "refused")])
    assert not (tmp_path / "refused").exists()
