import importlib.util
from pathlib import Path

import numpy as np


SCRIPT = Path(__file__).with_name("type_variance_complete.py")
spec = importlib.util.spec_from_file_location("type_variance_complete", SCRIPT)
tv = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tv)


def _fixture(tmp_path, offset=0.0):
    fields = tmp_path / "fields"
    fields.mkdir(parents=True)
    # Small synthetic lattice; production constants remain 228 x 351.
    tv.GRID_H, tv.GRID_W = 1, 9
    tv.GRID_E0_KM, tv.GRID_N0_KM = 2483, 1072
    # 9 cells: category C has only one cell and must remain in scalar accounting.
    count = np.array([20, 21, 22, 23, 24, 25, 26, 27, 19], np.int32)
    base = np.array([[0, 0], [1, 2], [2, 1], [4, 3], [5, 2], [7, 6],
                     [9, 4], [10, 5], [500, 500]], dtype=np.float32)
    sums = np.zeros((len(count), tv.R), dtype=np.float32)
    sums[:, :2] = (base + offset) * count[:, None]
    np.save(fields / "count.npy", count)
    np.save(fields / "sums.npy", sums)
    np.savez(fields / "lattice.npz", eigenvalues=np.ones(tv.R, np.float64), H=1, W=9, E0=2483, N0=1072)
    # bits 0..2 categories; bit 63 is coverage. One overlap and one unknown.
    bits = np.array([(1 << 63) | 1, (1 << 63) | 1, (1 << 63) | 2,
                     (1 << 63) | 2, (1 << 63) | 4, (1 << 63) | 1,
                     (1 << 63) | 2 | 4, 0, (1 << 63) | 4], dtype=np.uint64)
    membership = tmp_path / "membership.npz"
    np.savez(membership, cell_bits=bits, categories=np.array(["A", "B", "small-C"], dtype=object), H=1, W=len(bits))
    return fields, membership


def test_small_category_is_in_scalar_decomposition_and_overlap_unknown_excluded(tmp_path):
    fields, membership = _fixture(tmp_path)
    out = tv.calculate(fields, membership, "synthetic")
    area = out["weights"]["area"]
    image_count = out["weights"]["image_count"]
    assert area["n_cells"] == image_count["n_cells"] == 6
    assert area["category_cells"] == [3, 2, 1]  # C has one cell; still included
    assert area["excluded"]["overlap"] == 1
    assert area["excluded"]["unknown_or_uncovered"] == 1
    assert area["excluded"]["under_20_images"] == 1
    assert area["between_ss"] > 0 and area["within_ss"] > 0
    assert image_count["weight_sum"] > area["weight_sum"]
    for result in (area, image_count):
        assert result["identity_rel_error"] <= tv.TOL
        assert np.isclose(result["total_ss"], result["between_ss"] + result["within_ss"], rtol=tv.TOL)
    X = np.zeros((6, tv.R), np.float64)
    X[:, :2] = np.array([[0, 0], [1, 2], [2, 1], [4, 3], [5, 2], [7, 6]])
    labels = np.array([0, 0, 1, 1, 2, 0])
    oracle = tv._weighted_sums(X, labels, np.ones(6), 3)
    assert np.isclose(area["total_ss"], oracle["total_ss"])
    assert np.isclose(area["between_ss"], oracle["between_ss"])
    assert np.isclose(area["within_ss"], oracle["within_ss"])


def test_overlap_is_not_silently_assigned_to_first_category(tmp_path):
    fields, membership = _fixture(tmp_path)
    out = tv.calculate(fields, membership, "synthetic")["weights"]["area"]
    assert out["n_cells"] == 6
    assert sum(out["category_cells"]) == 6  # overlapping row contributes to none


def test_constant_target_has_closed_zero_decomposition(tmp_path):
    fields, membership = _fixture(tmp_path)
    count = np.load(fields / "count.npy")
    sums = np.load(fields / "sums.npy")
    sums[:] = 7.0 * count[:, None]
    np.save(fields / "sums.npy", sums)
    out = tv.calculate(fields, membership, "synthetic")["weights"]
    for result in out.values():
        assert result["zero_variance"] is True
        assert result["total_ss"] == result["between_ss"] == result["within_ss"] == 0.0
        assert result["within_share"] is None and result["between_share"] is None


def test_translation_invariance_of_weighted_decomposition(tmp_path):
    f1, m1 = _fixture(tmp_path / "a", offset=0.0)
    f2, m2 = _fixture(tmp_path / "b", offset=10000.0)
    a = tv.calculate(f1, m1, "synthetic")["weights"]
    b = tv.calculate(f2, m2, "synthetic")["weights"]
    for mode in ("area", "image_count"):
        for key in ("total_ss", "between_ss", "within_ss", "within_share", "between_share"):
            assert np.isclose(a[mode][key], b[mode][key], rtol=2e-11, atol=2e-11)


def test_nonfinite_eigenvalue_is_refused_before_weighting():
    with np.testing.assert_raises_regex(ValueError, "eigenvalues"):
        tv._stream_one(np.array([20]), np.zeros((1, tv.R), np.float32),
                       np.array([(1 << 63) | 1], np.uint64),
                       np.r_[np.nan, np.ones(tv.R - 1)], ["A"], "area")


def test_nan_identity_error_is_rejected():
    X = np.array([[1e308], [-1e308], [1e308], [-1e308]])
    with np.errstate(over="ignore", invalid="ignore"):
        with np.testing.assert_raises_regex(ArithmeticError, "identity failed"):
            tv._weighted_sums(X, np.array([0, 0, 1, 1]), np.ones(4), 2)
