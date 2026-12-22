"""Selection preserves the frozen boundary and deterministic local scope."""
import numpy as np
import pytest
from local_v3_validation import select_rows


def test_fixed_disjoint_selection_ignores_outer_test():
    train = np.arange(100)
    validation = np.arange(100, 140)
    a, b = select_rows(train, validation, 24, 6)
    aa, bb = select_rows(train, validation, 24, 6)
    np.testing.assert_array_equal(a, aa)
    np.testing.assert_array_equal(b, bb)
    assert len(a) == 24 and len(b) == 6
    assert set(a) <= set(train) and set(b) <= set(validation)
    assert not set(a) & set(b)
    assert np.all(a[:-1] < a[1:]) and np.all(b[:-1] < b[1:])


def test_refuses_insufficient_or_overlapping_rows():
    with pytest.raises(ValueError):
        select_rows(np.arange(10), np.arange(20,30), 24, 6)
    with pytest.raises(ValueError):
        select_rows(np.arange(100), np.arange(90,130), 24, 6)
