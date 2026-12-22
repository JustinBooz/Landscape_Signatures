import importlib.util
from pathlib import Path
import numpy as np
import shapely

spec = importlib.util.spec_from_file_location("zug_inventory", Path(__file__).with_name("inventory.py"))
inventory = importlib.util.module_from_spec(spec)
spec.loader.exec_module(inventory)


def test_provider_id_preserves_google_underscores_and_sequence_views():
    assert inventory.provider_identity("google", "unified_mjN8QE_Xs95HO04ntzfcig_0_180", "img1") == ("google", "mjN8QE_Xs95HO04ntzfcig")
    assert inventory.provider_identity("mapillary_sequence", "unified_123_456_seq", "img1") == ("mapillary", "123")
    assert inventory.provider_identity("mapillary_sequence", "unified_123_456_seq", "img2") == ("mapillary", "456")
    assert inventory.provider_identity("apple", "unified_123_face0_face2", "img1") == ("apple", "123")


def test_overlap_boundary_and_uncovered_are_distinct():
    points = shapely.points([0.5, 1.5, 2.5, 4, 1], [0.5] * 5)
    bits = inventory.membership_bits(points, [shapely.box(0, 0, 2, 1), shapely.box(1, 0, 3, 1)])
    np.testing.assert_array_equal(bits, [1, 3, 2, 0, 3])
