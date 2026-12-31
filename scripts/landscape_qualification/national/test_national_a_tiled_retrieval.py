"""Bounded synthetic checks for fixed tiled retrieval mechanics."""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
spec = importlib.util.spec_from_file_location("national_a_tiled_retrieval", HERE / "national_a_tiled_retrieval.py")
t = importlib.util.module_from_spec(spec)
spec.loader.exec_module(t)


class Fixture:
    def __init__(self):
        self.ids = np.arange(100, 110, dtype=np.int64)
        self.n = len(self.ids)
        self.meta = {
            "capture_e": np.array([0, 60_000, 100_000, 100_001, 101_000,
                                   149_999, 150_000, 200_000, 201_000, 250_000], float),
            "capture_n": np.zeros(10, float),
            "group_id": np.array([1, 2, 3, 3, 4, 5, 6, 7, 8, 1], np.int64),
            "source_code": np.zeros(10, np.int8),
        }
        self.family = np.zeros(10, np.int8)
        self.support = np.ones(10, bool)
        self.donors = np.full(10, 3, np.int32)
        self.cell = np.column_stack((np.floor(self.meta["capture_e"] / 1000).astype(int),
                                     np.floor(self.meta["capture_n"] / 1000).astype(int)))
        self.tiles = np.column_stack((np.floor(self.meta["capture_e"] / t.TILE).astype(int),
                                      np.floor(self.meta["capture_n"] / t.TILE).astype(int)))
        self._tile_group_cache = {}
        self.bank = np.zeros((10, t.DIM), np.float32)
        self.bank[:, 0] = np.array([0, 0.01, 0.10, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08])
        self.mean500 = self.bank.astype(np.float64).copy()
        self.mean500[2, 0] = 0.1000000001
        self.bank_rows = np.arange(10)

    vector = t.Data.vector
    reference_rows = t.Data.reference_rows


def test_rectangle_boundary_and_crossing():
    assert t.tile_relation(0, 0, 0, 0) == "inside"
    assert t.tile_relation(0, 0, 1, 0) == "crossing"
    assert t.tile_relation(0, 0, 2, 0) == "outside"  # boundary equality is eligible
    assert t.tile_relation(0, 0, 3, 0) == "outside"
    assert t.tile_relation(0, 0, -3, 0) == "outside"


def test_search_exact_crossing_group_and_global_diversity():
    data = Fixture()
    for channel in t.CHANNELS:
        found = t.search_one(data, 0, channel, 0, indexes={})
        truth = t.old.exact_full_reference(data, 0, channel, 0, block=2)
        assert found["raw"].tolist() == truth["raw"].tolist()
        assert found["diverse"].tolist() == truth["diverse"].tolist()
        assert 1 not in found["raw"]  # 60 km excluded
        assert 9 not in found["raw"]  # same recorded group excluded
        assert 3 in found["raw"] and 2 in found["raw"]  # equality at 100 km eligible
        assert not ({2, 3} <= set(found["diverse"].tolist()))  # one group
        assert found["boundary_exact_refs"] > 0
        assert found["ann_candidates"] == 0
        assert found["raw_shortfall"] == 1
    assert len(data._tile_group_cache) == 2


def test_ann_candidate_proxy_reranks_in_float64(monkeypatch):
    import faiss

    data = Fixture()
    # Move every eligible row into one exterior tile while retaining distinct groups.
    data.meta["capture_e"][2:9] = 200_000 + np.arange(7) * 1000
    data.tiles = np.column_stack((np.floor(data.meta["capture_e"] / t.TILE).astype(int),
                                  np.zeros(data.n, int)))
    data.cell = np.column_stack((np.floor(data.meta["capture_e"] / 1000).astype(int),
                                 np.zeros(data.n, int)))
    data.meta["group_id"][2:9] = np.arange(10, 17)
    data.mean500[2, 0] = .1000000002
    data.mean500[3, 0] = .1000000001
    monkeypatch.setattr(t, "EXACT_TILE", 2)
    key = (4, 0)
    rows = t.tile_groups(data, "context500", 0)[key]
    base = faiss.IndexHNSWFlat(t.DIM, 8, faiss.METRIC_L2)
    index = faiss.IndexIDMap2(base)
    index.add_with_ids(np.ascontiguousarray(data.vector("context500", rows).astype(np.float32)), rows)
    found = t.search_one(data, 0, "context500", 0, {("context500", 0, key): index})
    # The proxy collapses these values to one float32 number; final order uses float64.
    assert found["raw"].tolist().index(3) < found["raw"].tolist().index(2)
    assert found["ann_candidates"] > 0
    assert found["tile_records"]
