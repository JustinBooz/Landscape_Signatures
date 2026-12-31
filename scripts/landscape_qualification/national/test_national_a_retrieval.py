"""Small independent path checks for the native national retrieval engine."""
from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path

import numpy as np
import pytest

MODULE = Path(__file__).with_name("national_a_retrieval.py")
spec = importlib.util.spec_from_file_location("national_a_retrieval", MODULE)
r = importlib.util.module_from_spec(spec)
spec.loader.exec_module(r)


class Fixture:
    def __init__(self):
        self.ids = np.arange(10, 17, dtype=np.int64)
        self.n = len(self.ids)
        self.meta = {
            "capture_id": self.ids,
            "capture_e": np.array([2_600_000, 2_750_000, 2_751_000, 2_800_000,
                                   2_900_000, 2_610_000, 2_820_000], float),
            "capture_n": np.full(7, 1_200_000.0),
            "group_id": np.array([1, 2, 2, 3, 4, 5, 6]),
            "source_code": np.array([0, 1, 2, 3, 0, 0, 3]),
            "capture_track": np.zeros(7, np.int8),
            "supported": np.ones((7, 4), bool),
            "donor_count": np.tile(np.array([8, 9, 10, 11]), (7, 1)),
        }
        self.family = r.family(self.meta["source_code"])
        self.cell = np.column_stack((np.floor(self.meta["capture_e"] / 1000).astype(int),
                                     np.floor(self.meta["capture_n"] / 1000).astype(int)))
        self.support = np.ones(7, bool)
        self.donors = np.full(7, 10, np.int32)
        self.bank = np.zeros((7, r.DIM), np.float32)
        self.bank[:, 0] = np.array([0, 1, 2, 3, 4, 5, 6], np.float32)
        self.bank_rows = np.arange(7)
        self.mean500 = self.bank.astype(np.float64).copy()

    vector = r.Materialized.vector
    reference_rows = r.Materialized.reference_rows


def test_group_distance_and_diversity():
    data = Fixture()
    rows = np.arange(1, 7)
    assert r.eligible(data, 0, rows).tolist() == [True, True, True, True, False, True]
    raw, diverse = r.rank_lists(data, np.array([1, 2, 3, 4]), np.array([.2, .1, .3, .4]))
    assert raw.tolist() == [2, 1, 3, 4]
    assert diverse.tolist() == [2, 3, 4]  # rows 1/2 share recorded group
    assert r.family(np.array([0, 1, 2, 3])).tolist() == [0, 1, 1, 2]


def test_exact_full_reference_uses_original_precision():
    data = Fixture()
    data.mean500[3, 0] = 1.00000001
    data.mean500[6, 0] = 1.00000002
    result = r.exact_full_reference(data, 0, "context500", 2, block=1)
    assert result["raw"].tolist() == [3, 6]
    assert result["eligible_reference_count"] == 2
    assert r.recall(np.array([3]), result["raw"]) == .5
    assert r.recall(np.array([], np.int64), np.array([], np.int64)) is None


def test_panel_is_metadata_only_and_fails_closed(tmp_path, monkeypatch):
    root = tmp_path / "materialized"
    (root / "chunks").mkdir(parents=True)
    (root / "binding.json").write_text(json.dumps({"model": r.MODEL, "axes": r.DIM, "chunk_size": 8}))
    ids = np.arange(10, 18, dtype=np.int64)
    np.save(root / "anchors.npy", ids)
    meta = {
        "capture_id": ids,
        "capture_e": np.arange(8, dtype=float) * 21_000 + 2_600_000,
        "capture_n": np.full(8, 1_200_000.),
        "group_id": np.arange(8, dtype=np.int64),
        "source_code": np.array([0, 0, 1, 1, 2, 2, 3, 3], np.int8),
        "capture_track": np.zeros(8, np.int8),
        "supported": np.ones((8, 4), bool),
        "donor_count": np.tile(np.array([8, 9, 10, 11]), (8, 1)),
    }
    np.savez(root / "chunks/chunk_000000.npz", **meta)
    np.save(root / "means_500.npy", np.zeros((8, r.DIM), np.float64))
    receipt = {"binding_sha256": r.sha256(root / "binding.json"), "start": 0, "stop": 8,
               "rows": 8, "metadata_bytes": (root / "chunks/chunk_000000.npz").stat().st_size,
               "metadata_identity": r.file_identity(root / "chunks/chunk_000000.npz"),
               "metadata_sha256": r.sha256(root / "chunks/chunk_000000.npz"),
               "mean_file_identities": {"500": r.file_identity(root / "means_500.npy")},
               "mean_sha256": {"500": "fixture-payload-sha"},
               "anchor_ids_sha256": __import__("hashlib").sha256(ids.tobytes()).hexdigest()}
    (root / "chunks/chunk_000000.json").write_text(json.dumps(receipt))
    data = r.Materialized(root)
    # The vector bank deliberately does not exist. Panel selection must still work.
    out = tmp_path / "panel.json"
    panel = r.freeze_panel(data, out)
    assert panel["panel_ids"]
    assert len(r.checked_panel(data, out)[1]) == len(panel["panel_ids"])
    np.save(root / "bank_ids.npy", ids)
    np.save(root / "bank.npy", np.zeros((8, r.DIM), np.float32))
    (root / "bank_receipt.json").write_text(json.dumps({
        "status": "complete", "binding_sha256": data.binding_sha,
        "bank_identity": r.file_identity(root / "bank.npy"), "bank_sha256": "fixture-payload-sha"}))
    data.open_vectors()
    replacement = root / "means_500_replacement.npy"
    np.save(replacement, np.zeros((8, r.DIM), np.float64))
    os.replace(replacement, root / "means_500.npy")
    with pytest.raises(ValueError, match="not complete/bound"):
        data.open_vectors()
    altered = json.loads(out.read_text())
    altered["panel_ids"][0] = 999
    out.write_text(json.dumps(altered))
    with pytest.raises(ValueError, match="hash mismatch"):
        r.checked_panel(data, out)
    # Same-size replacement with unchanged ID column must fail on metadata SHA.
    meta["source_code"][0] = 1
    np.savez(root / "chunks/chunk_000000.npz", **meta)
    assert (root / "chunks/chunk_000000.npz").stat().st_size == receipt["metadata_bytes"]
    with pytest.raises(ValueError, match="Metadata receipt"):
        r.Materialized(root)
    # Protected rows are rejected even before any vector payload could open.
    meta["capture_track"][0] = 3
    np.savez(root / "chunks/chunk_000000.npz", **meta)
    receipt["metadata_identity"] = r.file_identity(root / "chunks/chunk_000000.npz")
    receipt["metadata_sha256"] = r.sha256(root / "chunks/chunk_000000.npz")
    (root / "chunks/chunk_000000.json").write_text(json.dumps(receipt))
    with pytest.raises(PermissionError):
        r.Materialized(root)


def test_search_resume_binding_rejects_changed_chunk_size_and_ids(tmp_path):
    data = Fixture()
    data.binding = {"anchor_ids_sha256": "fixture-ids"}
    data.binding_sha = "fixture-binding"
    run_path = tmp_path / "search_run.json"
    panel = {"panel_ids_sha256": "fixture-panel"}
    r.freeze_search_run(data, run_path, panel, "fixture-qualification", 3)
    with pytest.raises(ValueError, match="Search run binding differs"):
        r.freeze_search_run(data, run_path, panel, "fixture-qualification", 2)
    first = r.search_chunk_binding(data, 1, 3)
    receipt = dict(first)
    r.check_search_chunk_binding(receipt, first)
    with pytest.raises(ValueError, match="query span/IDs"):
        r.check_search_chunk_binding(receipt, r.search_chunk_binding(data, 1, 2))
    data.ids[4] = 99
    with pytest.raises(ValueError, match="query span/IDs"):
        r.check_search_chunk_binding(receipt, r.search_chunk_binding(data, 1, 3))


def test_controls_are_seeded_and_support_matched():
    data = Fixture()
    data.support[1] = False
    labels = np.array([0, -1, 0, 0, 0, 0, 0], np.int8)
    pools = r.control_pools(data, labels)
    first = r.controls(data, 0, 2, labels, "local", pools)
    second = r.controls(data, 0, 2, labels, "local", pools)
    assert np.array_equal(first["rows"], second["rows"])
    assert first["available_exact"] == 2 and first["unique"] == 2 and len(first["rows"]) == 32
    assert set(first["rows"].tolist()) == {3, 6}
