"""Synthetic-only checks for the unsupported local-query qualification gate."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent))
import national_a_unsupported_recall as u


class FakeData:
    def __init__(self, root: Path):
        self.root = root
        self.binding_sha = "synthetic-binding"
        self.ids = np.array([100, 101, 200, 201, 300, 301, 400, 401], np.int64)
        self.n = len(self.ids)
        self.support = np.array([False, True] * 4)
        self.meta = {"source_code": np.repeat(np.arange(4), 2).astype(np.int8),
                     "capture_e": np.arange(8, dtype=float) * 150_000 + 2_000_000,
                     "capture_n": np.zeros(8, float) + 1_200_000,
                     "group_id": np.arange(1, 9, dtype=np.int64)}
        self.family = u.r.family(self.meta["source_code"])
        self.cell = np.column_stack((np.floor(self.meta["capture_e"] / 1000).astype(np.int32),
                                     np.floor(self.meta["capture_n"] / 1000).astype(np.int32)))
        self.opened = 0

    def open_vectors(self):
        self.opened += 1


def panels(out: Path, data: FakeData) -> tuple[dict, dict]:
    out.mkdir(parents=True)
    original = {"schema": "national_a_panel/1", "binding_sha256": data.binding_sha,
                "panel_ids": [101, 201, 301, 401], "panel_ids_sha256": "original-ids"}
    u.r.atomic_json(out / "panel.json", original)
    ids = np.array([100, 200, 300, 400], np.int64)
    panel = {"schema": "national_a_unsupported_panel/1", "binding_sha256": data.binding_sha,
             "panel_ids": ids.tolist(), "panel_ids_sha256": hashlib.sha256(ids.tobytes()).hexdigest(),
             "original_panel_sha256": u.r.sha256(out / "panel.json"),
             "addendum_sha256": u.r.sha256(u.ADDENDUM), "seed": 20261232,
             "support_label": -1, "no_retrieval_outcomes_existed_at_freeze": True,
             "strata": {str(s): {"available_cells": 1, "available_rows": 1, "selected": 1}
                        for s in range(4)}}
    u.r.atomic_json(out / "unsupported_panel.json", panel)
    return original, panel


def test_panel_rejects_supported_and_overlap(tmp_path):
    data = FakeData(tmp_path)
    original, panel = panels(tmp_path / "retrieval", data)
    checked, rows = u.checked_unsupported_panel(data, tmp_path / "retrieval", original)
    assert rows.tolist() == [0, 2, 4, 6]
    data.support[0] = True
    with pytest.raises(ValueError, match="supported"):
        u.checked_unsupported_panel(data, tmp_path / "retrieval", original)
    data.support[0] = False
    original["panel_ids"].append(100)
    with pytest.raises(ValueError, match="overlap"):
        u.checked_unsupported_panel(data, tmp_path / "retrieval", original)


def test_local_bank_opener_does_not_map_context_vectors(tmp_path, monkeypatch):
    data = FakeData(tmp_path)
    np.save(tmp_path / "bank_ids.npy", data.ids)
    np.save(tmp_path / "bank.npy", np.zeros((data.n, u.r.DIM), np.float32))
    np.save(tmp_path / "means_500.npy", np.zeros((data.n, u.r.DIM), np.float64))
    data.mean500_identity = u.r.file_identity(tmp_path / "means_500.npy")
    u.r.atomic_json(tmp_path / "bank_receipt.json", {
        "status": "complete", "binding_sha256": data.binding_sha,
        "bank_identity": u.r.file_identity(tmp_path / "bank.npy"), "bank_sha256": "synthetic"})
    loaded = []
    actual_load = u.np.load
    def track_load(path, *args, **kwargs):
        loaded.append(Path(path).name)
        return actual_load(path, *args, **kwargs)
    monkeypatch.setattr(u.np, "load", track_load)
    u.open_local_vectors(data)
    assert loaded == ["bank_ids.npy", "bank.npy"]
    assert data.bank_rows.tolist() == list(range(data.n))
    assert data.bank_sha256 == "synthetic"


def test_gates_missing_denominators_and_source_provider_thresholds():
    records = []
    for source in range(4):
        for family in u.r.FAMILIES:
            records.append({"query_source": source, "target_family": family,
                            "raw_recall": 1.0, "diversity_recall": 1.0})
    assert u._gate(records, "raw")["pass"] is True
    records[0]["raw_recall"] = 0.5
    assert u._gate(records, "raw")["pass"] is False
    assert u._gate(records, "raw")["strata"]["source0_Google"]["mean"] == .5
    records[0]["raw_recall"] = None
    gate = u._gate(records, "raw")
    assert gate["missing_exact_denominators"] == 1
    assert gate["strata"]["source0_Google"]["mean"] is None
    assert gate["strata"]["source0_Google"]["missing_exact_denominators"] == 1
    assert gate["strata"]["source0_Google"]["eligible_exact_denominators"] == 0
    assert gate["pass"] is False


def test_qualification_local_only_resume_and_exact_reuse(tmp_path, monkeypatch):
    out = tmp_path / "retrieval"
    data = FakeData(tmp_path)
    original, panel = panels(out, data)
    hashes = {f"{channel}_{family}": "synthetic-index" for channel in ("local", "context500")
              for family in u.r.FAMILIES}
    monkeypatch.setattr(u.r, "Materialized", lambda *a, **k: data)
    monkeypatch.setattr(u.r, "checked_panel", lambda *a, **k: (original, np.array([1, 3, 5, 7])))
    monkeypatch.setattr(u, "checked_index_hashes", lambda *a, **k: hashes)
    bank_binding = {"sha": "synthetic-bank"}
    def open_synthetic_bank(d):
        d.open_vectors()
        d.bank_sha256 = bank_binding["sha"]
        d.bank_identity = {"bytes": 8}
    monkeypatch.setattr(u, "open_local_vectors", open_synthetic_bank)
    monkeypatch.setattr(u.r, "require_faiss", lambda: SimpleNamespace(
        omp_set_num_threads=lambda n: None, read_index=lambda p: object()))
    calls = {"exact": 0, "approx": 0}
    def selection(query, family):
        rows = np.flatnonzero((data.family == family) & (np.arange(data.n) != query))
        return int(rows[0])
    def exact(d, query, channel, f):
        assert channel == "local" and d is data
        calls["exact"] += 1
        row = selection(query, f)
        return {"raw": np.array([row]), "diverse": np.array([row]), "eligible_reference_count": 1}
    def approx(d, query, channel, f, index, *, depths):
        assert channel == "local" and d is data
        calls["approx"] += 1
        row = selection(query, f)
        return {"raw": np.array([row]), "diverse": np.array([row]), "search_depth": depths[0]}
    monkeypatch.setattr(u.r, "exact_full_reference", exact)
    monkeypatch.setattr(u.r, "approximate", approx)
    first = u.qualify(tmp_path, out, threads=1)
    assert first["admitted"] is True and first["comparison_count"] == 12
    assert first["gates"]["local_raw"]["pooled_mean"] == 1.0
    assert first["gates"]["local_diversity"]["pass"] is True
    assert calls == {"exact": 12, "approx": 12}
    assert data.opened == 1
    again = u.qualify(tmp_path, out, threads=1)
    assert again == first and calls == {"exact": 12, "approx": 12}
    retry = u.qualify(tmp_path, out, threads=1, depths=(512, 1024, 4096))
    assert retry["admitted"] is True
    assert calls == {"exact": 12, "approx": 24}
    assert (out / "unsupported_qualification_depths_256_1024_4096.json").exists()
    assert (out / "unsupported_qualification_depths_512_1024_4096.json").exists()
    bank_binding["sha"] = "changed-bank"
    with pytest.raises(ValueError, match="Stale exact-reference part"):
        u.qualify(tmp_path, out, threads=1, depths=(1024, 2048, 4096))


def test_admission_requires_both_matching_receipts(tmp_path, monkeypatch):
    out = tmp_path / "retrieval"
    data = FakeData(tmp_path)
    original_panel, panel = panels(out, data)
    hashes = {f"{channel}_{family}": "index" for channel in ("local", "context500")
              for family in u.r.FAMILIES}
    monkeypatch.setattr(u.r, "index_hashes", lambda *a: hashes)
    original = {"schema": "national_a_recall/1", "admitted": True,
                "binding_sha256": data.binding_sha,
                "panel_ids_sha256": original_panel["panel_ids_sha256"],
                "depths": list(u.r.DEPTHS), "index_hashes": hashes,
                "gates": {key: {"pass": True} for key in
                          ("local_raw", "local_diversity", "context500_raw", "context500_diversity")}}
    supplement = {"schema": u.SCHEMA, "status": "complete", "admitted": True,
                  "binding_sha256": data.binding_sha,
                  "panel_sha256": u.r.sha256(out / "unsupported_panel.json"),
                  "panel_ids_sha256": panel["panel_ids_sha256"],
                  "original_panel_sha256": panel["original_panel_sha256"],
                  "addendum_sha256": panel["addendum_sha256"],
                  "depths": list(u.r.DEPTHS), "index_hashes": hashes,
                  "gates": {"local_raw": {"pass": True}, "local_diversity": {"pass": True}}}
    u.r.atomic_json(out / "qualification.json", original)
    u.r.atomic_json(out / "unsupported_qualification.json", supplement)
    result = u.validate_admission(out, data.binding_sha)
    assert result["unsupported_panel_sha256"] == u.r.sha256(out / "unsupported_panel.json")
    supplement["depths"] = [512, 1024, 4096]
    u.r.atomic_json(out / "unsupported_qualification.json", supplement)
    with pytest.raises(ValueError, match="admission differs"):
        u.validate_admission(out, data.binding_sha)
