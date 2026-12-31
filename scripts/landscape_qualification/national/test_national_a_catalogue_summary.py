"""Synthetic search-chunk accounting and fail-closed binding checks."""
from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).parent
spec = importlib.util.spec_from_file_location("national_a_catalogue_summary", HERE / "national_a_catalogue_summary.py")
import sys
sys.path.insert(0, str(HERE))
s = importlib.util.module_from_spec(spec)
spec.loader.exec_module(s)
r = s.retrieval


class Fixture:
    def __init__(self, root):
        self.root = root
        self.ids = np.arange(10, 14, dtype=np.int64)
        self.n = 4
        self.binding = {"anchor_ids_sha256": hashlib.sha256(self.ids.tobytes()).hexdigest()}
        self.binding_sha = "materialized-fixture"
        self.meta = {"capture_id": self.ids, "capture_e": np.arange(4, dtype=float) * 150_000,
                     "capture_n": np.zeros(4), "group_id": np.arange(1, 5, dtype=np.int64),
                     "source_code": np.array([0, 1, 2, 3], np.int8),
                     "capture_track": np.array([0, 0, 1, 2], np.int8),
                     "supported": np.ones((4, 4), bool),
                     "donor_count": np.full((4, 4), 10, np.int32)}
        self.family = r.family(self.meta["source_code"])
        self.support = np.ones(4, bool)
        self.donors = np.full(4, 10, np.int32)
        self.cell = np.column_stack((np.floor(self.meta["capture_e"] / 1000).astype(int),
                                     np.zeros(4, int)))


def fixture(tmp_path):
    materialized = tmp_path / "materialized"
    materialized.mkdir(parents=True)
    data = Fixture(materialized)
    (materialized / "bank.npy").write_bytes(b"metadata-identity-only")
    (materialized / "means_500.npy").write_bytes(b"metadata-identity-only")
    data.mean500_identity = r.file_identity(materialized / "means_500.npy")
    (materialized / "bank_receipt.json").write_text(json.dumps({
        "status": "complete", "binding_sha256": data.binding_sha,
        "bank_identity": r.file_identity(materialized / "bank.npy"), "bank_sha256": "fixture-sha"}))
    root = tmp_path / "retrieval"
    (root / "search_chunks").mkdir(parents=True)
    panel_ids = data.ids.copy()
    panel = {"binding_sha256": data.binding_sha, "protocol_sha256": r.sha256(r.PROTOCOL),
             "panel_ids": panel_ids.tolist(),
             "panel_ids_sha256": hashlib.sha256(panel_ids.tobytes()).hexdigest()}
    (root / "panel.json").write_text(json.dumps(panel))
    qualification = {"admitted": True, "binding_sha256": data.binding_sha,
                     "panel_ids_sha256": panel["panel_ids_sha256"], "index_hashes": {"fixture": "hash"}}
    (root / "qualification.json").write_text(json.dumps(qualification))
    run = {"schema": "national_a_search_run/1", "binding_sha256": data.binding_sha,
           "anchor_ids_sha256": data.binding["anchor_ids_sha256"],
           "panel_ids_sha256": panel["panel_ids_sha256"],
           "qualification_sha256": r.sha256(root / "qualification.json"),
           "query_chunk_size": 2, "query_count": 4, "chunk_count": 2}
    (root / "search_run.json").write_text(json.dumps(run))
    for chunk in range(2):
        span = r.search_chunk_binding(data, chunk, 2)
        records = []
        for row in range(span["start"], span["stop"]):
            for channel in s.CHANNELS:
                for provider_index, provider in enumerate(r.FAMILIES):
                    partners = sorted((i for i in range(data.n) if i != row and data.family[i] == provider_index),
                                      key=lambda i: (abs(i - row), int(data.ids[i])))
                    distances = [float(abs(i - row)) for i in partners]
                    for kind in s.LISTS:
                        records.append({"query_id": int(data.ids[row]), "channel": channel,
                                        "target_family": provider, "list": kind,
                                        "query_source_code": int(data.meta["source_code"][row]),
                                        "query_track": int(data.meta["capture_track"][row]),
                                        "support_label": 1, "partner_ids": data.ids[partners].tolist(),
                                        "partner_source_codes": data.meta["source_code"][partners].tolist(),
                                        "exact_l2": distances, "list_shortfall": 8 - len(partners),
                                        "control_censored": False, "energy_distance": None})
        payload = {"schema": "national_a_search_chunk/1", "binding_sha256": data.binding_sha,
                   "panel_ids_sha256": panel["panel_ids_sha256"],
                   "qualification_sha256": run["qualification_sha256"], **span, "records": records}
        (root / "search_chunks" / f"chunk_{chunk:06d}.json").write_text(json.dumps(payload))
    return data, root


def test_streaming_summary_counts_and_overlap(tmp_path):
    data, root = fixture(tmp_path)
    summary = s.summarize(data, root)
    assert summary["anchor_count"] == 4
    assert summary["query_coverage"]["local"]["unique_query_captures"] == 4
    assert summary["query_coverage"]["context500"]["unique_query_captures"] == 4
    assert summary["incoming_concentration"]["local_raw"]["match_entries"] == 12
    assert summary["incoming_concentration"]["context500_diverse"]["unique_partner_captures"] == 4
    assert summary["local_context_list_overlap"]["raw"]["comparisons"] == 12
    assert summary["local_context_list_overlap"]["raw"]["pooled_jaccard"] == 1.0
    assert summary["energy_distance"] == "uncomputed"


def test_missing_and_duplicate_records_fail_closed(tmp_path):
    data, root = fixture(tmp_path)
    first = root / "search_chunks/chunk_000000.json"
    payload = json.loads(first.read_text())
    payload["records"].append(payload["records"][0])
    first.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="duplicate"):
        s.summarize(data, root)
    first.unlink()
    with pytest.raises(ValueError, match="missing"):
        s.summarize(data, root)


def test_span_source_and_mean_identity_fail_closed(tmp_path):
    data, root = fixture(tmp_path)
    first = root / "search_chunks/chunk_000000.json"
    payload = json.loads(first.read_text())
    payload["start"] = 1
    first.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="query span"):
        s.summarize(data, root)
    data, root = fixture(tmp_path / "second")
    (data.root / "means_500.npy").write_bytes(b"changed-identity")
    with pytest.raises(ValueError, match="physical identity"):
        s.summarize(data, root)


def test_unsupported_context_remains_explicit(tmp_path):
    data, root = fixture(tmp_path)
    data.support[1] = False
    data.meta["supported"][1, 2] = False
    first = root / "search_chunks/chunk_000000.json"
    payload = json.loads(first.read_text())
    payload["records"] = [record for record in payload["records"]
                          if not (record["query_id"] == 11 and record["channel"] == "context500")]
    for record in payload["records"]:
        if record["query_id"] == 11:
            record["support_label"] = -1
    first.write_text(json.dumps(payload))
    summary = s.summarize(data, root)
    assert summary["query_coverage"]["local"]["unique_query_captures"] == 4
    assert summary["query_coverage"]["context500"]["unique_query_captures"] == 3
    assert summary["fields"]["500"]["unsupported_anchor_count"] == 1
    assert summary["local_context_list_overlap"]["raw"]["comparisons"] == 9


@pytest.mark.parametrize("bad", [None, "false"])
def test_control_censor_flag_must_be_explicit_boolean(tmp_path, bad):
    data, root = fixture(tmp_path)
    first = root / "search_chunks/chunk_000000.json"
    payload = json.loads(first.read_text())
    if bad is None:
        payload["records"][0].pop("control_censored")
    else:
        payload["records"][0]["control_censored"] = bad
    first.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="explicit boolean"):
        s.summarize(data, root)
