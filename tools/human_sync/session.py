"""Small append-only session recorder; no devices are opened at import time."""
from __future__ import annotations

import json
import os
import threading
import time
from collections import Counter
from pathlib import Path


class SessionWriter:
    def __init__(self, directory):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=False)
        self._file = (self.directory / "events.jsonl").open("x", buffering=1)
        self._lock = threading.Lock()
        self.counts = Counter()
        self.emit({"kind": "session_start", "host_monotonic_ns": time.monotonic_ns(),
                   "utc_ns": time.time_ns(), "clock": "python_time.monotonic_ns",
                   "clock_info": vars(time.get_clock_info("monotonic"))})

    def emit(self, record):
        line = json.dumps(record, allow_nan=False, separators=(",", ":"))
        with self._lock:
            self._file.write(line + "\n")
            self.counts[record.get("kind", "unknown")] += 1

    def close(self, status, error=None):
        self.emit({"kind": "session_end", "host_monotonic_ns": time.monotonic_ns(),
                   "status": status, "error": error})
        with self._lock:
            self._file.flush()
            os.fsync(self._file.fileno())
            self._file.close()
        (self.directory / "receipt.json").write_text(json.dumps({
            "status": status, "error": error, "counts": dict(self.counts),
            "physical_timing_validated": False,
        }, indent=2) + "\n")


def export_common_clock(directory):
    """Export separate raw and common-time columns; source data remains immutable."""
    from .clock import affine_receipt_fit, interpolate_aria
    directory = Path(directory)
    records = [json.loads(line) for line in (directory / "events.jsonl").open()]
    dsi = [r for r in records if r.get("kind") == "dsi_sample"]
    aria = [r for r in records if r.get("kind") == "aria_sample"]
    anchors = [r for r in records if r.get("kind") == "aria_clock" and r.get("valid")]
    report = {"clock": "host_monotonic_ns", "physical_timing_validated": False}
    if not dsi or not aria or len(anchors) < 2:
        raise ValueError("Need DSI samples, Aria samples and valid Aria TICSync anchors")
    if len({r.get("connection_id") for r in dsi}) > 1:
        raise ValueError("Multiple DSI connections must be exported as separate sessions")
    if any(r.get("packet_sequence_status") in ("gap", "backward_or_restart", "duplicate")
           for r in records if r.get("kind", "").startswith("dsi_")
           and "packet_sequence_status" in r):
        raise ValueError("DSI sequence discontinuity: preserve raw data and inspect before export")
    dsi_time, report["dsi"] = affine_receipt_fit(
        [r["device_time_raw"] for r in dsi], [r["host_receipt_ns"] for r in dsi])
    aria_time, supported = interpolate_aria(
        [r["device_time_ns"] for r in aria],
        [r["device_time_ns"] for r in anchors],
        [r["host_monotonic_ns"] for r in anchors])
    report["aria"] = {"method": "sdk_ticsync_anchor_interpolation",
                      "anchor_count": len(anchors), "sample_count": len(aria),
                      "unanchored_samples": int((~supported).sum())}
    result = []
    for r, t in zip(dsi, dsi_time):
        result.append({**r, "common_host_ns": int(t),
                       "time_basis": "software_fit_to_host_receipts_offset_uncalibrated"})
    for r, t, ok in zip(aria, aria_time, supported):
        result.append({**r, "common_host_ns": int(t) if ok else None,
                       "time_basis": "sdk_ticsync" if ok else "outside_ticsync_support"})
    for r in records:
        if r.get("kind") == "marker":
            result.append({**r, "common_host_ns": r["host_monotonic_ns"],
                           "time_basis": "host_software_event"})
    destination = directory / "common_clock.jsonl"
    with destination.open("x") as f:
        for r in sorted(result, key=lambda r: r["common_host_ns"] if r["common_host_ns"] is not None else 2**63):
            f.write(json.dumps(r, allow_nan=False) + "\n")
    (directory / "clock_report.json").write_text(json.dumps(report, indent=2) + "\n")
    return report
