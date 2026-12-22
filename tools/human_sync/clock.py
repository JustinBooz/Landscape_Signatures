"""Map recorded device times to the host CLOCK_MONOTONIC timeline.

Aria uses SDK TICSync anchors. DSI uses a regression against TCP receipts;
this is a software clock estimate with uncalibrated transport offset, not a
hardware timestamp measurement. Keep that distinction in all exported files.
"""
from __future__ import annotations

import numpy as np


def affine_receipt_fit(device, host_ns):
    """Fit arbitrary native timestamp units to host seconds without guessing units."""
    x, h = np.asarray(device, dtype=float), np.asarray(host_ns, dtype=np.int64)
    if len(x) < 3 or len(x) != len(h):
        raise ValueError("At least three paired DSI timestamps are required")
    if not np.isfinite(x).all() or np.any(np.diff(x) <= 0):
        raise ValueError("Nonfinite/repeated/reset DSI timestamps: segment the recording first")
    if np.any(np.diff(h) < 0):
        raise ValueError("Host receipt clock went backwards")
    origin_x, origin_h = float(x[0]), int(h[0])
    dx = x - origin_x
    dh = (h - origin_h).astype(float) / 1e9
    slope, intercept = np.linalg.lstsq(np.column_stack([dx, np.ones(len(x))]), dh, rcond=None)[0]
    if not np.isfinite(slope) or slope <= 0:
        raise ValueError("Device timestamp does not define an increasing host timeline")
    fitted = origin_h + np.rint((slope * dx + intercept) * 1e9).astype(np.int64)
    residual = (h - fitted) / 1e6
    info = {
        "method": "affine_native_timestamp_to_host_receipt",
        "absolute_transport_offset_calibrated": False,
        "native_origin": origin_x,
        "host_origin_ns": origin_h,
        "seconds_per_native_unit": float(slope),
        "intercept_seconds": float(intercept),
        "receipt_residual_rms_ms": float(np.sqrt(np.mean(residual**2))),
        "receipt_residual_abs_p95_ms": float(np.quantile(np.abs(residual), .95)),
        "note": "Residuals describe delivery variability, not absolute synchronization accuracy.",
    }
    return fitted, info


def interpolate_aria(device_ns, anchor_device_ns, anchor_host_ns):
    """Interpolate SDK anchor pairs; never silently extrapolate unanchored data."""
    d = np.asarray(device_ns, dtype=np.int64)
    a = np.asarray(anchor_device_ns, dtype=np.int64)
    h = np.asarray(anchor_host_ns, dtype=np.int64)
    if len(a) < 2 or len(a) != len(h):
        raise ValueError("At least two valid Aria TICSync anchor pairs are required")
    if np.any(np.diff(a) <= 0) or np.any(np.diff(h) <= 0):
        raise ValueError("Aria clock reset/nonmonotonic anchors: segment the recording first")
    supported = (d >= a[0]) & (d <= a[-1])
    result = np.zeros(len(d), dtype=np.int64)
    result[supported] = h[0] + np.rint(np.interp(
        (d[supported] - a[0]).astype(float),
        (a - a[0]).astype(float),
        (h - h[0]).astype(float),
    )).astype(np.int64)
    return result, supported
