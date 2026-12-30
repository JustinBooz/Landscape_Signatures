"""Independent, packet-only numerical check of the two-parent Biel family fixture.

No production geometry, moment, or kernel functions are imported. The input
allowlist is the six fixture files; source archives are deliberately not opened.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np


N = 33
CELL = N * N
BAND_AREA = 4 * math.pi / math.sqrt(3)
FIELDS = ("manifest.json", "raw_packet.npz", "moments_0.npz", "moments_1.npz", "local.json", "pair.json")


def checksum(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def grid():
    """Equi2Pers centers and integrated solid angle of clipped nominal cells."""
    k = np.arange(N)
    u_center = (k + .5) * 2 / N - 1 - .5 / 259
    v_center = -u_center
    uc, vc = np.meshgrid(u_center, v_center)
    az = np.arctan2(-uc.ravel(), 1.)
    el = np.arctan2(vc.ravel(), np.sqrt(1 + uc.ravel() ** 2))
    # Integrate dOmega = du dv / (1+u²+v²)^(3/2), clipped to the
    # common latitude band. This is a separate implementation of the
    # geometric integral using fixed Gauss quadrature, not producer calls.
    roots, weights = np.polynomial.legendre.leggauss(24)
    area = np.empty(CELL)
    for row in range(N):
        v_lo, v_hi = -1 + 2 * row / N, -1 + 2 * (row + 1) / N
        for col in range(N):
            a, b = -1 + 2 * col / N, -1 + 2 * (col + 1) / N
            us = (a + b) / 2 + (b - a) / 2 * roots
            edge = np.sqrt((1 + us * us) / 2)
            low = np.maximum(v_lo, -edge)
            high = np.minimum(v_hi, edge)
            antiderivative = lambda v: v / ((1 + us * us) * np.sqrt(1 + us * us + v * v))
            integrand = np.where(high > low, antiderivative(high) - antiderivative(low), 0.)
            area[row * N + col] = (b - a) / 2 * np.dot(weights, integrand)
    return (np.concatenate([az + j * math.pi / 2 for j in range(4)]),
            np.tile(el, 4), np.tile(area, 4))


def basis(phi, lat, area, support, admitted):
    observed = admitted & (area > 0) & np.isfinite(support)
    weight = area * np.clip(support, 0, 1)
    total = float(np.sum(weight[observed]))
    assert 0 < total <= BAND_AREA * (1 + 1e-10)
    z, h = np.sin(lat[observed]), np.cos(lat[observed]) * np.exp(-1j * phi[observed])
    p = (np.ones_like(z), z, (3 * z * z - 1) / 2)
    out = np.column_stack([weight[observed] * p[l] * h**m / total for l in range(3) for m in range(3)])
    return observed, out, total


def kernel(a, b):
    # Inner products of each native frequency, with no feature truncation.
    z1 = np.sum(np.conjugate(a[:, :, 1]) * b[:, :, 1])
    z2 = np.sum(np.conjugate(a[:, :, 2]) * b[:, :, 2])
    return float(abs(z1)**2 + abs(z2)**2), float(np.real(z1*z1*np.conjugate(z2)))


def maximum_difference(a, b):
    return float(np.max(np.abs(np.asarray(a) - np.asarray(b))))


def run(root):
    root = Path(root)
    sizes = {n: (root / n).stat().st_size for n in FIELDS}
    assert sum(sizes.values()) < 100_000_000, sizes
    manifest = json.loads((root / "manifest.json").read_text())
    local = json.loads((root / "local.json").read_text())
    pair = json.loads((root / "pair.json").read_text())
    checks = {"input_bytes": sizes, "hashes_match": {}, "parent_checks": [], "attention": {}, "relations": {}}
    for name in FIELDS[1:]:
        checks["hashes_match"][name] = checksum(root / name) == manifest["outputs"][name]["sha256"]
    assert all(checks["hashes_match"].values())
    with np.load(root / "raw_packet.npz", allow_pickle=False) as archive:
        raw = {k: archive[k] for k in archive.files}
    assert raw["al_q"].shape == (8, CELL, 1024)
    assert raw["biel_atom_ids"].shape == (8, CELL, 64)
    assert manifest["parent_count"] == len(local) == 2 and manifest["face_count"] == 8
    assert pair["parents"] == manifest["parents"] == [x["parent_key"] for x in local]
    assert [x["face_slot"] for x in manifest["source_faces"]] == list(range(4)) * 2
    assert np.array_equal(raw["global_index"], [x["global_index"] for x in manifest["source_faces"]])
    assert np.allclose(raw["camera"][:, [0, 1, 3, 5]], [1, .5, 3/8, 1], atol=2e-8)
    expected_pos = np.stack([np.arange(CELL)//N, np.arange(CELL)%N], axis=1) / (N-1)
    assert np.max(np.abs(raw["pos"] - expected_pos)) < 1e-7
    assert np.array_equal(raw["e_cell"], raw["support33"] >= .5)
    assert np.all(np.isfinite(raw["support33"])) and np.all((raw["support33"] >= 0) & (raw["support33"] <= 1+1e-5))
    phi, lat, area = grid()
    checks["band_area_error_sr"] = abs(float(np.sum(area)) - BAND_AREA)
    assert checks["band_area_error_sr"] < 1e-10
    derived = []
    for parent in range(2):
        sl = slice(parent*4, (parent+1)*4)
        support = raw["support33"][sl].reshape(-1)
        active, coeff, total = basis(phi, lat, area, support, raw["e_cell"][sl].reshape(-1))
        # Multiplication occurs in float32, exactly matching the source decode;
        # accumulation then proceeds in float64/complex128.
        dense32 = raw["al_q"][sl].reshape(-1, 1024).astype(np.float32) * raw["al_s"][sl].reshape(-1, 1).astype(np.float32)
        dense = (dense32[active].astype(np.float64).T @ coeff).reshape(1024, 3, 3)
        ids = raw["biel_atom_ids"][sl].reshape(-1, 64)
        vals = raw["biel_atom_values"][sl].reshape(-1, 64).astype(np.float32)
        use = (vals > 0) & active[:, None]
        rr, cc = np.nonzero(use)
        atom = ids[rr, cc]
        assert np.all((atom >= 0) & (atom < 32768))
        assert all(len(set(ids[i, vals[i] > 0])) == int(np.count_nonzero(vals[i] > 0)) for i in np.flatnonzero(active))
        sparse = np.zeros((32768, 9), np.complex128)
        for column in range(9):
            sparse[:, column] = np.bincount(atom, weights=vals[rr, cc] * coeff[np.searchsorted(np.flatnonzero(active), rr), column].real, minlength=32768) + 1j*np.bincount(atom, weights=vals[rr, cc] * coeff[np.searchsorted(np.flatnonzero(active), rr), column].imag, minlength=32768)
        sparse = sparse.reshape(32768, 3, 3)
        with np.load(root / f"moments_{parent}.npz", allow_pickle=False) as z:
            errors = {"dense_max_abs": maximum_difference(dense, z["dense"]), "sparse_max_abs": maximum_difference(sparse, z["sparse"])}
        assert errors["dense_max_abs"] < 2e-12 and errors["sparse_max_abs"] < 2e-12, errors
        support_report = local[parent]["support"]
        assert support_report["admitted_cells"] == int(active.sum())
        assert abs(support_report["support_area_sr"] - total) < 1e-12
        assert support_report["positive_atom_assignments"] == len(atom)
        for name, arr in (("dense", dense), ("sparse", sparse)):
            k2, k3 = kernel(arr, arr)
            assert abs(local[parent][f"{name}_self_k2"] - k2) < 1e-10
            assert abs(local[parent][f"{name}_self_k3"] - k3) < 1e-10
        checks["parent_checks"].append({**errors, "admitted_cells": int(active.sum()), "support_area_sr": total, "positive_atom_assignments": len(atom)})
        derived.append((dense, sparse))
    for name, index in (("dense", 0), ("sparse", 1)):
        a, b = derived[0][index], derived[1][index]
        content = float(np.sum(np.abs(a[:, :, 0] - b[:, :, 0])**2))
        kab = kernel(a, b); kaa = kernel(a, a); kbb = kernel(b, b)
        dist = [max(0, kaa[j] + kbb[j] - 2*kab[j]) for j in range(2)]
        assert abs(pair[f"{name}_content_sq"] - content) < 1e-10
        assert maximum_difference(pair[f"{name}_configuration_k2_k3_sq"], dist) < 1e-10
        checks[f"{name}_pair"] = {"content_sq": content, "configuration_k2_k3_sq": dist}
    # Local semantic checks, including denominator conservation and the
    # declared area-weighted within-part distribution of measured CLS mass.
    for face in range(8):
        f = local[face//4]["face_local"][face%4]
        slot = face % 4
        patch_area = area[slot*CELL:(slot+1)*CELL] * raw["support33"][face]
        assert abs(f["attention_support_area_sr"] - float(patch_area.sum())) < 1e-12
        assert np.array_equal(raw["part_labels"][face], np.where(raw["labels"][face, 1] == 255, -1, raw["labels"][face, 1]))
        for li, layer in enumerate(f["layers"]):
            assert layer["layer"] == (6, 12, 18, 24)[li] and layer["cross_face_attention"] == "unmeasured"
            labels = raw["labels"][face, li]
            masses = raw["cls_part_heads"][face, li].astype(np.float64)
            assert maximum_difference(layer["cls_mass_by_head"], masses.sum(axis=1)) < 1e-12
            counts = [int(np.count_nonzero((labels == p) & (patch_area > 0))) for p in range(8)]
            areas = [float(patch_area[(labels == p) & (patch_area > 0)].sum()) for p in range(8)]
            assert layer["part_counts"] == counts and maximum_difference(layer["part_angular_areas_sr"], areas) < 1e-12
            predicted = np.zeros((16, 3, 3), np.complex128)
            for p in range(8):
                take = (labels == p) & (patch_area > 0)
                if not take.any(): continue
                phi_p, lat_p = phi[slot*CELL:(slot+1)*CELL][take], lat[slot*CELL:(slot+1)*CELL][take]
                z, h = np.sin(lat_p), np.cos(lat_p)*np.exp(-1j*phi_p)
                poly = (np.ones_like(z), z, (3*z*z-1)/2)
                weights = patch_area[take] / patch_area[take].sum()
                for ell in range(3):
                    for m in range(3):
                        predicted[:, ell, m] += masses[:, p] * np.sum(weights * poly[ell] * h**m)
            saved = np.asarray(layer["cls_part_distributed_moments_real"]) + 1j*np.asarray(layer["cls_part_distributed_moments_imag"])
            assert maximum_difference(predicted, saved) < 1e-12
            checks["attention"][f"{face}:{layer['layer']}"] = {"occupied_parts": int(sum(c > 0 for c in counts)), "distributed_moment_max_abs": maximum_difference(predicted, saved)}
        r = f["relations"]
        att = raw["pair_attention"][face].astype(np.float64)
        present = np.isfinite(att)
        assert r["pairs_total"] == 56 and r["pairs_present"] == int(present.sum()) and r["cross_face_edges"] == "unmeasured"
        assert len({(int(a), int(b)) for a,b in zip(raw["pair_a"][face], raw["pair_b"][face])}) == 56
        assert all(int(a) != int(b) for a,b in zip(raw["pair_a"][face], raw["pair_b"][face]))
        for label, field, allowed in (("depth", "rel_depth", (-1,0,1,2)), ("occlusion", "rel_occl", (-1,0,1,2,3)), ("touch", "rel_touch", (-1,0,1))):
            values = raw[field][face]
            assert set(map(int, values)).issubset(allowed)
            counted = {str(k): int(np.count_nonzero(values[present] == k)) for k in allowed}
            assert r[f"{label}_counts"] == counted and sum(counted.values()) == r["pairs_present"]
        assert abs(r["attention_mean"] - float(att[present].mean())) < 1e-12 if present.any() else r["attention_mean"] is None
        checks["relations"][str(face)] = {"present": int(present.sum()), "depth_unknown": r["depth_counts"]["-1"], "occlusion_unknown": r["occlusion_counts"]["-1"], "touch_unknown": r["touch_counts"]["-1"]}
    checks["status"] = "pass"
    return checks


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("fixture", type=Path)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    result = run(args.fixture)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"status": result["status"], "parents": len(result["parent_checks"]), "faces": len(result["relations"])}, sort_keys=True))
