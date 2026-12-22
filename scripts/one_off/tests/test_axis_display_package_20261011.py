"""Small independent checks of the 50 m browser encoding and sidecar contract."""
from __future__ import annotations

import gzip
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
import pytest
from matplotlib import colormaps


SCRIPT = Path(__file__).resolve().parents[1] / 'package_multilevel_axis_display_20261011.py'
SPEC = importlib.util.spec_from_file_location('axis_display_package_review', SCRIPT)
P = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(P)


def colour_index(values, limit):
    """Reference the real colormap lookup, independently of producer metrics."""
    normalized = np.clip(0.5 + np.asarray(values, np.float64) / (2 * limit), 0, 1)
    colour = np.rint(colormaps['coolwarm'](normalized)[:, :3] * 255).astype(np.uint8)
    # Compare bins via the scalar library's native float-to-LUT transform.
    indices = (normalized * 256).astype(np.int64)
    indices[normalized == 1] = 255
    return indices, colour


def test_float16_sign_zero_subnormal_limits_and_true_colormap():
    tiny = 2.0 ** -25
    values = np.array([-2, -1, -0.9998, -2 ** -14, -2 ** -24, -tiny, -0.0,
                       0.0, tiny, 2 ** -24, 2 ** -14, 0.9998, 1, 2], np.float32)
    blob, row = P.frame(values, 1.0)
    raw = gzip.decompress(blob)
    decoded = np.frombuffer(raw, dtype='<f2').astype(np.float32)
    assert raw == values.astype('<f2').tobytes()
    assert np.signbit(decoded[5:7]).all()  # Signed zero survives tiny negative input.
    assert not np.signbit(decoded[7:9]).any()
    original_bin, _ = colour_index(values, 1)
    rounded_bin, rounded_colour = colour_index(decoded, 1)
    palette = np.rint(colormaps['coolwarm'](np.arange(256))[:, :3] * 255).astype(np.uint8)
    assert np.array_equal(palette[rounded_bin], rounded_colour)
    assert original_bin[0] == original_bin[1] == 0
    assert original_bin[-2] == original_bin[-1] == 255
    assert original_bin[6] == original_bin[7] == 128
    assert original_bin[5] == 127 and rounded_bin[5] == 128
    difference = np.abs(rounded_bin - original_bin)
    assert row['changed_palette_bins'] == np.count_nonzero(difference)
    assert row['max_palette_bin_difference'] == int(difference.max())
    assert row['clipped_cells'] == 2  # Values exactly at the signed limits are not clipped.
    assert row['valid_cells'] == len(values) and row['missing_cells'] == 0
    assert row['float16_max_absolute_error'] == float(np.max(np.abs(decoded.astype(np.float64) - values)))
    assert row['decoded_sha256'] == hashlib.sha256(raw).hexdigest()


@pytest.mark.parametrize('value', [np.nan, np.inf, -np.inf])
def test_nonfinite_scores_refused(value):
    with pytest.raises(ValueError, match='Non-finite'):
        P.frame(np.array([0, value], np.float32), 1)


def test_float16_overflow_refused_instead_of_exporting_infinity():
    with np.errstate(over='ignore'), pytest.raises(ValueError, match='overflow'):
        P.frame(np.array([70000], np.float32), 1)


@pytest.mark.parametrize('limit', [0.0, -1.0, np.nan, np.inf])
def test_colour_limit_must_be_positive_and_finite(limit):
    with np.errstate(all='ignore'), pytest.raises(ValueError):
        P.frame(np.array([-1, 0, 1], np.float32), limit)


def test_independent_members_can_be_range_extracted_without_adjacent_axes(tmp_path):
    values = np.array([[0, -0., 1], [-1, 0.0001, -1], [1, 0.33, 0.5],
                       [0.123456, -0.654321, 2 ** -25]], dtype=np.float32, order='F')
    path = tmp_path / 'test.bin'
    limits = np.arange(1, 11, dtype=np.float64)
    result = P.pack_columns(values, first_axis=7, limits=limits, path=path, workers=2)
    data = path.read_bytes()
    assert result['bytes'] == len(data)
    assert [r['axis'] for r in result['frames']] == [8, 9, 10]
    assert [r['axis_zero_based'] for r in result['frames']] == [7, 8, 9]
    offset = 0
    decoded_parts = []
    for column, record in enumerate(result['frames']):
        assert record['offset'] == offset and record['bytes'] > 0
        # HTTP Range endpoints are inclusive. Each slice must be one complete gzip stream.
        start, end = record['offset'], record['offset'] + record['bytes'] - 1
        member = data[start:end + 1]
        assert member[:2] == b'\x1f\x8b'
        decoded = gzip.decompress(member)
        assert decoded == values[:, column].astype('<f2').tobytes()
        assert hashlib.sha256(member).hexdigest() == record['sha256']
        decoded_parts.append(decoded)
        offset = end + 1
    assert offset == len(data)
    assert gzip.decompress(data) == b''.join(decoded_parts)
    assert result['sha256'] == hashlib.sha256(data).hexdigest()


def tiny_root(tmp_path, monkeypatch):
    """Exercise real packaging with three cells and eight axes, no production I/O."""
    monkeypatch.setattr(P, 'AXES', 8)
    style = tmp_path / 'STYLE.json'
    style.write_text(json.dumps({'model': P.MODEL, 'axes': [{'limit_abs': 1.0}] * 8}))
    monkeypatch.setattr(P, 'STYLE', style)
    original_base = P.manifest_base

    def base(root):
        result = original_base(root)
        result['cells'] = 3
        return result

    monkeypatch.setattr(P, 'manifest_base', base)
    ids = np.array([0, 1, 7200], '<u4')
    for name, array in {
        'cell_ids': ids, 'capture_counts': np.array([1, 1, 9570937], np.uint64),
        'mean_e': np.array([2480025., 2480075., 2480025.], np.float64),
        'mean_n': np.array([1070025., 1070025., 1070075.], np.float64),
        'observed': np.linspace(-1, 1, 24, dtype=np.float32).reshape(3, 8),
        'predicted': np.linspace(-.5, .5, 24, dtype=np.float32).reshape(3, 8),
    }.items():
        np.save(tmp_path / f'{name}.npy', array)
    monkeypatch.setattr(sys, 'argv', [str(SCRIPT), '--root', str(tmp_path), '--workers', '1'])
    return ids


def test_package_without_point_mapping_is_not_marked_complete(tmp_path, monkeypatch):
    tiny_root(tmp_path, monkeypatch)
    with pytest.raises((FileNotFoundError, ValueError)):
        P.main()
    path = tmp_path / 'public/AXIS_FIELD.json'
    assert not path.exists() or json.loads(path.read_text())['complete'] is False


@pytest.mark.parametrize('change', [
    {'complete': False},
    {'model': 'wrong-model'},
    {'cells': 4},
    {'captures': 3},
    {'cell_order_sha256': '0' * 64},
])
def test_mismatched_point_mapping_cannot_certify_complete(tmp_path, monkeypatch, change):
    ids = tiny_root(tmp_path, monkeypatch)
    mapping = dict(complete=True, model=P.MODEL, cells=3, captures=9570939,
                   dtype='little-endian uint32; no header; one cell-array index per source XY record',
                   cell_order_sha256=hashlib.sha256(ids.tobytes()).hexdigest(), parts=[])
    mapping.update(change)
    directory = tmp_path / 'point_indices'
    directory.mkdir()
    (directory / 'POINT_INDICES.json').write_text(json.dumps(mapping))
    with pytest.raises((AssertionError, ValueError)):
        P.main()


def sidecar_fixture(tmp_path):
    ids = np.array([0, 1, 7200], '<u4')
    index = np.array([0, 1, 1, 2, 2, 2, 2], '<u4')
    counts = np.bincount(index, minlength=3).astype(np.uint64)
    np.save(tmp_path / 'cell_ids.npy', ids)
    np.save(tmp_path / 'capture_counts.npy', counts)
    directory = tmp_path / 'point_indices'
    directory.mkdir()
    raw = index.tobytes()
    packed = gzip.compress(raw, mtime=0)
    path = directory / 'cells_000_00.bin.gz'
    path.write_bytes(packed)
    part = dict(file=path.name, bytes=len(packed), points=len(index),
                sha256=hashlib.sha256(packed).hexdigest(),
                uncompressed_sha256=hashlib.sha256(raw).hexdigest())
    mapping = dict(complete=True, model=P.MODEL, cells=3, captures=7,
                   dtype='little-endian uint32; no header; one cell-array index per source XY record',
                   cell_order_sha256=hashlib.sha256(ids.tobytes()).hexdigest(), parts=[part])
    receipt = directory / 'POINT_INDICES.json'
    receipt.write_text(json.dumps(mapping))
    public = tmp_path / 'public'
    public.mkdir()
    return public, mapping, receipt, path


def test_valid_sidecars_preserve_memberships_and_payload_bytes(tmp_path):
    public, mapping, receipt, path = sidecar_fixture(tmp_path)
    result, receipt_sha = P.verified_sidecars(tmp_path, public, mapping)
    assert receipt_sha == hashlib.sha256(receipt.read_bytes()).hexdigest()
    assert (public / 'point_indices' / path.name).read_bytes() == path.read_bytes()
    assert result['public_base'] == 'point_indices/'


def test_sidecar_counts_are_checked_beyond_total_capture_count(tmp_path):
    public, mapping, _, _ = sidecar_fixture(tmp_path)
    np.save(tmp_path / 'capture_counts.npy', np.array([2, 1, 4], np.uint64))
    with pytest.raises(ValueError, match='counts'):
        P.verified_sidecars(tmp_path, public, mapping)


def test_corrupted_mapping_payload_refused(tmp_path):
    public, mapping, _, path = sidecar_fixture(tmp_path)
    data = bytearray(path.read_bytes())
    data[12] ^= 1
    path.write_bytes(data)
    with pytest.raises(ValueError, match='identity'):
        P.verified_sidecars(tmp_path, public, mapping)
