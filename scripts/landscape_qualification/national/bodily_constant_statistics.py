"""One-pass, resumable fitting statistics for the original constant H/Q baseline.

The 16 compact H shards and the 64 cell-observation values are streamed once
each for their full-file SHA and extended-precision column sums. Q RHS sums
come from the already verified union RHS receipt, not a second Q-array scan.
No selection or protected-test inputs are used.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import time
import zipfile

import numpy as np
import psutil


BASE = Path('/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/'
            'bodily_network_field_20270101/solver_revision/model_completion_20270101')
REGISTRATION = BASE / 'constant_statistics_v1/registration.json'
H_ROWS, H_WIDTH, Q_WIDTH, CELL_COUNT = 4_214_114, 2048, 64, 64
RSS_LIMIT = 8 << 30
HOST_FLOOR = 16 << 30
ROW_TILE = 4096


def sha_file(path: Path, tile=8 << 20) -> str:
    digest = hashlib.sha256()
    with Path(path).open('rb') as source:
        while chunk := source.read(tile):
            digest.update(chunk)
    return digest.hexdigest()


def snapshot(path: Path) -> dict:
    stat = Path(path).stat()
    return dict(path=str(Path(path)), bytes=stat.st_size, device=stat.st_dev,
                inode=stat.st_ino, mtime_ns=stat.st_mtime_ns)


def check_resources() -> tuple[int, int]:
    rss = psutil.Process().memory_info().rss
    available = psutil.virtual_memory().available
    if rss > RSS_LIMIT or available < HOST_FLOOR:
        raise MemoryError(f'constant-statistics guard rss={rss}, available={available}')
    return rss, available


def read_json(path: Path, limit=100_000) -> dict:
    if path.stat().st_size > limit:
        raise ValueError(f'oversized metadata: {path}')
    return json.loads(path.read_text())


def save_new_json(path: Path, obj: dict) -> None:
    if path.exists():
        raise FileExistsError(path)
    temp = path.with_name(path.name + '.tmp')
    if temp.exists():
        raise FileExistsError(temp)
    with temp.open('x') as target:
        json.dump(obj, target, sort_keys=True, indent=2, allow_nan=False)
        target.write('\n')
        target.flush(); os.fsync(target.fileno())
    os.replace(temp, path)


def save_new_npy(path: Path, array: np.ndarray) -> str:
    if path.exists():
        raise FileExistsError(path)
    temp = path.with_name(path.name + '.tmp')
    if temp.exists():
        raise FileExistsError(temp)
    with temp.open('xb') as target:
        np.save(target, array, allow_pickle=False)
        target.flush(); os.fsync(target.fileno())
    os.replace(temp, path)
    return sha_file(path)


def stream_npy_columns(path: Path, shape: tuple[int, int], *, row_tile=ROW_TILE,
                       guard=check_resources) -> tuple[np.ndarray, str, str, int]:
    """Hash a C-order float64 NPY and sum its columns in one payload pass."""
    path = Path(path)
    digest = hashlib.sha256()
    payload_digest = hashlib.sha256()
    result = np.zeros(shape[1], dtype=np.longdouble)
    with path.open('rb') as source:
        version = np.lib.format.read_magic(source)
        actual, fortran, dtype = np.lib.format._read_array_header(source, version)
        if actual != shape or fortran or dtype != np.dtype('<f8'):
            raise ValueError(f'expected C-order float64 {shape}: {path}')
        header_bytes = source.tell()
        source.seek(0)
        digest.update(source.read(header_bytes))
        rows = 0
        while rows < shape[0]:
            count = min(row_tile, shape[0] - rows)
            raw = source.read(count * shape[1] * 8)
            if len(raw) != count * shape[1] * 8:
                raise EOFError(path)
            digest.update(raw)
            payload_digest.update(raw)
            values = np.frombuffer(raw, dtype='<f8').reshape(count, shape[1])
            if not np.isfinite(values).all():
                raise ValueError(f'nonfinite values: {path}')
            result += values.sum(axis=0, dtype=np.longdouble)
            rows += count
            guard()
        if source.read(1):
            raise ValueError(f'trailing bytes: {path}')
    if path.stat().st_size != header_bytes + shape[0] * shape[1] * 8:
        raise ValueError(f'NPY size changed: {path}')
    return result, digest.hexdigest(), payload_digest.hexdigest(), path.stat().st_size


def sum_mass_npz(path: Path, *, guard=check_resources) -> tuple[np.longdouble, str]:
    """Read the exact sparse M data, avoiding a dense or full CSR allocation."""
    digest = sha_file(path)
    with zipfile.ZipFile(path) as archive:
        if 'data.npy' not in archive.namelist():
            raise ValueError('M NPZ lacks data.npy')
        with archive.open('data.npy') as source:
            version = np.lib.format.read_magic(source)
            shape, fortran, dtype = np.lib.format._read_array_header(source, version)
            if len(shape) != 1 or fortran or dtype != np.dtype('<f8'):
                raise ValueError('M NPZ data must be float64 vector')
            total = np.longdouble(0)
            remaining = shape[0]
            while remaining:
                count = min(1 << 20, remaining)
                raw = source.read(count * 8)
                if len(raw) != count * 8:
                    raise EOFError('M NPZ data')
                values = np.frombuffer(raw, dtype='<f8')
                if not np.isfinite(values).all() or np.any(values < 0):
                    raise ValueError('M contains invalid mass entries')
                total += values.sum(dtype=np.longdouble)
                remaining -= count
                guard()
            if source.read(1):
                raise ValueError('M NPZ trailing data')
    return total, digest


def verify_B_state(path: Path, expected_payload_sha256: str) -> dict:
    from .bodily_joint_cost_probe import load_frozen_B
    file_sha = sha_file(path)
    B, original_dtype = load_frozen_B(path)
    payload_sha = hashlib.sha256(np.ascontiguousarray(B).tobytes()).hexdigest()
    if payload_sha != expected_payload_sha256:
        raise ValueError('frozen October B payload differs from fit-cache manifest')
    del B
    return dict(file_sha256=file_sha, payload_sha256=payload_sha,
                original_dtype=original_dtype)


def _completed_part(out: Path, name: str, source: dict, expected: str,
                    width: int) -> np.ndarray | None:
    meta_path, data_path = out / f'{name}.json', out / f'{name}.npy'
    if not meta_path.exists() and not data_path.exists():
        return None
    if data_path.exists() and not meta_path.exists():
        return None  # interrupted between the atomic data and receipt writes
    if not data_path.exists():
        raise FileExistsError(f'incomplete bound part: {name}')
    meta = read_json(meta_path)
    if (meta.get('source') != source or meta.get('source_sha256') != expected or
            meta.get('sum_sha256') != sha_file(data_path)):
        raise ValueError(f'existing part binding differs: {name}')
    values = np.load(data_path, allow_pickle=False)
    if values.shape != (width,) or values.dtype != np.dtype(np.longdouble):
        raise ValueError(f'existing part shape/dtype differs: {name}')
    return values


def _write_part(out: Path, name: str, source: dict, source_sha: str,
                values: np.ndarray) -> None:
    data_path = out / f'{name}.npy'
    sum_sha = _save_final_npy(data_path, np.asarray(values, dtype=np.longdouble))
    save_new_json(out / f'{name}.json', dict(source=source,
                  source_sha256=source_sha, sum_sha256=sum_sha,
                  width=int(values.size)))


def _save_final_npy(path: Path, values: np.ndarray) -> str:
    if path.exists():
        prior = np.load(path, allow_pickle=False)
        if prior.dtype != values.dtype or not np.array_equal(prior, values):
            raise ValueError(f'existing final statistic differs: {path}')
        return sha_file(path)
    return save_new_npy(path, values)


def run(registration: Path = REGISTRATION) -> dict:
    """Process each bound source once, with checkpoint receipts per H shard."""
    registration = Path(registration)
    reg = read_json(registration)
    out = registration.parent
    if reg.get('schema') != 'bodily_constant_statistics/1' or reg.get('status') != 'registered_before_run':
        raise ValueError('unexpected registration')
    if reg.get('code_sha256') != sha_file(Path(__file__)):
        raise ValueError('statistics code differs from registration')
    if (reg.get('shape') != [H_ROWS, H_WIDTH] or
            len(reg.get('h_shards', [])) != H_WIDTH // 128 or
            reg.get('q_columns') != list(range(2048, 2112))):
        raise ValueError('registered dimensions differ')
    for item in reg['h_shards']:
        if (snapshot(Path(item['source']['path'])) != item['source'] or
                sha_file(Path(item['receipt']['path'])) != item['receipt_sha256']):
            raise ValueError('H shard source or receipt changed')
    for key in ('cell_values', 'mass_matrix', 'frozen_B_state'):
        if snapshot(Path(reg[key]['path'])) != reg[key]:
            raise ValueError(f'{key} source changed')
    for key in ('bank_complete', 'cell_complete', 'q_receipt', 'operator_receipt', 'fit_manifest'):
        if sha_file(Path(reg[key]['path'])) != reg[key]['sha256']:
            raise ValueError(f'{key} binding changed')
    if (out / 'complete.json').exists():
        raise FileExistsError('constant statistics already complete')
    started = time.monotonic()
    peak_rss = 0
    min_available = 1 << 63
    def guard():
        nonlocal peak_rss, min_available
        rss, available = check_resources()
        peak_rss = max(peak_rss, rss)
        min_available = min(min_available, available)
    guard()
    h_total = np.zeros(H_WIDTH, dtype=np.longdouble)
    input_bytes = 0
    for index, item in enumerate(reg['h_shards']):
        source = item['source']; path = Path(source['path'])
        name = f'h_sum_{index:02d}'
        prior = _completed_part(out, name, source, item['payload_sha256'], 128)
        if prior is None:
            values, digest, _, read_bytes = stream_npy_columns(path, (H_ROWS, 128), guard=guard)
            if digest != item['payload_sha256'] or snapshot(path) != source:
                raise ValueError(f'H shard payload differs: {index}')
            _write_part(out, name, source, digest, values)
            input_bytes += read_bytes
        else:
            values = prior
        h_total[index*128:(index+1)*128] = values
    cell_source = reg['cell_values']
    cell_path = Path(cell_source['path'])
    cell = _completed_part(out, 'cell_mass', cell_source,
                           reg['cell_payload_sha256'], CELL_COUNT)
    if cell is None:
        cell, _, digest, read_bytes = stream_npy_columns(
            cell_path, (reg['cell_nnz'], CELL_COUNT), guard=guard)
        if digest != reg['cell_payload_sha256'] or snapshot(cell_path) != cell_source:
            raise ValueError('cell cache payload differs')
        if np.any(cell < 0):
            raise ValueError('negative cell mass')
        _write_part(out, 'cell_mass', cell_source, digest, cell)
        input_bytes += read_bytes
    if not np.isfinite(cell).all() or np.any(cell < 0):
        raise ValueError('invalid accumulated cell mass')
    if abs(cell.sum(dtype=np.longdouble) - np.longdouble(1)) > np.longdouble('2e-9'):
        raise ValueError('cell masses do not reproduce original normalized fitting mass')
    mass_source = reg['mass_matrix']
    mass_path = Path(mass_source['path'])
    mass_meta_path = out / 'mass_total.json'
    mass_existing_sha = (read_json(mass_meta_path)['source_sha256']
                         if mass_meta_path.exists() else None)
    if mass_existing_sha is not None and mass_existing_sha != reg['mass_file_sha256']:
        raise ValueError('checkpoint mass source hash differs from registration')
    mass_part = (_completed_part(out, 'mass_total', mass_source,
                                mass_existing_sha, 1) if mass_existing_sha else None)
    if mass_part is None:
        mass_total, mass_sha = sum_mass_npz(mass_path, guard=guard)
        if snapshot(mass_path) != mass_source or mass_total <= 0:
            raise ValueError('M source or mass differs')
        if reg.get('mass_file_sha256') and mass_sha != reg['mass_file_sha256']:
            raise ValueError('M source hash differs')
        _write_part(out, 'mass_total', mass_source, mass_sha,
                    np.array([mass_total], dtype=np.longdouble))
        input_bytes += mass_source['bytes'] * 2
    else:
        mass_total = mass_part[0]
        mass_sha = mass_existing_sha
    B_info = verify_B_state(Path(reg['frozen_B_state']['path']), reg['fit_B_sha256'])
    if snapshot(Path(reg['frozen_B_state']['path'])) != reg['frozen_B_state']:
        raise ValueError('B state changed')
    input_bytes += reg['frozen_B_state']['bytes'] * 2
    q = read_json(Path(reg['q_receipt']['path']))
    if (q.get('status') != 'complete' or q.get('columns') != reg['q_columns'] or
            q.get('registration', {}).get('fit_input_binding_sha256') != reg['fit_binding_sha256'] or
            q.get('verification', {}).get('payload_sha256') != reg['q_payload_sha256']):
        raise ValueError('Q node-sum receipt binding differs')
    q_sum = np.asarray(q['verification']['node_sums'], dtype=np.float64)
    if q_sum.shape != (Q_WIDTH,) or not np.isfinite(q_sum).all():
        raise ValueError('Q node sums invalid')
    h_sha = _save_final_npy(out / 'h_rhs_sum.npy', h_total)
    cell_sha = _save_final_npy(out / 'cell_mass.npy', cell)
    q_sha = _save_final_npy(out / 'q_rhs_sum.npy', q_sum)
    guard()
    complete = dict(schema='bodily_constant_statistics/1', status='complete',
                    registration_sha256=sha_file(registration),
                    h_rhs_sum=dict(path=str(out/'h_rhs_sum.npy'), sha256=h_sha,
                                   dtype=str(h_total.dtype), shape=[H_WIDTH]),
                    q_rhs_sum=dict(path=str(out/'q_rhs_sum.npy'), sha256=q_sha,
                                   dtype='float64', shape=[Q_WIDTH],
                                   source_q_receipt_sha256=reg['q_receipt']['sha256']),
                    cell_mass=dict(path=str(out/'cell_mass.npy'), sha256=cell_sha,
                                   dtype=str(cell.dtype), shape=[CELL_COUNT],
                                   total=float(cell.sum(dtype=np.longdouble))),
                    mass_total=dict(value=float(mass_total), source_sha256=mass_sha),
                    frozen_B=B_info, full_H_shards=16,
                    logical_input_bytes_this_invocation=input_bytes,
                    wall_seconds=time.monotonic()-started,
                    peak_rss_bytes=peak_rss, minimum_available_bytes=min_available,
                    observation_scope='fitting statistics only; no selection/test outcome read')
    save_new_json(out / 'complete.json', complete)
    return complete


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('command', choices=['run'])
    parser.add_argument('--registration', type=Path, default=REGISTRATION)
    args = parser.parse_args()
    print(json.dumps(run(args.registration), indent=2))


if __name__ == '__main__':
    main()
