"""Lossless, resumable row-major to column-major staging of one fit H cache.

This is a storage layout conversion only. It does not fit a model. The source
is read once by row tile for staging; every new tile is independently reread
after flush, and completed tiles are checked again on a resume.
The final logical SHA256 follows C-order float32 bytes, so C and Fortran files
must match despite their different on-disk ordering.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import mmap
import os
from pathlib import Path

import numpy as np

SCHEMA = 'fit_rhs_column_cache_v1'
DEFAULT_SOURCE = Path('/media/jubooz/EXTERNAL_1/mlaxes_local2048_release_20261007/trials/'
    '_geographic_cache/f93f49af27b63acfa930de473379a31e945f760efdcb928ef05809a6eca4670d/h.npy')
DEFAULT_OUTPUT = Path('/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/'
    'bodily_network_field_20270101/solver_revision/model_completion_20270101/'
    'fit_rhs_column_cache_v1')
EXPECTED_SHAPE = (6_707_421, 2_112)
MAX_TILE_BYTES = 2_000_000_000


def _atomic_json(path: Path, value: dict) -> None:
    tmp = path.with_suffix('.json.tmp')
    with tmp.open('w') as f:
        json.dump(value, f, sort_keys=True, indent=2)
        f.flush(); os.fsync(f.fileno())
    os.replace(tmp, path)


def _binding(source: Path, shape: tuple[int, int], fortran: bool, offset: int,
             code_hash: str) -> dict:
    st = source.stat()
    return dict(schema=SCHEMA, source=str(source.resolve()), source_size=st.st_size,
                source_mtime_ns=st.st_mtime_ns, source_dev=st.st_dev,
                source_inode=st.st_ino, source_shape=list(shape),
                source_dtype='float32', source_fortran=fortran,
                source_data_offset=offset, code_sha256=code_hash)


def _header(source: Path):
    with source.open('rb') as f:
        version = np.lib.format.read_magic(f)
        if version == (1, 0):
            shape, fortran, dtype = np.lib.format.read_array_header_1_0(f)
        elif version == (2, 0):
            shape, fortran, dtype = np.lib.format.read_array_header_2_0(f)
        else:
            raise ValueError(f'unsupported npy version {version}')
        offset = f.tell()
    if len(shape) != 2 or dtype != np.dtype('float32') or fortran:
        raise ValueError('source must be 2D C-order float32 .npy')
    if source.stat().st_size != offset + int(np.prod(shape)) * 4:
        raise ValueError('source byte count disagrees with .npy header')
    return tuple(map(int, shape)), bool(fortran), offset


def _available_memory_bytes() -> int:
    with open('/proc/meminfo') as f:
        for line in f:
            if line.startswith('MemAvailable:'):
                return int(line.split()[1]) * 1024
    raise RuntimeError('MemAvailable unavailable')


def _check_memory_floor(floor: int) -> int | None:
    if not floor:
        return None
    available = _available_memory_bytes()
    if available < floor:
        raise MemoryError(f'available RAM {available} below registered floor {floor}')
    return available


def _drop_pages(*arrays, strict: bool = False) -> int:
    dropped = 0
    for a in arrays:
        mapping = getattr(a, '_mmap', None)
        if mapping is not None:
            if not hasattr(mapping, 'madvise') or not hasattr(mmap, 'MADV_DONTNEED'):
                if strict:
                    raise RuntimeError('madvise MADV_DONTNEED unavailable')
                continue
            try:
                mapping.madvise(mmap.MADV_DONTNEED)
                dropped += 1
            except (OSError, ValueError):
                if strict:
                    raise
    return dropped


def _check_tile(source: np.ndarray, target_path: Path, lo: int, hi: int,
                *, verify_rows: int = 1024, logical_hasher=None,
                strict_madvise: bool = False) -> str:
    target = np.load(target_path, mmap_mode='r', allow_pickle=False)
    if target.shape != source.shape or target.dtype != source.dtype or not target.flags.f_contiguous:
        raise ValueError('target header/order differs from bound column cache')
    digest = hashlib.sha256()
    try:
        for a in range(lo, hi, verify_rows):
            b = min(hi, a + verify_rows)
            source_bits = source[a:b, :].view(np.uint32)
            target_bits = target[a:b, :].view(np.uint32)
            if not np.array_equal(source_bits, target_bits):
                raise ValueError(f'bit mismatch in rows {a}:{b}')
            block_bytes = source[a:b, :].tobytes(order='C')
            digest.update(block_bytes)
            if logical_hasher is not None:
                logical_hasher.update(block_bytes)
    finally:
        _drop_pages(target, strict=strict_madvise)
        del target
    return digest.hexdigest()


def stage(source: Path, output_dir: Path, *, tile_rows: int = 65_536,
          expected_shape: tuple[int, int] | None = EXPECTED_SHAPE,
          max_new_tiles: int | None = None,
          memory_floor_bytes: int = 0) -> dict:
    """Stage or resume. ``max_new_tiles`` only supports bounded interruption tests."""
    source, output_dir = Path(source), Path(output_dir)
    shape, fortran, offset = _header(source)
    if expected_shape is not None and shape != tuple(expected_shape):
        raise ValueError(f'source shape {shape} differs from registration {expected_shape}')
    if tile_rows < 1 or tile_rows * shape[1] * 4 > MAX_TILE_BYTES:
        raise ValueError('row tile exceeds 2 GB transfer limit')
    if max_new_tiles is not None and max_new_tiles < 0:
        raise ValueError('max_new_tiles must be nonnegative')
    if memory_floor_bytes < 0:
        raise ValueError('memory_floor_bytes must be nonnegative')
    national = shape == EXPECTED_SHAPE
    memory_floor_bytes = max(memory_floor_bytes, 16 << 30) if national else memory_floor_bytes
    if national and not hasattr(mmap, 'MADV_DONTNEED'):
        raise RuntimeError('national staging requires MADV_DONTNEED')
    _check_memory_floor(memory_floor_bytes)
    code_hash = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    binding = _binding(source, shape, fortran, offset, code_hash)
    target_bytes = int(np.prod(shape)) * 4 + 256
    output_dir.mkdir(parents=True, exist_ok=True)
    target_path = output_dir / 'h_columns.npy'
    receipt_path = output_dir / 'tiles.json'
    available = os.statvfs(output_dir).f_bavail * os.statvfs(output_dir).f_frsize
    headroom = 100_000_000_000 if shape == EXPECTED_SHAPE else 0
    if not target_path.exists() and available < target_bytes + headroom:
        raise OSError('insufficient destination disk headroom for target plus 100 GB')
    if receipt_path.exists():
        receipt = json.loads(receipt_path.read_text())
        if receipt.get('binding') != binding or receipt.get('tile_rows') != tile_rows:
            raise ValueError('changed source/code/schema/tile size: refusing resume')
        if not target_path.exists():
            raise ValueError('registered target missing')
        # Even a previously complete target is rechecked before this call
        # reports complete, so a changed target cannot inherit prior evidence.
    else:
        if target_path.exists():
            raise ValueError('unregistered target exists; refusing overwrite')
        target = np.lib.format.open_memmap(target_path, mode='w+',
                     dtype='float32', shape=shape, fortran_order=True)
        target.flush(); del target
        receipt = dict(binding=binding, tile_rows=tile_rows, target=str(target_path),
                       target_order='F', done={}, status='partial',
                       logical_sha256=None,
                       cumulative_read_cost=dict(source_bytes=0, target_bytes=0,
                                                 resume_recheck_bytes=0))
        _atomic_json(receipt_path, receipt)
    src = np.load(source, mmap_mode='r', allow_pickle=False)
    dst = np.lib.format.open_memmap(target_path, mode='r+', dtype='float32',
                                    shape=shape, fortran_order=True)
    new_tiles = 0
    verified_this_invocation = 0
    logical = hashlib.sha256()
    cost = dict(source_bytes=0, target_bytes=0, resume_recheck_bytes=0,
                logical_bytes_hashed=0, madvise_calls=0,
                minimum_available_bytes=None)
    tiles = [(i, a, min(shape[0], a + tile_rows))
             for i, a in enumerate(range(0, shape[0], tile_rows))]
    for i, a, b in tiles:
        if _binding(source, shape, fortran, offset, code_hash) != binding:
            raise RuntimeError('source changed during staging')
        observed_ram = _check_memory_floor(memory_floor_bytes)
        if observed_ram is not None:
            cost['minimum_available_bytes'] = min(
                observed_ram, cost['minimum_available_bytes'] or observed_ram)
        tile_bytes = (b - a) * shape[1] * 4
        key = str(i)
        if key in receipt['done']:
            try:
                observed = _check_tile(src, target_path, a, b,
                                       logical_hasher=logical,
                                       strict_madvise=national)
            except ValueError as exc:
                raise ValueError(f'completed tile {i} failed resume readback: {exc}') from exc
            cost['source_bytes'] += tile_bytes
            cost['target_bytes'] += tile_bytes
            cost['resume_recheck_bytes'] += tile_bytes
            cost['logical_bytes_hashed'] += tile_bytes
            cost['madvise_calls'] += 1
            if observed == receipt['done'][key]:
                verified_this_invocation += 1
                cost['madvise_calls'] += _drop_pages(src, dst, strict=national)
                continue
            raise ValueError(f'completed tile {i} failed resume readback; source/target changed')
        if max_new_tiles is not None and new_tiles >= max_new_tiles:
            break
        np.copyto(dst[a:b, :], src[a:b, :], casting='no')
        cost['source_bytes'] += tile_bytes
        dst.flush()
        with target_path.open('rb') as f:
            os.fsync(f.fileno())
        cost['madvise_calls'] += _drop_pages(src, dst, strict=national)
        tile_hash = _check_tile(src, target_path, a, b,
                                logical_hasher=logical, strict_madvise=national)
        cost['source_bytes'] += tile_bytes
        cost['target_bytes'] += tile_bytes
        cost['logical_bytes_hashed'] += tile_bytes
        cost['madvise_calls'] += 1
        receipt['done'][key] = tile_hash
        _atomic_json(receipt_path, receipt)
        new_tiles += 1
        verified_this_invocation += 1
        cost['madvise_calls'] += _drop_pages(src, dst, strict=national)
    if len(receipt['done']) == len(tiles) and verified_this_invocation == len(tiles):
        if _binding(source, shape, fortran, offset, code_hash) != binding:
            raise RuntimeError('source changed before completion')
        _check_memory_floor(memory_floor_bytes)
        receipt['logical_sha256'] = logical.hexdigest()
        receipt['status'] = 'complete'
    receipt['last_invocation_read_cost'] = cost
    cumulative = receipt.setdefault('cumulative_read_cost',
                                    dict(source_bytes=0, target_bytes=0,
                                         resume_recheck_bytes=0))
    for key in ('source_bytes', 'target_bytes', 'resume_recheck_bytes'):
        cumulative[key] += cost[key]
    _atomic_json(receipt_path, receipt)
    return dict(status=receipt['status'], completed_tiles=len(receipt['done']),
                total_tiles=len(tiles), new_tiles=new_tiles,
                target=str(target_path), receipt=str(receipt_path),
                logical_sha256=receipt['logical_sha256'],
                verified_tiles_this_invocation=verified_this_invocation,
                invocation_read_cost=cost,
                cumulative_read_cost=cumulative)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=DEFAULT_SOURCE)
    parser.add_argument('--output', type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument('--tile-rows', type=int, default=65_536)
    args = parser.parse_args()
    print(json.dumps(stage(args.source, args.output, tile_rows=args.tile_rows), indent=2))


if __name__ == '__main__':
    main()
