"""Conservative incremental admission for an already resident PARDISO factor."""
from __future__ import annotations


PHASE11_EXTERNAL_BYTES = 14_000_000_000
NUMERIC_EXTERNAL_BYTES = 14_000_000_000
BATCH8_EXTERNAL_BYTES = 21_000_000_000


def stage_targets(phase11_memory: dict) -> dict[str, int]:
    raw = phase11_memory['raw_kb']
    symbolic = int(raw['iparm_14_symbolic_peak_kb']) * 1024
    permanent = int(raw['iparm_15_symbolic_permanent_kb']) * 1024
    numeric_extra = int(raw['iparm_16_numeric_factor_peak_kb']) * 1024
    if min(symbolic, permanent, numeric_extra) < 0:
        raise ValueError('negative MKL memory forecast')
    base = max(symbolic, permanent + numeric_extra)
    return {
        'analysis_process_target_bytes': symbolic + PHASE11_EXTERNAL_BYTES,
        'numeric_process_target_bytes': base + NUMERIC_EXTERNAL_BYTES,
        'batch8_process_target_bytes': base + BATCH8_EXTERNAL_BYTES,
        'mkl_symbolic_peak_bytes': symbolic,
        'mkl_permanent_plus_numeric_bytes': permanent + numeric_extra,
    }


def admit_incremental_memory(*, target_process_bytes: int, current_rss_bytes: int,
                             host_available_bytes: int, process_guard_bytes: int,
                             host_floor_bytes: int) -> dict[str, int]:
    values = (target_process_bytes, current_rss_bytes, host_available_bytes,
              process_guard_bytes, host_floor_bytes)
    if any(not isinstance(x, int) or x < 0 for x in values):
        raise ValueError('memory values must be nonnegative integer bytes')
    increment = max(0, target_process_bytes - current_rss_bytes)
    result = {'target_process_bytes': target_process_bytes,
              'current_rss_bytes': current_rss_bytes,
              'incremental_required_bytes': increment,
              'host_available_bytes': host_available_bytes,
              'process_guard_bytes': process_guard_bytes,
              'host_floor_bytes': host_floor_bytes}
    if target_process_bytes > process_guard_bytes or current_rss_bytes > process_guard_bytes:
        raise MemoryError(f'process target/current exceeds guard: {result}')
    if host_available_bytes < host_floor_bytes + increment:
        raise MemoryError(f'insufficient incremental host memory: {result}')
    return result
