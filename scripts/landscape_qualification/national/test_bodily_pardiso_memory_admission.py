"""Incremental admission after resident symbolic factorization."""
import pytest

from scripts.landscape_qualification.national.bodily_pardiso_memory_admission import (
    admit_incremental_memory, stage_targets)


def test_resident_symbolic_memory_is_not_counted_twice():
    forecast = {'raw_kb': {
        'iparm_14_symbolic_peak_kb': 63_079_894,
        'iparm_15_symbolic_permanent_kb': 54_815_547,
        'iparm_16_numeric_factor_peak_kb': 5_145_468}}
    targets = stage_targets(forecast)
    assert targets['analysis_process_target_bytes'] <= targets['numeric_process_target_bytes']
    assert targets['numeric_process_target_bytes'] < targets['batch8_process_target_bytes']
    admission = admit_incremental_memory(
        target_process_bytes=targets['batch8_process_target_bytes'],
        current_rss_bytes=45_433_659_392, host_available_bytes=66_000_000_000,
        process_guard_bytes=90_000_000_000, host_floor_bytes=16_000_000_000)
    assert admission['incremental_required_bytes'] == (
        targets['batch8_process_target_bytes'] - 45_433_659_392)
    assert admission['incremental_required_bytes'] < 50_000_000_000


def test_actual_incremental_shortage_fails_closed():
    with pytest.raises(MemoryError, match='insufficient incremental'):
        admit_incremental_memory(target_process_bytes=85_000_000_000,
            current_rss_bytes=45_000_000_000, host_available_bytes=50_000_000_000,
            process_guard_bytes=90_000_000_000, host_floor_bytes=16_000_000_000)
    with pytest.raises(MemoryError, match='process target'):
        admit_incremental_memory(target_process_bytes=91_000_000_000,
            current_rss_bytes=45_000_000_000, host_available_bytes=100_000_000_000,
            process_guard_bytes=90_000_000_000, host_floor_bytes=16_000_000_000)
