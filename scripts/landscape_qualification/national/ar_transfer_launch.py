#!/usr/bin/env python3
"""Configure the four prospectively registered rings for the frozen extractor.

The historical geometry helper admits three phases by default. This launcher
adds the protocol's fourth phase to that admission list; it does not change
the quadrature, feature producer, source pixels, or extractor's frozen plan.
"""
from pathlib import Path
import hashlib
import importlib.metadata
import json
import sys

import numpy as np
import ar_transfer_extract as extract


def configure():
    crop = extract.crop
    assert extract.repeat.base is crop
    expected = (0, 22.5, 45)
    phases = (0.0, 22.5, 45.0, 67.5)
    if tuple(crop.PHASES) != expected:
        raise RuntimeError('Historical phase defaults changed')
    old = {(n, p): tuple(x.copy() for x in crop.ray_grid(n, p))
           for n in (8, 33) for p in expected}
    crop.PHASES = phases
    crop.ray_grid.cache_clear()
    maximum = 0.0
    for n in (8, 33):
        lon0, lat0, area0 = crop.ray_grid(n, 0.0)
        for phase in phases:
            lon, lat, area = crop.ray_grid(n, phase)
            if not np.array_equal(lat, lat0) or not np.array_equal(area, area0):
                raise RuntimeError('Phase changed elevation or integration weights')
            error = float(np.max(np.abs(np.exp(1j * lon) -
                              np.exp(1j * (lon0 + np.deg2rad(phase))))))
            maximum = max(maximum, error)
            if error > 2e-14:
                raise RuntimeError('Phase rotation is inconsistent')
            if (n, phase) in old:
                for before, after in zip(old[n, phase], (lon, lat, area)):
                    if not np.array_equal(before, after):
                        raise RuntimeError('An existing phase changed numerically')
    return {'schema': 'ar_transfer_runtime_configuration/1',
            'status': 'passed_cpu_phase_configuration',
            'registered_phases': list(phases), 'grids': [8, 33],
            'existing_phase_arrays': 'exactly_equal',
            'new_phase_rotation_max_error': maximum,
            'launcher_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            'plan_sha256': extract.sha(extract.OUT / 'plan.json'),
            'python': sys.executable, 'python_version': sys.version,
            'packages': {k: importlib.metadata.version(k)
                         for k in ('torch', 'numpy', 'Pillow', 'ftfy')}}


if __name__ == '__main__':
    receipt = configure()
    extract.write_new(extract.OUT / 'runtime_configuration.json', extract.canonical(receipt))
    if sys.argv[1:] == ['--preflight-only']:
        print(json.dumps(receipt, sort_keys=True))
    else:
        extract.main()
