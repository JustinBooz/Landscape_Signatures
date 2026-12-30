"""Independent arithmetic/readback check; never imports or reruns the scorer."""
import datetime
import hashlib
import json
import math
from pathlib import Path
import resource
import time

import numpy as np


def main():
    start = time.monotonic()
    root = Path('/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/task7_ordered_parity_20261230')
    run = root / 'operation_runtime_correction/run'
    original = Path('/media/jubooz/EXTERNAL_3/human_study_options_20261009/temporal/scores/7e510b2a45cec97fef45cd56.npz')
    comparison = json.loads((run / 'comparison.json').read_text())
    completion = json.loads((run / 'completion.json').read_text())
    hashes = {name: hashlib.sha256((run / name).read_bytes()).hexdigest()
              for name in ('arrays.npz', 'comparison.json', 'metadata.json')}
    with np.load(run / 'arrays.npz', allow_pickle=False) as z:
        got = {name: z[name] for name in z.files}
    with np.load(original, allow_pickle=False) as z:
        ref = {name: z[name] for name in ('scores', 'support_bits', 'supported', 'evidence')}
    assert got['computed_scores'].shape == (3, 2112)
    assert got['computed_scores'].dtype == np.float32
    assert ref['scores'].shape == (4, 2112)
    source_checks = {}
    for target, source in [('reference_scores', 'scores'), ('reference_bits', 'support_bits'),
                           ('reference_evidence', 'evidence')]:
        source_checks[target] = np.array_equal(got[target], ref[source][[1, 2, 3]], equal_nan=True)
    source_checks['reference_supported'] = np.array_equal(got['reference_supported'], [0, 1, 2]) and np.array_equal(ref['supported'], [0, 1, 2, 3])
    rows = []
    for row, face in enumerate((1, 2, 3)):
        a, b = got['computed_scores'][row], ref['scores'][face]
        finite = all(math.isfinite(float(x)) for x in a) and all(math.isfinite(float(x)) for x in b)
        assert finite, 'Non-finite scores: independent check cannot report finite arithmetic'
        delta = [float(x) - float(y) for x, y in zip(a, b)]
        maximum = max(abs(x) for x in delta)
        reference_max = max(abs(float(x)) for x in b)
        threshold = 1e-6 * max(1.0, reference_max)
        relative = math.sqrt(math.fsum(x*x for x in delta) / math.fsum(float(x)**2 for x in b))
        bits = int(got['computed_bits'][row]) == int(ref['support_bits'][face])
        support = (row in got['computed_supported']) == (face in ref['supported'])
        passed = finite and bits and support and maximum <= threshold
        reported = comparison['rows'][row]
        checks = {
            'face': reported['face_index'] == face,
            'max_abs': reported['max_abs_error'] == maximum,
            'threshold': reported['threshold'] == threshold,
            'reference_max': reported['reference_max_abs'] == reference_max,
            'relative_l2': math.isclose(reported['relative_l2'], relative, rel_tol=1e-12, abs_tol=1e-15),
            'support_bits': reported['support_bits_match'] == bits,
            'support_status': reported['computed_supported'] == (row in got['computed_supported']) and reported['reference_supported'] == (face in ref['supported']),
            'bitwise': reported['bitwise_equal'] == (a.tobytes() == b.tobytes()),
            'pass_status': reported['passed'] == passed,
        }
        rows.append(dict(face=face, max_abs_error=maximum, threshold=threshold,
                         relative_l2=relative, parity_passed=bool(passed), checks=checks))
    result = dict(at=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                  scope='Original saved reference rows and independent scalar arithmetic; no scorer rerun or image-geometry validation',
                  source_checks={k: bool(v) for k, v in source_checks.items()}, rows=rows,
                  readback_sha256=hashes, completion=completion,
                  reported_overall_pass=bool(comparison['passed']),
                  independent_overall_pass=all(r['parity_passed'] for r in rows),
                  wall_seconds=time.monotonic()-start,
                  peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024)
    result['check_passed'] = all(source_checks.values()) and all(all(r['checks'].values()) for r in rows) and result['reported_overall_pass'] == result['independent_overall_pass']
    path = root / 'independent_output_check.json'
    assert not path.exists()
    path.write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps({k: v for k, v in result.items() if k not in ('completion', 'readback_sha256')}))
    if not result['check_passed']:
        raise SystemExit(2)


if __name__ == '__main__':
    main()
