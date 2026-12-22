"""Run the focused CPU-only launch checks; invoke through _gated_run.sh."""
import argparse
import os
from pathlib import Path
import re
import subprocess
import sys
import time

from common import save_json, sha


def checks(out):
    out.mkdir(parents=True, exist_ok=True)
    here = Path(__file__).resolve().parent
    repo = here.parents[2]
    source = repo / 'graph_pipeline/attention_lane/place_model'
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='1',
               OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1', NUMEXPR_NUM_THREADS='1')
    jobs = [
        ('budget_and_recovery', here, ['test_budget_guard', 'test_budget_package', 'test_budget_launch']),
        ('existing_reader_and_resume', here, ['test_prefetch', 'test_cloud', 'test_tensor_store']),
        ('v3_design', source, ['eval3.tests3']),
        ('v3_cloud_adapter', here, ['test_v3_cloud']),
    ]
    before = {str(p.relative_to(repo)): sha(p) for folder in (here, source)
              for p in sorted(folder.rglob('*.py'))}
    results = []
    for name, cwd, modules in jobs:
        start = time.monotonic()
        cmd = [sys.executable, '-m', 'pytest', '-q', *[m.replace('.', '/') + '.py' for m in modules]]
        with (out / (name + '.log')).open('w') as log:
            r = subprocess.run(cmd, cwd=cwd, env=env, stdout=log, stderr=subprocess.STDOUT, timeout=600)
        txt = (out / (name + '.log')).read_text()
        count = re.search(r'(\d+) passed', txt)
        results.append(dict(name=name, command=cmd, exit_code=r.returncode if count else 99,
                            tests=int(count[1]) if count else None, seconds=time.monotonic() - start))
        print(name, 'PASS' if r.returncode == 0 else 'FAIL', flush=True)
        if r.returncode:
            print(txt[-5000:], flush=True)
    if all(r['exit_code'] == 0 for r in results):
        cmd = [sys.executable, str(here / 'check_v3_real_rows.py'), '--out', str((out / 'real_rows.json').resolve())]
        start = time.monotonic()
        with (out / 'real_rows.log').open('w') as log:
            r = subprocess.run(cmd, cwd=repo, env=env, stdout=log, stderr=subprocess.STDOUT, timeout=600)
        results.append(dict(name='two_real_train_rows', command=cmd, exit_code=r.returncode,
                            tests=0, seconds=time.monotonic() - start))
        print('two_real_train_rows', 'PASS' if r.returncode == 0 else 'FAIL', flush=True)
        if r.returncode:
            print((out / 'real_rows.log').read_text()[-5000:], flush=True)
    after = {str(p.relative_to(repo)): sha(p) for folder in (here, source)
             for p in sorted(folder.rglob('*.py'))}
    changed = before != after
    passed = not changed and all(r['exit_code'] == 0 for r in results)
    save_json(out / 'focused_check_receipt.json', dict(
        status='passed' if passed else 'failed', recipe='place_v3_20261012',
        checks=results, test_count=sum(r['tests'] or 0 for r in results),
        code_sha256=before, code_changed_during_checks=changed,
        device='cpu', cloud_operations='none', training='not_run_on_real_data',
        empirical_validation='not_run', human_validation='not_run'))
    return 0 if passed else 1


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', required=True, type=Path)
    sys.exit(checks(p.parse_args().out))
