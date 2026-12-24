"""The supervised worker: the only process that opens the source. Started by ``supervisor.supervise``.

It loads the job documents with size bounds and digests, builds the bounded shard source from the admitted
lineage, admits the run and executes the unchanged roster. Whatever happens, it leaves one final report in
the supervision directory: the complete stage report of the operation, including the publication and closure
stages that the run directory's own timing file cannot contain, the separated source byte counters, and the
identity of the code that was executed.
"""
from __future__ import annotations

import hashlib
import json
import os
import resource
import sys
import time
from pathlib import Path


def _final(folder, attempt, report):
    data = (json.dumps(report, sort_keys=True, default=str) + '\n').encode()
    name = f'worker_{attempt:03d}.json'
    # ``folder`` is the supervisor's pinned directory descriptor, not a path
    fd = os.open(name, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600, dir_fd=folder)
    try:
        os.write(fd, data)
        os.fsync(fd)
    finally:
        os.close(fd)


def main(argv):
    job_path, job_sha256, folder, attempt, launched = argv[0], argv[1], int(argv[2]), int(argv[3]), float(argv[4])
    entered = time.monotonic()
    from . import evaluate
    from .contract import Approval, Contract
    from .design import Roster
    from .receipts import OperationTimer, ResourceBoundError, code_hashes, process_io
    from .shards import GeneratedShardSource
    from .supervisor import MAX_DOCUMENT_BYTES, MAX_JOB_BYTES, bounded_bytes, validate_job
    loader = globals().get('__loader__')
    report = {'schema': 'landscape_qualification.city_worker_report/1', 'attempt': attempt, 'state': 'failed',
              'code_bundle_sha256': getattr(loader, 'bundle_sha256', None), 'code': code_hashes(),
              'code_origin': 'verified bundle' if hasattr(loader, 'executed_sha256') else 'files on disk (unsupervised)',
              'pid': os.getpid(),
              'phases_s': {'launch_to_main': entered - launched, 'imports_in_main': time.monotonic() - entered}}
    timer, source, code = OperationTimer('synthetic'), None, 3
    try:
        mark = time.monotonic()
        job = validate_job(json.loads(bounded_bytes(job_path, MAX_JOB_BYTES, job_sha256)))
        documents = {name: bounded_bytes(job[name]['path'], job[name]['bytes'], job[name]['file_sha256'])
                     for name in ('contract', 'lineage')}
        contract = Contract(json.loads(documents['contract']))
        approval = Approval.load(job['approval']['path'], job['approval_sha256'], max_bytes=job['approval']['bytes'])
        lineage = json.loads(documents['lineage'])
        report['phases_s']['documents_and_contract'] = time.monotonic() - mark
        mark = time.monotonic()
        rows = [r['global_index'] for r in contract.images.values() if r['role'] in job['roles']]
        source = GeneratedShardSource(job['graph_root'], job['bank_root'], lineage, job['lineage_plan_sha256'],
                                      admitted_rows=rows, code={'bundle_sha256': report['code_bundle_sha256']})
        admission = approval.admit(contract, source.binding(), tuple(job['roles']))
        if {contract.images[u]['global_index'] for u in admission.uids} != set(rows):
            raise PermissionError('Admitted rows differ from the rows handed to the reader')
        roster = Roster(**job['roster'])
        report['phases_s']['source_plan_recheck_and_admission'] = time.monotonic() - mark
        mark = time.monotonic()
        evaluate.run(source, admission, roster, Path(job['run_root']) / 'run', timer=timer)
        report['phases_s']['run_including_publication_and_closure'] = time.monotonic() - mark
        report['summary_file_sha256'] = hashlib.sha256(bounded_bytes(
            Path(job['run_root']) / 'run' / 'summary' / 'summary.json', MAX_DOCUMENT_BYTES)).hexdigest()
        report['state'], code = 'completed', 0
    except BaseException as error:                      # every ending leaves a report; nothing is retried
        report['error'] = {'type': type(error).__name__, 'message': str(error)[:2000]}
        code = 4 if isinstance(error, ResourceBoundError) else 3
    finally:
        mark = time.monotonic()
        if source is not None:
            report['source_accounting'] = dict(source.accounting)
            report['source_binding_checks'] = source.accounting.get('binding_checks')
            source.close()
        report['phases_s']['source_close'] = time.monotonic() - mark
        usage = resource.getrusage(resource.RUSAGE_SELF)
        report.update(stages=timer.report(), process_io=process_io(),
                      rusage={'user_cpu_s': usage.ru_utime, 'system_cpu_s': usage.ru_stime,
                              'peak_rss_bytes': usage.ru_maxrss * 1024},
                      launch_to_report_s=time.monotonic() - launched,
                      after_this_report='writing this report and interpreter exit; covered by the supervisor record')
        _final(folder, attempt, report)
    return code
