#!/usr/bin/env python3
"""Scheduling only; no numerical imports, processes, files or services on import.

``phase_batches`` preserves the supplied primary order with two workers. For
diagnostics it creates national (two workers), city support30, and remaining
city batches, in that order. ``run_phase`` fully joins each batch before the
next. City worker count is configurable from one to four (default four).

Each batch uses one shared FIFO queue. Worker IDs are fixed for the lifetime
of a worker and map to GPU arguments as worker_id % 2. The callback contract is
the existing ``run_job(job, phase, gpu) -> integer returncode``. Queue priority
is dispatch order, not completion order. Callback exceptions and nonzero codes
are collected without abandoning other jobs; cancellation via BaseException
propagates after in-flight callbacks finish. There is no retry in this helper.

The caller owns checkpoint reuse, process limits, numerical GPU routing,
durable status, and inter-process exclusivity. The GPU argument alone does not
override any backend choice inside run_job. No job may appear twice in a phase.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from numbers import Integral
from queue import Empty, Queue
from threading import Event
from typing import Callable, Iterable, Mapping, Any

Job = dict[str, Any]
RunJob = Callable[[Job, str, int], int]


def _worker_count(value):
    if isinstance(value, bool) or not isinstance(value, Integral) or not 1 <= value <= 4:
        raise ValueError('Worker count must be an integer from 1 through 4')
    return int(value)


def job_key(job: Mapping[str, Any]) -> str:
    scope, family, level = job.get('scope'), job.get('family'), job.get('level')
    if not isinstance(scope, str) or not (scope == 'national' or (scope.startswith('city-') and len(scope) > 5)):
        raise ValueError(f'Unknown national/city scope: {scope!r}')
    if family not in ('adaptive', 'gaussian'):
        raise ValueError(f'Unknown region family: {family!r}')
    if isinstance(level, bool) or not isinstance(level, Integral) or level < 1:
        raise ValueError(f'Level must be a positive integer: {level!r}')
    return f'{scope}/{family}_{int(level):05d}'


def _jobs(jobs: Iterable[Mapping[str, Any]]) -> tuple[Job, ...]:
    copied = tuple(dict(job) for job in jobs)
    seen = set()
    for job in copied:
        key = job_key(job)
        if key in seen:
            raise ValueError(f'Duplicate job in phase: {key}')
        seen.add(key)
    return copied


@dataclass(frozen=True)
class Batch:
    name: str
    phase: str
    workers: int
    jobs: tuple[Job, ...]


@dataclass(frozen=True)
class JobResult:
    job: Job
    phase: str
    worker_id: int
    gpu_id: int
    returncode: int | None
    exception: str | None

    @property
    def key(self):
        return job_key(self.job)

    @property
    def failed(self):
        return self.exception is not None or self.returncode != 0


@dataclass(frozen=True)
class BatchResult:
    batch: Batch
    # Input order, irrespective of callback completion order.
    outcomes: tuple[JobResult, ...]

    @property
    def failure_count(self):
        return sum(result.failed for result in self.outcomes)

    @property
    def exceptions(self):
        return tuple(result for result in self.outcomes if result.exception is not None)


def phase_batches(jobs: Iterable[Mapping[str, Any]], phase: str,
                  city_workers: int = 4) -> tuple[Batch, ...]:
    workers = _worker_count(city_workers)
    ordered = _jobs(jobs)
    if phase == 'primary':
        return (Batch('primary', phase, 2, ordered),)
    if phase != 'diagnostics':
        raise ValueError(f'Unsupported phase: {phase!r}')
    national = tuple(job for job in ordered if job['scope'] == 'national')
    cities = tuple(job for job in ordered if job['scope'] != 'national')
    is_support30 = lambda job: job['family'] == 'adaptive' and job['level'] == 30
    support30 = tuple(job for job in cities if is_support30(job))
    remaining = tuple(job for job in cities if not is_support30(job))
    return tuple(Batch(name, phase, count, selected) for name, count, selected in
                 [('national', 2, national), ('city_support30', workers, support30),
                  ('city_remaining', workers, remaining)] if selected)


def run_batch(batch: Batch, run_job: RunJob) -> BatchResult:
    """Run each job once; return every ordinary failure in input order.

    Different workers can receive successive jobs from either former static
    lane. Worker identity, rather than job index, determines the GPU argument.
    Exceptions include their class and text for the caller's durable status.
    """
    workers = _worker_count(batch.workers)
    if batch.phase not in ('primary', 'diagnostics'):
        raise ValueError(f'Unsupported phase: {batch.phase!r}')
    jobs = _jobs(batch.jobs)
    pending = Queue()
    for index, job in enumerate(jobs):
        pending.put((index, job))
    results: list[JobResult | None] = [None] * len(jobs)
    abort = Event()

    def worker(worker_id):
        gpu_id = worker_id % 2
        while not abort.is_set():
            try:
                index, job = pending.get_nowait()
            except Empty:
                return
            try:
                try:
                    code = run_job(dict(job), batch.phase, gpu_id)
                    if not isinstance(code, Integral):
                        raise TypeError(f'run_job returned {type(code).__name__}; expected an integer returncode')
                    outcome = JobResult(job, batch.phase, worker_id, gpu_id, int(code), None)
                except Exception as error:
                    outcome = JobResult(job, batch.phase, worker_id, gpu_id, None,
                                        f'{type(error).__name__}: {error}')
                except BaseException:
                    abort.set()
                    raise
                results[index] = outcome
            finally:
                pending.task_done()

    if jobs:
        with ThreadPoolExecutor(max_workers=workers, thread_name_prefix=f'region-{batch.name}') as pool:
            futures = [pool.submit(worker, worker_id) for worker_id in range(workers)]
            for future in futures:
                future.result()
    if any(result is None for result in results):
        raise RuntimeError('Dispatcher lost a job result')
    return BatchResult(batch, tuple(results))


def run_phase(jobs: Iterable[Mapping[str, Any]], phase: str, run_job: RunJob,
              city_workers: int = 4) -> tuple[BatchResult, ...]:
    """Apply complete batch barriers, preserving ordinary failure accounting."""
    return tuple(run_batch(batch, run_job) for batch in phase_batches(jobs, phase, city_workers))
