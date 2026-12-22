#!/usr/bin/env python3
"""Bounded deterministic tests of dispatch, barriers, identities and failures."""
from collections import Counter
from threading import Barrier, Event, Lock, Thread, current_thread
import time
import unittest

import multilevel_region_dispatch_20261009 as D


def job(scope='city-test', level=30, family='adaptive'):
    return dict(scope=scope, family=family, level=level)


class DispatchTests(unittest.TestCase):
    def test_classification_order_and_default_workers(self):
        jobs = [job('city-a', 100), job('national', 100), job('city-b', 30),
                job('national', 3, 'gaussian'), job('city-a', 30), job('city-b', 10)]
        primary, = D.phase_batches(jobs, 'primary')
        self.assertEqual(primary.jobs, tuple(jobs))
        self.assertEqual(primary.workers, 2)
        batches = D.phase_batches(jobs, 'diagnostics')
        self.assertEqual([batch.name for batch in batches], ['national', 'city_support30', 'city_remaining'])
        self.assertEqual([batch.workers for batch in batches], [2, 4, 4])
        self.assertEqual([batch.jobs for batch in batches], [(jobs[1], jobs[3]), (jobs[2], jobs[4]), (jobs[0], jobs[5])])
        self.assertEqual(Counter(D.job_key(j) for batch in batches for j in batch.jobs),
                         Counter(map(D.job_key, jobs)))

    def test_validation_and_empty_inputs(self):
        for bad in [0, -1, 5, 1.0, '4', True, None]:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                D.phase_batches([job()], 'diagnostics', city_workers=bad)
        for count in [1, 2, 3, 4]:
            self.assertEqual(D.phase_batches([job()], 'diagnostics', count)[0].workers, count)
        with self.assertRaisesRegex(ValueError, 'Duplicate'):
            D.phase_batches([job(), dict(job(), extra='same identity')], 'diagnostics')
        with self.assertRaises(ValueError):
            D.phase_batches([job('unknown')], 'diagnostics')
        with self.assertRaises(ValueError):
            D.phase_batches([job()], 'other')
        with self.assertRaises(ValueError):
            D.run_batch(D.Batch('invalid', 'diagnostics', 5, (job(),)), lambda *_: 0)
        self.assertEqual(D.run_phase([], 'diagnostics', lambda *_: self.fail('Empty phase invoked a callback')), ())
        empty, = D.run_phase([], 'primary', lambda *_: self.fail('Empty batch invoked a callback'))
        self.assertEqual(empty.outcomes, ())

    def test_concurrency_bounds_once_only_and_pinned_worker_identity(self):
        for workers in range(1, 5):
            with self.subTest(workers=workers):
                gate, lock = Barrier(workers), Lock()
                active = set()
                calls, observed = [], {}
                threads = set()
                maximum = [0]
                jobs = tuple(job(level=i) for i in range(1, 18))

                def callback(item, phase, gpu):
                    key, thread = D.job_key(item), current_thread().name
                    with lock:
                        self.assertNotIn(key, active)
                        active.add(key)
                        calls.append(key)
                        first_for_thread = thread not in threads
                        threads.add(thread)
                        observed[key] = (thread, gpu)
                        maximum[0] = max(maximum[0], len(active))
                    if first_for_thread:
                        gate.wait(timeout=3)
                    time.sleep(.001 * (1 + item['level'] % 3))
                    with lock:
                        active.remove(key)
                    return 0

                result = D.run_batch(D.Batch('bounded', 'diagnostics', workers, jobs), callback)
                self.assertEqual(result.failure_count, 0)
                self.assertEqual(maximum[0], workers)
                self.assertEqual(Counter(calls), Counter(map(D.job_key, jobs)))
                self.assertEqual([item.key for item in result.outcomes], list(map(D.job_key, jobs)))
                per_worker = {}
                for item in result.outcomes:
                    self.assertLess(item.worker_id, workers)
                    self.assertEqual(item.gpu_id, item.worker_id % 2)
                    thread, gpu = observed[item.key]
                    self.assertEqual(gpu, item.gpu_id)
                    self.assertEqual(per_worker.setdefault(item.worker_id, thread), thread)
                self.assertEqual(len(per_worker), workers)

    def test_queue_eliminates_static_lane_blocking(self):
        blocked, stolen, release = Event(), Event(), Event()
        results, errors = [], []
        lock = Lock()
        callback_threads = {}

        def callback(item, phase, gpu):
            with lock:
                callback_threads[item['level']] = current_thread().name
            if item['level'] == 1:
                blocked.set()
                if not release.wait(3):
                    raise TimeoutError('Test did not release blocked job')
            if item['level'] == 3:
                stolen.set()
            return 0

        def coordinate():
            try:
                results.append(D.run_batch(D.Batch('steal', 'diagnostics', 2,
                                                   tuple(job(level=i) for i in range(1, 7))), callback))
            except BaseException as error:
                errors.append(error)

        runner = Thread(target=coordinate)
        runner.start()
        try:
            self.assertTrue(blocked.wait(2))
            self.assertTrue(stolen.wait(2), 'Job3 waited for its old static-lane predecessor')
            self.assertNotEqual(callback_threads[1], callback_threads[3])
        finally:
            release.set()
            runner.join(timeout=3)
        self.assertFalse(runner.is_alive())
        self.assertEqual(errors, [])
        self.assertEqual(len(results[0].outcomes), 6)
        self.assertEqual(results[0].failure_count, 0)

    def test_phase_barriers_and_complete_failure_accounting(self):
        jobs = [job('city-a', 10), job('national', 100), job('city-a', 30),
                job('national', 1, 'gaussian'), job('city-b', 30), job('city-b', 10), job('city-c', 100)]
        nation = {D.job_key(j) for j in jobs if j['scope'] == 'national'}
        support30 = {D.job_key(j) for j in jobs if j['scope'] != 'national' and j['level'] == 30}
        lock, finished, calls = Lock(), set(), []

        def callback(item, phase, gpu):
            key = D.job_key(item)
            with lock:
                if item['scope'] != 'national':
                    self.assertTrue(nation <= finished, 'City ran before every national callback finished')
                    if item['level'] != 30:
                        self.assertTrue(support30 <= finished, 'Other city level ran before support30 finished')
                calls.append(key)
            time.sleep(.002)
            try:
                if item == jobs[1]:
                    return 7
                if item == jobs[2]:
                    raise RuntimeError('ordinary callback failure')
                if item == jobs[5]:
                    return None
                return 0
            finally:
                with lock:
                    finished.add(key)

        batches = D.run_phase(jobs, 'diagnostics', callback, city_workers=3)
        outcomes = [item for batch in batches for item in batch.outcomes]
        self.assertEqual(Counter(calls), Counter(map(D.job_key, jobs)))
        self.assertEqual(len(outcomes), len(jobs))
        self.assertEqual(sum(batch.failure_count for batch in batches), 3)
        by_key = {item.key: item for item in outcomes}
        self.assertEqual(by_key[D.job_key(jobs[1])].returncode, 7)
        self.assertIsNone(by_key[D.job_key(jobs[1])].exception)
        self.assertEqual(by_key[D.job_key(jobs[2])].exception, 'RuntimeError: ordinary callback failure')
        self.assertIn('expected an integer returncode', by_key[D.job_key(jobs[5])].exception)
        self.assertEqual(sum(len(batch.exceptions) for batch in batches), 2)

    def test_callback_cannot_relabel_accounted_job(self):
        original = job()

        def callback(item, phase, gpu):
            item['scope'] = 'city-changed'
            return 0

        result, = D.run_phase([original], 'primary', callback)
        self.assertEqual(original['scope'], 'city-test')
        self.assertEqual(result.outcomes[0].job, original)

    def test_cancellation_is_not_swallowed_as_an_ordinary_failure(self):
        class Cancelled(BaseException):
            pass

        def callback(*args):
            raise Cancelled('stop scheduling')

        with self.assertRaisesRegex(Cancelled, 'stop scheduling'):
            D.run_batch(D.Batch('cancel', 'diagnostics', 2, (job(),)), callback)


if __name__ == '__main__':
    unittest.main()
