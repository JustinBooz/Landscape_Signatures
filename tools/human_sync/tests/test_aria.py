"""Timing semantics and SDK callback checks without devices or network access."""
from datetime import timedelta
from types import SimpleNamespace
import unittest

from tools.human_sync.aria import AriaHttpReceiver, sample_ticsync, timedelta_ns


class Sync:
    def __init__(self, valid=True):
        self.valid = valid
        self.queries = []

    def is_connected(self):
        return True

    def is_valid(self):
        return self.valid

    def remote_timestamp_ns_from_local(self, stamp):
        self.queries.append(stamp)
        return 2 * stamp + 12345


class FakeReceiver:
    def __init__(self, **kwargs):
        self.callbacks = {}
        self.sync = Sync()

    def set_server_config(self, config):
        self.config = config

    def register_eye_gaze_callback(self, fn):
        self.callbacks["eye_gaze"] = fn

    def register_imu_callback(self, fn):
        self.callbacks["imu"] = fn

    def register_vio_high_frequency_callback(self, fn):
        self.callbacks["vio"] = fn


class AriaTimingTest(unittest.TestCase):
    def test_clock_pair_uses_exact_query_not_receipt(self):
        sync = Sync()
        ticks = iter((100, 110, 130))
        record = sample_ticsync(sync, lambda: next(ticks))
        self.assertEqual(sync.queries, [110])
        self.assertEqual(record["device_time_ns"], 12565)
        self.assertEqual(record["host_monotonic_ns"], 110)
        self.assertEqual(record["query_before_ns"], 100)
        self.assertEqual(record["query_after_ns"], 130)
        self.assertTrue(record["valid"])

    def test_invalid_sync_never_fabricates_capture_mapping(self):
        sync = Sync(False)
        record = sample_ticsync(sync, lambda: 100)
        self.assertFalse(record["valid"])
        self.assertIsNone(record["device_time_ns"])
        self.assertEqual(sync.queries, [])

    def test_timedelta_conversion_is_integer_exact(self):
        value = timedelta(days=12, seconds=54321, microseconds=987654)
        self.assertEqual(timedelta_ns(value), (12 * 86400 + 54321) * 10**9 + 987654000)

    def test_capture_and_host_receipt_remain_distinct(self):
        events = []
        receiver = AriaHttpReceiver(None, "/unused-test-session.vrs", events.append,
                                    receiver_class=FakeReceiver, clock_ns=lambda: 999999999)
        gaze = SimpleNamespace(tracking_timestamp=timedelta(microseconds=765432),
                               yaw=0.4, pitch=-0.1, depth=float("nan"),
                               combined_gaze_valid=False)
        receiver.on_eye_gaze(gaze, device_id="glasses")
        self.assertEqual(events[0]["device_time_ns"], 765432000)
        self.assertEqual(events[0]["host_receipt_ns"], 999999999)
        self.assertIsNone(events[0]["values"]["depth"])
        self.assertFalse(events[0]["values"]["combined_gaze_valid"])
        motion = SimpleNamespace(capture_timestamp_ns=1111, accel_msec2=[1, 2, 3],
                                 gyro_radsec=[0, 0, 0], accel_valid=True, gyro_valid=True)
        receiver.on_imu(motion, "imu-right", device_id="glasses")
        self.assertEqual(events[1]["device_time_ns"], 1111)
        self.assertEqual(events[1]["values"]["sensor_label"], "imu-right")

    def test_other_device_is_not_mixed_into_common_mapping(self):
        events = []
        receiver = AriaHttpReceiver(None, "/unused-test-session.vrs", events.append,
                                    expected_device_id="chosen", receiver_class=FakeReceiver,
                                    clock_ns=lambda: 123)
        receiver.on_eye_gaze(SimpleNamespace(tracking_timestamp=timedelta()), device_id="other")
        self.assertEqual(events[0]["kind"], "aria_error")
        self.assertEqual(events[0]["error"], "unexpected_device")


if __name__ == "__main__":
    unittest.main()
