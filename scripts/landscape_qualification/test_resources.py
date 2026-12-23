"""Known counter examples and missing-device guards for passive observations."""
import unittest
from unittest import mock

from scripts.landscape_qualification import resources as r


class ResourceTests(unittest.TestCase):
    def test_guest_time_is_not_double_counted(self):
        ticks = r.cpu_ticks("cpu 100 2 30 500 4 5 6 7 80 1\ncpu0 1 2")
        self.assertEqual(sum(ticks.values()), 654)
        self.assertEqual(ticks["idle"], 500)

    def test_mount_escape_and_root_exclusion(self):
        mounts = r.mounted_disks("1 0 8:1 / / rw - ext4 /dev/a rw\n"
                                "2 0 8:2 / /media/jubooz/Drive\\040One rw - ext4 /dev/b rw")
        self.assertEqual(mounts, [{"path": "/media/jubooz/Drive One", "major_minor": "8:2"}])
        counts = r.disk_counters("8 2 sda2 10 0 22 3 20 0 44 7 0 9 11\n"
                                "8 1 sda1 99 0 88 7 66 0 55 4 0 3 2", mounts)
        self.assertEqual(counts["8:2"]["read_bytes"], 22 * 512)
        self.assertEqual(counts["8:2"]["write_bytes"], 44 * 512)
        self.assertEqual(counts["8:2"]["io_ms"], 9)
        self.assertEqual(set(counts), {"8:2"})

    def test_gpu_query_failure_is_unknown_not_idle(self):
        with mock.patch.object(r.subprocess, "run", return_value=mock.Mock(returncode=1)):
            result = r.command_csv(["not-used"], ["uuid"])
        self.assertEqual(result["status"], "unavailable")
        self.assertNotIn("rows", result)
        with mock.patch.object(r.subprocess, "run", return_value=mock.Mock(returncode=0, stdout="")):
            self.assertEqual(r.command_csv([], ["uuid"]), {"status": "observed", "rows": []})

    def test_output_mount_disappearance_or_replacement_is_rejected(self):
        output = mock.Mock()
        output.stat.return_value.st_dev = 12
        mount = {"path": "/media/jubooz/DATA", "major_minor": "8:1"}
        with mock.patch.object(r, "mounted_disks", return_value=[mount]):
            self.assertTrue(r.output_volume_matches(output, 12, mount))
            self.assertFalse(r.output_volume_matches(output, 99, mount))
        with mock.patch.object(r, "mounted_disks", return_value=[]):
            self.assertFalse(r.output_volume_matches(output, 12, mount))

    def test_nonfinite_floor_cannot_disable_reserve(self):
        for floor in (float("nan"), float("inf"), 0):
            with self.assertRaises(ValueError):
                r.run(mock.Mock(), 60, 60, floor)


if __name__ == "__main__":
    unittest.main()
