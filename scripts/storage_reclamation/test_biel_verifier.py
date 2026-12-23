"""Small restart/corruption fixtures for the read-only duplicate verifier."""
import contextlib
import fcntl
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import verify_biel_duplicate as V


class VerificationJournalTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        base = Path(self.temp.name)
        self.source, self.duplicate, self.out = [base/n for n in ('source','duplicate','out')]
        files = {}
        for name, value in [('teacher/a.npz', b'first'), ('teacher/b.npz', b'second')]:
            for root in (self.source, self.duplicate):
                p = root/name
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_bytes(value)
            files[name] = {'bytes': len(value), 'sha256': V.sha(self.source/name)}
        for root in (self.source, self.duplicate):
            (root/'manifest.json').write_text(json.dumps({'files': files}))
        self.identity = patch.object(V, 'MANIFEST_SHA', V.sha(self.source/'manifest.json'))
        self.identity.start()
        self.addCleanup(self.identity.stop)
        self.run_verify()

    def run_verify(self):
        with contextlib.redirect_stdout(io.StringIO()):
            return V.verify(self.source, self.duplicate, self.out)

    def test_unterminated_valid_last_line_is_rechecked(self):
        journal = self.out/'verified_files.jsonl'
        journal.write_bytes(journal.read_bytes().rstrip(b'\n'))
        result = self.run_verify()
        self.assertTrue(journal.read_bytes().endswith(b'\n'))
        self.assertEqual(result['resumed_files'], 1)
        self.assertEqual(len([json.loads(x) for x in journal.read_text().splitlines()]), 2)

    def test_partial_final_line_is_rechecked(self):
        journal = self.out/'verified_files.jsonl'
        data = journal.read_bytes()
        journal.write_bytes(data[:-20])
        result = self.run_verify()
        self.assertEqual(result['resumed_files'], 1)
        self.assertTrue(journal.read_bytes().endswith(b'\n'))
        self.assertEqual(len([json.loads(x) for x in journal.read_text().splitlines()]), 2)

    def test_corruption_is_not_hidden_by_resume(self):
        (self.duplicate/'teacher/a.npz').write_bytes(b'wrong')
        with self.assertRaises(ValueError):
            self.run_verify()

    def test_concurrent_verifier_is_refused(self):
        with (self.out/'verification.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            with self.assertRaises(BlockingIOError):
                self.run_verify()

    def test_unlisted_teacher_is_refused(self):
        (self.duplicate/'teacher/unknown.npz').write_bytes(b'unlisted')
        with self.assertRaises(ValueError):
            self.run_verify()


if __name__ == '__main__':
    unittest.main()
