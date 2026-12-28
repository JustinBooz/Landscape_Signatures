"""Generated-only standalone direct-gather verifier compatibility test."""
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

from resource_route import run_one, write_one
from test_resource_route import FakeEngine, fixture
from verify_resource_route import validate_stored_counts


HERE=Path(__file__).resolve().parent


def authentic_counts(labels):
    import torch
    torch.set_num_threads(1)
    source=HERE.parents[1]/'cloud/biel/teacher_core.py'
    spec=importlib.util.spec_from_file_location('teacher_core_verifier_fixture',source)
    core=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(core)
    qk=torch.zeros((1,5+1089,1),dtype=torch.float32)
    return np.stack([
        core.reduce_attention(qk,qk,1.0,np.where(lab==255,-1,lab.astype(np.int64)))['counts'].numpy()
        for lab in labels
    ])


class VerifierCountCompatibilityTest(unittest.TestCase):
    def test_generated_archive_standalone_direct_gather(self):
        chw,row,forward=fixture()
        native=FakeEngine(forward).batch(chw[None],[row],check_hooks=True)[0]
        counts=authentic_counts(native['labels'])
        self.assertEqual(counts.dtype,np.float32)
        result=run_one(FakeEngine(forward,counts_override=counts),chw,row,
                       retain_verification_tokens=True)
        self.assertEqual(result['counts'].tobytes(),counts.tobytes())
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            archived=root/'row'
            write_one(result,archived,cap=64<<20)
            archive_bytes=(archived/'arrays.npz').stat().st_size
            self.assertLess(archive_bytes,64<<20)
            expected=hashlib.sha256((archived/'completion.json').read_bytes()).hexdigest()
            output=root/'review.json'
            command=[sys.executable,str(HERE/'verify_resource_route.py'),
                     '--row-dir',str(archived),
                     '--expected-completion-sha256',expected,
                     '--expected-observation-id',row['observation_id'],
                     '--max-read-bytes',str(128<<20),
                     '--output',str(output)]
            subprocess.run(command,check=True,capture_output=True,text=True)
            review=json.loads(output.read_text())
            self.assertEqual(review['compared_nonempty_means'],36)
            self.assertLessEqual(review['conservative_logical_read_bytes'],128<<20)
            self.assertLessEqual(3*archive_bytes+review['conservative_logical_read_bytes'],256<<20)
            self.assertEqual(review['completion_sha256'],expected)

    def test_fractional_nonfinite_out_of_range_and_mismatch_refused(self):
        literal=np.zeros((4,8),np.int64)
        validate_stored_counts(literal.copy(),literal)
        validate_stored_counts(literal.astype(np.float32),literal)
        for value,pattern in ((.5,'exact integers'),(np.nan,'finite exact'),
                              (np.inf,'finite exact'),(-1,'finite exact'),
                              (1090,'finite exact'),(1,'count closure')):
            counts=literal.astype(np.float32)
            counts[0,0]=value
            with self.assertRaisesRegex(ValueError,pattern):
                validate_stored_counts(counts,literal)


if __name__=='__main__':unittest.main()
