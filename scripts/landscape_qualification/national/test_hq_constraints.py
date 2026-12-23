"""Generated parameters only; no saved production parameters or observations."""
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

import torch

from scripts.landscape_qualification.national import hq_constraints as C
from graph_pipeline.explanatory_axes.multilevel import model as M


def file_spec(p):
    return dict(path=str(p), bytes=p.stat().st_size, sha256=hashlib.sha256(p.read_bytes()).hexdigest())


def fixture(root, mutation=None, unsupported=False, q=1):
    """Known answer: W=e1,e2; a balanced B field of unit weighted norm."""
    root = Path(root)
    inputs, output = root / "inputs", root / "output"
    inputs.mkdir(); output.mkdir()
    W = torch.eye(4, dtype=torch.float64)[:, :2].contiguous()
    B = torch.zeros((2, 64, q), dtype=torch.float64).permute(1, 0, 2)
    for k in range(q):
        B[:32, k, k] = 1; B[32:, k, k] = -1
    pi = torch.full((64,), 1 / 64, dtype=torch.float64)
    if unsupported:
        pi[0] = 0; pi[1:] = 1 / 63
        B.zero_()
        for k in range(q):
            B[1:32, k, k] = (63 / 62) ** .5; B[32:63, k, k] = -(63 / 62) ** .5
    sd = dict(W=W, B=B, mu_c=torch.zeros((64, 4), dtype=torch.float64),
              mu=torch.zeros(4, dtype=torch.float64), pi=pi, pen=dict(C.PENALTIES), heads=None)
    schema = dict(tensors={n:dict(shape=list(v.shape), strides=list(v.stride()), storage_offset=v.storage_offset(),
                                 logical_bytes=v.numel()*8, storage_bytes=v.untyped_storage().nbytes())
                          for n,v in sd.items() if isinstance(v,torch.Tensor)},
                  pi=dict(unsupported_cells=[0] if unsupported else []),
                  penalties=dict(C.PENALTIES), heads_is_none=True, checkpoint=dict(trial_hash="1"*64))
    blob = dict(version=1,state=sd,acc=None,extra=dict(trial_hash="1"*64,patch_values=[2.,1.]))
    if mutation:
        mutation(blob)
    state = inputs / "patch_state.pt"
    torch.save(blob,state)
    axes = inputs / "axes.npz"
    axes.write_bytes(b"GENERATED PAIR IDENTITY ONLY; arrays are deliberately absent")
    sf, af = file_spec(state), file_spec(axes)
    schema["payload"] = dict(sha256=sf["sha256"], bytes=sf["bytes"])
    numeric = dict(numerics=dict(orthonormality_tol=1e-12,constraint_tol=1e-10))
    numeric["numerics_sha256"] = C.sha(C.canonical(numeric["numerics"]))
    sources = {k:file_spec(p) for k,p in C.source_paths().items()}
    visual = dict(numerics_sha256=numeric["numerics_sha256"], code={k:sources[k]["sha256"] for k in ("model","fit","moments","production")},
                  products={"/generated/"+"1"*64+"/patch_state.pt":sf, "/generated/"+"1"*64+"/axes.npz":af})
    trans = dict(transform_binding=dict(visual_state_sha256=sf["sha256"],axes_file_sha256=af["sha256"],
                 model_id="1"*64,h=2,q=q,score_definition="visual_raw_unscaled_row_scores_v1"))
    meta = dict(trial_hash="1"*64,patch_dimensions=2,scene_dimensions=2+q)
    files = dict(state=sf,axes=af)
    for key,value in dict(visual_receipt=visual,schema_receipt=schema,transform_receipt=trans,
                          axes_metadata=meta,historical_numerics=numeric).items():
        p=inputs/(key+".json"); p.write_text(json.dumps(value)); files[key]=file_spec(p)
    with C.PinnedReportDirectory(output) as pinned:
        identity = dict(zip(("device","inode","mount_id"),pinned.expected))
    return dict(version=1,scope="generated_parameters_only",approved=True,approved_by="generated fixture test only",
                model_id="1"*64,fixture_root=str(inputs),files=files,sources=sources,
                output=dict(path=str(output),**identity),
                limits=dict(threads=1,gate_available_bytes=2<<30,available_floor_bytes=1<<20,
                            rss_stop_bytes=1<<30,wall_seconds=30,poll_seconds=.05,receipt_budget_bytes=1<<20))


def rewrite_metadata(a, role, mutate):
    p=Path(a["files"][role]["path"])
    x=json.loads(p.read_text()); mutate(x); p.write_text(json.dumps(x)); a["files"][role]=file_spec(p)


class ConstraintCheckerTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        self.root=Path(self.temp.name)

    def tearDown(self):
        self.temp.cleanup()

    def test_known_answer_original_producer_and_no_consumer_calls(self):
        a=fixture(self.root)
        with mock.patch.object(M,"_tables",side_effect=AssertionError("tables forbidden")), \
             mock.patch.object(M,"view_solve",side_effect=AssertionError("inference forbidden")), \
             mock.patch.object(M,"state_from_dict",wraps=M.state_from_dict) as load, \
             mock.patch.object(M,"constraint_residuals",wraps=M.constraint_residuals) as residual:
            r=C.run(a)
        self.assertEqual(load.call_count,1); self.assertEqual(residual.call_count,1)
        self.assertEqual(r["status"],"generated_constraints_passed")
        self.assertEqual(r["residuals"],dict(orthonormality=0.,centring=0.,whitening=0.))
        self.assertEqual(r["finite_values_checked"],460)
        self.assertEqual(r["cost_accounting"]["W_gram_flops_approx"],32)
        self.assertEqual(r["hashes_bytes_read"],r["cost_accounting"]["two_full_hash_passes_bytes"])
        self.assertFalse(r["scope"]["axes_arrays_loaded"])
        self.assertFalse(r["scope"]["population_admitted"])
        self.assertTrue((self.root/"output/receipt.json").is_file())
        self.assertFalse((self.root/"output/failure.json").exists())

    def test_weights_only_mmap_cpu_and_descriptor_load(self):
        a=fixture(self.root)
        with mock.patch.object(torch,"load",wraps=torch.load) as load:
            C.run(a)
        args,kw=load.call_args
        self.assertTrue(args[0].startswith("/proc/self/fd/"))
        self.assertEqual(kw,dict(map_location="cpu",weights_only=True,mmap=True))

    def test_in_memory_rotation_preserves_constraints_known_answer(self):
        def rotate(blob):
            sd=blob["state"];R=torch.tensor([[0.,-1.],[1.,0.]],dtype=torch.float64)
            sd["W"].copy_(sd["W"] @ R)
            sd["B"].copy_(torch.einsum('hk,chq->ckq',R,sd["B"]))
        a=fixture(self.root,rotate)
        # Independently known rotated values stored in the admitted fixture layout.
        self.assertEqual(C.run(a)["residuals"],dict(orthonormality=0.,centring=0.,whitening=0.))

    def test_invalid_constraints_fail(self):
        mutations=[lambda b:b["state"]["W"].mul_(2),lambda b:b["state"]["B"].mul_(2),
                   lambda b:b["state"]["B"].add_(.25)]
        for i,mutation in enumerate(mutations):
            with self.subTest(i=i),tempfile.TemporaryDirectory() as d:
                a=fixture(Path(d),mutation)
                with self.assertRaisesRegex(C.ConstraintCheckError,"constraints"):
                    C.run(a)
                self.assertFalse((Path(d)/"output/receipt.json").exists())
                self.assertTrue((Path(d)/"output/failure.json").is_file())

    def test_nonuniform_pi_and_off_diagonal_whitening(self):
        def nonuniform(blob):
            sd=blob["state"]
            sd["pi"].copy_(torch.arange(1,65,dtype=torch.float64)/2080)
            p=528/2080
            sd["B"][:32].mul_(math.sqrt((1-p)/p))
            sd["B"][32:].mul_(math.sqrt(p/(1-p)))
        a=fixture(self.root,nonuniform,q=2)
        r=C.run(a)
        self.assertLess(r["residuals"]["centring"],1e-14)
        self.assertLess(r["residuals"]["whitening"],1e-14)
        with tempfile.TemporaryDirectory() as d:
            a=fixture(Path(d),lambda b:b["state"]["B"][:,:,1].copy_(b["state"]["B"][:,:,0]),q=2)
            # Each column individually has unit norm but cross-covariance is one.
            with self.assertRaisesRegex(C.ConstraintCheckError,"constraints"):
                C.run(a)

    def test_finite_schema_and_support_refusals(self):
        mutations=[lambda b:b["state"]["W"].fill_(float("nan")),
                   lambda b:b["state"]["mu"].fill_(float("inf")),
                   lambda b:b["state"].update(W=b["state"]["W"].float()),
                   lambda b:b["state"].update(B=b["state"]["B"].contiguous()),
                   lambda b:b["state"]["pi"].mul_(2),
                   lambda b:b["state"]["pi"].__setitem__(0,-1),
                   lambda b:b["state"].update(heads={}),
                   lambda b:b["state"]["pen"].update(lambda_a=.02),
                   lambda b:b.update(acc={}),lambda b:b["extra"].update(trial_hash="2"*64)]
        for i,mutation in enumerate(mutations):
            with self.subTest(i=i),tempfile.TemporaryDirectory() as d:
                a=fixture(Path(d),mutation)
                with mock.patch.object(M,"constraint_residuals",side_effect=AssertionError("too early")), \
                     self.assertRaises(C.ConstraintCheckError):
                    C.run(a)

    def test_unsupported_cells_valid_and_bad_fallback(self):
        a=fixture(self.root,unsupported=True)
        self.assertEqual(C.run(a)["status"],"generated_constraints_passed")
        for mutation in [lambda b:b["state"]["B"][0].fill_(1),lambda b:b["state"]["mu_c"][0].fill_(1)]:
            with tempfile.TemporaryDirectory() as d:
                a=fixture(Path(d),mutation,unsupported=True)
                with self.assertRaisesRegex(C.ConstraintCheckError,"Unsupported"):
                    C.run(a)

    def test_admission_and_resource_refusal_before_parameter_load(self):
        original=fixture(self.root)
        changes=[lambda a:a.update(approved=False),lambda a:a.update(scope="observations"),
                 lambda a:a["sources"]["model"].update(sha256="0"*64),
                 lambda a:a["limits"].update(threads=9),lambda a:a["limits"].update(poll_seconds=float("nan")),
                 lambda a:a["limits"].update(gate_available_bytes=1),
                 lambda a:a["files"]["state"].update(bytes=621040793),
                 lambda a:a.update(model_id=C.MODEL_ID),lambda a:a.update(scope="saved_visual_parameters_only")]
        for i,change in enumerate(changes):
            a=copy.deepcopy(original);change(a)
            with self.subTest(i=i),mock.patch.object(torch,"load",side_effect=AssertionError("not admitted")),self.assertRaises(ValueError):
                C.run(a)

    def test_pair_numerics_and_producer_bindings_fail_before_load(self):
        cases=[("historical_numerics",lambda x:x["numerics"].update(constraint_tol=1e-5)),
               ("visual_receipt",lambda x:x["code"].update(model="0"*64)),
               ("transform_receipt",lambda x:x["transform_binding"].update(axes_file_sha256="0"*64)),
               ("schema_receipt",lambda x:x["payload"].update(sha256="0"*64)),
               ("axes_metadata",lambda x:x.update(scene_dimensions=2))]
        for role,change in cases:
            with self.subTest(role=role),tempfile.TemporaryDirectory() as d:
                a=fixture(Path(d));rewrite_metadata(a,role,change)
                with mock.patch.object(torch,"load",side_effect=AssertionError("not paired")),self.assertRaises(C.ConstraintCheckError):
                    C.run(a)

    def test_metadata_rejection_precedes_parameter_and_axes_hashing(self):
        a=fixture(self.root)
        rewrite_metadata(a,"transform_receipt",lambda x:x["transform_binding"].update(axes_file_sha256="0"*64))
        original=C.BoundFile.digest
        def digest(bound):
            self.assertNotIn(bound.spec["path"],[a["files"][k]["path"] for k in ("state","axes")])
            return original(bound)
        with mock.patch.object(C.BoundFile,"digest",digest),self.assertRaises(C.ConstraintCheckError):
            C.run(a)

    def test_wrong_file_bytes_and_symlink_refused(self):
        a=fixture(self.root)
        p=Path(a["files"]["axes"]["path"]);p.write_bytes(b"x"*a["files"]["axes"]["bytes"])
        with self.assertRaisesRegex(C.ConstraintCheckError,"hash"):
            C.run(a)
        with tempfile.TemporaryDirectory() as d:
            a=fixture(Path(d));p=Path(a["files"]["state"]["path"]);q=p.with_suffix(".real");p.rename(q);p.symlink_to(q)
            with self.assertRaises(OSError):C.run(a)

    def test_input_path_swap_during_residuals_is_refused(self):
        a=fixture(self.root)
        original=M.constraint_residuals
        def swap(state):
            p=Path(a["files"]["state"]["path"]);p.rename(p.with_suffix(".preserved"));p.write_bytes(b"replacement")
            return original(state)
        with mock.patch.object(M,"constraint_residuals",side_effect=swap),self.assertRaises(C.ConstraintCheckError):
            C.run(a)
        self.assertFalse((self.root/"output/receipt.json").exists())

    def test_output_replacement_never_receives_success_or_failure(self):
        a=fixture(self.root)
        original=M.constraint_residuals
        def swap(state):
            p=self.root/"output";p.rename(self.root/"preserved_output");p.mkdir()
            return original(state)
        with mock.patch.object(M,"constraint_residuals",side_effect=swap),self.assertRaises(Exception):
            C.run(a)
        self.assertEqual(list((self.root/"output").iterdir()),[])

    def test_existing_receipt_and_output_binding_refused(self):
        a=fixture(self.root)
        (self.root/"output/previous.json").write_text("preserve")
        with self.assertRaisesRegex(C.ConstraintCheckError,"empty"):
            C.run(a)
        self.assertEqual((self.root/"output/previous.json").read_text(),"preserve")
        a["output"]["inode"]+=1
        with self.assertRaisesRegex(C.ConstraintCheckError,"identity"):
            C.run(a)

    def test_nonfinite_residuals_and_mutation_fail(self):
        for mutation in (False,True):
            with tempfile.TemporaryDirectory() as d:
                a=fixture(Path(d))
                def result(state):
                    if mutation:
                        state.W.add_(0)
                        return dict(C.THRESHOLDS)
                    return dict(orthonormality=float("nan"),centring=0.,whitening=0.)
                with mock.patch.object(M,"constraint_residuals",side_effect=result),self.assertRaises(C.ConstraintCheckError):
                    C.run(a)

    def test_threshold_boundary_not_relaxed(self):
        a=fixture(self.root)
        with mock.patch.object(M,"constraint_residuals",return_value=dict(C.THRESHOLDS)):
            self.assertEqual(C.run(a)["residuals"],C.THRESHOLDS)

    def test_resource_check_is_explicitly_sampled(self):
        a=fixture(self.root)
        with C.PinnedReportDirectory(self.root/"output") as sink:
            watch=C.Watchdog(a["limits"],sink)
            with mock.patch.object(C,"resources_now",return_value=dict(rss_bytes=1,peak_rss_bytes=2<<30,available_bytes=4<<30)), \
                 self.assertRaisesRegex(C.ConstraintCheckError,"Sampled RSS"):
                watch.check()

    def test_outer_failure_survives_reporting_and_formatting_failure(self):
        a=fixture(self.root)
        original=RuntimeError("calculation stopped")
        with mock.patch.object(M,"constraint_residuals",side_effect=original), \
             mock.patch.object(C,"_bounded_error",side_effect=RuntimeError("format failed")):
            with self.assertRaises(RuntimeError) as caught:
                C.run(a)
        self.assertIs(caught.exception,original)

    def test_cli_and_fatal_reporting_failure_subprocess(self):
        a=fixture(self.root);p=self.root/"admission.json";p.write_text(json.dumps(a))
        command=[sys.executable,"-m","scripts.landscape_qualification.national.hq_constraints","--admission",str(p),
                 "--admission-sha256",hashlib.sha256(p.read_bytes()).hexdigest()]
        result=subprocess.run(command,cwd=C.ROOT,text=True,capture_output=True,timeout=30)
        self.assertEqual(result.returncode,0,result.stderr)
        self.assertIn("generated_constraints_passed",result.stdout)
        script='''import time, tempfile
from pathlib import Path
from unittest import mock
from scripts.landscape_qualification.national import hq_constraints as C
with tempfile.TemporaryDirectory() as d:
 with C.PinnedReportDirectory(d) as sink:
  limits=dict(wall_seconds=.02,poll_seconds=.01,rss_stop_bytes=1<<40,available_floor_bytes=1)
  C.PinnedReportDirectory.write_json=lambda *a,**k: (_ for _ in ()).throw(OSError("report failure"))
  w=C.Watchdog(limits,sink);w.thread.start();time.sleep(5)
'''
        result=subprocess.run([sys.executable,"-c",script],cwd=C.ROOT,text=True,capture_output=True,timeout=10)
        self.assertEqual(result.returncode,70,result.stderr)
        script=script.replace('C.PinnedReportDirectory.write_json=lambda', 'C._bounded_error=lambda')
        result=subprocess.run([sys.executable,"-c",script],cwd=C.ROOT,text=True,capture_output=True,timeout=10)
        self.assertEqual(result.returncode,70,result.stderr)


if __name__ == "__main__":
    unittest.main()
