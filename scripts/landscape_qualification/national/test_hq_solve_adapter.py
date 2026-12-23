"""CPU generated-only reference, ownership, failure and setup-count checks."""
from dataclasses import FrozenInstanceError, replace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from graph_pipeline.explanatory_axes.multilevel import model as M
from graph_pipeline.explanatory_axes.multilevel import synth_engine as SE
from . import hq_solve_adapter as A


def fixture(seed=41, *, D=12, H=5, Q=2, allowed=None, sizes=None):
    batch = SE.make_batch(seed, n_captures=7, max_views=2, D=D, coords=False, allowed=allowed, sizes=sizes)
    pen = M.Penalties(alpha=0., lambda_a=.01, lambda_q=.01, lambda_B=.01, lambda_f=0., beta=0.)
    state = SE.make_state([batch], H=H, Q=Q, pen=pen, seed=seed + 1, device="cpu")
    return state, batch


def build(state, *, gemm="float32", route="auto", shrink="kappa", limits=None, source="1" * 64):
    config = A.SolveConfig(gemm, "cpu", route, shrink)
    limits = limits or A.SolveLimits(8 << 20, 32 << 20, 32, 2048, 100000, 1 << 20)
    return A.FrozenVisualSolve(state, state_source_sha256=source, expected_state_content_sha256=A.state_identity(state),
                               config=config, limits=limits)


class AdapterTests(unittest.TestCase):
    def call(self, adapter, batch):
        return adapter.solve(batch, binding_digest=adapter.binding.digest)

    def test_original_multibatch_mask_and_route_parity_and_one_setup(self):
        for H, Q, D in ((5, 2, 12), (66, 1, 70), (5, 0, 12)):
            state, batch = fixture(D=D, H=H, Q=Q)
            for gemm in ("float32", "float64"):
                for route in ("auto", "pooled", "ybar"):
                    with self.subTest(H=H, Q=Q, gemm=gemm, route=route):
                        parts = SE.split(batch, 3)
                        original = M._tables
                        with patch.object(M, "_tables", wraps=original) as setup:
                            references = [M.view_solve(b, state, gemm=getattr(torch, gemm), route=route) for b in parts]
                            self.assertEqual(setup.call_count, len(parts))
                        with patch.object(M, "_tables", wraps=original) as setup:
                            adapter = build(state, gemm=gemm, route=route)
                            for b, expected in zip(parts, references):
                                result = self.call(adapter, b)
                                torch.testing.assert_close(result.theta, expected, rtol=0., atol=0.)
                                self.assertEqual(result.cholesky_fallback_views, 0)
                                self.assertEqual(result.theta.shape[1], H + Q)
                            self.assertEqual(setup.call_count, 1)
                        self.assertEqual(adapter.diagnostics()["table_setup_calls"], 1)
                        self.assertEqual(adapter.diagnostics()["successful_batches"], 3)

    def test_fp64_dense_independent_block_reference(self):
        state, batch = fixture()
        adapter = build(state, gemm="float64")
        expected = M.view_solve_dense(batch, state)
        torch.testing.assert_close(self.call(adapter, batch).theta, expected, rtol=2e-11, atol=2e-11)

    def test_shrink_constants_and_immutable_per_view_arrays_use_original_semantics(self):
        state, batch = fixture()
        for shrink in (0., 1., 2.75, tuple(np.linspace(.2, 3., batch.n_views).tolist())):
            with self.subTest(shrink=type(shrink).__name__):
                adapter = build(state, shrink=shrink)
                expected = M.view_solve(batch, state, shrink=shrink)
                torch.testing.assert_close(self.call(adapter, batch).theta, expected, rtol=0., atol=0.)
        adapter = build(state, shrink=(1.,))
        with self.assertRaisesRegex(ValueError, "per view"):
            self.call(adapter, batch)
        for bad in (lambda tb: 1., [1., 2.], np.array([1., 2.]), float("nan"), -1., "unknown"):
            with self.assertRaises(A.SolveContractError):
                A.SolveConfig("float32", "cpu", "auto", bad)

    def test_owned_noncontiguous_detached_state_survives_all_caller_mutations(self):
        state, batch = fixture()
        state.B = state.B.transpose(0, 1).contiguous().transpose(0, 1)
        self.assertFalse(state.B.is_contiguous())
        state.W.requires_grad_()
        before = M.view_solve(batch, state).detach()
        adapter = build(state)
        old_binding = adapter.binding.digest
        with torch.no_grad():
            state.W.add_(11.); state.B.zero_(); state.mu_c.sub_(17.)
            state.mu.add_(4.); state.pi.zero_()
        state.pen.lambda_a = 99.
        torch.testing.assert_close(self.call(adapter, batch).theta, before, rtol=0., atol=0.)
        self.assertFalse(self.call(adapter, batch).theta.requires_grad)
        self.assertEqual(adapter.binding.digest, old_binding)
        with self.assertRaises(A.SolveContractError):
            A.FrozenVisualSolve(state, state_source_sha256="1" * 64,
                expected_state_content_sha256=adapter.binding.state_content_sha256,
                config=adapter.binding.config, limits=adapter.binding.limits)

    def test_distinct_states_sources_configs_and_output_ownership(self):
        state, batch = fixture()
        first = build(state)
        variants = [build(state, gemm="float64"), build(state, route="pooled"), build(state, shrink=1.),
                    build(state, source="2" * 64), build(fixture(seed=42)[0])]
        self.assertEqual(len({first.binding.digest, *(a.binding.digest for a in variants)}), 6)
        with self.assertRaises(A.SolveContractError):
            first.solve(batch, binding_digest=variants[0].binding.digest)
        result = self.call(first, batch)
        expected = result.theta.clone(); result.theta.fill_(123.)
        torch.testing.assert_close(self.call(first, batch).theta, expected, rtol=0., atol=0.)
        diagnostics = first.diagnostics(); diagnostics["table_setup_calls"] = 99
        self.assertEqual(first.diagnostics()["table_setup_calls"], 1)
        with self.assertRaises(FrozenInstanceError):
            first.binding.config.route = "pooled"
        with self.assertRaises(AttributeError):
            first.binding = variants[0].binding

    def test_zero_codes_masks_and_training_unsupported_cells_preserve_original_solve(self):
        allowed = [c for c in range(64) if c not in (0, 9, 63)]
        state, batch = fixture(allowed=allowed)
        self.assertTrue(bool((state.pi[[0, 9, 63]] == 0).all()))
        batch.val[:] = 0.
        adapter = build(state)
        torch.testing.assert_close(self.call(adapter, batch).theta, M.view_solve(batch, state), rtol=0., atol=0.)
        self.assertGreater(float(self.call(adapter, batch).theta.abs().max()), 0.)
        bad = replace(batch, n_cells=batch.n_cells.copy()); bad.n_cells[0] -= 1
        with self.assertRaisesRegex(ValueError, "n_cells"):
            self.call(adapter, bad)
        bad = replace(batch, tok_cell=batch.tok_cell.copy()); bad.tok_cell[0] = 0
        with self.assertRaisesRegex(ValueError, "usable bits"):
            self.call(adapter, bad)
        self.assertTrue(adapter.diagnostics()["active"])

    def test_direct_solver_pseudoinverse_fallback_is_preserved_and_reported(self):
        state, batch = fixture()
        state.B.zero_(); state.pen.lambda_q = 0.
        original_solve = M._solve_views
        captured = []
        def record(*args, **kwargs):
            out = original_solve(*args, **kwargs); captured.append(out["chol_fail"]); return out
        with patch.object(M, "_solve_views", side_effect=record):
            reference = M.view_solve(batch, state)
            adapter = build(state)
            result = self.call(adapter, batch)
        torch.testing.assert_close(result.theta, reference, rtol=0., atol=0.)
        self.assertEqual(captured, [batch.n_views, batch.n_views])
        self.assertEqual(result.cholesky_fallback_views, batch.n_views)
        self.assertEqual(result.status, "pseudoinverse_fallback")
        self.assertNotIn("converged", result.__dict__)

    def test_explicit_solver_failure_and_nonfinite_output_close_adapter(self):
        state, batch = fixture()
        for failure in ("raise", "nonfinite"):
            adapter = build(state)
            original = M._solve_views
            def fail(*args, **kwargs):
                if failure == "raise":
                    raise RuntimeError("synthetic direct solver failure")
                out = original(*args, **kwargs); out["q"][0, 0] = float("nan"); return out
            with patch.object(M, "_solve_views", side_effect=fail):
                with self.assertRaises((RuntimeError, A.SolveContractError)):
                    self.call(adapter, batch)
            self.assertFalse(adapter.diagnostics()["active"])
            with self.assertRaisesRegex(A.SolveContractError, "invalidated"):
                self.call(adapter, batch)

    def test_invalidation_and_runtime_drift_never_rebuild_silently(self):
        state, batch = fixture()
        adapter = build(state); adapter.invalidate(); adapter.invalidate()
        with self.assertRaisesRegex(A.SolveContractError, "invalidated"):
            self.call(adapter, batch)
        adapter = build(state)
        original = torch.get_float32_matmul_precision()
        try:
            torch.set_float32_matmul_precision("medium" if original != "medium" else "highest")
            with self.assertRaisesRegex(A.SolveContractError, "runtime changed"):
                self.call(adapter, batch)
        finally:
            torch.set_float32_matmul_precision(original)
        self.assertEqual(adapter.diagnostics()["table_setup_calls"], 1)
        self.assertFalse(adapter.diagnostics()["active"])

    def test_bounds_before_tables_and_input_conversion_and_no_geographic_route(self):
        state, batch = fixture()
        adapter = build(state)
        for limits in (replace(adapter.binding.limits, max_state_bytes=1),
                       replace(adapter.binding.limits, max_table_logical_bytes=1)):
            with patch.object(M, "_tables") as setup:
                with self.assertRaisesRegex(A.SolveContractError, "budget"):
                    build(state, limits=limits)
                setup.assert_not_called()
        for limits in (replace(adapter.binding.limits, max_views=1), replace(adapter.binding.limits, max_tokens=1),
                       replace(adapter.binding.limits, max_nnz=1), replace(adapter.binding.limits, max_output_bytes=1)):
            bounded = build(state, limits=limits)
            with patch.object(M, "as_torch") as convert:
                with self.assertRaisesRegex(A.SolveContractError, "budget"):
                    self.call(bounded, batch)
                convert.assert_not_called()
        with self.assertRaisesRegex(A.SolveContractError, "coordinates"):
            self.call(adapter, replace(batch, coords=np.zeros((batch.n_views, 2))))
        with self.assertRaises(A.SolveContractError):
            A.SolveConfig("float32", "cuda", "auto", "kappa")
        # Meta allocation has no GPU or observation payload, and must be rejected
        # before as_torch attempts to transfer a non-CPU input.
        tb = M.as_torch(batch); tb.val = torch.empty(tb.val.shape, device="meta")
        with patch.object(M, "as_torch") as convert:
            with self.assertRaisesRegex(A.SolveContractError, "CPU input"):
                self.call(adapter, tb)
            convert.assert_not_called()
        state.heads = object()
        with self.assertRaisesRegex(A.SolveContractError, "heads"):
            build(state)

    def test_numpy_torch_batch_conversion_and_nonzero_cache_validation(self):
        state, batch = fixture()
        adapter = build(state)
        tb = M.as_torch(batch); tb.nz_tok()
        torch.testing.assert_close(self.call(adapter, tb).theta, M.view_solve(batch, state), rtol=0., atol=0.)
        tb._nz[0] = tb.T - 1
        with self.assertRaisesRegex(A.SolveContractError, "cache disagrees"):
            self.call(adapter, tb)
        bad = replace(batch, idx=np.concatenate([batch.idx, batch.idx]))
        with patch.object(M, "as_torch") as convert:
            with self.assertRaisesRegex(A.SolveContractError, "array shape"):
                self.call(adapter, bad)
            convert.assert_not_called()

    def test_fractional_integer_fields_and_noninteger_dtypes_rejected_before_conversion(self):
        state, batch = fixture()
        adapter = build(state)
        for backend in ("numpy", "torch"):
            for field in ("idx", "tok_view", "tok_cell", "indptr", "bits"):
                for dtype in ("fractional", "integer_valued_float", "bool"):
                    with self.subTest(backend=backend, field=field, dtype=dtype):
                        if backend == "numpy":
                            values = getattr(batch, field).astype(np.bool_ if dtype == "bool" else np.float64)
                            if dtype == "fractional": values += .25
                            bad = replace(batch, **{field: values})
                        else:
                            bad = M.as_torch(batch)
                            values = getattr(bad, field).to(torch.bool if dtype == "bool" else torch.float64)
                            if dtype == "fractional": values += .25
                            setattr(bad, field, values)
                        with patch.object(M, "as_torch") as convert:
                            with self.assertRaisesRegex(A.SolveContractError, "integer dtype"):
                                self.call(adapter, bad)
                            convert.assert_not_called()
        self.assertTrue(adapter.diagnostics()["active"])

    def test_noninteger_cache_and_out_of_range_unsigned_values_rejected_before_conversion(self):
        state, batch = fixture()
        adapter = build(state)
        for dtype in (torch.float32, torch.float64, torch.bool):
            bad = M.as_torch(batch)
            bad._nz = bad.nz_tok().to(dtype)
            if dtype != torch.bool: bad._nz += .25
            with patch.object(M, "as_torch") as convert:
                with self.assertRaisesRegex(A.SolveContractError, "integer dtype"):
                    self.call(adapter, bad)
                convert.assert_not_called()
        for field in ("idx", "tok_view", "tok_cell", "indptr"):
            values = getattr(batch, field).astype(np.uint64); values[0] = np.iinfo(np.uint64).max
            with patch.object(M, "as_torch") as convert:
                with self.assertRaisesRegex(A.SolveContractError, "integer domain"):
                    self.call(adapter, replace(batch, **{field: values}))
                convert.assert_not_called()

    def test_support_counts_finite_integral_bounded_before_conversion(self):
        state, batch = fixture()
        adapter = build(state)
        for backend in ("numpy", "torch"):
            for invalid in (0., 65., -1., 1.25, np.nan, np.inf, -np.inf):
                with self.subTest(backend=backend, invalid=invalid):
                    if backend == "numpy":
                        values = batch.n_cells.astype(np.float64); values[0] = invalid
                        bad = replace(batch, n_cells=values)
                    else:
                        bad = M.as_torch(batch); bad.n_cells[0] = invalid
                    with patch.object(M, "as_torch") as convert:
                        with self.assertRaisesRegex(A.SolveContractError, "finite integral counts"):
                            self.call(adapter, bad)
                        convert.assert_not_called()
        for dtype in (np.bool_, np.complex128):
            with patch.object(M, "as_torch") as convert:
                with self.assertRaisesRegex(A.SolveContractError, "real numeric counts"):
                    self.call(adapter, replace(batch, n_cells=batch.n_cells.astype(dtype)))
                convert.assert_not_called()

    def test_all_legal_integer_widths_preserve_numpy_torch_and_cache_results(self):
        state, batch = fixture(D=6, H=3, Q=1, allowed=[0, 1, 2], sizes=[3, 1, 2, 3, 1, 2])
        adapter = build(state)
        reference = M.view_solve(batch, state)
        fields = ("idx", "tok_view", "tok_cell", "indptr", "bits", "n_cells")
        for name in ("int8", "int16", "int32", "int64", "uint8", "uint16", "uint32", "uint64"):
            with self.subTest(width=name):
                dtype, tdtype = np.dtype(name), getattr(torch, name)
                self.assertTrue(all(int(getattr(batch, field).max()) <= np.iinfo(dtype).max for field in fields))
                converted = replace(batch, **{f: getattr(batch, f).astype(dtype) for f in fields})
                torch.testing.assert_close(self.call(adapter, converted).theta, reference, rtol=0., atol=0.)
                tb = M.as_torch(batch); cached = tb.nz_tok().to(tdtype)
                for field in fields: setattr(tb, field, getattr(tb, field).to(tdtype))
                tb._nz = cached
                torch.testing.assert_close(self.call(adapter, tb).theta, reference, rtol=0., atol=0.)
        for dtype in (np.float16, np.float32, np.float64):
            converted = replace(batch, n_cells=batch.n_cells.astype(dtype))
            torch.testing.assert_close(self.call(adapter, converted).theta, reference, rtol=0., atol=0.)
        tb = M.as_torch(batch); tb.n_cells = tb.n_cells.to(torch.bfloat16)
        torch.testing.assert_close(self.call(adapter, tb).theta, reference, rtol=0., atol=0.)

    def test_full_uint64_masks_and_signed_int64_reinterpretation_survive(self):
        state, batch = fixture()
        self.assertTrue(np.any(batch.bits >> np.uint64(63)))
        adapter = build(state); reference = M.view_solve(batch, state)
        signed = replace(batch, bits=batch.bits.view(np.int64))
        self.assertTrue(np.any(signed.bits < 0))
        torch.testing.assert_close(self.call(adapter, signed).theta, reference, rtol=0., atol=0.)
        for dtype in (torch.int64, torch.uint64):
            tb = M.as_torch(batch); tb.bits = tb.bits.to(dtype)
            torch.testing.assert_close(self.call(adapter, tb).theta, reference, rtol=0., atol=0.)
        bad = replace(batch, bits=np.full(batch.n_views, -1, np.int32))
        with patch.object(M, "as_torch") as convert:
            with self.assertRaisesRegex(A.SolveContractError, "signed int64 bit representation"):
                self.call(adapter, bad)
            convert.assert_not_called()


if __name__ == "__main__":
    unittest.main()
