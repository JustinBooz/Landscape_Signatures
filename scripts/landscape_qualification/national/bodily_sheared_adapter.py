"""Source-bound fixed sheared inverse profiles behind the scalar Schur interface.

The original physical objective and component coordinates are unchanged. The
auxiliary w field is retained for the most recent eight-column application,
so a caller can certify it before another application overwrites the buffers.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
import sys

import numpy as np

from .bodily_scalar_factor_adapter import ScalarFactorAdapter, COORDINATE_RULE
from .bodily_sheared_inverse import FixedShearedInverse


BACKEND = 'oneMKL_PARDISO64_exact_sheared_fixed_two_pass'
REFINED_BACKEND = 'oneMKL_PARDISO64_exact_sheared_F2_plus_two_interval_outer'
REFINED_NAME = 'F2_plus_2_interval_outer'


def _array_sha(a, rows=65536):
    h=hashlib.sha256()
    for lo in range(0,len(a),rows):
        h.update(memoryview(np.ascontiguousarray(a[lo:min(lo+rows,len(a))])).cast('B'))
    return h.hexdigest()


def _bound_inverse_class(inverse, source_sha256):
    """Accept the exact package class or this file's direct-driver class.

    The already running national driver imported its inverse as a top-level
    module. It cannot be retyped after factorization. No structural or name-
    only substitute is accepted, and both imports must bind the same bytes.
    """
    source=Path(__file__).with_name('bodily_sheared_inverse.py').resolve()
    if (not isinstance(source_sha256,str) or len(source_sha256)!=64 or
            hashlib.sha256(source.read_bytes()).hexdigest()!=source_sha256):
        return False
    if isinstance(inverse,FixedShearedInverse):
        return True
    direct=sys.modules.get('bodily_sheared_inverse')
    if (direct is None or Path(getattr(direct,'__file__','')).resolve()!=source or
            getattr(direct,'FixedShearedInverse',None) is not type(inverse)):
        return False
    return hashlib.sha256(Path(direct.__file__).read_bytes()).hexdigest()==source_sha256


class ShearedScalarAdapter(ScalarFactorAdapter):
    """Compatibility adapter with explicit, caller-owned eight-column scratch.

    This intentionally does not invoke the legacy unsheared constructor. All
    methods that invoke a factor are overridden; inherited reconstruction uses
    only the unchanged component labels and roots. Neither K nor the factor is
    rebuilt. Inputs may contain up to 128 columns, streamed in batches of eight.
    """

    def __init__(self, inverse: FixedShearedInverse, binding: dict, *,
                 working_rhs, auxiliary_w, residual, factor_rhs,
                 max_columns=128, tile_rows=65536,
                 refinement_roots=None, refinement_row_upper=None):
        if not _bound_inverse_class(inverse,binding.get('inverse_source_sha256')):
            raise TypeError('source-bound fixed sheared inverse required')
        self.inverse = inverse
        self.mixed = inverse.shear.base
        self.n = inverse.n
        expected = {'n', 'kappa', 'lambda', 'M_sha256', 'S_sha256',
                    'R_sha256', 'factor_backend', 'coordinate_rule',
                    'fixed_mixed_passes', 'pivot_exponent',
                    'factor_perturbed_pivots', 'factor_numeric_receipt_sha256',
                    'inverse_source_sha256'}
        refined='refinement_profile' in binding
        if refined: expected.add('refinement_profile')
        if set(binding) != expected:
            raise ValueError('exact source binding required')
        if (binding['n'] != self.n or binding['kappa'] != self.mixed.kappa
                or binding['lambda'] != self.mixed.lam
                or binding['factor_backend'] != (REFINED_BACKEND if refined else BACKEND)
                or binding['coordinate_rule'] != COORDINATE_RULE
                or binding['fixed_mixed_passes'] != 2):
            raise ValueError('sheared scalar binding differs')
        for key in ('M_sha256', 'S_sha256', 'R_sha256', 'factor_numeric_receipt_sha256'):
            if (not isinstance(binding[key], str) or len(binding[key]) != 64
                    or any(c not in '0123456789abcdef' for c in binding[key])):
                raise ValueError('coefficient hash required')
        arrays = (working_rhs, auxiliary_w, residual, factor_rhs)
        shapes = ((self.n, 8), (self.n, 8), (2*self.n, 8), (2*self.n, 8))
        for a, shape in zip(arrays, shapes):
            if (not isinstance(a, np.ndarray) or a.shape != shape
                    or a.dtype != np.float64 or not a.flags.writeable):
                raise ValueError('caller-owned float64 eight-column scratch required')
        if not factor_rhs.flags.f_contiguous:
            raise ValueError('native factor RHS must be Fortran contiguous')
        if any(np.shares_memory(a, b) for i, a in enumerate(arrays)
               for b in arrays[i+1:]):
            raise ValueError('scratch arrays must be distinct')
        if not isinstance(max_columns, int) or not 8 <= max_columns <= 128:
            raise ValueError('maximum columns must be in 8..128')
        if refined:
            profile=binding['refinement_profile']
            if (not isinstance(profile,dict) or set(profile)!={
                    'name','inner_passes','outer_corrections','roots_sha256',
                    'row_upper_sha256','interval_source_sha256','native_dir','threads'} or
                    profile['name']!=REFINED_NAME or profile['inner_passes']!=2 or
                    profile['outer_corrections']!=2 or not 1<=profile['threads']<=16 or
                    profile['interval_source_sha256']!=hashlib.sha256(
                        Path(__file__).with_name('bodily_interval_refinement.py').read_bytes()).hexdigest()):
                raise ValueError('source-bound fixed interval-refinement profile required')
            roots=np.asarray(refinement_roots);row=np.asarray(refinement_row_upper)
            if (roots.shape!=(self.n,) or roots.dtype!=np.int32 or not roots.flags.c_contiguous or
                    row.shape!=(self.n,) or row.dtype!=np.float64 or
                    np.any(~np.isfinite(row)) or np.any(row<=0) or
                    _array_sha(roots)!=profile['roots_sha256'] or
                    _array_sha(row)!=profile['row_upper_sha256'] or
                    not Path(profile['native_dir']).is_absolute()):
                raise ValueError('bound refinement root/mass witness differs')
            self.refinement_roots=roots;self.refinement_row_upper=row
        else:
            if refinement_roots is not None or refinement_row_upper is not None:
                raise ValueError('F2 profile cannot silently use refinement inputs')
            self.refinement_roots=None;self.refinement_row_upper=None
        self.refined=refined
        self.working_rhs, self.auxiliary_w, self.residual, self.factor_rhs = arrays
        self.binding = dict(binding)
        self.backend = REFINED_BACKEND if refined else BACKEND
        self.roots = self.mixed.coords.roots
        self.labels = self.mixed.coords.labels
        self.equilibration = inverse.shear.equilibration
        self.factor_id = id(inverse.factor)
        self.max_columns = max_columns
        self.batch_columns = 8
        self.tile_rows = tile_rows
        self.last_apply = None
        self._fixed()

    def _fixed(self):
        self.inverse._bound()
        if (self.mixed is not self.inverse.shear.base
                or self.factor_id != id(self.inverse.factor)
                or self.binding['kappa'] != self.mixed.kappa
                or self.binding['lambda'] != self.mixed.lam):
            raise RuntimeError('fixed sheared binding changed')
        factor = self.inverse.factor
        exponent = int(factor.iparm[9]) if hasattr(factor, 'iparm') else None
        pivots = (factor.phase_info[22]['iparm_13_perturbed_pivots']
                  if hasattr(factor, 'phase_info') else None)
        if (self.binding['pivot_exponent'] != exponent
                or self.binding['factor_perturbed_pivots'] != pivots):
            raise RuntimeError('numeric factor options changed after binding')
        if self.refined and hashlib.sha256(Path(__file__).with_name(
                'bodily_interval_refinement.py').read_bytes()).hexdigest()!=self.binding[
                    'refinement_profile']['interval_source_sha256']:
            raise RuntimeError('fixed interval refinement source changed')

    def _apply_rhs(self, rhs, out_structured, *, already_transformed):
        self._fixed()
        rhs = np.asarray(rhs)
        out = np.asarray(out_structured)
        if (rhs.ndim != 2 or rhs.shape[0] != self.n or rhs.dtype != np.float64
                or out.shape != rhs.shape or out.dtype != np.float64
                or not out.flags.writeable
                or not 1 <= rhs.shape[1] <= self.max_columns):
            raise ValueError('invalid caller-owned input/output')
        buffers = (self.working_rhs, self.auxiliary_w, self.residual, self.factor_rhs)
        if (np.shares_memory(rhs, out)
                or any(np.shares_memory(a, b) for a in (rhs, out) for b in buffers)):
            raise ValueError('input, output and scratch must be distinct')
        calls = 0
        for lo in range(0, rhs.shape[1], 8):
            hi = min(lo+8, rhs.shape[1]); k = hi-lo
            work = self.working_rhs[:, :k]
            for j in range(k):
                if already_transformed:
                    work[:, j] = rhs[:, lo+j]
                else:
                    work[:, j] = self.mixed.coords.transpose(rhs[:, lo+j])
            receipt = self.inverse.solve_working(
                work, out[:, lo:hi], self.auxiliary_w[:, :k],
                self.residual[:, :k], self.factor_rhs, passes=2)
            calls += receipt['factor_calls']
            if self.refined:
                from .bodily_interval_refinement import refine_columns
                profile=self.binding['refinement_profile']
                refined_receipt=refine_columns(self.inverse,work,out[:,lo:hi],
                    self.auxiliary_w[:,:k],self.refinement_roots,self.refinement_row_upper,
                    directory=profile['native_dir'],threads=profile['threads'],
                    outer_corrections=2,residual_scratch=self.residual[:,:k],
                    factor_rhs_scratch=self.factor_rhs)
                calls += refined_receipt['additional_factor_calls']
        self.last_apply = dict(columns=rhs.shape[1], backend=self.backend,
            native_batch_columns=8, native_factor_calls=calls, fixed_passes=2,
            fixed_refinement_profile=REFINED_NAME if self.refined else 'F2',
            factor_calls_per_native_batch=6 if self.refined else 2,
            rhs_coordinate_space='working' if already_transformed else 'physical',
            original_RHS_transformed=not already_transformed,
            last_auxiliary_columns=[lo, hi],
            output_coordinate_rule=COORDINATE_RULE,
            accuracy_certified=False)

    def memory_contract(self, columns):
        if not 1 <= columns <= self.max_columns:
            raise ValueError('columns outside registered bound')
        # refine_columns additionally owns four n×8 arrays, reusing the
        # residual/factor scratch, plus scalar interval/transpose work.
        # Its native 2n×8 solve result
        # replaces, rather than overlaps, the baseline native solve result.
        # These are declared logical arrays, not measured RSS or the factor.
        refinement_extra=(self.n*(4*8*8 +
                                  8 + 2*8 + 4*8 + 16 + 4 + 8)
                          if self.refined else 0)
        return dict(nodes=self.n, columns=columns,
            caller_input_bytes=8*self.n*columns,
            caller_output_bytes=8*self.n*columns,
            caller_scratch_bytes=sum(a.nbytes for a in (
                self.working_rhs, self.auxiliary_w, self.residual, self.factor_rhs)),
            transient_native_result_bytes=16*self.n*8,
            fixed_refinement_profile=REFINED_NAME if self.refined else 'F2',
            refinement_additional_logical_peak_bytes=refinement_extra,
            excludes='resident factor, sparse operators, O(n) per-column action temporaries')


class ShearedQPreconditioner:
    """Apply the fixed scalar inverse to all Q columns in working coordinates."""
    def __init__(self, scalar: ShearedScalarAdapter):
        if not isinstance(scalar, ShearedScalarAdapter) or scalar.max_columns < 64:
            raise ValueError('sheared adapter admitting Q64 required')
        self.scalar = scalar

    def apply(self, residual, out):
        if residual.shape != (self.scalar.n, 64):
            raise ValueError('coupled Q64 working residual required')
        self.scalar.apply_working_rhs(residual, out)
