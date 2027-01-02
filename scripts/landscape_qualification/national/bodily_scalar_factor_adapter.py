"""Process-resident UMFPACK64 scalar H inverse for a coupled Schur action.

Input columns are either physical or already transformed scalar right-hand sides.
Output columns are the
component constant/deviation coefficients u of x=T u. The exact mixed solve
uses [T.T b, 0], equilibrated K=[T.T R T, g T.T B; g B T, -M], and never
materializes a squared-precision H. A caller must independently check fresh
original physical equations; factor solves are not convergence certificates.
"""
from __future__ import annotations

from typing import Mapping

import numpy as np

from scripts.landscape_qualification.national.bodily_mixed_direct import DirectStructuredMixed


REQUIRED_BINDING = frozenset({'n','kappa','lambda','M_sha256','S_sha256',
                              'R_sha256','factor_backend','coordinate_rule'})
COORDINATE_RULE = 'component_root_constant_plus_nonroot_deviation'
BACKEND = 'SuiteSparse_UMFPACK64_equilibrated_mixed_K'
PARDISO_BACKEND = 'oneMKL_PARDISO64_equilibrated_mixed_K'


def _check_array(a, n: int, label: str):
    arr=np.asarray(a)
    if arr.ndim!=2 or arr.shape[0]!=n or arr.dtype!=np.float64:
        raise ValueError(f'{label} must be float64 (n,k)')
    return arr


class ScalarFactorAdapter:
    """Fixed factor; physical or working RHS in, structured solution out.

    The caller owns input/output n×k arrays. Default mode owns one 2n RHS.
    Opt-in PARDISO mode uses a declared Fortran 2n×batch RHS (caller supplied
    or explicitly allocated) and one transient 2n×batch factor result. No
    full n×k transform is implicit. Factor/internal finite-check workspace is
    additional. Component sums use O(component_count) row-tile memory.
    """

    def __init__(self, mixed: DirectStructuredMixed, binding: Mapping[str, object],
                 *, max_columns: int = 8, tile_rows: int = 65_536,
                 batch_columns: int = 1, batch_rhs: np.ndarray | None = None):
        if not isinstance(mixed,DirectStructuredMixed) or mixed.factor is None:
            raise RuntimeError('numeric DirectStructuredMixed factor required')
        if set(binding)!=REQUIRED_BINDING:
            raise ValueError('scalar factor source binding keys differ')
        if (binding['n']!=mixed.n or binding['kappa']!=mixed.kappa or
                binding['lambda']!=mixed.lam or
                binding['factor_backend'] not in (BACKEND,PARDISO_BACKEND) or
                binding['coordinate_rule']!=COORDINATE_RULE):
            raise ValueError('registered scalar factor/operator differs')
        for key in ('M_sha256','S_sha256','R_sha256'):
            digest=binding[key]
            if not isinstance(digest,str) or len(digest)!=64 or any(c not in '0123456789abcdef' for c in digest):
                raise ValueError(f'invalid {key}')
        factor=mixed.factor
        if binding['factor_backend']==BACKEND:
            valid=(getattr(factor,'is_numeric',False) and
                   getattr(factor,'itype',None)==np.dtype('int64') and
                   getattr(factor,'shape',None)==(2*mixed.n,2*mixed.n))
        else:
            from .bodily_pardiso64 import Pardiso64
            valid=(isinstance(factor,Pardiso64) and factor.state=='factorized' and
                   factor.n==2*mixed.n and factor.ia.dtype==np.int64 and
                   factor.ja.dtype==np.int64 and factor.iparm[7]==0 and
                   factor.iparm[20]==3 and factor.a.dtype==np.float64 and
                   factor.library.exists())
        if not valid:
            raise RuntimeError('bound numeric int64 mixed factor required')
        if not isinstance(max_columns,int) or not 1<=max_columns<=64 or tile_rows<1:
            raise ValueError('invalid batch or tile bound')
        if (not isinstance(batch_columns,int) or not 1<=batch_columns<=max_columns or
                (batch_columns>1 and binding['factor_backend']!=PARDISO_BACKEND) or
                (batch_columns==1 and batch_rhs is not None)):
            raise ValueError('native multirhs batches require PARDISO64 and declared bound')
        self.mixed=mixed
        self.binding=dict(binding)
        self.n=mixed.n
        self.max_columns=max_columns
        self.tile_rows=int(tile_rows)
        self.factor_id=id(factor)
        self.backend=binding['factor_backend']
        self.matrix_ids=(id(mixed.M),id(mixed.S),id(mixed.R),id(mixed.K))
        self.batch_columns=batch_columns
        if batch_columns>1:
            if batch_rhs is None:
                batch_rhs=np.empty((2*self.n,batch_columns),dtype=np.float64,order='F')
                self.batch_rhs_owned=True
            else:
                batch_rhs=np.asarray(batch_rhs)
                if (batch_rhs.shape!=(2*self.n,batch_columns) or
                        batch_rhs.dtype!=np.float64 or not batch_rhs.flags.f_contiguous or
                        not batch_rhs.flags.writeable):
                    raise ValueError('caller batch_rhs must be writable Fortran float64 (2n,batch)')
                self.batch_rhs_owned=False
            self.batch_rhs=batch_rhs
            self.scaled_rhs=batch_rhs[:,0]
        else:
            self.batch_rhs=None
            self.batch_rhs_owned=True
            self.scaled_rhs=np.empty(2*self.n,np.float64)
        self.labels=mixed.coords.labels
        self.roots=mixed.coords.roots
        self.equilibration=mixed.equilibration
        self.last_apply=None

    def _fixed(self):
        m=self.mixed
        if (id(m.factor)!=self.factor_id or
                (id(m.M),id(m.S),id(m.R),id(m.K))!=self.matrix_ids or
                m.n!=self.binding['n'] or m.kappa!=self.binding['kappa'] or
                m.lam!=self.binding['lambda']):
            raise RuntimeError('scalar factor or bound operator changed')
        if self.backend==PARDISO_BACKEND and (m.factor.state!='factorized' or
                m.factor.iparm[7]!=0 or m.factor.iparm[20]!=3 or
                m.factor.ia.dtype!=np.int64 or m.factor.ja.dtype!=np.int64):
            raise RuntimeError('PARDISO64 factor state/options changed')

    def apply(self, physical_rhs: np.ndarray, out_structured: np.ndarray) -> None:
        """Solve a physical RHS after exactly one T.T transform.

        Fill out=T^-1 H^-1 b, preserving constant/deviation coordinates.

        Only the declared native 2n×batch scratch is used. Inputs and outputs
        must not alias it or each other.
        This operation is linear only while the factor and bound K remain fixed.
        """
        self._apply_rhs(physical_rhs,out_structured,already_transformed=False)

    def apply_working_rhs(self, working_rhs: np.ndarray,
                          out_structured: np.ndarray) -> None:
        """Solve an RHS already in component coordinates, without another T.T.

        The caller must supply the upper block of the transformed mixed system,
        as produced by a working-coordinate Schur action.
        """
        self._apply_rhs(working_rhs,out_structured,already_transformed=True)

    def _apply_rhs(self, rhs: np.ndarray, out_structured: np.ndarray,
                   *, already_transformed: bool) -> None:
        """Fill structured upper-left mixed solution from the chosen RHS space.

        Only the declared native 2n×batch scratch is used. The caller must
        not alias arrays.
        This operation is linear only while the factor and bound K remain fixed.
        """
        self._fixed()
        b=_check_array(rhs,self.n,'working_rhs' if already_transformed else 'physical_rhs')
        out=_check_array(out_structured,self.n,'out_structured')
        k=b.shape[1]
        if not 1<=k<=self.max_columns or out.shape!=b.shape or not out.flags.writeable:
            raise ValueError('invalid caller-owned output or batch size')
        if np.shares_memory(b,out):
            raise ValueError('RHS and structured output may not alias')
        e=self.equilibration
        for first in range(0,k,self.batch_columns):
          count=min(self.batch_columns,k-first)
          batch=(self.batch_rhs[:,:count] if self.batch_rhs is not None else
                 self.scaled_rhs[:,None])
          batch[self.n:,:]=0.
          for local in range(count):
            j=first+local
            # A physical RHS needs T.T: nonroots are unchanged and each root
            # becomes its component sum. A working RHS has already had T.T.
            sums=None if already_transformed else np.zeros(len(self.roots),np.float64)
            for lo in range(0,self.n,self.tile_rows):
                hi=min(self.n,lo+self.tile_rows)
                tile=b[lo:hi,j]
                if not np.isfinite(tile).all():
                    raise FloatingPointError('nonfinite scalar RHS')
                if sums is not None:
                    sums+=np.bincount(self.labels[lo:hi],weights=tile,
                                      minlength=len(self.roots))
                np.multiply(tile,e[lo:hi],out=batch[lo:hi,local])
            if sums is not None:
                batch[self.roots,local]=e[self.roots]*sums
          solved=self.mixed.factor.solve(batch if self.batch_rhs is not None else self.scaled_rhs)
          if (solved.shape!=((2*self.n,count) if self.batch_rhs is not None else (2*self.n,))
                  or not np.isfinite(solved).all()):
                raise FloatingPointError('nonfinite or malformed scalar factor solution')
          for local in range(count):
            j=first+local
            for lo in range(0,self.n,self.tile_rows):
                hi=min(self.n,lo+self.tile_rows)
                column=solved[lo:hi,local] if self.batch_rhs is not None else solved[lo:hi]
                np.multiply(e[lo:hi],column,out=out[lo:hi,j])
          del solved
        self.last_apply=dict(columns=k,backend=self.backend,
                             native_batch_columns=self.batch_columns,
                             native_factor_calls=(k+self.batch_columns-1)//self.batch_columns,
                             rhs_coordinate_space='working' if already_transformed else 'physical',
                             original_RHS_transformed=not already_transformed,
                             output_coordinate_rule=COORDINATE_RULE,
                             original_H_residual_checked=False)

    def reconstruct_physical(self, structured: np.ndarray, out_physical: np.ndarray) -> None:
        """Caller-owned x=T u, with explicit precision-loss warning to caller."""
        u=_check_array(structured,self.n,'structured')
        out=_check_array(out_physical,self.n,'out_physical')
        if out.shape!=u.shape or not out.flags.writeable or np.shares_memory(u,out):
            raise ValueError('physical reconstruction output must be distinct')
        for lo in range(0,self.n,self.tile_rows):
            hi=min(self.n,lo+self.tile_rows)
            roots=self.roots[self.labels[lo:hi]]
            rows=np.arange(lo,hi)
            tile_out=out[lo:hi]
            tile_out[:]=u[roots]
            nonroot=rows!=roots
            tile_out[nonroot]+=u[lo:hi][nonroot]

    def memory_contract(self, columns: int) -> dict:
        if not 1<=columns<=self.max_columns:
            raise ValueError('batch size outside registered bound')
        n=self.n
        return dict(nodes=n,columns=columns,
            caller_input_bytes=8*n*columns,caller_output_bytes=8*n*columns,
            persistent_scaled_rhs_bytes=16*n*self.batch_columns,
            transient_factor_result_bytes=16*n*self.batch_columns,
            native_batch_columns=self.batch_columns,
            caller_owned_batch_rhs=not self.batch_rhs_owned,
            component_sum_bytes=8*len(self.roots),
            tile_accumulator_bytes_at_most=8*self.tile_rows+8*len(self.roots),
            excludes='factor internal solve workspace, resident sparse K/M/S/R and numeric factor, Python/SciPy overhead',
            numeric_factor_persistence='process-resident only; no verified save/reload method for bound backend')
