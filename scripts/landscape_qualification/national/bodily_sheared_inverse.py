"""Fixed-pass, bounded-column inverse for the exact sheared mixed scalar system.

For x=T u and t=w+g*kappa**2*x the sheared equations are

  [T' R T + lambda(2 kappa**2 T'ST + kappa**4 T'MT), g T'S] [u] = [T'b]
  [g S T,                                             -M      ] [w]   [ 0 ]

All stiffness actions use physical edge differences on the nonroot deviation.
The returned u and w remain separate; no rounded physical x or t is used in
refinement. A fixed number of full mixed corrections preserves the linear
operator and (for a symmetric fixed factor) its symmetric inverse polynomial.
This module does not certify factor quality or a national residual threshold.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

if __package__:
    from .bodily_mixed_shear import ShearedStructuredMixed
else:  # Direct national-driver invocation from this source directory.
    from bodily_mixed_shear import ShearedStructuredMixed


def _columns(a: np.ndarray, n: int, label: str) -> np.ndarray:
    x = np.asarray(a)
    if x.dtype != np.float64 or x.ndim != 2 or x.shape[0] != n or not x.flags.writeable:
        raise ValueError(f'{label} must be writable float64 (n,k)')
    return x


class FixedShearedInverse:
    """Apply one immutable equilibrated factor with 1..4 fixed corrections.

    The caller owns upper_rhs, out_u, out_w, residual (2n,k), and a Fortran
    factor_rhs (2n,max_columns). The factor itself returns a transient Fortran
    (2n,k) solution; all other temporary arrays are O(n) per scalar column.
    A native eight-RHS solve uses k=8 and one factor call per pass. The factor
    must represent D K D, where D is shear.equilibration. No factor mutation,
    adaptive stopping, or RHS-specific pass count is permitted.
    """

    def __init__(self, shear: ShearedStructuredMixed, factor: Any, *,
                 max_columns: int = 8, tile_rows: int = 65_536):
        if not isinstance(shear, ShearedStructuredMixed):
            raise TypeError('exact ShearedStructuredMixed required')
        if not callable(getattr(factor, 'solve', None)):
            raise TypeError('numeric factor.solve required')
        dimensions=(getattr(factor,'shape',None) if hasattr(factor,'shape')
                    else (getattr(factor,'n',None),)*2)
        if dimensions != (2*shear.base.n,)*2:
            raise ValueError('factor dimension differs from sheared K')
        if not isinstance(max_columns,int) or not 1 <= max_columns <= 8 or tile_rows < 1:
            raise ValueError('fixed native batch bound must be 1..8')
        self.shear=shear
        self.factor=factor
        self.n=shear.base.n
        self.max_columns=max_columns
        self.tile_rows=int(tile_rows)
        self.factor_id=id(factor)
        self.matrix_ids=(id(shear.K),id(shear.base.M),id(shear.base.R),
                         id(shear.base.S),id(shear.base.stiffness),
                         id(shear.base.coords.labels),id(shear.base.coords.roots))
        self.last_apply=None

    def _bound(self):
        s=self.shear
        if (id(self.factor)!=self.factor_id or
            (id(s.K),id(s.base.M),id(s.base.R),id(s.base.S),
             id(s.base.stiffness),id(s.base.coords.labels),
             id(s.base.coords.roots))!=self.matrix_ids or
            not np.isfinite(s.equilibration).all()):
            raise RuntimeError('bound factor or sheared operator changed')
        if getattr(self.factor,'state',None) not in (None,'factorized'):
            raise RuntimeError('native factor is no longer factorized')

    def _action_column(self,u,w,upper,lower):
        """Stable sheared K action; root stiffness/cross entries are exact zero."""
        b=self.shear.base
        c,d=b.coords.parts(u)
        sd=np.asarray(b.stiffness(d),dtype=np.float64)
        sw=np.asarray(b.stiffness(w),dtype=np.float64)
        if sd.shape!=(self.n,) or sw.shape!=(self.n,):
            raise ValueError('stiffness action shape differs')
        physical_nonstiff=(b.R@c)+(b.R@d)+(
            b.lam*b.kappa**4)*((b.M@c)+(b.M@d))
        upper[:]=b.coords.transpose(physical_nonstiff)
        roots=b.coords.roots
        nonroot=np.ones(self.n,dtype=bool)
        nonroot[roots]=False
        upper[nonroot] += (2*b.lam*b.kappa**2)*sd[nonroot]+b.g*sw[nonroot]
        lower[:]=b.g*sd-(b.M@w)
        if not np.isfinite(upper).all() or not np.isfinite(lower).all():
            raise FloatingPointError('nonfinite sheared mixed action')

    def action(self,u: np.ndarray,w: np.ndarray,out_pair: np.ndarray) -> None:
        """Fill caller-owned out_pair with K[u,w], columnwise and without x."""
        u=_columns(u,self.n,'u');w=_columns(w,self.n,'w')
        out=_columns(out_pair,2*self.n,'out_pair')
        if w.shape!=u.shape or out.shape[1]!=u.shape[1]:
            raise ValueError('column count differs')
        if any(np.shares_memory(a,c) for a,c in ((u,w),(u,out),(w,out))):
            raise ValueError('action input/output arrays alias')
        for j in range(u.shape[1]):
            self._action_column(u[:,j],w[:,j],out[:self.n,j],out[self.n:,j])

    def solve_physical(self, physical_rhs: np.ndarray, working_rhs: np.ndarray,
                       out_u: np.ndarray, out_w: np.ndarray,
                       residual: np.ndarray, factor_rhs: np.ndarray, *,
                       passes: int = 2) -> dict:
        """Transform physical b by T' exactly once, then solve [T'b,0].

        Both RHS arrays are caller-owned and distinct. The working RHS is
        retained for external binding/diagnostics after the solve.
        """
        b=_columns(physical_rhs,self.n,'physical_rhs')
        work=_columns(working_rhs,self.n,'working_rhs')
        if b.shape!=work.shape or np.shares_memory(b,work):
            raise ValueError('physical and working RHS must be distinct same-shape arrays')
        if any(np.shares_memory(b,a) for a in (out_u,out_w,residual,factor_rhs)):
            raise ValueError('physical RHS must not alias output or scratch')
        for j in range(b.shape[1]):
            work[:,j]=self.shear.base.coords.transpose(b[:,j])
        return self.solve_working(work,out_u,out_w,residual,factor_rhs,
                                  passes=passes)

    def solve_working(self, upper_rhs: np.ndarray, out_u: np.ndarray,
                      out_w: np.ndarray, residual: np.ndarray,
                      factor_rhs: np.ndarray, *, passes: int = 2,
                      lower_rhs: np.ndarray | None = None) -> dict:
        """Solve [upper_rhs,lower_rhs] with exactly `passes` fixed factor calls.

        `upper_rhs` is already T' transformed. For a physical b, the caller
        must apply T' exactly once. The usual H inverse uses lower_rhs=None.
        `residual` is overwritten each pass; out_u/out_w retain the final
        structured and sheared-auxiliary variables respectively.
        """
        self._bound()
        if not isinstance(passes,int) or not 1<=passes<=4:
            raise ValueError('passes must be fixed in 1..4')
        rhs=_columns(upper_rhs,self.n,'upper_rhs')
        u=_columns(out_u,self.n,'out_u')
        w=_columns(out_w,self.n,'out_w')
        r=_columns(residual,2*self.n,'residual')
        fr=_columns(factor_rhs,2*self.n,'factor_rhs')
        k=rhs.shape[1]
        if (not 1<=k<=self.max_columns or u.shape!=rhs.shape or w.shape!=rhs.shape or
            r.shape[1]!=k or fr.shape[1]<k or fr.shape[1]>self.max_columns or
            not fr.flags.f_contiguous):
            raise ValueError('column shapes, batch or Fortran factor scratch differ')
        low=None if lower_rhs is None else _columns(lower_rhs,self.n,'lower_rhs')
        if low is not None and low.shape!=rhs.shape:
            raise ValueError('lower RHS shape differs')
        arrays=(rhs,u,w,r,fr)+(() if low is None else (low,))
        if any(np.shares_memory(a,c) for i,a in enumerate(arrays) for c in arrays[i+1:]):
            raise ValueError('all caller-owned buffers must be distinct')
        for a in ((rhs,) if low is None else (rhs,low)):
            for lo in range(0,len(a),self.tile_rows):
                if not np.isfinite(a[lo:min(lo+self.tile_rows,len(a))]).all():
                    raise FloatingPointError('nonfinite RHS before solve')
        u.fill(0.);w.fill(0.)
        e=self.shear.equilibration
        history=[]
        for step in range(passes):
            self.action(u,w,r)
            np.subtract(rhs,r[:self.n,:],out=r[:self.n,:])
            if low is None:
                np.negative(r[self.n:,:],out=r[self.n:,:])
            else:
                np.subtract(low,r[self.n:,:],out=r[self.n:,:])
            peak=0.
            for lo in range(0,2*self.n,self.tile_rows):
                peak=max(peak,float(np.max(np.abs(r[lo:min(lo+self.tile_rows,2*self.n)]))))
            history.append({'pass':step+1,'pre_correction_mixed_max_abs':peak})
            np.multiply(r,e[:,None],out=fr[:,:k])
            solved=np.asarray(self.factor.solve(fr[:,:k]))
            if solved.shape!=(2*self.n,k) or solved.dtype!=np.float64:
                raise RuntimeError('factor returned wrong solution shape or precision')
            if not np.isfinite(solved).all():
                raise FloatingPointError('nonfinite factor correction')
            for j in range(k):
                u[:,j] += e[:self.n]*solved[:self.n,j]
                w[:,j] += e[self.n:]*solved[self.n:,j]
            del solved
        self.action(u,w,r)
        np.subtract(rhs,r[:self.n,:],out=r[:self.n,:])
        if low is None:
            np.negative(r[self.n:,:],out=r[self.n:,:])
        else:
            np.subtract(low,r[self.n:,:],out=r[self.n:,:])
        final=0.
        for lo in range(0,2*self.n,self.tile_rows):
            final=max(final,float(np.max(np.abs(r[lo:min(lo+self.tile_rows,2*self.n)]))))
        if not np.isfinite(final):
            raise FloatingPointError('nonfinite final sheared residual')
        result={'schema':'bodily_sheared_fixed_inverse/1','passes':passes,
                'columns':k,'factor_calls':passes,
                'final_mixed_max_abs':final,'history':history,
                'original_Euclidean_gate':'diagnostic_only_not_qualified'}
        self.last_apply=result
        return result
