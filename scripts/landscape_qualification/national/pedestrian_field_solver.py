"""Float64 coupled H/Q solve for a regional geographic field basis.

The minimized quantity is ``sum_r g_r L_r(phi_r U) / sum_r g_r +
lambda_penalty * tr(U.T @ S @ U)``, where ``g=weight*delta`` and S is a
nonnegative diagonal or symmetric positive-semidefinite spatial penalty.
This normalization makes lambda explicit relative to known-coordinate mass.
The fitted field remains a prediction of the observed visual token field.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Mapping

import numpy as np
import torch

from scripts.landscape_qualification.national.pedestrian_field_objective import CELLS, FrozenFieldQuadratic


DTYPE = torch.float64


def _tensor(x, device: torch.device, shape: tuple[int | None, ...], name: str) -> torch.Tensor:
    t = torch.as_tensor(x, dtype=DTYPE, device=device)
    if t.ndim != len(shape) or any(s is not None and t.shape[i] != s for i, s in enumerate(shape)):
        raise ValueError(f"{name}: expected {shape}, got {tuple(t.shape)}")
    if not bool(torch.isfinite(t).all()):
        raise ValueError(f"{name} has non-finite values")
    return t


@dataclass
class SolveResult:
    coefficients: np.ndarray
    converged: bool
    iterations: int
    relative_residual: float
    objective: float
    data_mean: float
    penalty: float
    known_mass: float
    reason: str


class ReducedFieldSystem:
    """Reusable GPU/CPU Grams, right-hand side, and coupled normal action."""

    def __init__(
        self, field: FrozenFieldQuadratic, gram0: torch.Tensor, gram_cells: torch.Tensor,
        rhs: torch.Tensor, d1_sum: float, mass: float, penalty: torch.Tensor,
        lambda_penalty: float,
    ):
        self.field = field
        self.device = gram0.device
        self.P = gram0.shape[0]
        self.H, self.Q, self.K = field.H, field.Q, field.K
        self.gram0 = gram0
        self.gram_cells = gram_cells
        self.rhs = rhs
        self.d1_sum = float(d1_sum)
        self.mass = float(mass)
        self.penalty = penalty
        self.lambda_penalty = float(lambda_penalty)
        self.B = _tensor(field.B, self.device, (CELLS, self.H, self.Q), "B")
        self.Kd = torch.einsum("chp,chq->cpq", self.B, self.B)
        self.target = rhs / self.mass
        self._diag = self._safe_diagonal()

    @classmethod
    def from_blocks(
        cls, blocks: Iterable[Mapping[str, np.ndarray]], field: FrozenFieldQuadratic,
        *, penalty: np.ndarray | torch.Tensor | None = None, lambda_penalty: float,
        device: str | torch.device | None = None, max_gram_bytes: int = 1 << 30,
    ) -> "ReducedFieldSystem":
        """Accumulate exact moments from bounded blocks; never forms N×K×K."""
        dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        if not np.isfinite(lambda_penalty) or lambda_penalty < 0:
            raise ValueError("lambda_penalty must be finite and nonnegative")
        gram0 = gram_cells = rhs = None
        d1_sum = mass = 0.0
        for block in blocks:
            phi = _tensor(block["phi"], dev, (None, None), "phi")
            n, p = phi.shape
            if p == 0:
                raise ValueError("basis must have at least one column")
            if (CELLS + 1) * p * p * 8 > max_gram_bytes:
                raise MemoryError("65 P×P Grams exceed max_gram_bytes")
            cells = _tensor(block["cells"], dev, (n, CELLS), "cells")
            if bool((cells < -1e-12).any()) or not bool(torch.allclose(cells.sum(1), torch.ones(n, device=dev, dtype=DTYPE), atol=1e-9, rtol=0)):
                raise ValueError("cell rows must be nonnegative distributions summing to one")
            h = _tensor(block["h"], dev, (n, field.K), "h")
            d1 = _tensor(block["d1"], dev, (n,), "d1")
            weight = _tensor(block["weight"], dev, (n,), "weight")
            delta = torch.as_tensor(block["delta"], device=dev)
            if delta.dtype != torch.bool or delta.shape != (n,) or bool((weight < 0).any()):
                raise ValueError("delta must be bool and weights nonnegative")
            g = weight * delta.to(DTYPE)
            if gram0 is None:
                gram0 = torch.zeros((p, p), device=dev, dtype=DTYPE)
                gram_cells = torch.zeros((CELLS, p, p), device=dev, dtype=DTYPE)
                rhs = torch.zeros((p, field.K), device=dev, dtype=DTYPE)
            elif gram0.shape != (p, p):
                raise ValueError("basis width changed between blocks")
            gram0.add_(phi.T @ (g[:, None] * phi))
            for c in range(CELLS):
                gram_cells[c].add_(phi.T @ ((g * cells[:, c])[:, None] * phi))
            rhs.add_(phi.T @ (g[:, None] * h))
            d1_sum += float(g @ d1)
            mass += float(g.sum())
        if gram0 is None or mass <= 0:
            raise ValueError("at least one known-coordinate row with positive weight is required")
        p = gram0.shape[0]
        if penalty is None:
            S = torch.eye(p, device=dev, dtype=DTYPE)
        else:
            rank = penalty.ndim if isinstance(penalty, torch.Tensor) else np.ndim(penalty)
            raw = _tensor(penalty, dev, (None,), "penalty") if rank == 1 else _tensor(penalty, dev, (p, p), "penalty")
            if raw.ndim == 1:
                if raw.shape != (p,) or bool((raw < 0).any()):
                    raise ValueError("diagonal penalty must be nonnegative and length P")
                S = torch.diag(raw)
            else:
                if not bool(torch.allclose(raw, raw.T, atol=1e-10, rtol=1e-10)):
                    raise ValueError("spatial penalty must be symmetric")
                S = (raw + raw.T) / 2
                if float(torch.linalg.eigvalsh(S)[0]) < -1e-9 * max(1.0, float(torch.linalg.norm(S))):
                    raise ValueError("spatial penalty must be positive semidefinite")
        return cls(field, gram0, gram_cells, rhs, d1_sum, mass, S, lambda_penalty)

    def _data_action(self, u: torch.Tensor) -> torch.Tensor:
        """Unnormalized sum g phi phi.T U M, using 64 batched H/Q contractions."""
        ua, uq = u[:, : self.H], u[:, self.H :]
        top = self.gram0 @ ua
        if self.Q == 0:
            return top
        gq = torch.bmm(self.gram_cells, uq.expand(CELLS, -1, -1))
        top = top + torch.einsum("cpq,chq->ph", gq, self.B)
        ua_b = torch.einsum("ph,chq->cpq", ua, self.B)
        bottom = torch.bmm(self.gram_cells, ua_b).sum(0) + torch.einsum("cpq,cqr->pr", gq, self.Kd)
        return torch.cat((top, bottom), dim=1)

    def data_action(self, U: torch.Tensor) -> torch.Tensor:
        return self._data_action(_tensor(U, self.device, (self.P, self.K), "U"))

    def _normal_action(self, u: torch.Tensor) -> torch.Tensor:
        return self._data_action(u) / self.mass + self.lambda_penalty * (self.penalty @ u)

    def action(self, U: torch.Tensor) -> torch.Tensor:
        u = _tensor(U, self.device, (self.P, self.K), "U")
        return self._normal_action(u)

    def _safe_diagonal(self) -> torch.Tensor:
        base = torch.diagonal(self.gram0) / self.mass
        if self.Q:
            cell_diag = torch.diagonal(self.gram_cells, dim1=1, dim2=2)  # 64 × P
            qdiag = torch.einsum("cp,cq->pq", cell_diag, torch.diagonal(self.Kd, dim1=1, dim2=2)) / self.mass
            diag = torch.cat((base[:, None].expand(-1, self.H), qdiag), dim=1)
        else:
            diag = base[:, None].expand(-1, self.H).clone()
        diag = diag + self.lambda_penalty * torch.diagonal(self.penalty)[:, None]
        floor = max(1e-12, float(torch.max(diag)) * 1e-12)
        return torch.clamp(diag, min=floor)

    def value(self, U: torch.Tensor) -> tuple[float, float, float]:
        u = _tensor(U, self.device, (self.P, self.K), "U")
        data = (self.d1_sum - 2.0 * float(torch.sum(u * self.rhs)) + float(torch.sum(u * self._data_action(u)))) / self.mass
        pen = float(torch.sum(u * (self.penalty @ u)))
        return data + self.lambda_penalty * pen, data, pen

    def gradient(self, U: torch.Tensor) -> torch.Tensor:
        return 2.0 * (self.action(U) - self.target)

    def solve(self, *, initial: np.ndarray | torch.Tensor | None = None, rtol: float = 1e-7,
              maxiter: int = 300) -> SolveResult:
        """Preconditioned CG, with a fresh unpreconditioned normal residual."""
        if not (0 < rtol < 1) or maxiter < 1:
            raise ValueError("rtol must be in (0,1) and maxiter positive")
        x = torch.zeros_like(self.target) if initial is None else _tensor(initial, self.device, (self.P, self.K), "initial").clone()
        bnorm = max(float(torch.linalg.norm(self.target)), 1e-300)
        r = self.target - self._normal_action(x)
        rel = float(torch.linalg.norm(r)) / bnorm
        it = 0
        reason = "normal residual reached tolerance" if rel <= rtol else "maximum iterations"
        if rel > rtol:
            z = r / self._diag
            p = z.clone()
            rz = torch.sum(r * z)
            for it in range(1, maxiter + 1):
                ap = self._normal_action(p)
                pap = float(torch.sum(p * ap))
                if not np.isfinite(pap) or pap <= 0:
                    reason = "nonpositive or nonfinite curvature"
                    break
                alpha = rz / pap
                x = x + alpha * p
                r = r - alpha * ap
                rel = float(torch.linalg.norm(r)) / bnorm
                if rel <= rtol or it % 25 == 0:
                    r = self.target - self._normal_action(x)
                    rel = float(torch.linalg.norm(r)) / bnorm
                    if rel <= rtol:
                        reason = "normal residual reached tolerance"
                        break
                    # Restart after a fresh residual so roundoff does not persist.
                    z = r / self._diag
                    p = z.clone()
                    rz = torch.sum(r * z)
                    continue
                z = r / self._diag
                rz_new = torch.sum(r * z)
                if not bool(torch.isfinite(rz_new)) or float(rz) <= 0:
                    reason = "nonpositive or nonfinite preconditioned residual"
                    break
                p = z + (rz_new / rz) * p
                rz = rz_new
        rel = float(torch.linalg.norm(self.target - self._normal_action(x))) / bnorm
        objective, data, penalty = self.value(x)
        return SolveResult(x.detach().cpu().numpy(), rel <= rtol, it, rel, objective, data,
                           penalty, self.mass, reason)
