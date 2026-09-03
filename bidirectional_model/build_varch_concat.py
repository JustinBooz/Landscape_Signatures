#!/usr/bin/env python3
"""F-0.2 builder (ARCH_TEXTURE_FUSION_PLAN.md): descriptors for the v_arch
marginal-information test — does the building crop add anything BEYOND the
whole-scene embedding, which already contains the building pixels?

Inputs (read-only):
  outputs/arch_varch/v_arch.npy       (25,145 x 4096 f16, building-crop embeddings)
  outputs/arch_varch/v_arch_gi.npy    (25,145,) global indices, row-aligned with v_arch
  outputs/embeddings_normed.mmap      (7.2M x 4096 f16, L2-normed) via the data layer

Outputs (row-aligned with v_arch_gi.npy):
  outputs/arch_varch/desc_zonly.npy   (N x 4096 f16)  = whole-scene z_img
  outputs/arch_varch/desc_concat.npy  (N x 8192 f16)  = [z/sqrt2 ; v_arch/sqrt2]
                                       (equal-weight block concat; unit norm)
"""
import numpy as np

from . import data as _data
from .eval_field import _gather_embeddings

GP = _data.gp_config.OUTPUT_DIR
VA = f"{GP}/arch_varch/v_arch.npy"
GI = f"{GP}/arch_varch/v_arch_gi.npy"
OUT_Z = f"{GP}/arch_varch/desc_zonly.npy"
OUT_C = f"{GP}/arch_varch/desc_concat.npy"


def _l2(x: np.ndarray) -> np.ndarray:
    return x / np.clip(np.linalg.norm(x, axis=1, keepdims=True), 1e-8, None)


def main() -> None:
    gi = np.load(GI).astype(np.int64)
    va = _l2(np.load(VA).astype(np.float32))              # (N, 4096)
    mm = _data.open_embedding_memmap()
    z = _l2(_gather_embeddings(mm, gi))                   # (N, 4096), row-aligned to gi
    assert z.shape == va.shape, (z.shape, va.shape)

    inv_sqrt2 = np.float32(1.0 / np.sqrt(2.0))
    concat = np.concatenate([z * inv_sqrt2, va * inv_sqrt2], axis=1)  # unit norm

    np.save(OUT_Z, z.astype(np.float16))
    np.save(OUT_C, concat.astype(np.float16))
    print(f"[concat] wrote {OUT_Z} {z.shape} and {OUT_C} {concat.shape} "
          f"(N={len(gi):,})", flush=True)


if __name__ == "__main__":
    main()
