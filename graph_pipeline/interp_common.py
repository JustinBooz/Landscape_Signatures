"""
interp_common.py — generation-scoped routing for the WS1/WS2 + interpretation/VLM
family (WP6 refactor, 2026-07-16; WSF_READINESS B19/B21/B22/B23).
==================================================================================
Single source of truth for everything the interpretation family used to hardcode:

  * the GENERATION TRIO (v1: 7b/vith16plus/vjepa2 · v2: 7b_v2/aim_v2/vjepa2_v2),
    with AIM marked as the ONE-DIRECTIONAL control (D17: modes on AIM falsify;
    continuum/agreement on AIM never confirms — its readings must never demote
    or promote a structure on their own);
  * the ANCHOR dir (v1: outputs · v2: outputs_v2_7b) where atlas/archetype/QC/
    VLM artifacts live;
  * N/dim/dtype from `embeddings_normed_shape.json` — NEVER a hardcoded
    7_215_142 (a 13.8M v2 mmap prefix-read at 7.2M silently drops 48% of the
    corpus — WSF B21);
  * the cross-variant rowmap (CROSS_VARIANT_ALIGNMENT env wins; the v1 rowmap
    is FORBIDDEN on *_v2 rows — the hub of the v1 map, vith16plus, has no v2
    counterpart and v1/v2 are different row spaces);
  * the WS1 data-integrity marker gate (v1: META_ALIGNMENT_REPAIRED.marker ·
    *_v2: V2_ALIGNMENT_ATTESTED.marker written by build_corrected_manifest);
  * a write-guard that REFUSES to write into a v1 output dir when
    LANDSCAPE_VARIANT is *_v2 (registered v1 artifacts are read-only).

Every guard FAILS LOUDLY (raise) rather than warn — silent v1 reuse under a v2
run is the exact corruption class this module exists to stop.
"""
from __future__ import annotations

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config  # noqa: E402

V1_MARKER = "META_ALIGNMENT_REPAIRED.marker"
V2_MARKER = "V2_ALIGNMENT_ATTESTED.marker"

# per-generation trio: (variant, out_subdir, one_directional)
# one_directional=True == the deliberately-weaker robustness control (AIM, D17):
# its evidence is falsifier-only and must never demote/promote on its own.
_TRIOS = {
    "v1": (("7b", "outputs", False),
           ("vith16plus", "outputs_vith16plus", False),
           ("vjepa2", "outputs_vjepa2", False)),
    "v2": (("7b_v2", "outputs_v2_7b", False),
           ("aim_v2", "outputs_v2_aim", True),
           ("vjepa2_v2", "outputs_v2_vjepa2", False)),
}
_V1_OUT_SUBDIRS = ("outputs", "outputs_vith16plus", "outputs_vjepa2")


def is_v2():
    return config.VARIANT.endswith("_v2")


def generation():
    return "v2" if is_v2() else "v1"


def anchor_variant():
    """The anchor/hub backbone of this generation (atlas/QC/VLM artifacts)."""
    return "7b_v2" if is_v2() else "7b"


def _ms(sub):
    """Milestone-scope a v2 out_subdir (VERIFY-2 (d)2): under V2_MILESTONE=M2/M3
    every read AND write must land in the suffixed dirs, or the whole
    interpretation family reads M1's complete-looking artifacts and overwrites
    them with wrong-milestone results. M1 == unsuffixed (config convention)."""
    if sub.startswith("outputs_v2_"):
        return sub + config.milestone_suffix()
    return sub


def anchor_dir():
    return os.path.join(config.BASE_DIR, _ms(_TRIOS[generation()][0][1]))


def require_anchor_variant(what):
    """Anchor-frame scripts (axis atlas consumers, archetypes, QC, VLM, ws3d)
    must run under the anchor variant — their artifacts are keyed in the anchor
    gid frame and live in the anchor dir. Running them under aim_v2/vjepa2_v2
    (or vith16plus) would route paths into a partner dir and silently produce a
    mis-keyed artifact set."""
    if config.VARIANT == "synthetic":
        return
    if config.VARIANT != anchor_variant():
        raise SystemExit(
            f"[interp_common] {what}: LANDSCAPE_VARIANT={config.VARIANT!r} is not the "
            f"anchor variant {anchor_variant()!r} of the {generation()} generation — "
            f"this script's artifacts are anchor-frame-keyed. Export "
            f"LANDSCAPE_VARIANT={anchor_variant()} (partner backbones are consumed "
            f"via variant_trio(), never by re-running the script under them).")


def variant_trio(require_exists=False):
    """[(variant, out_dir, tag, dim, one_directional)] for THIS generation.

    tag = f"native{dim}" — NB the v2 trio has a TAG STRING COLLISION
    (7b_v2 and aim_v2 are both native4096); disambiguate by VARIANT, never by
    tag, in any cross-backbone table (config.py aim_v2 note)."""
    out = []
    for variant, sub, one_dir in _TRIOS[generation()]:
        d = os.path.join(config.BASE_DIR, _ms(sub))
        if require_exists and not os.path.isdir(d):
            continue
        dim = config._VARIANT_CONFIG[variant]["embedding_dim"]
        out.append((variant, d, f"native{dim}", dim, one_dir))
    return out


def trio_entry(variant):
    for v, d, tag, dim, one_dir in variant_trio():
        if v == variant:
            return v, d, tag, dim, one_dir
    raise KeyError(f"{variant!r} is not in the {generation()} trio")


def n_rows_dim(out_dir=None):
    """(N, dim, dtype) of the normed-embedding mmap, from its shape sidecar.
    A missing sidecar is FATAL — sizing a memmap from a hardcoded constant
    prefix-reads silently (WSF B21)."""
    out_dir = out_dir or config.OUTPUT_DIR
    p = os.path.join(out_dir, "embeddings_normed_shape.json")
    if not os.path.exists(p):
        raise RuntimeError(
            f"[interp_common] {p} missing — cannot size the embeddings mmap. "
            f"NEVER fall back to a hardcoded row count (a wrong N prefix-reads "
            f"the memmap silently). Run s02 for this variant first.")
    meta = json.load(open(p))
    shape = meta["shape"]
    return int(shape[0]), int(shape[1]), meta.get("dtype", "float16")


def open_normed_mmap(out_dir=None):
    import numpy as np
    out_dir = out_dir or config.OUTPUT_DIR
    n, d, dt = n_rows_dim(out_dir)
    return np.memmap(os.path.join(out_dir, "embeddings_normed.mmap"),
                     dtype=dt, mode="r", shape=(n, d))


def alignment_path():
    """The generation's cross-variant rowmap. CROSS_VARIANT_ALIGNMENT env wins;
    under *_v2 the v1 rowmap is refused whatever the env says."""
    v1_default = os.path.join(config.BASE_DIR, "outputs",
                              "cross_variant_alignment.parquet")
    env = os.environ.get("CROSS_VARIANT_ALIGNMENT")
    if not is_v2():
        return env or v1_default
    p = env or os.path.join(config.BASE_DIR, _ms("outputs_v2_7b"),
                            "cross_variant_alignment.parquet")
    if os.path.realpath(p) == os.path.realpath(v1_default):
        raise RuntimeError(
            "[interp_common] the v1 rowmap (outputs/cross_variant_alignment.parquet, "
            "hub=vith16plus) is FORBIDDEN on *_v2 rows — v1 and v2 are different row "
            "spaces. Build/point CROSS_VARIANT_ALIGNMENT at the v2 rowmap "
            "(scripts/one_off/build_cross_variant_rowmap_v2.py -> "
            "outputs_v2_7b/cross_variant_alignment.parquet).")
    return p


def aligned_rows():
    """{variant: int64 row-index array} of the confident aligned rows across the
    generation trio, all the same length/order (anchor-row order).

    v2: the rowmap carries global_index_<variant> columns directly (exact
    image_uid join, confident-by-construction). v1: reproduces the legacy
    image_id-merge logic byte-for-byte (make_axis_atlas 2026-06/07 behavior)."""
    import numpy as np
    import pandas as pd
    trio = variant_trio()
    al = pd.read_parquet(alignment_path())
    if is_v2():
        need = [f"global_index_{v}" for v, *_ in trio]
        missing = [c for c in need if c not in al.columns]
        if missing:
            raise RuntimeError(
                f"[interp_common] v2 rowmap {alignment_path()} lacks columns "
                f"{missing} — wrong/stale rowmap? Rebuild with "
                f"build_cross_variant_rowmap_v2.py.")
        al = al[al["confident"]]
        return {v: al[f"global_index_{v}"].to_numpy(np.int64)
                for v, *_ in trio}
    # ---- v1 legacy path (identical to the registered make_axis_atlas logic) ----
    al = al[al.confident & al.image_id_7b.notna() & al.image_id_vjepa2.notna()]

    def rows_for(col, mdir):
        m = pd.read_parquet(os.path.join(mdir, "manifest.parquet"),
                            columns=["image_id"])
        m["row"] = np.arange(len(m), dtype=np.int64)
        return al[[col]].merge(m, left_on=col, right_on="image_id",
                               how="left")["row"].to_numpy()

    raw = {v: rows_for(f"image_id_{v}", d) for v, d, *_ in trio}
    ok = np.ones(len(al), bool)
    for r in raw.values():
        ok &= ~np.isnan(r.astype(float))
    return {v: r[ok].astype(np.int64) for v, r in raw.items()}


def assert_v2_write_dir(path, what=""):
    """Under *_v2, refuse any artifact path that resolves into a v1 output dir
    (and require it to live under an outputs_v2_* dir). Returns `path`."""
    if not is_v2():
        return path
    rp = os.path.realpath(path)
    for sub in _V1_OUT_SUBDIRS:
        v1d = os.path.realpath(os.path.join(config.BASE_DIR, sub))
        if rp == v1d or rp.startswith(v1d + os.sep):
            raise RuntimeError(
                f"[interp_common] {what or 'write'}: {path} resolves into the "
                f"REGISTERED v1 dir {sub}/ while LANDSCAPE_VARIANT="
                f"{config.VARIANT} — v1 artifacts are read-only under a v2 run "
                f"(WSF B21). Route through interp_common.anchor_dir()/variant_trio().")
    if f"{os.sep}outputs_v2_" not in rp and f"{os.sep}outputs_synthetic" not in rp:
        raise RuntimeError(
            f"[interp_common] {what or 'write'}: {path} is not inside an "
            f"outputs_v2_* dir while LANDSCAPE_VARIANT={config.VARIANT} — "
            f"refusing an un-scoped write.")
    return path


def alignment_marker_gate(out_dir=None):
    """B19 generation-scoped data-integrity gate (s15/s16/s17/s20 + consumers):
    location-derived columns (pano_id, sidecars, nuisances) are valid only once
    the generation's alignment attestation exists in the variant dir.
      v1  -> META_ALIGNMENT_REPAIRED.marker (repair_meta_alignment.py)
      *_v2-> V2_ALIGNMENT_ATTESTED.marker  (build_corrected_manifest.py --write-marker)
    synthetic is exempt. Raises SystemExit when missing; returns the path."""
    if config.VARIANT == "synthetic":
        return None
    out_dir = out_dir or config.OUTPUT_DIR
    if is_v2():
        p = os.path.join(out_dir, V2_MARKER)
        if not os.path.exists(p):
            raise SystemExit(
                f"{p} missing — run build_corrected_manifest.py --variant "
                f"{config.VARIANT} --write-marker first (unattested v2 manifests: "
                f"pano_id/sidecar/nuisance columns are not proven row-aligned). "
                f"The v1 {V1_MARKER} does NOT satisfy this gate on *_v2.")
        return p
    p = os.path.join(out_dir, V1_MARKER)
    if not os.path.exists(p):
        raise SystemExit(f"{p} missing — run repair_meta_alignment.py first "
                         f"(pre-repair pano_id/nuisance are invalid)")
    return p


def leiden_ref_path(out_dir, tag):
    """The reference-Leiden label file for a variant dir + tag (REF_* grid)."""
    res_str = f"{config.REF_RES:.2f}".replace(".", "")
    return os.path.join(out_dir,
                        f"leiden_{tag}_k{config.REF_K}_{config.REF_GRAPH}"
                        f"_res{res_str}_seed{config.REF_SEED}.npy")


def refuse_v2(what, why="not part of the registered v2 program"):
    """Loud exclusion for scripts registered OUT of v2 (check_axis_identity,
    candidate_correspondence, s_archetypes_ksweep — WSF §2 exclusion list)."""
    if is_v2():
        raise SystemExit(
            f"[interp_common] {what} is EXCLUDED from the v2 generation "
            f"({why}). Refusing to run under LANDSCAPE_VARIANT={config.VARIANT}.")
