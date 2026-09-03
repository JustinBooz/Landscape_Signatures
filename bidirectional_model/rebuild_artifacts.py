"""Rebuild the bidirectional model's data-side artifact caches, deliberately.

This is the manual recovery path the F8 provenance gate points at
(``data.check_artifact_provenance``): when the manifest, the alignment-repair
marker, or the FeatureSpec changes, cached encoder fits are refused — they must
be re-fit here, on purpose, never silently inside a training run.

What it does (refit only; it never trains, never launches jobs):
  1. verifies the F8 alignment-repair marker for the active variant
     (``data.require_alignment_repair`` — hard gate, no bypass here);
  2. re-fits the standardizer + categorical/nuisance encoder caches for the
     chosen spec with ``overwrite=True`` and writes a fresh provenance stamp
     (the stamp is spec-exact: switching specs requires another rebuild);
  3. reports the canonical cluster-label source for the active REDUCTION_TAG
     (path + inferred K) so a tag mismatch is visible before training;
  4. with ``--aux``, reports per-image WS1/WS2 aux-target coverage
     (localizability, gradient, local_id) — read-only.

Usage (from the repo root, in the baukultur_vpr env)::

    LANDSCAPE_VARIANT=7b REDUCTION_TAG=native4096 \\
        python -m bidirectional_model.rebuild_artifacts --spec coords_only --aux

It is intentionally NOT invoked automatically anywhere.
"""

from __future__ import annotations

import argparse
import json

import numpy as np

from . import data
from .feature_spec import (
    coords_hires_feature_spec,
    coords_only_feature_spec,
    default_feature_spec,
)

SPEC_FACTORIES = {
    "coords_only": coords_only_feature_spec,
    "coords_hires": coords_hires_feature_spec,
    "default": default_feature_spec,
}


def report_canonical_labels() -> None:
    tag = data.gp_config.active_reduction_tag()
    labels = data.load_canonical_cluster_labels()
    k = int(np.max(labels)) + 1
    print(
        f"[rebuild] canonical labels: tag={tag} K={k} "
        f"({labels.shape[0]:,} rows)"
    )


def report_aux_coverage(n_expected: int | None = None) -> None:
    aux = data.load_aux_targets(data.AUX_TARGET_NAMES, n_expected=n_expected)
    for name, arr in aux.items():
        # Vector targets (e.g. texture, (N, k)): a ROW is defined iff all its
        # axes are finite — mirroring LandscapeDataset's row-level mask.
        defined = np.isfinite(arr) if arr.ndim == 1 else np.isfinite(arr).all(axis=1)
        frac = float(defined.mean()) if defined.size else float("nan")
        print(
            f"[rebuild] aux '{name}': {int(defined.sum()):,}/{arr.shape[0]:,} rows "
            f"defined ({frac:.1%})"
        )


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument(
        "--spec",
        choices=list(SPEC_FACTORIES),
        default="coords_only",
        help="FeatureSpec the encoder caches are fit for (the provenance stamp "
        "is spec-exact; a different spec needs its own rebuild)",
    )
    p.add_argument(
        "--aux",
        action="store_true",
        help="also load + report WS1/WS2 aux-target coverage (read-only)",
    )
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="report gates/labels/aux only; do not refit the encoder caches",
    )
    args = p.parse_args()
    spec = SPEC_FACTORIES[args.spec]()

    print(
        f"[rebuild] variant={data.gp_config.VARIANT} "
        f"tag={data.gp_config.active_reduction_tag()} spec={args.spec}"
    )
    print(f"[rebuild] artifact dir: {data.ARTIFACT_DIR}")

    # 1. F8 gate (raises if the repair marker is missing).
    data.require_alignment_repair()
    print(f"[rebuild] F8 alignment marker OK: {data.ALIGNMENT_MARKER_PATH}")

    # 2. Refit the caches — the only write this script performs.
    if args.dry_run:
        print("[rebuild] --dry-run: skipping encoder refit")
    else:
        print("[rebuild] refitting encoders (reads manifest+geo+labes; minutes)...")
        std, cat_enc, nui_enc = data.fit_and_save_encoders(spec, overwrite=True)
        print(
            f"[rebuild] encoders refit: {len(std.mean)} numerics, "
            f"{len(cat_enc.tables)} categoricals, {len(nui_enc.tables)} nuisances"
        )
        with open(data.PROVENANCE_PATH) as f:
            stamp = json.load(f)
        print(f"[rebuild] provenance stamp: {data.PROVENANCE_PATH}")
        print(json.dumps(stamp, indent=2, sort_keys=True))

    # 3. Canonical label source for the active tag.
    report_canonical_labels()

    # 4. Optional aux coverage.
    if args.aux:
        report_aux_coverage()

    print("[rebuild] done — nothing was trained or launched.")


if __name__ == "__main__":
    main()
