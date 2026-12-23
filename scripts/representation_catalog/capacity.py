"""Read-only storage preflight for alternative representation layouts.

At most one destination volume is counted. Using an image's existing banks
and calculating its layers in memory creates no permanent tensor cache.
The scenarios below are alternatives, not required parts of an export.
"""

from __future__ import annotations

import argparse
import json
import shutil
from contextlib import closing
from pathlib import Path

from graph_pipeline.attention_lane.layer_features import LAYERS, N_PARTS, PATCHES, WIDTH

GIB = 1 << 30
HEADS, PREFIX = 16, 5


def estimate(images, *, free_bytes, reserve_bytes, queries=0):
    for name, n, low in (
        ("images", images, 1),
        ("free", free_bytes, 0),
        ("reserve", reserve_bytes, 0),
        ("queries", queries, 0),
    ):
        if type(n) is not int or n < low:
            raise ValueError(f"Invalid {name}")
    if queries > 16:
        raise ValueError("Use up to 16 attention queries per image")
    available = max(0, free_bytes - reserve_bytes)
    # Four layers, FP32. CLS + four registers precede patch positions.
    key_count = PATCHES + PREFIX
    scalar_bytes = 4 * len(LAYERS)
    means = scalar_bytes * N_PARTS * WIDTH
    query = scalar_bytes * HEADS * key_count
    alternatives = {
        "part_means": means,
        "full_patch_tokens": scalar_bytes * PATCHES * WIDTH,
        "all_attention_matrices": query * key_count,
    }
    if queries:
        alternatives["part_means_and_selected_attention"] = means + queries * query
    return {
        "images": images,
        "selected_queries_per_layer": queries,
        "free_bytes": free_bytes,
        "reserve_bytes": reserve_bytes,
        "usable_bytes": available,
        "reserve_available": free_bytes >= reserve_bytes,
        "incremental_tensor_cache_bytes_on_demand": 0,
        "estimates": {
            k: {
                "bytes_per_image": n,
                "payload_bytes": n * images,
                "shortfall_bytes": max(0, n * images - available),
                "max_images_by_payload_only": available // n,
            }
            for k, n in alternatives.items()
        },
        "limits": "Raw FP32 arrays only. Excludes metadata, filesystem overhead, "
        "other representations, temporary files and compression. "
        "These are hypothetical sizes, not available coverage or export approval.",
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--target", type=Path, required=True, help="Existing output volume or directory"
    )
    ap.add_argument(
        "--catalog",
        type=Path,
        help="Use the local read-only catalog to count indexed images",
    )
    ap.add_argument(
        "--images",
        type=int,
        help="Override the count to model a hypothetical selection",
    )
    ap.add_argument(
        "--queries",
        type=int,
        default=0,
        help="Number of selected CLS/patch queries, 0..16",
    )
    ap.add_argument(
        "--reserve-gib", type=int, default=2, help="GiB to subtract before estimates"
    )
    args = ap.parse_args()
    if not args.target.is_dir():
        ap.error("Point --target at an existing directory on the intended disk")
    target = args.target.resolve()
    images = args.images
    details = {}
    if args.catalog is not None:
        from .catalog import Catalog

        with closing(Catalog(args.catalog)) as catalog:
            n = catalog.db.execute("SELECT count(*) FROM images").fetchone()[0]
            details = {
                "catalog_images": n,
                "catalog_bytes": catalog.path.stat().st_size,
                "catalog_shards": catalog.db.execute(
                    "SELECT count(*) FROM shards"
                ).fetchone()[0],
                "by_source": dict(
                    catalog.db.execute(
                        "SELECT coalesce(source,'unknown'), count(*) "
                        "FROM images GROUP BY coalesce(source,'unknown')"
                    )
                ),
            }
            if images is None:
                images = n
    if images is None:
        ap.error("Provide --catalog or --images")
    try:
        plan = estimate(
            images,
            free_bytes=shutil.disk_usage(target).free,
            reserve_bytes=args.reserve_gib * GIB,
            queries=args.queries,
        )
    except ValueError as exc:
        ap.error(str(exc))
    print(json.dumps(dict(target=str(target), **details, **plan), indent=2))


if __name__ == "__main__":
    main()
