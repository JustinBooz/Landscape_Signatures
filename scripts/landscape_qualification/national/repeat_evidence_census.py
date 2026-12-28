#!/usr/bin/env python3
"""Bounded metadata evidence census for the m6 capture manifest.

The output describes metadata evidence only. It does not establish eligibility,
protection clearance, or a usable-repeat estimate.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any, Iterable, Mapping

SOURCE = Path(
    "/home/jubooz/landscape_signatures/v2_data/"
    "predictive_landscape_metadata_recovery_20261027/generations/m6/outputs/"
    "consumer_bridge/manifest/captures.parquet"
)
PROJECTION = ("capture", "campaign_identity_verified", "campaign_identity", "campaign_evidence")
EXPECTED_TYPES = {
    "capture": "large_string",
    "campaign_identity_verified": "bool",
    "campaign_identity": "large_string",
    "campaign_evidence": "large_string",
}
MAX_ROWS = 100_000
MAX_UNIQUE_KEYS = 100_000
MAX_BATCH_SIZE = 65_536


def _nonblank(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def validate_schema_fields(names: Iterable[str], types: Mapping[str, str]) -> None:
    names = tuple(names)
    missing = set(PROJECTION) - set(names)
    if missing:
        raise ValueError(f"source schema lacks required projected fields: {sorted(missing)}")
    drift = {name: types.get(name) for name, expected in EXPECTED_TYPES.items() if types.get(name) != expected}
    if drift:
        raise ValueError(f"source projected field types differ from inspected contract: {drift}")


def _same_state(left: tuple[Any, Any, Any], right: tuple[Any, Any, Any]) -> bool:
    # Python considers True == 1; evidence-state comparisons must not.
    return all(type(a) is type(b) and a == b for a, b in zip(left, right))


def validate_footer_row_count(observed: int, footer: int) -> None:
    if observed != footer:
        raise ValueError(f"observed row count {observed} differs from footer count {footer}")


def summarize_rows(rows: Iterable[Mapping[str, Any]], *, max_rows: int = MAX_ROWS,
                   max_unique_keys: int = MAX_UNIQUE_KEYS) -> dict[str, Any]:
    """Aggregate a projected stream, retaining no emitted identifiers."""
    if max_rows < 0 or max_unique_keys < 0:
        raise ValueError("caps must be nonnegative")
    groups: dict[str, tuple[Any, Any, Any]] = {}
    conflict_keys: set[str] = set()
    duplicate_keys = inconsistent_keys = missing_key_rows = rows_n = 0
    raw_states: Counter[str] = Counter()
    missing_identity = missing_evidence = raw_positive_rows = 0

    for row in rows:
        rows_n += 1
        if rows_n > max_rows:
            raise ValueError(f"input exceeds row cap ({max_rows})")
        key = row.get("capture")
        verified = row.get("campaign_identity_verified")
        identity, evidence = row.get("campaign_identity"), row.get("campaign_evidence")
        if type(key) is not str or not key.strip():
            missing_key_rows += 1
        else:
            if key in groups:
                duplicate_keys += 1
            elif len(groups) >= max_unique_keys:
                raise ValueError(f"input exceeds unique capture-key cap ({max_unique_keys})")

        if verified is True:
            raw_states["true"] += 1
            if _nonblank(identity) and _nonblank(evidence):
                raw_positive_rows += 1
        elif verified is False:
            raw_states["false"] += 1
        elif verified is None:
            raw_states["null"] += 1
        else:
            raw_states["conflict"] += 1
        if not _nonblank(identity):
            missing_identity += 1
        if not _nonblank(evidence):
            missing_evidence += 1

        if type(key) is not str or not key.strip():
            continue
        state = (verified, identity, evidence)
        prior = groups.get(key)
        if prior is None:
            groups[key] = state
        elif not _same_state(prior, state):
            inconsistent_keys += 1
            conflict_keys.add(key)

    campaigns = {
        state[1]
        for key, state in groups.items()
        if key not in conflict_keys
        and state[0] is True
        and _nonblank(state[1])
        and _nonblank(state[2])
    }
    return {
        "rows": rows_n,
        "unique_nonblank_capture_keys": len(groups),
        "verification_state_rows": {k: raw_states.get(k, 0) for k in ("true", "false", "null", "conflict")},
        "raw_positive_campaign_rows": raw_positive_rows,
        "distinct_documented_verified_campaigns": len(campaigns),
        "missing_nonblank_identity_rows": missing_identity,
        "missing_nonblank_evidence_rows": missing_evidence,
        "duplicate_capture_key_rows_after_first": duplicate_keys,
        "inconsistent_capture_key_rows": inconsistent_keys,
        "capture_keys_with_conflicting_evidence": len(conflict_keys),
        "capture_key_missing_or_blank_rows": missing_key_rows,
        "interpretation": "metadata evidence census only; no eligibility, protection, or usable-repeat determination",
    }


def census_parquet(path: Path = SOURCE, batch_size: int = 8192) -> dict[str, Any]:
    if type(batch_size) is not int or not 1 <= batch_size <= MAX_BATCH_SIZE:
        raise ValueError(f"batch_size must be an integer in 1..{MAX_BATCH_SIZE}")
    try:
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise RuntimeError("PyArrow is required (use the baukultur_vpr conda environment)") from exc
    pf = pq.ParquetFile(path)
    schema = pf.schema_arrow
    validate_schema_fields(schema.names, {name: str(schema.field(name).type) for name in schema.names})
    footer_rows = pf.metadata.num_rows
    if footer_rows > MAX_ROWS:
        raise ValueError(f"footer row count {footer_rows} exceeds row cap ({MAX_ROWS})")

    def projected_rows():
        for batch in pf.iter_batches(batch_size=batch_size, columns=list(PROJECTION)):
            yield from batch.to_pylist()

    result = summarize_rows(projected_rows())
    validate_footer_row_count(result["rows"], footer_rows)
    result["source_rows_in_footer"] = footer_rows
    result["projection"] = list(PROJECTION)
    result["source_path"] = str(path)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--batch-size", type=int, default=8192)
    args = parser.parse_args()
    if not 1 <= args.batch_size <= MAX_BATCH_SIZE:
        parser.error(f"--batch-size must be in 1..{MAX_BATCH_SIZE}")
    print(json.dumps(census_parquet(args.source, args.batch_size), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
