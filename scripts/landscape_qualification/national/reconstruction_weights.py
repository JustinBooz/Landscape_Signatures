"""Finite panel support/mass accounting, without source access or admission.

The caller supplies qualified metadata; this module does not establish its truth.
The estimand is conditional on the exact panel. Each declared image receives an
equal share of its capture's explicit rational mass, then that share is divided
over its declared support cells. Empty support and unavailable cells retain an
explicit mass deficit. No read-time renormalization or zero-code exclusion occurs.
The second account gives each declared support cell unit mass. A national capture
census or a change of support requires a different, separately admitted contract.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from fractions import Fraction
import hashlib
import json
import math

VERSION = "c1_panel_support_weights_v1"
ALL_CELLS = (1 << 64) - 1
MAX_IMAGES = 8


def require(ok, message):
    if not ok:
        raise ValueError(message)


def rational(value):
    """JSON-safe exact number; denominators never come from floating inputs."""
    return {"numerator": value.numerator, "denominator": value.denominator}


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


@dataclass(frozen=True)
class ImageSupport:
    ordinal: int
    image_uid: str
    capture_key: str
    support_bits: int
    present_bits: int

    def validate(self):
        require(type(self.ordinal) is int and self.ordinal >= 0, "Invalid ordinal")
        for name in ("image_uid", "capture_key"):
            x = getattr(self, name)
            require(type(x) is str and 0 < len(x.encode("utf-8")) <= 4096,
                    "Missing or oversized identity")
        for name in ("support_bits", "present_bits"):
            x = getattr(self, name)
            require(type(x) is int and 0 <= x <= ALL_CELLS, "Invalid 64-cell mask")


def build_census(records, capture_masses, *, population_id, metadata_sha256, support_policy):
    """Return two weight accounts and exact expected/observed/deficit masses.

    `capture_masses` maps every capture key to (integer numerator, denominator).
    It must be explicit even when every capture is given mass one. The binding
    covers row order, all masks, capture membership and this finite mass policy.
    `present_bits` denotes joint dense/code availability from a complete missing
    ledger, not positive norms, nonempty codes or valid exterior evidence.
    """
    require(type(records) in (list, tuple) and 0 < len(records) <= MAX_IMAGES,
            "Only a finite panel of at most eight images is supported")
    require(type(population_id) is str and 0 < len(population_id.encode()) <= 4096,
            "Explicit panel population required")
    require(type(metadata_sha256) is str and len(metadata_sha256) == 64 and
            all(c in "0123456789abcdef" for c in metadata_sha256), "Metadata identity required")
    require(support_policy in ("all_original_cells", "frozen_primary_mask"), "Unknown support policy")
    require(all(type(r) is ImageSupport for r in records), "Explicit image support records required")
    for i, r in enumerate(records):
        r.validate()
        require(r.ordinal == i, "Panel order must be contiguous")
        if support_policy == "all_original_cells":
            require(r.support_bits == ALL_CELLS, "All-cell support requires exactly 64 cells")
    require(len({r.image_uid for r in records}) == len(records), "Duplicate image identity")
    keys = {r.capture_key for r in records}
    require(type(capture_masses) is dict and set(capture_masses) == keys, "Exact capture mass census required")
    masses = {}
    for key, pair in capture_masses.items():
        require(type(pair) in (list, tuple) and len(pair) == 2 and
                all(type(x) is int for x in pair), "Mass must be an exact integer ratio")
        a, b = pair
        require(0 <= a <= (1 << 63) - 1 and 1 <= b <= (1 << 63) - 1, "Invalid capture mass ratio")
        masses[key] = Fraction(a, b)
    counts = {key: sum(r.capture_key == key for r in records) for key in keys}
    totals = {k: Fraction(0) for k in ("requested", "assigned", "observed", "missing", "no_support",
                                      "assigned_fp64_error", "observed_fp64_error")}
    by_capture, rows = {}, []
    token_declared = token_observed = 0
    for key in sorted(keys):
        by_capture[key] = {k: Fraction(0) for k in totals}
        by_capture[key]["requested"] = masses[key]
    for r in records:
        n = r.support_bits.bit_count()
        observed = (r.support_bits & r.present_bits).bit_count()
        share = masses[r.capture_key] / counts[r.capture_key]
        cell = share / n if n else Fraction(0)
        stored = float(cell)
        require(math.isfinite(stored) and (cell == 0 or stored > 0), "FP64 mass is not representable")
        error = Fraction.from_float(stored) - cell
        account = by_capture[r.capture_key]
        account["assigned"] += cell * n
        account["observed"] += cell * observed
        account["missing"] += cell * (n - observed)
        account["no_support"] += share if not n else 0
        account["assigned_fp64_error"] += error * n
        account["observed_fp64_error"] += error * observed
        weights = [stored if r.support_bits & (1 << c) else 0.0 for c in range(64)]
        token = [1.0 if r.support_bits & (1 << c) else 0.0 for c in range(64)]
        rows.append(dict(**asdict(r), support_cells=n, observed_cells=observed,
                         nominal_image_mass=rational(share), exact_supported_cell_mass=rational(cell),
                         weights={"capture": weights, "token": token}))
        token_declared += n
        token_observed += observed
    for values in by_capture.values():
        require(values["requested"] == values["observed"] + values["missing"] + values["no_support"],
                "Capture mass conservation failed")
        for key in totals:
            totals[key] += values[key]
    contract = dict(version=VERSION, scope="finite_panel_conditional_engineering",
                    population_id=population_id, metadata_sha256=metadata_sha256, support_policy=support_policy,
                    availability_policy="complete_joint_dense_code_missing_ledger_not_positive_code_or_norm",
                    capture_mass_policy="explicit_capture_mass_equal_declared_images_equal_support_cells",
                    token_mass_policy="one_per_declared_support_cell",
                    missing_policy="preserve_assigned_mass_no_renormalization",
                    empty_support_policy="preserve_nominal_image_mass_as_unallocated",
                    zero_target_policy="include_present_zero", records=[asdict(r) for r in records],
                    capture_masses={k: rational(masses[k]) for k in sorted(keys)})
    return dict(contract=contract, contract_sha256=hashlib.sha256(canonical(contract).encode()).hexdigest(),
                images=rows, captures={k: {x: rational(v) for x, v in values.items()} for k, values in by_capture.items()},
                totals={k: rational(v) for k, v in totals.items()},
                token_counts=dict(declared=token_declared, observed=token_observed,
                                  missing=token_declared-token_observed),
                feature_access_authorized=False, metadata_qualified_by_this_helper=False,
                national_capture_census=False)


def verify_observed_support(census, ordinal, *, present_bits, retained_bits):
    """Reject changed availability/support; never recompute surviving weights."""
    require(type(ordinal) is int and 0 <= ordinal < len(census["images"]), "Invalid image ordinal")
    row = census["images"][ordinal]
    for value in (present_bits, retained_bits):
        require(type(value) is int and 0 <= value <= ALL_CELLS, "Invalid observed mask")
    require(present_bits == row["present_bits"] and retained_bits == row["support_bits"],
            "Actual support differs from the frozen census; stop without reweighting")
