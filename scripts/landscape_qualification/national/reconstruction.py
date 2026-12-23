"""Bounded R1 production-code decoding and weighted, centred diagonal accounts.

This module does not open banks, select populations, encode images or launch jobs.
A qualified caller supplies stored CSR coefficients, matching decoder, target,
mask, weights and C0 identities. See C1_README.md for exact source conventions.
No N-by-N or full covariance matrix is formed. All persistent numerical moments
are FP64; reconstruction is CSR-by-decoder FP32 with the original bias.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
from typing import Mapping

import numpy as np
from scipy import sparse


class ReconstructionContractError(ValueError):
    """Inputs or a saved checkpoint do not satisfy the frozen account contract."""


def require(condition, message):
    if not condition:
        raise ReconstructionContractError(message)


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def fingerprint(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def array_identity(array):
    array = np.ascontiguousarray(array)
    return dict(shape=list(array.shape), dtype=array.dtype.str,
                sha256=hashlib.sha256(memoryview(array).cast("B")).hexdigest())


@dataclass(frozen=True)
class AccountBinding:
    """Source/measurement identities, not a claim that real data were qualified.

    IDs must identify immutable manifests/receipts, not a mutable path alone.
    The caller independently verifies these identities and protected-role access.
    """
    family: str
    dense_generation: str
    sparse_generation: str
    decoder_generation: str
    mask_generation: str
    normalization: str
    population_contract: str
    weight_policy: str
    key_schema: str
    zero_target_policy: str

    def __post_init__(self):
        require(self.family in ("scene", "region"), "Unknown feature space")
        require(all(isinstance(v, str) and v.strip() for v in vars(self).values()),
                "Every account identity must be explicit")
        require(self.zero_target_policy in ("include_present_zero", "exclude_zero_for_direction_only"),
                "A zero-target scope policy must be explicitly bound")
        expected = {"scene": "stored_l2_fp16_promote_fp32",
                    "region": "q_int8_scale_fp16_l2_fp32_epsilon_1e-6"}
        require(self.normalization == expected[self.family], "Wrong production normalization")

    @property
    def digest(self):
        return fingerprint(vars(self))


def region_target(q, scale, *, max_rows=4096):
    """Exact s36_region_sae target convention; return FP32 target and raw L2.

    The retained raw-norm file is rounded fp16 and cannot replace this FP32 norm.
    The flat bank's token_l2 measures the *code*, not the dense input. Zero targets
    remain zero here; an explicit support policy must decide their eligibility.
    """
    q, scale = np.asarray(q), np.asarray(scale)
    require(q.ndim == 2 and 0 < q.shape[1] and len(q) <= max_rows,
            "Regional target exceeds bounded row geometry")
    require(q.dtype == np.int8 and scale.dtype == np.float16 and scale.shape == (len(q),),
            "Expected original int8 q and float16 per-cell scale")
    require(np.isfinite(scale).all() and (scale >= 0).all(), "Invalid quantization scale")
    x = q.astype(np.float32) * scale.astype(np.float32)[:, None]
    norm = np.linalg.norm(x, axis=1)
    require(np.isfinite(norm).all(), "Invalid dequantized norm")
    x /= np.maximum(norm[:, None], np.float32(1e-6))
    return x, norm


def scene_target(stored, *, max_rows=4096):
    """Promote stored L2-normalized fp16; never renormalize its rounded values."""
    stored = np.asarray(stored)
    require(stored.ndim == 2 and 0 < stored.shape[1] and len(stored) <= max_rows
            and stored.dtype == np.float16, "Expected bounded original scene fp16 rows")
    require(np.isfinite(stored).all(), "Nonfinite scene target")
    return stored.astype(np.float32)


class ProductionDecoder:
    """Frozen dictionary copy; bounded exact stored-coefficient CSR decode.

    The dense resident dictionary is M-by-D, not population-by-D. It is copied
    once and bound by content; mutating caller arrays cannot change a decoder.
    Coefficient zeros are legal. Duplicate atom slots are rejected because the
    producing threshold/top-k encoders do not emit them.
    """
    def __init__(self, weights, bias, binding: AccountBinding, *, max_rows=4096,
                 max_nnz=4096 * 256, max_nnz_per_row=256, max_dictionary_bytes=1 << 30):
        weights, bias = np.asarray(weights), np.asarray(bias)
        require(weights.ndim == 2 and min(weights.shape) > 0
                and bias.shape == (weights.shape[1],), "Decoder shape mismatch")
        require(weights.dtype == bias.dtype == np.float32, "Keep original FP32 decoder and bias")
        require(weights.nbytes + bias.nbytes <= max_dictionary_bytes,
                "Resident dictionary exceeds configured budget")
        require(np.isfinite(weights).all() and np.isfinite(bias).all(), "Invalid decoder")
        require(isinstance(max_rows, int) and max_rows > 0 and isinstance(max_nnz, int)
                and max_nnz > 0 and isinstance(max_nnz_per_row, int) and max_nnz_per_row > 0,
                "Invalid decoder batch limits")
        self.weights, self.bias = weights.copy(), bias.copy()
        self.weights.flags.writeable = self.bias.flags.writeable = False
        self.binding, self.max_rows, self.max_nnz = binding, max_rows, max_nnz
        self.max_nnz_per_row = max_nnz_per_row
        self.identity = dict(binding=vars(binding), weights=array_identity(self.weights),
                             bias=array_identity(self.bias), decode="scipy_csr_fp32_plus_bias_fp32")
        self.digest = fingerprint(self.identity)

    def decode(self, indptr, indices, values, *, binding: AccountBinding):
        require(binding == self.binding, "Changed input/dictionary account binding")
        ptr, ids, vals = map(np.asarray, (indptr, indices, values))
        require(ptr.ndim == ids.ndim == vals.ndim == 1 and len(ptr) >= 1,
                "CSR arrays must be one-dimensional")
        require(ptr.dtype.kind in "iu" and ids.dtype.kind in "iu", "CSR pointers/IDs must be integers")
        require(vals.dtype == (np.float16 if binding.family == "region" else np.float32),
                "Stored coefficient precision does not match this family")
        require(len(ptr) - 1 <= self.max_rows and len(ids) <= self.max_nnz,
                "CSR batch exceeds bounded row/nonzero budget")
        require(ptr[0] == 0 and int(ptr[-1]) == len(ids) == len(vals)
                and np.all(ptr[1:] >= ptr[:-1]), "Invalid CSR offsets")
        require(not len(ids) or (int(ids.min()) >= 0 and int(ids.max()) < len(self.weights)),
                "Atom outside matching dictionary")
        require(np.isfinite(vals).all() and np.all(vals >= 0), "Invalid production coefficients")
        for a, b in zip(ptr[:-1], ptr[1:]):
            row = ids[int(a):int(b)]
            require(len(row) <= self.max_nnz_per_row, "Code row exceeds configured memory budget; repartition or rebudget without dropping rows")
            require(len(np.unique(row)) == len(row), "Duplicate atom in production code row")
        csr = sparse.csr_matrix((vals.astype(np.float32), ids.astype(np.int64),
                                 ptr.astype(np.int64)), shape=(len(ptr) - 1, len(self.weights)))
        decoded = np.asarray(csr @ self.weights) + self.bias
        require(np.isfinite(decoded).all(), "Nonfinite reconstruction")
        zero = np.ones(len(ptr) - 1, dtype=bool)
        for i, (a, b) in enumerate(zip(ptr[:-1], ptr[1:])):
            zero[i] = not np.any(vals[int(a):int(b)])
        return decoded, zero


class WeightedMoments:
    """Mergeable weighted means and centred diagonal moments of x, y, e=x-y.

    Stores M2(x), M2(y), M2(e), and C(y,e); x energy equals y + e + 2C.
    Two-pass within-batch centering plus Chan merging avoids E[x²]-E[x]².
    Weights are population masses, not automatically inverse-variance weights;
    sum(w²) is retained but is not an independent-capture sample size estimate.
    """
    fields = ("mean_x", "mean_y", "mean_e", "m2_x", "m2_y", "m2_e", "cross_ye")

    def __init__(self, dimension):
        require(isinstance(dimension, int) and dimension > 0, "Invalid moment dimension")
        self.dimension, self.n, self.weight, self.weight2 = dimension, 0, 0.0, 0.0
        for field in self.fields:
            setattr(self, field, np.zeros(dimension, dtype=np.float64))

    @classmethod
    def from_rows(cls, x, y, weights, *, max_rows=4096):
        x, y, weights = np.asarray(x, np.float64), np.asarray(y, np.float64), np.asarray(weights, np.float64)
        require(x.ndim == 2 and y.shape == x.shape and weights.shape == (len(x),)
                and len(x) <= max_rows, "Moment row geometry/budget mismatch")
        require(np.isfinite(x).all() and np.isfinite(y).all() and np.isfinite(weights).all()
                and (weights >= 0).all(), "Invalid moment input")
        result = cls(x.shape[1])
        active = weights > 0
        x, y, weights = x[active], y[active], weights[active]
        if not len(x):
            return result
        result.n, result.weight = len(x), float(weights.sum(dtype=np.float64))
        result.weight2 = float(np.dot(weights, weights))
        require(np.isfinite(result.weight) and np.isfinite(result.weight2), "Weight sum overflow")
        e = x - y
        centered = []
        for name, values in (("x", x), ("y", y), ("e", e)):
            # A local origin makes large, nearly constant offsets numerically safe.
            shifted = values - values[0]
            offset = np.sum(shifted * weights[:, None], axis=0) / result.weight
            setattr(result, "mean_" + name, values[0] + offset)
            deviation = shifted - offset
            setattr(result, "m2_" + name, np.sum(weights[:, None] * deviation**2, axis=0))
            centered.append(deviation)
        result.cross_ye = np.sum(weights[:, None] * centered[1] * centered[2], axis=0)
        result._validate()
        return result

    def _validate(self):
        require(self.n >= 0 and isinstance(self.n, int) and np.isfinite(self.weight)
                and np.isfinite(self.weight2) and self.weight >= 0 and self.weight2 >= 0,
                "Invalid scalar moment state")
        for field in self.fields:
            a = getattr(self, field)
            require(a.shape == (self.dimension,) and a.dtype == np.float64 and np.isfinite(a).all(),
                    "Invalid vector moment state: " + field)
        require(all(np.all(getattr(self, field) >= 0) for field in ("m2_x", "m2_y", "m2_e")),
                "Negative centred squared deviation")
        require((self.n == 0) == (self.weight == 0) == (self.weight2 == 0), "Inconsistent empty moments")
        if not self.n:
            require(all(not np.any(getattr(self, f)) for f in self.fields), "Nonzero empty moments")

    def merge(self, other):
        require(self.dimension == other.dimension, "Moment feature spaces differ")
        self._validate(); other._validate()
        if not other.n:
            return self
        if not self.n:
            self.n, self.weight, self.weight2 = other.n, other.weight, other.weight2
            for field in self.fields:
                setattr(self, field, getattr(other, field).copy())
            return self
        total = self.weight + other.weight
        require(np.isfinite(total), "Merged mass overflow")
        ratio, factor = other.weight / total, (self.weight / total) * other.weight
        delta = {name: getattr(other, "mean_" + name) - getattr(self, "mean_" + name)
                 for name in ("x", "y", "e")}
        for name in ("x", "y", "e"):
            setattr(self, "m2_" + name, getattr(self, "m2_" + name)
                    + getattr(other, "m2_" + name) + factor * delta[name]**2)
            setattr(self, "mean_" + name, getattr(self, "mean_" + name) + ratio * delta[name])
        self.cross_ye += other.cross_ye + factor * delta["y"] * delta["e"]
        self.n += other.n; self.weight = total; self.weight2 += other.weight2
        self._validate()
        return self

    def copy(self):
        result = WeightedMoments(self.dimension)
        result.n, result.weight, result.weight2 = self.n, self.weight, self.weight2
        for field in self.fields:
            setattr(result, field, getattr(self, field).copy())
        return result

    def scalars(self):
        out = dict(positive_weight_rows=self.n, weight=self.weight, weight2=self.weight2)
        for name in ("x", "y", "e"):
            centered = float(getattr(self, "m2_" + name).sum())
            out["centered_" + name + "_energy"] = centered
            out["raw_" + name + "_energy"] = centered + self.weight * float(np.dot(
                getattr(self, "mean_" + name), getattr(self, "mean_" + name)))
        out["centered_y_e_cross"] = float(self.cross_ye.sum())
        out["raw_y_e_cross"] = out["centered_y_e_cross"] + self.weight * float(np.dot(self.mean_y, self.mean_e))
        denominator = out["centered_x_energy"]
        out["centered_residual_fraction"] = out["centered_e_energy"] / denominator if denominator > 0 else None
        out["reconstruction_sse_over_centered_x"] = out["raw_e_energy"] / denominator if denominator > 0 else None
        out["centered_identity_error"] = denominator - (out["centered_y_energy"]
            + out["centered_e_energy"] + 2 * out["centered_y_e_cross"])
        return out

    def state(self):
        return dict(dimension=self.dimension, n=self.n, weight=self.weight, weight2=self.weight2,
                    **{f: getattr(self, f).tolist() for f in self.fields})

    @classmethod
    def from_state(cls, state):
        require(set(state) == {"dimension", "n", "weight", "weight2", *cls.fields}, "Unknown moment state fields")
        result = cls(state["dimension"])
        result.n, result.weight, result.weight2 = state["n"], state["weight"], state["weight2"]
        for field in cls.fields:
            setattr(result, field, np.asarray(state[field], np.float64))
        result._validate()
        return result


def image_dispositions(*, retained, input_present, target, zero_code, binding: AccountBinding):
    """Keep mask/missing/zero-code flags separate; no missing row is a zero code.

    Present finite zero targets remain valid SAE targets under the producer's
    epsilon normalization. Their inclusion or separate direction-only exclusion
    is an explicit immutable account policy, never inferred from zero code values.
    Nonfinite present targets fail even when masked; classify corruption first.
    """
    target = np.asarray(target)
    retained, present, zero_code = map(np.asarray, (retained, input_present, zero_code))
    require(target.ndim == 2 and retained.dtype == present.dtype == zero_code.dtype == np.bool_
            and retained.shape == present.shape == zero_code.shape == (len(target),), "Disposition geometry mismatch")
    require(np.isfinite(target[present]).all(), "Present target contains nonfinite values")
    nonzero = np.any(target != 0, axis=1)
    excluded_zero = (retained & present & ~nonzero) if binding.zero_target_policy == "exclude_zero_for_direction_only" else np.zeros(len(target), bool)
    eligible = retained & present & ~excluded_zero
    counts = dict(total_slots=len(target), masked=int((~retained).sum()), missing_input=int((~present).sum()),
                  retained_missing=int((retained & ~present).sum()),
                  retained_zero_target=int((retained & present & ~nonzero).sum()),
                  excluded_zero_target=int(excluded_zero.sum()),
                  eligible=int(eligible.sum()), eligible_zero_code=int((eligible & zero_code).sum()))
    return eligible, counts


class KeyedAccount:
    """Fixed-schema group vector moments, scalar image ledger and monotone resume.

    One complete image per call (normally 64 region rows or one scene row).
    External weighting assigns each capture its registered mass before calls;
    the kernel never silently renormalizes after masking. Token-weighted and
    capture-weighted accounts require distinct weight-policy bindings.
    Image scalars are returned for streaming durable output, not retained here.
    """
    def __init__(self, binding: AccountBinding, decoder_digest: str, dimension: int,
                 key_names, *, max_groups=10000, start_ordinal=0, max_rows=4096):
        require(isinstance(start_ordinal, int) and start_ordinal >= 0, "Invalid stream ordinal")
        require(isinstance(max_groups, int) and max_groups > 0 and isinstance(max_rows, int)
                and max_rows > 0, "Invalid account budget")
        names = tuple(key_names)
        require(len(set(names)) == len(names) and all(isinstance(k, str) and k for k in names), "Invalid group schema")
        require(isinstance(decoder_digest, str) and len(decoder_digest) == 64, "Missing decoder content binding")
        self.binding, self.decoder_digest, self.key_names = binding, decoder_digest, names
        self.max_groups, self.max_rows, self.next_ordinal = max_groups, max_rows, start_ordinal
        self.start_ordinal = start_ordinal
        self.total = WeightedMoments(dimension)
        self.groups, self.dispositions = {}, {}

    def add_image(self, ordinal, image_uid, x, y, weights, eligible, counts, keys: Mapping, *, binding, decoder_digest):
        require(binding == self.binding and decoder_digest == self.decoder_digest, "Changed account input/decoder binding")
        require(isinstance(ordinal, int) and ordinal == self.next_ordinal, "Duplicate, skipped or reordered image ordinal")
        require(isinstance(image_uid, str) and image_uid, "Missing canonical image identity")
        require(set(keys) == set(self.key_names) and all(isinstance(v, str) and v for v in keys.values()),
                "Group keys must exactly match frozen schema; unknowns require explicit keys")
        x, y, weights, eligible = map(np.asarray, (x, y, weights, eligible))
        require(x.ndim == 2 and x.shape == y.shape and x.shape[1] == self.total.dimension
                and len(x) <= self.max_rows and weights.shape == eligible.shape == (len(x),)
                and eligible.dtype == np.bool_, "Image account geometry/budget mismatch")
        require(np.isfinite(weights).all() and np.all(weights >= 0), "Invalid image weights")
        require(set(counts) == {"total_slots", "masked", "missing_input", "retained_missing", "retained_zero_target", "excluded_zero_target", "eligible", "eligible_zero_code"}
                and all(isinstance(v, int) and 0 <= v <= len(x) for v in counts.values())
                and counts["total_slots"] == len(x) and counts["eligible"] == int(eligible.sum())
                and counts["eligible_zero_code"] <= counts["eligible"]
                and counts["total_slots"] == counts["masked"] + counts["retained_missing"]
                    + counts["excluded_zero_target"] + counts["eligible"]
                and counts["retained_missing"] <= counts["missing_input"]
                and counts["missing_input"] - counts["retained_missing"] <= counts["masked"],
                "Disposition ledger differs from image")
        require(counts["excluded_zero_target"] == (counts["retained_zero_target"]
                if self.binding.zero_target_policy == "exclude_zero_for_direction_only" else 0),
                "Zero-target exclusions disagree with frozen scope policy")
        if self.binding.zero_target_policy == "include_present_zero":
            require(counts["retained_zero_target"] <= counts["eligible"], "Included zero target absent from eligible count")
        new_keys = {(k, keys[k]) for k in self.key_names}
        require(len(self.groups.keys() | new_keys) <= self.max_groups, "Fixed-key moment budget exhausted; spill/partition before continuing")
        moment = WeightedMoments.from_rows(x[eligible], y[eligible], weights[eligible], max_rows=self.max_rows)
        # Compute replacements first so a rejected input never partly updates totals.
        total = self.total.copy().merge(moment)
        updates = {k: self.groups[k].copy().merge(moment) if k in self.groups
                   else moment.copy() for k in new_keys}
        self.total = total; self.groups.update(updates)
        for name, count in counts.items():
            self.dispositions[name] = self.dispositions.get(name, 0) + count
        self.next_ordinal += 1
        return dict(ordinal=ordinal, image_uid=image_uid, keys=dict(keys), counts=dict(counts),
                    **moment.scalars(), binding=self.binding.digest, decoder_digest=self.decoder_digest)

    def state(self):
        return dict(version=1, binding=vars(self.binding), decoder_digest=self.decoder_digest,
                    key_names=list(self.key_names), max_groups=self.max_groups, max_rows=self.max_rows,
                    start_ordinal=self.start_ordinal, next_ordinal=self.next_ordinal,
                    total=self.total.state(), dispositions=dict(self.dispositions),
                    groups=[dict(name=k[0], value=k[1], moments=v.state()) for k, v in sorted(self.groups.items())])

    def save(self, path):
        """Atomic single authoritative checkpoint; image ledger transaction is caller-owned."""
        path = Path(path)
        payload = self.state()
        text = canonical(dict(payload=payload, sha256=fingerprint(payload))) + "\n"
        temporary = path.with_name(path.name + ".tmp")
        with temporary.open("x", encoding="utf-8") as handle:
            handle.write(text); handle.flush(); os.fsync(handle.fileno())
        os.replace(temporary, path)
        directory = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)

    @classmethod
    def load(cls, path, *, binding, decoder_digest):
        envelope = json.loads(Path(path).read_text())
        require(set(envelope) == {"payload", "sha256"} and fingerprint(envelope["payload"]) == envelope["sha256"],
                "Checkpoint content differs from its checksum")
        state = envelope["payload"]
        require(set(state) == {"version", "binding", "decoder_digest", "key_names", "max_groups", "max_rows",
                               "start_ordinal", "next_ordinal", "total", "dispositions", "groups"},
                "Unknown account checkpoint fields")
        require(state["version"] == 1 and state["binding"] == vars(binding)
                and state["decoder_digest"] == decoder_digest, "Changed resume contract")
        account = cls(binding, decoder_digest, state["total"]["dimension"], state["key_names"],
                      max_groups=state["max_groups"], max_rows=state["max_rows"], start_ordinal=state["start_ordinal"])
        require(isinstance(state["next_ordinal"], int) and state["next_ordinal"] >= state["start_ordinal"], "Invalid saved cursor")
        account.next_ordinal = state["next_ordinal"]
        account.total = WeightedMoments.from_state(state["total"])
        for item in state["groups"]:
            key = (item["name"], item["value"])
            require(key[0] in account.key_names and isinstance(key[1], str) and key[1] and key not in account.groups,
                    "Invalid saved group identity")
            moment = WeightedMoments.from_state(item["moments"])
            require(moment.dimension == account.total.dimension, "Saved group space differs")
            account.groups[key] = moment
        require(len(account.groups) <= account.max_groups, "Saved group budget exceeded")
        require(all(isinstance(v, int) and v >= 0 for v in state["dispositions"].values()), "Invalid saved disposition count")
        account.dispositions = state["dispositions"]
        return account
