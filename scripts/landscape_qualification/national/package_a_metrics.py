"""Finite Package A full-axis, weighted empirical-distance analysis.

The preparation manifest and frozen protocol are prerequisites to invoking this
module on observed scores. This file performs no reads at import time.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import resource
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from scipy.stats import spearmanr

SEED = 20261231
RADII = (100, 250, 500, 1000)
RADIUS_INDEX = {v: i for i, v in enumerate(RADII)}
MAX_ANCHORS = 1024
MAX_PAIRS = 70000
DIM = 2112
ENERGY_ROUNDOFF = {"clamps":0,"max_abs_negative":0.0}


def _hash(*parts: object) -> int:
    payload = ":".join(map(str, (SEED, *parts))).encode()
    return int.from_bytes(hashlib.blake2b(payload, digest_size=8).digest(), "big")


def pair_key(a: int, b: int) -> tuple[int, int]:
    return (min(int(a), int(b)), max(int(a), int(b)))


def provider_family(source: int) -> str:
    return {0: "Google", 1: "Mapillary", 2: "Mapillary", 3: "Apple"}[int(source)]


def _clean_distribution(ids: np.ndarray, weights: np.ndarray, scores: np.ndarray,
                        id_to_row: dict[int, int]) -> tuple[np.ndarray, np.ndarray]:
    ids = np.asarray(ids, dtype=np.int64)
    weights = np.asarray(weights, dtype=np.float64)
    if not np.isfinite(weights).all() or np.any(weights < 0):
        raise ValueError("invalid distribution weights")
    if np.any((ids < 0) & (weights != 0)):
        raise ValueError("padded donor has nonzero weight")
    mask = (ids >= 0) & (weights > 0)
    if not mask.any():
        return np.empty((0, DIM), np.float64), np.empty(0, np.float64)
    ids, weights = ids[mask], weights[mask]
    total = float(weights.sum())
    if not np.isclose(total, 1.0, rtol=0, atol=1e-9):
        raise ValueError(f"distribution weights sum to {total}, expected 1")
    try:
        idx = np.fromiter((id_to_row[int(v)] for v in ids), np.int64, count=len(ids))
    except KeyError as e:
        raise ValueError(f"donor score absent for ID {e}") from e
    return np.asarray(scores[idx], dtype=np.float64), weights / total


def weighted_mean(x: np.ndarray, w: np.ndarray) -> np.ndarray:
    if len(x) == 0:
        return np.full(DIM, np.nan)
    return np.einsum("i,ij->j", w, x, optimize=True)


def weighted_spread(x: np.ndarray, w: np.ndarray) -> float:
    mu = weighted_mean(x, w)
    return float(np.sqrt(np.einsum("i,ij,ij->", w, x-mu, x-mu, optimize=True)))


def _distance_matrix(x: np.ndarray, y: np.ndarray, device: str) -> np.ndarray:
    if device == "cpu":
        return cdist(x, y, metric="euclidean")
    import torch
    if device != "gpu1" or not torch.cuda.is_available() or torch.cuda.device_count() < 2:
        raise ValueError("GPU 1 unavailable; select --device cpu")
    with torch.no_grad(), torch.cuda.device(1):
        tx = torch.as_tensor(x, dtype=torch.float64, device="cuda:1")
        ty = torch.as_tensor(y, dtype=torch.float64, device="cuda:1")
        # cdist uses Euclidean norms; all source values were promoted from float32.
        return torch.cdist(tx, ty, p=2).cpu().numpy()


def weighted_energy(x: np.ndarray, wx: np.ndarray, y: np.ndarray, wy: np.ndarray,
                    *, device: str = "cpu", self_x: float | None = None,
                    self_y: float | None = None) -> float:
    """2 E||X-Y|| - E||X-X'|| - E||Y-Y'||, diagonals included."""
    if len(x) == 0 or len(y) == 0:
        return math.nan
    x, y = np.asarray(x, np.float64), np.asarray(y, np.float64)
    wx, wy = np.asarray(wx, np.float64), np.asarray(wy, np.float64)
    if x.ndim != 2 or y.ndim != 2 or x.shape[1] != y.shape[1]:
        raise ValueError("incompatible full-dimensional vectors")
    if len(wx) != len(x) or len(wy) != len(y):
        raise ValueError("incompatible weights")
    if not np.isclose(wx.sum(), 1, atol=1e-9) or not np.isclose(wy.sum(), 1, atol=1e-9):
        raise ValueError("unnormalized weights")
    cross = float(wx @ _distance_matrix(x, y, device) @ wy)
    ax = float(wx @ _distance_matrix(x, x, device) @ wx) if self_x is None else self_x
    ay = float(wy @ _distance_matrix(y, y, device) @ wy) if self_y is None else self_y
    out = 2*cross - ax - ay
    tol = 1e-10 * max(1.0, 2*cross, ax, ay)
    if out < -tol:
        raise ArithmeticError(f"materially negative energy distance {out}, tolerance {tol}")
    if out < 0:
        ENERGY_ROUNDOFF["clamps"] += 1
        ENERGY_ROUNDOFF["max_abs_negative"] = max(ENERGY_ROUNDOFF["max_abs_negative"],-out)
    return max(0.0, out)


class Contexts:
    def __init__(self, bank_ids: np.ndarray, bank: np.ndarray, draws: dict, device: str):
        self.bank_ids = np.asarray(bank_ids, np.int64)
        self.bank = bank
        if bank.dtype != np.float32 or bank.ndim != 2 or bank.shape[1] != DIM:
            raise ValueError("bank must be exact float32 [U,2112]")
        if len(bank_ids) != len(bank) or np.any(self.bank_ids[1:] <= self.bank_ids[:-1]):
            raise ValueError("bank IDs must be sorted and unique")
        self.rows = {int(v): i for i, v in enumerate(self.bank_ids)}
        self.draws = draws
        self.anchor_ids = np.asarray(draws["anchor_id"], np.int64)
        self.anchor_rows = {int(v): i for i, v in enumerate(self.anchor_ids)}
        if not np.array_equal(np.asarray(draws["radii_m"]), RADII):
            raise ValueError("unexpected radii")
        self.device = device
        self.cache = {}
        self.self_cache = {}
        self.local_cache = {}
        self.mean_cache = {}

    def local(self, anchor_id: int) -> np.ndarray:
        anchor_id = int(anchor_id)
        if anchor_id not in self.local_cache:
            self.local_cache[anchor_id] = np.asarray(self.bank[self.rows[anchor_id]], np.float64)
        return self.local_cache[anchor_id]

    def get(self, anchor_id: int, kind: str = "group_equal", radius: int = 500,
            prefix: int | None = None) -> tuple[np.ndarray, np.ndarray]:
        key = (int(anchor_id), kind, radius, prefix)
        if key in self.cache:
            return self.cache[key]
        row = self.anchor_rows[int(anchor_id)]
        if kind in ("strict_500", "half_a", "half_b"):
            ids = self.draws[f"{kind}_id"][row]
            weights = self.draws[f"{kind}_weight"][row]
        else:
            col = RADIUS_INDEX[radius]
            ids = self.draws[f"{kind}_id"][row, col]
            weights = self.draws[f"{kind}_weight"][row, col]
        if prefix is not None:
            ids, weights = ids[:prefix], weights[:prefix]
            if np.any(weights > 0):
                weights = weights / weights.sum()
        value = _clean_distribution(ids, weights, self.bank, self.rows)
        self.cache[key] = value
        return value

    def mean(self, anchor_id: int, radius: int = 500) -> np.ndarray:
        key=(int(anchor_id),radius)
        if key not in self.mean_cache:
            x, w = self.get(anchor_id, radius=radius)
            self.mean_cache[key] = weighted_mean(x, w)
        return self.mean_cache[key]

    def self_term(self, anchor_id: int, kind: str = "group_equal", radius: int = 500,
                  prefix: int | None = None) -> float:
        key = (int(anchor_id), kind, radius, prefix)
        if key not in self.self_cache:
            x, w = self.get(anchor_id, kind, radius, prefix)
            self.self_cache[key] = float(w @ _distance_matrix(x, x, self.device) @ w) if len(x) else math.nan
        return self.self_cache[key]

    def energy(self, a: int, b: int, kind: str = "group_equal", radius: int = 500,
               prefix: int | None = None) -> float:
        x, wx = self.get(a, kind, radius, prefix)
        y, wy = self.get(b, kind, radius, prefix)
        if not len(x) or not len(y):
            return math.nan
        return weighted_energy(x, wx, y, wy, device=self.device,
                               self_x=self.self_term(a, kind, radius, prefix),
                               self_y=self.self_term(b, kind, radius, prefix))


def eligible_pair(a: pd.Series, b: pd.Series) -> bool:
    if int(a.group_id) == int(b.group_id):
        return False
    return math.hypot(float(a.capture_e-b.capture_e), float(a.capture_n-b.capture_n)) >= 100000.0


def _random_pairs(anchor_df: pd.DataFrame, split: str) -> tuple[set[tuple[int,int]], dict[int,int]]:
    subset = anchor_df.loc[anchor_df[f"{split}_anchor"] & anchor_df.support_500]
    rows = list(subset.itertuples(index=False))
    pairs = set()
    eligible_counts = {}
    for a in rows:
        partners = [b for b in rows if a.capture_id != b.capture_id and
                    a.group_id != b.group_id and
                    math.hypot(a.capture_e-b.capture_e, a.capture_n-b.capture_n) >= 100000]
        eligible_counts[int(a.capture_id)] = len(partners)
        partners.sort(key=lambda b: (_hash("random", split, a.capture_id, b.capture_id), b.capture_id))
        pairs.update(pair_key(a.capture_id, b.capture_id) for b in partners[:32])
    return pairs, eligible_counts


def _add_arm(arms: dict[tuple[int,int], set[str]], pair: tuple[int,int], arm: str):
    arms[pair].add(arm)


def _retrieval_pairs(anchor_df: pd.DataFrame, contexts: Contexts,
                     eval_base_ids: list[int], candidate_ids: list[int]) -> dict[tuple[int,int], set[str]]:
    arms = defaultdict(set)
    by_id = anchor_df.set_index("capture_id")
    cand = by_id.loc[candidate_ids]
    local = np.stack([contexts.local(v) for v in candidate_ids])
    mean = np.stack([contexts.mean(v) for v in candidate_ids])
    for anchor_id in eval_base_ids:
        a = by_id.loc[anchor_id]
        mask = (cand.group_id.to_numpy() != a.group_id) & (
            np.hypot(cand.capture_e.to_numpy()-a.capture_e,
                     cand.capture_n.to_numpy()-a.capture_n) >= 100000)
        mask &= np.asarray(candidate_ids) != anchor_id
        valid = np.flatnonzero(mask)
        if len(valid) == 0:
            continue
        for name, arr, query in (("local_top16", local, contexts.local(anchor_id)),
                                 ("mean_top16", mean, contexts.mean(anchor_id))):
            # Stream one query row. A dense N-by-N similarity matrix is never made.
            dist = np.linalg.norm(arr[valid] - query[None,:], axis=1)
            order = np.lexsort((np.asarray(candidate_ids)[valid], dist))[:16]
            for pos in valid[order]:
                _add_arm(arms, pair_key(anchor_id, candidate_ids[pos]), name)
    return arms


def _classification(local: float, context: float, q: dict) -> str:
    l = "lower" if local <= q["local_q25"] else ("upper" if local >= q["local_q75"] else "middle")
    c = "lower" if context <= q["context_q25"] else ("upper" if context >= q["context_q75"] else "middle")
    return f"{l}_local_{c}_context"


def _q(values: np.ndarray) -> tuple[float,float]:
    return tuple(float(v) for v in np.quantile(values, [.25, .75]))


def _jsonable(v):
    if isinstance(v, (np.integer,)): return int(v)
    if isinstance(v, (np.floating,)): return float(v)
    if isinstance(v, (np.bool_,)): return bool(v)
    if isinstance(v, dict): return {str(k): _jsonable(x) for k,x in v.items()}
    if isinstance(v, (list, tuple)): return [_jsonable(x) for x in v]
    return v


def _file_sha256(path: Path) -> str:
    h=hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda:f.read(1024*1024),b""):
            h.update(chunk)
    return h.hexdigest()


def _proc_io() -> dict:
    path=Path("/proc/self/io")
    if not path.exists(): return {}
    out={}
    for line in path.read_text().splitlines():
        k,_,v=line.partition(":")
        if k in ("read_bytes","write_bytes","rchar","wchar"): out[k]=int(v.strip())
    return out


def _completed(output: Path, selection_sha: str, protocol_sha: str, score_sha: str) -> bool:
    path=output/"completion.json"
    if not path.is_file(): return False
    try:
        receipt=json.loads(path.read_text())
        if receipt.get("status")!="complete" or receipt.get("selection_sha256")!=selection_sha or receipt.get("protocol_sha256")!=protocol_sha or receipt.get("score_receipt_sha256")!=score_sha or receipt.get("script_sha256")!=_file_sha256(Path(__file__)):
            return False
        return all((output/name).stat().st_size==rec["bytes"] and _file_sha256(output/name)==rec["sha256"] for name,rec in receipt["files"].items())
    except (KeyError,ValueError,OSError,json.JSONDecodeError):
        return False


def _verify_frozen_inputs(preparation: Path, freeze_path: Path) -> tuple[dict,dict,dict]:
    freeze=json.loads(freeze_path.read_text())
    if freeze.get("status") != "frozen_before_new_score_reads":
        raise ValueError("protocol is not frozen")
    protocol=Path(freeze["protocol_path"])
    if _file_sha256(protocol) != freeze["protocol_sha256"]:
        raise ValueError("frozen protocol text changed")
    selection=json.loads((preparation/"selection.json").read_text())
    prep=json.loads((preparation/"receipt.json").read_text())
    score=json.loads((preparation/"score_receipt.json").read_text())
    if score.get("status") != "complete" or score.get("schema") != "package_a_score_bank/1":
        raise ValueError("score gather incomplete")
    for key, expected in (("protocol_sha256",freeze["protocol_sha256"]),
                          ("selection_sha256",_file_sha256(preparation/"selection.json")),
                          ("anchor_ids_sha256",selection["anchor_ids_sha256"])):
        if score.get(key) != expected: raise ValueError(f"score binding mismatch: {key}")
    if prep.get("selection_sha256") != score["selection_sha256"]:
        raise ValueError("preparation selection binding mismatch")
    if score.get("axes") != DIM or score.get("dtype") != "float32" or score.get("protected_test_reads") != 0:
        raise ValueError("score precision, dimensions, or protected partition mismatch")
    for name in ("anchors.parquet","draws.npz","support.parquet","legacy_pairs.parquet"):
        rec=prep["files"][name]
        path=preparation/name
        if path.stat().st_size != rec["bytes"] or _file_sha256(path) != rec["sha256"]:
            raise ValueError(f"preparation artifact changed: {name}")
    for name in ("bank.npy","bank_ids.npy"):
        rec=score["files"][name]
        if (preparation/name).stat().st_size != rec["bytes"]:
            raise ValueError(f"score artifact size changed: {name}")
    return selection,prep,score


def run(preparation: Path, output: Path, device: str = "cpu", protocol_freeze: Path | None = None) -> dict:
    t0 = time.monotonic()
    if protocol_freeze is None: raise ValueError("frozen protocol receipt required")
    selection, prep_receipt, score_receipt = _verify_frozen_inputs(preparation,protocol_freeze)
    output.mkdir(parents=True, exist_ok=True)
    freeze=json.loads(protocol_freeze.read_text())
    score_receipt_sha=_file_sha256(preparation/"score_receipt.json")
    if _completed(output,prep_receipt["selection_sha256"],freeze["protocol_sha256"],score_receipt_sha):
        return {"status":"already_complete","completion":str(output/"completion.json")}
    io_start=_proc_io()
    ENERGY_ROUNDOFF.update(clamps=0,max_abs_negative=0.0)
    anchors = pd.read_parquet(preparation / "anchors.parquet")
    legacy = pd.read_parquet(preparation / "legacy_pairs.parquet")
    support = pd.read_parquet(preparation / "support.parquet")
    with np.load(preparation / "draws.npz") as d:
        draws = {k: d[k] for k in d.files}
    if len(anchors) > MAX_ANCHORS or not anchors.capture_id.is_unique:
        raise ValueError("anchor limit or uniqueness violation")
    if hashlib.sha256(anchors.capture_id.to_numpy(np.int64).tobytes()).hexdigest()!=selection["anchor_ids_sha256"]:
        raise ValueError("frozen anchor IDs changed")
    label_bytes=np.column_stack((anchors.reference_anchor.to_numpy(),anchors.evaluation_anchor.to_numpy())).astype(np.uint8).tobytes()
    if hashlib.sha256(label_bytes).hexdigest()!=selection["base_labels_sha256"]:
        raise ValueError("frozen reference/evaluation labels changed")
    if (anchors.groupby("source_code")["reference_anchor"].sum()!=96).any() or (anchors.groupby("source_code")["evaluation_anchor"].sum()!=96).any():
        raise ValueError("base split source balance changed")
    if not np.array_equal(anchors.capture_id.to_numpy(np.int64), draws["anchor_id"]):
        raise ValueError("anchor/draw order mismatch")
    if not (anchors.reference_anchor & anchors.evaluation_anchor).sum() == 0:
        raise ValueError("reference/evaluation anchor overlap")
    if not anchors.loc[anchors.reference_anchor | anchors.evaluation_anchor, "base_anchor"].all():
        raise ValueError("reference/evaluation non-base anchor")
    bank = np.load(preparation / "bank.npy", mmap_mode="r")
    bank_ids = np.load(preparation / "bank_ids.npy", mmap_mode="r")
    ctx = Contexts(bank_ids, bank, draws, device)
    primary_ids = draws["group_equal_id"][:,2,:]
    primary_weights = draws["group_equal_weight"][:,2,:]
    anchors = anchors.copy()
    # -1/zero throughout denotes a failed original-donor/group gate. Sampling
    # with replacement may itself contain fewer than eight distinct IDs.
    anchors["support_500"] = ((primary_ids >= 0) & (primary_weights > 0)).any(axis=1)
    # Preparation must already enforce >=8 original donors and >=2 original groups.
    support500 = support.loc[support.radius_m == 500].set_index("anchor_id")
    if len(support500) != len(anchors) or not support500.index.is_unique:
        raise ValueError("invalid support500 table")
    support_col = next((c for c in ("group_equal_supported", "public_supported", "supported") if c in support500), None)
    if support_col:
        exact = support500.loc[anchors.capture_id, support_col].to_numpy(bool)
        if not np.array_equal(exact, anchors.support_500.to_numpy()):
            raise ValueError("support flags disagree with primary draws")
    if not np.array_equal(support500.loc[anchors.capture_id,"supported"].to_numpy(bool),anchors.support_500.to_numpy()):
        raise ValueError("original donor/group support gate mismatch")
    anchor_stats={}
    for a in anchors.loc[anchors.support_500,"capture_id"].astype(int):
        x,w=ctx.get(a)
        y,v=ctx.get(a,radius=100)
        own100=float(v @ cdist(ctx.local(a)[None,:],y)[0]) if len(y) else math.nan
        s=support500.loc[a]
        anchor_stats[a]=dict(spread_500=weighted_spread(x,w),own100=own100,
                             donor_count=int(s.donor_count),original_groups=int(s.original_groups),
                             ess=float(s.group_equal_ess),source_json=str(s.source_json),
                             year_json=str(s.year_json),season_json=str(s.season_json))
    ref_pairs, ref_eligible = _random_pairs(anchors, "reference")
    random_eval, eval_eligible = _random_pairs(anchors, "evaluation")
    if set(ref_eligible) & set(eval_eligible):
        raise ValueError("reference/evaluation anchor leakage")
    ref_endpoints = {v for p in ref_pairs for v in p}
    eval_ids = anchors.loc[(anchors.evaluation_anchor | ~anchors.base_anchor) & anchors.support_500 &
                           ~anchors.capture_id.isin(ref_endpoints), "capture_id"].astype(int).tolist()
    eval_base = anchors.loc[anchors.evaluation_anchor & anchors.support_500, "capture_id"].astype(int).tolist()
    arms = _retrieval_pairs(anchors, ctx, eval_base, eval_ids)
    for p in random_eval: _add_arm(arms, p, "random_eval")
    by_id = anchors.set_index("capture_id")
    for r in legacy.itertuples(index=False):
        a, b = int(r.query_id), int(r.reference_id)
        if a in eval_ids and b in eval_ids and eligible_pair(by_id.loc[a], by_id.loc[b]):
            _add_arm(arms, pair_key(a,b), "legacy")
    if ref_pairs & set(arms) or any(v in ref_endpoints for p in arms for v in p):
        raise ValueError("reference endpoints leaked into discovery/evaluation")
    if len(ref_pairs)+len(arms) >= MAX_PAIRS:
        raise ValueError("candidate pair cap reached")
    def measure(pair, split, pair_arms):
        a,b = pair
        ra,rb = by_id.loc[a],by_id.loc[b]
        if not eligible_pair(ra,rb): raise ValueError("ineligible pair")
        return dict(pair_id=f"{a}_{b}", anchor_a_id=a, anchor_b_id=b,
                    split=split, arms="|".join(sorted(pair_arms)),
                    local_distance=float(np.linalg.norm(ctx.local(a)-ctx.local(b))),
                    context_mean_l2_500=float(np.linalg.norm(ctx.mean(a)-ctx.mean(b))),
                    context_500=ctx.energy(a,b),
                    straight_distance_m=math.hypot(ra.capture_e-rb.capture_e,ra.capture_n-rb.capture_n),
                    source_a=int(ra.source_code), source_b=int(rb.source_code),
                    source_pair="_".join(map(str,sorted((int(ra.source_code),int(rb.source_code))))),
                    provider_family_pair="_".join(sorted((provider_family(ra.source_code),provider_family(rb.source_code)))),
                    same_provider_family=provider_family(ra.source_code)==provider_family(rb.source_code),
                    group_a=int(ra.group_id), group_b=int(rb.group_id),
                    year_a=int(ra.year),year_b=int(rb.year),season_a=int(ra.season),season_b=int(rb.season),
                    identity_stratum_a=int(ra.identity_stratum),identity_stratum_b=int(rb.identity_stratum),
                    coord_basis_a=int(ra.coord_basis),coord_basis_b=int(rb.coord_basis),
                    local_to_100_a=anchor_stats[a]["own100"],local_to_100_b=anchor_stats[b]["own100"],
                    spread_500_a=anchor_stats[a]["spread_500"],spread_500_b=anchor_stats[b]["spread_500"],
                    donor_count_500_a=anchor_stats[a]["donor_count"],donor_count_500_b=anchor_stats[b]["donor_count"],
                    donor_groups_500_a=anchor_stats[a]["original_groups"],donor_groups_500_b=anchor_stats[b]["original_groups"],
                    ess_500_a=anchor_stats[a]["ess"],ess_500_b=anchor_stats[b]["ess"],
                    context_source_json_a=anchor_stats[a]["source_json"],context_source_json_b=anchor_stats[b]["source_json"],
                    context_year_json_a=anchor_stats[a]["year_json"],context_year_json_b=anchor_stats[b]["year_json"],
                    context_season_json_a=anchor_stats[a]["season_json"],context_season_json_b=anchor_stats[b]["season_json"])
    rows = [measure(p,"reference",{"random_ref"}) for p in sorted(ref_pairs)]
    refs = pd.DataFrame(rows)
    if len(refs) < 4: raise ValueError("insufficient reference pairs")
    l25,l75 = _q(refs.local_distance.to_numpy())
    c25,c75 = _q(refs.context_500.to_numpy())
    q = dict(local_q25=l25,local_q75=l75,context_q25=c25,context_q75=c75)
    source_q={}
    for key,g in refs.groupby("source_pair"):
        if len(g)>=100:
            x1,x2=_q(g.local_distance.to_numpy()); y1,y2=_q(g.context_500.to_numpy())
            source_q[str(key)]=dict(n=len(g),local_q25=x1,local_q75=x2,context_q25=y1,context_q75=y2)
        else: source_q[str(key)]=dict(n=len(g),status="unsupported_n_lt_100")
    def primary_case(row, context_col="context_500"):
        sq=source_q.get(str(row.source_pair), {})
        value=getattr(row,context_col)
        if "local_q25" not in sq or not np.isfinite(value): return "unclassified" if "local_q25" not in sq else "unsupported"
        return _classification(row.local_distance,value,sq)
    for p in sorted(arms): rows.append(measure(p,"evaluation",arms[p]))
    pairs = pd.DataFrame(rows)
    pairs["case"] = [primary_case(r) for r in pairs.itertuples()]
    pairs["pooled_case"] = [_classification(r.local_distance,r.context_500,q) for r in pairs.itertuples()]
    # Same fixed pairs, including unsupported access contexts as nulls.
    eval_mask = pairs.split == "evaluation"
    for name,kind,prefix in (("repeat_500","group_equal_repeat",None),
                             ("uniform_500","capture_uniform",None),
                             ("strict_500","strict_500",None),
                             ("prefix64_500","group_equal",64)):
        pairs[name] = np.nan
        for idx in pairs.index[eval_mask]:
            r = pairs.loc[idx]
            pairs.at[idx,name] = ctx.energy(int(r.anchor_a_id),int(r.anchor_b_id),kind,prefix=prefix)
        pairs[name+"_case"] = [primary_case(r,name) for r in pairs.itertuples()]
    # The two halves split recorded donor groups; a self-floor is diagnostic only.
    floors = {}
    for a in anchors.capture_id.astype(int):
        x,wx = ctx.get(a,"half_a")
        y,wy = ctx.get(a,"half_b")
        floors[str(a)] = weighted_energy(x,wx,y,wy,device=device) if len(x) and len(y) else None
    pairs["half_floor_a"] = [floors[str(v)] for v in pairs.anchor_a_id]
    pairs["half_floor_b"] = [floors[str(v)] for v in pairs.anchor_b_id]
    cases = ("lower_local_lower_context","lower_local_upper_context",
             "upper_local_lower_context","upper_local_upper_context")
    examples = []
    for case in cases:
        sub = pairs.loc[eval_mask & (pairs.case == case)].copy()
        if sub.empty: continue
        sub["seed_order"] = [_hash("example",v) for v in sub.pair_id]
        seeded = sub.sort_values(["seed_order","pair_id"]).head(2)
        def margin(r):
            sq=source_q[r.source_pair]
            lm=(sq["local_q25"]-r.local_distance) if case.startswith("lower") else (r.local_distance-sq["local_q75"])
            cm=(sq["context_q25"]-r.context_500) if case.endswith("lower_context") else (r.context_500-sq["context_q75"])
            return min(lm,cm)
        sub["extremity"] = [margin(r) for r in sub.itertuples()]
        extremes = sub.sort_values(["extremity","pair_id"],ascending=[False,True]).head(2)
        selected = []
        for reason,frame in (("seeded",seeded),("extreme",extremes)):
            for r in frame.itertuples():
                if r.pair_id not in selected:
                    selected.append(r.pair_id)
                    examples.append((r.pair_id,reason))
    if len(examples)>16: raise ValueError("too many atlas examples")
    example_set = {p for p,_ in examples}
    # All four scale profiles for every selected pair. No case reassignment at other scales.
    for radius in (100,250,1000):
        col=f"context_{radius}"
        pairs[col]=np.nan
        for idx in pairs.index[pairs.pair_id.isin(example_set)]:
            r=pairs.loc[idx]
            pairs.at[idx,col]=ctx.energy(int(r.anchor_a_id),int(r.anchor_b_id),radius=radius)
    example_data=[]
    indexed=pairs.set_index("pair_id")
    for pid,reason in examples:
        r=indexed.loc[pid]
        sq=source_q[r.source_pair]
        example_data.append(dict(pair_id=pid,case=r.case,anchor_a_id=int(r.anchor_a_id),anchor_b_id=int(r.anchor_b_id),
                                 local_distance=float(r.local_distance),context_500=float(r.context_500),
                                 **{k:sq[k] for k in q},selection_reason=reason,source_pair=r.source_pair,
                                 provider_family_pair=r.provider_family_pair,
                                 context_by_radius={str(rad):(_jsonable(r[f"context_{rad}"]) if pd.notna(r[f"context_{rad}"]) else None) for rad in RADII},
                                 sensitivities={k:(float(r[k]) if pd.notna(r[k]) else None) for k in ("repeat_500","uniform_500","strict_500","prefix64_500")},
                                 split_floor={"a":floors[str(r.anchor_a_id)],"b":floors[str(r.anchor_b_id)]},
                                 within_context_split={"a":floors[str(r.anchor_a_id)],"b":floors[str(r.anchor_b_id)]}))
    descriptive = pairs.loc[eval_mask & pairs.arms.str.contains("random_eval")]
    participation=Counter(int(v) for row in pairs.loc[eval_mask,["anchor_a_id","anchor_b_id"]].itertuples(index=False) for v in row)
    counts={case:int((pairs.loc[eval_mask,"case"]==case).sum()) for case in cases}
    counts["intermediate"] = int((eval_mask & pairs.case.str.contains("middle")).sum())
    counts["unclassified"] = int((eval_mask & (pairs.case == "unclassified")).sum())
    counts["unsupported"] = int((eval_mask & (pairs.case == "unsupported")).sum())
    cell_participation={}
    for case in cases:
        sub=pairs.loc[eval_mask & (pairs.case==case)]
        ctr=Counter(int(v) for row in sub[["anchor_a_id","anchor_b_id"]].itertuples(index=False) for v in row)
        cell_participation[case]=dict(pair_count=len(sub),unique_anchors=len(ctr),
                                      anchor_share_of_evaluation=(len(ctr)/len(eval_ids) if eval_ids else None),
                                      max_single_anchor_pair_count=max(ctr.values(),default=0),
                                      max_single_anchor_pair_share=(max(ctr.values())/len(sub) if len(sub) else None))
    ess_values=np.asarray([anchor_stats[a]["ess"] for a in eval_ids if a in anchor_stats],np.float64)
    ess_cuts=np.quantile(ess_values,[1/3,2/3]) if len(ess_values) else [math.nan,math.nan]
    def ess_tier(value):
        return "low" if value<=ess_cuts[0] else ("middle" if value<=ess_cuts[1] else "high")
    pairs["ess_tercile_a"]=[ess_tier(v) if np.isfinite(v) else "unsupported" for v in pairs.ess_500_a]
    pairs["ess_tercile_b"]=[ess_tier(v) if np.isfinite(v) else "unsupported" for v in pairs.ess_500_b]
    pairs["ess_tercile_pair"]=["_".join(sorted((a,b))) for a,b in zip(pairs.ess_tercile_a,pairs.ess_tercile_b)]
    ess_cell_counts={str(k):int(v) for k,v in pairs.loc[eval_mask].groupby(["ess_tercile_pair","case"]).size().items()}
    def safe_spearman(a,b):
        good=np.isfinite(a)&np.isfinite(b)
        if good.sum()<3: return None
        value=float(spearmanr(np.asarray(a)[good],np.asarray(b)[good]).statistic)
        return value if np.isfinite(value) else None
    sensitivity_rank={}
    sensitivity_delta={}
    for name in ("repeat_500","uniform_500","strict_500","prefix64_500"):
        sub=pairs.loc[eval_mask & pairs[name].notna()]
        sensitivity_rank[name]=safe_spearman(sub.context_500.to_numpy(),sub[name].to_numpy())
        delta=(sub[name]-sub.context_500).to_numpy()
        sensitivity_delta[name]=dict(n=len(sub),median=float(np.median(delta)) if len(delta) else None,
                                     q25=float(np.quantile(delta,.25)) if len(delta) else None,
                                     q75=float(np.quantile(delta,.75)) if len(delta) else None)
    result=dict(protocol="Package A frozen 2026-12-31",seed=SEED,device=device,
                n_anchors=len(anchors),reference_anchor_n=int(anchors.reference_anchor.sum()),
                evaluation_anchor_n=int(anchors.evaluation_anchor.sum()),
                reference_pairs=len(ref_pairs),evaluation_pairs=int(eval_mask.sum()),
                random_evaluation_pairs=len(random_eval),legacy_pairs_included=int(pairs.arms.str.contains("legacy").sum()),
                thresholds_pooled=q,thresholds_source_pair=source_q,case_counts_evaluation=counts,
                case_anchor_participation=cell_participation,ess_tercile_cuts=[float(v) for v in ess_cuts],
                ess_tercile_case_counts=ess_cell_counts,unsupported_primary_pairs=counts["unsupported"],
                case_counts_random_evaluation={case:int((descriptive.case==case).sum()) for case in (*cases,"unclassified","unsupported")}
                    | {"intermediate":int(descriptive.case.str.contains("middle").sum())},
                discovery_arm_counts={arm:int(pairs.arms.str.contains(arm).sum()) for arm in ("local_top16","mean_top16","legacy")},
                same_provider_family_pairs=int(pairs.loc[eval_mask,"same_provider_family"].sum()),
                cross_provider_family_pairs=int(eval_mask.sum()-pairs.loc[eval_mask,"same_provider_family"].sum()),
                evaluation_source_pair_counts={str(k):int(v) for k,v in pairs.loc[eval_mask,"source_pair"].value_counts().items()},
                random_evaluation_source_pair_counts={str(k):int(v) for k,v in descriptive.source_pair.value_counts().items()},
                eligible_partner_counts={"reference":ref_eligible,"evaluation":eval_eligible},
                evaluation_anchor_participation={str(k):int(v) for k,v in participation.items()},
                max_individual_anchor_contribution=(max(participation.values())/int(eval_mask.sum()) if participation and eval_mask.sum() else None),
                spearman_eval_local_context=safe_spearman(pairs.loc[eval_mask,"local_distance"].to_numpy(),pairs.loc[eval_mask,"context_500"].to_numpy()),
                spearman_eval_mean_energy=safe_spearman(pairs.loc[eval_mask,"context_mean_l2_500"].to_numpy(),pairs.loc[eval_mask,"context_500"].to_numpy()),
                sensitivity_rank_spearman=sensitivity_rank,sensitivity_paired_delta=sensitivity_delta,
                sensitivity_case_stability={name:float((pairs.loc[eval_mask & pairs[name].notna(),name+"_case"]==pairs.loc[eval_mask & pairs[name].notna(),"case"]).mean()) if (eval_mask & pairs[name].notna()).any() else None for name in ("repeat_500","uniform_500","strict_500","prefix64_500")},
                unsupported_sensitivity_counts={name:int((eval_mask & pairs[name].isna()).sum()) for name in ("repeat_500","uniform_500","strict_500","prefix64_500")},
                half_split_floor_by_anchor=floors,
                local_calibration=dict(anchor_to_own_100m_donor_distance=[float(v["own100"]) for v in anchor_stats.values() if np.isfinite(v["own100"])],
                                       discovery_local_nearest_distances=pairs.loc[eval_mask & pairs.arms.str.contains("local_top16"),"local_distance"].astype(float).tolist()),
                energy_roundoff=dict(ENERGY_ROUNDOFF),elapsed_s=time.monotonic()-t0)
    temporary=output/"pairs.tmp.parquet"
    pairs.to_parquet(temporary,index=False)
    os.replace(temporary,output/"pairs.parquet")
    for name,payload in (("results.json",result),
                         ("atlas_examples.json",dict(examples=example_data,absent_cases=[c for c in cases if counts[c]==0]))):
        temporary=output/(name+".tmp")
        temporary.write_text(json.dumps(_jsonable(payload),indent=2,allow_nan=False)+"\n")
        os.replace(temporary,output/name)
    files={name:dict(bytes=(output/name).stat().st_size,sha256=_file_sha256(output/name))
           for name in ("pairs.parquet","results.json","atlas_examples.json")}
    io_end=_proc_io()
    receipt=dict(status="complete",schema="package_a_analysis/1",protocol_sha256=freeze["protocol_sha256"],
                 selection_sha256=prep_receipt["selection_sha256"],score_receipt_sha256=score_receipt_sha,
                 script_sha256=_file_sha256(Path(__file__)),device=device,seed=SEED,
                 reference_pairs=len(ref_pairs),evaluation_pairs=int(eval_mask.sum()),
                 elapsed_s=time.monotonic()-t0,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                 process_io_delta={k:io_end.get(k,0)-io_start.get(k,0) for k in io_end},files=files)
    temporary=output/"completion.json.tmp"
    temporary.write_text(json.dumps(receipt,indent=2)+"\n")
    os.replace(temporary,output/"completion.json")
    return result


def main() -> None:
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--preparation",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--device",choices=("cpu","gpu1"),default="cpu")
    p.add_argument("--protocol-freeze",type=Path,required=True)
    args=p.parse_args()
    if not args.protocol_freeze.is_file(): raise SystemExit("frozen protocol receipt required")
    result=run(args.preparation,args.output,args.device,args.protocol_freeze)
    print(json.dumps({k:result.get(k) for k in ("status","reference_pairs","evaluation_pairs","case_counts_evaluation","elapsed_s")},default=_jsonable))


if __name__ == "__main__": main()
