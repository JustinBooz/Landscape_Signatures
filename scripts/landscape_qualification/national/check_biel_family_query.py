"""Independent two-parent Biel family query and service-join fixture check.

Reads only the retained two-parent moment files, local summaries and pair
receipt. Production query functions are invoked solely as objects under test.
"""
from __future__ import annotations

import argparse
from collections import OrderedDict
import hashlib
import json
import math
from pathlib import Path
import threading

import numpy as np
import pandas as pd

from biel_family_query import invariant_distances, scalar_contexts
from serve_biel_family_map import Atlas
import serve_biel_family_map as service


FILES = ("moments_0.npz", "moments_1.npz", "local.json", "pair.json")


def close(a, b, tol=2e-10):
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    assert np.array_equal(np.isnan(a), np.isnan(b))
    finite = np.isfinite(a)
    error = float(np.max(np.abs(a[finite] - b[finite]))) if finite.any() else 0.
    assert error <= tol, error
    return error


def manual_terms(q, x, block):
    if block in ("content", "vertical1", "vertical2"):
        ell = {"content": 0, "vertical1": 1, "vertical2": 2}[block]
        a, b = q[:, ell, 0], x[:, ell, 0]
        own = float(sum(abs(v)**2 for v in b))
        ref = float(sum(abs(v)**2 for v in a))
        cross = float(2*sum((b[i].conjugate()*a[i]).real for i in range(len(a))))
    else:
        def inner(m):
            return sum(x[c, ell, m].conjugate()*q[c, ell, m]
                       for c in range(len(q)) for ell in range(3))
        c1, c2 = inner(1), inner(2)
        def own_frequency(arr, m):
            return float(sum(abs(arr[c, ell, m])**2 for c in range(len(arr)) for ell in range(3)))
        b1, b2 = own_frequency(x, 1), own_frequency(x, 2)
        a1, a2 = own_frequency(q, 1), own_frequency(q, 2)
        if block == "K2":
            own, ref, cross = b1*b1+b2*b2, a1*a1+a2*a2, 2*(abs(c1)**2+abs(c2)**2)
        else:
            own, ref, cross = b1*b1*b2, a1*a1*a2, 2*(c1*c1*c2.conjugate()).real
    distance = max(0., own+ref-cross)
    unit = max(0., min(4., 2-cross/math.sqrt(own*ref))) if own > 0 and ref > 0 else math.nan
    return dict(distance=distance, self=own, reference_self=ref, twice_cross=cross, unit_distance=unit)


def manual_context(field, target, contributor, euclid, network, targets, radii):
    out = {}
    for name, distance in (("network", network), ("euclidean", euclid)):
        means = np.full((targets, len(radii)), np.nan)
        sds = means.copy()
        counts = np.zeros_like(means, dtype=np.int32)
        for t in range(targets):
            for j, radius in enumerate(radii):
                selected = [float(field[contributor[k]]) for k in range(len(target))
                            if target[k] == t and np.isfinite(distance[k])
                            and distance[k] <= radius and np.isfinite(field[contributor[k]])]
                counts[t,j] = len(selected)
                if selected:
                    means[t,j] = sum(selected)/len(selected)
                    sds[t,j] = math.sqrt(sum((v-means[t,j])**2 for v in selected)/len(selected))
        out[name+"_mean"], out[name+"_sd"], out[name+"_count"] = means, sds, counts
    return out


def run(root):
    root = Path(root)
    sizes = {name: (root/name).stat().st_size for name in FILES}
    assert sum(sizes.values()) < 20_000_000
    local = json.loads((root/"local.json").read_text())
    pair = json.loads((root/"pair.json").read_text())
    output = {"input_bytes": sizes, "blocks": {}, "synthetic": {}, "service_joins": {}}
    banks = {}
    for family in ("dense", "sparse"):
        arrays = []
        for parent in range(2):
            with np.load(root/f"moments_{parent}.npz", allow_pickle=False) as z:
                arrays.append(z[family].copy())
        banks[family] = np.stack(arrays)
        for block in ("content", "vertical1", "vertical2", "K2", "K3"):
            for reference in range(2):
                got = invariant_distances(banks[family], reference, block, batch_size=1, return_terms=True)
                expected = [manual_terms(banks[family][reference], banks[family][i], block) for i in range(2)]
                errors = {key: close(got[key], [e[key] for e in expected]) for key in expected[0]}
                assert abs(got["distance"][reference]) < 2e-10
                output["blocks"][f"{family}:{block}:{reference}"] = errors
        # The fixture's content receipt sums the three elevation orders;
        # the consumer deliberately exposes them as separate blocks.
        aggregate = sum(invariant_distances(banks[family], 0, block, batch_size=1)[1]
                        for block in ("content", "vertical1", "vertical2"))
        assert abs(aggregate-pair[f"{family}_content_sq"]) < 2e-10
        for block, pair_key in (("K2", f"{family}_configuration_k2_k3_sq"),
                                ("K3", f"{family}_configuration_k2_k3_sq")):
            actual = invariant_distances(banks[family], 0, block, batch_size=1)[1]
            receipt = pair[pair_key] if block == "content" else pair[pair_key][0 if block == "K2" else 1]
            assert abs(actual-receipt) < 2e-10
    # A small sparse relation table tests missing values, repeated
    # contributors, boundary inclusion and population (not sample) SD.
    field = np.array([1., 3., np.nan, 0., 10.])
    target = np.array([0,0,0,0,1,1,1,2])
    contributor = np.array([0,1,2,3,1,3,4,2])
    euclid = np.array([0.,5.,4.,10.,2.,8.,12.,1.])
    network = np.array([0.,10.,5.,math.nan,2.,8.,math.inf,1.])
    radii = [5.,10.]
    got = scalar_contexts(field,target,contributor,euclid,network,3,radii)
    manual = manual_context(field,target,contributor,euclid,network,3,radii)
    output["synthetic"]["context_max_errors"] = {k: close(got[k], manual[k], 1e-12) for k in manual}
    assert got["network_count"].tolist() == [[1,2],[1,2],[0,0]]
    # A zero-magnitude descriptor has a valid raw distance but no unit scale.
    zero = np.zeros_like(banks["dense"][0])
    absent = np.full_like(zero, np.nan)
    altered = np.stack([banks["dense"][0], zero, absent])
    for block in ("content", "K2", "K3"):
        terms = invariant_distances(altered,0,block,return_terms=True)
        assert np.isfinite(terms["distance"][1]) and np.isnan(terms["unit_distance"][1])
        assert np.isnan(terms["distance"][2]) and np.isnan(terms["unit_distance"][2])
    output["synthetic"]["zero_and_nan_norms"] = "pass"
    # Construct an in-memory Atlas using fixture identities. This checks
    # parent-to-target indexing and relation-to-contributor joins through
    # the actual service consumer without opening the full cohort.
    atlas = Atlas.__new__(Atlas)
    atlas.index = {p:i for i,p in enumerate(pair["parents"])}
    atlas.banks = banks
    atlas.local = local
    atlas.obs = pd.DataFrame(dict(parent_key=pair["parents"], x=[0.,10.], y=[0.,0.], campaign_key=["A","B"]))
    atlas.targets = atlas.obs.iloc[[1,0]].reset_index(drop=True)
    atlas.ti = np.array([1,0])
    atlas.rt = np.array([0,0,1,1,1])
    atlas.rc = np.array([1,0,0,1,0])
    atlas.re = np.array([0.,7.,0.,7.,math.nan])
    atlas.rn = np.array([0.,9.,0.,math.nan,1.])
    atlas.cache, atlas.lock = OrderedDict(), threading.Lock()
    from serve_biel_family_map import RADII
    for family in ("dense", "sparse"):
        for block in ("content", "K2", "K3"):
            for normalization in ("raw", "unit"):
                result = atlas.query(pair["parents"][0],family,block,normalization)
                terms = [manual_terms(banks[family][0], banks[family][i], block) for i in range(2)]
                value_key = "distance" if normalization == "raw" else "unit_distance"
                field = np.array([t[value_key] for t in terms])
                close(result["local"], field[atlas.ti])
                for key in terms[0]:
                    close(result["terms"][key], np.array([t[key] for t in terms])[atlas.ti])
                context = manual_context(field,atlas.rt,atlas.rc,atlas.re,atlas.rn,2,RADII)
                for key in context: close(result["context"][key], context[key])
                output["service_joins"][f"{family}:{block}:{normalization}"] = "pass"
    for block, count_key, numerator in (("touch_yes","touch_counts",("1",)),
                                        ("depth_ordered","depth_counts",("0","1")),
                                        ("occlusion_directed","occlusion_counts",("0","1"))):
        values, support = atlas.relationship(block)
        for i, record in enumerate(local):
            counts = {str(k): sum(face["relations"][count_key][str(k)] for face in record["face_local"])
                      for k in record["face_local"][0]["relations"][count_key]}
            known = sum(v for k,v in counts.items() if k != "-1")
            assert support["known_pairs"][i] == known and support["unknown_pairs"][i] == counts["-1"]
            assert abs(values[i]-sum(counts[k] for k in numerator)/known) < 1e-12
        output["service_joins"][f"relationship:{block}"] = "pass"
    output["status"] = "pass"
    return output


def run_full(root):
    root = Path(root)
    atlas = Atlas(root)
    full = root/"family_map/full"
    fixture = root/"family_map/fixture"
    manifest = atlas.manifest
    parents = atlas.parents
    source_obs = pd.read_parquet(root/"additive_map/run_2bb722c4d9739fc3/observations.parquet")
    source_rel = pd.read_parquet(root/"additive_map/run_2bb722c4d9739fc3/relations.parquet",
                                 columns=["target_parent","contributor_parent","euclidean_original_m","network_projection_m"])
    assert manifest["status"] == "complete" and manifest["parent_count"] == 2600
    assert len(parents) == len(source_obs) == len(atlas.local) == 2600
    assert parents.parent_index.tolist() == list(range(2600))
    assert parents.parent_key.is_unique and source_obs.parent_key.is_unique
    assert set(parents.parent_key) == set(source_obs.parent_key)
    assert atlas.obs.parent_key.tolist() == parents.parent_key.tolist()
    assert len(atlas.targets) == int(source_obs.core.sum()) == 1212
    assert set(atlas.targets.parent_key) == set(source_obs.loc[source_obs.core,"parent_key"])
    assert "test" not in set(source_obs.original_split.str.lower())
    assert atlas.index == {key:i for i,key in enumerate(parents.parent_key)}
    assert np.array_equal(atlas.ti, [atlas.index[x] for x in atlas.targets.parent_key])
    assert np.array_equal(atlas.rt, source_rel.target_parent.map({x:i for i,x in enumerate(atlas.targets.parent_key)}).to_numpy(np.int64))
    assert np.array_equal(atlas.rc, source_rel.contributor_parent.map(atlas.index).to_numpy(np.int64))
    close(atlas.re, source_rel.euclidean_original_m.to_numpy(), 0.)
    close(atlas.rn, source_rel.network_projection_m.to_numpy(), 0.)
    output = dict(status="running", population=dict(parents=2600,targets=1212,relations=len(source_rel),
                    split_counts={str(k):int(v) for k,v in source_obs.original_split.value_counts().items()},
                    attachment_counts={str(k):int(v) for k,v in source_obs.attachment_status.value_counts().items()}),
                  row_checks={}, queries={})
    support_bank = np.load(full/"support_moments.npy",mmap_mode="r")
    selected = [0,1,17,101,600,2599]
    raw_records = {}
    with (full/"local.jsonl").open() as stream:
        for line_number,line in enumerate(stream):
            if line_number in selected:
                raw_records[line_number] = json.loads(line)
    assert set(raw_records) == set(selected)
    for i in selected:
        record = raw_records[i]
        assert record["parent_index"] == i and record["parent_key"] == parents.parent_key.iloc[i]
        rows = [atlas.banks["dense"][i],atlas.banks["sparse"][i],atlas.banks["attention"][i],support_bank[i]]
        digest = hashlib.sha256(b"".join(np.ascontiguousarray(v).tobytes() for v in rows)).hexdigest()
        assert digest == record["row_sha256"]
        assert record["attention_equal_face_mean"] and record["attention_support_panorama_sum"]
        face_totals = {"pairs_total":0,"pairs_present":0}
        for face in record["face_local"]:
            relation = face["relations"]
            face_totals["pairs_total"] += relation["pairs_total"]
            face_totals["pairs_present"] += relation["pairs_present"]
            for key in ("depth_counts","occlusion_counts","touch_counts"):
                assert sum(relation[key].values()) == relation["pairs_present"]
        output["row_checks"][str(i)] = dict(parent_key=record["parent_key"],sha256=digest,
                                             pairs=face_totals)
    for i in (0,1):
        with np.load(fixture/f"moments_{i}.npz",allow_pickle=False) as z:
            # Reuse the fixture's registered coefficient tolerance: the full
            # and fixture BLAS accumulation orders differ at ~7e-18.
            assert maximum_difference(atlas.banks["dense"][i],z["dense"]) < 2e-12
            assert maximum_difference(atlas.banks["sparse"][i],z["sparse"]) == 0.
    # Atlas.local keeps only the service-facing support and relation subset.
    # Full local.jsonl retains per-face coefficients for every parent; this
    # checker compares the first two against the separate fixture records.
    fixture_local = json.loads((fixture/"local.json").read_text())
    for i in (0,1):
        for li,layer in enumerate((6,12,18,24)):
            faces = [np.asarray(f["layers"][li]["cls_part_distributed_moments_real"])+
                     1j*np.asarray(f["layers"][li]["cls_part_distributed_moments_imag"])
                     for f in fixture_local[i]["face_local"]]
            assert maximum_difference(atlas.banks["attention"][i,li],np.mean(faces,axis=0)) < 2e-12
        support_faces = [np.asarray(f["attention_support_moments_real"])+
                         1j*np.asarray(f["attention_support_moments_imag"])
                         for f in fixture_local[i]["face_local"]]
        assert maximum_difference(support_bank[i],np.sum(support_faces,axis=0)) < 2e-12
    output["fixture_first_two"] = "exact dense/sparse coefficients; attention equal-face mean and support sum within 2e-12"
    target_rows = [0,1,17,101,600,1211]
    target_indices = [int(atlas.ti[t]) for t in target_rows]
    sampled_radii = [5,100,800]
    captures = []
    original_context = service.scalar_contexts
    def capture_context(values,*args,**kwargs):
        captures.append(np.asarray(values,dtype=np.float64).copy())
        return original_context(values,*args,**kwargs)
    service.scalar_contexts = capture_context
    try:
        query_plan = [("dense","content",12),("sparse","content",12),
                      ("dense","K2",12),("attention","K2",12),
                      ("relationship","touch_yes",12)]
        reference = parents.parent_key.iloc[0]
        for family,block,layer in query_plan:
            result = atlas.query(reference,family,block,"raw",layer)
            field = captures[-1]
            assert len(field) == 2600
            qresult = dict(reference=reference,selected_targets={},context_checks={})
            for t,obs_i in zip(target_rows,target_indices):
                assert (math.isnan(result["local"][t]) and math.isnan(field[obs_i])) or abs(result["local"][t]-field[obs_i]) < 2e-10
                if family == "relationship":
                    record = atlas.local[obs_i]
                    known=unknown=absent=indeterminate=yes=0
                    for face in record["face_local"]:
                        rel = face["relations"]
                        c=rel["touch_counts"]
                        known += c["0"]+c["1"]
                        unknown += c["-1"]
                        absent += rel["pairs_total"]-rel["pairs_present"]
                        yes += c["1"]
                    expected = yes/known if known else math.nan
                    assert abs(result["local"][t]-expected) < 1e-12 if known else math.isnan(result["local"][t])
                    for key,value in (("known_pairs",known),("unknown_pairs",unknown),
                                      ("absent_pairs",absent),("indeterminate_pairs",indeterminate)):
                        assert result["terms"][key][t] == value
                    qresult["selected_targets"][str(t)] = {"value":expected,"known":known,"unknown":unknown,"absent":absent}
                else:
                    bank = atlas.banks[family]
                    if family == "attention": bank=bank[:,1]
                    expected = manual_terms(np.asarray(bank[0]),np.asarray(bank[obs_i]),block)
                    assert abs(result["local"][t]-expected["distance"]) < 2e-10
                    for key in expected:
                        assert abs(result["terms"][key][t]-expected[key]) < 2e-10
                    qresult["selected_targets"][str(t)] = {"value":expected["distance"],"self":expected["self"],"reference_self":expected["reference_self"]}
            for t in target_rows:
                target_mask=atlas.rt == t
                for radius in sampled_radii:
                    for name,distance in (("network",atlas.rn),("euclidean",atlas.re)):
                        ix=np.flatnonzero(target_mask & np.isfinite(distance) & (distance <= radius))
                        vals=[float(field[atlas.rc[k]]) for k in ix if np.isfinite(field[atlas.rc[k]])]
                        n=len(vals)
                        mean=sum(vals)/n if n else math.nan
                        sd=math.sqrt(sum((v-mean)**2 for v in vals)/n) if n else math.nan
                        ri=service.RADII.index(radius)
                        assert result["context"][name+"_count"][t][ri] == n
                        assert (math.isnan(mean) and result["context"][name+"_mean"][t][ri] is None) or abs(result["context"][name+"_mean"][t][ri]-mean) <= 2e-10*max(1,abs(mean))
                        assert (math.isnan(sd) and result["context"][name+"_sd"][t][ri] is None) or abs(result["context"][name+"_sd"][t][ri]-sd) <= 2e-10*max(1,abs(sd))
                        qresult["context_checks"][f"{t}:{radius}:{name}"]={"count":n,"mean":None if math.isnan(mean) else mean,"population_sd":None if math.isnan(sd) else sd}
            output["queries"][family+":"+block] = qresult
    finally:
        service.scalar_contexts = original_context
    # Check the expanded relationship support terms for all three enums on
    # selected rows; a local rate is never treated as a reference distance.
    output["relationship_terms"] = {}
    for block,key,indeterminate_key in (("touch_yes","touch_counts",None),
                                        ("depth_ordered","depth_counts","2"),
                                        ("occlusion_directed","occlusion_counts","3")):
        values,terms=atlas.relationship(block)
        for i in selected:
            record=atlas.local[i]
            present=sum(f["relations"]["pairs_present"] for f in record["face_local"])
            total=sum(f["relations"]["pairs_total"] for f in record["face_local"])
            unknown=sum(f["relations"][key]["-1"] for f in record["face_local"])
            indet=sum(f["relations"][key][indeterminate_key] for f in record["face_local"]) if indeterminate_key else 0
            assert terms["known_pairs"][i] == present-unknown
            assert terms["unknown_pairs"][i] == unknown
            assert terms["absent_pairs"][i] == total-present
            assert terms["indeterminate_pairs"][i] == indet
            output["relationship_terms"][f"{block}:{i}"] = dict(known=present-unknown,unknown=unknown,absent=total-present,indeterminate=indet)
    output["status"] = "pass"
    return output


def maximum_difference(a,b):
    return float(np.max(np.abs(np.asarray(a)-np.asarray(b))))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("fixture", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--full", action="store_true", help="Run selected full-cohort consumer checks")
    args = parser.parse_args()
    result = run_full(args.fixture) if args.full else run(args.fixture)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result,indent=2,sort_keys=True)+"\n")
    print(json.dumps({"status":result["status"], "queries":len(result["queries"])} if args.full else
                     {"status":result["status"], "blocks":len(result["blocks"]), "service_joins":len(result["service_joins"])},sort_keys=True))
