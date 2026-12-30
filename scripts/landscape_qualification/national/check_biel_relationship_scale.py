"""Independent, bounded numerical check of Biel pair-distance arithmetic.

Uses only the two retained fixture moment files and small synthetic arrays.
The production pair routine is the object under test; no full bank is read.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from biel_pair_distances import batchpairs


def manual(a, b, block):
    if block in ("content", "vertical1", "vertical2"):
        ell = {"content": 0, "vertical1": 1, "vertical2": 2}[block]
        x, y = a[:, ell, 0], b[:, ell, 0]
        left = float(sum(abs(z)**2 for z in x))
        right = float(sum(abs(z)**2 for z in y))
        cross = float(sum((x[i].conjugate()*y[i]).real for i in range(len(x))))
        distance = float(sum(abs(x[i]-y[i])**2 for i in range(len(x))))
    else:
        def norm(arr, m):
            return float(sum(abs(arr[c, ell, m])**2 for c in range(len(arr)) for ell in range(3)))
        def dot(m):
            return sum(a[c, ell, m].conjugate()*b[c, ell, m]
                       for c in range(len(a)) for ell in range(3))
        a1, a2 = norm(a, 1), norm(a, 2)
        b1, b2 = norm(b, 1), norm(b, 2)
        z1, z2 = dot(1), dot(2)
        if block == "K2":
            left, right, cross = a1*a1+a2*a2, b1*b1+b2*b2, abs(z1)**2+abs(z2)**2
        else:
            left, right, cross = a1*a1*a2, b1*b1*b2, float((z1*z1*z2.conjugate()).real)
        distance = max(0., left+right-2*cross)
    unit = 2-2*cross/math.sqrt(left*right) if left > 0 and right > 0 else math.nan
    if math.isfinite(unit): unit = max(0., min(4., unit))
    return dict(distance=distance, self_left=left, self_right=right,
                twice_cross=2*cross, unit_distance=unit)


def compare(got, expected, tolerance=2e-10):
    if math.isnan(expected):
        assert math.isnan(got)
        return 0.
    error = abs(got-expected)
    assert error <= tolerance*max(1.,abs(expected)), (got,expected,error)
    return error


def explicit_feature_check(a, b, block):
    x1, x2 = a[:,:,1].ravel(), a[:,:,2].ravel()
    y1, y2 = b[:,:,1].ravel(), b[:,:,2].ravel()
    if block == "K2":
        features_a = [np.outer(x1,x1.conjugate()),np.outer(x2,x2.conjugate())]
        features_b = [np.outer(y1,y1.conjugate()),np.outer(y2,y2.conjugate())]
    else:
        features_a = [np.einsum('i,j,k->ijk',x1,x1,x2.conjugate())]
        features_b = [np.einsum('i,j,k->ijk',y1,y1,y2.conjugate())]
    own = sum(float(np.vdot(f,f).real) for f in features_a)
    other = sum(float(np.vdot(f,f).real) for f in features_b)
    cross = sum(float(np.vdot(f,g).real) for f,g in zip(features_a,features_b))
    distance = sum(float(np.vdot(f-g,f-g).real) for f,g in zip(features_a,features_b))
    unit = 2-2*cross/math.sqrt(own*other) if own > 0 and other > 0 else math.nan
    return dict(distance=distance,self_left=own,self_right=other,
                twice_cross=2*cross,unit_distance=unit)


def run(root):
    root = Path(root)
    sizes = [(root/f"moments_{i}.npz").stat().st_size for i in (0,1)]
    assert sum(sizes) < 5_000_000
    banks = {}
    for family in ("dense","sparse"):
        rows = []
        for i in (0,1):
            with np.load(root/f"moments_{i}.npz",allow_pickle=False) as z:
                rows.append(z[family].copy())
        banks[family] = np.stack(rows)
    result = batchpairs(banks,[0,1],[1,0],max_batch=2)
    values = dict(zip(result["metric_names"],result["values"].T))
    report = dict(status="running",input_bytes=sum(sizes),fixture_max_error=0.,
                  fixture_pairs=2,fixture_metrics=len(values),attention={},synthetic={})
    for family,bank in banks.items():
        for left,right in ((0,1),(1,0)):
            row = 0 if left == 0 else 1
            for block in ("content","vertical1","vertical2","K2","K3"):
                expected = manual(bank[left],bank[right],block)
                for term,want in expected.items():
                    got = float(values[f"{family}.{block}.{term}"][row])
                    report["fixture_max_error"] = max(report["fixture_max_error"],compare(got,want))
    # Full explicit invariant tensor features on a genuinely tiny 2-channel
    # toy check both Hilbert geometry and unit normalization independently.
    a = np.zeros((2,3,3),np.complex128)
    b = np.zeros_like(a)
    a[:,:,1] = [[1+2j,-2,3j],[.5,-1j,2]]
    a[:,:,2] = [[2,-.5j,1],[1+1j,-2,3]]
    b[:,:,1] = [[-.5j,1,2],[1-1j,3j,-1]]
    b[:,:,2] = [[1j,-2,3],[.5,1,2j]]
    toy = batchpairs({"dense":np.stack((a,b))},[0],[1],max_batch=1)
    toy_values = dict(zip(toy["metric_names"],toy["values"][0]))
    for block in ("K2","K3"):
        feature = explicit_feature_check(a,b,block)
        report["synthetic"][block] = {term:compare(float(toy_values[f"dense.{block}.{term}"]),want)
                                       for term,want in feature.items()}
    # Every attention layer gets a distinct coefficient pattern, preventing a
    # swapped/reused layer from passing; heads are independent channels.
    attention = np.zeros((2,4,16,3,3),np.complex128)
    for layer in range(4):
        attention[0,layer,layer,0,0] = 1+layer
        attention[1,layer,layer,0,0] = 2+3*layer
        attention[0,layer,layer,1,1] = .25j*(layer+1)
        attention[1,layer,layer,1,1] = -.5j*(layer+1)
    att = batchpairs({"attention":attention},[0],[1],max_batch=1)
    att_values = dict(zip(att["metric_names"],att["values"][0]))
    for layer in range(4):
        for block in ("content","K2"):
            expected = manual(attention[0,layer],attention[1,layer],block)
            errors = {term:compare(float(att_values[f"attention.layer{layer}.{block}.{term}"]),want)
                      for term,want in expected.items()}
            report["attention"][f"layer{layer}:{block}"] = max(errors.values())
    # Unsupported rows stay NaN; zero descriptors retain raw distance but
    # correctly lack a unit-normalized distance.
    missing = np.full_like(a,np.nan)
    zero = np.zeros_like(a)
    edge = batchpairs({"dense":np.stack((a,zero,missing))},[0,0,1,0],[1,2,1,0],max_batch=4,
                      relationship_rates={"touch_yes":np.array([.2,.7,np.nan])})
    edge_values = dict(zip(edge["metric_names"],edge["values"].T))
    for block in ("content","K2","K3"):
        assert np.isfinite(edge_values[f"dense.{block}.distance"][0])
        assert np.isnan(edge_values[f"dense.{block}.unit_distance"][0])
        assert np.isnan(edge_values[f"dense.{block}.distance"][1])
        assert np.isnan(edge_values[f"dense.{block}.unit_distance"][2])
    assert compare(float(edge_values["relationship.touch_yes.absolute_difference"][0]),.5) < 1e-12
    assert np.isnan(edge_values["relationship.touch_yes.absolute_difference"][1])
    report["synthetic"]["missing_zero_relationship"] = "pass"
    report["status"] = "pass"
    return report


def run_selection(root):
    """Check frozen metadata constraints without opening any moment banks."""
    import pandas as pd
    root=Path(root)
    paths={name:root/name for name in ("selection.json","triplets.parquet","pairs.parquet","observations.parquet")}
    sizes={name:path.stat().st_size for name,path in paths.items()}
    assert sum(sizes.values()) < 30_000_000
    selection=json.loads(paths["selection.json"].read_text())
    assert selection["status"] == "frozen_before_new_pair_outcomes"
    for name in ("triplets","pairs","observations"):
        h=hashlib.sha256()
        with paths[name+".parquet"].open("rb") as f:
            for piece in iter(lambda:f.read(1<<20),b""):h.update(piece)
        assert h.hexdigest() == selection[name]["sha256"]
    receipts=[(selection["code"]["path"],selection["code"])] + [
        (path,v) for path,v in selection["sources"].items()
        if path.endswith("biel_relationship_scale_contract_20261230.md")]
    for path,receipt in receipts:
        p=Path(path)
        h=hashlib.sha256(p.read_bytes()).hexdigest()
        assert h==receipt["sha256"]
    obs=pd.read_parquet(paths["observations.parquet"])
    trip=pd.read_parquet(paths["triplets.parquet"])
    pairs=pd.read_parquet(paths["pairs.parquet"])
    assert len(obs)==2600 and obs.parent_key.is_unique and obs.parent_key.is_monotonic_increasing
    assert set(obs.provider)=={"google"} and "test" not in set(obs.original_split.str.lower())
    assert set(obs.campaign_key.dropna().astype(str)).isdisjoint({"unknown"})
    assert len(pairs)==len(pairs.drop_duplicates())==selection["unique_pairs"]
    assert pairs.sort_values(["target","contributor"]).reset_index(drop=True).equals(pairs.reset_index(drop=True))
    assert len(trip)==sum(row["triplets"] for row in selection["counts"])
    assert set(trip.radius)=={50,100,200,400,800}
    assert set(trip.kind).issubset({"near_far","near_near","far_far"})
    assert set(trip.stratum).issubset({"other_month","same_month"})
    ids=obs.parent_key.to_numpy()
    for side,pair_col in (("left","pair_left"),("right","pair_right")):
        assert np.array_equal(trip[side+"_parent"].to_numpy(),ids[trip[side].to_numpy()])
        assert np.array_equal(pairs.target.to_numpy()[trip[pair_col]],trip.target.to_numpy())
        assert np.array_equal(pairs.contributor.to_numpy()[trip[pair_col]],trip[side].to_numpy())
    assert np.array_equal(trip.target_parent.to_numpy(),ids[trip.target.to_numpy()])
    assert set(zip(pairs.target,pairs.contributor)) == (set(zip(trip.target,trip.left))|set(zip(trip.target,trip.right)))
    target=trip.target.to_numpy(np.int64); left=trip.left.to_numpy(np.int64); right=trip.right.to_numpy(np.int64)
    radius=trip.radius.to_numpy(np.float64)
    assert np.all((target>=0)&(left>=0)&(right>=0)&(target<len(obs))&(left<len(obs))&(right<len(obs)))
    assert np.all((target!=left)&(target!=right)&(left!=right))
    assert np.all(obs.attachment_status.to_numpy()[target]=="matched")
    assert np.all(obs.attachment_status.to_numpy()[left]=="matched")
    assert np.all(obs.attachment_status.to_numpy()[right]=="matched")
    for side,index in (("left",left),("right",right)):
        euclid=trip["euclidean_"+side].to_numpy(np.float64)
        network=trip["network_"+side].to_numpy(np.float64)
        offsets=trip["offsets_"+side].to_numpy(np.float64)
        coverage=trip["coverage_"+side].to_numpy(np.float64)
        assert np.all(np.isfinite(euclid)) and np.all(np.isfinite(network))
        assert np.all((euclid>=radius/2-1e-10)&(euclid<=radius+1e-10))
        assert np.max(np.abs(offsets-obs.offset_m.to_numpy()[target]-obs.offset_m.to_numpy()[index]))<1e-8
        assert np.max(np.abs(coverage-obs.coverage.to_numpy()[index]))<1e-12
        assert np.all((network+offsets<=radius+1e-10)|(network-offsets>2*radius))
        bearing=np.abs((obs.street_bearing_deg.to_numpy()[index]-obs.street_bearing_deg.to_numpy()[target]+45)%90-45)
        assert np.nanmax(np.abs(bearing-trip["bearing_difference_"+side].to_numpy()))<1e-9
    assert np.max(np.abs(trip.coverage_target.to_numpy()-obs.coverage.to_numpy()[target]))<1e-12
    assert np.all(np.abs(trip.euclidean_left-trip.euclidean_right).to_numpy()<=np.minimum(5.,.1*radius)+1e-10)
    assert np.all(np.abs(trip.coverage_left-trip.coverage_right).to_numpy()<=.05+1e-12)
    assert np.array_equal(trip.contributor_campaign.to_numpy(),obs.campaign_key.to_numpy()[left])
    assert np.array_equal(trip.contributor_campaign.to_numpy(),obs.campaign_key.to_numpy()[right])
    assert np.array_equal(trip.target_campaign.to_numpy(),obs.campaign_key.to_numpy()[target])
    assert np.array_equal((trip.contributor_campaign==trip.target_campaign).to_numpy(),(trip.stratum=="same_month").to_numpy())
    assert np.array_equal(trip.parallel_streets.to_numpy(),((trip.bearing_difference_left<=22.5)&(trip.bearing_difference_right<=22.5)).to_numpy())
    assert np.array_equal(trip.high_support.to_numpy(),((trip.coverage_target>=.9)&(trip.coverage_left>=.9)&(trip.coverage_right>=.9)).to_numpy())
    near_left=(trip.network_left+trip.offsets_left<=radius).to_numpy()
    near_right=(trip.network_right+trip.offsets_right<=radius).to_numpy()
    far_left=(trip.network_left-trip.offsets_left>2*radius).to_numpy()
    far_right=(trip.network_right-trip.offsets_right>2*radius).to_numpy()
    kind=trip.kind.to_numpy()
    assert np.all((kind!="near_far")|(near_left&far_right))
    assert np.all((kind!="near_near")|(near_left&near_right))
    assert np.all((kind!="far_far")|(far_left&far_right))
    for k in ("near_near","far_far"):
        take=trip.kind==k
        assert np.all(trip.left_parent[take].to_numpy()<trip.right_parent[take].to_numpy())
    groups=trip.groupby(["target","radius","stratum","kind"],sort=False)
    main_cells=set(zip(trip.loc[trip.kind=="near_far","target"],
                       trip.loc[trip.kind=="near_far","radius"],
                       trip.loc[trip.kind=="near_far","stratum"]))
    reference_cells=set(zip(trip.loc[trip.kind!="near_far","target"],
                            trip.loc[trip.kind!="near_far","radius"],
                            trip.loc[trip.kind!="near_far","stratum"]))
    assert reference_cells.issubset(main_cells)
    maxima={"near_far":4,"near_near":2,"far_far":2}
    for (_,_,_,k),g in groups:
        assert len(g)<=maxima[k]
        endpoints=list(g.left)+list(g.right)
        assert len(endpoints)==len(set(endpoints))
        mismatch=np.abs(g.euclidean_left.to_numpy()-g.euclidean_right.to_numpy())
        assert np.all(mismatch[:-1]<=mismatch[1:]+1e-10)
    actual=trip.groupby(["radius","stratum","kind"]).agg(triplets=("target","size"),targets=("target","nunique"))
    for row in selection["counts"]:
        got=actual.loc[(row["radius"],row["stratum"],row["kind"])]
        assert int(got.triplets)==row["triplets"] and int(got.targets)==row["targets"]
    return dict(status="pass",input_bytes=sizes,parents=len(obs),triplets=len(trip),unique_pairs=len(pairs),
                strata=trip.stratum.value_counts().to_dict(),kinds=trip.kind.value_counts().to_dict(),
                cell_count=len(groups),main_cells=len(main_cells),reference_cells=len(reference_cells),
                main_targets=int(trip.loc[trip.kind=="near_far","target"].nunique()),
                metadata_constraints_checked=True,global_greedy_optimality="code-reviewed; full candidate relation table outside this check",
                target_equal_aggregation="code-reviewed; actual outcomes checked separately")


def run_results(root):
    """Six selected bank-pair checks plus complete small-output aggregation."""
    import pandas as pd
    root=Path(root)
    base=root.parent/"family_map/full"
    receipt=json.loads((root/"score_receipt.json").read_text())
    names=receipt["metric_names"]
    values=np.load(root/"pair_values.npy",mmap_mode="r")
    trip=pd.read_parquet(root/"triplets.parquet")
    pairs=pd.read_parquet(root/"pairs.parquet")
    obs=pd.read_parquet(root/"observations.parquet")
    deltas=np.load(root/"triplet_deltas.npy",mmap_mode="r")
    summary=pd.read_parquet(root/"summary.parquet")
    targets=pd.read_parquet(root/"target_means.parquet")
    blocks=pd.read_parquet(root/"block_means.parquet")
    assert receipt["status"]=="complete" and receipt["pairs"]==len(pairs)==1099
    assert values.shape==(1099,93) and deltas.shape==(len(trip),93)
    assert len(names)==93 and len(set(names))==93
    observed_delta=values[trip.pair_right.to_numpy()]-values[trip.pair_left.to_numpy()]
    assert np.array_equal(np.isnan(observed_delta),np.isnan(deltas))
    finite=np.isfinite(observed_delta)
    delta_error=float(np.max(np.abs(observed_delta[finite]-deltas[finite]))) if finite.any() else 0.
    assert delta_error==0.
    report=dict(status="running",selected_pairs={},triplets=len(trip),delta_join_max_abs=delta_error,
                primary_summary_rows=0,target_mean_rows=0,block_mean_rows=0,
                aggregation_max_abs=0.,relationship_missing={})
    bank={n:np.load(base/f"{n}_moments.npy",mmap_mode="r") for n in ("dense","sparse","attention")}
    selected=np.linspace(0,len(pairs)-1,6,dtype=np.int64).tolist()
    selected_read_bytes=0
    for pair_index in selected:
        left,right=map(int,pairs.iloc[pair_index][["target","contributor"]])
        checks={}
        for family in ("dense","sparse"):
            a,b=np.asarray(bank[family][left]),np.asarray(bank[family][right])
            selected_read_bytes+=a.nbytes+b.nbytes
            for block in ("content","K2"):
                expected=manual(a,b,block)
                for term,want in expected.items():
                    col=names.index(f"{family}.{block}.{term}")
                    checks[f"{family}.{block}.{term}"]=compare(float(values[pair_index,col]),want)
        a,b=np.asarray(bank["attention"][left,1]),np.asarray(bank["attention"][right,1])
        selected_read_bytes+=a.nbytes+b.nbytes
        for block in ("content","K2"):
            expected=manual(a,b,block)
            for term,want in expected.items():
                col=names.index(f"attention.layer1.{block}.{term}")
                checks[f"attention.layer1.{block}.{term}"]=compare(float(values[pair_index,col]),want)
        for component in ("touch_yes","depth_ordered","occlusion_directed"):
            x,y=obs[component].iloc[left],obs[component].iloc[right]
            want=abs(x-y)
            col=names.index(f"relationship.{component}.absolute_difference")
            checks[f"relationship.{component}"]=compare(float(values[pair_index,col]),want)
        report["selected_pairs"][str(pair_index)]=dict(target=left,contributor=right,
                                                       max_abs_error=max(checks.values()))
    assert selected_read_bytes < 100_000_000
    report["selected_row_logical_bytes"]=selected_read_bytes
    for component in ("touch_yes","depth_ordered","occlusion_directed"):
        known=obs[component+"_known"].to_numpy()
        rates=obs[component].to_numpy()
        assert np.array_equal(known==0,np.isnan(rates))
        expected=np.abs(rates[pairs.target.to_numpy()]-rates[pairs.contributor.to_numpy()])
        got=values[:,names.index(f"relationship.{component}.absolute_difference")]
        assert np.array_equal(np.isnan(expected),np.isnan(got))
        finite=np.isfinite(expected)
        assert np.max(np.abs(expected[finite]-got[finite]))==0. if finite.any() else True
        report["relationship_missing"][component]=dict(zero_denominator_observations=int((known==0).sum()),
                                                       missing_pairs=int(np.isnan(got).sum()))
    primary=["dense.content.distance","sparse.content.distance","dense.K2.unit_distance",
             "sparse.K2.unit_distance","attention.layer1.content.distance",
             "attention.layer1.K2.unit_distance","relationship.touch_yes.absolute_difference",
             "relationship.depth_ordered.absolute_difference","relationship.occlusion_directed.absolute_difference"]
    assert set(primary).issubset(names)
    target_map={tuple(row[k] for k in ("radius","stratum","kind","target","sensitivity")):row
                for _,row in targets.iterrows()}
    summary_map={tuple(row[k] for k in ("radius","stratum","kind","sensitivity","metric")):row
                 for _,row in summary.loc[summary.metric.isin(primary)].iterrows()}
    block_map={tuple(row[k] for k in ("radius","stratum","kind","block_x","block_y","block_size")):row
               for _,row in blocks.iterrows()}
    report["primary_summary_rows"]=len(summary_map)
    # Build each sensitivity from triplet rows, average within target first,
    # then weight target means equally within the radius/stratum/kind cell.
    for sensitivity in ("all","high_support","parallel_streets","other_streets"):
        mask=(np.ones(len(trip),bool) if sensitivity=="all" else
              trip.high_support.to_numpy() if sensitivity=="high_support" else
              trip.parallel_streets.to_numpy() if sensitivity=="parallel_streets" else
              ~trip.parallel_streets.to_numpy())
        chosen=np.flatnonzero(mask)
        cell_target={}
        cell_trip={}
        for row_index in chosen:
            row=trip.iloc[row_index]
            cell=(int(row.radius),row.stratum,row.kind)
            key=cell+(int(row.target),)
            cell_target.setdefault(key,[]).append(row_index)
            cell_trip.setdefault(cell,[]).append(row_index)
        target_values={}
        for key,indices in cell_target.items():
            row=trip.iloc[indices[0]]
            target_values[key]=(float(row.x),float(row.y),{})
            saved=target_map[key+(sensitivity,)]
            for metric in primary:
                arr=deltas[indices,names.index(metric)]
                valid=arr[np.isfinite(arr)]
                value=float(valid.mean()) if len(valid) else math.nan
                target_values[key][2][metric]=value
                report["aggregation_max_abs"]=max(report["aggregation_max_abs"],compare(float(saved[metric]),value))
            report["target_mean_rows"]+=1
        for cell,indices in cell_trip.items():
            members=[(key,val) for key,val in target_values.items() if key[:3]==cell]
            for metric in primary:
                valid=[(key,val) for key,val in members if math.isfinite(val[2][metric])]
                data=np.array([val[2][metric] for key,val in valid],np.float64)
                triplet_valid=int(np.isfinite(deltas[indices,names.index(metric)]).sum())
                occupied=len({(int(math.floor(val[0]/500)),int(math.floor(val[1]/500))) for _,val in valid})
                saved=summary_map[cell+(sensitivity,metric)]
                assert saved.triplets==len(indices) and saved.finite_triplets==triplet_valid
                assert saved.targets==len(data) and saved.blocks_500==occupied
                assert bool(saved.supported)==(occupied>=2)
                expected=dict(mean=float(data.mean()) if len(data) else math.nan,
                              median=float(np.median(data)) if len(data) else math.nan,
                              positive_fraction=float(np.mean(data>0)) if len(data) else math.nan,
                              p10=float(np.quantile(data,.1)) if len(data) else math.nan,
                              p90=float(np.quantile(data,.9)) if len(data) else math.nan)
                for field,want in expected.items():
                    report["aggregation_max_abs"]=max(report["aggregation_max_abs"],compare(float(saved[field]),want))
        if sensitivity=="all":
            for block_size in (500,1000):
                grouped={}
                for key,(x,y,metrics) in target_values.items():
                    bkey=key[:3]+(int(math.floor(x/block_size)),int(math.floor(y/block_size)),block_size)
                    grouped.setdefault(bkey,[]).append(metrics)
                for bkey,rows in grouped.items():
                    saved=block_map[bkey]
                    for metric in primary:
                        finite=[row[metric] for row in rows if math.isfinite(row[metric])]
                        want=sum(finite)/len(finite) if finite else math.nan
                        report["aggregation_max_abs"]=max(report["aggregation_max_abs"],compare(float(saved[metric]),want))
                    report["block_mean_rows"]+=1
    assert report["primary_summary_rows"]==len(summary.loc[summary.metric.isin(primary)])
    assert report["target_mean_rows"]==len(targets) and report["block_mean_rows"]==len(blocks)
    report["status"]="pass"
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("fixture",type=Path)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--selection",action="store_true")
    parser.add_argument("--results",action="store_true")
    args=parser.parse_args()
    result=run_results(args.fixture) if args.results else run_selection(args.fixture) if args.selection else run(args.fixture)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(result,indent=2,sort_keys=True)+"\n")
    print(json.dumps({"status":result["status"],"selected_pairs":len(result["selected_pairs"])} if args.results else
                     {"status":result["status"],"triplets":result["triplets"]} if args.selection else
                     {"status":result["status"],"max_error":result["fixture_max_error"]},sort_keys=True))
