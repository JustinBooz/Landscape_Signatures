"""Finite descriptive additive walking context for retained Biel Google content X.

All context vectors are observation-weighted full-ball moments. X is referenced,
never replaced or normalized. Network distance is between edge projections;
Euclidean distance is between original camera coordinates. Neither is exposure.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import resource
import time

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from scipy.spatial import cKDTree

from pedestrian_network import (Access, Attachment, Mode, PedestrianNetwork,
                                Projection, blocked_nodes_from_geojson,
                                edges_from_geojson)

RADII = (5, 10, 25, 50, 100, 200, 400, 800, 1600, 3200)
ARM = "primary_public_10m"
CONFIG = {"schema": "biel_additive_context/1", "radii_m": RADII,
          "pool": "all attached complete-four-face Google parents including core and halo",
          "exclusion": "exact same parent or original coordinate only; protected test absent from source cohort",
          "network": "PUBLIC projection-to-projection along-edge distance without attachment offsets",
          "euclidean": "original EPSG:2056 camera-coordinate distance",
          "moment": "full-pool observation-weighted float64 mean and population SD; null if no support",
          "family": "four-face Google content only; schema leaves later family-specific blocks separate"}


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(4 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def bound(path: Path) -> dict:
    return {"path": str(path.resolve()), "bytes": path.stat().st_size, "sha256": sha(path)}


def month_index(campaign: str) -> int | None:
    try:
        d = campaign.split(":", 1)[1]
        return int(d[:4])*12 + int(d[5:7])
    except (IndexError, ValueError):
        return None


def moments(values: np.ndarray, distances: np.ndarray, radii=RADII):
    """Nested full-ball moments; no zero fill for unsupported radii."""
    values = np.asarray(values, dtype=np.float64)
    distances = np.asarray(distances, dtype=np.float64)
    if values.ndim != 2 or distances.shape != (len(values),):
        raise ValueError("moment inputs disagree")
    width = values.shape[1]
    means = np.full((len(radii), width), np.nan)
    sds = np.full_like(means, np.nan)
    counts = np.zeros(len(radii), np.int32)
    if not len(values):
        return means, sds, counts
    order = np.argsort(distances, kind="stable")
    v, d = values[order], distances[order]
    for j, r in enumerate(radii):
        n = int(np.searchsorted(d, r, side="right"))
        counts[j] = n
        if n:
            m = np.sum(v[:n], axis=0, dtype=np.float64) / n
            means[j] = m
            sds[j] = np.sqrt(np.maximum(np.sum((v[:n]-m)**2, axis=0, dtype=np.float64)/n, 0))
    return means, sds, counts


def attach(row: dict) -> Attachment:
    if row["status"] != "matched":
        return Attachment(row["site_id"], row["status"], None)
    return Attachment(row["site_id"], "matched", Projection(str(row["edge_id"]),
        float(row["projected_x"]), float(row["projected_y"]), float(row["measure_m"]),
        0.0, float(row["offset_m"]), Access(row["edge_access"])))


def write_table(path: Path, rows: list[dict]):
    if not rows:
        raise ValueError("empty output table")
    pq.write_table(pa.Table.from_pylist(rows), path, compression="zstd")


def run(base: Path, output_root: Path) -> Path:
    start = time.monotonic()
    experiment = base / "experiment/run_3a827a5542c4e077/receipt.json"
    er = json.loads(experiment.read_text())
    names = {"content": base/"content_values/content.npy", "content_index": base/"content_values/index.parquet",
             "content_receipt": base/"content_values/receipt.json", "candidates": base/"input_bridge/four_view_candidates.parquet",
             "quality_review": base/"content_bridge/review.json", "campaigns": base/"campaign_metadata/parents.parquet",
             "experiment_receipt": experiment}
    names["mapping_contract"] = Path(__file__).parents[3]/"v2/biel_additive_mapping_contract_20261230.md"
    for key in ("sites", "attachments", "edges", "nodes", "graph_manifest"):
        names[key] = Path(er["inputs"][key]["path"])
    inputs = {k: bound(v) for k,v in names.items()}
    for k in ("sites", "attachments", "edges", "nodes", "graph_manifest"):
        if inputs[k]["sha256"] != er["inputs"][k]["sha256"]:
            raise ValueError(f"prior graph input changed: {k}")
    codes = {n: sha(Path(__file__).with_name(n)) for n in ("biel_additive_context.py", "pedestrian_network.py")}
    binding = hashlib.sha256(json.dumps({"inputs": inputs, "codes": codes, "config": CONFIG}, sort_keys=True).encode()).hexdigest()
    dest = output_root/f"run_{binding[:16]}"
    if dest.exists():
        receipt = json.loads((dest/"receipt.json").read_text())
        if receipt.get("complete") and receipt.get("binding_sha256") == binding:
            return dest
        raise FileExistsError(dest)
    output_root.mkdir(parents=True, exist_ok=True)
    tmp = output_root/f".run_{binding[:16]}_{os.getpid()}.partial"
    tmp.mkdir()
    try:
        X = np.load(names["content"], mmap_mode="r")
        ix = pq.read_table(names["content_index"]).to_pylist()
        cand = [r for r in pq.read_table(names["candidates"]).to_pylist() if r["provider"] == "google"]
        campaigns = {r["source"]+":"+r["pano_id"]:r for r in pq.read_table(names["campaigns"]).to_pylist()}
        sites = {(float(r["x"]),float(r["y"])):r for r in pq.read_table(names["sites"], columns=["site_id","x","y","core"]).to_pylist()}
        ars = pq.read_table(names["attachments"], columns=["arm","site_id","status","edge_id","projected_x","projected_y","measure_m","offset_m","edge_access"]).to_pylist()
        attachments = {r["site_id"]:attach(r) for r in ars if r["arm"] == ARM}
        if X.shape != (2600,1024) or len(ix)!=2600 or len(cand)!=2600:
            raise ValueError("content/candidate population differs from expected 2600 x 1024")
        xindex = {r["parent_key"]:i for i,r in enumerate(ix)}
        if len(xindex)!=2600 or set(xindex)!={r["parent_key"] for r in cand}:
            raise ValueError("content index and candidates differ")
        if not all(r["eligible_content"] for r in ix) or not np.isfinite(X).all():
            raise ValueError("content missing or nonfinite")
        quality = json.loads(names["quality_review"].read_text())
        obs=[]
        for r in cand:
            p=campaigns[r["parent_key"]]
            s=sites[(float(r["x"]),float(r["y"]))]
            a=attachments[s["site_id"]]
            proj=a.projection
            obs.append({"parent_key":r["parent_key"],"provider":"google","source_row":xindex[r["parent_key"]],
                "x":r["x"],"y":r["y"],"region":r["region"],"core":r["region"]=="core",
                "site_id":s["site_id"],"campaign_key":p["campaign_key"],"original_split":p["original_split"],
                "attachment_status":a.status,"edge_id":proj.edge_id if proj else None,
                "measure_m":proj.measure_m if proj else None,"projected_x":proj.x if proj else None,
                "projected_y":proj.y if proj else None,"offset_m":proj.offset_m if proj else None,
                "historical_quality":"unknown_at_parent_identity", "content_family":"google_four_face_content"})
        obs.sort(key=lambda r:r["parent_key"])
        targets=[r for r in obs if r["core"]]
        contributors=[r for r in obs if r["attachment_status"]=="matched"]
        if len(targets)!=1212 or len(contributors)!=2374 or any(r["original_split"]=="test" for r in obs):
            raise ValueError("target/contributor population or protected-test boundary changed")
        graph = PedestrianNetwork(edges_from_geojson(names["edges"]), blocked_node_ids=blocked_nodes_from_geojson(names["nodes"]))
        by_site={r["site_id"] for r in contributors}
        graph_index=graph.index_attachments([attachments[s] for s in by_site], mode=Mode.PUBLIC)
        coords=np.array([(r["x"],r["y"]) for r in contributors],np.float64)
        tree=cKDTree(coords)
        csite={}
        for i,r in enumerate(contributors): csite.setdefault(r["site_id"],[]).append(i)
        cv=np.asarray(X[[r["source_row"] for r in contributors]],dtype=np.float64)
        shape=(len(targets),len(RADII),X.shape[1])
        arrays={k:np.full(shape,np.nan,np.float64) for k in ("network_mean","network_sd","euclidean_mean","euclidean_sd")}
        relations=[]; summaries=[]; nearest=[]
        byradius={str(r):Counter() for r in RADII}
        for ti,t in enumerate(targets):
            if ti%100==0: print(f"additive targets {ti}/{len(targets)} elapsed={time.monotonic()-start:.1f}s",flush=True)
            trow={"target_parent":t["parent_key"],"target_site":t["site_id"],"target_core":True,
                  "target_attachment_status":t["attachment_status"]}
            if t["attachment_status"]!="matched":
                for j,radius in enumerate(RADII):
                    summaries.append({**trow,"radius_m":radius,"network_count":0,"euclidean_count":0,
                        "network_supported":False,"euclidean_supported":False,"network_status":"target_unattached",
                        "fraction_euclidean_censored_or_unresolved":None})
                continue
            eids=set(tree.query_ball_point([t["x"],t["y"]],3220))
            nd=graph.neighborhood(attachments[t["site_id"]],graph_index,mode=Mode.PUBLIC,max_distance_m=3200)
            nids={i for s in nd if s in csite for i in csite[s]}
            union=sorted(eids|nids)
            pair=[]
            for ci in union:
                c=contributors[ci]
                if c["parent_key"]==t["parent_key"] or (c["x"]==t["x"] and c["y"]==t["y"]):
                    continue
                eu=math.hypot(c["x"]-t["x"],c["y"]-t["y"])
                net=nd.get(c["site_id"])
                if eu>3200 and net is None: continue
                mt,mc=month_index(t["campaign_key"]),month_index(c["campaign_key"])
                adjacent=mt is not None and mc is not None and abs(mt-mc)<=1
                pair.append((ci,eu,net,c["campaign_key"]==t["campaign_key"],adjacent))
                relations.append({"target_parent":t["parent_key"],"contributor_parent":c["parent_key"],
                    "target_site":t["site_id"],"contributor_site":c["site_id"],
                    "target_source_row":t["source_row"],"contributor_source_row":c["source_row"],
                    "euclidean_original_m":eu,"network_projection_m":net,
                    "network_status":"finite_within_3200" if net is not None else "censored_beyond_3200_or_unresolved",
                    "same_campaign":c["campaign_key"]==t["campaign_key"],"adjacent_month":adjacent,
                    "target_offset_m":t["offset_m"],"contributor_offset_m":c["offset_m"]})
            if pair:
                ids=np.array([p[0] for p in pair],np.int32)
                eu=np.array([p[1] for p in pair],np.float64)
                net=np.array([p[2] if p[2] is not None else math.inf for p in pair],np.float64)
                same=np.array([p[3] for p in pair],bool)
                adj=np.array([p[4] for p in pair],bool)
                v=cv[ids]
                em,es,ec=moments(v,eu);nm,ns,nc=moments(v,net)
                arrays["network_mean"][ti]=nm;arrays["network_sd"][ti]=ns
                arrays["euclidean_mean"][ti]=em;arrays["euclidean_sd"][ti]=es
                finite=net[np.isfinite(net)]
                if len(finite): nearest.append(float(finite.min()))
            else:
                eu=net=same=adj=np.array([])
                ec=nc=np.zeros(len(RADII),np.int32)
            for j,radius in enumerate(RADII):
                e=eu<=radius;n=net<=radius
                both=int(np.count_nonzero(e&n)); either=int(np.count_nonzero(e|n))
                nr=int(nc[j]);er=int(ec[j])
                byradius[str(radius)].update({"network_supported":nr>0,"euclidean_supported":er>0,
                    "network_observations":nr,"euclidean_observations":er,"both_observations":both,
                    "network_only_observations":int(np.count_nonzero(n&~e)),
                    "euclidean_only_observations":int(np.count_nonzero(e&~n))})
                summaries.append({**trow,"radius_m":radius,"network_count":nr,"euclidean_count":er,
                    "network_supported":nr>0,"euclidean_supported":er>0,"network_status":"finite_support" if nr else "censored_beyond_radius_or_unresolved",
                    "both_count":both,"union_count":either,"network_only_count":int(np.count_nonzero(n&~e)),
                    "euclidean_only_count":int(np.count_nonzero(e&~n)),
                    "network_same_campaign_share":float(same[n].mean()) if nr else None,
                    "euclidean_same_campaign_share":float(same[e].mean()) if er else None,
                    "network_adjacent_month_share":float(adj[n].mean()) if nr else None,
                    "euclidean_adjacent_month_share":float(adj[e].mean()) if er else None,
                    "network_mean_distance_m":float(net[n].mean()) if nr else None,
                    "euclidean_mean_distance_m":float(eu[e].mean()) if er else None,
                    "fraction_euclidean_censored_or_unresolved":float(np.count_nonzero(e&~np.isfinite(net))/er) if er else None,
                    "local_to_network_l2":float(np.linalg.norm(X[t["source_row"]]-arrays["network_mean"][ti,j])) if nr else None,
                    "network_to_euclidean_l2":float(np.linalg.norm(arrays["network_mean"][ti,j]-arrays["euclidean_mean"][ti,j])) if nr and er else None})
        write_table(tmp/"observations.parquet",obs)
        write_table(tmp/"relations.parquet",relations)
        write_table(tmp/"target_radius.parquet",summaries)
        for k,a in arrays.items(): np.save(tmp/f"{k}.npy",a)
        summary={"schema":CONFIG["schema"],"targets":len(targets),"contributors":len(contributors),
            "attached_targets":sum(t["attachment_status"]=="matched" for t in targets),
            "relation_rows":len(relations),"radii":{k:dict(v) for k,v in byradius.items()},
            "nearest_other_network_m": {"count":len(nearest),"median":float(np.median(nearest)) if nearest else None,
                                        "p90":float(np.percentile(nearest,90)) if nearest else None},
            "historical_quality_known_globally":quality["parents_all_four_known"],
            "historical_quality_identity_join":"unavailable in whitelisted files; individual rows unknown",
            "interpretation":"observed panorama sample context only; no utility, exposure, area-density, or movement claim"}
        (tmp/"summary.json").write_text(json.dumps(summary,indent=2,sort_keys=True))
        outputs={p.name:{"bytes":p.stat().st_size,"sha256":sha(p)} for p in tmp.iterdir() if p.is_file()}
        receipt={"schema":CONFIG["schema"],"complete":True,"binding_sha256":binding,"config":CONFIG,
            "inputs":inputs,"code_sha256":codes,"outputs":outputs,"elapsed_seconds":time.monotonic()-start,
            "max_rss_kib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            "source_X_reference":{"path":str(names["content"]),"index":str(names["content_index"]),
                                  "unchanged":True,"dtype":str(X.dtype),"shape":X.shape},
            "network_distance_limit_m":3200,"euclidean_query_limit_m":3220}
        (tmp/"receipt.json").write_text(json.dumps(receipt,indent=2,sort_keys=True))
        tmp.rename(dest)
        return dest
    except Exception:
        (tmp/"FAILED.json").write_text(json.dumps({"elapsed_seconds":time.monotonic()-start}))
        raise


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base",type=Path,required=True)
    p.add_argument("--output-root",type=Path,required=True)
    a=p.parse_args()
    print(run(a.base,a.output_root))
