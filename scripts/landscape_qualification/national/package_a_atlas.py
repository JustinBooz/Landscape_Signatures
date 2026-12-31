"""Finite, offline photographic atlas for registered spatial Package A.

Consumes the frozen examples and derived preparation only. The exact-photo
adapter is invoked only with --photos after the coordinator releases the run.
No score shards, national score arrays, web images, or alternate pictures enter.
"""
from __future__ import annotations

import argparse
import hashlib
import html
import json
import math
import os
from pathlib import Path
import sys
import time

import numpy as np
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
ONE_OFF = HERE.parents[1] / "one_off"
if str(ONE_OFF) not in sys.path:
    sys.path.insert(0, str(ONE_OFF))
try:
    from .national_network_graph import CompactNetwork
except ImportError:
    from national_network_graph import CompactNetwork

ROOT = Path("/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/national_network_conditioning_20261230")
PACKAGE = ROOT / "package_a_20261231"
MODEL = "9cccd25cb95570f75faa3edb8a9c27758342b907a4432e4f9a48af210dd1d475"
RADII = (100, 250, 500, 1000)
CASES = {
    "lower_local_lower_context": "Lower local · lower context",
    "lower_local_upper_context": "Lower local · upper context",
    "upper_local_lower_context": "Upper local · lower context",
    "upper_local_upper_context": "Upper local · upper context",
}
SOURCES = {0: "Google", 1: "Mapillary panorama", 2: "Mapillary panorama CH", 3: "Apple"}


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def atomic_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(value, f, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(path)


def atomic_text(path: Path, value: str) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        f.write(value)
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(path)


def plain(value):
    if isinstance(value, np.generic):
        return plain(value.item())
    if isinstance(value, np.ndarray):
        return [plain(x) for x in value.tolist()]
    if isinstance(value, dict):
        return {str(k): plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(x) for x in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def rows(path: Path) -> dict[int, dict]:
    table = pq.read_table(path)
    if "capture_id" not in table.column_names:
        raise ValueError(f"{path.name} lacks capture_id")
    data = table.to_pylist()
    result = {int(x["capture_id"]): x for x in data}
    if len(result) != len(data):
        raise ValueError(f"duplicate capture_id in {path.name}")
    return result


def support_rows(path: Path) -> dict[tuple[int, int], dict]:
    table = pq.read_table(path)
    data = table.to_pylist()
    result = {(int(x["anchor_id"]), int(x["radius_m"])): x for x in data}
    if len(result) != len(data):
        raise ValueError("duplicate anchor/radius support row")
    return result


def coverage_from_support(anchors: dict[int, dict], support: dict[tuple[int, int], dict]) -> dict:
    base = {cid for cid, row in anchors.items() if row.get("base_anchor")}
    counts = {str(radius): dict(all=sum(bool(support[(cid, radius)]["supported"]) for cid in anchors),
                                base=sum(bool(support[(cid, radius)]["supported"]) for cid in base))
              for radius in RADII}
    strict = dict(all=sum(bool(support[(cid, 500)]["strict_500_supported"]) for cid in anchors),
                  base=sum(bool(support[(cid, 500)]["strict_500_supported"]) for cid in base))
    return dict(frozen_anchors=len(anchors), base_anchors=len(base), public_supported=counts,
                strict_500_supported=strict,
                source="preparation/anchors.parquet and support.parquet; supported endpoint criteria are at least 8 donors in at least 2 recorded groups")


def display_support(raw: dict) -> dict:
    result = plain(raw)
    for key in ("source_json", "year_json", "season_json", "strict_500_source_json",
                "strict_500_year_json", "strict_500_season_json"):
        encoded = result.pop(key, None)
        if encoded is None or encoded == "":
            continue
        try:
            parsed = json.loads(encoded)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"invalid support composition: {key}") from exc
        if key.endswith("source_json") and isinstance(parsed, dict):
            def source_name(value):
                try:
                    return SOURCES.get(int(value), f"source {value}")
                except (TypeError, ValueError):
                    return str(value)
            parsed = {source_name(k): v for k, v in parsed.items()}
        result[key.removesuffix("_json")] = parsed
    return result


def route_slice(z, index: int, mode: str, radius: int) -> list[dict]:
    ptr = z[f"{mode}_ptr"]
    start, end = int(ptr[index]), int(ptr[index + 1])
    ids = z[f"{mode}_id"][start:end]
    d = z[f"{mode}_distance_m"][start:end]
    offsets = z[f"{mode}_offset_m"][start:end]
    return [dict(capture_id=int(cid), network_m=round(float(dist), 3), snap_offset_m=round(float(off), 3))
            for cid, dist, off in zip(ids, d, offsets) if float(dist) <= radius]


def selected_donor(draws, index: int) -> int | None:
    ids = np.asarray(draws["group_equal_id"][index, 2], np.int64)
    weights = np.asarray(draws["group_equal_weight"][index, 2], np.float64)
    keep = (ids >= 0) & (weights > 0)
    ids, weights = ids[keep], weights[keep]
    if not len(ids):
        return None
    # A separate seeded illustration draw; duplicates in the 128-draw empirical
    # approximation remain as mass. It cannot alter measured comparisons.
    seed = int.from_bytes(hashlib.sha256(f"20261231:atlas:{int(draws['anchor_id'][index])}".encode()).digest()[:8], "little")
    rng = np.random.default_rng(seed)
    weights = weights / weights.sum()
    return int(rng.choice(ids, p=weights))


def weighted_source_mix(draws, index: int, donors: dict[int, dict]) -> dict[str, float]:
    ids = np.asarray(draws["group_equal_id"][index, 2], np.int64)
    weights = np.asarray(draws["group_equal_weight"][index, 2], np.float64)
    mass: dict[str, float] = {}
    for cid, weight in zip(ids, weights):
        if cid < 0 or weight <= 0:
            continue
        if int(cid) not in donors:
            raise ValueError(f"weighted donor {cid} lacks metadata")
        source = SOURCES.get(int(donors[int(cid)]["source_code"]), "unknown")
        mass[source] = mass.get(source, 0.) + float(weight)
    total = sum(mass.values())
    return {key: round(value / total, 6) for key, value in sorted(mass.items())} if total else {}


def graph_lines(graph: CompactNetwork, anchor: dict) -> dict:
    edge = int(anchor["public_edge_index"])
    measure = float(anchor["public_measure_m"])
    reached = graph.neighbors(edge, measure, 1000., mode="public")
    ids = reached["edge_index"]
    e = graph.edges[ids]
    lines = [[round(float(x0), 2), round(float(y0), 2), round(float(x1), 2), round(float(y1), 2)]
             for x0, y0, x1, y1 in zip(e["x0"], e["y0"], e["x1"], e["y1"])]
    return dict(segments=lines, reached_segment_count=len(lines), traversal_status=reached["status"],
                map_rule="Full public-network segments reached by an outbound 1,000 m radius search; drawn full length, not an exact isochrone.")


def relative_photos(photo: dict) -> dict:
    copy = dict(photo)
    views = []
    for v in photo.get("views", []):
        v = dict(v)
        url = str(v["url"])
        if not url.startswith("/photos/") or not url.endswith(".jpg"):
            raise ValueError("photo adapter returned unexpected URL")
        v["url"] = "photos/images/" + url.split("/")[-1]
        views.append(v)
    copy["views"] = views
    return copy


def retrieve_photos(ids: list[int], directory: Path, cached_only: bool) -> dict[int, dict]:
    from national_review_photos import load_photos
    result = {}
    for at in range(0, len(ids), 6):
        for photo in load_photos(ids[at:at + 6], directory, cached_only=cached_only):
            result[int(photo["capture_id"])] = relative_photos(photo)
    return result


def validate_examples(data: dict, anchors: dict[int, dict]) -> list[dict]:
    examples = data.get("examples")
    if not isinstance(examples, list) or len(examples) > 16:
        raise ValueError("atlas_examples.json must have at most 16 selected examples")
    seen = set()
    counts = {c: 0 for c in CASES}
    for ex in examples:
        if ex.get("case") not in CASES:
            raise ValueError("example has an unknown extreme case")
        counts[ex["case"]] += 1
        if counts[ex["case"]] > 4:
            raise ValueError("more than four examples in one case")
        a, b = int(ex["anchor_a_id"]), int(ex["anchor_b_id"])
        if a == b or a not in anchors or b not in anchors:
            raise ValueError("example endpoint missing from frozen anchors")
        key = tuple(sorted((a, b)))
        if key in seen:
            raise ValueError("duplicate pair in atlas examples")
        seen.add(key)
        distance = math.hypot(float(anchors[a]["capture_e"]) - float(anchors[b]["capture_e"]),
                              float(anchors[a]["capture_n"]) - float(anchors[b]["capture_n"]))
        if distance < 100000. - 1e-6:
            raise ValueError("selected example is less than 100 km apart")
        if anchors[a]["group_id"] == anchors[b]["group_id"]:
            raise ValueError("selected example shares recorded group")
        ex["straight_line_km"] = round(distance / 1000., 3)
    return examples


def file_receipt(path: Path, *, hash_limit=128 << 20) -> dict:
    stat = path.stat()
    result = dict(path=str(path), bytes=stat.st_size, mtime_ns=stat.st_mtime_ns)
    if stat.st_size <= hash_limit:
        result["sha256"] = sha(path)
    else:
        result["sha256"] = None
        result["hash_note"] = "Size and modification time recorded; see producer's binding receipt for full source hash."
    return result


def build(preparation: Path, analysis: Path, output: Path, *, photos: bool, cached_only: bool) -> dict:
    start = time.monotonic()
    output.mkdir(parents=True, exist_ok=True)
    paths = {name: preparation / name for name in
             ("anchors.parquet", "donors.parquet", "support.parquet", "routes.npz", "draws.npz")}
    paths["atlas_examples.json"] = analysis / "atlas_examples.json"
    paths["results.json"] = analysis / "results.json"
    for name, path in paths.items():
        if not path.is_file():
            raise FileNotFoundError(f"required frozen Package A input missing: {name}")
    anchors = rows(paths["anchors.parquet"])
    donors = rows(paths["donors.parquet"])
    support = support_rows(paths["support.parquet"])
    examples_data = json.loads(paths["atlas_examples.json"].read_text())
    examples = validate_examples(examples_data, anchors)
    results = json.loads(paths["results.json"].read_text())
    with np.load(paths["routes.npz"], allow_pickle=False) as z:
        route_ids = z["anchor_id"].astype(np.int64)
        route_index = {int(x): i for i, x in enumerate(route_ids)}
        if len(route_index) != len(route_ids):
            raise ValueError("duplicate route anchor")
        with np.load(paths["draws.npz"], allow_pickle=False) as draws:
            draw_ids = draws["anchor_id"].astype(np.int64)
            draw_index = {int(x): i for i, x in enumerate(draw_ids)}
            if len(draw_index) != len(draw_ids) or not np.array_equal(route_ids, draw_ids):
                raise ValueError("route/draw anchor rosters differ")
            if tuple(int(x) for x in draws["radii_m"]) != RADII:
                raise ValueError("draw radii differ from registration")
            needed = sorted({int(ex[k]) for ex in examples for k in ("anchor_a_id", "anchor_b_id")})
            if any(cid not in route_index for cid in needed):
                raise ValueError("selected endpoint lacks route")
            graph = CompactNetwork(ROOT / "graph")
            endpoint = {}
            donor_photo_ids = set()
            for cid in needed:
                row = anchors[cid]
                ri = route_index[cid]
                di = draw_index[cid]
                donor_id = selected_donor(draws, di)
                sampled_ids = sorted({int(x) for x in draws["group_equal_id"][di, 2] if int(x) >= 0})
                if donor_id is not None:
                    if donor_id not in donors:
                        raise ValueError(f"selected donor {donor_id} absent from donor metadata")
                    donor_photo_ids.add(donor_id)
                near = route_slice(z, ri, "public", 1000)
                for item in near:
                    meta = donors.get(item["capture_id"])
                    if meta is None:
                        raise ValueError(f"routed donor {item['capture_id']} absent from metadata")
                    item.update(e=float(meta["capture_e"]), n=float(meta["capture_n"]),
                                source_code=int(meta["source_code"]), group_id=int(meta["group_id"]),
                                year=meta.get("year"), season=meta.get("season"))
                endpoint[cid] = dict(anchor_id=cid, e=float(row["capture_e"]), n=float(row["capture_n"]),
                    source_code=int(row["source_code"]), source=SOURCES.get(int(row["source_code"]), "unknown"),
                    group_id=int(row["group_id"]), year=row.get("year"), season=row.get("season"),
                    identity_stratum=row.get("identity_stratum"), coord_basis=row.get("coord_basis"),
                    snap_offset_m=float(row["public_offset_m"]),
                    support={str(r): display_support(support.get((cid, r), {})) for r in RADII},
                    routed_donors=near, sampled_500_ids=sampled_ids,
                    weighted_source_mix_500=weighted_source_mix(draws, di, donors),
                    donor_illustration_id=donor_id,
                    graph=graph_lines(graph, row))
    if len(needed) + len(donor_photo_ids) > 64:
        raise ValueError("atlas exceeds 64 selected capture identities")
    photo_ids = sorted(set(needed) | donor_photo_ids)
    if photos:
        photographs = retrieve_photos(photo_ids, output / "photos", cached_only)
    else:
        photographs = {cid: dict(capture_id=cid, views=[], missing_views=[], status="not_retrieved",
                                 support_note="Photographs await frozen-example review release.") for cid in photo_ids}
    for cid in photo_ids:
        if cid not in photographs:
            raise ValueError(f"photo adapter omitted selected capture {cid}")
    source = {name: file_receipt(path) for name, path in paths.items()}
    source["graph_manifest.json"] = file_receipt(ROOT / "graph/manifest.json")
    for name in ("bank_ids.npy", "bank.npy"):
        path = preparation / name
        if path.exists():
            source[name] = file_receipt(path, hash_limit=0)
    provenance = dict(schema="package-a-atlas-provenance-v1", model=MODEL, coordinate_reference="EPSG:2056",
                      source=source, generated_unix=time.time(), elapsed_seconds=time.monotonic() - start,
                      photographs_requested=bool(photos), cached_only=bool(cached_only),
                      photo_capture_count=len(photo_ids), photo_views_available=sum(len(p.get("views", [])) for p in photographs.values()),
                      photo_views_missing=sum(len(p.get("missing_views", [])) for p in photographs.values()),
                      selected_endpoint_count=len(needed), selected_donor_illustration_count=len(donor_photo_ids),
                      selection="Frozen examples selected before photograph inspection; no post-photograph replacement.",
                      donor_illustration="One deterministic weighted 500 m donor draw per unique endpoint; an illustration, not the whole donor mixture.",
                      map_rule="Reached public pedestrian segments at 1,000 m are drawn full length, not as an exact isochrone. Snap offsets are geometric gaps, not walkable connectors.")
    payload = dict(schema="package-a-atlas-v1", cases=CASES, examples=examples, endpoints=endpoint,
                   coverage=coverage_from_support(anchors, support),
                   photographs=photographs, results=results, provenance=provenance)
    atomic_json(output / "atlas.json", plain(payload))
    atomic_json(output / "provenance.json", plain(provenance))
    atomic_text(output / "index.html", page(plain(payload)))
    atomic_text(output / "contact_sheet.html", contact_sheet(plain(payload)))
    for case in CASES:
        review = output / "review" / f"{case}.html"
        review.parent.mkdir(parents=True, exist_ok=True)
        atomic_text(review, contact_sheet(plain(payload), case_filter=case, asset_prefix="../"))
    return dict(index=str(output / "index.html"), examples=len(examples), endpoints=len(needed),
                photo_captures=len(photo_ids), photo_views=provenance["photo_views_available"],
                missing_views=provenance["photo_views_missing"], elapsed_seconds=round(time.monotonic() - start, 2))


CSS = r"""
:root{color-scheme:light;--ink:#192e34;--muted:#52666b;--line:#c6d2d0;--paper:#f4f2ec;--card:#fffefa;--accent:#006f6a;--blue:#28769b;--warm:#b6663e}
*{box-sizing:border-box}body{margin:0;background:var(--paper);color:var(--ink);font:16px/1.5 system-ui, sans-serif}main{max-width:1440px;margin:auto;padding:2rem clamp(1rem,3vw,3rem)}h1,h2,h3{line-height:1.14;letter-spacing:-.025em}h1{font-size:clamp(2.2rem,4vw,4rem);margin:.4rem 0 1rem}h2{font-size:1.7rem;margin:0 0 .7rem}h3{font-size:1.18rem;margin:1rem 0 .5rem}p{margin:.5rem 0 1rem}a{color:var(--accent)}.eyebrow{text-transform:uppercase;letter-spacing:.13em;font-weight:700;font-size:.76rem;color:var(--accent)}.intro{max-width:88ch;font-size:1.08rem}.notice{padding:1rem 1.2rem;border-left:4px solid var(--accent);background:#e7efea;margin:1.5rem 0}.controls{display:flex;gap:1rem;flex-wrap:wrap;margin:1.5rem 0}.controls label{font-size:.78rem;font-weight:700;text-transform:uppercase;letter-spacing:.07em;color:var(--muted)}select{display:block;margin-top:.35rem;min-width:18rem;max-width:100%;padding:.6rem;background:white;border:1px solid var(--line);border-radius:.35rem;font:inherit;color:var(--ink)}.grid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:1rem}.panel,.capture,.measure{background:var(--card);border:1px solid var(--line);border-radius:.55rem;padding:1.2rem}.pair-head{display:flex;gap:1rem;flex-wrap:wrap;justify-content:space-between;align-items:start;margin:1.2rem 0}.badge{display:inline-block;background:#dcece7;color:#165d51;border-radius:9rem;padding:.28rem .7rem;font-weight:700;font-size:.8rem}.muted{color:var(--muted)}.statline{display:flex;gap:1.2rem;flex-wrap:wrap}.statline strong{font-variant-numeric:tabular-nums}.map{width:100%;display:block;aspect-ratio:1.6;border:1px solid var(--line);background:#edf1ed;border-radius:.35rem}.localmap{aspect-ratio:1.25}.legend{font-size:.78rem;color:var(--muted);margin-top:.4rem}.legend span{display:inline-block;width:.9em;height:.9em;margin:0 .3rem 0 .9rem;border-radius:50%;vertical-align:baseline}.legend span:first-child{margin-left:0}.photos{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:.4rem}.photos figure{margin:0}.photos img{width:100%;height:180px;object-fit:contain;background:#dce4e1;cursor:zoom-in;border-radius:.25rem}.photos figcaption{font-size:.73rem;color:var(--muted)}.mini{font-size:.84rem;color:var(--muted)}.missing{padding:1rem;background:#f5e9e4;color:#713f2b}.tablewrap{overflow:auto}table{border-collapse:collapse;width:100%;font-size:.9rem}td,th{text-align:left;padding:.5rem;border-bottom:1px solid var(--line);vertical-align:top}th{color:var(--muted);font-size:.76rem;text-transform:uppercase;letter-spacing:.05em}.wide{margin-top:1rem}.profile{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:.45rem}.profile div{padding:.7rem;background:#e8f0ed;border-radius:.3rem;font-variant-numeric:tabular-nums}.profile small{display:block;color:var(--muted)}details{margin:.7rem 0}summary{cursor:pointer;color:var(--accent);font-weight:700}.kv{display:grid;grid-template-columns:minmax(8rem,1fr) 2fr;gap:.2rem .7rem;font-size:.84rem}.kv div{border-bottom:1px solid #e3e8e4;padding:.25rem 0;overflow-wrap:anywhere}footer{margin:3rem 0 0;border-top:1px solid var(--line);padding-top:1rem;color:var(--muted);font-size:.84rem}dialog{border:0;border-radius:.5rem;padding:.5rem;max-width:95vw;max-height:95vh}dialog img{max-width:90vw;max-height:85vh}dialog::backdrop{background:#10282bd9}@media(max-width:850px){.grid{grid-template-columns:1fr}.profile{grid-template-columns:repeat(2,1fr)}}
"""

JS = r"""
const data=JSON.parse(document.getElementById('atlas-data').textContent);
const $=s=>document.querySelector(s), el=(tag,cls)=>{const x=document.createElement(tag);if(cls)x.className=cls;return x};
const fmt=(v,d=2)=>v==null||v===''?'Unknown':Number.isFinite(Number(v))?Number(v).toLocaleString(undefined,{maximumFractionDigits:d}):String(v);
const text=(v)=>v==null||v===''?'Unknown':String(v);
function svg(tag,attrs){const x=document.createElementNS('http://www.w3.org/2000/svg',tag);for(const [k,v] of Object.entries(attrs))x.setAttribute(k,v);return x}
function addKV(parent,obj){const box=el('div','kv');for(const [k,v] of Object.entries(obj||{})){const a=el('div');a.textContent=k.replaceAll('_',' ');const b=el('div');b.textContent=typeof v==='object'?JSON.stringify(v):text(v);box.append(a,b)}parent.append(box)}
function mapOverview(a,b){const s=svg('svg',{viewBox:'0 0 650 360',class:'map',role:'img','aria-label':'National LV95 coordinate overview with two capture locations and a straight line'});const minE=2450000,maxE=2850000,minN=1050000,maxN=1300000;const X=e=>40+(e-minE)/(maxE-minE)*570,Y=n=>325-(n-minN)/(maxN-minN)*285;for(let e=2500000;e<=2800000;e+=100000){s.append(svg('line',{x1:X(e),y1:35,x2:X(e),y2:325,stroke:'#d5dfd9'}));let t=svg('text',{x:X(e),y:345,'text-anchor':'middle','font-size':11,fill:'#60746e'});t.textContent=(e/1000000).toFixed(1)+'m E';s.append(t)}for(let n=1100000;n<=1300000;n+=100000){s.append(svg('line',{x1:40,y1:Y(n),x2:610,y2:Y(n),stroke:'#d5dfd9'}));let t=svg('text',{x:4,y:Y(n)+4,'font-size':11,fill:'#60746e'});t.textContent=(n/1000000).toFixed(1)+'m N';s.append(t)}s.append(svg('line',{x1:X(a.e),y1:Y(a.n),x2:X(b.e),y2:Y(b.n),stroke:'#697b79','stroke-width':2,'stroke-dasharray':'5 5'}));[[a,'A','#006f6a'],[b,'B','#b6663e']].forEach(([p,label,c])=>{s.append(svg('circle',{cx:X(p.e),cy:Y(p.n),r:7,fill:c,stroke:'white','stroke-width':2}));let t=svg('text',{x:X(p.e)+11,y:Y(p.n)+4,'font-size':14,'font-weight':700,fill:c});t.textContent=label;s.append(t)});return s}
function localMap(p){const s=svg('svg',{viewBox:'0 0 440 440',class:'map localmap',role:'img','aria-label':'Public pedestrian segments reached within 1000 metres, capture and sampled donors'});const X=e=>220+(e-p.e)*.18,Y=n=>220-(n-p.n)*.18;s.append(svg('circle',{cx:220,cy:220,r:180,fill:'none',stroke:'#c3d3ca','stroke-dasharray':'4 4'}));for(const q of p.graph.segments){s.append(svg('line',{x1:X(q[0]),y1:Y(q[1]),x2:X(q[2]),y2:Y(q[3]),stroke:'#8ab4ab','stroke-width':1.4}))}const sampled=new Set(p.sampled_500_ids||[]);for(const d of p.routed_donors){s.append(svg('circle',{cx:X(d.e),cy:Y(d.n),r:sampled.has(d.capture_id)?3.3:2.1,fill:sampled.has(d.capture_id)?'#5a5da6':'#28769b',opacity:sampled.has(d.capture_id)?.8:.45}))}const shown=p.routed_donors.find(d=>d.capture_id===p.donor_illustration_id);if(shown)s.append(svg('circle',{cx:X(shown.e),cy:Y(shown.n),r:7,fill:'#b6663e',stroke:'white','stroke-width':2}));s.append(svg('circle',{cx:220,cy:220,r:8,fill:'#006f6a',stroke:'white','stroke-width':2}));s.append(svg('line',{x1:25,y1:405,x2:115,y2:405,stroke:'#192e34','stroke-width':3}));let t=svg('text',{x:70,y:398,'text-anchor':'middle','font-size':11,fill:'#192e34'});t.textContent='500 m';s.append(t);return s}
function photoBlock(photo,title){const wrap=el('div','capture');const h=el('h3');h.textContent=title+' · capture '+photo.capture_id;wrap.append(h);if(!photo.views?.length){const p=el('p','missing');p.textContent=photo.status==='not_retrieved'?'Photographs await the frozen-example retrieval step.':'Exact local photograph unavailable. No substitute shown.';wrap.append(p)}else{const grid=el('div','photos');for(const v of photo.views){const fig=el('figure'),img=el('img');img.src=v.url;img.loading='lazy';img.alt='Exact canonical view '+text(v.view_slot)+' of capture '+photo.capture_id;img.onclick=()=>{const dlg=$('#viewer');dlg.querySelector('img').src=v.url;dlg.showModal()};const cap=el('figcaption');cap.textContent='View '+text(v.view_slot)+' · '+v.identity_status.replaceAll('_',' ')+' · '+v.n_usable+'/64 retained model cells';fig.append(img,cap);grid.append(fig)}wrap.append(grid)}if(photo.missing_views?.length){const p=el('p','mini');p.textContent=photo.missing_views.length+' canonical view(s) unavailable; identities retained in atlas.json.';wrap.append(p)}const note=el('p','mini');note.textContent='The 8×8 retained-cell mask is model crop support. It is not an overlay or a contribution map for these photographs.';wrap.append(note);return wrap}
function summary(){const root=$('#summary'),r=data.results||{},h=el('h2');h.textContent='What the selected population produced';root.append(h);const p=el('p','mini');p.textContent='Evaluation pairs: '+fmt(r.evaluation_pairs,0)+'; metadata-random evaluation pairs: '+fmt(r.random_evaluation_pairs,0)+'; reference pairs used for thresholds: '+fmt(r.reference_pairs,0)+'. Counts describe the sampled pairs and cannot be read as the prevalence of these patterns across Swiss land area.';root.append(p);const c=data.coverage||{},coverage=el('p','notice');coverage.textContent='Coverage before pairing: '+fmt(c.frozen_anchors,0)+' frozen anchors ('+fmt(c.base_anchors,0)+' base). Public 500 m contexts supported '+fmt(c.public_supported?.[500]?.all,0)+' overall and '+fmt(c.public_supported?.[500]?.base,0)+' base; strict explicit-foot 500 m supported '+fmt(c.strict_500_supported?.all,0)+' overall and '+fmt(c.strict_500_supported?.base,0)+' base. Base support by public radius: 100 m '+fmt(c.public_supported?.[100]?.base,0)+', 250 m '+fmt(c.public_supported?.[250]?.base,0)+', 500 m '+fmt(c.public_supported?.[500]?.base,0)+', 1,000 m '+fmt(c.public_supported?.[1000]?.base,0)+'. Pair counts below are conditional on supported endpoints.';root.append(coverage);const tab=el('div','tablewrap'),table=el('table');table.innerHTML='<thead><tr><th>Relative case</th><th>Evaluation pairs</th><th>Metadata-random pairs</th><th>Selected illustrations</th></tr></thead>';const body=el('tbody');for(const [key,label] of Object.entries(data.cases)){const tr=el('tr');for(const value of [label,r.case_counts_evaluation?.[key]??0,r.case_counts_random_evaluation?.[key]??0,data.examples.filter(e=>e.case===key).length]){const td=el('td');td.textContent=fmt(value,0);tr.append(td)}body.append(tr)}for(const [label,key] of [['Intermediate / outside extreme cells','intermediate'],['Unclassified source stratum','unclassified'],['Unsupported context','unsupported']]){const tr=el('tr');for(const value of [label,r.case_counts_evaluation?.[key]??0,r.case_counts_random_evaluation?.[key]??0,'—']){const td=el('td');td.textContent=fmt(value,0);tr.append(td)}body.append(tr)}table.append(body);tab.append(table);root.append(tab);const note=el('p','mini');note.textContent='Unsupported pairs after supported-endpoint pairing: '+fmt(r.unsupported_primary_pairs??r.case_counts_evaluation?.unsupported??'See results.json',0)+'. Base-context support losses appear above. Pair endpoints can recur; see participation below.';root.append(note);const parts=el('details'),ps=el('summary');ps.textContent='Anchor participation by case';parts.append(ps);for(const [key,label] of Object.entries(data.cases)){const v=r.case_anchor_participation?.[key];if(!v)continue;const h=el('h3');h.textContent=label;parts.append(h);addKV(parts,v)}root.append(parts)}
function endpointPanel(p,label){const box=el('section','panel'),h=el('h2');h.textContent=label+' · '+p.source+' · capture '+p.anchor_id;box.append(h);let meta=el('p','mini');meta.textContent='LV95 E '+fmt(p.e,1)+' · N '+fmt(p.n,1)+' · recorded group '+p.group_id+' · year '+text(p.year)+' · season '+text(p.season)+' · snap gap '+fmt(p.snap_offset_m,1)+' m';box.append(meta);box.append(localMap(p));let leg=el('p','legend');leg.innerHTML='<span style="background:#006f6a"></span>Centre <span style="background:#28769b"></span>Routed donor <span style="background:#5a5da6"></span>Weighted 500 m sample <span style="background:#b6663e"></span>Seeded photo donor';box.append(leg);let n=el('p','mini');n.textContent=fmt(p.graph.reached_segment_count,0)+' reached segments drawn full length; '+p.routed_donors.length+' distinct routed donors within 1,000 m. This is a network neighbourhood view, not an exact isochrone.';box.append(n);const mix=el('p','mini');mix.textContent='Weighted 500 m source mix: '+Object.entries(p.weighted_source_mix_500||{}).map(([k,v])=>k+' '+fmt(100*v,1)+'%').join(' · ');box.append(mix);const tab=el('div','tablewrap'),table=el('table');table.innerHTML='<thead><tr><th>Outbound radius</th><th>Donors</th><th>Groups</th><th>ESS</th><th>Support</th></tr></thead>';const body=el('tbody');for(const r of [100,250,500,1000]){const q=p.support[r]||{},tr=el('tr');for(const v of [r+' m',q.donor_count,q.original_groups,q.group_equal_ess??q.ess_group_equal??q.ESS,q.supported===true?'Supported':q.supported===false?'Unsupported':'See receipt']){const td=el('td');td.textContent=fmt(v,1);tr.append(td)}body.append(tr)}table.append(body);tab.append(table);box.append(tab);const det=el('details'),sum=el('summary');sum.textContent='Support, source and acquisition details';det.append(sum);for(const r of [100,250,500,1000]){const h=el('h3');h.textContent=r+' m';det.append(h);addKV(det,p.support[r])}box.append(det);return box}
function render(){const caseKey=$('#case').value;const possible=data.examples.filter(x=>caseKey==='all'||x.case===caseKey);const select=$('#pair');select.innerHTML='';for(const ex of possible){const o=el('option');o.value=ex.pair_id;o.textContent=data.cases[ex.case]+' · '+ex.anchor_a_id+' ↔ '+ex.anchor_b_id;select.append(o)}if(!possible.length){$('#content').innerHTML='<div class="notice">No selected pair in this case. The observed count and denominator remain in results.json.</div>';return}if(!possible.some(x=>String(x.pair_id)===select.dataset.last))select.value=possible[0].pair_id;else select.value=select.dataset.last;show()}
function show(){const ex=data.examples.find(x=>String(x.pair_id)===$('#pair').value);if(!ex)return;$('#pair').dataset.last=String(ex.pair_id);const a=data.endpoints[ex.anchor_a_id],b=data.endpoints[ex.anchor_b_id],content=$('#content');content.innerHTML='';const head=el('div','pair-head');const title=el('div');title.innerHTML='<span class="badge"></span><h2>Two distant observations</h2>';title.querySelector('.badge').textContent=data.cases[ex.case];const why=el('p','muted');why.textContent='Selected before photo inspection: '+text(ex.selection_reason);title.append(why);head.append(title);const stat=el('div','statline');for(const [k,v] of [['Direct LV95 distance',fmt(ex.straight_line_km,1)+' km'],['Original local distance',fmt(ex.local_distance,3)],['500 m context energy',fmt(ex.context_500,3)]]){const p=el('p');p.innerHTML='<strong></strong><br><span class="muted"></span>';p.querySelector('strong').textContent=v;p.querySelector('span').textContent=k;stat.append(p)}head.append(stat);content.append(head);if((ex.anchor_a_id===110883||ex.anchor_b_id===110883)&&ex.case==='lower_local_upper_context'){const concentration=el('p','notice');concentration.textContent='Capture 110883 participates in 33 of 145 evaluation pairs in this relative case (22.8%). This concentration limits pair-level independence; the selected example remains in the review.';content.append(concentration)}const overview=el('section','panel');let oh=el('h3');oh.textContent='Where the observations are';overview.append(oh,mapOverview(a,b));const line=el('p','mini');line.textContent='Dashed line is a straight location relationship of '+fmt(ex.straight_line_km,1)+' km. It is not a walking route. Axes are Swiss LV95 (EPSG:2056); no terrain or national border is inferred.';overview.append(line);content.append(overview);const grid=el('div','grid wide');grid.append(endpointPanel(a,'A'),endpointPanel(b,'B'));content.append(grid);const meas=el('section','measure wide'),mh=el('h2');mh.textContent='Distances and checks';meas.append(mh);let note=el('p','mini');note.textContent='Lower and upper refer to source-pair reference quartiles. They are relative comparison labels, not a claim that places look alike to people. Context is the weighted observed donor distribution, measured across original 2,112-axis scores.';meas.append(note);const profile=el('div','profile');for(const r of [100,250,500,1000]){const d=el('div');d.innerHTML='<small></small><strong></strong>';d.querySelector('small').textContent=r+' m context';d.querySelector('strong').textContent=ex.context_by_radius?.[r]==null?'Unsupported at this radius':fmt(ex.context_by_radius[r],3);profile.append(d)}meas.append(profile);const details=el('details'),sum=el('summary');sum.textContent='Thresholds, sensitivity and group-half contrast (heterogeneity and support, not a noise estimate)';details.append(sum);addKV(details,{local_q25:ex.local_q25,local_q75:ex.local_q75,context_q25:ex.context_q25,context_q75:ex.context_q75,source_pair:ex.source_pair,provider_family_pair:ex.provider_family_pair,...(ex.sensitivities||{}),within_context_group_half_contrast:ex.within_context_split??ex.split_floor??ex.split_contrast});meas.append(details);content.append(meas);const photos=el('section','wide'),ph=el('h2');ph.textContent='Exact canonical photographs';photos.append(ph);let pn=el('p','mini');pn.textContent='Each central capture has four canonical views when locally recoverable. A seeded 500 m donor illustrates each observed context; one donor cannot represent the whole mixture. Missing exact images keep their place.';photos.append(pn);const pg=el('div','grid');for(const [p,label] of [[a,'A centre'],[b,'B centre']]){pg.append(photoBlock(data.photographs[p.anchor_id],label));if(p.donor_illustration_id){const donor=data.photographs[p.donor_illustration_id];pg.append(photoBlock(donor,label+' · 500 m donor illustration'))}}photos.append(pg);content.append(photos)}
$('#case').addEventListener('change',()=>{$('#pair').dataset.last='';render()});$('#pair').addEventListener('change',show);$('#viewer').addEventListener('click',e=>{if(e.target.tagName==='DIALOG')e.target.close()});summary();render();
"""


def page(data: dict) -> str:
    encoded = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":")).replace("</", "<\\/")
    opts = '<option value="all">All four cases</option>' + ''.join(
        f'<option value="{html.escape(k)}">{html.escape(v)}</option>' for k, v in CASES.items())
    photos = data["provenance"]["photo_views_available"]
    return f'''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Distant visual analogues · Swiss Landscape Signatures</title><style>{CSS}</style></head><body><main><header><div class="eyebrow">Swiss Landscape Signatures / Spatial Package A</div><h1>Distant analogues and counterexamples</h1><p class="intro">Explore how original visual descriptions and observed pedestrian surroundings relate at Swiss locations at least 100 km apart. Each comparison keeps its local score and its network context separate. The atlas shows selected cases with exact photographs and measured support; it does not establish shared human experience or contiguous landscape regions.</p><div class="notice">The four cases use lower and upper quartiles of reference-pair distances within each original source-code pair. These are relative labels. Network maps draw reached segments at full length and show observed captures, not an exact walking area. {photos} exact constituent views are available in this local atlas.</div><p class="mini"><a href="contact_sheet.html">All central views in one contact sheet</a> · <a href="photo_review.md">Photographic review and retained flags</a> · <a href="photo_review.json">Review data</a> · <a href="review/donor_examples.html">Donor examples</a> · <a href="atlas.json">Machine-readable atlas</a> · <a href="provenance.json">Sources and retrieval provenance</a> · model {MODEL[:12]} · original 2,112-axis scores · EPSG:2056</p><section class="panel" id="summary"></section><div class="controls"><label>Case<select id="case">{opts}</select></label><label>Selected pair<select id="pair"></select></label></div></header><div id="content"></div><footer>Source metadata, exclusions, route status, source and year composition, effective sample size, and photo identity receipts remain in the downloadable atlas JSON. This is an offline descriptive workbench; no external scripts, maps or image services are loaded.</footer></main><dialog id="viewer"><img alt="Expanded exact canonical view"></dialog><script id="atlas-data" type="application/json">{encoded}</script><script>{JS}</script></body></html>'''


def contact_sheet(data: dict, *, case_filter: str | None = None, asset_prefix: str = "") -> str:
    blocks = []
    examples = [x for x in data["examples"] if case_filter is None or x["case"] == case_filter]
    for number, ex in enumerate(examples, 1):
        cards = []
        for key, letter in (("anchor_a_id", "A"), ("anchor_b_id", "B")):
            cid = int(ex[key])
            endpoint = data["endpoints"][str(cid)] if str(cid) in data["endpoints"] else data["endpoints"][cid]
            photo = data["photographs"][str(cid)] if str(cid) in data["photographs"] else data["photographs"][cid]
            views = []
            for view in photo.get("views", []):
                url = html.escape(asset_prefix + view["url"], quote=True)
                identity = html.escape(str(view.get("identity_status", "unknown")).replace("_", " "))
                views.append(f'<figure><img src="{url}" loading="lazy" alt="Exact canonical view of capture {cid}"><figcaption>View {html.escape(str(view.get("view_slot", "?")))} · {identity}</figcaption></figure>')
            for missing in photo.get("missing_views", []):
                views.append(f'<div class="absent">Exact view {html.escape(str(missing.get("global_index", "?")))} unavailable</div>')
            if not views:
                views.append('<div class="absent">Exact photographs await retrieval or are unavailable.</div>')
            cards.append(f'<div class="card"><h3>{letter} · capture {cid} · {html.escape(endpoint["source"])}</h3>'
                         f'<p>LV95 {endpoint["e"]:.1f} E, {endpoint["n"]:.1f} N · group {endpoint["group_id"]} · year {html.escape(str(endpoint.get("year") or "unknown"))}</p>'
                         f'<div class="views">{"".join(views)}</div></div>')
        label = html.escape(CASES[ex["case"]])
        blocks.append(f'<section><h2>{number}. {label}</h2><p>Pair {html.escape(str(ex["pair_id"]))} · {ex["straight_line_km"]:.1f} km straight line · local distance {float(ex["local_distance"]):.3f} · 500 m context energy {float(ex["context_500"]):.3f}</p><div class="pair">{"".join(cards)}</div></section>')
    style = '''body{font:15px/1.4 system-ui,sans-serif;background:#f4f2ec;color:#192e34;margin:0;padding:2rem}main{max-width:1900px;margin:auto}h1{font-size:2.4rem}section{border-top:2px solid #c6d2d0;padding:1.2rem 0;break-inside:avoid}.pair{display:grid;grid-template-columns:1fr 1fr;gap:1rem}.card{background:white;padding:1rem;border:1px solid #c6d2d0}.views{display:grid;grid-template-columns:1fr 1fr;gap:.5rem}figure{margin:0}img{width:100%;height:260px;object-fit:contain}figcaption{font-size:.75rem;color:#52666b}.absent{padding:2rem;background:#f5e9e4}@media(max-width:800px){.pair{grid-template-columns:1fr}}@media print{body{padding:0}section{page-break-inside:avoid}}'''
    heading = CASES[case_filter] if case_filter else "All four cases"
    body = "".join(blocks) if blocks else "<p>No selected examples in this case.</p>"
    return f'<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Package A central views · {html.escape(heading)}</title><style>{style}</style></head><body><main><h1>Package A central views · {html.escape(heading)}</h1><p>Frozen examples, selected before photograph inspection. Exact canonical views only; missing images keep their place. Distances are descriptive and relative, not human likeness ratings. <a href="{asset_prefix}index.html">Open interactive atlas</a> · <a href="{asset_prefix}photo_review.md">Photographic review and retained flags</a> · <a href="{asset_prefix}photo_review.json">Review data</a> · <a href="{asset_prefix}review/donor_examples.html">Donor examples</a>.</p>{body}</main></body></html>'


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--preparation", type=Path, default=PACKAGE / "preparation")
    p.add_argument("--analysis", type=Path, default=PACKAGE / "analysis")
    p.add_argument("--output", type=Path, default=PACKAGE / "atlas")
    p.add_argument("--photos", action="store_true", help="Recover exact selected photographs after example freeze")
    p.add_argument("--cached-only", action="store_true", help="Use existing exact-photo cache without archive recovery")
    args = p.parse_args()
    print(json.dumps(build(args.preparation, args.analysis, args.output, photos=args.photos,
                           cached_only=args.cached_only), indent=2), flush=True)


if __name__ == "__main__":
    main()
