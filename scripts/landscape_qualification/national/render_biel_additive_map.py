"""Build a standalone map from saved additive-context tables, without feature fitting."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import time

import numpy as np
import pandas as pd


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def clean(value):
    if isinstance(value, dict):
        return {k: clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(v) for v in value]
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def render(run: Path, output: Path, geometry: Path):
    start = time.monotonic()
    inputs = {name: run / name for name in
              ("observations.parquet", "target_radius.parquet", "relations.parquet")}
    inputs["map_network.json"] = geometry
    for p in inputs.values():
        if not p.exists():
            raise FileNotFoundError(p)
    observations = pd.read_parquet(inputs["observations.parquet"])
    support = pd.read_parquet(inputs["target_radius.parquet"])
    relations = pd.read_parquet(inputs["relations.parquet"], columns=[
        "target_parent", "contributor_parent", "euclidean_original_m", "network_projection_m"])
    if observations.parent_key.duplicated().any():
        raise ValueError("Duplicate observation identity")
    radii = sorted(int(x) for x in support.radius_m.unique())
    assert radii == [5, 10, 25, 50, 100, 200, 400, 800, 1600, 3200]
    if support.duplicated(["target_parent", "radius_m"]).any():
        raise ValueError("Duplicate target/radius")
    obs_index = {str(p): i for i, p in enumerate(observations.parent_key)}
    by_parent = observations.set_index("parent_key")
    targets = []
    for parent, q in support.groupby("target_parent", sort=True):
        q = q.sort_values("radius_m")
        if q.radius_m.tolist() != radii:
            raise ValueError("Incomplete radius coverage")
        o = by_parent.loc[parent]
        record = {key: o[key] for key in ["x", "y", "campaign_key", "attachment_status", "offset_m"]}
        record.update(parent_key=parent, historical_quality=o.get("historical_quality", "unknown"),
                      rows=q.to_dict("records"))
        targets.append(record)
    target_index = {t["parent_key"]: i for i, t in enumerate(targets)}
    rel_arrays = [[] for _ in targets]
    for t, p, e, n in relations.itertuples(index=False, name=None):
        rel_arrays[target_index[t]].append([obs_index[p], e, n])
    network = json.loads(inputs["map_network.json"].read_text())
    if isinstance(network, list):
        lines = network
    elif "lines" in network:
        lines = network["lines"]
    elif "features" in network:
        lines = []
        for f in network["features"]:
            g = f["geometry"]
            if g["type"] == "LineString":
                lines.append(g["coordinates"])
            elif g["type"] == "MultiLineString":
                lines.extend(g["coordinates"])
    else:
        raise ValueError("Unsupported network-map schema")
    if not all(isinstance(p, (list, tuple)) and len(p) >= 2
               for line in lines for p in line):
        raise ValueError("Malformed network map coordinates")
    x = [t["x"] for t in targets]
    y = [t["y"] for t in targets]
    data = clean(dict(radii=radii, targets=targets,
                      observations=observations[["x", "y"]].to_numpy().tolist(),
                      relations=rel_arrays, lines=lines, run_name=run.name,
                      family_label="Saved four-face aligned dense-content control; full positioned families remain unrun",
                      initial_view=dict(x=(min(x)+max(x))/2, y=(min(y)+max(y))/2, span=5600)))
    template = Path(__file__).with_name("biel_additive_map.html")
    html = template.read_text()
    if html.count("__DATA__") != 1:
        raise ValueError("Template must contain one data marker")
    output.mkdir(parents=True, exist_ok=False)
    payload = json.dumps(data, separators=(",", ":"), allow_nan=False).replace("<", "\\u003c")
    (output / "index.html").write_text(html.replace("__DATA__", payload))
    receipt = dict(status="built", input_run=str(run), targets=len(targets),
                   observations=len(observations), relations=len(relations),
                   radii=radii, road_lines=len(lines), seconds=time.monotonic()-start,
                   inputs={name: dict(bytes=p.stat().st_size, sha256=sha(p)) for name, p in inputs.items()},
                   template_sha256=sha(template), code_sha256=sha(Path(__file__)),
                   outputs={"index.html": dict(bytes=(output/"index.html").stat().st_size,
                                                sha256=sha(output/"index.html"))},
                   display_only=True, features_fitted=False,
                   note="Values are copied from saved context diagnostics. No interpreted landscape labels, interpolation or scientific utility claim.")
    (output / "receipt.json").write_text(json.dumps(receipt, indent=2)+"\n")
    print(json.dumps({k: v for k, v in receipt.items() if k not in ["inputs", "outputs"]}))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--geometry", type=Path, required=True)
    render(**vars(p.parse_args()))
