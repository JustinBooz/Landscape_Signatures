"""Map the leading frozen direction at each nested geographic extent.

Direction selection uses the existing equal-area 500 m ranking receipt. The
display uses its matching observed 50 m axis field at exact capture positions.
No axis, area estimate, capture identity or geographic boundary is refitted.
"""
from __future__ import annotations

import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageEnhance, ImageDraw
from scipy.ndimage import distance_transform_edt

from findings_current_assets import MODEL
from refresh_discoveries_images import swiss_mask


ROOT = Path(__file__).resolve().parents[1]
STAGE = ROOT / "v2_data/cloudflare_main_v2_20261008"
AXIS_ROOT = STAGE / "atlas/axis_field"
POINT_ROOT = STAGE / "atlas/region_explorer"
ASSETS = STAGE / "discoveries/assets"
AERIAL = ROOT / "v2_data/discoveries_aerial_sources"
WIDTH = 1100
COLOURS = np.array([[72, 175, 209], [232, 225, 196], [246, 139, 91]], dtype=np.float32)


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def get_bytes(path: Path, expected: str) -> bytes:
    data = path.read_bytes()
    assert digest(data) == expected, path
    return data


def frozen_scores(manifest: dict, axis: int) -> tuple[np.ndarray, dict]:
    for container in manifest["observed"]:
        for frame in container["frames"]:
            if frame["axis"] != axis:
                continue
            data = (AXIS_ROOT / container["file"]).read_bytes()
            assert len(data) == container["bytes"]
            compressed = data[frame["offset"]:frame["offset"] + frame["bytes"]]
            assert digest(compressed) == frame["sha256"]
            raw = gzip.decompress(compressed)
            assert len(raw) == frame["raw_bytes"] and digest(raw) == frame["decoded_sha256"]
            scores = np.frombuffer(raw, dtype="<f2").astype(np.float32)
            assert len(scores) == manifest["cells"] and np.isfinite(scores).all()
            return scores, frame
    raise AssertionError(f"Observed axis {axis} missing")


def exact_points(manifest: dict) -> tuple[np.ndarray, np.ndarray]:
    point_index = json.loads((POINT_ROOT / "points/POINTS.json").read_text())
    assert point_index["model"] == manifest["model"] == MODEL
    sidecars = {part["source_xy_file"]: part for part in manifest["point_indices"]["parts"]}
    coordinates, memberships = [], []
    for part in point_index["parts"]:
        assert part["file"] in sidecars
        side = sidecars[part["file"]]
        assert side["points"] == part["points"] and side["source_xy_sha256"] == part["sha256"]
        xy = np.frombuffer(gzip.decompress(get_bytes(POINT_ROOT / part["file"], part["sha256"])), dtype="<f4").reshape(-1, 2)
        cell = np.frombuffer(gzip.decompress(get_bytes(AXIS_ROOT / "point_indices" / side["file"], side["sha256"])), dtype="<u4")
        assert len(xy) == len(cell) == part["points"] and np.all(cell < manifest["cells"])
        coordinates.append(xy)
        memberships.append(cell)
    xy = np.concatenate(coordinates)
    cell = np.concatenate(memberships)
    assert len(xy) == len(cell) == manifest["captures"]
    return xy, cell


def aerial_image(key: str, shape: tuple[int, int]) -> tuple[Image.Image, list[str]]:
    width, height = shape
    if key != "national":
        name = "city-zurich-15km-aerial-k500" if key == "zurich15" else "city-zurich-5km-aerial-k500"
        path = AERIAL / f"{name}-aerial-source.jpg"
        result = Image.open(path).convert("RGB")
        assert result.size == shape
        return result, [digest(path.read_bytes())]
    # The archived swisstopo requests were made for the 1500 × 974 national
    # figure; resample that photographic background to this equal-card layout.
    source_width, source_height = 1500, 974
    result = Image.new("RGB", (source_width, source_height))
    hashes = []
    for row in range(3):
        y0 = round(row * source_height / 3)
        for col in range(3):
            x0 = round(col * source_width / 3)
            path = AERIAL / f"national-aerial-k200-tile-{row}-{col}-aerial-source.jpg"
            image = Image.open(path).convert("RGB")
            assert image.size == (round((col + 1) * source_width / 3) - x0,
                                  round((row + 1) * source_height / 3) - y0)
            result.paste(image, (x0, y0))
            hashes.append(digest(path.read_bytes()))
    return result.resize(shape, Image.Resampling.LANCZOS), hashes


def palette() -> np.ndarray:
    t = np.linspace(0, 1, 256, dtype=np.float32)
    result = np.empty((256, 3), dtype=np.float32)
    for channel in range(3):
        result[:, channel] = np.interp(t, [0, .5, 1], COLOURS[:, channel])
    return result


def rgba_at_points(xy: np.ndarray, score: np.ndarray, bounds: list[float], width: int,
                   height: int, centre: float, spread: float, radius: int) -> tuple[np.ndarray, int, int]:
    west, south, east, north = bounds
    mask = (xy[:, 0] >= west) & (xy[:, 0] < east) & (xy[:, 1] >= south) & (xy[:, 1] < north)
    points = xy[mask]
    values = score[mask]
    px = np.floor((points[:, 0] - west) * width / (east - west)).astype(np.int32)
    py = np.floor((north - points[:, 1]) * height / (north - south)).astype(np.int32)
    inside = (px >= 0) & (px < width) & (py >= 0) & (py < height)
    px, py, values = px[inside], py[inside], values[inside]
    flat = py * width + px
    # The same fixed ±2σ rule is applied separately to each displayed leader.
    normalized = np.clip((values - centre) / (4 * spread) + .5, 0, 1)
    rgb = palette()[np.rint(normalized * 255).astype(np.uint8)]
    count = np.bincount(flat, minlength=width * height)
    seen = count > 0
    output = np.zeros((height * width, 4), dtype=np.float32)
    for channel in range(3):
        sums = np.bincount(flat, weights=rgb[:, channel], minlength=width * height)
        output[seen, channel] = sums[seen] / count[seen]
    output[seen, 3] = 1
    output = output.reshape(height, width, 4)
    if radius:
        # Enlarge only exact observed screen positions by at most 1–2 pixels.
        # This is a symbol footprint, never a geographic prediction or fill.
        distance, indices = distance_transform_edt(~seen.reshape(height, width), return_indices=True)
        expanded = distance <= radius
        output[expanded, :3] = output[indices[0][expanded], indices[1][expanded], :3]
        output[expanded, 3] = 1
    return output, int(len(values)), int(seen.sum())


def render(key: str, bounds: list[float], xy: np.ndarray, membership: np.ndarray,
           scores: np.ndarray, centre: float, spread: float, next_bounds: list[float] | None,
           rank: dict, frame: dict, manifest: dict, filename: str | None = None) -> dict:
    west, south, east, north = bounds
    height = round(WIDTH * (north - south) / (east - west))
    base, aerial_hashes = aerial_image(key, (WIDTH, height))
    base = ImageEnhance.Color(base).enhance(.55)
    base = ImageEnhance.Brightness(base).enhance(.38 if key == "national" else .47)
    background = np.asarray(base, dtype=np.float32).copy()
    rgba, captures, supported_pixels = rgba_at_points(
        xy, scores[membership], bounds, WIDTH, height, centre, spread,
        radius=0 if key == "national" else (1 if key == "zurich15" else 2))
    alpha = rgba[:, :, 3:4] * (.93 if key == "national" else .88)
    composite = np.rint(background * (1 - alpha) + rgba[:, :, :3] * alpha).astype(np.uint8)
    if key == "national":
        composite[~swiss_mask(bounds, WIDTH, height)] = 0
    image = Image.fromarray(composite)
    if next_bounds is not None:
        draw = ImageDraw.Draw(image)
        x0 = round((next_bounds[0] - west) / (east - west) * WIDTH)
        x1 = round((next_bounds[2] - west) / (east - west) * WIDTH)
        y0 = round((north - next_bounds[3]) / (north - south) * height)
        y1 = round((north - next_bounds[1]) / (north - south) * height)
        draw.rectangle((x0, y0, x1, y1), outline=(245, 246, 222), width=2 if key == "national" else 3)
    if key == "national":
        # All panels occupy an equal square; national geography retains its aspect ratio.
        square = Image.new("RGB", (WIDTH, WIDTH), (0, 0, 0))
        square.paste(image, (0, (WIDTH - height) // 2))
        image = square
    path = ASSETS / (filename or f"leading-direction-{key}.webp")
    image.save(path, "WEBP", quality=92, method=6)
    return {"file": path.name, "sha256": digest(path.read_bytes()), "width": WIDTH,
            "height": WIDTH, "bounds_lv95": bounds, "direction": rank["axes"][0]["axis"],
            "variance_share_500m": rank["axes"][0]["share"], "ranked_500m_areas": rank["areas"],
            "display_score_mean_500m": centre, "display_score_std_500m": spread,
            "display_colour_limits_500m": [centre - 2 * spread, centre + 2 * spread],
            "50m_observed_frame_sha256": frame["sha256"],
            "capture_positions_coloured": captures, "pixels_with_exact_captures": supported_pixels,
            "aerial_jpeg_sha256": aerial_hashes,
            "display_rule": "Observed 50 m axis score attached to each exact photographed location; where screen pixels coincide, RGB is averaged. City dots expand by at most 1 or 2 screen pixels for legibility. No unobserved location is assigned an axis score. A thin light outline locates the next, smaller frame. National map is clipped to Switzerland.",
            "score_model": manifest["model"]}


def main() -> None:
    figures_path = ASSETS / "FIGURES.json"
    figures = json.loads(figures_path.read_text())
    manifest_path = AXIS_ROOT / "AXIS_FIELD.json"
    manifest = json.loads(manifest_path.read_text())
    assert figures["model"] == manifest["model"] == MODEL and manifest["complete"]
    ranks = {item["id"]: item for item in figures["rankings"]}
    axes = [ranks[key]["axes"][0]["axis"] for key in ("national", "zurich15", "zurich5")]
    assert axes == [3, 1, 4], axes
    illustrations = json.loads((ASSETS / "REGION_ILLUSTRATIONS.json").read_text())
    national_bounds = illustrations["figures"]["national-aerial-k200"]["bounds_lv95"]
    bounds = {}
    for key in ("zurich15", "zurich5"):
        x, y = ranks[key]["centre"]
        half = ranks[key]["width_m"] / 2
        bounds[key] = [x - half, y - half, x + half, y + half]
    bounds["national"] = national_bounds
    xy, membership = exact_points(manifest)
    from refresh_discoveries_scale import SOURCE
    field = np.load(SOURCE / "observed.npy", mmap_mode="r")
    import pandas as pd
    cells = pd.read_parquet(SOURCE / "cells.parquet", columns=["e", "n"])
    images = {}
    for key, next_key in (("national", "zurich15"), ("zurich15", "zurich5"), ("zurich5", None)):
        row = ranks[key]
        if key == "national":
            selected = np.arange(len(cells))
        else:
            x, y = row["centre"]
            half = row["width_m"] / 2
            selected = np.flatnonzero((np.abs(cells.e - x) < half) & (np.abs(cells.n - y) < half))
        assert len(selected) == row["areas"]
        axis = row["axes"][0]["axis"]
        values = np.asarray(field[selected, axis - 1], dtype=np.float64)
        mean, std = float(values.mean()), float(values.std())
        assert np.isclose(std * std / row["total_variance"], row["axes"][0]["share"], rtol=1e-5)
        scores, frame = frozen_scores(manifest, axis)
        images[key] = render(key, bounds[key], xy, membership, scores, mean, std,
                             bounds[next_key] if next_key else None, row, frame, manifest)
        source_name={"national":"national-aerial-k200", "zurich15":"city-zurich-15km-aerial-k500",
                     "zurich5":"city-zurich-5km-aerial-k500"}[key]
        aerial_source=illustrations["figures"][source_name]["aerial"]
        expected=[tile["sha256"] for tile in aerial_source["tiles"]] if key=="national" else [aerial_source["sha256"]]
        assert images[key]["aerial_jpeg_sha256"]==expected
        print(key, axis, "capture positions", images[key]["capture_positions_coloured"],
              "image", images[key]["file"], flush=True)
    # Same-place control: draw the 15 km leader inside the identical 5 km frame
    # with the unchanged 15 km Direction 1 colour scale. Switching this and the
    # 5 km leader in the page changes the measured field, never the geography.
    previous_axis = ranks["zurich15"]["axes"][0]["axis"]
    assert previous_axis == 1
    previous_scores, previous_frame = frozen_scores(manifest, previous_axis)
    x, y = ranks["zurich15"]["centre"]
    half = ranks["zurich15"]["width_m"] / 2
    selected15 = np.flatnonzero((np.abs(cells.e - x) < half) & (np.abs(cells.n - y) < half))
    values15 = np.asarray(field[selected15, previous_axis - 1], dtype=np.float64)
    previous_share = next(item["share"] for item in ranks["zurich5"]["axes"] if item["axis"] == previous_axis)
    comparison_rank = {"axes": [{"axis": previous_axis, "share": previous_share}], "areas": ranks["zurich5"]["areas"]}
    previous = render("zurich5", bounds["zurich5"], xy, membership, previous_scores,
                      float(values15.mean()), float(values15.std()), None, comparison_rank,
                      previous_frame, manifest, filename="leading-direction-zurich5-axis1.webp")
    previous["colour_reference_view"] = "zurich15"
    previous["comparison_view"] = "zurich5"
    receipt = {"schema": "discoveries-leading-maps-v1", "model": MODEL,
               "source_figures_sha256": digest(figures_path.read_bytes()),
               "source_axis_field_sha256": digest(manifest_path.read_bytes()),
               "source_500m_identity_sha256": digest((SOURCE / "identity.json").read_bytes()),
               "point_index_sha256": digest((POINT_ROOT / "points/POINTS.json").read_bytes()),
               "ranking_rule": "One equal-weight observation per occupied 500 m area in each nested extent; choose the frozen direction with maximum observed score variance among all 2,112.",
               "map_rule": "Map the selected direction's saved observed 50 m score at each exact capture location. A common teal/ivory/coral diverging palette is centered at that direction's 500 m mean within the view and spans ±2 of its 500 m standard deviations. Thus colours are relative within a view and not numerically comparable between different directions. The underlying scores never change with zoom.",
               "aerial_credit": "SWISSIMAGE · © swisstopo", "maps": images,
               "same_footprint_comparison": previous}
    (ASSETS / "LEADING_MAPS.json").write_text(json.dumps(receipt, indent=2) + "\n")


if __name__ == "__main__":
    main()
