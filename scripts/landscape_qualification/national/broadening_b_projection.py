"""One bounded, fixed perspective derivation of the first retained panorama quartet.

The source manifest, quartet, yaws, field of view and output sizes are fixed here.
This qualifies image-coordinate conversion only; it makes no depth or registration claim.
"""

from __future__ import annotations

import hashlib
import json
import math
import resource
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


MANIFEST = Path(
    "/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/"
    "panorama_repeat_expansion_20261229/whole_panorama_fallback/"
    "family_heading_panel/closeout_attempt/input_manifest.json"
)
OUT = Path(
    "/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/"
    "broadening_B_20261230/projection"
)
YAW_DEGREES = (0, 90, 180, 270)
SIZES = (128, 256)
FOV_DEGREES = 90
QUARTET_ID = "00aa70e8a995f497aa5d"


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def projection_map(width: int, height: int, side: int, yaw_deg: float):
    """Camera +X forward, +Y right, +Z up; yaw positive toward +Y."""
    tan_half = math.tan(math.radians(FOV_DEGREES / 2))
    right = (2 * (np.arange(side, dtype=np.float64) + .5) / side - 1) * tan_half
    up = (1 - 2 * (np.arange(side, dtype=np.float64) + .5) / side) * tan_half
    u = np.broadcast_to(right[None, :], (side, side))
    v = np.broadcast_to(up[:, None], (side, side))
    yaw = math.radians(yaw_deg)
    dx = math.cos(yaw) - u * math.sin(yaw)
    dy = math.sin(yaw) + u * math.cos(yaw)
    lon = np.arctan2(dy, dx)
    lat = np.arctan2(v, np.hypot(dx, dy))
    x = (lon / (2 * math.pi) + .5) * width - .5
    y = (.5 - lat / math.pi) * height - .5
    return x, y, lon, lat


def sample_bilinear(rgb: np.ndarray, support: np.ndarray, x: np.ndarray, y: np.ndarray):
    """Periodic longitude; latitude clamped at poles, with four-tap support mask."""
    height, width = rgb.shape[:2]
    xf = np.floor(x)
    yf = np.floor(y)
    ax = x - xf
    ay = y - yf
    x0 = xf.astype(np.int64) % width
    x1 = (x0 + 1) % width
    y0 = np.clip(yf.astype(np.int64), 0, height - 1)
    y1 = np.clip(yf.astype(np.int64) + 1, 0, height - 1)
    w00 = (1 - ax) * (1 - ay)
    w10 = ax * (1 - ay)
    w01 = (1 - ax) * ay
    w11 = ax * ay
    # A zero-weight invalid neighbour cannot invalidate a supported ray.
    valid = ((w00 <= 1e-12) | support[y0, x0])
    valid &= ((w10 <= 1e-12) | support[y0, x1])
    valid &= ((w01 <= 1e-12) | support[y1, x0])
    valid &= ((w11 <= 1e-12) | support[y1, x1])
    value = (w00[..., None] * rgb[y0, x0].astype(np.float64)
             + w10[..., None] * rgb[y0, x1].astype(np.float64)
             + w01[..., None] * rgb[y1, x0].astype(np.float64)
             + w11[..., None] * rgb[y1, x1].astype(np.float64))
    return np.rint(np.clip(value, 0, 255)).astype(np.uint8), valid


def render(rgb: np.ndarray, support: np.ndarray, side: int, yaw_deg: float):
    h, w = rgb.shape[:2]
    x, y, lon, lat = projection_map(w, h, side, yaw_deg)
    image, mask = sample_bilinear(rgb, support, x, y)
    return image, mask, (x, y, lon, lat)


def checks():
    out = {}
    # Independent ray equation at the four central pixels of an even output.
    side, w, h = 128, 1024, 512
    x, y, lon, lat = projection_map(w, h, side, 0)
    for row, col in ((63, 63), (63, 64), (64, 63), (64, 64)):
        u = (2 * (col + .5) / side - 1)
        v = (1 - 2 * (row + .5) / side)
        expected_lon = math.atan2(u, 1)
        expected_lat = math.atan2(v, math.hypot(1, u))
        assert abs(lon[row, col] - expected_lon) < 1e-14
        assert abs(lat[row, col] - expected_lat) < 1e-14
        assert abs(x[row, col] - ((expected_lon / (2 * math.pi) + .5) * w - .5)) < 1e-11
        assert abs(y[row, col] - ((.5 - expected_lat / math.pi) * h - .5)) < 1e-11
    out["independent_center_ray_max_abs_rad"] = max(
        abs(lon[r, c] - math.atan2(2 * (c + .5) / side - 1, 1))
        for r, c in ((63, 63), (63, 64), (64, 63), (64, 64))
    )
    assert lat[0, 63] > 0 and lat[-1, 63] < 0  # top points above horizon
    # At the pixel-edge limit, horizontal and vertical half-angle both reach 45 deg.
    assert abs(math.degrees(math.atan(math.tan(math.radians(FOV_DEGREES / 2)))) - 45) < 1e-14
    out["pitch_sign_and_90_degree_edge_fov"] = "pass"
    # Coordinate-encoded fixture: seam must interpolate last and first columns.
    fixture = np.zeros((4, 8, 3), np.uint8)
    fixture[:, :, 0] = np.arange(8, dtype=np.uint8)[None, :] * 20
    fixture[:, :, 1] = np.arange(4, dtype=np.uint8)[:, None] * 50
    mask = np.ones((4, 8), bool)
    seam, seam_mask = sample_bilinear(fixture, mask, np.array([[-.5, 7.5]]), np.array([[1., 1.]]))
    assert seam_mask.all() and np.array_equal(seam[0, 0], seam[0, 1])
    assert int(seam[0, 0, 0]) == 70
    out["seam_fixture_rgb_at_both_wrap_sides"] = seam[0, 0].tolist()
    # Exact pixel centers, vertical rows, pole clamp, and missing support.
    exact, exact_mask = sample_bilinear(fixture, mask, np.array([[0., 7.]]), np.array([[0., 3.]]))
    assert exact_mask.all() and np.array_equal(exact[0, 0], fixture[0, 0])
    assert np.array_equal(exact[0, 1], fixture[3, 7])
    poles, pole_mask = sample_bilinear(fixture, mask, np.array([[2., 2.]]), np.array([[-.5, 3.5]]))
    assert pole_mask.all() and np.array_equal(poles[0, 0], fixture[0, 2])
    assert np.array_equal(poles[0, 1], fixture[3, 2])
    partial = mask.copy()
    partial[0, :] = False
    _, partial_mask = sample_bilinear(fixture, partial, np.array([[2., 2.]]), np.array([[0., 1.]]))
    assert partial_mask.tolist() == [[False, True]]
    out["pixel_center_row_and_pole_fixtures"] = "pass"
    out["partial_missing_support_fixture"] = partial_mask.tolist()
    # Source-longitude and latitude coordinate maps are inverse at pixel centers.
    for row, col in ((0, 0), (0, 7), (3, 0), (3, 7), (1, 4)):
        lo = 2 * math.pi * ((col + .5) / 8 - .5)
        la = math.pi * (.5 - (row + .5) / 4)
        xx = (lo / (2 * math.pi) + .5) * 8 - .5
        yy = (.5 - la / math.pi) * 4 - .5
        assert abs(xx - col) < 1e-14 and abs(yy - row) < 1e-14
    out["lon_lat_pixel_center_inverse"] = "pass"
    # Independently encoded spherical fixture: center ray at yaw 90 points +Y.
    encoded = np.zeros((64, 128, 3), np.uint8)
    columns = np.arange(128, dtype=np.float64)
    rows = np.arange(64, dtype=np.float64)
    encoded[:, :, 0] = np.rint(127.5 + 127.5 * np.sin(2 * math.pi * ((columns + .5) / 128 - .5)))[None, :]
    encoded[:, :, 1] = np.rint(127.5 + 127.5 * np.cos(2 * math.pi * ((columns + .5) / 128 - .5)))[None, :]
    encoded[:, :, 2] = np.rint((1 - (rows + .5) / 64) * 255)[:, None]
    encoded_view, _, _ = render(encoded, np.ones((64, 128), bool), 129, 90)
    mid = encoded_view[64, 64].astype(int)
    assert abs(mid[0] - 255) <= 1 and abs(mid[1] - 128) <= 1 and abs(mid[2] - 128) <= 1
    out["synthetic_sin_cos_lon_lat_center_at_yaw90_rgb"] = mid.tolist()
    return out


def main():
    started = time.monotonic()
    assert MANIFEST.stat().st_size <= 1_048_576
    manifest = json.loads(MANIFEST.read_text())
    first = manifest["first_12_quartets_lexical"][0]
    assert first["quartet_id"] == QUARTET_ID
    assert len(first["keys"]) == 4
    selected = []
    for key in first["keys"]:
        matches = [it for it in manifest["items"] if it["capture_key"] == key and it["roll_px"] == 0]
        assert len(matches) == 1
        selected.append(matches[0])
    assert {tuple(it["source_wh"]) for it in selected} == {(1024, 512)}
    assert first["matched_width"] == 1024
    assert sum(it["source_file"]["bytes"] for it in selected) < 64 * 1024 * 1024
    OUT.mkdir(parents=True, exist_ok=True)
    receipt = {
        "scope": "first lexical quartet, one fixed image-coordinate conversion, no model inference",
        "source_manifest": str(MANIFEST), "quartet_id": QUARTET_ID,
        "common_spherical_raster_wh": [1024, 512],
        "common_support": "four full 2:1 Google source rasters as bound in manifest; no inference for partial Apple panoramas",
        "fov_horizontal_vertical_deg": [FOV_DEGREES, FOV_DEGREES],
        "yaw_degrees_positive_toward_source_right": list(YAW_DEGREES),
        "output_square_px": list(SIZES),
        "sampling_note": "Perspective pixel density over solid angle is nonuniform; 128 and 256 cover the same 90-degree FOV but are not uniform-angular samples. No source-raster reduction occurs in this derivation. The 256-to-128 area-prefilter check is diagnostic only.",
        "coordinate_formula": {
            "camera": "u=(2*(col+0.5)/N-1)*tan(FOV/2), v=(1-2*(row+0.5)/N)*tan(FOV/2); ray=(cos(yaw)-u*sin(yaw), sin(yaw)+u*cos(yaw), v)",
            "source": "lon=atan2(ray_y,ray_x), lat=atan2(ray_z,hypot(ray_x,ray_y)); x=(lon/(2*pi)+0.5)*W-0.5, y=(0.5-lat/pi)*H-0.5",
            "interpolation": "bilinear RGB in uint8 domain, float64 arithmetic, ties-to-even rint; x periodic modulo W, y index clamped to [0,H-1] at poles",
            "support": "valid iff every positive-weight interpolation tap has source support; missing support retained in separate binary PNG mask; invalid color pixels have no semantic value",
        },
        "synthetic_checks": checks(), "images": [], "roll_controls": [],
        "limits": ["Render/camera-coordinate qualification only; no model, depth, graph, or real-repeat registration validity.",
                   "Known 180-degree roll is a synthetic transform of the same input, not a repeat capture.",
                   "Full Google source support here does not certify partial Apple angular support or unobstructed photograph content.",
                   "No photograph-quality exclusions; yaw labels are controlled render settings, not heading metadata ground truth."],
    }
    sheets = {side: Image.new("RGB", (side * 4, side * 4 + 24), "white") for side in SIZES}
    for ri, item in enumerate(selected):
        source = item["source_file"]
        path = Path(source["path"])
        assert path.stat().st_size == source["bytes"]
        assert path.stat().st_size <= 64 * 1024 * 1024
        raw = path.read_bytes()
        assert sha256(raw) == source["sha256"]
        with Image.open(path) as im:
            rgb = np.asarray(im.convert("RGB"), dtype=np.uint8).copy()
        assert rgb.shape == (512, 1024, 3)
        support = np.ones(rgb.shape[:2], bool)
        image_row = {"capture_key": item["capture_key"], "source_path": str(path),
                     "source_file_sha256": sha256(raw), "source_decoded_rgb_sha256": sha256(rgb.tobytes()),
                     "source_rgb_wh": [1024, 512], "source_supported_pixels": int(support.sum()), "renders": []}
        for side in SIZES:
            for ci, yaw in enumerate(YAW_DEGREES):
                rendered, valid, coords = render(rgb, support, side, yaw)
                name = f"q{ri}_yaw{yaw:03d}_{side}.png"
                mask_name = f"q{ri}_yaw{yaw:03d}_{side}_support.png"
                Image.fromarray(rendered).save(OUT / name)
                Image.fromarray((valid * 255).astype(np.uint8), mode="L").save(OUT / mask_name)
                sheets[side].paste(Image.fromarray(rendered), (ci * side, ri * side + 24))
                x, y, lon, lat = coords
                image_row["renders"].append({"size": side, "yaw_deg": yaw, "file": name,
                    "rgb_sha256": sha256(rendered.tobytes()), "support_file": mask_name,
                    "support_sha256": sha256(valid.tobytes()), "supported_pixels": int(valid.sum()),
                    "source_coordinate_bounds_xy": [float(x.min()), float(x.max()), float(y.min()), float(y.max())],
                    "source_angle_bounds_lon_lat_deg": [float(np.degrees(lon.min())), float(np.degrees(lon.max())),
                                                        float(np.degrees(lat.min())), float(np.degrees(lat.max()))]})
            # Positive np.roll shifts image content right; positive yaw retrieves it.
            base, _, _ = render(rgb, support, side, 0)
            for roll_px in (512, 256, 38):
                yaw = roll_px * 360 / rgb.shape[1]
                rolled = np.roll(rgb, roll_px, axis=1)
                compensated, _, _ = render(rolled, support, side, yaw)
                error = np.abs(base.astype(np.int16) - compensated.astype(np.int16))
                assert int(error.max()) <= 1, "matched known-roll conversion disagrees"
                row = {"capture_key": item["capture_key"], "size": side,
                    "known_roll_px": roll_px, "compensating_yaw_deg": yaw,
                    "matched_max_abs_rgb": int(error.max()), "matched_mean_abs_rgb": float(error.mean())}
                if roll_px == 256:
                    wrong, _, _ = render(rolled, support, side, -yaw)
                    neg_error = np.abs(base.astype(np.int16) - wrong.astype(np.int16))
                    assert float(neg_error.mean()) > 1, "wrong-sign 90-degree negative control unexpectedly matches"
                    row.update({"wrong_sign_yaw_deg": -yaw,
                        "wrong_sign_mean_abs_rgb": float(neg_error.mean()),
                        "wrong_sign_different_rgb_fraction": float(np.mean(np.any(base != wrong, axis=2)))})
                receipt["roll_controls"].append(row)
        high, _, _ = render(rgb, support, 256, 0)
        direct_low, _, _ = render(rgb, support, 128, 0)
        area_low = np.asarray(Image.fromarray(high).resize((128, 128), Image.Resampling.BOX))
        receipt.setdefault("resampling_checks", []).append({"capture_key": item["capture_key"],
            "high_size": 256, "low_size": 128, "prefilter": "Pillow BOX area average",
            "direct_low_vs_area_downsample_mean_abs_rgb": float(np.mean(np.abs(direct_low.astype(np.int16)-area_low.astype(np.int16)))),
            "direct_low_vs_area_downsample_max_abs_rgb": int(np.max(np.abs(direct_low.astype(np.int16)-area_low.astype(np.int16))))})
        receipt["images"].append(image_row)
    for side, sheet in sheets.items():
        draw = ImageDraw.Draw(sheet)
        draw.text((6, 5), "yaw 0             90             180             270", fill="black")
        sheet.save(OUT / f"contact_{side}.png")
    receipt["elapsed_seconds"] = time.monotonic() - started
    receipt["peak_rss_mib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    receipt["output_bytes_before_receipt"] = sum(p.stat().st_size for p in OUT.iterdir() if p.is_file())
    assert receipt["output_bytes_before_receipt"] < 20 * 1024 * 1024
    (OUT / "receipt.json").write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"out": str(OUT), "quartet": QUARTET_ID, "sources": len(selected),
                      "renders": sum(len(r["renders"]) for r in receipt["images"]),
                      "controls": len(receipt["roll_controls"]), "elapsed_s": receipt["elapsed_seconds"],
                      "peak_rss_mib": receipt["peak_rss_mib"],
                      "output_bytes": receipt["output_bytes_before_receipt"]}))


if __name__ == "__main__":
    main()
