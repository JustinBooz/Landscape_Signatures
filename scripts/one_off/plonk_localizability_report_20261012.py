#!/usr/bin/env python3
"""Build a local first-fit scientific review; JSON numerical artifacts remain authoritative.

``build_report(output_dir)`` reads SUMMARY.json, gallery_metrics.json and the
adapter's gallery.json, optionally joining support columns from gallery.parquet.
It references existing maps/<capture_id>.png and the catalog's original photo
URLs. No model inference, photo selection, network requests or publication occur.
CLI: ``python scripts/one_off/plonk_localizability_report_20261012.py OUTPUT_DIR``.
"""

from __future__ import annotations

import argparse
import html
import json
import math
from pathlib import Path
from urllib.parse import urljoin, urlsplit


DEFAULT_RADII_KM = (1.0, 5.0, 20.0, 50.0, 100.0)
SUPPORT_COLUMNS = (
    "capture_id", "capture_supported", "independent_support_eligible",
    "development_only", "identity_stratum", "source_code", "capture_track",
    "group_id", "capture_e", "capture_n",
)


def esc(value) -> str:
    return html.escape(str(value), quote=True)


def finite(value) -> bool:
    if value is None or isinstance(value, (bool, str, list, dict)):
        return False
    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError, OverflowError):
        return False


def number(value, digits=3) -> str:
    """Missing and nonfinite scores stay visibly unavailable, never zero."""
    if not finite(value):
        return "unavailable"
    value = float(value)
    if value == 0:
        return "0"
    if abs(value) >= 1e7 or abs(value) < 10 ** (-digits):
        return f"{value:.{digits}g}"
    return f"{value:,.{digits}f}".rstrip("0").rstrip(".")


def percent(value) -> str:
    return f"{number(100 * float(value), 1)}%" if finite(value) else "unavailable"


def label(key) -> str:
    return str(key).replace("_", " ")


def read_json(path: Path):
    return json.loads(path.read_text())


def identity_rows(records, name: str) -> dict[int, dict]:
    if not isinstance(records, list):
        raise ValueError(f"{name} must be a list of records")
    result = {}
    for row in records:
        if not isinstance(row, dict) or "capture_id" not in row:
            raise ValueError(f"{name} row has no capture_id")
        identifier = int(row["capture_id"])
        if identifier in result:
            raise ValueError(f"Duplicate capture_id {identifier} in {name}")
        result[identifier] = row
    return result


def public_url(value: str, public_base: str) -> str:
    value = str(value)
    url = urljoin(public_base.rstrip("/") + "/", value)
    if urlsplit(url).scheme not in ("http", "https"):
        raise ValueError("Photo URL must resolve to HTTP(S)")
    return url


def photo_html(photo: dict, public_base: str) -> str:
    identifier = int(photo["capture_id"])
    panorama = photo.get("panorama")
    if panorama:
        url = public_url(panorama["url"], public_base)
        return (
            f'<a class="photo-link" href="{esc(url)}" target="_blank" rel="noopener">'
            f'<img class="panorama" src="{esc(url)}" loading="lazy" '
            f'alt="Existing stitched panorama from capture {identifier}" '
            f'width="{int(panorama["width"])}" height="{int(panorama["height"])}"></a>'
        )
    thumb = photo.get("thumbnail")
    if not thumb:
        return '<p class="unavailable">Photograph unavailable in the supplied catalog.</p>'
    width, height = float(thumb["width"]), float(thumb["height"])
    sheet_width, sheet_height = float(thumb["sheet_width"]), float(thumb["sheet_height"])
    x, y = float(thumb["x"]), float(thumb["y"])
    if not all(math.isfinite(v) for v in (width, height, sheet_width, sheet_height, x, y)):
        raise ValueError(f"Nonfinite sprite geometry for {identifier}")
    if width <= 0 or height <= 0 or x < 0 or y < 0 or x + width > sheet_width or y + height > sheet_height:
        raise ValueError(f"Invalid sprite geometry for {identifier}")
    url = public_url(thumb["url"], public_base)
    # Percentages are relative to the crop's own width/height. Specifying both
    # dimensions retains the exact existing sprite region at any display size.
    style = (f"width:{100 * sheet_width / width:.10g}%;height:{100 * sheet_height / height:.10g}%;"
             f"left:{-100 * x / width:.10g}%;top:{-100 * y / height:.10g}%")
    return (
        f'<div class="sprite" style="aspect-ratio:{width:.10g}/{height:.10g};width:min(100%,calc(var(--visual-height) * {width / height:.10g}))">'
        f'<img src="{esc(url)}" loading="lazy" style="{style}" '
        f'alt="Catalog photograph of capture {identifier}"></div>'
    )


def readable(value) -> str:
    if value is None:
        return "unavailable"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, (int, float)):
        if isinstance(value, int):
            return f"{value:,}"
        return number(value, 6)
    return str(value)


def render_values(value, depth=0) -> str:
    """Keep every supplied summary field visible without assuming its schema."""
    if isinstance(value, dict):
        rows = []
        for key, item in value.items():
            rows.append(f'<tr><th scope="row">{esc(label(key))}</th><td>{render_values(item, depth + 1)}</td></tr>')
        return '<div class="table-wrap"><table class="facts"><tbody>' + "".join(rows) + '</tbody></table></div>'
    if isinstance(value, list):
        if not value:
            return '<span class="muted">No entries supplied.</span>'
        if all(not isinstance(item, (list, dict)) for item in value):
            return esc(", ".join(readable(item) for item in value))
        if all(isinstance(item, dict) for item in value):
            keys = list(dict.fromkeys(key for item in value for key in item))
            head = "".join(f'<th scope="col">{esc(label(key))}</th>' for key in keys)
            body = "".join('<tr>' + "".join(f'<td>{render_values(item.get(key), depth + 1)}</td>' for key in keys) + '</tr>' for item in value)
            return f'<div class="table-wrap"><table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>'
        return '<ol>' + "".join(f'<li>{render_values(item, depth + 1)}</li>' for item in value) + '</ol>'
    return esc(readable(value))


def curve_html(metrics: dict, capture_id: int) -> str:
    probabilities = metrics.get("pair_distance_exceedance") or []
    radii = metrics.get("pair_distance_radii_km", list(DEFAULT_RADII_KM))
    if not isinstance(probabilities, list) or not isinstance(radii, (list, tuple)) or len(probabilities) != len(radii):
        return '<p class="unavailable">Pair-distance curve unavailable.</p>'
    valid = [(float(r), float(p)) for r, p in zip(radii, probabilities)
             if finite(r) and float(r) > 0 and finite(p) and 0 <= float(p) <= 1]
    if not valid:
        return '<p class="unavailable">Pair-distance curve unavailable.</p>'
    logs = [math.log10(r) for r, _ in valid]
    low, high = min(logs), max(logs)
    if high == low:
        low, high = low - 0.5, high + 0.5
    def xy(radius, probability):
        return (44 + 430 * (math.log10(float(radius)) - low) / (high - low), 145 - 118 * float(probability))
    pieces = []
    for prob, text in ((0, "0%"), (0.5, "50%"), (1, "100%")):
        y = 145 - 118 * prob
        pieces.append(f'<line x1="44" y1="{y}" x2="474" y2="{y}" class="grid"/><text x="36" y="{y + 4}" text-anchor="end">{text}</text>')
    previous = None
    for index, (radius, probability) in enumerate(zip(radii, probabilities)):
        if not (finite(radius) and float(radius) > 0 and finite(probability) and 0 <= float(probability) <= 1):
            previous = None
            continue
        x, y = xy(radius, probability)
        if previous is not None:
            pieces.append(f'<line x1="{previous[0]:.3f}" y1="{previous[1]:.3f}" x2="{x:.3f}" y2="{y:.3f}" class="curve-line"/>')
        pieces.append(f'<circle cx="{x:.3f}" cy="{y:.3f}" r="3" class="curve-dot"/>')
        pieces.append(f'<text x="{x:.3f}" y="164" text-anchor="middle">{esc(number(radius, 1))}</text>')
        intervals = metrics.get("pair_distance_exceedance_interval95")
        if isinstance(intervals, list) and index < len(intervals) and isinstance(intervals[index], list) and len(intervals[index]) == 2 and all(finite(v) for v in intervals[index]):
            low_y, high_y = xy(radius, intervals[index][1])[1], xy(radius, intervals[index][0])[1]
            pieces.append(f'<line x1="{x:.3f}" y1="{low_y:.3f}" x2="{x:.3f}" y2="{high_y:.3f}" class="error-bar"/>')
        previous = (x, y)
    body = "".join(pieces)
    table = "".join(f'<tr><th scope="row">{esc(number(r, 1))} km</th><td>{esc(percent(p))}</td></tr>' for r, p in zip(radii, probabilities))
    return (
        f'<svg class="pair-curve" viewBox="0 0 510 192" role="img" aria-labelledby="curve-title-{capture_id}">'
        f'<title id="curve-title-{capture_id}">Probability that two independent posterior locations for capture {capture_id} are farther apart than each radius</title>'
        f'{body}<text x="259" y="188" text-anchor="middle">Distance threshold in km, logarithmic scale</text></svg>'
        f'<details class="curve-values"><summary>Curve values</summary><table><tbody>{table}</tbody></table></details>'
    )


def support_metadata(path: Path) -> dict[int, dict]:
    if not path.exists():
        return {}
    try:
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise RuntimeError("gallery.parquet exists; pyarrow is required to preserve its support metadata") from exc
    columns = set(pq.read_schema(path).names)
    records = pq.read_table(path, columns=[key for key in SUPPORT_COLUMNS if key in columns]).to_pylist()
    return identity_rows(records, "gallery.parquet")


def score(label_text: str, value, suffix="", note="") -> str:
    return f'<div class="score"><dt>{esc(label_text)}</dt><dd>{esc(number(value))}{esc(suffix) if finite(value) else ""}</dd><span>{esc(note)}</span></div>'


def confirmation_overview(summary: dict) -> str:
    """Lead with recorded full-cohort outcomes; never promote finite-only subsets."""
    confirmation = summary.get("confirmation", {})
    if not isinstance(confirmation, dict):
        confirmation = {}
    verified = confirmation.get("verified_acquisition", {})
    if not isinstance(verified, dict):
        verified = {}
    gain = verified.get("mean_density_gain_nats")
    interval = verified.get("verified_group_bootstrap_gain_interval95")
    interval_note = "Image-conditioned density gain over the image-free geographic prior"
    if isinstance(interval, list) and len(interval) == 2:
        interval_note += f"; group-bootstrap 95% interval: {number(interval[0])} to {number(interval[1])} nats"
    coverage = verified.get("credible_region_coverage", {})
    if not isinstance(coverage, dict):
        coverage = {}
    cards = (
        score("Verified-acquisition captures", verified.get("captures"), "", "Only records with verified acquisition eligibility")
        + score("Successfully evaluated", verified.get("finite"), "", f"Failed or unavailable: {readable(verified.get('failed'))}")
        + score("Mean predictive gain", gain, " nats", interval_note)
        + score("Observed 90% region coverage", 100 * float(coverage["0.9"]) if finite(coverage.get("0.9")) else None, "%", "Nominal target: 90% of true capture locations")
    )
    coverage_rows = ''.join(
        f'<tr><th scope="row">{esc(percent(float(level)))}</th><td>{esc(percent(value))}</td></tr>'
        for level, value in coverage.items() if finite_key(level)
    )
    coverage_table = (
        '<div class="table-wrap"><table><thead><tr><th scope="col">Nominal credible-region mass</th>'
        '<th scope="col">Observed coverage, verified acquisitions</th></tr></thead>'
        f'<tbody>{coverage_rows}</tbody></table></div>' if coverage_rows else ''
    )
    complete = verified.get("complete")
    completeness = "unavailable" if complete is None else ("complete" if complete else "incomplete")
    return (
        '<h3>Confirmation on verified acquisitions</h3>'
        f'<p class="muted">Evaluation completeness: {completeness}. This status describes result availability, not predictive success.</p>'
        f'<dl class="score-grid overview-grid">{cards}</dl>{coverage_table}'
        '<p class="note">A positive density gain means the observed visual profile improved prediction over the photographed-location prior on the recorded cohort. Coverage checks whether the stated probability regions contain the true capture location as often as claimed. Neither result establishes human landscape meaning.</p>'
        f'<details><summary>All-capture, source and verification diagnostics</summary>{render_values(confirmation)}</details>'
    )


def finite_key(value) -> bool:
    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError):
        return False


def capture_html(photo: dict, metrics: dict, metadata: dict, output: Path, public_base: str) -> str:
    capture_id = int(photo["capture_id"])
    merged = dict(metadata, **metrics)
    source = photo.get("source", "unavailable")
    source_code = merged.get("source_code")
    inside = metrics.get("inside_fraction")
    outside = metrics.get("outside_fraction")
    if not finite(outside) and finite(inside):
        outside = 1 - float(inside)
    entropy = metrics.get("entropy_bits")
    localizability = metrics.get("localizability_bits")
    if not finite(localizability) and finite(entropy):
        localizability = -float(entropy)
    entropy_note = ""
    if finite(metrics.get("entropy_se_bits")):
        entropy_note = f"MC standard error: {number(metrics['entropy_se_bits'])} bits"
    markers = [f"Source: {source}"]
    if source_code is not None:
        markers.append(f"Source code: {readable(source_code)}")
    markers.extend([
        f"Capture supported: {readable(merged.get('capture_supported'))}",
        f"Verified acquisition eligibility: {readable(merged.get('independent_support_eligible'))}",
        f"Development only: {readable(merged.get('development_only'))}",
        f"Image identity: {photo.get('identity_status', 'unavailable')}",
    ])
    badges = "".join(f'<span>{esc(marker)}</span>' for marker in markers)
    map_path = output / "maps" / f"{capture_id}.png"
    if map_path.exists():
        map_html = f'<a href="maps/{capture_id}.png"><img class="map" src="maps/{capture_id}.png" loading="lazy" alt="Computed geographic posterior for capture {capture_id}"></a>'
    else:
        map_html = '<p class="unavailable">Posterior map not yet rendered.</p>'
    scores = (
        score("Geographic entropy H", entropy, " bits", entropy_note)
        + score("Effective area", metrics.get("effective_area_km2"), " km²", "Area of a uniform density with the same entropy")
        + score("Localizability, −H", localizability, " bits", "Higher means more concentrated; depends on the declared km² units")
        + score("Raw mass outside Switzerland", 100 * float(outside) if finite(outside) else None, "%", "Before national-polygon conditioning")
        + score("HPD mass at true capture", metrics.get("hpd_mass_at_truth"), "", "Posterior mass at density at least as high as the truth")
    )
    easting = merged.get("capture_e", photo.get("e"))
    northing = merged.get("capture_n", photo.get("n"))
    identity = photo.get("identity_status")
    identity_note = (
        "The catalog records equivalent corrected imagery, not byte-identical original embedding pixels."
        if identity == "equivalent_not_identical" else
        "Image identity status is supplied by the existing catalog."
    )
    photo_note = "Existing four-view stitched panorama; orientation is not guaranteed to face north." if photo.get("panorama") else "Existing catalog view from this capture."
    return (
        f'<article class="capture" id="capture-{capture_id}" data-capture-id="{capture_id}">'
        f'<header><h3>Capture {capture_id}</h3><p class="coordinates">EPSG:2056 · E {esc(number(easting, 2))} · N {esc(number(northing, 2))}</p></header>'
        f'<div class="markers">{badges}</div><div class="comparison">'
        f'<figure><div class="visual photo-visual">{photo_html(photo, public_base)}</div><figcaption>{esc(photo_note)} {esc(identity_note)}</figcaption></figure>'
        f'<figure><div class="visual">{map_html}</div><figcaption>Model-derived geographic distribution. Read probability and location markers from the supplied map legend.</figcaption></figure></div>'
        f'<dl class="score-grid">{scores}</dl><div class="curve-panel"><div><h4>How far apart are plausible locations?</h4>'
        '<p>Two independent locations are drawn from the Swiss-conditioned posterior. The curve shows the probability that their separation exceeds each distance. Distant alternatives can remain even when entropy is low.</p>'
        f'<p>Metric status: <strong>{esc(readable(metrics.get("status")))}</strong>. Accepted samples: {esc(readable(metrics.get("n_accepted")))}; draws: {esc(readable(metrics.get("n_draws")))}.</p></div>'
        f'<div>{curve_html(metrics, capture_id)}</div></div>'
        f'<details><summary>Capture metrics and support record</summary>{render_values(merged)}</details></article>'
    )


CSS = """
:root{color-scheme:dark;font-family:Arial,Helvetica,sans-serif;background:#080909;color:#eceeed;font-size:15px;line-height:1.5}
*{box-sizing:border-box}body{margin:0}main{max-width:1480px;margin:auto;padding:48px 38px 80px}h1,h2,h3,h4,p{margin:0 0 14px}h1{font-size:clamp(30px,4vw,58px);line-height:1.03;font-weight:500;letter-spacing:-1.7px;max-width:1050px}h2{font-size:25px;font-weight:500}h3{font-size:22px;font-weight:500}h4{font-size:17px;font-weight:500}.eyebrow{font-size:12px;text-transform:uppercase;letter-spacing:1.5px;color:#c6d8c9;margin-bottom:20px}.intro{max-width:1020px;color:#c4cbc7;font-size:17px}.status{border:1px solid #3c5447;background:#101813;padding:16px 20px;margin:24px 0;color:#dbefdf}.status strong{font-weight:600}a{color:#c4e6cc;text-decoration-thickness:1px;text-underline-offset:3px}section{margin-top:46px}.note{border-left:2px solid #8fa899;padding:1px 0 1px 16px;max-width:1140px;color:#bec8c1}.muted,.coordinates,figcaption{color:#9faaA3}.coordinates{font-size:13px;font-variant-numeric:tabular-nums}.capture{border-top:1px solid #536058;padding-top:28px;margin-top:40px}.capture header{display:flex;align-items:baseline;justify-content:space-between;gap:20px}.markers{display:flex;flex-wrap:wrap;gap:7px;margin:4px 0 20px}.markers span{font-size:11px;padding:4px 8px;border:1px solid #35433b;border-radius:2px;color:#c7d2ca}.comparison{display:grid;grid-template-columns:1fr 1fr;gap:24px}figure{margin:0;min-width:0}.visual{--visual-height:430px;height:var(--visual-height);display:flex;align-items:center;justify-content:center;background:#111513;border:1px solid #29332d;overflow:hidden}.visual>a{display:block;max-width:100%;max-height:100%;line-height:0}.map{display:block;max-width:100%;max-height:428px;object-fit:contain}.photo-visual .sprite{position:relative;overflow:hidden;height:auto;max-width:100%}.sprite img{position:absolute;max-width:none}.panorama{display:block;width:100%;height:auto;max-height:428px;object-fit:contain}figcaption{font-size:12px;margin-top:9px;min-height:36px}.score-grid{display:grid;grid-template-columns:repeat(5,1fr);gap:18px;margin:24px 0}.overview-grid{grid-template-columns:repeat(4,1fr)}.score{border-top:1px solid #35433b;padding-top:12px}.score dt{font-size:12px;color:#b6c4ba}.score dd{font-size:24px;line-height:1.3;margin:8px 0;font-variant-numeric:tabular-nums;overflow-wrap:anywhere}.score span{display:block;color:#8e9f94;font-size:11px}.curve-panel{display:grid;grid-template-columns:1fr 1fr;gap:30px;margin:24px 0;color:#b5c2b8}.curve-panel p{font-size:13px;max-width:530px}.pair-curve{width:100%;max-width:620px;height:auto}.pair-curve text{fill:#acb8b0;font-family:Arial,Helvetica,sans-serif;font-size:11px}.grid{stroke:#354239;stroke-width:1}.curve-line{stroke:#bee8cb;stroke-width:2;fill:none}.curve-dot{fill:#d9f4e1}.error-bar{stroke:#7baa88;stroke-width:1}.table-wrap{overflow-x:auto;max-width:100%}table{border-collapse:collapse;width:100%;font-size:12px;margin:5px 0 12px}th,td{text-align:left;vertical-align:top;padding:8px 10px;border-bottom:1px solid #2b372f;overflow-wrap:anywhere}th{font-weight:400;color:#a7b6ac}td{color:#d7dfda;font-variant-numeric:tabular-nums}.facts>tbody>tr>th{width:29%;min-width:130px}details{border-top:1px solid #2d3931;margin:12px 0;padding:12px 0}summary{cursor:pointer;color:#c3d9cb;font-size:13px}details>div{margin-top:12px}.curve-values{border:0;padding:0;margin:0}.unavailable{color:#aab4ad;padding:24px;text-align:center}.provenance{display:flex;gap:14px;flex-wrap:wrap;font-size:13px}footer{border-top:1px solid #37473d;margin-top:60px;padding-top:20px;color:#8e9f94;font-size:12px}
@media(max-width:900px){main{padding:28px 18px 50px}.comparison,.curve-panel{grid-template-columns:1fr}.visual{--visual-height:360px}.map,.panorama{max-height:358px}.score-grid{grid-template-columns:repeat(2,1fr)}.capture header{display:block}.coordinates{margin-top:-4px}.facts>tbody>tr>th{min-width:95px}.score dd{font-size:23px}}@media print{details{display:block}main{padding:0}.capture{break-inside:avoid}}
"""


def build_report(output_dir: str | Path, *, public_base="https://landscape-signatures.com") -> Path:
    """Write output_dir/index.html from supplied results, retaining all gallery rows."""
    output = Path(output_dir)
    summary = read_json(output / "SUMMARY.json")
    if not isinstance(summary, dict):
        raise ValueError("SUMMARY.json must be an object")
    catalog = read_json(output / "gallery.json")
    photos = identity_rows(catalog["records"], "gallery.json")
    metrics = identity_rows(read_json(output / "gallery_metrics.json"), "gallery_metrics.json")
    unexpected = set(metrics) - set(photos)
    if unexpected:
        raise ValueError(f"Metrics without exact catalog photographs: {sorted(unexpected)}")
    metadata = support_metadata(output / "gallery.parquet")
    status = summary.get("status", "No run status supplied")
    conclusion = summary.get("conclusion", summary.get("interpretation"))
    if isinstance(conclusion, (dict, list)):
        conclusion = None
    lead = f'<div class="status"><strong>Reported run status:</strong> {esc(readable(status))}'
    if conclusion is not None:
        lead += f'<p>{esc(conclusion)}</p>'
    lead += '</div>'
    representation = summary.get("representation", "Representation description unavailable in the supplied summary.")
    choices = summary.get("model_choices", summary.get("chosen_model"))
    choices_html = render_values(choices) if choices is not None else '<p class="muted">Model choice unavailable.</p>'
    limitations = [summary.get(key) for key in ("scientific_scope", "remaining", "warning", "limitations")]
    limitations = [item for item in limitations if item is not None]
    limitations_html = ''.join(f'<div>{render_values(item)}</div>' for item in limitations)
    summary_parts = []
    prominent = {"status", "conclusion", "interpretation", "representation", "model_choices", "chosen_model", "confirmation", "scientific_scope", "remaining", "warning", "limitations", "training"}
    for key, item in summary.items():
        if key not in prominent:
            summary_parts.append(f'<details><summary>{esc(label(key))}</summary>{render_values(item)}</details>')
    if "training" in summary:
        summary_parts.insert(0, '<details><summary>Training runs and epoch histories</summary><p>Complete per-model learning histories remain in the <a href="SUMMARY.json">numerical summary JSON</a>. The selected model does not by itself establish that the capacity or training budget was sufficient.</p></details>')
    selection_file = output / "SELECTION.json"
    selection_html = ''
    if selection_file.exists():
        selection_html = f'<details><summary>Training, tuning and confirmation cohort record</summary>{render_values(read_json(selection_file))}</details>'
    meta = catalog.get("meta", {})
    caveats = [catalog.get("scope"), meta.get("selection"), meta.get("display"), meta.get("identity_status")]
    caveats = [str(value) for value in caveats if value]
    cards = ''.join(capture_html(photo, metrics.get(identifier, {"capture_id": identifier, "status": "metrics unavailable"}), metadata.get(identifier, {}), output, public_base)
                    for identifier, photo in photos.items())
    available = ("SUMMARY.json", "CONFIRMATION.json", "FROZEN_CHOICES.json", "FIT_PLAN.json", "MODEL_SELECTION.json", "gallery_metrics.json", "gallery.json", "gallery.parquet", "SELECTION.json", "PREPARED.json", "IDENTITY.json")
    provenance = ''.join(f'<a href="{esc(name)}">{esc(name)}</a>' for name in available if (output / name).exists())
    content = f'''<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Conditional geographic localizability · first-fit review</title><style>{CSS}</style></head>
<body><main><header><p class="eyebrow">Swiss Landscape Signatures · Local scientific review</p>
<h1>How much does a photograph narrow down where it could have been taken?</h1>
<p class="intro">A continuous probability distribution over geographic location, conditioned on the observed landscape representation. These are first-fit computational results. They do not establish correspondence to human judgments of landscape identity or similarity.</p></header>
{lead}<section aria-labelledby="results-title"><h2 id="results-title">What this fit measures</h2>
<p>{esc(representation)}</p><p class="note">The values below come directly from the run summary. Numerical JSON artifacts are authoritative. Human correspondence remains unvalidated.</p>
<h3>Selected density models</h3>{choices_html}{confirmation_overview(summary)}
<h3>Scope and remaining limitations</h3><div class="note">{limitations_html if limitations_html else '<p>No further limitations were supplied in the summary.</p>'}</div>
{selection_html}</section>
<section aria-labelledby="reading-title"><h2 id="reading-title">Reading the distributions</h2>
<p class="note">Entropy is measured in bits using density per km². Effective area is 2<sup>H</sup> km²; localizability is −H. The displayed national posterior conditions the fitted planar density on Switzerland. Raw outside-country mass remains visible. Monte Carlo error describes numerical estimation, not uncertainty from training, acquisition or population sampling. A narrow posterior can still be wrong; likelihood and credible-region coverage must be read alongside concentration.</p></section>
<section aria-labelledby="gallery-title"><h2 id="gallery-title">Exact-capture photographic illustrations</h2>
<p>{len(photos):,} supplied captures; {len(metrics):,} supplied metric records. Order follows the adapter catalog and is not a model ranking.</p>
<div class="note">{''.join(f'<p>{esc(value)}</p>' for value in caveats)}
<p>Full photographs provide context. Their display does not imply that masked or excluded image pixels entered the representation. Only captures explicitly marked as eligible support the verified acquisition comparison; nominal provider groups alone do not establish acquisition independence.</p></div>
{cards}</section><section aria-labelledby="provenance-title"><h2 id="provenance-title">Numerical artifacts and provenance</h2>
<p class="provenance">{provenance}</p>{''.join(summary_parts)}<p class="muted">Posterior maps are local files. Catalog photographs load from the existing public image URLs and need network access. This report performs no publication.</p></section>
<footer>Local review generated from supplied computation and catalog records. No place names, expected-place examples or geographic classes are inferred for this page.</footer>
</main></body></html>'''
    target = output / "index.html"
    temporary = output / "index.html.tmp"
    temporary.write_text(content)
    temporary.replace(target)
    return target


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--public-base", default="https://landscape-signatures.com")
    args = parser.parse_args()
    print(build_report(args.output_dir, public_base=args.public_base))


if __name__ == "__main__":
    main()
