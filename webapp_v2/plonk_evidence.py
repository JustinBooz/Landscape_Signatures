"""Package the bounded density fit's public evidence, without training artifacts.

``package_plonk_evidence(stage, fit_path)`` writes only
``stage/atlas/plonk_field/evidence``. It curates the computed results and exact
capture maps into a public explanation, excluding internal training histories
and filesystem paths. Photographs remain served under /atlas/. No inference,
network access, full-site build or publication.
"""
from __future__ import annotations

import hashlib
import html
import json
import math
from pathlib import Path
import re
import shutil
import tempfile


BASE = "/atlas/plonk_field/evidence/"
SCHEMA = "conditional-geography-public-evidence-v1"
JSON_ALLOWLIST = (
    "SUMMARY.json", "CONFIRMATION.json", "FROZEN_CHOICES.json", "FIT_PLAN.json",
    "MODEL_SELECTION.json", "SELECTION.json", "gallery.json", "gallery_metrics.json",
)
HOST_PATH = re.compile(r"(?<![:\w])/(?:home|media|mnt|tmp|root|data|var)/[^\s<>\"']+")
PRIVATE_KEYS = {"local_thumbnail", "best_checkpoint", "last_checkpoint"}
SITE = "https://landscape-signatures.com"


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def _public_value(value):
    """Retain numerical provenance while removing host layout and private locators."""
    if isinstance(value, dict):
        return {key: _public_value(item) for key, item in value.items()
                if key not in PRIVATE_KEYS}
    if isinstance(value, list):
        return [_public_value(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, str):
        if value.startswith(("/home/", "/media/", "/mnt/", "/tmp/", "/root/", "/data/", "/var/")):
            return Path(value).name
        return HOST_PATH.sub(lambda match: Path(match.group()).name, value).replace(SITE + "/atlas/", "/atlas/")
    return value


def _evidence_facts(summary):
    confirmation = summary["confirmation"]
    all_captures = confirmation["all_captures"]
    verified = confirmation["verified_acquisition"]
    for record in (all_captures, verified):
        if record.get("complete") is not True or record.get("captures", 0) <= 0:
            raise ValueError("A completed confirmation result is required for this evidence package")
        if record.get("finite") != record["captures"] or record.get("failed") != 0:
            raise ValueError("Confirmation completeness and finite-result counts disagree")
        for value in (record["mean_density_gain_nats"], record["credible_region_coverage"]["0.9"]):
            if not math.isfinite(float(value)):
                raise ValueError("Confirmation gain or coverage is unavailable")
    capacity = {}
    for kind in ("prior", "conditional"):
        candidates = summary["selection"][kind]
        successful = [record for record in candidates if record.get("mean_nll") is not None]
        if not successful:
            raise ValueError(f"No evaluable {kind} selection candidates")
        best = min(successful, key=lambda record: record["mean_nll"])
        chosen = int(summary["model_choices"][kind]["components"])
        if chosen != int(best["components"]):
            raise ValueError(f"Selected {kind} does not match the strongest tested candidate")
        tested = sorted({int(record["components"]) for record in candidates})
        capacity[kind] = dict(chosen_components=chosen, tested_components=tested,
                              at_tested_upper_bound=chosen == max(tested))
    return dict(
        confirmation_captures=int(all_captures["captures"]),
        confirmation_finite=int(all_captures["finite"]),
        all_capture_gain_nats=float(all_captures["mean_density_gain_nats"]),
        nominal_credible_mass=0.9,
        all_capture_observed_coverage=float(all_captures["credible_region_coverage"]["0.9"]),
        verified_acquisition_captures=int(verified["captures"]),
        verified_acquisition_gain_nats=float(verified["mean_density_gain_nats"]),
        verified_acquisition_observed_coverage=float(verified["credible_region_coverage"]["0.9"]),
        capacity=capacity,
        meaning="Held-out geographic prediction conditional on the frozen visual representation; human landscape correspondence remains unvalidated.",
    )


def _headline(facts):
    coverage = facts["all_capture_observed_coverage"]
    calibration = (
        "The nominal regions under-cover the held-out locations; probability calibration remains imperfect."
        if coverage < 0.9 else
        "This observed coverage is one diagnostic; it does not by itself certify probability calibration."
    )
    capacities = facts["capacity"]
    if all(record["at_tested_upper_bound"] for record in capacities.values()):
        chosen = [record["chosen_components"] for record in capacities.values()]
        if len(set(chosen)) == 1:
            capacity_text = f"Both selected models use {chosen[0]} components, the largest capacity tested."
        else:
            capacity_text = "Both selected models are at their largest tested capacity."
        capacity_text += " Adequate capacity has not been established; the component counts are numerical choices, not landscape classes."
    else:
        capacity_text = "Model capacity was selected within a bounded numerical ladder; this does not establish a natural number of landscape classes."
    return f'''<section class="public-fit-evidence" aria-labelledby="fit-evidence-title" style="margin:24px 0 40px;border:1px solid #52695a;padding:24px;background:#0d1410">
<p><a href="/#/atlas">Return to the landscape map</a> · <a href="#gallery-title">Inspect the exact-capture examples</a></p>
<h2 id="fit-evidence-title">What the held-out test establishes, and what remains uncertain</h2>
<p>All <strong>{facts['confirmation_finite']:,} of {facts['confirmation_captures']:,}</strong> in-domain confirmation captures have finite results. The visual model gains <strong>{facts['all_capture_gain_nats']:+.2f} nats</strong> of mean log density over the strongest image-free geographic prior tested. This is evidence that the visual profile helps predict location in the sampled geography.</p>
<p>The nominal <strong>90%</strong> probability regions contain <strong>{100 * coverage:.1f}%</strong> of held-out capture locations. {calibration}</p>
<p>The verified-acquisition subset contains {facts['verified_acquisition_captures']:,} captures: gain {facts['verified_acquisition_gain_nats']:+.2f} nats and 90% region coverage {100 * facts['verified_acquisition_observed_coverage']:.1f}%. Only that eligible subset supports the independent-acquisition reading.</p>
<p><strong>{html.escape(capacity_text)}</strong></p>
<p>These computational results do not establish human judgments of landscape identity, geographic uniqueness or temporal homogenization. A concentrated posterior can still be wrong. The examples below preserve source, image-identity and selection limitations.</p>
<p><a href="SUMMARY.json">Numerical fit summary</a> · <a href="EVIDENCE.json">Package provenance and concise evidence</a></p>
</section>'''


def package_plonk_evidence(stage, fit_path):
    """Publish exact source figures with a short, explicitly curated public record."""
    import importlib.util
    source, stage = Path(fit_path), Path(stage)
    summary = json.loads((source / "SUMMARY.json").read_text())
    facts = _evidence_facts(summary)
    catalog = json.loads((source / "gallery.json").read_text())["records"]
    metrics = json.loads((source / "gallery_metrics.json").read_text())
    photos = {int(p["capture_id"]): p for p in catalog}
    if len(photos) != len(catalog) or len({int(m["capture_id"]) for m in metrics}) != len(metrics):
        raise ValueError("Duplicate exact-capture identity")
    if not all(int(m["capture_id"]) in photos for m in metrics):
        raise ValueError("A probability result lacks its photograph identity")
    if len(catalog) - len(metrics) != int(summary['boundary']['gallery_excluded']):
        raise ValueError('Missing gallery results are not accounted for by the national boundary')
    helper_path = Path(__file__).resolve().parents[1] / "scripts/one_off/plonk_localizability_report_20261012.py"
    spec = importlib.util.spec_from_file_location("_plonk_public_render_helpers", helper_path)
    helper = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(helper)
    labels = ["Google", "Mapillary panoramas", "Mapillary Swiss panoramas", "Apple", "Wikimedia Commons", "Flickr", "Mapillary sequences", "Mapillary expansion"]
    target = stage / "atlas/plonk_field/evidence"
    if target.exists() and any(target.iterdir()):
        previous = target / "EVIDENCE.json"
        if not previous.exists() or json.loads(previous.read_text()).get("schema") != SCHEMA:
            raise ValueError("Refusing to replace unrecognized public evidence")
    target.parent.mkdir(parents=True, exist_ok=True)
    public_rows, cards = [], []
    with tempfile.TemporaryDirectory(prefix=".plonk-evidence-", dir=target.parent) as temporary:
        work = Path(temporary)
        (work / "maps").mkdir()
        for m in metrics:
            ident = int(m["capture_id"])
            photo = photos[ident]
            relative = f"maps/{ident}.png"
            if not (source / relative).is_file():
                raise ValueError(f"Missing exact source probability map for {ident}")
            shutil.copyfile(source / relative, work / relative)
            # Explicit fields, never full internal dictionaries or training histories.
            record = {key: m.get(key) for key in (
                "capture_id", "entropy_bits", "entropy_se_bits", "effective_area_km2",
                "inside_fraction", "hpd_mass_at_truth", "pair_distance_exceedance",
                "pair_distance_exceedance_interval95", "n_independent_pairs", "status")}
            record.update(e=photo["e"], n=photo["n"], source=photo["source"],
                          image_uid=photo["image_uid"], identity_status=photo.get("identity_status"),
                          map=relative, map_sha256=_sha(source / relative))
            public_rows.append(record)
            source_label = labels[int(m["source_code"])]
            identity = "The catalog records equivalent corrected imagery, rather than identical source pixels." if photo.get("identity_status") == "equivalent_not_identical" else "The image is linked to this exact recorded capture."
            atlas = f"/#/atlas?e={photo['e']:.1f}&n={photo['n']:.1f}&width=15&layers=imagery,current-resemblance"
            pair50 = m["pair_distance_exceedance"][3]
            cards.append(f'''<article id="capture-{ident}">
<header><h3>Illustration {len(cards)+1:02d} · {html.escape(source_label)}</h3><a href="{atlas}">Open this location in the Atlas ↗</a></header>
<div class="comparison"><figure><div class="visual photo-visual">{helper.photo_html(photo, SITE)}</div><figcaption>Photograph from the recorded capture. {identity} Full images retain context outside the analysis mask.</figcaption></figure>
<figure><a href="{relative}"><img class="map" src="{relative}" loading="lazy" alt="Computed geographic probability for capture {ident}; cyan cross marks its actual location"></a><figcaption>Brighter areas are more probable. The cyan cross is the recorded location; the colour scale is shown on each map.</figcaption></figure></div>
<dl class="scores"><div><dt>Effective geographic area</dt><dd>{m['effective_area_km2']:,.0f} km²</dd></div><div><dt>Geographic uncertainty</dt><dd>{m['entropy_bits']:.2f} bits</dd></div><div><dt>Chance two plausible locations are over 50 km apart</dt><dd>{100*pair50:.0f}%</dd></div></dl>
<details><summary>Geographic alternatives and measurement details</summary><p>Two independent locations drawn from this photograph's probability distribution can be close together or far apart. This curve distinguishes separated alternatives that a single effective-area number cannot describe.</p>{helper.curve_html(m, ident)}<p>Numerical sampling error in entropy: {m['entropy_se_bits']:.3f} bits (one standard error). This is calculation precision, not certainty about the model. Capture {ident}; E {photo['e']:,.1f}, N {photo['n']:,.1f} in Swiss coordinates.</p></details></article>''')
        confirmation = summary["confirmation"]
        fields = ("captures", "finite", "groups", "failed", "mean_nll_km2", "prior_mean_nll_km2",
                  "mean_density_gain_nats", "verified_group_bootstrap_gain_interval95", "credible_region_coverage")
        clean_confirmation = {
            name: {key: record.get(key) for key in fields}
            for name, record in confirmation.items() if name in ("all_captures", "verified_acquisition")}
        public = dict(schema=SCHEMA, facts=facts, confirmation=clean_confirmation,
                      model_choices=summary["model_choices"], domain_area_km2=summary["boundary"]["area_km2"],
                      examples=public_rows, selected_illustrations=len(catalog), in_domain_illustrations=len(metrics),
                      selection="Illustrations were selected from the existing photo catalog before inspecting this model's scores. Availability-limited examples, not a representative sample or selected success cases.",
                      scope="Held-out capture groups in sampled Swiss geography, conditional on the frozen visual representation. Verified acquisition results are limited to the eligible Mapillary subset. This is not a test of generalization to an entirely new region or image provider.")
        _json(work / "RESULTS.json", _public_value(public))
        coverage_rows = "".join(f"<tr><td>{100*float(level):.0f}%</td><td>{100*value:.1f}%</td><td>{100*confirmation['verified_acquisition']['credible_region_coverage'][level]:.1f}%</td></tr>" for level,value in confirmation["all_captures"]["credible_region_coverage"].items())
        css = helper.CSS + """@font-face{font-family:Areal;src:url('/assets/fonts/Areal.woff2')}html,body,:root{background:#000;color:#eee;font-family:Areal,Arial,sans-serif}.pair-curve text{font-family:Areal,Arial,sans-serif}.visual{background:#000;border-color:#333}.intro{max-width:850px}.comparison{align-items:center}.comparison .map{max-height:none;width:100%;height:auto}.scores{display:grid;grid-template-columns:repeat(3,1fr);gap:24px}.scores>div{border-top:1px solid #444;padding-top:12px}.scores dt{font-size:13px;color:#aaa}.scores dd{margin:10px 0;font-size:27px}article{padding:34px 0;border-top:1px solid #555;margin-top:36px}article>header{display:flex;justify-content:space-between;gap:20px;align-items:baseline}article>header a{font-size:13px}.lede{font-size:21px;line-height:1.45;max-width:900px}.reading{max-width:1000px}.pair-curve{display:block;max-width:560px}.table-wrap{max-width:720px}.tag{color:#e0c574}nav{margin-bottom:40px}article figcaption{min-height:0}@media(max-width:700px){.scores{grid-template-columns:1fr}article>header{display:block}.scores dd{font-size:24px}}"""
        page = f'''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Geographic specificity · Swiss Landscape Signatures</title><style>{css}</style></head><body><main>
<nav><a href="/#/atlas?layers=imagery,current-resemblance">← Explore the map</a></nav>
<header><p class="eyebrow">Swiss Landscape Signatures · <span class="tag">Experimental measurement</span></p><h1>How much does appearance narrow down a place?</h1><p class="lede">A photograph can suggest one part of Switzerland, several distant places, or much of the country. Our computer vision model turns these alternatives into a geographic probability distribution.</p></header>
<section class="reading"><h2>From a visual profile to possible locations</h2><p>The model uses all 2,112 coordinates of each capture's frozen visual profile. Its location and image provider are not inputs. We measure how concentrated its possible locations are: lower geographic uncertainty suggests greater specificity; greater uncertainty suggests geographic interchangeability.</p><p><strong>Effective geographic area</strong> is the area of a uniform distribution with the same uncertainty. It is not a search radius or a boundary around the photograph. Several small, distant pockets can have the same effective area as one compact pocket.</p></section>
<section><h2>Useful evidence, with imperfect confidence</h2><p class="lede">The visual profile improves geographic prediction, but its probability regions are too confident.</p><dl class="scores"><div><dt>Held-out captures evaluated</dt><dd>{facts['confirmation_captures']:,}</dd></div><div><dt>True locations inside nominal 90% regions</dt><dd>{100*facts['all_capture_observed_coverage']:.1f}%</dd></div><div><dt>Mean predictive gain over a location-only baseline</dt><dd>{facts['all_capture_gain_nats']/math.log(2):.2f} bits</dd></div></dl><p class="note">The baseline knows where photographs were collected but does not see their visual profiles. Positive gain shows that appearance contributes geographic information. The 90% versus {100*facts['all_capture_observed_coverage']:.0f}% coverage gap means the distributions remain overconfident.</p>
<details><summary>Held-out checks and scope</summary><div class="table-wrap"><table><thead><tr><th>Assigned probability</th><th>Observed coverage</th><th>Verified acquisitions</th></tr></thead><tbody>{coverage_rows}</tbody></table></div><p>All {facts['confirmation_captures']:,} in-country confirmation captures returned finite scores. The verified-acquisition subset contains {facts['verified_acquisition_captures']:,} captures and is limited to eligible Mapillary records. Groups were held out from this density model within known sampled geography; the visual representation stayed frozen. This does not establish transfer to a wholly new region or image provider.</p><p>Both selected density models use 128 components, the largest capacity tested. These components approximate probability distributions; they are not landscape classes. More capacity, broader fitting and probability calibration remain open.</p><p>A concentrated prediction can be wrong. Neither this measure nor its photographs establishes human-perceived uniqueness or change through time.</p></details></section>
<section id="gallery-title"><h2>Photographs and their possible geographies</h2><p>{len(metrics)} in-country illustrations from {len(catalog)} captures selected before their scores were inspected. One selected capture lies outside the Swiss conditioning polygon. These available catalog photographs illustrate the model; they are not a representative sample or selected success cases.</p><p>Each map shows its own density scale. The displayed photograph is one view of a capture whose visual profile can contain several supported views.</p>{''.join(cards)}</section>
<footer><a href="RESULTS.json">Curated numerical results</a> · <a href="EVIDENCE.json">Figure and result provenance</a> · <a href="/#/atlas?layers=imagery,current-resemblance">Return to the Atlas</a></footer></main></body></html>'''
        if HOST_PATH.search(page):
            raise ValueError("A host filesystem locator remains in public HTML")
        (work / "index.html").write_text(page)
        files = [{"file": str(path.relative_to(work)), "bytes": path.stat().st_size, "sha256": _sha(path)} for path in sorted(work.rglob("*")) if path.is_file()]
        receipt = dict(schema=SCHEMA, url=BASE, index=BASE+"index.html", facts=facts,
                       gallery_captures=len(catalog), metric_captures=len(metrics), maps=len(metrics),
                       source_summary_sha256=_sha(source/"SUMMARY.json"),
                       source_catalog_sha256=_sha(source/"gallery.json"),
                       source_metrics_sha256=_sha(source/"gallery_metrics.json"),
                       recipe_sha256=_sha(__file__), renderer_sha256=_sha(helper_path), files=files,
                       public_scope="Curated HTML and numerical results, exact posterior PNGs and existing public photo URLs; no training histories, private filesystem paths, checkpoints, tables or internal documents.")
        _json(work / "EVIDENCE.json", receipt)
        if target.exists():
            shutil.rmtree(target)
        work.rename(target)
    return receipt
