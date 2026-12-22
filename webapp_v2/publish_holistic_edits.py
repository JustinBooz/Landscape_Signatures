"""Incremental public-site staging without replacing the live Pages API worker.

Run only after the source renderers pass validation. The v1 archive and all
research data payloads remain untouched.
"""
from __future__ import annotations

import hashlib
import json
import re
import shutil
from datetime import datetime, timezone
from pathlib import Path

from bs4 import BeautifulSoup, NavigableString

from home_hero import package_home_hero
from mask_public_national import mask_stage


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
STAGE = ROOT / "v2_data/cloudflare_main_v2_20261008"
BACKUP = ROOT / "v2_data/website_holistic_backup_20261022"
REPORT = Path("graph_pipeline/outputs_v2_vitl_sparse_atom_gram_20260925/campaign_findings_20260927")
ATLAS_FILES = {
    "atlas/atlas-layers.js": "atlas-layers.js",
    "atlas/atlas-inspector.js": "atlas-inspector.js",
    "atlas/region-explorer.js": "region-explorer.js",
    "atlas/region-explorer-worker.js": "region-explorer-worker.js",
    "atlas/point-field32-worker.js": "point-field32-worker.js",
    "atlas/direction-profiles/direction-profiles.js": "direction-profiles.js",
    "atlas/app.js": "manifold.js",
    str(REPORT / "manifold/app.js"): "manifold.js",
}
PROVIDER = r"(?:Mapillary(?: panoramas?| expansion| sequences?| Swiss panoramas)?|Apple(?: Look Around)?|Google(?: Street View)?|Flickr|Wikimedia Commons|Commons)"
SUFFIX = re.compile(r"\s*·\s*" + PROVIDER + r"(?=\s*(?:[·;.,]|$))", re.I)
PREFIX = re.compile(r"^\s*" + PROVIDER + r"\s*[;·]\s*", re.I)


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save_backup(path: Path) -> None:
    if path.exists():
        target = BACKUP / path.relative_to(STAGE)
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists():
            shutil.copy2(path, target)


def replace_dom(target: Path, source: Path) -> None:
    soup = BeautifulSoup(target.read_text(), "html.parser")
    incoming = BeautifulSoup(source.read_text(), "html.parser")
    for selector in ("figure.landscape-definition", ".hero-copy"):
        soup.select_one(selector).replace_with(incoming.select_one(selector))
    soup.select_one(".masthead .brand span").replace_with(incoming.select_one(".masthead .brand span"))
    soup.select_one("#overview footer span").string = "Landscape Signatures · v2"
    soup.title.string = "Landscape Signatures"
    target.write_text(str(soup))


def remove_display_source_names(stage: Path) -> dict:
    files = 0
    labels = 0
    for path in stage.rglob("*.html"):
        if "archive" in path.relative_to(stage).parts:
            continue
        raw = path.read_text(errors="replace")
        if "Swiss Landscape Signatures" not in raw and not re.search(PROVIDER, raw, re.I):
            continue
        branded = raw.replace("Swiss Landscape Signatures", "Landscape Signatures")
        soup = BeautifulSoup(branded, "html.parser")
        changed = branded != raw
        for text in list(soup.find_all(string=True)):
            if not isinstance(text, NavigableString) or text.parent.name in {"script", "style", "title"}:
                continue
            value = str(text)
            if "©" in value or "copyright" in value.lower():
                continue
            revised = SUFFIX.sub("", value)
            if text.parent.name in {"figcaption", "h3", "h4"} or "Capture " in value or "Illustration " in value:
                revised = PREFIX.sub("", revised)
            if revised != value:
                text.replace_with(revised)
                labels += 1
                changed = True
        if changed:
            save_backup(path)
            path.write_text(str(soup))
            files += 1
    return {"files": files, "labels": labels}


def stage() -> dict:
    if not (STAGE / "_worker.js").exists() or not (STAGE / "archive/v1/index.html").exists():
        raise FileNotFoundError("The live gateway and preserved archive must already be staged")
    worker_hash = sha(STAGE / "_worker.js")
    archive_hash = sha(STAGE / "archive/v1/index.html")
    BACKUP.mkdir(parents=True, exist_ok=True)
    files = {"site.css": "site.css", "site.js": "site.js", "tool/sets.js": "study_sets/sets.js", **ATLAS_FILES}
    for destination, source in files.items():
        path = STAGE / destination
        save_backup(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(HERE / source, path)
    boundary = STAGE / "atlas/swiss_boundary_2056.json"
    save_backup(boundary)
    shutil.copy2(HERE / boundary.name, boundary)
    save_backup(STAGE / "index.html")
    replace_dom(STAGE / "index.html", HERE / "index.html")
    atlas = STAGE / "atlas/index.html"
    save_backup(atlas)
    soup = BeautifulSoup(atlas.read_text(), "html.parser")
    soup.title.string = "Atlas · Landscape Signatures"
    controls = BeautifulSoup((HERE / "current-atlas-controls.html").read_text(), "html.parser")
    for selector in ("#current-region-method", "#current-region-scope"):
        if selector == "#current-region-scope":
            continue
        soup.select_one(selector).replace_with(controls.select_one(selector))
    current_help = soup.select_one("#current-cut").find_next_sibling("p", class_="fine")
    if current_help:
        current_help.string = "City views open at the finest saved 500-region cut. Move the slider toward broader divisions; there is no single correct number."
    versions = {Path(path).name: sha(STAGE / path)[:12] for path in files if path.startswith("atlas/")}
    versions["region-explorer.js"] = hashlib.sha256(
        (STAGE / "atlas/region-explorer.js").read_bytes() +
        (STAGE / "atlas/region-explorer-worker.js").read_bytes()).hexdigest()[:12]
    versions["direction-profiles.js"] = sha(STAGE / "atlas/direction-profiles/direction-profiles.js")[:12]
    for script in soup.find_all("script", src=True):
        name = Path(script["src"].split("?", 1)[0]).name
        if name in versions:
            script["src"] = script["src"].split("?", 1)[0] + "?v=" + versions[name]
    atlas.write_text(str(soup))
    for manifold in (STAGE / REPORT / "manifold/index.html", STAGE / REPORT / "manifold/map.html"):
        save_backup(manifold)
        text = manifold.read_text().replace("Swiss Landscape Signatures</title>", "Landscape Signatures</title>")
        text = re.sub(r"app\.js\?v=[a-f0-9]+", "app.js?v=" + sha(HERE / "manifold.js")[:12], text)
        manifold.write_text(text)
    for path in (STAGE / "atlas/point_field/point_gradient_national.webp", STAGE / "discoveries/assets/national.webp", STAGE / "assets/current-landscape-field.webp", STAGE / "discoveries/assets/FIGURES.json"):
        save_backup(path)
    maps = mask_stage(STAGE)
    hero = package_home_hero(STAGE)
    index = STAGE / "index.html"
    soup = BeautifulSoup(index.read_text(), "html.parser")
    soup.select_one(".hero-image img")["src"] = "/assets/current-landscape-field.webp?v=" + hero["preview_sha256"][:12]
    index.write_text(str(soup))
    findings = STAGE / "discoveries/index.html"
    save_backup(findings)
    soup = BeautifulSoup(findings.read_text(), "html.parser")
    for image in soup.find_all("img", src=True):
        if "/discoveries/assets/national.webp" in image["src"]:
            image["src"] = "/discoveries/assets/national.webp?v=" + sha(STAGE / "discoveries/assets/national.webp")[:12]
    findings.write_text(str(soup))
    stripped = remove_display_source_names(STAGE)
    if sha(STAGE / "_worker.js") != worker_hash or sha(STAGE / "archive/v1/index.html") != archive_hash:
        raise AssertionError("Public API gateway or preserved v1 archive changed")
    receipt = {"updated_utc": datetime.now(timezone.utc).isoformat(), "worker_sha256": worker_hash,
               "archive_index_sha256": archive_hash, "national_masks": maps, "hero": hero,
               "source_labels": stripped, "copied_files": {p: sha(STAGE / p) for p in files}}
    (BACKUP / "STAGE_RECEIPT.json").write_text(json.dumps(receipt, indent=2))
    return receipt


if __name__ == "__main__":
    print(json.dumps(stage(), indent=2))
