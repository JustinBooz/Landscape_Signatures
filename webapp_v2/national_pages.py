"""Readable presentation of the existing national region explorer.

Edits labels, explanations and message strings in a staged copy. The saved
hierarchy, map payloads, IDs, input values and numerical operations are retained.
"""
from pathlib import Path
from bs4 import BeautifulSoup


def _label(label, text):
    # chooseLevel updates this same first text node, so retain the DOM structure.
    for node in list(label.children):
        if isinstance(node, str):
            node.replace_with(text + " ")
            return
    label.insert(0, text + " ")


def _p(soup, text, class_name=None):
    node = soup.new_tag("p")
    node.string = text
    if class_name:
        node["class"] = class_name
    return node


def apply_national_pages(stage: Path, base: Path):
    root = Path(stage) / base / "spatial_regions_r1024/profile_colours"
    path = root / "index.html"
    soup = BeautifulSoup(path.read_text(), "html.parser")
    input_state = [(n.name, n.get("id"), n.get("value"), n.get("min"),
                    n.get("max"), n.get("step"))
                   for n in soup.select("input,select,option,button")]

    header = soup.find("header")
    if header:
        title = header.find("h1")
        if title:
            title.string = "Where similar surroundings form regions"
        intro = header.find("p")
        if intro:
            intro.string = "Explore neighbouring areas grouped by their photographed appearance. Similar colours suggest similar measured profiles, although colour cannot show every difference. Pan and zoom, adjust the detail, and compare the regions with aerial imagery."

    family = soup.find(id="family")
    _label(family.find_parent("label"), "How nearby photographs are combined")
    family.find("option", value="n").string = "Adapt to image coverage"
    family.find("option", value="h").string = "Choose a smoothing distance"
    _label(soup.find(id="level-label"), "Images supporting each estimate")
    _label(soup.find(id="cut").find_parent("label"), "Number of regions")
    _label(soup.find(id="opacity").find_parent("label"), "Map opacity")
    soup.find(id="cut-value").string = "20 regions"
    soup.find(id="loading").string = "Loading the region map…"

    controls = soup.find("div", class_="controls")
    if controls and not soup.find(id="region-reading-help"):
        guide = _p(soup, "More regions reveal finer divisions of the same fitted hierarchy. More photographs per estimate usually require a wider surrounding area. Neither control specifies a natural number or size of landscape types.")
        guide["id"] = "region-reading-help"
        guide["style"] = "margin:0;padding:12px 24px;font-size:14px;max-width:1100px"
        controls.insert_after(guide)

    explanation = soup.find(id="explanation")
    explanation.string = "Estimates use the smallest available surrounding square with enough photographs. Asking for more photographs may widen that square; it does not change the 500 m drawing grid. Areas without enough evidence remain transparent."
    footer = soup.find("footer")
    if footer and not soup.find(id="national-method-details"):
        technical = soup.new_tag("details", id="national-method-details")
        summary = soup.new_tag("summary")
        summary.string = "How to read the colours, scale and evidence"
        technical.append(summary)
        technical.append(_p(soup, "The image-count view uses a 500 m grid and 256 measured directions; the distance-smoothed view uses a 1 km grid and 1,024 directions. These are two stored analyses, not alternative renderings of one identical fit. Both provide every saved hierarchy cut from 2 to 200 regions."))
        technical.append(_p(soup, "Colours use the same fixed national reference across both views and across region counts. A region's colour represents its mean visual profile, so it may change when that region's membership changes. Colours compress the first 256 directions to three coordinates and cannot preserve every difference; distinct profiles can look alike."))
        technical.append(_p(soup, "In the colour-method check, those three coordinates retained 62.7% of the weighted profile variation, and rendered colour distances had a rank correlation of 0.886 with profile distances over 12,000 sampled pairs. This measures the usefulness of the colour summary, not the correctness of a region boundary."))
        technical.append(_p(soup, "Grid spacing is the drawing interval, not the effective scale of the evidence. The image-count view widens its averaging window where coverage is sparse; the other view uses the selected Gaussian smoothing distance. Zooming enlarges saved cells without adding new observations or finer analytical detail."))
        # Retain existing method/fidelity links and aerial attribution verbatim.
        for node in list(footer.find_all("p", recursive=False)):
            if node is not explanation:
                technical.append(node.extract())
        footer.append(_p(soup, "The aerial image provides orientation and was not used to fit the regions. Transparent areas indicate insufficient support, not an absence of landscape features."))
        footer.append(technical)

    assert input_state == [(n.name, n.get("id"), n.get("value"), n.get("min"),
                            n.get("max"), n.get("step"))
                           for n in soup.select("input,select,option,button")]
    path.write_text(str(soup))

    # The explorer populates these strings at runtime; keep numerical code intact.
    js_path = root / "explorer.js"
    code = js_path.read_text()
    replacements = {
        "'Minimum images per local estimate '": "'Images supporting each estimate '",
        "'Gaussian smoothing width '": "'Smoothing distance '",
        "'The grid is fixed at 500 m. Increasing minimum image count widens the averaging footprint where needed; it does not enlarge grid cells. Low-support locations remain transparent.'": "'Estimates use the smallest available surrounding square with enough photographs. Asking for more photographs may widen that square; it does not change the 500 m drawing grid. Areas without enough evidence remain transparent.'",
        "'This is the original 1 km grid fitted in 1,024 directions. Colours use the shared first-256-direction frame; the control changes Gaussian smoothing width in kilometres, not image count.'": "'Estimates combine photographs over the selected smoothing distance. A wider distance shows broader patterns. The drawing grid remains 1 km, and colours use the same national reference as the image-count view.'",
        "'Loading saved cuts…'": "'Loading the region map…'",
        "setMessage('Loading '+key+' saved cuts…')": "setMessage('Loading the selected region map…')",
        "setMessage(`${cell} m cells · ${count.toLocaleString()} supported · drag to pan, wheel to zoom`)": "setMessage(`${cell} m drawing grid · ${count.toLocaleString()} supported cells · drag to pan, scroll to zoom`)",
        "el('cut-value').textContent='K '+k": "el('cut-value').textContent=k+' regions'",
    }
    replaced = 0
    for old, new in replacements.items():
        if old in code:
            code = code.replace(old, new)
            replaced += 1
        elif new not in code:
            raise AssertionError(f"National explorer copy changed unexpectedly: {old}")
    js_path.write_text(code)
    return {"national_explorer_copy_reviewed": True, "message_patterns_revised": replaced,
            "map_payloads_changed": False, "control_ids_and_values_preserved": True}
