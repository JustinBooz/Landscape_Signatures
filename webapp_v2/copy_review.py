"""Public-copy corrections for the published sparse-atom map generation.

Only the staged presentation changes. Scientific payloads, source artifacts and
the preserved v1 site retain their bytes and identities.
"""
from pathlib import Path
from bs4 import BeautifulSoup


CITY_PANELS = [
    ("Regions", "Neighbouring areas with similar photographed surroundings are grouped together; the detail control changes how finely they are divided."),
    ("Repeatability", "Shows how often an area keeps its group when the influence of sampled 500 m blocks is varied; higher values mean a more repeatable grouping."),
    ("Removing an image source", "Shows how often an area changes group or loses usable support when one image source is left out; higher values mean greater dependence on the available sources."),
    ("Balancing image sources", "Shows where groups change when image sources receive equal weight instead of weight proportional to their image counts."),
    ("Balancing visual directions", "Shows where groups change when visual directions receive equal weight instead of being weighted by their measured variation."),
    ("Contrast across boundaries", "Compares differences across a region boundary with differences between neighbouring areas inside regions; higher values indicate a sharper visual division."),
    ("Area used for each estimate", "Shows the width of the surrounding area needed to reach the selected image count; smaller widths support finer local detail."),
    ("Where photographs were taken", "Distinguishes cells containing photographs from cells estimated only from surrounding photographs."),
]


def _paragraph(soup, text, class_name=None):
    p = soup.new_tag("p")
    p.string = text
    if class_name:
        p["class"] = class_name
    return p


def _first_text(soup, selector, prefix, text):
    for node in soup.select(selector):
        if node.get_text(" ", strip=True).startswith(prefix):
            node.clear()
            node.append(text)
            return True
    return False


def _replace_text(soup, replacements):
    for node in list(soup.find_all(string=True)):
        if node.parent.name in ("script", "style", "noscript"):
            continue
        value = str(node)
        for old, new in replacements.items():
            value = value.replace(old, new)
        if value != str(node):
            node.replace_with(value)


def _disclosure(soup, nodes, label):
    nodes = [n for n in nodes if n is not None]
    if not nodes:
        return
    details = soup.new_tag("details")
    details["class"] = "evidence-details"
    summary = soup.new_tag("summary")
    summary.string = label
    details.append(summary)
    nodes[0].insert_before(details)
    for node in nodes:
        details.append(node.extract())


def _review_report(path):
    soup = BeautifulSoup(path.read_text(), "html.parser")
    _replace_text(soup, {
        "The discoveries / Full corpus / Exterior image patches": "The discoveries / Photographed exterior views",
        "The ten directions that explain the most image variation": "The leading visual directions",
        "the ten that vary most across photographs": "the ten explaining the most variation across retained image patches",
        "of token variance": "of measured patch variation",
        "Visual communities": "Groups of similar photographs",
        "Provenance & reading guide": "About these results",
        "A synthesis of completed results, with their limits carried forward.": "The evidence behind this account.",
    })
    _first_text(soup, "#discoveries .lead", "We measured what appears", "The same visible features recur in different combinations across Switzerland. The maps reveal broad patterns and local differences, with useful divisions at several scales rather than one definitive set of landscape types.")
    _first_text(soup, "#pairs > p", "We searched 14.4", "These photographs were chosen by their measured scores before anyone inspected the pictures or their locations. Ten examples at each end show what changes along a visual direction.")
    _first_text(soup, "#pairs > p", "The 16 displayed directions", "The gallery brings together directions that explain the most patch variation and directions with strong geographic patterns. Lines join matching display numbers; they do not identify matched places.")
    _first_text(soup, "#pairs > p", "These maps show the high", "Ordered by the variation they explain across retained image patches, these directions show broad contrasts in appearance. The photographs and words help interpret each contrast.")
    _first_text(soup, "#geometry > p", "We measured patterns across", "We divided photographs into an 8 × 8 grid, excluded unsuitable parts and measured recurring features in the remaining patches. A visual direction is a contrast between those feature combinations, illustrated by photographs from each end.")
    _first_text(soup, "#clustering > p", "The exact patch comparison", "Similar photographs often occur far apart. Different grouping methods agree on broad patterns but draw different boundaries, while image source still affects the groups. This supports a connected range of appearances with useful local groupings, rather than a settled list of landscape types.")
    _first_text(soup, "#language > p", "We linked 65,147", "Captions suggest words for visible differences: fields, woods, streets, glaciers and many others. We compare those words with the measured patterns and inspect photographs to understand what each contrast contains.")
    _first_text(soup, "#language > p", "497 of 512", "Strong associations in the small image windows include chairlift, manhole, catenary, transmission tower, vineyard and graffiti. They help interpret recurring features, but do not establish a precise object boundary or a complete name for an axis.")
    _first_text(soup, "#scene-graphs > p", "We ran a separate", "A separate pilot examines visible parts, their positions and supported depth estimates. The gallery retains all 320 score-selected photographs: 106 could be analysed, and the rest show why they were excluded. These examples help inspect the method; they do not describe its performance across the whole corpus.")
    _first_text(soup, "#geography > p.note", "New city maps:", "Explore 51 available city maps, each with centred 15, 10 and 5 km views and an adjustable aerial overlay.")
    _first_text(soup, "#geography > p", "The revised city instrument", "Every city map is fitted over a 15 km square; the 10 and 5 km views are exact crops of that same map. Colours therefore remain comparable as you zoom. The 50 m drawing grid is finer than the information available in many places: the estimate-size and photograph-location panels show how much local detail is supported.")
    _first_text(soup, "#external > p", "We compared our maps", "The visual patterns partly agree with established landscape descriptions, including agricultural and biogeographic regions. Much of the variation remains within those categories, so the photographs reveal distinctions that a category label alone cannot describe.")
    _first_text(soup, "#external > h3", "Several visible dimensions", "Some patterns correspond to how residents describe their surroundings.")
    _first_text(soup, "#local > p", "After describing broad variation", "A national view can miss differences that matter within a particular setting. We measured how much additional structure appears inside geographic areas and groups of visually similar photographs, then checked it on separate geographic halves.")
    _first_text(soup, "#provenance > p", "The report reads completed", "These figures describe the published sparse-atom map generation: recurring features measured in retained exterior image patches, and geographic summaries of their scores. The separate, newer model of image content and arrangement is not the source of these maps. Each linked measurement retains its own input and method record.")

    # Keep quantitative evidence immediately available, with a readable first pass.
    for section_id, prefixes, label in [
        ("geometry", ("Across geographic halves",), "How coverage and repeatability were checked"),
        ("language", ("Photograph links are reused", "The term groups still", "Useful convergence"), "How the words were checked, and what remains uncertain"),
        ("external", ("58–76%", "Limits of the comparison", "The survey has"), "Survey coverage and limits of the external comparisons"),
        ("local", ("Geographic medians",), "Measured gains within the smaller groups"),
    ]:
        section = soup.find(id=section_id)
        if section:
            nodes = [n for n in section.find_all(recursive=False)
                     if n.name in ("p", "div") and n.get_text(" ", strip=True).startswith(prefixes)]
            _disclosure(soup, nodes, label)
    section = soup.find(id="external")
    if section:
        table = section.find("div", class_="tablewrap", recursive=False)
        _disclosure(soup, [table], "Compare the reference layers and their measured agreement")
    # Name-status codes are evidence flags, not semantic certification.
    names = soup.find(id="pairs")
    if names:
        for detail in names.find_all("details", recursive=False):
            summary = detail.find("summary")
            if summary and summary.get_text().startswith("See every recorded phrase"):
                summary.string = "Inspect all measured words and their original evidence flags"
    path.write_text(str(soup))


def _review_methods(path):
    soup = BeautifulSoup(path.read_text(), "html.parser")
    _replace_text(soup, {
        "Explore 55 cities": "Explore city maps",
        "Patch-level route used for this map": "How these maps are made",
        "Separate whole-image route": "A separate view of whole scenes",
        "Parallel result / image similarity": "Another question / which photographs look alike?",
        "Separate downstream view / attention and depth": "Looking inside a scene",
        "Recurring features light up in different parts of the image.": "Recognise recurring visual features.",
        "Score every retained patch, then average over the view.": "Describe what changes between photographs.",
        "Map the pattern only after scoring many photographs.": "Find where the patterns recur.",
    })
    _first_text(soup, "#patches > h2", "Keep the visible", "Keep useful exterior evidence, including parts of mixed images.")
    _first_text(soup, "#atoms > p", "A vision model", "A computer vision model measures each patch's appearance. The vision transformer used here learns visual representations from images; a sparse dictionary then describes those measurements as combinations of recurring features, called atoms. Atoms can respond to materials, textures, objects or other aspects of appearance; the photographs show what each response means.")
    _first_text(soup, "#scene > p", "The atom pattern", "We find directions along which the patch measurements vary, then score every retained patch on those directions. The photograph's score is the average over its 62 retained patches; excluded patches do not count as zero.")
    _first_text(soup, "#geography > .subtle", "This pattern is geographically", "A clear geographic pattern is a finding, not a complete interpretation. We also inspect photographs, compare image sources and report where observations are sparse.")
    footer = soup.find("footer") or soup.find("main") or soup.body
    details = soup.new_tag("details")
    summary = soup.new_tag("summary")
    summary.string = "Which analysis produced these maps?"
    details.append(summary)
    details.append(_paragraph(soup, "This worked example belongs to the published sparse-atom map generation. Its patch measurements are DINO.txt-aligned ViT-L features pooled on an 8 × 8 grid. Directions are fitted across retained sparse atom codes; the maps use image means of those direction scores. The spatially aware image-comparison graph is a separate result, and the later model of content and arrangement has not supplied these published maps."))
    footer.append(details)
    from multilevel_methods import apply_multilevel_methods
    apply_multilevel_methods(soup, path)
    path.write_text(str(soup))


def _review_city(path):
    soup = BeautifulSoup(path.read_text(), "html.parser")
    changed = 0
    for index, (heading, explanation) in enumerate(CITY_PANELS):
        canvas = soup.find(id=f"c{index}")
        if not canvas:
            continue
        figure = canvas.find_parent("figure")
        caption = figure.find("figcaption") if figure else None
        if not caption:
            continue
        caption.string = heading
        if not figure.find(class_="panel-explanation"):
            caption.insert_after(_paragraph(soup, explanation, "panel-explanation"))
        changed += 1
    _replace_text(soup, {"Hierarchy cut K": "Region detail", "Minimum images for each local estimate": "Images supporting each estimate"})
    # These remain exact crops. Do not suggest they are independent scale fits.
    _first_text(soup, "p.note", "The available square views", "All three views share the same centre and fitted region map. The smaller squares crop the 15 km view. Each estimate uses nearby photographs, including those outside the square; asking for more photographs usually means averaging over a wider area. The 50 m grid is the drawing spacing, not a guarantee of 50 m visual detail.")
    if changed:
        note = _paragraph(soup, "For repeatability, higher values mean greater agreement; for the three sensitivity maps, higher values mean more change. The two balancing maps show whether a cell changes in a single alternative fit, not the probability that its region is wrong.", "diagnostic-reading-note")
        grid = soup.find("div", class_="grid")
        if grid:
            grid.insert_before(note)
        path.write_text(str(soup))
    return changed


def apply_copy_review(stage: Path, base: Path, report: Path, city: Path):
    """Apply editorial changes to a fresh public build and return a receipt."""
    stage = Path(stage)
    _review_report(stage / report / "index.html")
    _review_methods(stage / report / "methods.html")
    reviewed = []
    for path in sorted((stage / city / "cities").glob("*/index.html")):
        count = _review_city(path)
        if count:
            assert count == 8, (path, count)
            reviewed.append(str(path.relative_to(stage)))
    return {"published_generation": "sparse_atom_gram", "city_pages_reviewed": len(reviewed),
            "city_diagnostics_per_page": 8, "scientific_payloads_changed": False,
            "methods_example_model": "two_component", "methods_example_row": 6026158,
            "newer_multilevel_maps_implied": False}
