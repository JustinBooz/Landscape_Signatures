"""Package the unlisted Zug/WSL research page from audited, frozen outputs.

This deliberately excludes raw WSL vectors and the void cell-level recovery maps.
It does not publish the internal report, which contains superseded diagnostics.
"""

from __future__ import annotations

import csv
import hashlib
import html
import json
from pathlib import Path
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
import pandas as pd
from PIL import Image, ImageOps
from sklearn.metrics import average_precision_score

from wsl_artifact_comparison import build as build_artifact_comparison


ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / "v2_data/zug_wsl_20261102"
DISK = Path("/media/jubooz/Data_2/zug_wsl_20261102")
PHOTO_IDS = [
    ("1000095153856461", "Open fields and scattered trees"),
    ("1047951945608260", "A road within dense woodland"),
    ("1077967046027804", "A settled valley below wooded slopes"),
    ("1139913849837409", "A lakeside road and its built edge"),
    ("1000273550782745", "Street frontage and apartment buildings"),
    ("1001737253997006", "A built shoreline against a mountain backdrop"),
]
SHORT_NAMES = {
    "a1": "Orchard landscapes", "a2": "Alpine landscapes",
    "a3": "Structurally diverse farmland", "a4": "Large-field farmland",
    "a5": "Extensive grassland", "a6": "Intensive grassland",
    "ag1": "Moor-influenced", "as3": "Scattered settlement",
    "i1": "Quarry and landfill", "i3": "Tourism infrastructure",
    "s2": "Urban settlement", "s3": "Industry and commerce",
    "s4": "Periurban settlement", "w1": "Woodland",
    "wa1": "Woodland–openland mosaic",
}
FIGURE_CODES = ["s2", "s4", "w1", "a3", "a1", "as3"]
ORDER = ["s2", "s4", "s3", "w1", "a3", "a4", "a5", "a6", "a1", "ag1", "as3", "wa1", "i1", "i3", "a2"]
MODELS = [
    ("national2112_centroid", "Our landscape measurements", "#e8b668"),
    ("raw_dino7b_centroid", "General image measurements", "#7ccfc1"),
    ("coordinate_knn16", "Neighbouring WSL labels", "#f2f2ef"),
    ("prevalence", "Type frequency only", "#77777e"),
]


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _chart(out: Path, table: pd.DataFrame) -> None:
    values = table.pivot(index="code", columns="model", values="average_precision")
    fig, ax = plt.subplots(figsize=(10.5, 5.2), facecolor="#000000")
    ax.set_facecolor("#000000")
    ypos = np.arange(len(FIGURE_CODES))[::-1]
    for j, (key, name, color) in enumerate(MODELS):
        x = [values.loc[code, key] if code in values.index and key in values.columns else np.nan for code in FIGURE_CODES]
        ax.scatter(x, ypos + (1.5-j)*.16, label=name, s=66, color=color, edgecolors="#000", linewidths=.6, zorder=3)
    ax.set_yticks(ypos, [SHORT_NAMES[x] for x in FIGURE_CODES], color="#f4f4f4", fontsize=11)
    ax.set_xlim(0, .96)
    ax.set_xticks(np.arange(0, 1, .2))
    ax.tick_params(axis="x", colors="#bcbcc2", labelsize=10)
    ax.grid(axis="x", color="#33343a", linewidth=.8)
    ax.set_axisbelow(True)
    for spine in ax.spines.values(): spine.set_visible(False)
    ax.set_title("Finding photographed places of each WSL type", loc="left", color="white", fontsize=16, pad=18)
    ax.set_xlabel("Ranking score · 0 to 1 · higher is better", color="#c7c7cc", fontsize=10, labelpad=15)
    fig.legend(loc="lower center", bbox_to_anchor=(.54,-.005), ncol=2, frameon=False,
               labelcolor="#e7e7e8", fontsize=10, markerscale=.9)
    fig.subplots_adjust(left=.27, right=.97, top=.84, bottom=.23)
    fig.savefig(out, dpi=160, facecolor="#000000", bbox_inches="tight")
    plt.close(fig)


def _paired_chart(out: Path) -> None:
    fig, ax = plt.subplots(figsize=(11, 5.1), facecolor="#000000")
    ax.set_facecolor("#000000")
    color = "#7ccfc1"
    data = pd.read_parquet(WORK / "direct_alignment/existing_paired_foldmean.parquet")
    data = data[(data.better == "raw_dino7b_centroid") & (data.than == "coordinate_knn16")].set_index("class_index")
    for i, code in enumerate(FIGURE_CODES):
        idx = list(SHORT_NAMES).index(code)
        if idx not in data.index: continue
        row = data.loc[idx]
        y = len(FIGURE_CODES)-1-i
        ax.plot([row.ci_low, row.ci_high], [y,y], color=color, lw=2, zorder=2)
        ax.plot([row.ci_low,row.ci_low],[y-.06,y+.06],color=color,lw=1.6)
        ax.plot([row.ci_high,row.ci_high],[y-.06,y+.06],color=color,lw=1.6)
        ax.scatter([row.difference],[y],s=55,color=color,edgecolor="#000",zorder=3)
    ax.axvline(0,color="#ececec",linestyle="--",lw=1)
    ax.set_yticks(np.arange(len(FIGURE_CODES))[::-1], [SHORT_NAMES[x] for x in FIGURE_CODES], color="white", fontsize=11)
    ax.set_xlim(-.55,.55)
    ax.set_xticks(np.arange(-.5,.51,.25))
    ax.tick_params(axis="x",colors="#bcbcc2")
    ax.grid(axis="x",color="#303034",linewidth=.6)
    ax.set_axisbelow(True)
    for spine in ax.spines.values():spine.set_visible(False)
    ax.set_title("General image measurements versus neighbouring WSL labels",loc="left",color="white",fontsize=16,pad=16)
    ax.set_xlabel("Difference in ranking score · left: neighbouring labels do better · right: photographs do better",color="#c7c7cc",fontsize=11,labelpad=12)
    fig.subplots_adjust(left=.29,right=.96,top=.86,bottom=.24)
    fig.savefig(out,dpi=160,facecolor="#000000",bbox_inches="tight")
    plt.close(fig)


def _capture_score_maps(out: Path) -> None:
    """Display, only, of the audited per-capture out-of-fold predictions.

    Spatial aggregation happens *after* the capture-level held-out evaluation;
    this figure computes no cell-level accuracy or held-out map-recovery claim.
    """
    base = WORK / "alignment"
    caps = pd.read_parquet(base / "raw_dino_matched_captures.parquet")
    raw = np.load(base / "raw_dino_oof.npy", mmap_mode="r")
    methods = json.loads((base / "RAW_DINO_COMPARISON.json").read_text())["methods_order"]
    assert methods[1] == "raw_dino7b_centroid" and methods[5] == "coordinate_knn16"
    assert len(caps) == raw.shape[1] == 132975
    pooled = pd.read_parquet(WORK / "direct_alignment/existing_pooled.parquet").set_index("class_index")
    coords = caps[["e", "n"]].to_numpy() / 1000
    bits = caps.wsl_poly_bits.to_numpy(dtype=np.uint32)
    fig, axs = plt.subplots(2, 3, figsize=(16, 8.8), facecolor="#000000", sharex=True, sharey=True)
    labels = ["WSL mapped type", "From the photograph", "From neighbouring WSL labels"]
    colours = LinearSegmentedColormap.from_list("zug_rank", ["#303038", "#644491", "#dc6575", "#fff0b2"])
    last = None
    for i, code in enumerate(["s2", "w1"]):
        idx = list(SHORT_NAMES).index(code)
        truth = ((bits >> idx) & 1).astype(float)
        assert abs(average_precision_score(truth, raw[1, :, idx]) -
                   pooled.loc[idx, "ap_pooled_raw_dino7b_centroid"]) < 1e-6
        series = [truth,
                  pd.Series(raw[1, :, idx]).rank(pct=True).to_numpy(),
                  pd.Series(raw[5, :, idx]).rank(pct=True).to_numpy()]
        for j, values in enumerate(series):
            ax = axs[i, j]
            ax.set_facecolor("#000000")
            last = ax.hexbin(coords[:, 0], coords[:, 1], C=values, reduce_C_function=np.mean,
                             gridsize=155, extent=(2672, 2696, 1215, 1233),
                             mincnt=1, cmap=colours, vmin=0, vmax=1,
                             linewidths=0, rasterized=True)
            ax.set_xlim(2672, 2696);ax.set_ylim(1215, 1233)
            ax.set_aspect("equal", adjustable="box")
            ax.set_title(labels[j], loc="left", color="white", fontsize=15, pad=12)
            ax.tick_params(colors="#a9a9ab", labelsize=9)
            for spine in ax.spines.values():spine.set_color("#555558")
            if i == 1:ax.set_xlabel("East–west position (Swiss grid, km)",color="#aaa",fontsize=9)
            if j == 0:ax.set_ylabel("North–south position (Swiss grid, km)",color="#aaa",fontsize=9)
        axs[i, 0].text(.02,.05,SHORT_NAMES[code],transform=axs[i,0].transAxes,
                       color="white",fontsize=12,fontweight="bold",
                       bbox=dict(facecolor="#000c",edgecolor="none",pad=5))
    fig.suptitle("Urban settlement and woodland: map and predictions",color="white",fontsize=17,x=.09,y=.98,ha="left")
    fig.subplots_adjust(left=.07,right=.98,top=.91,bottom=.15,wspace=.12,hspace=.22)
    colour_axis = fig.add_axes([.32, .035, .4, .015])
    colorbar = fig.colorbar(last, cax=colour_axis, orientation="horizontal")
    colorbar.set_ticks([0, 1])
    colorbar.set_ticklabels(["Lower", "Higher"])
    colorbar.set_label("Read colours within each panel; see caption for the different measures", color="#cfcfcf", fontsize=10)
    colorbar.ax.tick_params(colors="#cfcfcf")
    fig.savefig(out,dpi=170,facecolor="#000000",bbox_inches="tight")
    plt.close(fig)


def _photo_assets(out: Path) -> list[dict]:
    assets = pd.read_parquet(WORK / "assets.parquet")
    assets = assets[(assets.provider == "mapillary") & (assets.part == "native_2048")]
    index = {str(row.provider_id): row for row in assets.itertuples(index=False)}
    items = []
    for uid, description in PHOTO_IDS:
        row = index[uid]
        source = DISK / row.path
        assert _sha(source) == row.sha256, uid
        with Image.open(source) as image:
            image = ImageOps.exif_transpose(image).convert("RGB")
            image = ImageOps.fit(image, (900, 600), method=Image.Resampling.LANCZOS)
            target = out / f"view-{len(items)+1:02d}.webp"
            image.save(target, "WEBP", quality=82, method=5)
        items.append({"uid": uid, "caption": description, "source_sha256": row.sha256,
                      "path": target.name, "published_sha256": _sha(target)})
    return items


def package_wsl_experiment(stage: Path) -> dict:
    """Create /WSL_Experiment without linking it from any public route."""
    out = stage / "WSL_Experiment"
    out.mkdir(parents=True, exist_ok=True)
    receipt_path = WORK / "direct_alignment/DIRECT_ALIGNMENT.json"
    receipt = json.loads(receipt_path.read_text())
    assert receipt["existing"]["captures"] == 132975
    assert receipt["existing"]["blocks_1km"] == 244
    existing = pd.read_parquet(WORK / "direct_alignment/existing_fold_mean.parquet")
    with (WORK / "reference_categories.csv").open(newline="") as f:
        original_names = {r["label"]: r["name"] for r in csv.DictReader(f) if r["source_layer"] == "POLY"}
    assert set(original_names) == set(SHORT_NAMES)
    _chart(out / "existing-comparison.png", existing)
    (out / "new-comparison.png").unlink(missing_ok=True)
    _paired_chart(out / "paired-uncertainty.png")
    _capture_score_maps(out / "capture-score-maps.png")
    comparison = build_artifact_comparison(out)
    photos = _photo_assets(out)
    e = existing.pivot(index="code", columns="model", values="average_precision")
    positives = {code: item["captures"] for code, item in comparison["axes"]["types"].items()}
    rows = []
    for code in ORDER:
        def score(frame, model):
            if code not in frame.index or model not in frame.columns or pd.isna(frame.loc[code, model]): return "—"
            return f"{frame.loc[code, model]:.3f}"
        rows.append(f"<tr><th scope='row'><span class='type-code'>{html.escape(code)}</span>{html.escape(SHORT_NAMES[code])}<small>{html.escape(original_names[code])}</small></th>"
                    f"<td>{int(positives.get(code, 0)):,}</td>"
                    f"<td>{score(e, 'raw_dino7b_centroid')}</td><td>{score(e, 'national2112_centroid')}</td><td>{score(e, 'coordinate_knn16')}</td>"
                    f"</tr>")
    gallery = "".join(f"<figure><img src='{p['path']}' alt='{html.escape(p['caption'])}' loading='lazy' width='900' height='600'><figcaption>{html.escape(p['caption'])}</figcaption></figure>" for p in photos)
    compared_types = comparison["regions"]["mapped_types"]
    options = "".join(f"<option value='{code}'{' selected' if code == 's4' else ''}>{html.escape(item['name'])}</option>"
                      for code, item in compared_types.items())
    comparison_data = json.dumps({code: {
        "name": item["name"], "area": round(item["area_km2"], 1),
        "regions80": item["broad_regions_for_80pct"],
        "largest": round(100 * item["largest_broad_region_share"]),
        "reverse": round(100 * item["largest_broad_region_covered_by_type"]),
        "photographed": round(100 * item["directly_photographed_cell_share"]),
        "overlap": round(100 * item["overlapping_wsl_type_share"]),
    } for code, item in compared_types.items()})
    stats_panel = """<h3 class="wsl-stats-heading">Selected WSL type</h3>
    <div class="wsl-map-stats" aria-label="Statistics for the selected WSL type">
      <div><strong id="wsl-stat-area"></strong><span>km² mapped as this WSL type in the view</span></div>
      <div><strong id="wsl-stat-largest"></strong><span>of this WSL area lies in one of the 20 visual regions (the largest overlap)</span></div>
      <div><strong id="wsl-stat-photographed"></strong><span>of this WSL area has a photograph within its 50 m map square</span></div>
    </div><details class="wsl-extra-stats"><summary>More about the map overlap</summary>
      <p><strong id="wsl-stat-regions"></strong> of the 20 broad visual regions together contain 80% of this WSL area.</p>
      <p><strong id="wsl-stat-reverse"></strong> of that visual region lies inside the selected WSL type. The percentage above instead measures the share of the WSL area.</p>
      <p><strong id="wsl-stat-overlap"></strong> of this WSL area also belongs to another WSL type.</p>
    </details><p class="wsl-stats-note">Areas are approximated using 50 m map squares within this 15 km view. The visual maps include estimates between photographed places. These figures measure overlap between maps, not what appears in individual photographs.</p>"""
    map_score_stats = "".join(
        f"<div><strong>{html.escape(SHORT_NAMES[code])}</strong><span>Photograph: {e.loc[code, 'raw_dino7b_centroid']:.3f}</span><span>Neighbouring WSL labels: {e.loc[code, 'coordinate_knn16']:.3f}</span></div>"
        for code in ("s2", "w1")
    )
    readout_path = WORK / "region_axis_readout"
    readout = json.loads((readout_path / "READOUT.json").read_text())
    assert readout["captures"] == 119339 and readout["regions"] == [20, 500]
    readout_types = pd.read_parquet(readout_path / "type_metrics.parquet")
    readout_pairs = pd.read_parquet(readout_path / "paired_uncertainty.parquet")
    by_type = readout_types.set_index(["code", "method"])
    macro = {row["method"]: row["average_precision"] for row in readout["macro"]}
    def readout_score(code, method):
        key = (code, method)
        return f"{by_type.loc[key, 'average_precision']:.3f}" if key in by_type.index else "—"
    readout_rows = "".join(
        f"<tr><th scope='row'>{html.escape(SHORT_NAMES[code])}</th>"
        + "".join(f"<td>{readout_score(code, method)}</td>" for method in
                  ("full_visual_profile", "axes_1_to_8", "regions_20", "regions_500", "nearby_16", "prevalence"))
        + f"<td>{int(by_type.loc[(code, 'axes_1_to_8'), 'folds']) if (code, 'axes_1_to_8') in by_type.index else '—'}</td></tr>"
        for code in ORDER
    )
    urban_axis = readout_pairs[(readout_pairs.code == "s2") & (readout_pairs.better == "axes_1_to_8")].iloc[0]
    assert urban_axis.ci_low > 0 and urban_axis.ci_high > 0
    readout_section = f"""<h3 class="subhead" id="prediction">How well do the visual results predict WSL types?</h3>
<p class="measure">We tested three descriptions of a place: the full set of measurements from its photograph (its <em>visual profile</em>), the first eight visual contrasts shown above (also called <em>axes</em>), and the visual region covering its location. The comparison uses 119,339 photographs in the central 15 km Zug view.</p>
<div class="wsl-explainer"><h3>The comparison: a guess from neighbouring WSL labels</h3><p>Hide a photographed place’s WSL type. Look up the WSL types at the 16 nearest photographed places available for comparison. If 12 are woodland, the hidden place receives a woodland score of 12 ÷ 16 = 0.75. This guess uses no photographs, only their locations and the neighbouring WSL labels.</p><p>Because nearby places often share a type, this is a demanding comparison: it already knows part of WSL’s map. Beating it shows that visual information helps beyond those neighbouring labels. Failing to beat it does not mean the visual results have no relationship to WSL types.</p></div>
<p class="measure">For each WSL type, every method sorts the tested places from most to least likely to belong to it. A higher score means that more of the correct places appear near the top. The score ranges from 0 to 1; it is not a percentage of places or land classified correctly.</p>
<div class="wsl-prediction-summary"><p><strong>Photographs and visual contrasts.</strong> Urban settlement shows the clearest advantage in this central view. The eight contrasts score {readout_score('s2', 'axes_1_to_8')}, the full photograph measurements {readout_score('s2', 'full_visual_profile')}, and neighbouring WSL labels {readout_score('s2', 'nearby_16')}. Repeating the comparison with different groups of places supports this advantage. The periurban advantage is less certain here; the wider Zug test below gives stronger evidence for it.</p><p><strong>Visual regions.</strong> Knowing a place’s visual region helps identify WSL types compared with knowing only how common each type is. However, the region maps do not outperform neighbouring WSL labels on average. They describe related, but different, divisions of the landscape.</p></div>
<details class="table-details wsl-prediction-details"><summary>Overall scores and results for each WSL type</summary><p>The score is called <em>average precision</em>. It rewards a method for putting places of the correct WSL type early in its ranked list. Common types are easier to rank well, so compare methods within a row. “Type frequency only” gives every place the same score, based on how common that type is.</p><p>Averaged equally across 14 types, the scores are {macro['full_visual_profile']:.3f} for full photograph measurements, {macro['axes_1_to_8']:.3f} for the eight contrasts, {macro['regions_20']:.3f}/{macro['regions_500']:.3f} for the 20/500-region maps, {macro['nearby_16']:.3f} for neighbouring WSL labels, and {macro['prevalence']:.3f} for type frequency alone.</p><p>We ran five test rounds, each hiding labels for a different group of 1 km squares. The final column counts rounds with enough examples to assess that type. A dash means it could not be assessed. Alpine landscapes have none in this view; quarry/landfill has two and tourism infrastructure four.</p><div class="table-wrap"><table><thead><tr><th scope="col">WSL type</th><th scope="col">Full photo measurements</th><th scope="col">First 8 contrasts</th><th scope="col">20-region map</th><th scope="col">500-region map</th><th scope="col">Neighbouring WSL labels</th><th scope="col">Type frequency only</th><th scope="col">Test rounds</th></tr></thead><tbody>{readout_rows}</tbody></table></div></details>
<details class="table-details"><summary>How to interpret this test</summary><p>We hid WSL labels for one group of 1 km squares at a time, then used labelled examples elsewhere to make the guesses. The photographs had already contributed to our visual maps. This test measures information already present in that analysis; only WSL labels were hidden.</p><p>The region-based guess uses the region at a photograph’s location, without inspecting the photograph itself. For the 500-region map, 14–32% of tested photographs fall in regions with no remaining labelled example after nearby places are excluded. Those cases receive a guess based on the overall frequency of each WSL type.</p><p>The test uses only the eight contrasts displayed here. Repeating the calculation with groups of places helps show uncertainty, but examining many types increases the possibility of a favourable result by chance. These comparisons have not been adjusted for that, so the findings remain exploratory.</p></details>"""
    comparison_section = f"""<section class="wsl-section" id="comparison">
<div class="section-head"><p class="eyebrow">01 / Map comparison</p><h2>WSL types and photograph-based regions</h2></div>
<p class="measure">Choose one WSL landscape type. The left map shows its extent in central Zug. The other two maps divide <em>the same 15 km area</em> into regions with similar measured appearance, at two levels of detail. The pale outline marks the selected WSL type on both.</p>
<div class="wsl-map-key"><div><strong>WSL type</strong><span>One of WSL’s overlapping landscape types, mapped from its own rules.</span></div><div><strong>20 visual regions</strong><span>The main differences in our photograph-based map.</span></div><div><strong>500 visual regions</strong><span>The same map divided more finely to show local variation.</span></div></div>
<div class="wsl-compare-controls"><label for="wsl-type-select">Choose a WSL type</label><select id="wsl-type-select">{options}</select></div>
<figure class="comparison-map"><img id="wsl-comparison-map" src="wsl-regions-s4.png" alt="Central Zug: WSL periurban area compared with the same photograph-based map divided into 20 and 500 regions" width="1950" height="760"><figcaption>Both maps come from the same visual analysis: 20 regions show broad differences; 500 reveal finer divisions. Colours identify visual regions, not WSL types. WSL labels played no part in making these maps. Alpine landscapes lie outside this central view.</figcaption></figure>
{stats_panel}
<div class="compare-reading"><p><strong>Map overlap:</strong> a WSL type can span several of our visual regions, while a visual region can cross WSL boundaries. For urban settlement, the largest overlap with a single broad visual region covers 68% of its WSL area. For periurban settlement, the largest overlap is 40%.</p><p><strong>How to interpret that:</strong> WSL’s types and our regions answer different questions. WSL uses mapped landscape criteria; our regions group places by visual qualities measured in photographs. Agreement is useful evidence of a relationship, but neither map is a definitive standard for judging the other.</p></div>
<h3 class="subhead">Visual contrasts by WSL type</h3>
<p class="measure">A visual contrast describes a recurring difference between photographs, such as built streets at one end and woodland at the other. Each column below is one of the first eight contrasts from our national analysis, found before consulting WSL’s map. Each row is a WSL type. Green and red show which end photographs from that type tend towards, compared with other mapped places in Zug. Dark squares indicate little difference; neither colour means better or worse.</p>
<figure class="axis-compare"><img src="wsl-axis-contrasts.png" alt="For each Zug WSL type, a heatmap shows whether photographs tend toward the low or high end of eight visual contrasts" loading="lazy" width="1700" height="1200"><figcaption>Numbers farther from zero indicate stronger differences. They are scaled by each contrast’s variation across WSL-covered photographic locations in Zug, so the columns can be compared. Each photographed 250 m square receives equal weight to limit the influence of densely photographed streets. This is a description of the existing photographs, not a separate prediction test. <a href="artifact-comparison.json">Download the numbers ↗</a><br>Photographic examples for each contrast: <a href="/atlas/direction-profiles/?axis=1">1</a> · <a href="/atlas/direction-profiles/?axis=2">2</a> · <a href="/atlas/direction-profiles/?axis=3">3</a> · <a href="/atlas/direction-profiles/?axis=4">4</a> · <a href="/atlas/direction-profiles/?axis=5">5</a> · <a href="/atlas/direction-profiles/?axis=6">6</a> · <a href="/atlas/direction-profiles/?axis=7">7</a> · <a href="/atlas/direction-profiles/?axis=8">8</a>.</figcaption></figure>
<div class="axis-examples"><article><h4>Visual contrast 4 · built streets ↔ woodland floor</h4><div class="pole-pair"><figure><img src="/atlas/direction-profiles/panoramas/1183310.webp" alt="Example at one end of contrast 4: residential street" loading="lazy"><figcaption>One end: residential street</figcaption></figure><figure><img src="/atlas/direction-profiles/panoramas/4003439.webp" alt="Example at the other end of contrast 4: leaf-covered woodland floor" loading="lazy"><figcaption>Other end: woodland floor</figcaption></figure></div><p>Photographs from mapped woodland locations tend toward the woodland-floor end; urban and periurban locations tend toward the built-street end. Season also contributes to this contrast. <a href="/atlas/direction-profiles/?axis=4">See more examples ↗</a></p></article><article><h4>Visual contrast 6 · built frontage ↔ cultivated fields</h4><div class="pole-pair"><figure><img src="/atlas/direction-profiles/panoramas/5254023.webp" alt="Example at one end of contrast 6: residential road and buildings" loading="lazy"><figcaption>One end: built frontage</figcaption></figure><figure><img src="/atlas/direction-profiles/panoramas/1263206.webp" alt="Example at the other end of contrast 6: open cultivated fields" loading="lazy"><figcaption>Other end: cultivated fields</figcaption></figure></div><p>Photographs from mapped urban and periurban locations tend toward the built end; large-field and diverse farmland tend toward the cultivated-field end. <a href="/atlas/direction-profiles/?axis=6">See more examples ↗</a></p></article></div>
<p class="readout">These four photographs illustrate the national contrasts; they are not necessarily from Zug. The descriptions summarize words associated with each contrast in image captions. Season, road surfaces and capture conditions can also contribute, so the descriptions do not apply to every photograph.</p>
{readout_section}
</section>"""
    page = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta name="robots" content="noindex,nofollow,noarchive"><meta name="theme-color" content="#000000">
<meta name="description" content="A research comparison of WSL landscape types with visual patterns measured in street-level photographs of Zug.">
<title>Zug / WSL experiment · Landscape Signatures</title><link rel="icon" href="/favicon.svg" type="image/svg+xml">
<link rel="stylesheet" href="/site.css"><link rel="stylesheet" href="/WSL_Experiment/style.css"></head>
<body><a class="skip" href="#main">Skip to content</a><header class="masthead"><a class="brand" href="/"><img src="/favicon.svg" width="30" height="30" alt=""><span>Landscape Signatures<small>Patterns, Perceptions, and Place</small></span></a><nav aria-label="Main site"><a href="/#/finding">Overview</a><a href="/#/atlas">Atlas</a><a href="/#/cities">Cities</a><a href="/#/findings">Discoveries</a><a href="/#/methods">How it works</a></nav></header>
<main id="main"><section class="wsl-hero"><h1 class="visually-hidden">Zug landscape comparison</h1><p class="eyebrow">WSL / Landscape Signatures · Zug</p><div class="wsl-status"><strong>What we found.</strong> The visual patterns measured in photographs correspond to some WSL landscape types. Photographs help identify urban and periurban locations in the comparisons below. Our visual regions also overlap WSL types, but their boundaries differ. Throughout, we compare with the type mapped at a photograph’s location; that type may not be visible in the photograph.</div><div class="wsl-primer"><div><strong>WSL’s map</strong><p>Its preliminary Zug typology maps characteristic landscape types using spatial criteria. Types can overlap at the same place.</p></div><div><strong>Our visual map</strong><p>A computer-vision model measures visual qualities in parts of street-level photographs. We combine these measurements to describe each view, group places with similar measured appearance, and estimate patterns between photographs. WSL’s types were not used to make this map.</p></div></div><div class="jump"><a href="#comparison">Compare the maps ↓</a><a href="#prediction">Prediction test ↓</a><a href="#result">Wider-area test ↓</a><a href="#maps">Photo coverage ↓</a><a href="#photos">Zug photographs ↓</a></div></section>
{comparison_section}
<section class="wsl-section" id="result"><div class="section-head"><p class="eyebrow">02 / Wider-area test</p><h2>What the photographs tell us across Zug</h2></div><div class="split"><p>This test uses 132,975 photographs across the supplied WSL study area, extending beyond the central view above. We compare two ways of measuring each image: a general computer-vision model and our landscape measurements assembled from image parts. Both are compared with the same <a href="#prediction">guess from neighbouring WSL labels</a>.</p><p>Photographs help distinguish urban, periurban and woodland locations from other mapped types. <strong>Periurban settlement</strong> shows the clearest additional information beyond neighbouring WSL labels. For most other types that advantage is uncertain; orchards and scattered settlement are easier to anticipate from those neighbouring labels.</p></div><p class="measure">In the chart, turquoise uses the general image measurements; orange uses our landscape measurements. White uses neighbouring WSL labels without images. Grey uses only how common the type is. Farther right means a better ranking, not a larger percentage classified correctly.</p><figure class="paired"><img src="existing-comparison.png" alt="Ranking scores for six WSL types compare our landscape measurements, general image measurements, neighbouring WSL labels, and type frequency alone." width="1680" height="860"><figcaption>For each WSL type, the methods try to place its photographed locations ahead of other locations in a ranked list. Compare the methods within each row: common types are easier to rank well than rare types. The same locations are tested by every method.</figcaption></figure><figure class="paired"><img src="paired-uncertainty.png" alt="Differences in ranking score between general image measurements and neighbouring WSL labels for six WSL types, with uncertainty intervals." width="1760" height="820"><figcaption>Each dot is the general image score minus the score from neighbouring WSL labels. The line is a 95% uncertainty interval, estimated by repeating the calculation with different groups of places. A line entirely right of zero supports a photograph advantage; one crossing zero leaves the difference uncertain. Periurban settlement has the clearest photograph advantage here.</figcaption></figure><p class="readout">The tests cover different areas: the central test includes contrasts and region labels, while the wider test compares two complete image descriptions. The photographs contributed to the existing landscape analysis; these tests assess the information it already contains. Neither test verifies that the mapped WSL type is visible in a particular image.</p></section>
<section class="wsl-section" id="maps"><div class="section-head"><p class="eyebrow">03 / Coverage</p><h2>Reference map and photograph coverage</h2></div><p class="measure">WSL’s preliminary map has 15 types, and several can cover the same place. Our photographs concentrate along roads and in settlements. The comparison therefore represents photographed surroundings more fully than areas away from them.</p><figure class="overview"><img src="coverage-overview.png" alt="Two maps of Zug: the number of WSL types overlapping at each place and the number of photographed locations in each 100 m square." loading="lazy" width="1950" height="900"><figcaption>Left: the number of overlapping WSL types. Right: the number of photographs per 100 m square. Of the 155,351 photographs in the study collection, 132,975 lie within at least one WSL type and enter the wider-area test. The pale outline marks the supplied WSL coverage. Dark areas have no mapped type (left) or no photograph (right).</figcaption></figure><p class="measure">Below, each row follows one type: urban settlement or woodland. The left column shows WSL’s labels at photographed locations; the middle shows scores from the general image measurements; the right shows scores from neighbouring WSL labels.</p><figure class="score-map"><img src="capture-score-maps.png" alt="Six maps compare WSL urban and woodland labels with scores from photographs and from neighbouring WSL labels." loading="lazy" width="2720" height="1840"><figcaption>Each hexagon summarizes photographs taken there. On the left, brighter means a greater share lie inside the WSL type. In the other columns, brighter means a higher average position in that method’s ranked list. The colours therefore show spatial patterns on different scales, not directly comparable probabilities. Blank areas have no displayed observations.</figcaption></figure><div class="wsl-score-stats"><p>Ranking scores for these two examples:</p>{map_score_stats}<p>Higher means better ranking. The uncertainty chart above shows whether a difference is convincing.</p></div></section>
<section class="wsl-section" id="photos"><div class="section-head"><p class="eyebrow">04 / Photographs</p><h2>Views from Zug</h2></div><p class="measure">These views from Zug illustrate the material being measured: fields, woodland, buildings, roads and a lakeshore. They were selected to show that range, not to verify particular WSL types.</p><div class="photo-grid">{gallery}</div></section>
<section class="wsl-section" id="details"><div class="section-head"><p class="eyebrow">05 / Method</p><h2>How the comparison was made</h2></div><div class="steps"><article><span>01</span><h3>Keep overlapping WSL types</h3><p>A place can belong to several WSL types. We assess each type separately and retain overlaps. Locations outside all supplied types are excluded because an unmapped place does not necessarily lack those landscape qualities.</p></article><article><span>02</span><h3>Measure the photograph two ways</h3><p>For the wider-area test, “general image measurements” come from DINOv3, a computer-vision model. “Our landscape measurements” combine patterns found in small image parts. Examples with known WSL map labels show which measurements tend to accompany each type. The underlying visual models stay unchanged.</p></article><article><span>03</span><h3>Keep the tested places separate</h3><p>In each of five rounds, we hide WSL labels for a different group of 1 km squares. Examples used to make predictions must be at least 250 m from the tested locations; known duplicate and closely related photographs are also excluded. Every method faces the same test locations.</p></article><article><span>04</span><h3>Report the limits</h3><p>We repeat the score calculation with different groups of places to show how much the result varies. The wider-area test supports additional information from photographs for periurban settlement. For most types, an advantage over neighbouring WSL labels remains uncertain.</p></article></div><details class="table-details"><summary>Full results for every WSL type</summary><p>The photograph counts refer to recorded captures: when a capture has several views, we average their measurements. These average-precision scores measure ranking, not the percentage of places classified correctly. Compare methods within each row. A dash means the type could not be assessed. Alpine landscapes lack enough examples; quarry and tourism have too few test rounds with sufficient examples for a firm conclusion.</p><div class="table-wrap"><table><thead><tr><th scope="col">WSL type</th><th scope="col">Photographs at mapped locations</th><th scope="col">General image measurements</th><th scope="col">Our landscape measurements</th><th scope="col">Neighbouring WSL labels</th></tr></thead><tbody>{''.join(rows)}</tbody></table></div></details><p class="measure">An earlier version did not adequately separate neighbouring and related photographs. Those results are excluded; the wider-area test shown here uses the separation described above.</p></section>
<section class="wsl-end"><p class="eyebrow">Research context</p><p>WSL’s characteristic landscape types for Zug are preliminary and were supplied for this comparison. We use the original, overlapping type boundaries, as WSL recommended. We do not use the final display map, which fills gaps and chooses which type to show where types overlap. The supplied map files are not distributed here. <a href="https://www.dora.lib4ri.ch/wsl/item/wsl:43029">Read the WSL prototype report ↗</a></p><p>The visual measurements and regions were developed before this WSL comparison. WSL labels are used to assess their relationship with the mapped types, not to redefine the visual regions or contrasts. <a href="/#/methods">How the visual map is built ↗</a></p></section></main><footer><span>Landscape Signatures · Research preview</span><a href="/">Back to the main site ↑</a></footer><script>const wslTypes={comparison_data};const pick=document.getElementById("wsl-type-select");const map=document.getElementById("wsl-comparison-map");function showWSLType(){{const code=pick.value, row=wslTypes[code];map.src="wsl-regions-"+code+".png";map.alt="Central Zug: "+row.name+" WSL extent compared with 20- and 500-region visual maps";for(const [id,value] of Object.entries({{"wsl-stat-area":row.area,"wsl-stat-regions":row.regions80,"wsl-stat-largest":row.largest+"%","wsl-stat-reverse":row.reverse+"%","wsl-stat-photographed":row.photographed+"%","wsl-stat-overlap":row.overlap+"%"}})){{document.getElementById(id).textContent=value}}}}pick.addEventListener("change",showWSLType);showWSLType();</script></body></html>"""
    # Figures retain readable filenames, but their content version must change
    # when copy or labels change so returning visitors do not see cached labels.
    for asset in out.iterdir():
        if asset.is_file() and asset.suffix in {".png", ".webp", ".json"}:
            versioned = f"{asset.name}?v={_sha(asset)[:12]}"
            for attr in ("src", "href"):
                for quote in ('"', "'"):
                    page = page.replace(f"{attr}={quote}{asset.name}{quote}",
                                        f"{attr}={quote}{versioned}{quote}")
    page = page.replace('/WSL_Experiment/style.css"',
                        f'/WSL_Experiment/style.css?v={_sha(ROOT / "webapp_v2/wsl_experiment_style.css")[:12]}"')
    (out / "index.html").write_text(page)
    shutil.copy2(ROOT / "webapp_v2/wsl_experiment_style.css", out / "style.css")
    assert "WSL_Experiment" not in (stage / "index.html").read_text()
    assert not list(out.glob("*.gpkg"))
    manifest = {"page": "/WSL_Experiment/", "status": "unlisted preliminary direct comparison",
                "source_receipt_sha256": _sha(receipt_path), "photos": photos,
                "files": {p.name: _sha(p) for p in sorted(out.iterdir()) if p.is_file()}}
    (WORK / "website_page_receipt.json").write_text(json.dumps(manifest, indent=2))
    return {"page": manifest["page"], "source_receipt_sha256": manifest["source_receipt_sha256"],
            "asset_count": len(manifest["files"]), "photo_count": len(photos)}


if __name__ == "__main__":
    print(json.dumps(package_wsl_experiment(ROOT / "v2_data/cloudflare_main_v2_20261008"), indent=2))
