"""One native-coordinate atlas with independent imagery and measured layers."""
from pathlib import Path
import hashlib
import shutil
from bs4 import BeautifulSoup

HERE=Path(__file__).resolve().parent

def apply_atlas_pages(stage,base,report):
    stage,base,report=map(Path,(stage,base,report))
    directory=stage/'atlas';directory.mkdir(exist_ok=True)
    # Incremental staging can retain files from an earlier renderer.
    (directory/'point-gradient-worker.js').unlink(missing_ok=True)
    soup=BeautifulSoup((stage/report/'manifold/map.html').read_text(),'html.parser')
    tag=soup.new_tag('base',href='/'+str(report/'manifold')+'/');soup.head.insert(0,tag)
    soup.body['data-view']='map'
    soup.title.string='Atlas · Landscape Signatures'
    aside=soup.find('aside');aside.h1.string='The visual atlas'
    soup.select_one('#field')['aria-label']='Interactive atlas of visual profiles, regions and photograph locations'
    aside.find('p').string='Explore Switzerland’s landscapes. Combine visual character, geographic regions and photographic evidence over aerial imagery.'
    fragment=BeautifulSoup('''<section id="atlas-layers" aria-label="Map layers">
<h2>Map layers</h2><p class="fine">Switch layers on and adjust their opacity.</p>
<div class="atlas-layer"><label><input id="layer-imagery" type="checkbox" checked> Aerial imagery</label><label class="opacity-label" for="opacity-imagery">Imagery opacity</label><input id="opacity-imagery" type="range" min="0" max="100" value="70"><p class="fine">SWISSIMAGE · © swisstopo. Orientation only; imagery did not determine these results.</p></div>
<div class="atlas-layer"><label><input id="layer-field" type="checkbox"> Earlier adaptive field</label><label class="opacity-label" for="opacity-field">Field opacity</label><input id="opacity-field" type="range" min="0" max="100" value="100"><p class="fine">Earlier sparse-atom generation. Its dynamic local colours and photograph dots are a separate model from the current map layers.</p></div>
<div class="atlas-layer"><label><input id="layer-regions" type="checkbox"> Geographic regions</label><label class="opacity-label" for="opacity-regions">Regions opacity</label><input id="opacity-regions" type="range" min="0" max="100" value="60"><details><summary>Region detail and support</summary><label for="region-family">Combine nearby photographs</label><select id="region-family"><option value="n">Adapt to image coverage</option><option value="h">Choose a smoothing distance</option></select><label for="region-level">Photographic support / smoothing</label><select id="region-level"></select><label for="region-cut">Number of regions: <output id="region-cut-value">20</output></label><input id="region-cut" type="range" min="2" max="200" step="1" value="20"><p class="fine">More regions reveal finer divisions of the same hierarchy. More photographs per estimate usually require a wider surrounding area. Similar region colours indicate similar mean profiles; membership changes can change the colours.</p></details></div>
<div class="atlas-layer"><label><input id="layer-axis" type="checkbox"> A visual axis</label><label for="axis">Choose an axis</label><select id="axis"></select><label class="opacity-label" for="opacity-axis">Axis opacity</label><input id="opacity-axis" type="range" min="0" max="100" value="60"><div class="axis-scale" aria-label="Axis score from low in blue to high in red"></div><p class="fine">Blue: low scores · Red: high scores. Neither end is better. Axis colours have a different meaning from similarity and region colours.</p></div>
<p id="atlas-layer-status" class="fine" role="status"></p>
<details id="axis-interpretation" hidden><summary>Photographs and words for the earlier axis</summary><div id="axis-evidence"></div></details>
<details><summary>What these layers measure</summary><p class="fine">The main colour field starts from each supported photograph at its actual location. Nearby colours blend for display and fade where photographs are sparse. National colours use a national frame; city colours refit three display directions to nearby photographs. These colours cannot preserve every difference in the full visual profile. Geographic regions are shown at capture locations, using the saved surrounding estimates. Direction maps draw 50 m averages at photograph locations, with a separate ranking of directions using 500 m averages. Uniqueness and homogeneity describe how geographically concentrated or dispersed the closest photographic look-alikes are. Display detail does not imply finer measurement accuracy.</p><p class="fine">Region cuts summarize a continuous field at a chosen geographic scale. Axis colours mark low and high measured scores. Homogeneity is the weighted share of closest-analogue pairs beyond the chosen distance; uniqueness is its complement. These descriptive indices do not establish historical change or validated human equivalence.</p><p class="fine">Analogue matching uses the existing full visual representation without training a geographic predictor. Match strength, retained support and analogue-count sensitivity accompany the score. <a href="/atlas/visual_analogue_dispersion/evidence/">Calculation and interpretation</a>.</p><p class="fine">The earlier adaptive field, region maps and axes are from another model generation. Stacking their colours with current maps is visual comparison, not a combined scientific score. Opacity changes appearance only.</p></details>
</section>''','html.parser')
    current=BeautifulSoup((HERE/'current-atlas-controls.html').read_text(),'html.parser').div
    for link in current.select('a[href="/atlas/localizability_review/"]'):
        link['href']='/atlas/visual_analogue_dispersion/evidence/'
    imagery=fragment.select_one('#layer-imagery').find_parent(class_='atlas-layer')
    imagery.insert_after(current)
    earlier=fragment.new_tag('details',id='earlier-map-controls')
    summary=fragment.new_tag('summary');summary.string='Earlier sparse-atom maps';earlier.append(summary)
    explanation=fragment.new_tag('p',attrs={'class':'fine'})
    explanation.string='These layers are from the preceding sparse-atom analysis. Keep their axes and region numbers separate from the current model.'
    earlier.append(explanation)
    for id_ in ('layer-field','layer-regions','layer-axis'):
        earlier.append(fragment.select_one('#'+id_).find_parent(class_='atlas-layer').extract())
    earlier.append(fragment.select_one('#axis-interpretation').extract())
    current.insert_after(earlier)
    # Keep all switches scannable; help remains available beside each layer.
    for layer in fragment.select('.atlas-layer:not([data-layer])'):
        paragraphs=layer.find_all('p',recursive=False)
        if paragraphs:
            detail=fragment.new_tag('details'); summary=fragment.new_tag('summary');summary.string='About this layer';detail.append(summary)
            for paragraph in paragraphs:detail.append(paragraph.extract())
            layer.append(detail)
    before=soup.find(id='colourChoices').find_previous('label');before.insert_before(fragment)
    # The inherited local-colour controls and counts belong to the earlier
    # instrument. Keep them reachable without presenting them as current data.
    older=soup.select_one('#earlier-map-controls')
    colour=soup.select_one('#colourChoices')
    colour_help=colour.find_next_sibling('p')
    for node in (before,colour,colour_help):older.append(node.extract())
    for id_ in ('pointChoices','pointSize'):
        older.append(soup.select_one('#'+id_).find_parent(class_='control').extract())
    older.append(soup.select_one('#fidelity').extract())
    width_control=soup.select_one('#width').find_parent(class_='control')
    width_control.find('label').contents[0].replace_with('Map width: ')
    instruction=aside.find('p',string=lambda value:value and value.startswith('Drag inside the square'))
    if instruction:instruction.string='Click the map for local statistics and photographs. Drag to pan and scroll to zoom. Choose a city or a width preset for a closer view. The earlier adaptive field also has a movable comparison square.'
    for node in soup.select('main .panel'):
        if 'Photographed places' in node.get_text():node.string='Aerial imagery © swisstopo · Maps in Swiss coordinates'
    toggle=soup.new_tag('button',attrs={'id':'atlas-overlay-toggle','type':'button','aria-label':'Main visual profile map','aria-pressed':'true','aria-controls':'layer-current-profile','title':'Toggle only the main visual profile map. Imagery, axes and regions stay independently selectable.'})
    toggle.string='Hide main map'
    soup.find('main').append(toggle)
    css=soup.new_tag('style');css.string='''#atlas-layers{margin:16px 0;border-top:1px solid #333;padding-top:14px}#atlas-layers h2{font-size:21px}#atlas-layers h3{font-size:16px;margin:22px 0 4px}#atlas-layers label{display:block;font-size:13px;margin:10px 0}#atlas-layers input[type=checkbox]{width:auto;margin-right:6px}#atlas-layers input[type=range]{width:100%;margin:5px 0}#atlas-layers input[type=number]{width:100%;padding:7px;background:#101010;color:#fff;border:1px solid #666}.atlas-layer{border-top:1px solid #292929;padding:6px 0}#atlas-layers .opacity-label{font-size:11px;color:#aaa;font-weight:400}#atlas-layers details{margin:10px 0}#atlas-layers summary{font-size:12px;cursor:pointer}.axis-scale{height:8px;background:linear-gradient(90deg,#3b4cc0,#f7f7f7,#b40426);margin-top:10px}.current-legend{width:100%;max-width:310px;height:auto;display:block;margin:10px 0}.current-direction-gradient{height:12px;width:100%;margin-top:12px;background:linear-gradient(90deg,#3b4cc0,#7b91cc,#dddddd,#d88980,#b40426)}#current-axis-range{font-size:11px;color:#ccc;margin-top:3px}#earlier-map-controls{border-top:1px solid #555;padding-top:13px;margin-top:18px}#earlier-map-controls>summary{font-size:14px;font-weight:600}#atlas-layer-status{min-height:16px}#axis-evidence .axis-photos{grid-template-columns:1fr 1fr}#axis-evidence h2{font-size:16px}#axis-interpretation[hidden]{display:none}.axis-current-examples{display:grid;grid-template-columns:1fr 1fr;gap:8px;margin-top:12px}.axis-current-examples figure{margin:0;min-width:0}.axis-current-examples .thumb{height:128px;width:144px;max-width:100%;background-repeat:no-repeat;background-color:#111;background-size:1152px 2040px}.axis-current-examples figcaption{font-size:11px;color:#ddd;margin-top:5px;line-height:1.35}#current-axis-ranking{color:#bcbcbc}''';soup.head.append(css)
    toggle_style=soup.new_tag('style');toggle_style.string='''#atlas-overlay-toggle{position:absolute;right:16px;top:16px;z-index:5;min-height:40px;padding:10px 15px;border:1px solid #aaa;border-radius:4px;background:#0b0b0b;color:#fff;font:600 13px Areal,Arial,sans-serif;box-shadow:0 2px 12px #0008;cursor:pointer}#atlas-overlay-toggle:hover{background:#242424}#atlas-overlay-toggle:focus-visible{outline:2px solid #fff;outline-offset:3px}#profile{top:68px;max-height:calc(100% - 84px)}body[data-earlier-field-visible="false"] #profile,body[data-earlier-field-visible="false"] #readout,body[data-earlier-field-visible="false"] #loading,body[data-earlier-field-visible="false"] .crop-tools{display:none!important}''';soup.head.append(toggle_style)
    for filename in ('atlas-layers.js','atlas-inspector.js','atlas-inspector.css','homogeneity-field.js','homogeneity-field-worker.js','plonk-field-worker.js','separation-field-worker.js','analogue-dispersion-worker.js','axis-field.js','axis-field-worker.js','point-field32-worker.js','axis-rank-worker.js','axis-evidence.js','axis-evidence.css','region-explorer.js','region-explorer-worker.js','current-atlas-controls.css'):
        shutil.copy2(HERE/filename,directory/filename)
    evidence=stage/base/'axis_overlay_v1style_20260928/axis-evidence.json';shutil.copy2(evidence,directory/'axis-evidence.json')
    link=soup.new_tag('link',rel='stylesheet',href='/atlas/axis-evidence.css');soup.head.append(link)
    script_hash=hashlib.sha256(b''.join((HERE/name).read_bytes() for name in ('atlas-layers.js','atlas-inspector.js','atlas-inspector.css','homogeneity-field.js','homogeneity-field-worker.js','plonk-field-worker.js','separation-field-worker.js','analogue-dispersion-worker.js','axis-field.js','axis-field-worker.js','point-field32-worker.js','axis-rank-worker.js','region-explorer.js','region-explorer-worker.js','current-atlas-controls.css','direction-profiles.js','direction-profiles.css'))+(directory/'region_explorer/index.json').read_bytes()).hexdigest()[:12]
    for css_path in ('/atlas/atlas-inspector.css','/atlas/current-atlas-controls.css','/atlas/direction-profiles/direction-profiles.css'):
        soup.head.append(soup.new_tag('link',rel='stylesheet',href=css_path+'?v='+script_hash))
    script=soup.new_tag('script',src='/atlas/atlas-layers.js?v='+script_hash)
    app=soup.find('script',src=lambda v:v and v.startswith('app.js'));app.insert_before(script)
    shutil.copy2(HERE/'manifold.js',directory/'app.js')
    app['src']='/atlas/app.js?v='+hashlib.sha256((HERE/'manifold.js').read_bytes()).hexdigest()[:12]
    for dependency in ('/atlas/homogeneity-field.js','/atlas/atlas-inspector.js','/atlas/region-explorer.js','/atlas/axis-field.js','/atlas/direction-profiles/direction-profiles.js'):
        script.insert_before(soup.new_tag('script',src=dependency+'?v='+script_hash))
    script=soup.new_tag('script',src='/atlas/axis-evidence.js');soup.body.append(script)
    (directory/'index.html').write_text(str(soup))
    return {'one_map':True,'coordinate_system':'EPSG:2056','layers':['aerial imagery','regions','axis scores','similarity profiles','photograph locations'],'independent_opacity':True,'independent_main_gradient_toggle':True,'abstract_basemaps':False,'legacy_layer_links_migrated':True}
