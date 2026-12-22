"""Integrate the released two-component model into one measured photo example.

The public example is a bounded extraction from the frozen instrument, never a
refit. See the source/data receipt in assets/methods-current-example.json.
"""
from pathlib import Path
import json
import shutil
import hashlib
from bs4 import BeautifulSoup

HERE = Path(__file__).resolve().parent


def _replace(section, html):
    section.clear()
    for node in list(BeautifulSoup(html, 'html.parser').contents):
        section.append(node)


def apply_multilevel_methods(soup, path):
    main = soup.find('main')
    main.find('h1').string = 'From image parts to landscape geography.'
    main.find('p', class_='eyebrow').string = 'How it works'
    main.find('p', class_='lead').string = (
        'Start with the visible parts of this photograph near Mezzovico-Vira. Computer vision '
        'models describe their visual qualities and arrangement. Comparing and combining '
        'these profiles across photographed places lets us assemble a geography of '
        'continuities and differences in the landscape.')
    nav = main.find('nav')
    for a, label in zip(nav.find_all('a')[:4], ('1 · Patches', '2 · Atoms', '3 · Visual profiles', '4 · Geographic structure')):
        a.string = label

    patches = soup.find(id='patches')
    patches.find('h2').string = 'Keep visible evidence at its original position.'
    patches.find('p').string = (
        'This perspective view has 64 grid cells, of which 62 are retained. Select a square '
        'to inspect its measured visual features. The two masked cells are absent observations, '
        'not zero-valued patches. Each view from a panorama keeps its own grid.')
    patches.select_one('.panel > p.small').string = (
        'Each retained patch is described by a small combination of learned visual patterns, called atoms. '
        'Here you can inspect its five strongest normalized activations.')

    atoms = soup.find(id='atoms')
    atoms.find(class_='stepno').string = '02 / Patch measurements → region atoms'
    atoms.find('h2').string = 'See recurring visual patterns, and where they occur.'
    atoms.find('p').string = (
        'An atom is a learned dictionary element whose weighted contribution helps reconstruct '
        'a patch’s embedding, the computer-vision model’s numerical description of its appearance. '
        'The DINOv3 ViT-L patch dictionary contains 32,768 such elements, with only a small number '
        'active at each position. “Region” here means a part of an image. These responses let us '
        'trace recurring visual patterns within and between photographs.')
    atoms.find(class_='subtle').string = (
        'Atom responses are measurements, not object outlines. The selection rule and any '
        'descriptive word associations are recorded with the example; a word is not a validated '
        'name for everything an atom responds to.')

    _replace(soup.find(id='scene'), '''
      <span class="stepno">03 / Atoms and their positions → visual profiles</span>
      <h2>Describe the scene from all its observed parts.</h2>
      <p>The model reads the retained atom responses together with their original positions. It estimates the visual ingredients of a scene and how those ingredients are arranged, producing a profile that we can compare across photographs. Axes describe the main contrasts within these profiles.</p>
      <div class="layout">
        <figure class="scorefigure"><div class="photo"><img src="methods_assets/ridge_original.jpg" alt="The same Mezzovico-Vira photograph with its original patch positions retained"><div class="scoregrid" id="current-support-grid" aria-label="Original patch positions and excluded cells"></div></div><figcaption>The same 62 observed positions support the scene estimate. This grid shows retained support, not an axis contribution map.</figcaption></figure>
        <div class="panel"><h3>This photograph’s visual profile</h3><p class="small">The first eight axes, ordered by explained scene variation. Higher and lower scores describe contrasts, not quality.</p><div id="current-view-profile"></div><p class="small">Eight axes are shown for readability. The <a href="methods_assets/current_model_example.json">example data</a> retain all 2,112 scores.</p></div>
      </div>
      <div class="method-reading"><div><h3>Why retain arrangement?</h3><p>Similar visual ingredients can form different scenes. On held-out captures, including arrangement improved prediction of missing image parts against the tested content-only alternatives.</p></div><div><h3>How much can we infer?</h3><p>Missing patches reduce the evidence available. The model records both their number and their positions, and measures score sensitivity using simulated masks. This concerns missing visual evidence, not certainty about a landscape’s meaning.</p></div></div>
      <details class="method-detail"><summary>What the 2,112 coordinates represent</summary><p>A 2,048-dimensional basis summarizes recurring atom mixtures. With that basis fixed, 64 learned configuration coordinates describe how content varies across the original grid. Content and arrangement are estimated jointly for each image, then their combined coordinates are rotated into axes ordered by scene-field variation. Axes can mix content and arrangement.</p><p>These are model dimensions, not 2,112 established landscape concepts. GPS, image-source labels, captions and the unmasked whole-image descriptor are not inputs to the visual score. Geographic evidence did not shape these released axes.</p></details>
    ''')

    _replace(soup.find(id='geography'), '''
      <span class="stepno">04 / Visual profiles → geographic fields and regions</span>
      <h2>Assemble geographic structure from recurring visual qualities.</h2>
      <p>Across many photographed places, the profiles reveal which visual qualities recur nearby, where they change, and which distant places resemble one another. We combine nearby capture profiles at stated spatial scales to describe a continuous geographic field. A hierarchy then joins neighbouring estimates by their visual similarity, producing regional divisions that can be explored from broad to fine.</p>
      <div class="method-reading"><div><h3>What makes a region?</h3><p>Its structure comes from measured visual profiles and their spatial relationships. Choosing more regions shows finer divisions of the same hierarchy; it does not establish that landscapes fall into a fixed set of types.</p></div><div><h3>What changes with scale?</h3><p>Small neighbourhoods preserve local differences. Larger neighbourhoods summarize broader recurrence. The averaging footprint and the number of regional divisions are distinct choices, and the atlas exposes them.</p></div></div>
      <h3>A geographic prediction for this recorded place</h3>
      <p>A complementary geographic model learns the recurring visual structure associated with location. The comparison below shows this panorama’s measured profile alongside that geographic prediction. It is one way to examine the relationship between a photographed scene and the wider pattern around it.</p>
      <div class="layout"><figure class="method-location"><div class="method-imagery"><img id="current-location-image" alt="Aerial imagery around this photograph’s recorded location"><span class="method-camera" aria-label="Recorded camera location"></span></div><figcaption>Recorded camera location near Mezzovico-Vira. Aerial imagery: © swisstopo. The image extent is for orientation.</figcaption></figure><div class="panel"><h3>Observed and predicted profiles</h3><div class="method-legend"><span><i class="observed-key"></i>Recorded panorama</span><span><i class="predicted-key"></i>Place prediction</span></div><div id="current-place-profile"></div><p class="small">Both series use the same axes. The panorama summarizes its observed views; the geographic prediction uses a common full-grid reference. Their differences are descriptive, not calibrated prediction errors.</p></div></div>
      <div class="method-reading"><div><h3>A capture counts once.</h3><p>Each recorded capture has equal total weight. This panorama’s four views share that weight; taking more views of one capture does not multiply its contribution.</p></div><div><h3>Keep observation and prediction distinct.</h3><p>The released geographic predictor was fitted to the frozen visual representation. It estimates recurring visual structure; it did not create or rename the visual axes. The regional maps are calculated from the observed capture profiles.</p></div></div>
      <details class="method-detail"><summary>Uniqueness, homogeneity and photographic look-alikes</summary><p>For each capture, compare all 2,112 coordinates of its existing visual profile with original reference photographs having the same number of supported views. Exclude the query and its known acquisition group. The 32 closest analogues form the main comparison, with balanced total weight per acquisition group. Unknown groups remain unresolved; they are not certified independent. The weighted comparison includes all ordered pairs, including an analogue paired with itself.</p><p><b>Homogeneity</b> measures the weighted share of pairs of these analogues farther apart than the chosen distance. <b>Uniqueness</b> is the complementary share within that distance. A single remote cluster of look-alikes does not imply high dispersion merely because it is far from the query. The default distance is 20 km; 1, 5, 50 and 100 km are also available. These are comparison settings, not natural boundaries.</p><p>The reference bank retains up to 262,144 original captures selected through 250 m geographic and supported-view-count sampling strata. No profiles are averaged into those strata. They control reference density and computational cost, and do not determine the map resolution. Retrieval from this bank approximates exhaustive corpus matching.</p><p>Match gain is the reduction in weighted mean squared visual distance to the nearest analogues relative to the same-format reference population. It is a relative match-strength diagnostic, not a probability of sameness. Retained image support, analogue support, known-group share and the maximum change at 20 km from using 16 or 64 analogues are shown separately. They do not multiply the index.</p><p>No additional geographic model is trained. Format matching reduces one confound but does not eliminate differences of mask, viewpoint, source or season. The score describes geographic repetition of these visual profiles; human-perceived sameness and change through time remain separate questions.</p><p>Atlas colour uses a fixed national linear stretch between the 2nd and 98th percentile index values at each distance; values beyond the endpoints share their colours. The legend reports the actual index values. This changes display contrast, not the measured score, and is fixed across zooms and places. 3D height remains on the raw 0–1 scale. The Atlas displays the original capture positions, with opacity reduced in proportion to retained image support. This changes visibility, not the index. The 3D field averages individual indices within its existing display footprints. Unsupported values stay missing. <a href="/atlas/visual_analogue_dispersion/DISPERSION.json">Calculation record</a> · <a href="/atlas/visual_analogue_dispersion/evidence/">How it is calculated</a>.</p></details>
      <details class="method-detail"><summary>The geographic predictor’s scale and limits</summary><p>The predictor uses a 2,048 m kernel scale to model nearby recurrence. This determines geographic influence, not map-pixel resolution, the neighbourhood scale selected in a regional map, or a natural region size. Independent geographic and source-transfer checks remain incomplete.</p></details>
      <p class="small">This photograph was in the training population: it demonstrates the method, not an independent test of geographic prediction.</p>
      <div class="method-meaning"><h3>From measured contrasts to landscape meaning</h3><p>Photographs at both ends of an axis show what changes; caption terms supply descriptive clues. An axis may also reflect season, weather or capture effects. Naming that accounts for those effects remains partial. Maps show where measured patterns recur, while the photographs let us judge what those patterns mean.</p><a href="/#/atlas" target="_top">Explore the atlas →</a></div>
    ''')

    # Keep the user's scene-graph gallery, and identify its separate role.
    scene_graph = soup.find(id='scene-graph')
    scene_graph.find('p').string = (
        'This separate pilot examines the same photograph’s parts, estimated depth and relations. '
        'It helps inspect the scene, but did not determine the visual profiles or geographic results above.')
    clustering = soup.find(id='clustering')
    if clustering:
        clustering.decompose()
    for link in list(soup.find_all('a', href=True)):
        href = link['href']
        if href == '#clustering' or ('clusters/' in href and '/archive/v1/' not in href):
            link.decompose()

    footer = main.find(class_='footer')
    _replace(footer, '''Example: Mezzovico-Vira, original corpus row 6,026,158. The photograph, its retained patch positions, atom measurements and current-model scores share a verified image identity. <a href="methods_assets/current_model_example.json">Measured values and provenance</a>. The scene-graph pilot retains its separate analysis record.''')
    for detail in main.find_all('details'):
        if 'Which analysis produced these maps?' in detail.get_text():
            detail.decompose()

    assets = Path(path).parent / 'methods_assets'
    assets.mkdir(exist_ok=True)
    for source, target in [('assets/methods-current-example.json', 'current_model_example.json'),
                           ('methods-current.js', 'current_model.js')]:
        shutil.copy2(HERE / source, assets / target)
    example = json.loads((assets / 'current_model_example.json').read_text())
    # The old inline payload/script must not leave old-axis values in the page.
    for script in list(soup.find_all('script')):
        if script.get('id') in ('example-data', 'current-example-data') or script.get('src', '').split('?')[0] == 'methods_assets/current_model.js' or (not script.get('src') and 'const d=JSON.parse' in script.get_text()):
            script.decompose()
    for old_style in soup.select('style#integrated-methods-style'):
        old_style.decompose()
    payload = soup.new_tag('script', id='current-example-data', type='application/json')
    payload.string = json.dumps(example, ensure_ascii=False).replace('</', '<\\/')
    soup.body.append(payload)
    version = hashlib.sha256((assets / 'current_model.js').read_bytes()).hexdigest()[:12]
    script = soup.new_tag('script', src=f'methods_assets/current_model.js?v={version}')
    soup.body.append(script)
    style = soup.new_tag('style', id='integrated-methods-style')
    style.string = '''
      .method-reading{display:grid;grid-template-columns:1fr 1fr;gap:28px;margin:30px 0 20px}
      .method-reading h3,.method-meaning h3{font-size:21px}.method-reading p{font-size:15px;line-height:1.6}
      .method-detail{border:1px solid #444;padding:15px 20px;font-size:14px}.method-detail summary{cursor:pointer}.method-detail p{margin:18px 0 0}
      .method-profile-row{display:grid;grid-template-columns:62px minmax(0,1fr);gap:8px;padding:9px 0;border-bottom:1px solid #252525;font-size:12px}
      .method-axis-label small{display:block;color:#aaa;font-size:10px}.method-score-track{height:17px;position:relative;margin:2px 0;background:linear-gradient(to right,transparent 49.7%,#777 49.7%,#777 50.3%,transparent 50.3%)}
      .method-score-bar{position:absolute;top:4px;height:9px;background:#8cafac}.method-score-bar.prediction{background:#c2bc96}
      .method-values{font-size:11px;color:#bbb;display:flex;gap:14px;justify-content:flex-end;margin-top:4px}
      .method-imagery{position:relative;background:#111;aspect-ratio:1;overflow:hidden}.method-imagery img{width:100%;height:100%;object-fit:cover}.method-location{margin:0}.method-location figcaption{font-size:13px;color:#aaa;margin-top:10px}
      .method-camera{position:absolute;left:50%;top:50%;width:12px;height:12px;margin:-6px;border:2px solid #fff;background:#9d352b;border-radius:50%;box-shadow:0 0 0 5px #0008}
      .method-legend{display:flex;gap:18px;flex-wrap:wrap;font-size:12px;margin:16px 0}.method-legend i{display:inline-block;width:14px;height:8px;margin-right:6px}.observed-key{background:#8cafac}.predicted-key{background:#c2bc96}
      .method-meaning{border-top:1px solid #444;padding-top:25px;margin-top:20px}.method-meaning p{font-size:16px}
      .method-atom-image{background-image:url('methods_assets/ridge_original.jpg');background-size:cover}.method-atom-image .heatmap{background:transparent}.method-atom-image .heatmap span{border:1px solid #fff2}
      #current-support-grid span{border:1px solid #fff5}#current-support-grid span.off{background:#000d}
      @media(max-width:650px){.method-reading{grid-template-columns:1fr;gap:0}.method-profile-row{grid-template-columns:55px minmax(0,1fr)}}
    '''
    soup.head.append(style)
