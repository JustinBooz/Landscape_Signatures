"""Public presentation of the existing v2 place field; scientific payloads stay intact."""
from pathlib import Path
import hashlib
import shutil
from bs4 import BeautifulSoup

HERE = Path(__file__).resolve().parent

def fragment(text):
    return BeautifulSoup(text, 'html.parser')


def apply_field_pages(stage, report):
    """Update the two delivered field pages and copy their shared application."""
    stage, report = Path(stage), Path(report)
    directory = stage / report / 'manifold'
    shutil.copy2(HERE / 'manifold.js', directory / 'app.js')
    version = hashlib.sha256((HERE / 'manifold.js').read_bytes()).hexdigest()[:12]
    for name in ('index.html', 'map.html'):
        path = directory / name
        soup = BeautifulSoup(path.read_text(), 'html.parser')
        is_map = name == 'map.html'
        aside = soup.select_one('aside')
        aside.h1.string = 'Earlier adaptive field' if is_map else 'The Swiss Manifold'
        aside.find('p').string = (
            'This is the preceding sparse-atom field. The current Atlas and Swiss Manifold use the newer instrument; these older values remain available for comparison.' if is_map else
            'Colours compare photographed surroundings. Height shows whether their closest photographic look-alikes are concentrated or geographically dispersed.')
        soup.title.string = ('Visual atlas' if is_map else 'Swiss Manifold') + ' · Landscape Signatures'
        soup.select_one('label[for="width"]').clear()
        soup.select_one('label[for="width"]').append(fragment('Comparison square: <output id="widthText">360 km</output>'))
        colours = soup.select_one('#colourChoices')
        colours.find_previous('label').string = 'Compare appearance'
        colours.select_one('[data-colour="local"]').string = 'Within this area'
        colours.select_one('[data-colour="national"]').string = 'Across Switzerland'
        colours.find_next_sibling('p').string = 'Local colours reveal differences inside the square. National colours keep the same reference wherever you look.'
        height = soup.select_one('#heightChoices')
        height.clear()
        height.append(fragment('<button data-height="homogeneity" class="active">Earlier resemblance</button><button data-height="rarity">Earlier rarity</button>' if is_map else '<button data-height="homogeneity" class="active">Homogeneity</button><button data-height="uniqueness">Uniqueness</button>'))
        soup.select_one('#heightExplain').string = ('These are the earlier model’s distant-resemblance scores.' if is_map else
            'Taller means closest photographic look-alikes are more dispersed beyond 20 km. Uniqueness reverses this index.')
        if not is_map:
            height.find_previous('label').string = 'What height shows'
            previous=soup.select_one('#separationControl')
            if previous:previous.decompose()
            controls=fragment('<div id="separationControl"><label for="separation-radius">Distance between look-alikes <output id="separation-radius-value">20 km</output></label><input id="separation-radius" type="range" min="0" max="4" value="2" step="1"><p class="fine">Measured comparisons: 1, 5, 20, 50 and 100 km. Height uses the same raw 0–1 index everywhere. These distances are comparison scales, not boundaries between landscape types.</p></div>')
            soup.select_one('#heightExplain').insert_after(controls)
            for selector in ('#recurrenceControl', '#rarityControl', '#localControl'):
                previous=soup.select_one(selector)
                if previous:previous.decompose()
        points = soup.select_one('#pointChoices')
        points.find_previous('label').string = 'Show photograph locations'
        points.find_next_sibling('p').string = 'Each dot is a photographed location. Its colour comes from the surrounding measured place; overlapping dots share a screen pixel.'
        points.select_one('[data-points="off"]').string = 'Hide locations'
        reading_copy='<summary>How to read this view</summary><p>Colour summarizes measured visual features. Homogeneity height measures the geographic spread of the closest photographic look-alikes. Uniqueness is its complement: look-alikes concentrated within the chosen distance. The raw 0–1 scale stays fixed across views. It is an index, not a probability of visual equivalence.</p><p>The existing model compares all 2,112 visual coordinates. Each capture is compared with reference photographs having the same number of supported views. The 32 closest form the main comparison; acquisition groups receive balanced influence. Using 16 and 64 gives a sensitivity check. No new geographic predictor is trained.</p><p>The reference bank retains up to 262,144 original captures from 250 m geographic and supported-view-count sampling strata. Those strata control reference density; they do not become map cells or define landscape resolution. It is an approximation to an exhaustive corpus search.</p><p>Click a place for match gain, retained image support, group counts and the distance curve. A broad spread of poor visual matches is weak evidence. Viewpoints, source and season can still affect the score. It does not establish historical homogenization or agreement with human perception.</p><p>Height stems fade in proportion to retained image support; their measured height is unchanged. The 3D field retains its existing 500 m display footprints. Individual capture scores are averaged within each footprint; the Atlas draws their recorded locations. No scoring grid is imposed on the photographs. <a href="/atlas/visual_analogue_dispersion/DISPERSION.json">Calculation record</a> · <a href="/atlas/visual_analogue_dispersion/evidence/">How it is calculated</a>.</p>'



        if is_map:
            # Earlier colour geometry remains available; its retired comparison
            # controls must not appear as an alternative current measurement.
            for selector in ('#heightChoices','#rarityControl','#localControl'):
                control_group=soup.select_one(selector)
                if control_group:
                    parent=control_group.find_parent(class_='control') or control_group
                    parent['hidden']=''
            control = soup.select_one('label[for="pointSize"]')
            control.clear();control.append(fragment('Place markers: <output id="pointSizeText">1.1 px</output>'))
            slider = soup.select_one('#pointSize');slider['min']='60';slider['max']='220';slider['value']='110'
            buttons = soup.new_tag('div', attrs={'class':'choices crop-tools'})
            buttons.append(fragment('<button id="frameCrop">Show square</button><button id="cropToView">Compare this view</button>'))
            soup.select_one('#presets').insert_after(buttons)
        divider = soup.select_one('aside .divider')
        if divider:
            paragraphs = divider.find_next_siblings('p')
            if paragraphs:
                paragraphs[0].string = ('Drag inside the square to move it; use its corners to resize it. Drag outside, or Shift-drag anywhere, to pan. Scroll to zoom the map. Colours update when you release the square. Click a place for details.' if is_map else
                    'Drag to rotate, scroll to change scale, and Shift-drag to move. Click a place for its scores and a link to photographs. Height describes the geographic spread of photographic look-alikes, not elevation.')
            if len(paragraphs)>1:
                details = soup.new_tag('details', attrs={'class':'field-details'})
                details.append(fragment(reading_copy))
                paragraphs[1].replace_with(details)
        if not is_map:
            for details in soup.select('aside details.field-details'):
                if details.find('summary') and details.find('summary').get_text(strip=True)=='How to read this view':
                    details.clear();details.append(fragment(reading_copy))
        # Native LV95 is now used for the analytical square and the flat map.
        for panel in list(soup.select('main .panel')):
            if 'Basemap © CARTO' in panel.get_text():
                panel.string = 'Photographed places · Swiss coordinate grid'
        style = soup.new_tag('style')
        style.string = '''html,body,main,canvas{background:#000!important}aside{background:#090909!important}.panel{background:rgba(0,0,0,.94)!important}.crop-tools{margin-top:10px}.field-details{margin:14px 0;font-size:12px}.field-details summary{cursor:pointer;color:#eee;line-height:1.5}.field-details p{font-size:12px}.field-details[open]>summary{margin-bottom:12px}#readout{pointer-events:none}#profile h3{font-size:15px;margin:16px 0 7px}#fidelity{background:#111!important;border-left-color:#eee!important}#recurrenceControl{margin:14px 0}#recurrenceControl .slider-poles{display:flex;justify-content:space-between;font-size:11px;color:#aaa}#recurrenceControl p{font-size:12px;line-height:1.5}'''
        soup.head.append(style)
        for script in soup.select('script[src]'):
            if script['src'].split('?')[0]=='app.js':script['src']='app.js?v='+version
        if is_map:
            for a in soup.select('a[href="/atlas/current_manifold/MANIFOLD.json"]'):
                a['href']='validation.json';a.string='Earlier field record'
            for a in soup.select('a[href="/atlas/plonk_field/PLONK_FIELD.json"]'):
                a['href']='visual_recurrence-pilot.json';a.string='Earlier resemblance record'
            for details in soup.select('details.field-details'):
                if details.find('summary') and details.find('summary').get_text(strip=True)=='How to read this view':
                    details.clear();details.append(fragment('<summary>How to read this earlier view</summary><p>This page retains the preceding visual colour field. Current visual-analogue statistics are available in the Atlas.</p><p><a href="validation.json">Earlier colour-field record</a> · <a href="/#/atlas?layers=current-resemblance">Current Atlas</a></p>'))
        path.write_text(str(soup))

    return {"pages": [str(report / 'manifold' / name) for name in ('index.html', 'map.html')],
            "application_sha256": hashlib.sha256((HERE / 'manifold.js').read_bytes()).hexdigest(),
            "default_height": "H(20 km): weighted analogue-pair share beyond 20 km; fixed raw 0–1 index",
            "localizability_height": "prior conditional-geography measurements preserved; current height uses direct visual-analogue dispersion",
            "legacy_height_distinct": "retired current-generation height names migrate explicitly to visual-analogue dispersion height with a visible explanation; rarity aliases uniqueness; earlier flat field retained separately",
            "map_selection": "draggable, resizable native-LV95 square; camera pan/zoom independent; refit on release",
            "appearance": "true black field, uniform small place markers",
            "scientific_payloads_changed": False}
