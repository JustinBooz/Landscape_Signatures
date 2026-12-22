"""Present the existing public axis maps alongside their photographic evidence.

Only staged public HTML is read. No new examples, names or scientific scores
are selected here, and the map rasters remain byte-for-byte unchanged.
"""
from pathlib import Path
import hashlib
import json
import re
import shutil

from bs4 import BeautifulSoup


def _public_url(stage, page, href):
    path = (stage / href.lstrip('/')) if href.startswith('/') else (page.parent / href)
    path = path.resolve()
    assert path.is_relative_to(stage.resolve()), href
    assert path.is_file(), path
    return '/' + path.relative_to(stage.resolve()).as_posix()


def apply_axis_pages(stage, base, report):
    stage, base, report = Path(stage), Path(base), Path(report)
    directory = stage / base / 'axis_overlay_v1style_20260928'
    page = directory / 'index.html'
    soup = BeautifulSoup(page.read_text(), 'html.parser')
    if soup.select_one('#axis-evidence'):
        return  # Idempotent within an already assembled stage.
    source = Path(__file__).resolve().parent
    example_dir = stage / report / 'global_axis_pairs/examples'
    evidence = {}
    for example in sorted(example_dir.glob('d[0-9][0-9][0-9].html')):
        axis = int(example.stem[1:])
        doc = BeautifulSoup(example.read_text(), 'html.parser')
        languages = doc.select('section.language')
        item = {'axis': axis, 'url': _public_url(stage, example, example.name), 'poles': {}}
        for offset, (pole, prefix) in enumerate([('low', 'L'), ('high', 'H')]):
            words = []
            if offset < len(languages):
                for chip in languages[offset].select('.chips .concept'):
                    status = chip.select_one('small')
                    status_text = status.get_text(' ', strip=True).strip('()') if status else ''
                    wording = ''.join(str(t) for t in chip.find_all(string=True, recursive=False)).strip()
                    if wording:
                        words.append({'text': wording, 'status': status_text})
            photos = []
            for card in doc.select('article.card'):
                if not re.fullmatch(prefix + r'\d+', card.get('id', '')):
                    continue
                img, title = card.select_one('img'), card.select_one('h3')
                if not img or not img.get('src'):
                    continue
                label = title.get_text(' ', strip=True) if title else card['id']
                photos.append({'label': label, 'src': _public_url(stage, example, img['src']),
                               'url': item['url'] + '#' + card['id'],
                               'alt': img.get('alt') or label})
            item['poles'][pole] = {'words': words, 'photos': photos}
        evidence[str(axis)] = item
    (directory / 'axis-evidence.json').write_text(json.dumps(evidence, ensure_ascii=False, separators=(',', ':')))
    for name in ['axis-evidence.js', 'axis-evidence.css']:
        shutil.copy2(source / name, stage / name)
        digest = hashlib.sha256((source / name).read_bytes()).hexdigest()[:12]
        tag = soup.new_tag('link', rel='stylesheet', href=f'/{name}?v={digest}') if name.endswith('.css') else soup.new_tag('script', src=f'/{name}?v={digest}')
        (soup.head if name.endswith('.css') else soup.body).append(tag)

    panel = soup.select_one('aside.panel')
    panel.select_one('.eyebrow').string = 'Explore visual differences'
    intro = panel.select_one('h1').find_next_sibling('p')
    intro.string = 'Blue and red show opposite ends of a measured visual difference. The map averages nearby photographs; fading marks weaker photographic coverage.'
    panel.select_one('label[for="axis"]').string = 'Choose an axis'
    panel.select_one('label[for="opacity"]').string = 'Colour layer strength'
    panel.select_one('#heading').string = 'Axis 1'
    background = BeautifulSoup('''<div class="axis-background"><label for="axis-background">Map background</label><select id="axis-background"><option value="black">Black</option><option value="aerial">Aerial imagery</option></select></div>''', 'html.parser').div
    panel.select_one('#opacity').find_parent('div').insert_after(background)
    gallery = BeautifulSoup('''<section id="axis-evidence" aria-live="polite"><h2>What does this axis show?</h2><p class="small">Loading photographs and associated words…</p></section>''', 'html.parser').section
    panel.select_one('#statistics').insert_after(gallery)
    details = soup.new_tag('details', attrs={'class': 'axis-method'})
    summary = soup.new_tag('summary')
    summary.string = 'How to read this map and its evidence'
    details.append(summary)
    # All provenance links and the broader-scale diagnostic stay available,
    # but no longer displace the photographs from the main reading path.
    for element in list(gallery.next_siblings):
        if getattr(element, 'name', None):
            details.append(element.extract())
    panel.append(details)
    if details.select_one('#photo-link'):
        details.select_one('#photo-link').string = 'Open all photographs and word evidence →'
    smalls = details.select('p.small')
    if smalls:
        smalls[0].string = 'The coloured layer averages photographed places and nearby supported ground. Its roughly 90 m display pixels are not independent measurements. The scale is centred on score zero and clipped only for display; neither pole is inherently better or worse.'
    if len(smalls) > 1:
        smalls[1].string = 'This explorer currently has fine maps for the first 32 measured directions and direction 41, with photographic panels for 16 of them. This is the available display collection, not a conclusion about how many landscape differences exist. The research retains 1,024 broader-scale maps.'
    for script in soup.find_all('script', src=False):
        code = script.string or script.get_text()
        if 'const directions=' not in code:
            continue
        old_tiles = "L.tileLayer('https://tile.openstreetmap.org/{z}/{x}/{y}.png',{maxZoom:18,attribution:'© <a href=\"https://www.openstreetmap.org/copyright\">OpenStreetMap</a> contributors'}).addTo(map);"
        assert old_tiles in code, 'Axis basemap source changed; inspect before patching'
        layers = "window.axisReference={map,aerial:L.tileLayer.wms('https://wms.geo.admin.ch/',{layers:'ch.swisstopo.swissimage',format:'image/jpeg',version:'1.3.0',maxZoom:18,attribution:'© swisstopo · SWISSIMAGE'})};"
        code = code.replace(old_tiles, layers)
        code = code.replace('`Direction ${d.axis}', '`Axis ${d.axis}')
        code = code.replace("' · report examples'", "' · photographs + words'")
        code = code.replace('`Direction ${n}`', '`Axis ${n}`')
        code = code.replace('Share of measured patch variation', 'Variation explained in image patches')
        code = code.replace('Geographic coherence · 5 km', 'Geographic similarity · 5 km')
        code = code.replace('Split-half direction match', 'Agreement between two data halves')
        hook = "history.replaceState(null,'',`?axis=${n}`)"
        assert hook in code, 'Axis change handler changed'
        code = code.replace(hook, hook + ";window.dispatchEvent(new CustomEvent('axis-change',{detail:n}))")
        script.string = code
    page.write_text(str(soup))
    return {'illustrated_axes': len(evidence), 'photographs': sum(len(p['photos']) for e in evidence.values() for p in e['poles'].values())}
