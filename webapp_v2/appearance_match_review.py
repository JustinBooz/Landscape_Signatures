"""Publish the bounded appearance ablation without changing any map measurements."""
import hashlib
import json
from pathlib import Path
import shutil

HERE = Path(__file__).resolve().parent
SOURCE = Path('/media/jubooz/DISK_4/appearance_match_ablation_20261013')

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def package(stage):
    stage = Path(stage)
    target = stage / 'atlas/appearance_comparison'
    target.mkdir(parents=True, exist_ok=True)
    receipt = json.loads((SOURCE / 'RECEIPT.json').read_text())
    if not receipt['complete'] or not receipt['validation']['all_24_gallery_profiles_exact']:
        raise ValueError('Appearance comparison is incomplete')
    for name in ('MATCHES.json', 'INPUTS.json'):
        rec = next(r for r in receipt['files'] if r['file'] == name)
        if sha(SOURCE / name) != rec['sha256']:
            raise ValueError('Changed measured comparison: ' + name)
        shutil.copy2(SOURCE / name, target / name)
    shutil.copy2(SOURCE / 'RECEIPT.json', target / 'RECEIPT.json')
    review = json.loads((SOURCE/'PHOTOGRAPHIC_REVIEW.json').read_text())
    if review['matches_sha256'] != sha(target/'MATCHES.json'):
        raise ValueError('Photographic review refers to another comparison')
    shutil.copy2(SOURCE/'PHOTOGRAPHIC_REVIEW.json', target/'PHOTOGRAPHIC_REVIEW.json')
    for suffix, name in [('html','index.html'), ('js','review.js'), ('css','review.css')]:
        shutil.copy2(HERE / ('appearance-match-review.' + suffix), target / name)
    support = json.loads(Path('/media/jubooz/DISK_4/plonk_localizability_20261012/swiss_support.geojson').read_text())
    (target / 'outline.json').write_text(json.dumps(support['geometry'], separators=(',', ':')))
    matches = json.loads((target / 'MATCHES.json').read_text())
    photos = {q['photo']['capture_id']: q['photo'] for q in matches['queries']}
    for q in matches['queries']:
        for radius in q['radii']:
            for key in ('nearest_full', 'nearest_content'):
                for m in radius[key]: photos[m['capture_id']] = m['photo']
    for photo in photos.values():
        for key in ('thumbnail', 'panorama'):
            asset = photo.get(key)
            if asset and (not asset['url'].startswith('/atlas/') or not (stage / asset['url'].lstrip('/')).is_file()):
                raise ValueError('Missing bound photographic asset')
    return {'url': '/atlas/appearance_comparison/', 'queries': matches['query_count'],
            'candidates': matches['candidate_count'], 'matches_sha256': sha(target/'MATCHES.json'),
            'receipt_sha256': sha(target/'RECEIPT.json'), 'new_metric': False,
            'files': {p.name: sha(p) for p in target.iterdir() if p.is_file()}}

if __name__ == '__main__':
    import sys
    print(json.dumps(package(Path(sys.argv[1])), indent=2))
