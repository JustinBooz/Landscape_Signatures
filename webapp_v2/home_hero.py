"""Publish a lightweight preview of the current measured capture colour field."""
from pathlib import Path
import hashlib
import json
from PIL import Image


def package_home_hero(stage):
    stage=Path(stage)
    source=stage/'atlas/point_field/point_gradient_national.webp'
    rgba=Image.open(source).convert('RGBA')
    black=Image.new('RGBA',rgba.size,(0,0,0,255))
    black.alpha_composite(rgba)
    preview=black.convert('RGB').resize((1800,1200),Image.Resampling.LANCZOS)
    path=stage/'assets/current-landscape-field.webp'
    preview.save(path,'WEBP',lossless=True,quality=100,exact=True,method=5)
    # No photographic, semantic or spatial values are refitted for this thumbnail.
    receipt={'source':'current national capture-profile display',
             'source_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),
             'preview_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
             'background_rgb':[0,0,0],'size':[1800,1200],
             'display_only':'Black alpha composite and proportional thumbnail resizing of the published measured map.'}
    (stage/'assets/current-landscape-field.json').write_text(json.dumps(receipt,indent=2))
    return receipt
