"""Lightweight canonical pixel decode for both preparation and teacher runtimes."""
import io
import numpy as np
from PIL import Image


def decode(jpeg):
    image=Image.open(io.BytesIO(jpeg)).convert('RGB')
    width,height=image.size
    if (width,height)!=(518,518):
        scale=518/min(width,height)
        image=image.resize((max(round(width*scale),518),max(round(height*scale),518)),Image.Resampling.BICUBIC)
        w,h=image.size;x,y=(w-518)//2,(h-518)//2
        image=image.crop((x,y,x+518,y+518))
    return np.ascontiguousarray(np.asarray(image,dtype=np.uint8).transpose(2,0,1)),width,height


def json_clean(value):
    if isinstance(value,dict):return {k:json_clean(v) for k,v in value.items()}
    if isinstance(value,list):return [json_clean(v) for v in value]
    if isinstance(value,(float,np.floating)) and not np.isfinite(value):return None
    if isinstance(value,np.generic):return value.item()
    return value


def safe_relative(path):
    from pathlib import Path
    p=Path(path)
    if p.is_absolute() or '..' in p.parts:raise ValueError('unsafe relative payload path')
    return p.as_posix()


def stat_key(path):
    from pathlib import Path
    s=Path(path).stat()
    return [s.st_size,s.st_mtime_ns,s.st_ctime_ns]


def decoder_identity():
    import PIL
    from PIL import features
    return dict(pillow=PIL.__version__,jpeg=features.version_codec('jpg'),
                libjpeg_turbo=features.version_feature('libjpeg_turbo') if features.check_feature('libjpeg_turbo') else None)
