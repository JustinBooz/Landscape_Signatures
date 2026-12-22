"""Upload validation, explicit orientation and the canonical 518 x 518 scored crop (analysis contract bvg-analysis-v1), with the
invertible transform between the crop, the native 33 x 33 grid and the (oriented) upload.

The crop is the frozen scripts/cloud/biel/pixels.decode rule applied to an already decoded image: shortest edge -> 518 (bicubic, sizes
max(round(w s), 518) x max(round(h s), 518), s = 518 / min(w, h)), centre crop (x0, y0) = ((W2 - 518) // 2, (H2 - 518) // 2). For archived
photographs the frozen function itself is used on the stored JPEG bytes (no orientation step: the extraction applied none); for uploads the
EXIF Orientation tag (274) is applied first with ImageOps.exif_transpose and recorded. No other metadata field is read: GPS, time and camera
tags never enter encoding or ranking, and nothing of the upload's metadata is stored or served. Exact pixel identity with the extraction
needs the teacher runtime's Pillow (12.3.0); the service's Pillow only pre-validates and renders display copies.

Grid: cell (r, c), r, c < 33, covers crop pixels [E[c], E[c+1]) x [E[r], E[r+1]) with E = round(arange(34) * 518 / 33), the registered
rounded patch boundaries of the exterior support (teacher_core.support33); the model's cell position is (r / 32, c / 32)."""
import hashlib, io
import numpy as np

CROP, GRID = 518, 33
EDGES = np.round(np.arange(GRID + 1) * CROP / GRID).astype(np.int64)
FORMATS = ('JPEG', 'PNG', 'WEBP')
LIMITS = dict(max_bytes=20 * 2 ** 20, max_pixels=40_000_000, min_side=64, max_side=20000)


class Unsupported(ValueError):
    """A structured refusal: (code, message) reaches the API unchanged."""
    def __init__(self, code, message): super().__init__(message); self.code = code


def validate(data, limits=LIMITS):
    """Bytes -> (PIL image fully decoded, info). Refuses non-images, other formats, animations, oversize / decompression bombs, truncation."""
    from PIL import Image, UnidentifiedImageError
    if not isinstance(data, (bytes, bytearray)) or not len(data): raise Unsupported('empty_upload', 'no image bytes received')
    if len(data) > limits['max_bytes']: raise Unsupported('too_large', f'upload exceeds {limits["max_bytes"]} bytes')
    old = Image.MAX_IMAGE_PIXELS; Image.MAX_IMAGE_PIXELS = limits['max_pixels']
    try:
        try: im = Image.open(io.BytesIO(bytes(data)))
        except (UnidentifiedImageError, OSError) as e: raise Unsupported('not_an_image', f'not a readable image: {type(e).__name__}')
        except Image.DecompressionBombError: raise Unsupported('too_many_pixels', f'image exceeds {limits["max_pixels"]} pixels')
        if im.format not in FORMATS: raise Unsupported('format_not_supported', f'format {im.format} not in {FORMATS}')
        if getattr(im, 'n_frames', 1) != 1 or getattr(im, 'is_animated', False): raise Unsupported('not_a_still_image', 'animated or multi-frame images are not analysed')
        w, h = im.size
        if w * h > limits['max_pixels']: raise Unsupported('too_many_pixels', f'image exceeds {limits["max_pixels"]} pixels')
        if min(w, h) < limits['min_side'] or max(w, h) > limits['max_side']: raise Unsupported('bad_dimensions', f'sides must be within {limits["min_side"]}..{limits["max_side"]} px (got {w} x {h})')
        try: im.load()
        except Image.DecompressionBombError: raise Unsupported('too_many_pixels', f'image exceeds {limits["max_pixels"]} pixels')
        except (OSError, SyntaxError, ValueError) as e: raise Unsupported('truncated_or_corrupt', f'image data could not be fully decoded: {type(e).__name__}')
        return im, dict(format=im.format, width=int(w), height=int(h), mode=im.mode, bytes=len(data))
    finally: Image.MAX_IMAGE_PIXELS = old


def orient(im):
    """Apply EXIF Orientation explicitly. Returns (upright RGB image, orientation record). Only tag 274 is read."""
    from PIL import ImageOps
    try: o = int(im.getexif().get(274, 1) or 1)
    except Exception: o = 1
    if o not in range(1, 9): o = 1
    up = ImageOps.exif_transpose(im) if o != 1 else im
    return up.convert('RGB'), dict(exif_orientation=o, applied=o != 1, op=ORIENT_OPS[o])


ORIENT_OPS = {1: 'none', 2: 'mirror_horizontal', 3: 'rotate_180', 4: 'mirror_vertical', 5: 'transpose', 6: 'rotate_270', 7: 'transverse', 8: 'rotate_90'}


def crop_geometry(w, h):
    """The frozen crop rule's sizes for a w x h image: (W2, H2, x0, y0), with W2 = H2 = 518 and no resize when the image is 518 x 518."""
    if (w, h) == (CROP, CROP): return CROP, CROP, 0, 0
    s = CROP / min(w, h); W2, H2 = max(round(w * s), CROP), max(round(h * s), CROP)
    return W2, H2, (W2 - CROP) // 2, (H2 - CROP) // 2


def canonical(im_rgb):
    """Upright RGB PIL image -> (chw uint8 (3, 518, 518), transform). The ops of pixels.decode, applied to the decoded image."""
    from PIL import Image
    w, h = im_rgb.size; W2, H2, x0, y0 = crop_geometry(w, h); img = im_rgb
    if (w, h) != (CROP, CROP): img = img.resize((W2, H2), Image.Resampling.BICUBIC).crop((x0, y0, x0 + CROP, y0 + CROP))
    chw = np.ascontiguousarray(np.asarray(img, dtype=np.uint8).transpose(2, 0, 1))
    return chw, transform(w, h)


def transform(w, h):
    """Crop <-> upright-image coordinates (pixel-centre convention): x_img = (x_crop + x0 + 0.5) * w / W2 - 0.5, likewise y."""
    W2, H2, x0, y0 = crop_geometry(w, h)
    return dict(image_wh=[int(w), int(h)], resized_wh=[int(W2), int(H2)], crop_offset_xy=[int(x0), int(y0)], crop_size=CROP, scale_xy=[W2 / w, H2 / h],
                convention='pixel centres; crop (x, y) -> image ((x + x0 + 0.5) * w / W2 - 0.5, (y + y0 + 0.5) * h / H2 - 0.5)',
                grid=dict(n=GRID, edges_px=EDGES.tolist(), cell='row r, column c: crop x in [E[c], E[c+1]), y in [E[r], E[r+1])', model_position='(r / 32, c / 32)'))


def crop_to_image(xy, t):
    """(..., 2) crop pixel (x, y) -> upright-image pixel (x, y)."""
    xy = np.asarray(xy, np.float64); (w, h), (W2, H2), (x0, y0) = t['image_wh'], t['resized_wh'], t['crop_offset_xy']
    return np.stack([(xy[..., 0] + x0 + 0.5) * w / W2 - 0.5, (xy[..., 1] + y0 + 0.5) * h / H2 - 0.5], -1)


def image_to_crop(xy, t):
    xy = np.asarray(xy, np.float64); (w, h), (W2, H2), (x0, y0) = t['image_wh'], t['resized_wh'], t['crop_offset_xy']
    return np.stack([(xy[..., 0] + 0.5) * W2 / w - 0.5 - x0, (xy[..., 1] + 0.5) * H2 / h - 0.5 - y0], -1)


def cell_box(r, c):
    """Crop-pixel box [x0, y0, x1, y1) of grid cell (r, c)."""
    return [int(EDGES[c]), int(EDGES[r]), int(EDGES[c + 1]), int(EDGES[r + 1])]


def pixel_sha256(chw): return hashlib.sha256(np.ascontiguousarray(chw).tobytes()).hexdigest()


def upload_seed_row(pixel_sha):
    """The deterministic Q64 selection row of an unseen image: the first 60 bits of its canonical pixel digest (independent of location,
    source and metadata; identical pixels select identical cells). It replaces the archived bundle row in the frozen CELL_SEED rule."""
    return int(pixel_sha[:15], 16)


def analyse_upload(data, limits=LIMITS):
    """Bytes -> (chw, record): validation, explicit orientation, canonical crop and transform. Raises Unsupported."""
    im, info = validate(data, limits); up, o = orient(im); chw, t = canonical(up)
    return chw, dict(input=info, orientation=o, upright_wh=list(up.size), transform=t, pixel_sha256=pixel_sha256(chw), upsampled=bool(min(up.size) < CROP),
                     metadata='discarded: only EXIF tag 274 (orientation) was read; GPS / time / camera tags are never read, stored or served')
