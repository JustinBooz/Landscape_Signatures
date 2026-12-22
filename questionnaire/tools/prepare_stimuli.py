"""Prepare the study panoramas for the questionnaire.

Reads the field stills, writes public/stimuli/S01.jpg ... S10.jpg at one common size with
all metadata removed, and records which source became which scene (with checksums) in
stimuli_sources.json. That record stays outside public/ so place names are never served
to participants.

    python tools/prepare_stimuli.py /path/to/Still_Images
"""
import hashlib
import json
import shutil
import sys
from pathlib import Path

from PIL import Image

SIZE = (3840, 1920)  # the smallest original; nothing is upscaled
QUALITY = 90

# scene id -> (source file relative to the stills folder, location, time)
SCENES = [
    ("S01", "Confignon/Confignon.jpg", "L1", None),
    ("S02", "Erstfeld/Erstfeld.jpg", "L2", None),
    ("S03", "Frenkendorf/Frenkendorf.jpg", "L3", None),
    ("S04", "Neckertal/Neckertal.jpg", "L4", None),
    ("S05", "Weinfelden/Weinfelden.jpg", "L5", None),
    ("S06", "Zurich/Zurich.jpg", "L6", None),
    ("S07", "Martigny/Martigny_2013.jpg", "L7", "before"),
    ("S08", "Martigny/Martigny_2026.jpg", "L7", "after"),
    ("S09", "Sant’Antonino/Sant’Antonino_2013.jpg", "L8", "before"),
    ("S10", "Sant’Antonino/Sant’Antonino_2026.jpg", "L8", "after"),
]


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def has_metadata(im):
    return bool(im.getexif()) or bool(im.info.get("icc_profile"))


def main():
    src_root = Path(sys.argv[1])
    root = Path(__file__).resolve().parent.parent
    out_dir = root / "public" / "stimuli"
    Image.MAX_IMAGE_PIXELS = None  # the 2013 panoramas are 13312 x 6656
    record = []
    for sid, rel, location, time in SCENES:
        src = src_root / rel
        dst = out_dir / f"{sid}.jpg"
        with Image.open(src) as im:
            w, h = im.size
            if w != 2 * h:
                raise SystemExit(f"{rel}: {w}x{h} is not a 2:1 panorama")
            if (w, h) == SIZE and not has_metadata(im):
                shutil.copyfile(src, dst)  # already the target size: keep the original bytes
                how = "copied unchanged"
            else:
                im.convert("RGB").resize(SIZE, Image.LANCZOS).save(
                    dst, "JPEG", quality=QUALITY, optimize=True, progressive=True)
                how = f"resized from {w}x{h}, JPEG quality {QUALITY}, metadata removed"
        with Image.open(dst) as out:
            assert out.size == SIZE and not has_metadata(out), dst
        record.append({
            "id": sid, "location": location, "time": time, "place": rel.split("/")[0],
            "source": rel, "source_sha256": sha256(src), "source_size": [w, h],
            "image": f"stimuli/{sid}.jpg", "image_sha256": sha256(dst),
            "image_bytes": dst.stat().st_size, "processing": how,
        })
        print(f"{sid}  {rel:45s} -> {dst.name}  {dst.stat().st_size / 1e6:.2f} MB  ({how})")
    (root / "stimuli_sources.json").write_text(
        json.dumps({"size": SIZE, "scenes": record}, indent=2, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
