#!/usr/bin/env python3
"""Source-stratified held-out photographic challenge of t08 F3 candidates."""
import hashlib
import io
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[2]
GP = ROOT / "graph_pipeline"
sys.path.insert(0, str(GP))
import corpus_tars  # noqa: E402
from s37c_region_crop_select import square518  # noqa: E402

BASE = GP / "outputs_v2_vitl_iso/f3_landscape_content_t08_n05_20260924/iso/common_panel"
OUT = BASE / "source_extreme_check"
SPEC = ROOT / "v2/f3_source_extreme_check_20260924.md"
AXES = (2, 3, 4)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def select():
    receipt = json.loads((BASE / "complete.json").read_text())
    assert receipt["complete"]
    for name, digest in receipt["products"].items():
        assert sha(BASE / name) == digest, name
    pool = pd.read_parquet(BASE / "pool.parquet")
    scores = np.load(BASE / "iso.npy", mmap_mode="r")
    assert len(pool) == len(scores) == 35825 and pool.image_uid.is_unique
    test = pool[(pool.fold.isin([2, 3])) & (pool.landscape_fit_eligible)].copy()
    rows = []
    for axis in AXES:
        test["score"] = scores[test.index, axis]
        for source, part in test.groupby("source", sort=True):
            for pole, ascending in (("negative", True), ("positive", False)):
                candidates = part.sort_values(["score", "image_uid"], ascending=[ascending, True])
                chosen = []
                cells = set()
                for item in candidates.itertuples():
                    if int(item.adaptive_cell) in cells:
                        continue
                    chosen.append(item)
                    cells.add(int(item.adaptive_cell))
                    if len(chosen) == 2:
                        break
                assert len(chosen) == 2, (axis, source, pole)
                for rank, item in enumerate(chosen):
                    rows.append(dict(axis=axis, source=source, pole=pole, rank=rank,
                                     image_uid=item.image_uid, score=float(item.score),
                                     adaptive_cell=int(item.adaptive_cell), fold=int(item.fold)))
    selected = pd.DataFrame(rows)
    assert len(selected) == 3 * 8 * 2 * 2
    assert selected.image_uid.nunique() <= len(selected)
    OUT.mkdir(exist_ok=True)
    target = OUT / "selection.parquet"
    if target.exists():
        assert pd.read_parquet(target).equals(selected)
    else:
        selected.to_parquet(target, index=False)
    meta = dict(complete=True, selected=len(selected), unique_images=selected.image_uid.nunique(),
                panel_receipt_sha256=sha(BASE / "complete.json"), spec_sha256=sha(SPEC),
                selection_sha256=sha(target), script_sha256=sha(__file__))
    (OUT / "selection.json").write_text(json.dumps(meta, indent=2) + "\n")
    return selected


def render(selected):
    images = OUT / "images"
    receipts = OUT / "receipts"
    images.mkdir(exist_ok=True)
    receipts.mkdir(exist_ok=True)
    uids = sorted(set(selected.image_uid))
    meta = pd.read_parquet(ROOT / "v2_data/caption_campaign/images_manifest.parquet",
                           filters=[("image_uid", "in", uids)])
    assert meta.image_uid.is_unique and set(meta.image_uid) == set(uids)
    prior = BASE / "photographs"
    waiting = {}
    for row in meta.itertuples():
        photo = images / f"{row.image_uid}.jpg"
        proof = receipts / f"{row.image_uid}.json"
        if photo.exists() and proof.exists():
            assert json.loads(proof.read_text())["image_sha256"] == sha(photo)
        elif (prior / "images" / f"{row.image_uid}.jpg").exists():
            source = prior / "images" / f"{row.image_uid}.jpg"
            photo.write_bytes(source.read_bytes())
            old = json.loads((prior / "receipts" / f"{row.image_uid}.json").read_text())
            assert old["image_sha256"] == sha(photo)
            proof.write_text(json.dumps(old, indent=2) + "\n")
        else:
            waiting.setdefault(row.embedding_file, []).append(row)
    for file, rows in sorted(waiting.items()):
        wanted = {corpus_tars.member_name(row): row for row in rows}
        assert len(wanted) == len(rows)
        archive, path, status = corpus_tars.open_tar(embedding_file=file)
        with archive:
            for member in archive:
                row = wanted.pop(member.name, None)
                if row is None:
                    continue
                raw = archive.extractfile(member).read()
                photo = images / f"{row.image_uid}.jpg"
                with Image.open(io.BytesIO(raw)) as image:
                    crop = square518(image.convert("RGB"))
                    crop.thumbnail((240, 240))
                    crop.save(photo, quality=88)
                record = dict(image_uid=row.image_uid, embedding_file=file,
                              row=int(row.row), member=member.name, archive=str(path),
                              resolver_status=status, raw_sha256=hashlib.sha256(raw).hexdigest(),
                              image_sha256=sha(photo))
                (receipts / f"{row.image_uid}.json").write_text(json.dumps(record, indent=2) + "\n")
                if not wanted:
                    break
        assert not wanted, (file, len(wanted))
        print("decoded", file, len(rows), flush=True)
    for axis in AXES:
        sheet = Image.new("RGB", (960, 8 * 270), "white")
        draw = ImageDraw.Draw(sheet)
        subset = selected[selected.axis == axis]
        for row_index, source in enumerate(sorted(subset.source.unique())):
            draw.text((4, row_index * 270 + 3), source, fill="black")
            group = subset[subset.source == source]
            ordered = pd.concat([group[group.pole == "negative"].sort_values("rank"),
                                 group[group.pole == "positive"].sort_values("rank")])
            for column, item in enumerate(ordered.itertuples()):
                with Image.open(images / f"{item.image_uid}.jpg") as photo:
                    sheet.paste(photo, (column * 240, row_index * 270 + 25))
                draw.text((column * 240 + 4, row_index * 270 + 250),
                          f"{item.pole[0]} {item.score:+.3f}", fill="black")
        sheet.save(OUT / f"axis_{axis}.jpg", quality=90)
    (OUT / "complete.json").write_text(json.dumps(dict(complete=True, images=len(uids),
        selection_sha256=sha(OUT / "selection.parquet"),
        cards={f"axis_{axis}.jpg": sha(OUT / f"axis_{axis}.jpg") for axis in AXES}), indent=2) + "\n")


if __name__ == "__main__":
    selection = select()
    print("frozen selection", len(selection), selection.image_uid.nunique(), flush=True)
    render(selection)
