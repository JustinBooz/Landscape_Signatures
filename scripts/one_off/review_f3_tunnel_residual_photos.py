#!/usr/bin/env python3
"""Exploratory, caption-free photographs for residual tunnel-heavy F3 poles.

The pole candidates were nominated by a held-out atom-mass diagnostic. This is
not a population-accuracy sample or a semantic certification by itself.
"""
import hashlib
import io
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

from render_common_axis_pilot import ROOT, corpus_tars, sha, square518

BASE = ROOT / "graph_pipeline/outputs_v2_vitl_iso/f3_landscape_anchor_20260924"
PANEL = BASE / "iso/common_panel"
OUT = PANEL / "tunnel_residual_photos"
TARGETS = [(1, "negative"), (2, "positive"), (14, "negative")]
MASS_HIGH = 0.16
MASS_CONTROL = 0.03
PER_TARGET = 8


def digest(value):
    return hashlib.sha256(str(value).encode()).hexdigest()


def select():
    receipt = json.loads((PANEL / "complete.json").read_text())
    assert receipt["complete"]
    for name, expected in receipt["products"].items():
        assert sha(PANEL / name) == expected
    context = BASE / "semantic_counterexamples/corpus_context"
    ctx_receipt = json.loads((context / "complete.json").read_text())
    assert ctx_receipt["complete"] and sha(context / "scores.npy") == ctx_receipt["scores_sha256"]
    pool = pd.read_parquet(PANEL / "pool.parquet").reset_index(drop=True)
    scores = np.load(PANEL / "iso.npy", mmap_mode="r")
    mass = np.load(context / "scores.npy", mmap_mode="r")[pool.native_7b_row.to_numpy(), 0]
    assert len(pool) == len(scores) == len(mass) and pool.image_uid.is_unique
    selected = []
    used_uids = set()
    for axis, direction in TARGETS:
        values = np.asarray(scores[:, axis])
        fit = pool.fold.isin([0, 1]).to_numpy() & np.isfinite(values)
        test = pool.fold.isin([2, 3]).to_numpy() & np.isfinite(values) & np.isfinite(mass)
        cut = float(np.quantile(values[fit], 0.1 if direction == "negative" else 0.9))
        in_pole = values <= cut if direction == "negative" else values >= cut
        candidates = pool.loc[test & in_pole & (mass >= MASS_HIGH)].copy()
        candidates["score"] = values[candidates.index]
        candidates["mass"] = mass[candidates.index]
        candidates["hash"] = candidates.image_uid.map(digest)
        queues = {source: list(g.sort_values("hash").index) for source, g in candidates.groupby("source")}
        chosen = []
        cells = set()
        while len(chosen) < PER_TARGET:
            advanced = False
            for source in sorted(queues):
                for idx in queues[source]:
                    row = pool.loc[idx]
                    if row.image_uid in used_uids or row.adaptive_cell in cells:
                        continue
                    chosen.append(idx)
                    used_uids.add(row.image_uid)
                    cells.add(row.adaptive_cell)
                    advanced = True
                    break
                if len(chosen) == PER_TARGET:
                    break
            if not advanced:
                break
        assert len(chosen) == PER_TARGET, (axis, direction, len(chosen))
        for pair, idx in enumerate(chosen):
            row = pool.loc[idx]
            control = pool.loc[test & in_pole & (mass < MASS_CONTROL) & pool.source.eq(row.source)].copy()
            control = control[~control.image_uid.isin(used_uids)]
            control = control[control.adaptive_cell != row.adaptive_cell]
            assert len(control), (axis, row.source)
            control["distance"] = abs(values[control.index] - values[idx])
            control["hash"] = control.image_uid.map(digest)
            control = control.sort_values(["distance", "hash"])
            ci = int(control.index[0])
            used_uids.add(pool.loc[ci, "image_uid"])
            for group, chosen_idx in [("high_mass", idx), ("low_mass_match", ci)]:
                r = pool.loc[chosen_idx]
                selected.append(dict(axis_1based=axis + 1, pole=direction, pair=pair + 1,
                                     group=group, image_uid=r.image_uid, source=r.source,
                                     adaptive_cell=int(r.adaptive_cell), fold=int(r.fold),
                                     native_7b_row=int(r.native_7b_row), score=float(values[chosen_idx]),
                                     tunnel_atom_mass=float(mass[chosen_idx]), cutoff=cut,
                                     matching_score_distance=float(abs(values[chosen_idx] - values[idx]))))
    result = pd.DataFrame(selected)
    assert len(result) == 2 * PER_TARGET * len(TARGETS) and result.image_uid.is_unique
    OUT.mkdir(parents=True, exist_ok=True)
    dest = OUT / "selection.parquet"
    if dest.exists():
        assert pd.read_parquet(dest).equals(result), "Selection changed; refuse reuse"
    else:
        result.to_parquet(dest, index=False)
    (OUT / "selection.json").write_text(json.dumps(dict(
        scope="Exploratory caption-free score-stratified pole check, not population prevalence",
        targets=[(a + 1, p) for a, p in TARGETS], high_mass=MASS_HIGH,
        control_max=MASS_CONTROL, per_target=PER_TARGET,
        score_receipt_sha256=sha(PANEL / "complete.json"),
        context_receipt_sha256=sha(context / "complete.json"),
        selection_sha256=sha(dest), script_sha256=sha(__file__)), indent=2) + "\n")
    return result


def render(rows):
    uids = set(rows.image_uid)
    meta = pd.read_parquet(ROOT / "v2_data/caption_campaign/images_manifest.parquet",
                           filters=[("image_uid", "in", sorted(uids))])
    assert meta.image_uid.is_unique and set(meta.image_uid) == uids
    images = OUT / "images"
    receipts = OUT / "receipts"
    images.mkdir(exist_ok=True)
    receipts.mkdir(exist_ok=True)
    groups = defaultdict(list)
    for row in meta.itertuples():
        target = images / f"{row.image_uid}.jpg"
        receipt = receipts / f"{row.image_uid}.json"
        if target.exists() and receipt.exists():
            old = json.loads(receipt.read_text())
            assert old["image_sha256"] == sha(target)
            assert old["embedding_file"] == row.embedding_file and old["row"] == int(row.row)
        else:
            groups[row.embedding_file].append(row)
    for file, candidates in sorted(groups.items()):
        wanted = {corpus_tars.member_name(r): r for r in candidates}
        tar, path, status = corpus_tars.open_tar(embedding_file=file)
        with tar:
            for member in tar:
                if member.name not in wanted:
                    continue
                r = wanted.pop(member.name)
                raw = tar.extractfile(member).read()
                target = images / f"{r.image_uid}.jpg"
                with Image.open(io.BytesIO(raw)) as image:
                    crop = square518(image.convert("RGB"))
                    crop.thumbnail((240, 240))
                    crop.save(target, quality=90)
                cache = Path(r.image_path)
                record = dict(image_uid=r.image_uid, embedding_file=file, row=int(r.row),
                              member=member.name, archive=str(path), resolver_status=status,
                              raw_sha256=hashlib.sha256(raw).hexdigest(),
                              image_sha256=sha(target),
                              cache_bytes_equal=raw == cache.read_bytes() if cache.exists() else None)
                (receipts / f"{r.image_uid}.json").write_text(json.dumps(record, indent=2) + "\n")
                if not wanted:
                    break
        assert not wanted, (file, len(wanted))
        print("decoded", len(list(receipts.glob("*.json"))), "/", len(uids), flush=True)
    for axis, pole in TARGETS:
        subset = rows[rows.axis_1based.eq(axis + 1)].sort_values(["pair", "group"])
        sheet = Image.new("RGB", (500, PER_TARGET * 285 + 35), "white")
        draw = ImageDraw.Draw(sheet)
        draw.text((4, 4), f"Corrected F3-L axis {axis + 1} {pole}: high tunnel mass / source+score match", fill="black")
        for pair in range(1, PER_TARGET + 1):
            y = 35 + (pair - 1) * 285
            for col, group in enumerate(["high_mass", "low_mass_match"]):
                r = subset[(subset.pair == pair) & (subset.group == group)].iloc[0]
                with Image.open(images / f"{r.image_uid}.jpg") as image:
                    sheet.paste(image, (col * 250, y))
                draw.text((col * 250 + 2, y + 242),
                          f"{group} {r.source} score {r.score:.3f} mass {r.tunnel_atom_mass:.3f}",
                          fill="black")
        sheet.save(OUT / f"axis_{axis + 1}_{pole}.jpg", quality=90)
    records = [json.loads(p.read_text()) for p in receipts.glob("*.json")]
    assert len(records) == len(uids)
    result = dict(complete=True, images=len(uids), cache_mismatches=sum(r["cache_bytes_equal"] is False for r in records),
                  selection_sha256=sha(OUT / "selection.parquet"),
                  sheets={p.name: sha(p) for p in sorted(OUT.glob("axis_*.jpg"))},
                  scope="Exploratory caption-free matched-photo review; visual interpretation pending")
    (OUT / "complete.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    render(select())
