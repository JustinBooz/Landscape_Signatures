#!/usr/bin/env python3
"""Manual photographic eligibility contact sheets for frozen Step 9 ERPs.

Prepare verifies the exact roster, geometry receipts, ERP/support pixels and
original asset hashes, then makes research copies only. Finalize records a
reviewer's complete decisions; ambiguous cases remain pending root review.
No model, image request, image-quality rule or scientific auto-exclusion lives
in this adapter.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import os
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

SCHEMA = "step9_expansion_photo_audit/1"
DECISIONS_SCHEMA = "step9_expansion_photo_decisions/1"
CHOICES = ("eligible_exterior", "tunnel_or_interior", "unusable_or_ambiguous")
TILE_W, TILE_H, LABEL_H, PER_SHEET = 512, 256, 48, 12


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def read(path: Path, max_bytes: int = 128 * 1024 * 1024) -> dict:
    if not path.is_absolute() or not 0 < path.stat().st_size <= max_bytes:
        raise ValueError(f"Absolute, bounded JSON source required: {path}")
    data = json.loads(path.read_bytes())
    if not isinstance(data, dict):
        raise ValueError("JSON object required")
    return data


def save_bound(path: Path, raw: bytes) -> str:
    value = hashlib.sha256(raw).hexdigest()
    if path.exists():
        if sha(path) != value:
            raise RuntimeError(f"Immutable output differs: {path}")
        return value
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".part")
    if temp.exists():
        raise RuntimeError(f"Unresolved partial output: {temp}")
    with temp.open("xb") as stream:
        stream.write(raw); stream.flush(); os.fsync(stream.fileno())
    os.replace(temp, path)
    return value


def jbytes(value: dict) -> bytes:
    return (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()


def bound_file(item: dict) -> Path:
    path = Path(item["path"])
    if not path.is_absolute() or ("bytes" in item and path.stat().st_size != item["bytes"]) or sha(path) != item["sha256"]:
        raise ValueError(f"Source hash/size differs: {path}")
    return path


def labels(cap: dict, number: int) -> tuple[str, str]:
    area = str(cap["area_id"])
    start = str(cap["date_start"])
    end = str(cap["date_end"])
    return f"{number:04d}  {cap['provider']}  area {area}", f"{start} to {end}  {cap['capture_key']}"


def font():
    path = Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf")
    return ImageFont.truetype(str(path), 17) if path.exists() else ImageFont.load_default()


def fit_label(value: str, font_obj) -> str:
    if font_obj.getlength(value) <= TILE_W-16:
        return value
    while value and font_obj.getlength(value + "…") > TILE_W-16:
        value = value[:-1]
    return value + "…"


def source_index(roster_path: Path, geometry_path: Path) -> tuple[list[dict], list[dict], dict]:
    roster = read(roster_path)
    geom = read(geometry_path)
    if roster.get("schema") != "step9_expansion_acquisition_roster/1" or not isinstance(roster.get("captures"), list) or not roster["captures"]:
        raise ValueError("Nonempty frozen acquisition roster required")
    if geom.get("schema") != "step9_expansion_geometry/1" or geom.get("status") not in ("complete", "complete_with_attrition"):
        raise ValueError("Complete bound geometry manifest required")
    if geom["bindings"].get("roster_sha256") != sha(roster_path) or geom["planned_capture_count"] != len(roster["captures"]):
        raise ValueError("Geometry and frozen roster binding differs")
    by_key = {c["capture_key"]: c for c in roster["captures"]}
    if len(by_key) != len(roster["captures"]):
        raise ValueError("Duplicate capture in roster")
    results = geom.get("results")
    if not isinstance(results, list) or len(results) != len(by_key) or {r["capture_key"] for r in results} != set(by_key):
        raise ValueError("Geometry does not enumerate entire frozen population")
    if len({r["capture_key"] for r in results}) != len(results):
        raise ValueError("Duplicated geometry capture")
    qualified, attrition = [], []
    for result in results:
        cap = by_key[result["capture_key"]]
        if result["provider"] != cap["provider"]:
            raise ValueError("Provider differs between roster and geometry")
        if result["status"] != "qualified_full_support":
            attrition.append({"capture_key":cap["capture_key"], "provider":cap["provider"],
                              "area_id":cap["area_id"], "geometry_status":result["status"]})
            continue
        rec_path = bound_file({"path":result["geometry_receipt_path"],"sha256":result["geometry_receipt_sha256"]})
        rec = read(rec_path, 2 * 1024 * 1024)
        if (rec.get("schema") != "step9_expansion_geometry/1_capture" or rec.get("status") != "qualified_full_support"
                or rec.get("capture_key") != cap["capture_key"] or rec.get("provider") != cap["provider"]
                or rec.get("source_metadata_sha256") != cap["metadata_sha256"]
                or rec.get("bindings") != geom["bindings"]
                or len(rec.get("view_support_rows", [])) != 16
                or not all(r.get("full_support") is True and r.get("full_supported_pixels") == 518*518
                               for r in rec["view_support_rows"])):
            raise ValueError(f"Qualified geometry receipt differs: {cap['capture_key']}")
        if sha(Path(cap["metadata_path"])) != cap["metadata_sha256"]:
            raise ValueError("Bound source metadata changed")
        files = rec["files"]
        erp = bound_file(files["erp"])
        support = bound_file(files["support"])
        if files["erp"]["sha256"] != result["erp_sha256"] or files["support"]["sha256"] != result["support_sha256"]:
            raise ValueError("Geometry manifest and source pixels differ")
        with Image.open(erp) as im:
            if im.mode != "RGB" or im.size != (1024, 512):
                raise ValueError("Qualified ERP RGB/dimensions differ")
        with Image.open(support) as im:
            if im.mode != "L" or im.size != (1024, 512):
                raise ValueError("Qualified support mask differs")
        acquisition_receipt_path = bound_file({"path":rec["acquisition_receipt_path"],
                                                "sha256":rec["acquisition_receipt_sha256"]})
        acquired = read(acquisition_receipt_path, 2 * 1024 * 1024)
        if (acquired.get("capture_key") != cap["capture_key"] or not acquired.get("complete")
                or [a["sha256"] for a in acquired.get("assets", [])] != rec["source_asset_sha256"]):
            raise ValueError("Original receipt/source asset sequence differs")
        # Original bytes are checked without decoding/re-encoding or making a copy.
        for asset in acquired["assets"]:
            bound_file(asset)
        qualified.append({"capture_key":cap["capture_key"],"provider":cap["provider"],
            "area_id":cap["area_id"],"date_start":cap["date_start"],"date_end":cap["date_end"],
            "erp_path":str(erp),"erp_sha256":files["erp"]["sha256"],
            "support_path":str(support),"support_sha256":files["support"]["sha256"],
            "geometry_receipt_path":str(rec_path),"geometry_receipt_sha256":sha(rec_path),
            "acquisition_receipt_path":str(acquisition_receipt_path),
            "acquisition_receipt_sha256":sha(acquisition_receipt_path),
            "source_asset_sha256":rec["source_asset_sha256"],
            "source_metadata_path":cap["metadata_path"],"source_metadata_sha256":cap["metadata_sha256"]})
    if len(qualified) != geom["qualified_capture_count"]:
        raise ValueError("Qualified geometry population count differs")
    return qualified, attrition, geom


def prepare(roster_path: Path, geometry_path: Path, out: Path) -> dict:
    qualified, attrition, geom = source_index(roster_path, geometry_path)
    if not qualified:
        raise ValueError("No qualified ERP is not an empty review population")
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    font_obj = font()
    for sheet_no in range(math.ceil(len(qualified) / PER_SHEET)):
        group = qualified[sheet_no*PER_SHEET:(sheet_no+1)*PER_SHEET]
        cols = min(4, len(group)); sheet_rows = math.ceil(len(group)/cols)
        sheet = Image.new("RGB", (cols*TILE_W, sheet_rows*(TILE_H+LABEL_H)), (245,245,245))
        draw = ImageDraw.Draw(sheet)
        for local, item in enumerate(group):
            number = sheet_no*PER_SHEET+local+1
            x = (local % cols)*TILE_W; y = (local // cols)*(TILE_H+LABEL_H)
            with Image.open(item["erp_path"]) as im:
                thumb = im.resize((TILE_W,TILE_H), Image.Resampling.LANCZOS)
            sheet.paste(thumb, (x,y))
            title, subtitle = labels(item,number)
            draw.text((x+8,y+TILE_H+2),fit_label(title,font_obj),fill=(10,10,10),font=font_obj)
            draw.text((x+8,y+TILE_H+24),fit_label(subtitle,font_obj),fill=(10,10,10),font=font_obj)
            rows.append({**item,"index":number,"sheet_number":sheet_no+1,
                         "sheet_box_xyxy":[x,y,x+TILE_W,y+TILE_H]})
        sheet_path = out / "sheets" / f"sheet_{sheet_no+1:04d}.png"
        buf = io.BytesIO(); sheet.save(buf, format="PNG", optimize=False)
        sheet_sha = save_bound(sheet_path, buf.getvalue())
        for row in rows[-len(group):]:
            row["sheet_path"] = str(sheet_path); row["sheet_sha256"] = sheet_sha
    index = {"schema":SCHEMA+"_index", "status":"awaiting_manual_review",
             "bindings":{"roster_path":str(roster_path),"roster_sha256":sha(roster_path),
                         "geometry_manifest_path":str(geometry_path),"geometry_manifest_sha256":sha(geometry_path),
                         "adapter_sha256":sha(Path(__file__))},
             "frozen_capture_count":len(geom["results"]),"qualified_capture_count":len(rows),
             "geometry_attrition":attrition,"sheet_count":math.ceil(len(rows)/PER_SHEET),"rows":rows,
             "instruction":"Reviewer assigns exactly one decision and reason to every indexed capture. Unusable or ambiguous cases require root review; sheets are research copies only."}
    index_path = out / "capture_index.json"
    save_bound(index_path,jbytes(index))
    return {"status":index["status"],"qualified":len(rows),"sheets":index["sheet_count"],
            "geometry_attrition":len(attrition),"capture_index_path":str(index_path),"capture_index_sha256":sha(index_path)}


def finalize(index_path: Path, decisions_path: Path, out: Path) -> dict:
    index = read(index_path)
    decisions = read(decisions_path, 32 * 1024 * 1024)
    if index.get("schema") != SCHEMA+"_index" or index.get("status") != "awaiting_manual_review":
        raise ValueError("Prepared, immutable contact index required")
    for name in ("roster", "geometry_manifest"):
        if sha(Path(index["bindings"][name+"_path"])) != index["bindings"][name+"_sha256"]:
            raise ValueError(f"Contact index source binding changed: {name}")
    if sha(Path(__file__)) != index["bindings"]["adapter_sha256"]:
        raise ValueError("Contact-index adapter changed")
    for row in index["rows"]:
        for stem in ("sheet", "erp", "support", "geometry_receipt", "acquisition_receipt", "source_metadata"):
            if sha(Path(row[stem+"_path"])) != row[stem+"_sha256"]:
                raise ValueError(f"Indexed source changed: {row['capture_key']}/{stem}")
    if (decisions.get("schema") != DECISIONS_SCHEMA or decisions.get("contact_index_sha256") != sha(index_path)
            or not isinstance(decisions.get("reviewer"), str) or not decisions["reviewer"].strip()
            or not isinstance(decisions.get("decisions"), list)):
        raise ValueError("Reviewer decisions must bind this exact index")
    keys = {r["capture_key"] for r in index["rows"]}
    entries = decisions["decisions"]
    decided = [r.get("capture_key") for r in entries]
    if len(decided) != len(keys) or len(set(decided)) != len(decided) or set(decided) != keys:
        raise ValueError("One decision per qualified capture required")
    for entry in entries:
        if entry.get("decision") not in CHOICES or not isinstance(entry.get("reason"),str) or not entry["reason"].strip():
            raise ValueError(f"Invalid or unexplained reviewer decision: {entry.get('capture_key')}")
    by_key = {e["capture_key"]:e for e in entries}
    eligible = [r["capture_key"] for r in index["rows"] if by_key[r["capture_key"]]["decision"] == "eligible_exterior"]
    tunnel = [r["capture_key"] for r in index["rows"] if by_key[r["capture_key"]]["decision"] == "tunnel_or_interior"]
    ambiguous = [r["capture_key"] for r in index["rows"] if by_key[r["capture_key"]]["decision"] == "unusable_or_ambiguous"]
    output = {"schema":SCHEMA+"_eligibility", "status":"needs_root_review" if ambiguous else "review_complete",
              "comparison_ready":bool(eligible) and not ambiguous,"bindings":{"capture_index_path":str(index_path),
                  "capture_index_sha256":sha(index_path),"decisions_path":str(decisions_path),
                  "decisions_sha256":sha(decisions_path),"adapter_sha256":sha(Path(__file__))},
              "reviewer":decisions["reviewer"],"qualified_capture_count":len(keys),
              "eligible_capture_keys":eligible,"tunnel_or_interior_capture_keys":tunnel,
              "root_review_required_capture_keys":ambiguous,
              "geometry_attrition":index["geometry_attrition"],
              "decisions":[by_key[r["capture_key"]] for r in index["rows"]],
              "rule":"No automatic rescue or exclusion of ambiguous photographs; root must adjudicate and issue a new bound decision set."}
    out.mkdir(parents=True,exist_ok=True)
    path = out / "eligibility.json"
    save_bound(path,jbytes(output))
    return {"status":output["status"],"eligible":len(eligible),"tunnel_or_interior":len(tunnel),
            "root_review_required":len(ambiguous),"eligibility_path":str(path),"eligibility_sha256":sha(path)}


def main() -> None:
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command",choices=("prepare","finalize"))
    parser.add_argument("--roster",type=Path)
    parser.add_argument("--geometry",type=Path)
    parser.add_argument("--index",type=Path)
    parser.add_argument("--decisions",type=Path)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    if args.command=="prepare":
        if args.roster is None or args.geometry is None:parser.error("prepare requires --roster and --geometry")
        result=prepare(args.roster,args.geometry,args.out)
    else:
        if args.index is None or args.decisions is None:parser.error("finalize requires --index and --decisions")
        result=finalize(args.index,args.decisions,args.out)
    print(json.dumps(result,sort_keys=True))


if __name__=="__main__":main()
