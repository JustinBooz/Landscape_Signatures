#!/usr/bin/env python
"""fix_apple_endgame_duplicates.py — remove the apple endgame's duplicate crops (2026-08-02).

FINDING (manifest pass-1 uid-uniqueness audit): 38 image_uids appeared 2-3x, all in the apple
lane. Cause: the resumed apple endgame run (§Apple endgame incident) re-packed 19 panos that
earlier tars already contained. Tars 000100-000109 are ENTIRELY duplicate (1 member each);
000099 holds 19 duplicates among 25 members. Verified before repair: for every duplicated
sample_key the EARLY copy carries the same number of image_uids as the late one (0 cases where
the retry was more complete) — so the late copies add nothing and are the ones to drop.

Repair (idempotent, quarantine-not-delete):
  1. all-duplicate tars -> quarantine dir (originals retained, never deleted)
  2. 000099 rewritten with ONLY its unique members (atomic .part+rename; original quarantined)
  3. the affected .pt shards + patch sidecars removed from every backbone dir, so the shards
     re-extract cleanly (the extractors are idempotent and will redo exactly these)
Re-extraction of the rewritten 000099 is the caller's job (7B + any partner already past apple).
"""
import glob
import json
import os
import shutil
import sys
import tarfile

REPO = "/home/jubooz/landscape_signatures"
D = f"{REPO}/v2_data/corrected_crops/apple/fov_capped"
QUAR = f"{REPO}/v2_data/corrected_crops/apple/_endgame_duplicate_quarantine"
DUPJSON = f"{REPO}/v2_data/corrected_crops/apple/dup_members.json"
PT_DIRS = [f"{REPO}/training_data_v2_7b", f"{REPO}/training_data_v2_aim",
           f"{REPO}/training_data_v2_vjepa2"]
STEM_PREFIX = "fov_capped__"


def main():
    if not os.path.exists(DUPJSON):
        sys.exit(f"missing {DUPJSON} — run the duplicate enumeration first")
    dups = json.load(open(DUPJSON))
    os.makedirs(QUAR, exist_ok=True)
    touched_stems = set()

    for base, dupkeys in sorted(dups.items()):
        src = f"{D}/{base}"
        if not os.path.exists(src):
            print(f"  {base}: already repaired (absent)")
            continue
        with tarfile.open(src) as tf:
            members = tf.getmembers()
            keys = {m.name.split(".")[0] if m.name.endswith(".meta.json") else None
                    for m in members}
            all_keys = {m.name[:-len(".meta.json")] for m in members
                        if m.name.endswith(".meta.json")}
        unique = sorted(all_keys - set(dupkeys))
        stem = STEM_PREFIX + base[:-4]
        touched_stems.add(stem)
        if not unique:
            shutil.move(src, f"{QUAR}/{base}")
            print(f"  {base}: 100% duplicate ({len(dupkeys)} keys) -> quarantined")
            continue
        # rewrite with unique members only
        part = f"{D}/{base}.part"
        with tarfile.open(src) as tin, tarfile.open(part, "w") as tout:
            for m in tin.getmembers():
                key = m.name.split(".")[0]
                if key in unique:
                    tout.addfile(m, tin.extractfile(m))
        with tarfile.open(part) as chk:
            got = {m.name[:-len(".meta.json")] for m in chk.getmembers()
                   if m.name.endswith(".meta.json")}
        if got != set(unique):
            os.remove(part)
            sys.exit(f"FATAL: rewrite of {base} kept {len(got)} keys, expected {len(unique)}")
        shutil.move(src, f"{QUAR}/{base}")
        os.replace(part, src)
        print(f"  {base}: kept {len(unique)} unique, dropped {len(dupkeys)} duplicate "
              f"(original quarantined)")

    # drop the .pt shards (+ sidecars) of every touched stem so they re-extract clean
    removed = 0
    for pd_ in PT_DIRS:
        for stem in touched_stems:
            for p in glob.glob(f"{pd_}/{stem}.*") + [f"{pd_}/{stem}.pt"]:
                if os.path.exists(p):
                    os.remove(p)
                    removed += 1
    print(f"removed {removed} .pt/sidecar file(s) across {len(PT_DIRS)} backbone dirs "
          f"for {len(touched_stems)} stem(s)")
    print("REPAIR_DONE — re-extract the affected shards, then re-run the manifest")


if __name__ == "__main__":
    main()
