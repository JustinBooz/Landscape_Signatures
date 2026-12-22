#!/usr/bin/env python
"""Integrity record for the DIODE validation archive and its extracted outdoor part (descriptive, no gate).

One streaming pass over val.tar.gz: the MD5 of the compressed bytes is recomputed and compared with the MD5 published
in the devkit README and on https://diode-dataset.org/ (5c895d09201b88973c8fe4552a67dd85); every regular member is
listed; every member under val/outdoor/ is hashed (SHA-256) from the archive and compared, size and bytes, with the
extracted file on disk. Indoor members are counted, not extracted. Nothing is deleted here.

Output: diode_val_archive_check.json beside this script. CPU only, one thread; run with nice.
"""
import hashlib
import json
import os
import sys
import tarfile
import time

ROOT = os.environ.get("DIODE_ROOT", "/media/jubooz/DISK_2/datasets/diode")
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "diode_val_archive_check.json")
ARC = os.path.join(ROOT, "val.tar.gz")
MD5_PUBLISHED = "5c895d09201b88973c8fe4552a67dd85"
MD5_SOURCES = ["https://github.com/diode-dataset/diode-devkit/blob/master/README.md (Validation, DIODE Depth)",
               "https://diode-dataset.org/ (Download, DIODE Depth Validation)"]


class HashingReader:
    def __init__(self, f):
        self.f, self.md5, self.n = f, hashlib.md5(), 0

    def read(self, n=-1):
        b = self.f.read(n)
        self.md5.update(b)
        self.n += len(b)
        return b


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def main():
    t0 = time.time()
    counts = dict(regular=0, dirs=0, other=0, outdoor=0, indoor=0, elsewhere=0)
    outdoor_ok, mismatches, missing_on_disk = 0, [], []
    member_names = set()
    with open(ARC, "rb") as raw:
        hr = HashingReader(raw)
        with tarfile.open(fileobj=hr, mode="r|gz") as tf:
            for m in tf:
                if m.isdir():
                    counts["dirs"] += 1
                    continue
                if not m.isreg():
                    counts["other"] += 1
                    continue
                counts["regular"] += 1
                name = m.name.lstrip("./")
                member_names.add(name)
                if name.startswith("val/outdoor/"):
                    counts["outdoor"] += 1
                    h = hashlib.sha256()
                    f = tf.extractfile(m)
                    for b in iter(lambda: f.read(1 << 22), b""):
                        h.update(b)
                    disk = os.path.join(ROOT, name)
                    if not os.path.exists(disk):
                        missing_on_disk.append(name)
                    elif os.path.getsize(disk) != m.size or sha256_file(disk) != h.hexdigest():
                        mismatches.append(dict(name=name, tar_size=m.size, disk_size=os.path.getsize(disk)))
                    else:
                        outdoor_ok += 1
                elif name.startswith("val/indoors/"):
                    counts["indoor"] += 1
                else:
                    counts["elsewhere"] += 1
            # drain any trailing bytes so the MD5 covers the whole file
            while hr.read(1 << 24):
                pass
    md5 = hr.md5.hexdigest()
    disk_outdoor = set()
    for dp, _, fns in os.walk(os.path.join(ROOT, "val", "outdoor")):
        for fn in fns:
            disk_outdoor.add(os.path.relpath(os.path.join(dp, fn), ROOT))
    extra_on_disk = sorted(disk_outdoor - member_names)
    rec = dict(
        archive=ARC, archive_bytes=os.path.getsize(ARC), bytes_hashed=hr.n,
        md5_recomputed=md5, md5_published=MD5_PUBLISHED, md5_match=md5 == MD5_PUBLISHED, md5_sources=MD5_SOURCES,
        tar_members=counts,
        outdoor_extracted_identical=outdoor_ok, outdoor_mismatches=mismatches[:50], n_outdoor_mismatches=len(mismatches),
        outdoor_missing_on_disk=missing_on_disk[:50], n_outdoor_missing_on_disk=len(missing_on_disk),
        extra_files_on_disk_not_in_archive=extra_on_disk[:50], n_extra_on_disk=len(extra_on_disk),
        extraction_scope="val/outdoor only; val/indoors members are in the archive and not extracted",
        archive_fully_extracted=counts["indoor"] == 0 and counts["elsewhere"] == 0,
        checked=time.strftime("%Y-%m-%dT%H:%M:%S%z"), seconds=round(time.time() - t0, 1),
        script=os.path.relpath(__file__, os.path.dirname(os.path.dirname(os.path.dirname(HERE)))))
    tmp = OUT + ".tmp"
    with open(tmp, "w") as f:
        json.dump(rec, f, indent=1)
    os.replace(tmp, OUT)
    print(json.dumps(rec, indent=1))


if __name__ == "__main__":
    sys.exit(main())
